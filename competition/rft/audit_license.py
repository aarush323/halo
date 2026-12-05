"""Check that no NVIDIA ComputeEval prompt, baseline or test text is redistributed.

The dataset (nvidia/compute-eval, NVIDIA Evaluation Dataset License) is not part of this repository: the
eval downloads it at runtime. This audit scans the files it is given for the dataset's text — an exact
document copy, or a long verbatim run (40 tokens by default) — and prints the strongest 5-gram overlap so
a reviewer can see how close anything gets. The dataset is fetched at the pinned revision for the scan.

    python competition/rft/audit_license.py competition/artifacts
    python competition/rft/audit_license.py trajectories/ --output competition/artifacts/data/license_audit.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from competition.rft.audit_overlap import containment, digest, grams, tokens  # noqa: E402
from competition.score_compute_eval import datapack, load_selection  # noqa: E402

P = (1 << 61) - 1
B = 1_000_003


def documents(selection, problems_path):
    """The dataset text the scan compares against: every selected prompt, baseline and test file."""
    wanted = set(selection["ids"])
    docs = []
    for line in Path(problems_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["task_id"] not in wanted:
            continue
        docs.append((row["task_id"], "prompt", row["prompt"] or ""))
        for source in row["baseline_solution"]["files"]:
            docs.append((row["task_id"], "baseline", source["content"]))
        for source in row["test_files"]:
            docs.append((row["task_id"], "test", source["content"]))
    return docs


def window_hashes(ids, n):
    """The rolling hash of every n-token window, one per window start."""
    power = pow(B, n, P)
    sums = [0] * (len(ids) + 1)
    for i, value in enumerate(ids, 1):
        sums[i] = (sums[i - 1] * B + value) % P
    return ((sums[i] - sums[i - n] * power) % P for i in range(n, len(ids) + 1))


def scan_file(path, run_index, run_n, doc_grams, to_ids):
    """One file's report: exact copies, runs at the bar, and the strongest 5-gram containment."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    toks = tokens(text)
    if not toks:
        return None
    report = {
        "path": str(path),
        "longest_run_bar": run_n,
        "runs_at_bar": sum(1 for h in window_hashes(to_ids(toks), run_n) if h in run_index),
        "exact": [],
        "max_containment": 0.0,
        "max_pair": None,
    }
    file_digest, file_grams = digest(toks), grams(toks, 5)
    for doc_id, doc_field, doc_digest, doc_gram in doc_grams:
        if file_digest == doc_digest:
            report["exact"].append([doc_id, doc_field])
            continue
        c = containment(file_grams, doc_gram)
        if c > report["max_containment"]:
            report["max_containment"], report["max_pair"] = round(c, 4), [doc_id, doc_field]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="files or directories of text to scan")
    parser.add_argument("--run-length", type=int, default=40, help="verbatim-run length that fails the audit")
    parser.add_argument(
        "--min-distinct",
        type=int,
        default=6,
        help="a run must hold this many distinct tokens to count; repeated 1, 1, 1 runs do not",
    )
    parser.add_argument("--max-bytes", type=int, default=25_000_000)
    parser.add_argument("--output", help="write the full report JSON here")
    args = parser.parse_args()

    selection = load_selection()
    docs = documents(selection, datapack(selection))
    doc_grams = [
        (doc_id, doc_field, digest(t), grams(t, 5)) for doc_id, doc_field, text in docs if (t := tokens(text))
    ]
    vocab = {}

    def ids(text):
        return [vocab.setdefault(token, len(vocab) + 1) for token in text]

    run_index = set()
    for _, _, text in docs:
        toks = tokens(text)
        for start, h in enumerate(window_hashes(ids(toks), args.run_length)):
            if len(set(toks[start : start + args.run_length])) >= args.min_distinct:
                run_index.add(h)

    files = []
    for raw in map(Path, args.paths):
        files.extend(sorted(p for p in raw.rglob("*") if p.is_file()) if raw.is_dir() else [raw])
    reports = []
    for path in files:
        if path.stat().st_size > args.max_bytes:
            continue
        try:
            if b"\x00" in path.read_bytes()[:1024]:
                continue
        except OSError:
            continue
        report = scan_file(path, run_index, args.run_length, doc_grams, ids)
        if report:
            reports.append(report)

    failing = [r for r in reports if r["runs_at_bar"] or r["exact"]]
    summary = {
        "dataset": selection["dataset"],
        "revision": selection["revision"],
        "documents": len(docs),
        "run_length_bar": args.run_length,
        "files_scanned": len(reports),
        "files_with_exact_copy_or_run_at_bar": [r["path"] for r in failing],
        "strongest": sorted(
            ({"path": r["path"], "containment": r["max_containment"], "pair": r["max_pair"]} for r in reports),
            key=lambda r: -r["containment"],
        )[:5],
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({**summary, "files": reports}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 1 if failing else 0


if __name__ == "__main__":
    sys.exit(main())
