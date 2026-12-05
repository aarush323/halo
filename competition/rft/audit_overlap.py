"""Audit every v3 training row against every evaluation set for exact and near duplicates.

The post-training track's rules say training data must not overlap the eval: the judges check for exact
and near duplicates. This script compares the user prompt and the assistant text (reasoning plus visible
code) of each training row with the documents the eval shows or grades against:

- KernelBench-Verified L1/L2 (the 197 tasks): each task's prompt, reference module and hidden test file.
  Prompt and hidden test come from the vendored checkout; the references come from a Verified checkout
  (``--suite``) or, as ``competition/eval_kernels.py`` does, from the public tar at the vendored commit.
- ComputeEval: the 24 pinned problems' prompts, baseline solutions and test files.
- General sentinels: the 120 prompts.

An exact duplicate is the same normalized token sequence. A near duplicate is a pair at or above
``--threshold`` word n-gram containment (``|shared| / min(|a|, |b|)``). The report goes to ``--output``;
the exit status is 1 when the audit finds a duplicate, 0 when it finds none.

    python3 competition/rft/audit_overlap.py --suite /path/to/kernel_bench_verified
    python3 competition/rft/audit_overlap.py  # downloads the reference tar at the vendored commit
"""

import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\sA-Za-z0-9_]")


def tokens(text):
    return [t.lower() for t in TOKEN.findall(text or "")]


def digest(toks):
    return hashlib.sha256("\x1f".join(toks).encode()).hexdigest()


def grams(toks, n):
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def containment(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def train_texts(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        provenance = (
            json.loads(row["provenance"]) if isinstance(row.get("provenance"), str) else row.get("provenance") or {}
        )
        user = next(m["content"] for m in messages if m["role"] == "user")
        assistant = next(m for m in messages if m["role"] == "assistant")
        answer = (assistant.get("content") or "") + "\n" + (assistant.get("reasoning_content") or "")
        rows.append((provenance.get("candidate_id") or f"row{len(rows)}", user, answer))
    return rows


def verified_sources(suite, vendor):
    if suite:
        root = Path(suite)
        base = root / "KernelBench" if (root / "KernelBench").is_dir() else root
        return {
            (level, f.name): f.read_text()
            for level in ("level1", "level2")
            for f in (base / level).glob("[0-9]*_*.py")
        }
    sha = (Path(vendor) / "UPSTREAM_COMMIT.txt").read_text().strip()
    url = f"https://codeload.github.com/facebookresearch/kernel_bench_verified/tar.gz/{sha}"
    try:
        with urllib.request.urlopen(url) as response:
            archive_bytes = response.read()
    except urllib.error.URLError as error:
        raise SystemExit(
            f"cannot download the reference tar ({error}); pass --suite pointing at a kernel_bench_verified checkout"
        ) from error
    sources = {}
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
        for item in archive:
            parts = item.name.split("/")[1:]
            if (
                item.isfile()
                and len(parts) == 3
                and parts[0] == "KernelBench"
                and parts[1] in {"level1", "level2"}
                and re.fullmatch(r"\d+_.+\.py", parts[2])
            ):
                sources[(parts[1], parts[2])] = archive.extractfile(item).read().decode()
    return sources


def kernel_bench_docs(suite, vendor):
    docs = []
    sources = verified_sources(suite, vendor)
    for (level, name), ref in sorted(sources.items()):
        pid = int(name.split("_", 1)[0])
        if level == "level2" and pid in {23, 80, 83}:
            continue
        task = f"{level}/{pid}"
        stripped = Path(vendor) / "stripped_prompts" / (name[:-3] + "_prompt.py")
        docs.append((task, "prompt", stripped.read_text() if stripped.is_file() else ref))
        docs.append((task, "reference", ref))
        hidden = Path(vendor) / "hidden_tests" / level / f"{pid}_hidden.py"
        docs.append((task, "hidden_test", hidden.read_text()))
    return docs


def compute_eval_docs(problems, ids_file):
    wanted = {row["task_id"] for row in json.loads(Path(ids_file).read_text())["rows"]}
    rows = [json.loads(line) for line in Path(problems).read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row["task_id"] in wanted]
    missing = wanted - {row["task_id"] for row in rows}
    if missing:
        raise SystemExit(f"{problems} is missing problems the diagnostic scored: {sorted(missing)}")
    docs = []
    for row in rows:
        docs.append((row["task_id"], "prompt", row["prompt"] or ""))
        for f in row["baseline_solution"]["files"]:
            docs.append((row["task_id"], "baseline", f["content"]))
        for f in row["test_files"]:
            docs.append((row["task_id"], "test", f["content"]))
    return docs


def sentinel_docs(path):
    docs = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            docs.append(
                (row["sentinel_id"], "prompt", next(m["content"] for m in row["messages"] if m["role"] == "user"))
            )
    return docs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default=str(ROOT / "runs/wave3b/rft/v3_train.jsonl"))
    parser.add_argument("--suite", help="KernelBench-Verified checkout; downloads the vendored commit when omitted")
    parser.add_argument("--vendor", default=str(HERE / "vendor/kernel_bench_verified"))
    parser.add_argument("--compute-eval", default=str(ROOT / "data_cache/raw/compute_eval_problems.jsonl"))
    parser.add_argument("--compute-eval-ids", default=str(HERE / "artifacts/compute_eval/grade.json"))
    parser.add_argument("--sentinels", default=str(ROOT / "data_cache/general_sentinels/sentinels_select.jsonl"))
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--output", default=str(HERE / "artifacts/data/overlap_audit.json"))
    args = parser.parse_args()

    families = {
        "kernel_bench": kernel_bench_docs(args.suite, args.vendor),
        "compute_eval": compute_eval_docs(args.compute_eval, args.compute_eval_ids),
        "sentinels": sentinel_docs(args.sentinels),
    }
    eval_index = {}
    for family, docs in families.items():
        for eval_id, field, text in docs:
            toks = tokens(text)
            eval_index.setdefault(family, []).append((eval_id, field, digest(toks), grams(toks, args.n)))

    train = train_texts(args.train)
    exact, near = [], []
    maxima = {family: {"containment": 0.0, "pair": None} for family in families}
    for row_id, user, answer in train:
        for field, text in (("user", user), ("answer", answer)):
            toks = tokens(text)
            if not toks:
                raise SystemExit(f"training row {row_id} has empty {field} text")
            d, g = digest(toks), grams(toks, args.n)
            for family, docs in eval_index.items():
                for eval_id, eval_field, eval_digest, eval_grams in docs:
                    if d == eval_digest:
                        exact.append(
                            {
                                "train": str(row_id),
                                "field": field,
                                "family": family,
                                "eval": eval_id,
                                "eval_field": eval_field,
                            }
                        )
                        continue
                    c = containment(g, eval_grams)
                    if c >= args.threshold:
                        near.append(
                            {
                                "train": str(row_id),
                                "field": field,
                                "family": family,
                                "eval": eval_id,
                                "eval_field": eval_field,
                                "containment": round(c, 4),
                            }
                        )
                    if c > maxima[family]["containment"]:
                        maxima[family] = {
                            "containment": round(c, 4),
                            "pair": [str(row_id), field, eval_id, eval_field],
                        }

    report = {
        "train_rows": len(train),
        "eval_docs": {family: len(docs) for family, docs in families.items()},
        "n": args.n,
        "threshold": args.threshold,
        "exact_matches": exact,
        "near_pairs": near,
        "max_containment": maxima,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    summary = {k: report[k] for k in ("train_rows", "eval_docs", "exact_matches", "near_pairs", "max_containment")}
    print(json.dumps(summary))
    return 1 if exact or near else 0


if __name__ == "__main__":
    sys.exit(main())
