"""Contamination firewall for the kernel post-training corpus.

Four layers, applied in order, over the fingerprints of every reference benchmark we must not leak
and every source pool we are allowed to train on:

1. Metadata / name filter   drop rows whose text names a banned benchmark or dataset.
2. Exact op-DAG signature   drop rows whose ``Model.forward`` call sequence equals a held-out one.
3. Stripped 5-gram Jaccard   drop rows at ``J >= 0.50`` against KB L1-L4, compute-eval, flashinfer
                             and the synthetic dev and locked OOD splits.
4. Cross-dataset dedup      collapse near-identical graphs across the training pools (``J >= 0.85``
                             or an identical normalized AST) onto one canonical parent, and refuse
                             any row that would cross the train/dev boundary.

The script writes the cleaned pools, the op-graph splits and ``artifacts/dedup_audit.json``.

Usage::

    python3 competition/data/dedup_firewall.py --out data_cache/cleaned
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import sys
import zipfile
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from scipy.sparse import csr_matrix

os.environ.setdefault("SSL_CERT_FILE", __import__("certifi").where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", __import__("certifi").where())

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from competition.data.op_graph_generator import model_class_source as _model_class_source  # noqa: E402
from competition.data.op_graph_generator import shingles  # noqa: E402

BANNED_DATASETS = (
    "GPUMODE/KernelBook",
    "SakanaAI/AI-CUDA-Engineer-Archive",
    "hkust-nlp/drkernel-validation-data",
    "marin-community/glm-5.2-kernelgym-rollouts",
    "Infatoshi/kernelbench-",
    "ScalingIntelligence/kernelbench-samples",
    "kcxain/KernelZero-CUDA-SFT",
)

# Substrings that disqualify a row in layer 1. Layer 1 is a coarse name filter: it catches a row
# whose own text says where it came from before any fingerprinting work is spent on it.
BANNED_MARKERS = (
    "kernelbench",
    "kernel_bench",
    "compute-eval",
    "compute_eval",
    "compute eval",
    "flashinfer",
    "kernelbook",
    "cuda-engineer-archive",
    "kernelzero",
    "kernelgym",
    "drkernel-validation",
    "tritonbench",
)

HF_ENDPOINTS = {
    "kernelbench": "ScalingIntelligence/KernelBench",
    "compute_eval": "nvidia/compute-eval",
    "cuda_agent_ops": "BytedTsinghua-SIA/CUDA-Agent-Ops-6K",
    "cudallm": "ByteDance-Seed/cudaLLM-data",
    "drkernel": "hkust-nlp/drkernel-rl-data",
}
FLASHINFER_ZIP = "https://github.com/flashinfer-ai/flashinfer-bench/archive/refs/heads/main.zip"
JACCARD_DROP = 0.50
JACCARD_DEDUP = 0.85
NGRAM = 5
_CACHE = Path("data_cache")


def _log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# --------------------------------------------------------------------------------------------------
# Dataset guards
# --------------------------------------------------------------------------------------------------


def assert_dataset_allowed(repo_id: str) -> None:
    """Raise when ``repo_id`` matches the hard ban list."""
    lowered = repo_id.lower()
    for banned in BANNED_DATASETS:
        if banned.lower().rstrip("*") in lowered or lowered == banned.lower():
            raise PermissionError(f"dataset {repo_id!r} is on the contamination hard ban list")
    # A wildcard entry such as ``Infatoshi/kernelbench-`` bans the whole prefix family.
    for banned in BANNED_DATASETS:
        if banned.lower().endswith("-") and lowered.startswith(banned.lower()):
            raise PermissionError(f"dataset {repo_id!r} matches banned prefix {banned!r}")


# --------------------------------------------------------------------------------------------------
# Text normalization and fingerprints
# --------------------------------------------------------------------------------------------------


def model_class_source(source: str) -> str:
    """Canonical text of ``class Model``, delegated to the generator so both agree exactly."""
    return _model_class_source(source)


def strip_code(source: str) -> str:
    """Remove comments and docstrings, and collapse whitespace, so only code shape remains."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return re.sub(r"\s+", " ", source).strip()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            first = body[0].value
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                body.pop(0)
    return re.sub(r"\s+", " ", ast.unparse(tree)).strip()


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0


def op_dag_signature(source: str) -> tuple[str, ...] | None:
    """Ordered ``func/arity`` call sequence of ``Model.forward``. ``None`` when absent."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    model = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model"), None)
    if model is None:
        return None
    forward = next(
        (n for n in model.body if isinstance(n, ast.FunctionDef) and n.name in ("forward", "_forward")),
        None,
    )
    if forward is None:
        return None
    calls: list[str] = []
    for node in ast.walk(forward):
        if isinstance(node, ast.Call):
            calls.append(f"{ast.unparse(node.func).split('.')[-1]}/{len(node.args)}")
    return tuple(calls) if calls else None


def normalized_ast_digest(source: str) -> str | None:
    """Digest of the comment-free ``class Model`` AST, used as the exact-match dedup key."""
    return _digest_class(_model_class_source(source, multiline=True))


def _digest_class(source: str) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    return _sha256_bytes(ast.dump(tree).encode("utf-8"))


def has_banned_marker(text: str) -> str | None:
    """Return the banned marker found in ``text``, if any."""
    lowered = text.lower()
    for marker in BANNED_MARKERS:
        if marker in lowered:
            return marker
    return None


# --------------------------------------------------------------------------------------------------
# Reference loading
# --------------------------------------------------------------------------------------------------


@dataclass
class Record:
    """One fingerprintable row from any pool."""

    source: str
    row_id: str
    code: str
    stripped: str = ""
    shingle: frozenset[str] = field(default_factory=frozenset)
    ops: tuple[str, ...] | None = None
    ast_digest: str | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.code and not self.stripped:
            self.stripped = _model_class_source(self.code, multiline=True)
        if self.stripped and not self.shingle:
            self.shingle = frozenset(map(sys.intern, shingles(self.stripped)))
        if self.code and self.ops is None:
            self.ops = op_dag_signature(self.code)
        if self.code and self.ast_digest is None:
            self.ast_digest = _digest_class(self.stripped)


class ReferenceIndex:
    """Fingerprints of every benchmark we must not leak, grouped by source for honest reporting."""

    def __init__(self) -> None:
        self.records: dict[str, list[Record]] = {}

    def add(self, source: str, records: list[Record]) -> None:
        self.records.setdefault(source, []).extend(records)

    def sources(self) -> list[str]:
        return sorted(self.records)

    def ops_set(self) -> set[tuple[str, ...]]:
        out: set[tuple[str, ...]] = set()
        for records in self.records.values():
            for record in records:
                if record.ops:
                    out.add(record.ops)
        return out

    def max_jaccard(self, record: Record, against: tuple[str, ...] | None = None) -> tuple[float, str]:
        """Highest Jaccard of ``record`` against the named sources (or all of them)."""
        best, where = 0.0, ""
        names = against if against is not None else tuple(self.records)
        for name in names:
            for ref in self.records.get(name, ()):
                score = jaccard(record.shingle, ref.shingle)
                if score > best:
                    best, where = score, f"{name}:{ref.row_id}"
        return best, where


# --------------------------------------------------------------------------------------------------
# Source loaders
# --------------------------------------------------------------------------------------------------


def _download(url: str, dest: Path) -> Path:

    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, timeout=180, allow_redirects=True)
    response.raise_for_status()
    dest.write_bytes(response.content)
    return dest


def load_kernelbench() -> list[Record]:
    """All 270 KernelBench tasks across level_1 to level_4."""
    records: list[Record] = []
    for level in (1, 2, 3, 4):
        path = _download(
            f"https://huggingface.co/datasets/{HF_ENDPOINTS['kernelbench']}/resolve/main/"
            f"data/level_{level}-00000-of-00001.parquet",
            _CACHE / "raw" / f"kb_level_{level}.parquet",
        )
        frame = pd.read_parquet(path)
        for _, row in frame.iterrows():
            records.append(
                Record(
                    source="kernelbench",
                    row_id=f"L{level}/{row['problem_id']}/{row['name']}",
                    code=str(row["code"]),
                    extra={"level": int(level), "name": str(row["name"])},
                )
            )
    return records


def load_compute_eval() -> list[Record]:
    """All 591 nvidia/compute-eval tasks from the default ``problems.jsonl`` pool."""
    path = _download(
        f"https://huggingface.co/datasets/{HF_ENDPOINTS['compute_eval']}/resolve/main/data/problems.jsonl",
        _CACHE / "raw" / "compute_eval_problems.jsonl",
    )
    records: list[Record] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        blobs = [str(row.get("prompt", ""))]
        for key in ("context_files", "test_files"):
            for item in row.get(key) or ():
                if isinstance(item, dict):
                    blobs.append(str(item.get("content", "")))
        baseline = row.get("baseline_solution") or {}
        files = baseline.get("files") if isinstance(baseline, dict) else None
        for item in files or ():
            if isinstance(item, dict):
                blobs.append(str(item.get("content", "")))
        code = "\n".join(blobs)
        records.append(
            Record(
                source="compute_eval",
                row_id=str(row.get("task_id", "")),
                code=code,
                extra={"type": str(row.get("type", "")), "group": str(row.get("group", ""))},
            )
        )
    return records


def load_flashinfer_bench() -> list[Record]:
    """Kernel, prompt and CUDA sources from the flashinfer-bench GitHub archive."""
    archive = _download(FLASHINFER_ZIP, _CACHE / "raw" / "flashinfer_bench_main.zip")
    records: list[Record] = []
    wanted = (".py", ".cu", ".cuh", ".json")
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            if info.is_dir() or not info.filename.endswith(wanted):
                continue
            payload = bundle.read(info)
            try:
                text = payload.decode("utf-8")
            except UnicodeDecodeError:
                continue
            records.append(Record(source="flashinfer_bench", row_id=info.filename, code=text))
    return records


def load_locked_ood(split_path: Path) -> list[Record]:
    """The 100 held-out synthetic problems, fingerprinted like any other reference."""
    records: list[Record] = []
    for line in split_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        records.append(
            Record(
                source="locked_ood",
                row_id=str(row["task_id"]),
                code=str(row["reference_code"]),
                extra={"family": str(row["graph_family_id"]), "class": str(row["bottleneck_class"])},
            )
        )
    return records


def _model_code_from_cudallm(prompt: str) -> str:
    """Pull the ``class Model`` snippet the prompt asks the model to optimize."""
    match = re.search(r"Now you are given the below PyTorch model:\s*```python\n(.*?)```", prompt, re.S)
    if match:
        return match.group(1)
    blocks = re.findall(r"```python\n(.*?)```", prompt, re.S)
    for block in reversed(blocks):
        if "class Model" in block:
            return block
    return ""


def load_cudallm() -> list[Record]:
    """ByteDance-Seed/cudaLLM-data SFT pool: the PyTorch model inside each prompt."""
    path = _CACHE / "raw" / "sft_cuda_llm_r1.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the download step first")
    frame = pd.read_parquet(path, columns=["prompts"])
    records: list[Record] = []
    for index, row in frame.iterrows():
        code = _model_code_from_cudallm(str(row["prompts"]))
        if not code:
            continue
        records.append(
            Record(
                source="cudallm_sft",
                row_id=f"cudallm-sft-{index}",
                code=code,
                extra={"data_source": "cuda-llm-sft"},
            )
        )
    return records


def load_cuda_agent_ops() -> list[Record]:
    """BytedTsinghua-SIA/CUDA-Agent-Ops-6K: the ``code`` column holds the model."""
    path = _CACHE / "raw" / "agentops.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the download step first")
    frame = pd.read_parquet(path, columns=["ops", "data_source", "code"])
    records: list[Record] = []
    for index, row in frame.iterrows():
        code = str(row["code"] or "")
        if "class Model" not in code:
            continue
        records.append(
            Record(
                source="cuda_agent_ops",
                row_id=f"agentops-{index}",
                code=code,
                extra={"ops": str(row["ops"]), "data_source": str(row["data_source"])},
            )
        )
    return records


def load_drkernel_ground_truth() -> list[Record]:
    """hkust-nlp/drkernel-rl-data: only ``reward_model['ground_truth']`` PyTorch code.

    The Triton prompt and answer are discarded on purpose: they are the contamination risk, and the
    PyTorch ``Model`` is the only part the firewall can compare against the reference benchmarks.
    """
    path = _CACHE / "raw" / "cuda_llm_rl_thinking_1025.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the download step first")
    frame = pd.read_parquet(path, columns=["reward_model", "ability", "data_source"])
    records: list[Record] = []
    for index, row in frame.iterrows():
        reward = row["reward_model"]
        if not isinstance(reward, dict):
            continue
        code = str(reward.get("ground_truth", "") or "")
        if "class Model" not in code:
            continue
        records.append(
            Record(
                source="drkernel_gt",
                row_id=f"drkernel-{index}",
                code=code,
                extra={"ability": str(row["ability"]), "data_source": str(row["data_source"])},
            )
        )
    return records


def load_synthetic(split: str, path: Path) -> list[Record]:
    """Synthetic op-graph problems from the generator."""
    records: list[Record] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        records.append(
            Record(
                source=f"synthetic_{split}",
                row_id=str(row["task_id"]),
                code=str(row["reference_code"]),
                extra={
                    "row": row,
                    "family": str(row["graph_family_id"]),
                    "class": str(row["bottleneck_class"]),
                    "seed": row["seed"],
                },
            )
        )
    return records


# --------------------------------------------------------------------------------------------------
# Firewall
# --------------------------------------------------------------------------------------------------


def layer1_metadata(source: str, records: list[Record]) -> tuple[list[Record], int]:
    kept, dropped = [], 0
    for record in records:
        hit = has_banned_marker(f"{record.row_id}\n{record.code}\n{record.extra.get('data_source', '')}")
        if hit is not None:
            dropped += 1
            continue
        kept.append(record)
    return kept, dropped


def layer2_op_dag(
    records: list[Record], reference_ops: set[tuple[str, ...]]
) -> tuple[list[Record], list[tuple[str, str]], int]:
    kept, dropped, no_ops = [], [], 0
    for record in records:
        if record.ops is None:
            no_ops += 1
            kept.append(record)
            continue
        if record.ops in reference_ops:
            dropped.append((record.row_id, "op-dag match"))
            continue
        kept.append(record)
    return kept, dropped, no_ops


def _shingle_matrix(records: list[Record], vocab: dict[str, int], extend: bool) -> csr_matrix:
    """Encode token-set membership as exact integer counts."""
    columns = array("i")
    offsets = [0]
    for record in records:
        for token in record.shingle:
            col = vocab.setdefault(token, len(vocab)) if extend else vocab.get(token)
            if col is not None:
                columns.append(col)
        offsets.append(len(columns))
    return csr_matrix(
        (np.ones(len(columns), dtype=np.int32), np.asarray(columns), offsets),
        shape=(len(records), len(vocab)),
    )


def _reference_scores(records: list[Record], references: list[Record]) -> Iterator[np.ndarray]:
    """Compute exact Jaccard for every pair in bounded batches."""
    vocab: dict[str, int] = {}
    index = _shingle_matrix(references, vocab, True).T.tocsr()
    sizes = np.array([len(r.shingle) for r in references])
    for start in range(0, len(records), 128):
        batch = records[start : start + 128]
        overlaps = (_shingle_matrix(batch, vocab, False) @ index).toarray()
        unions = sizes + np.array([len(r.shingle) for r in batch])[:, None] - overlaps
        yield from overlaps / np.maximum(unions, 1)


def layer3_jaccard(
    records: list[Record], index: ReferenceIndex, threshold: float
) -> tuple[list[Record], list[tuple[str, str, float]], float]:
    refs = [ref for group in index.records.values() for ref in group]
    kept, dropped, worst = [], [], 0.0
    for record, scores in zip(records, _reference_scores(records, refs), strict=True):
        best = int(scores.argmax())
        score = float(scores[best])
        if score >= threshold:
            dropped.append((record.row_id, f"{refs[best].source}:{refs[best].row_id}", score))
        else:
            kept.append(record)
            worst = max(worst, score)
    return kept, dropped, worst


def layer4_cross_dataset(records: list[Record], threshold: float) -> tuple[list[Record], list[dict], float]:
    """Keep the first accepted parent. Use rare-token prefixes to bound the exact similarity search."""
    frequency = Counter(token for r in records for token in r.shingle)
    parents: dict[str, Record] = {}
    postings: dict[str, list[int]] = defaultdict(list)
    kept: list[Record] = []
    dropped = []
    worst = 0.0
    for record in records:
        parent = parents.get(record.ast_digest)
        if parent is not None:
            dropped.append(
                {
                    "row_id": record.row_id,
                    "source": record.source,
                    "parent": parent.row_id,
                    "reason": "exact normalized AST",
                    "score": 1.0,
                }
            )
            continue
        terms = sorted(record.shingle, key=lambda token: (frequency[token], token))
        # A pair scoring at least t shares at least ceil(t * size) tokens in each set.
        # Its first shared term must therefore occur in both of these globally ordered prefixes.
        size = len(terms)
        prefix = terms[: size - math.floor(worst * size) + 1]
        candidates = {i for token in prefix for i in postings.get(token, ())}
        best, parent_index = 0.0, len(kept)
        for i in candidates:
            other = kept[i]
            other_size = len(other.shingle)
            if min(size, other_size) < worst * max(size, other_size):
                continue
            score = jaccard(record.shingle, other.shingle)
            if score > best or (score == best and i < parent_index):
                best, parent_index = score, i
        if best >= threshold:
            dropped.append(
                {
                    "row_id": record.row_id,
                    "source": record.source,
                    "parent": kept[parent_index].row_id,
                    "reason": "near-duplicate graph",
                    "score": best,
                }
            )
            continue
        worst = max(worst, best)
        if record.ast_digest:
            parents[record.ast_digest] = record
        for token in prefix:
            postings[token].append(len(kept))
        kept.append(record)
    return kept, dropped, worst


def _audit_pairs(records: list[Record], refs: list[Record]) -> dict:
    if not any(r.shingle for r in refs):
        raise ValueError("held-out reference set has no token shingles")
    ops = {r.ops for r in refs if r.ops}
    matches = sum(bool(r.ops and r.ops in ops) for r in records)
    maximum, violations = 0.0, 0
    for scores in _reference_scores(records, refs):
        maximum = max(maximum, float(scores.max()))
        violations += int(np.count_nonzero(scores >= JACCARD_DROP))
    return {"max_jaccard": maximum, "jaccard_overlaps": violations, "op_dag_overlaps": matches}


def run_firewall(
    references: ReferenceIndex,
    pools: dict[str, list[Record]],
    splits: dict[str, list[Record]],
    out_dir: Path,
) -> dict:
    """Audit all synthetic rows first, then filter external training examples against every holdout."""
    benchmarks = references.records
    families = {name: {r.extra["family"] for r in rows} for name, rows in splits.items()}
    pairs = [("train", "dev"), ("train", "locked_ood"), ("dev", "locked_ood")]
    overlap = {f"{a}_{b}": sorted(families[a] & families[b]) for a, b in pairs}
    cross = {f"{a}_{b}": _audit_pairs(splits[a], splits[b]) for a, b in pairs}
    split_audit = {
        name: {source: _audit_pairs(rows, refs) for source, refs in benchmarks.items()}
        for name, rows in splits.items()
    }
    heldouts = ReferenceIndex()
    for name, refs in {**benchmarks, "dev": splits["dev"], "locked_ood": splits["locked_ood"]}.items():
        heldouts.add(name, refs)
    ops = heldouts.ops_set()
    by_pool, accepted = {}, []
    for name, rows in pools.items():
        filtered, meta = layer1_metadata(name, rows)
        filtered, dag, no_ops = layer2_op_dag(filtered, ops)
        filtered, near, maximum = layer3_jaccard(filtered, heldouts, JACCARD_DROP)
        by_pool[name] = {
            "input": len(rows),
            "layer1_dropped": meta,
            "layer2_dropped": len(dag),
            "layer2_no_op_dag": no_ops,
            "layer3_dropped": len(near),
            "layer3_max_kept_jaccard": maximum,
            "remaining_after_layer3": len(filtered),
        }
        accepted.extend(filtered)
    kept, drops, worst_train = layer4_cross_dataset(accepted, JACCARD_DEDUP)
    pool_audit = {name: _audit_pairs(kept, refs) for name, refs in heldouts.records.items()}
    checks = [
        *cross.values(),
        *pool_audit.values(),
        *(item for split in split_audit.values() for item in split.values()),
    ]
    clean = all(check["op_dag_overlaps"] == check["jaccard_overlaps"] == 0 for check in checks)
    clean = clean and not any(overlap.values()) and worst_train < JACCARD_DEDUP
    clean = clean and all(layer1_metadata(name, rows)[1] == 0 for name, rows in splits.items())
    counts = Counter(r.source for r in kept)
    output_counts = {name: counts[name] for name in pools}
    output_counts.update({f"split_{name}": len(rows) for name, rows in splits.items()})
    audit = {
        "config": {
            "jaccard_drop_threshold": JACCARD_DROP,
            "jaccard_dedup_threshold": JACCARD_DEDUP,
            "ngram": NGRAM,
            "unit": "token",
            "banned_datasets": BANNED_DATASETS,
            "banned_markers": BANNED_MARKERS,
            "firewall_layers": 4,
        },
        "reference_counts": {name: len(rows) for name, rows in heldouts.records.items()},
        "nonempty_reference_counts": {
            name: sum(bool(r.shingle) for r in rows) for name, rows in heldouts.records.items()
        },
        "input_counts": {name: len(rows) for name, rows in pools.items()},
        "layer_drops": by_pool,
        "layer4": {
            "input": len(accepted),
            "dropped": len(drops),
            "remaining": len(kept),
            "remaining_by_source": dict(counts),
            "max_kept_pairwise_jaccard": worst_train,
            "examples": drops[:10],
        },
        "family_disjointness": {
            "counts": {k: len(v) for k, v in families.items()},
            "overlap": overlap,
            "clean": not any(overlap.values()),
        },
        "cross_split_clean": {
            "pairs": cross,
            "max_jaccard": max(c["max_jaccard"] for c in cross.values()),
            "threshold": JACCARD_DROP,
            "clean": all(not (c["jaccard_overlaps"] or c["op_dag_overlaps"]) for c in cross.values()),
        },
        "split_audit": split_audit,
        "cleaned_pool_vs_holdout": pool_audit,
        "output_counts": output_counts,
        "output_sha256": {},
        "max_remaining_jaccard_any_split": max(c["max_jaccard"] for c in checks),
        "pass": clean,
    }
    if clean:
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in [*pools, *splits]:
            path = out_dir / f"{name}.jsonl"
            with path.open("w", encoding="utf-8") as out:
                if name in splits:
                    for record in splits[name]:
                        out.write(json.dumps({**record.extra["row"], "source": record.source}, sort_keys=True) + "\n")
                else:
                    for record in kept:
                        if record.source == name:
                            row = {
                                "row_id": record.row_id,
                                "source": name,
                                "ops": record.ops or (),
                                "ast_digest": record.ast_digest,
                                "reference_code": record.code,
                            }
                            out.write(json.dumps(row, sort_keys=True) + "\n")
            audit["output_sha256"][path.name] = _sha256_file(path)
    return audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, default=Path("data_cache/op_graphs"))
    parser.add_argument("--out", type=Path, default=Path("data_cache/cleaned"))
    parser.add_argument("--audit", type=Path, default=Path("artifacts/dedup_audit.json"))
    parser.add_argument(
        "--skip-pools",
        action="store_true",
        help="fingerprint the benchmarks and synthetic splits only (no HuggingFace training pools)",
    )
    args = parser.parse_args(argv)

    for repo in HF_ENDPOINTS.values():
        assert_dataset_allowed(repo)

    references = ReferenceIndex()
    _log("loading reference benchmarks")
    kb = load_kernelbench()
    for level in (1, 2, 3, 4):
        references.add(f"kernelbench_L{level}", [r for r in kb if r.extra["level"] == level])
    references.add("compute_eval", load_compute_eval())
    references.add("flashinfer_bench", load_flashinfer_bench())
    for name, recs in references.records.items():
        _log(f"  {name}: {len(recs)}")

    splits = {
        "train": load_synthetic("train", args.graphs / "train.jsonl"),
        "dev": load_synthetic("dev", args.graphs / "dev.jsonl"),
        "locked_ood": load_synthetic("locked_ood", args.graphs / "locked_ood.jsonl"),
    }
    _log("loading training pools")
    pools: dict[str, list[Record]] = {}
    if not args.skip_pools:
        pools["cudallm_sft"] = load_cudallm()
        pools["cuda_agent_ops"] = load_cuda_agent_ops()
        pools["drkernel_gt"] = load_drkernel_ground_truth()
    for name, recs in pools.items():
        _log(f"  {name}: {len(recs)}")

    audit = run_firewall(references, pools, splits, args.out)
    if not args.skip_pools:
        audit["raw_counts"] = {
            pool: pq.ParquetFile(_CACHE / "raw" / file).metadata.num_rows
            for pool, file in (
                ("drkernel_gt", "cuda_llm_rl_thinking_1025.parquet"),
                ("cudallm_sft", "sft_cuda_llm_r1.parquet"),
                ("cuda_agent_ops", "agentops.parquet"),
            )
        }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    _log(json.dumps({k: audit[k] for k in ("input_counts", "max_remaining_jaccard_any_split", "pass")}, indent=1))
    if not audit["pass"]:
        _log("FIREWALL FAILED: a fingerprint violation survived a layer")
        return 1
    _log(f"audit written to {args.audit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
