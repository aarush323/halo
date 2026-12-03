"""Provenance schema validator, normalizer, and audit sampler for competition datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

ALLOWED_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "BSD-3-Clause",
    }
)

_LICENSE_ALIASES: dict[str, str] = {
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache2": "Apache-2.0",
    "apache2.0": "Apache-2.0",
    "apache-2": "Apache-2.0",
    "mit": "MIT",
    "cc-by-4.0": "CC-BY-4.0",
    "cc by 4.0": "CC-BY-4.0",
    "cc-by-4": "CC-BY-4.0",
    "cc-by-sa-4.0": "CC-BY-SA-4.0",
    "cc by sa 4.0": "CC-BY-SA-4.0",
    "cc-by-sa-4": "CC-BY-SA-4.0",
    "bsd-3-clause": "BSD-3-Clause",
    "bsd 3-clause": "BSD-3-Clause",
    "bsd-3": "BSD-3-Clause",
}

FORBIDDEN_LICENSE_TOKENS: tuple[str, ...] = (
    "gpl",
    "agpl",
    "lgpl",
    "copyleft",
    "cc-by-nc",
    "noncommercial",
    "kernelbook",
)

FORBIDDEN_DATASET_PATTERNS: tuple[str, ...] = ("kernelbook",)

FORBIDDEN_TEACHER_PATTERNS: tuple[str, ...] = (
    "mistral",
    "mixtral",
    "ministral",
    "codestral",
    "pixtral",
    "devstral",
)

ALLOWED_SPLITS: frozenset[str] = frozenset(
    {
        "train",
        "val",
        "validation",
        "test",
        "anchor",
        "sentinel",
        "sft",
        "grpo",
        "dpo",
    }
)

PROVENANCE_FIELDS: tuple[str, ...] = (
    "candidate_id",
    "source_dataset",
    "source_revision",
    "source_license",
    "graph_family_id",
    "split",
    "teacher_service",
    "teacher_model",
    "prompt_hash",
    "verifier_version",
    "compile_ok",
    "correct_4dist",
    "speedup_tf32_median",
    "speedup_iqr",
    "mem_ratio",
    "wc_verdict",
    "retention_reason",
)


class ProvenanceValidationError(ValueError):
    """Raised when one or more provenance records violate schema or license rules."""


@dataclass(frozen=True)
class ProvenanceRecord:
    """Canonical provenance metadata carried by every competition dataset row."""

    candidate_id: str
    source_dataset: str
    source_revision: str
    source_license: str
    graph_family_id: str
    split: str
    teacher_service: str | None
    teacher_model: str | None
    prompt_hash: str
    verifier_version: str
    compile_ok: bool | None
    correct_4dist: bool | None
    speedup_tf32_median: float | None
    speedup_iqr: float | None
    mem_ratio: float | None
    wc_verdict: str
    retention_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProvenanceValidationError(
            f"Field '{field_name}' must be a non-empty string, got {value!r}."
        )
    return value.strip()


def _normalize_optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProvenanceValidationError(
            f"Field '{field_name}' must be a string or None, got {type(value).__name__}."
        )
    stripped = value.strip()
    return stripped or None


def _validate_optional_bool(value: Any, field_name: str, *, required: bool = False) -> bool | None:
    if value is None:
        if required:
            raise ProvenanceValidationError(f"Field '{field_name}' is required and cannot be None.")
        return None
    if not isinstance(value, bool):
        raise ProvenanceValidationError(
            f"Field '{field_name}' must be a boolean or None, got {value!r} ({type(value).__name__})."
        )
    return value


def _validate_optional_float(
    value: Any,
    field_name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProvenanceValidationError(
            f"Field '{field_name}' must be a finite number or None, got {value!r}."
        )
    num = float(value)
    if not math.isfinite(num):
        raise ProvenanceValidationError(f"Field '{field_name}' must be finite, got {value!r}.")
    if strictly_positive and num <= 0.0:
        raise ProvenanceValidationError(f"Field '{field_name}' must be > 0, got {num}.")
    if min_value is not None and num < min_value:
        raise ProvenanceValidationError(f"Field '{field_name}' must be >= {min_value}, got {num}.")
    return num


def _reject_forbidden_patterns(
    value: str,
    patterns: tuple[str, ...],
    field_name: str,
    reason: str,
) -> None:
    lowered = value.lower()
    for pat in patterns:
        if pat in lowered:
            raise ProvenanceValidationError(
                f"Field '{field_name}' value {value!r} matched forbidden pattern {pat!r} ({reason})."
            )


def compute_prompt_hash(prompt_or_messages: str | list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 hex digest over normalized prompt text or message list."""
    if isinstance(prompt_or_messages, str):
        canonical = " ".join(prompt_or_messages.strip().split())
    else:
        canonical = json.dumps(prompt_or_messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_license(license_value: Any) -> str:
    """Validate and normalize ``license_value`` against ``ALLOWED_LICENSES``.

    Normalizes case and spacing aliases (e.g. ``apache-2.0`` -> ``Apache-2.0``).
    Raises ``ProvenanceValidationError`` on viral/GPL, KernelBook, or non-allowlisted licenses.
    """
    raw = _require_nonempty_str(license_value, "source_license")
    _reject_forbidden_patterns(raw, FORBIDDEN_LICENSE_TOKENS, "source_license", "disallowed/viral license")
    normalized = _LICENSE_ALIASES.get(raw.lower(), raw)
    if normalized not in ALLOWED_LICENSES:
        raise ProvenanceValidationError(
            f"License {raw!r} (normalized: {normalized!r}) is not in ALLOWED_LICENSES "
            f"{sorted(ALLOWED_LICENSES)}."
        )
    return normalized


def validate_provenance_record(
    record: dict[str, Any],
    *,
    require_kernel_metrics: bool = False,
) -> dict[str, Any]:
    """Validate and normalize a provenance mapping against ``PROVENANCE_FIELDS``.

    Normalizes string whitespace, ``source_license`` to canonical SPDX tags, ``split`` and
    ``wc_verdict`` to lowercase, and blank optional teacher strings to ``None``.
    Raises ``ProvenanceValidationError`` if any required key is missing or malformed.
    """
    if not isinstance(record, dict):
        raise ProvenanceValidationError(f"Provenance record must be a dict, got {type(record).__name__}.")

    missing = [field for field in PROVENANCE_FIELDS if field not in record]
    if missing:
        raise ProvenanceValidationError(f"Provenance record missing required fields: {missing}.")

    candidate_id = _require_nonempty_str(record["candidate_id"], "candidate_id")
    source_dataset = _require_nonempty_str(record["source_dataset"], "source_dataset")
    _reject_forbidden_patterns(
        source_dataset, FORBIDDEN_DATASET_PATTERNS, "source_dataset", "banned source dataset"
    )
    source_revision = _require_nonempty_str(record["source_revision"], "source_revision")
    source_license = validate_license(record["source_license"])
    graph_family_id = _require_nonempty_str(record["graph_family_id"], "graph_family_id")

    split = _require_nonempty_str(record["split"], "split").lower()
    if split not in ALLOWED_SPLITS:
        raise ProvenanceValidationError(
            f"Field 'split' must be one of {sorted(ALLOWED_SPLITS)}, got {split!r}."
        )

    teacher_service = _normalize_optional_str(record["teacher_service"], "teacher_service")
    teacher_model = _normalize_optional_str(record["teacher_model"], "teacher_model")
    if teacher_service is not None:
        _reject_forbidden_patterns(
            teacher_service, FORBIDDEN_TEACHER_PATTERNS, "teacher_service", "disallowed teacher family"
        )
    if teacher_model is not None:
        _reject_forbidden_patterns(
            teacher_model, FORBIDDEN_TEACHER_PATTERNS, "teacher_model", "disallowed teacher model"
        )

    prompt_hash = _require_nonempty_str(record["prompt_hash"], "prompt_hash").lower()
    if len(prompt_hash) < 16 or any(ch not in "0123456789abcdef" for ch in prompt_hash):
        raise ProvenanceValidationError(
            f"Field 'prompt_hash' must be a hex digest of at least 16 chars, got {prompt_hash!r}."
        )

    verifier_version = _require_nonempty_str(record["verifier_version"], "verifier_version")
    compile_ok = _validate_optional_bool(record["compile_ok"], "compile_ok", required=require_kernel_metrics)
    correct_4dist = _validate_optional_bool(
        record["correct_4dist"], "correct_4dist", required=require_kernel_metrics
    )
    speedup_tf32_median = _validate_optional_float(
        record["speedup_tf32_median"], "speedup_tf32_median", strictly_positive=True
    )
    speedup_iqr = _validate_optional_float(record["speedup_iqr"], "speedup_iqr", min_value=0.0)
    mem_ratio = _validate_optional_float(record["mem_ratio"], "mem_ratio", strictly_positive=True)
    wc_verdict = _require_nonempty_str(record["wc_verdict"], "wc_verdict").lower()
    retention_reason = _require_nonempty_str(record["retention_reason"], "retention_reason")

    normalized = ProvenanceRecord(
        candidate_id=candidate_id,
        source_dataset=source_dataset,
        source_revision=source_revision,
        source_license=source_license,
        graph_family_id=graph_family_id,
        split=split,
        teacher_service=teacher_service,
        teacher_model=teacher_model,
        prompt_hash=prompt_hash,
        verifier_version=verifier_version,
        compile_ok=compile_ok,
        correct_4dist=correct_4dist,
        speedup_tf32_median=speedup_tf32_median,
        speedup_iqr=speedup_iqr,
        mem_ratio=mem_ratio,
        wc_verdict=wc_verdict,
        retention_reason=retention_reason,
    )
    return normalized.to_dict()


def _extract_provenance_mapping(row: dict[str, Any], line_no: int) -> dict[str, Any]:
    if "provenance" in row and row["provenance"] is not None:
        raw = row["provenance"]
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ProvenanceValidationError(
                    f"Line {line_no}: 'provenance' is invalid JSON string: {exc}"
                ) from exc
        if not isinstance(raw, dict):
            raise ProvenanceValidationError(
                f"Line {line_no}: 'provenance' must be a JSON object, got {type(raw).__name__}."
            )
        return raw
    return row


def validate_dataset_jsonl(
    path: str | Path,
    *,
    require_unique_ids: bool = True,
    require_kernel_metrics: bool = False,
) -> dict[str, Any]:
    """Validate every row of a JSONL dataset against the provenance schema.

    Accepts either flat provenance fields at row top level or a nested ``provenance`` object
    (or JSON-encoded ``provenance`` string). Raises ``ProvenanceValidationError`` on any
    schema, license, or duplicate-ID failure.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset JSONL not found: {file_path}")

    errors: list[str] = []
    seen_ids: set[str] = set()
    prompt_hashes: set[str] = set()
    licenses: Counter[str] = Counter()
    datasets: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    retention_reasons: Counter[str] = Counter()
    total_rows = 0

    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total_rows += 1
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                errors.append(f"Line {line_no}: invalid JSON ({exc})")
                continue
            if not isinstance(row, dict):
                errors.append(f"Line {line_no}: expected JSON object, got {type(row).__name__}")
                continue
            try:
                prov = _extract_provenance_mapping(row, line_no)
                normalized = validate_provenance_record(
                    prov, require_kernel_metrics=require_kernel_metrics
                )
            except ProvenanceValidationError as exc:
                errors.append(f"Line {line_no}: {exc}")
                continue

            cid = normalized["candidate_id"]
            if require_unique_ids and cid in seen_ids:
                errors.append(f"Line {line_no}: duplicate candidate_id {cid!r}")
                continue
            seen_ids.add(cid)
            prompt_hashes.add(normalized["prompt_hash"])
            licenses[normalized["source_license"]] += 1
            datasets[normalized["source_dataset"]] += 1
            splits[normalized["split"]] += 1
            retention_reasons[normalized["retention_reason"]] += 1

    if total_rows == 0:
        raise ProvenanceValidationError(f"Dataset JSONL is empty: {file_path}")

    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... (+{len(errors) - 20} more errors)" if len(errors) > 20 else ""
        raise ProvenanceValidationError(
            f"Provenance validation failed for {file_path} with {len(errors)} error(s):\n{preview}{suffix}"
        )

    return {
        "path": str(file_path),
        "total_rows": total_rows,
        "unique_candidate_ids": len(seen_ids),
        "unique_prompt_hashes": len(prompt_hashes),
        "licenses": dict(sorted(licenses.items())),
        "datasets": dict(sorted(datasets.items())),
        "splits": dict(sorted(splits.items())),
        "retention_reasons": dict(sorted(retention_reasons.items())),
    }


def sample_audit_rows(
    path: str | Path,
    n: int = 100,
    seed: int = 42,
    *,
    output_path: str | Path | None = None,
    validate_all: bool = True,
) -> list[dict[str, Any]]:
    """Deterministically sample up to ``n`` rows from ``path`` for manual judge provenance review."""
    if n <= 0:
        raise ValueError(f"Sample size n must be > 0, got {n}.")
    file_path = Path(path)
    if validate_all:
        validate_dataset_jsonl(file_path)

    rows: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if stripped:
                rows.append(json.loads(stripped))

    rng = random.Random(seed)
    k = min(n, len(rows))
    sampled = rng.sample(rows, k)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for row in sampled:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return sampled


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate or audit-sample competition JSONL provenance.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    val_parser = subparsers.add_parser("validate", help="Validate all rows of a JSONL dataset.")
    val_parser.add_argument("path", type=Path)
    val_parser.add_argument("--require-kernel-metrics", action="store_true")

    sample_parser = subparsers.add_parser("sample", help="Sample N deterministic rows for manual audit.")
    sample_parser.add_argument("path", type=Path)
    sample_parser.add_argument("--n", type=int, default=100)
    sample_parser.add_argument("--seed", type=int, default=42)
    sample_parser.add_argument("--output", type=Path, default=None)

    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "validate":
        summary = validate_dataset_jsonl(
            args.path, require_kernel_metrics=args.require_kernel_metrics
        )
        sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    elif args.command == "sample":
        sampled = sample_audit_rows(args.path, n=args.n, seed=args.seed, output_path=args.output)
        sys.stdout.write(
            json.dumps(
                {
                    "sampled_rows": len(sampled),
                    "seed": args.seed,
                    "output": str(args.output) if args.output else None,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
