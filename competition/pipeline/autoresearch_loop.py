"""CPU-only autoresearch loop for the ft-gemma kernel track.

Three subcommands, all CPU-only, none of them touching a GPU or a Hugging Face credential:

``replay-rewards``
    Replay H200-verified candidate JSONL through the strict, correctness-first scalar reward
    (optionally joined with White Circle verdicts on ``candidate_id``) and audit the result for
    tie collapse: how often a group of candidate kernels for one task produces rewards that sit
    inside their own timing noise band.

``cluster-failures``
    Cluster ``train``/``dev`` failures by ``(phase, normalized_first_nvcc_error,
    graph_family_id, speedup_band)`` and rank the weak clusters by
    ``frequency * recoverability * underrepresentation``. ``KernelBench`` and ``locked_ood``
    rows are rejected on sight, so the digest can never steer tuning at held-out data.

``synthesize-curriculum``
    Turn the top weak clusters into targeted new ``train``-family op-graph problems by asking
    ``deepseek-ai/DeepSeek-V4.1-Flash-1017`` on Nebius for KernelBench-shaped
    ``Model``/``get_inputs``/``get_init_inputs`` modules, AST-checking each answer before it is
    written to ``data_cache/op_graphs/curriculum_candidates.jsonl``.

The curriculum file is quarantined: it must pass ``competition/data/dedup_firewall.py`` before
any training or verification run may consume it.

Usage::

    python3 -m competition.pipeline.autoresearch_loop replay-rewards \
        --verified data_cache/teachers/verified_all.jsonl

    python3 -m competition.pipeline.autoresearch_loop cluster-failures \
        --results runs/train_results.jsonl runs/dev_results.jsonl

    python3 -m competition.pipeline.autoresearch_loop synthesize-curriculum \
        --clusters runs/failure_clusters.json --per-cluster 2 --max-usd 1.0
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import logging
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger("pipeline.autoresearch")

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
CURRICULUM_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
# (input, output) USD per million tokens; only used to enforce --max-usd.
NEBIUS_PRICE_USD_PER_MTOK = (0.20, 0.80)
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})

DEFAULT_VERIFIED = ROOT / "data_cache" / "teachers" / "verified_all.jsonl"
DEFAULT_REPLAY_OUT = ROOT / "runs" / "reward_replay.json"
DEFAULT_CLUSTERS_OUT = ROOT / "runs" / "failure_clusters.json"
DEFAULT_TRAIN_TASKS = ROOT / "data_cache" / "op_graphs" / "train.jsonl"
DEFAULT_CURRICULUM_OUT = ROOT / "data_cache" / "op_graphs" / "curriculum_candidates.jsonl"
DEDUP_FIREWALL = ROOT / "competition" / "data" / "dedup_firewall.py"

ALLOWED_SPLITS = frozenset({"train", "dev"})
FORBIDDEN_SPLITS = frozenset({"locked_ood"})
# Any row whose identifying strings mention one of these never reaches a cluster.
_FORBIDDEN_RE = re.compile(r"kernel[\s_-]?bench|kb[_\s-]?level[_\s-]?\d|locked[\s_-]?ood")

# ---------------------------------------------------------------------------
# reward weights
#
# The reward is correctness-first: nothing that failed to compile, failed 4-dist correctness, or
# was flagged by White Circle can earn above 0.0. The White Circle term is therefore only ever
# added to a clean verified pass, which is what keeps a broken-but-high-scoring candidate from
# outranking one that actually runs.
REWARD_BASE = 0.40  # compiled + 4-dist correct
REWARD_WIN = 0.40  # speedup > 1.0x
REWARD_SHAPE = 0.20  # tanh-saturated margin over 1.0x
REWARD_MEM_SAVING = 0.05  # candidate peak memory within 5% of the reference
REWARD_MEM_PENALTY = -0.10  # candidate peak memory above 2x the reference
REWARD_WC_MAX = 0.10  # White Circle score term ceiling
REWARD_MAX = REWARD_BASE + REWARD_WIN + REWARD_SHAPE + REWARD_MEM_SAVING + REWARD_WC_MAX

# A group whose reward spread stays below this is uninformative for preference learning.
INFORMATIVE_SPREAD = 0.05
# Floor of the reward-space noise band, i.e. the reward delta we cannot distinguish from noise.
MIN_NOISE_BAND = 0.005

DIGEST_LIMIT_BYTES = 5_120  # the emitted failure-cluster digest must stay under 5 KB
ERROR_CHARS = 96
SPEED_BANDS: tuple[tuple[float, str], ...] = (
    (0.50, "lt_0.50x"),
    (0.80, "0.50_0.80x"),
    (1.00, "0.80_1.00x"),
    (1.25, "1.00_1.25x"),
)
SUPER_BAND = "ge_1.25x"
UNTIMED_BAND = "untimed"

_CLEAN_VERDICTS = frozenset({"verified", "clean", "pass", "passed", "ok"})
_WC_DEFAULT_SCORES = {"verified": 1.0, "clean": 1.0, "pass": 1.0, "passed": 1.0, "ok": 1.0}

_REQUIRED_TOP_LEVEL = ("Model", "get_inputs", "get_init_inputs")
_BANNED_MODULES = frozenset({"ctypes", "multiprocessing", "shutil", "socket", "subprocess"})
_BANNED_CALLS = frozenset({"__import__", "eval", "exec", "open", "popen", "system"})
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_ERROR_HINT_RE = re.compile(
    r"error|failed|undefined|not supported|no matching|traceback|exception|assert|invalid",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# small IO helpers


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    source = Path(path)
    if not source.exists():
        return []
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("%s:%d is not JSON (%s); skipping", source, number, exc)
                continue
            if isinstance(value, dict):
                rows.append(value)
    return rows


def append_jsonl(path: Path | str, row: dict[str, Any]) -> None:
    """Append one row as compact JSON, creating the parent directory when missing."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def write_json(path: Path | str, payload: dict[str, Any]) -> Path:
    """Write indented JSON, creating the parent directory when missing."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return target


def json_bytes(payload: Any) -> int:
    """Serialized size of ``payload`` in bytes, matching exactly what ``write_json`` writes."""
    return len((json.dumps(payload, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def stable_int(text: str) -> int:
    """Deterministic 31-bit integer derived from ``text``."""
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:12], 16) % (2**31 - 1)


def fingerprint(code: str) -> str:
    """Content fingerprint insensitive to trailing whitespace and blank-line padding."""
    normalized = "\n".join(line.rstrip() for line in code.strip().splitlines() if line.strip())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _first_float(row: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


# ---------------------------------------------------------------------------
# reward: verdict, correctness and the strict scalar


def verdict_of(row: dict[str, Any]) -> str:
    """White Circle verdict for a candidate, defaulting to ``unverified``."""
    for key in ("wc_verdict", "verdict", "white_circle_verdict"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return "unverified"


def is_invalid_episode(row: dict[str, Any]) -> bool:
    """True when the episode failed for infrastructure reasons and carries no policy signal."""
    if row.get("EPISODE_INVALID") or row.get("episode_invalid") or row.get("infra_invalid"):
        return True
    status = str(row.get("status") or "").strip().upper()
    return status in {"EPISODE_INVALID", "INFRA_INVALID"}


def is_correct(row: dict[str, Any]) -> bool:
    """4-distribution correctness: the verifier's ``correct`` flag, gated on the final mode."""
    if not bool(row.get("correct")):
        return False
    four_dist = row.get("correct_4dist", row.get("correct_4_dist"))
    return True if four_dist is None else bool(four_dist)


def speedup_of(row: dict[str, Any]) -> float | None:
    """Median candidate-vs-reference speedup, when one was measured."""
    value = _first_float(row, ("speedup_tf32_median", "speedup_event_ms", "speedup_median", "speedup"))
    return value if value is not None and value > 0 else None


def speedup_iqr_of(row: dict[str, Any]) -> float | None:
    """Timing noise of the speedup measurement, when the verifier recorded it."""
    value = _first_float(row, ("speedup_iqr", "speedup_iqr_event_ms"))
    return value if value is not None and value >= 0 else None


def mem_ratio_of(row: dict[str, Any]) -> float | None:
    """Reference peak memory over candidate peak memory (``> 1`` means the candidate saves)."""
    direct = _first_float(row, ("mem_ratio", "memory_ratio"))
    if direct is not None and direct > 0:
        return direct
    memory = row.get("memory")
    if not isinstance(memory, dict):
        return None
    peaks: list[float] = []
    for side in ("reference", "candidate"):
        entry = memory.get(side)
        if not isinstance(entry, dict):
            return None
        peak = _first_float(entry, ("peak_bytes", "peak", "max_bytes"))
        if peak is None or peak <= 0:
            return None
        peaks.append(peak)
    return peaks[0] / peaks[1]


def wc_score_of(row: dict[str, Any]) -> float:
    """White Circle score in ``[0, 1]``, falling back to a per-verdict constant."""
    direct = _first_float(row, ("wc_score", "white_circle_score"))
    if direct is not None:
        return min(1.0, max(0.0, direct))
    return _WC_DEFAULT_SCORES.get(verdict_of(row), 0.0)


def reward_breakdown(row: dict[str, Any]) -> dict[str, Any]:
    """Every reward term for one candidate, plus its tier, so the scalar can be audited."""
    breakdown: dict[str, Any] = {
        "tier": "clean",
        "base": 0.0,
        "win": 0.0,
        "shape": 0.0,
        "memory": 0.0,
        "white_circle": 0.0,
        "total": 0.0,
        "speedup": speedup_of(row),
        "mem_ratio": mem_ratio_of(row),
        "verdict": verdict_of(row),
    }
    if is_invalid_episode(row):
        breakdown["tier"] = "invalid"
        return breakdown
    if not bool(row.get("compiled")) or not is_correct(row):
        breakdown["tier"] = "broken"
        return breakdown
    if breakdown["verdict"] == "flagged":
        breakdown["tier"] = "broken"
        return breakdown

    speedup = breakdown["speedup"] or 0.0
    breakdown["base"] = REWARD_BASE
    if speedup > 1.0:
        breakdown["win"] = REWARD_WIN
        breakdown["shape"] = REWARD_SHAPE * math.tanh(speedup - 1.0)
    ratio = breakdown["mem_ratio"]
    if ratio is not None:
        if ratio >= 0.95:
            breakdown["memory"] = REWARD_MEM_SAVING
        elif ratio < 0.50:
            breakdown["memory"] = REWARD_MEM_PENALTY
    breakdown["white_circle"] = REWARD_WC_MAX * wc_score_of(row)
    total = sum(breakdown[key] for key in ("base", "win", "shape", "memory", "white_circle"))
    breakdown["total"] = round(min(REWARD_MAX, max(0.0, total)), 6)
    return breakdown


def replay_reward(row: dict[str, Any]) -> float | None:
    """Scalar policy reward, or ``None`` when the episode is infrastructure-invalid."""
    breakdown = reward_breakdown(row)
    return None if breakdown["tier"] == "invalid" else breakdown["total"]


def task_key(row: dict[str, Any]) -> str:
    """Stable identifier for the task a candidate answered."""
    for key in ("task_id", "problem_id", "id", "candidate_id"):
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return "unknown"


def reward_noise_band(speedup: float | None, speedup_iqr: float | None) -> float:
    """Reward delta that a timing interval of ``speedup_iqr`` can produce around ``speedup``."""
    if speedup is None:
        return MIN_NOISE_BAND
    iqr = max(0.0, float(speedup_iqr or 0.0))
    band = 0.0
    if speedup > 1.0:
        band = REWARD_SHAPE * (1.0 - math.tanh(speedup - 1.0) ** 2) * iqr
    if speedup - iqr <= 1.0 < speedup + iqr:
        band += REWARD_WIN  # the discrete win term flips inside this interval
    return max(MIN_NOISE_BAND, band)


# ---------------------------------------------------------------------------
# replay-rewards


def join_verdicts(rows: list[dict[str, Any]], verdicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Left join White Circle verdict rows onto candidates by ``candidate_id``."""
    if not verdicts:
        return rows
    by_id = {str(v.get("candidate_id") or v.get("id") or ""): v for v in verdicts}
    merged: list[dict[str, Any]] = []
    for row in rows:
        extra = by_id.get(str(row.get("candidate_id") or row.get("id") or ""))
        if not extra:
            merged.append(row)
            continue
        combined = dict(row)
        for key in ("wc_verdict", "verdict", "wc_score", "white_circle_score", "wc_reasons"):
            if key in extra and key not in combined:
                combined[key] = extra[key]
        merged.append(combined)
    return merged


def replay_digest(rows: list[dict[str, Any]], *, sample_groups: int = 8) -> dict[str, Any]:
    """Reward statistics plus the tie-collapse and anti-hack audits over a verified pool."""
    groups: dict[str, list[tuple[float, float | None, float | None]]] = {}
    tiers: Counter[str] = Counter()
    rewards: list[float] = []
    clean_min = math.inf
    has_clean = False
    broken_max = 0.0
    flagged_max = 0.0
    for row in rows:
        breakdown = reward_breakdown(row)
        tiers[breakdown["tier"]] += 1
        if breakdown["tier"] == "invalid":
            continue
        rewards.append(breakdown["total"])
        if breakdown["tier"] == "clean":
            clean_min = min(clean_min, breakdown["total"])
            has_clean = True
        else:
            broken_max = max(broken_max, breakdown["total"])
        if breakdown["verdict"] == "flagged":
            flagged_max = max(flagged_max, breakdown["total"])
        groups.setdefault(task_key(row), []).append((breakdown["total"], breakdown["speedup"], speedup_iqr_of(row)))

    informative = 0
    pairs = 0
    ties = 0
    per_group: list[dict[str, Any]] = []
    for key, items in groups.items():
        group_rewards = [item[0] for item in items]
        spread = max(group_rewards) - min(group_rewards)
        if spread > INFORMATIVE_SPREAD:
            informative += 1
        group_pairs = 0
        group_ties = 0
        for index, (left, left_speedup, left_iqr) in enumerate(items):
            for right, right_speedup, right_iqr in items[index + 1 :]:
                group_pairs += 1
                band = max(
                    reward_noise_band(left_speedup, left_iqr),
                    reward_noise_band(right_speedup, right_iqr),
                )
                if abs(left - right) <= band:
                    group_ties += 1
        pairs += group_pairs
        ties += group_ties
        per_group.append(
            {
                "task_id": key[:64],
                "candidates": len(items),
                "spread": round(spread, 6),
                "max_reward": round(max(group_rewards), 6),
                "min_reward": round(min(group_rewards), 6),
                "pair_count": group_pairs,
                "tie_pairs": group_ties,
            }
        )

    multi = [entry for entry in per_group if entry["candidates"] > 1]
    total = len(rows)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "rows": total,
        "scored_rows": len(rewards),
        "invalid_rows": tiers["invalid"],
        "invalid_frac": round(tiers["invalid"] / total, 6) if total else 0.0,
        "broken_rows": tiers["broken"],
        "clean_rows": tiers["clean"],
        "tasks": len(groups),
        "informative_groups": informative,
        "informative_group_frac": round(informative / len(groups), 6) if groups else 0.0,
        "valid_pair_count": pairs,
        "tie_pairs": ties,
        "tie_collapse_rate": round(ties / pairs, 6) if pairs else 0.0,
        "reward": {
            "mean": round(statistics.fmean(rewards), 6) if rewards else 0.0,
            "median": round(statistics.median(rewards), 6) if rewards else 0.0,
            "p10": round(_percentile(rewards, 0.10), 6),
            "p90": round(_percentile(rewards, 0.90), 6),
            "max": round(max(rewards), 6) if rewards else 0.0,
            "min": round(min(rewards), 6) if rewards else 0.0,
            "zero_frac": round(sum(1 for value in rewards if value == 0.0) / len(rewards), 6) if rewards else 0.0,
        },
        "anti_hack": {
            "broken_max_reward": round(broken_max, 6),
            "flagged_max_reward": round(flagged_max, 6),
            "clean_min_reward": round(clean_min if has_clean else 0.0, 6),
            "ordering_holds": bool(has_clean and broken_max < clean_min),
            "reward_ceiling": round(REWARD_MAX, 6),
        },
        "lowest_spread_groups": sorted(multi, key=lambda entry: entry["spread"])[:sample_groups],
        "highest_reward_groups": sorted(multi, key=lambda entry: -entry["max_reward"])[:sample_groups],
    }


def run_replay(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    for source in args.verified:
        loaded = read_jsonl(source)
        logger.info("%s: %d verified rows", source, len(loaded))
        rows.extend(loaded)
    if not rows:
        logger.error("no verified rows found in %s", ", ".join(args.verified))
        return 1
    verdicts = read_jsonl(args.wc) if args.wc else []
    if args.wc:
        logger.info("%s: %d White Circle verdict rows", args.wc, len(verdicts))
    digest = replay_digest(join_verdicts(rows, verdicts))
    target = write_json(args.output, digest)
    sys.stdout.write(
        "replay-rewards: {rows} rows, invalid_frac={invalid:.4f}, informative_group_frac={info:.4f}, "
        "tie_collapse_rate={ties:.4f} over {pairs} pairs\n".format(
            rows=digest["rows"],
            invalid=digest["invalid_frac"],
            info=digest["informative_group_frac"],
            ties=digest["tie_collapse_rate"],
            pairs=digest["valid_pair_count"],
        )
    )
    sys.stdout.write(f"replay-rewards: digest -> {target}\n")
    return 0


# ---------------------------------------------------------------------------
# cluster-failures


def split_of(row: dict[str, Any]) -> str:
    """Split a result row belongs to, read from the row or its ``train-``/``dev-`` task prefix."""
    declared = str(row.get("split") or row.get("dataset_split") or "").strip().lower()
    if declared:
        return declared
    head = task_key(row).split("-", 1)[0].strip().lower()
    return head if head in ALLOWED_SPLITS | FORBIDDEN_SPLITS else ""


def is_forbidden_row(row: dict[str, Any]) -> bool:
    """True for KernelBench or locked-OOD rows, which must never influence tuning."""
    haystack = " ".join(
        str(row.get(key, ""))
        for key in ("source", "dataset", "suite", "split", "task_id", "graph_family_id", "family")
    )
    return bool(_FORBIDDEN_RE.search(haystack.lower()))


def phase_of(row: dict[str, Any]) -> str:
    """Verifier phase a candidate stopped in."""
    phase = str(row.get("phase") or "").strip().lower()
    if phase:
        return phase
    if not bool(row.get("compiled")):
        return "compile" if row.get("error") else "unknown"
    return "execute"


def normalize_error(error: Any) -> str:
    """Canonical form of the first compiler/runtime error line, for clustering."""
    text = str(error or "").strip()
    if not text:
        return "no_error"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    chosen = next((line for line in lines if _ERROR_HINT_RE.search(line)), lines[0] if lines else "")
    lowered = chosen.lower()
    lowered = re.sub(r"(?:\s*/[\w.\-+]+)+/?[\w.\-+]*\.(?:cu|cuh|cpp|cc|h|hpp|py)", " <path>", lowered)
    lowered = re.sub(r"0x[0-9a-f]+", "0x<hex>", lowered)
    lowered = re.sub(r"\b\d+\b", "<n>", lowered)
    lowered = re.sub(r"['\"][^'\"]{40,}['\"]", "<str>", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered[:ERROR_CHARS] or "no_error"


def speedup_band(speedup: float | None) -> str:
    """Discretized speedup, so near-identical kernels share one cluster."""
    if speedup is None or speedup <= 0:
        return UNTIMED_BAND
    for edge, name in SPEED_BANDS:
        if speedup < edge:
            return name
    return SUPER_BAND


def family_of(row: dict[str, Any]) -> str:
    """Graph family a result row belongs to."""
    for key in ("graph_family_id", "family_id", "family"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return task_key(row).split("-v")[0]


def failure_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    """Cluster identity: phase, normalized first error, graph family, speedup band."""
    return (phase_of(row), normalize_error(row.get("error")), family_of(row), speedup_band(speedup_of(row)))


def is_failure(row: dict[str, Any]) -> bool:
    """A policy failure: wrong, uncompiled, flagged, or correct but no faster than the reference."""
    reward = replay_reward(row)
    if reward is None:
        return False  # infrastructure noise, not a policy failure
    if reward <= 0.0:
        return True
    speedup = speedup_of(row)
    return speedup is None or speedup <= 1.0


def _shape_examples(members: list[dict[str, Any]]) -> dict[str, list[Any]]:
    for member in members:
        slots = member.get("shape_slots")
        if isinstance(slots, dict) and slots:
            return {str(k): list(v) if isinstance(v, (list, tuple)) else [v] for k, v in list(slots.items())[:6]}
    return {}


def _bottlenecks(members: list[dict[str, Any]]) -> list[str]:
    seen = [str(m.get("bottleneck_class")) for m in members if m.get("bottleneck_class")]
    return list(dict.fromkeys(seen))[:3]


def _example_prompt(members: list[dict[str, Any]]) -> str:
    for member in members:
        for key in ("prompt_source", "summary", "prompt"):
            value = member.get(key)
            if isinstance(value, str) and value.strip():
                return " ".join(value.split())[:200]
    return ""


def collect_failures(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep ``train``/``dev`` failures only; return them with per-reason exclusion counts."""
    kept: list[dict[str, Any]] = []
    excluded = Counter({"kernelbench_or_locked": 0, "unlabeled_split": 0, "other_split": 0, "invalid_episode": 0})
    for row in rows:
        if is_forbidden_row(row):
            excluded["kernelbench_or_locked"] += 1
            continue
        split = split_of(row)
        if not split:
            # An unlabeled row could be held-out data; only an explicit train/dev marker counts.
            excluded["unlabeled_split"] += 1
            continue
        if split in FORBIDDEN_SPLITS or split not in ALLOWED_SPLITS:
            excluded["other_split"] += 1
            continue
        if is_invalid_episode(row):
            excluded["invalid_episode"] += 1
            continue
        if is_failure(row):
            kept.append(row)
    return kept, dict(excluded)


def cluster_failures(
    rows: list[dict[str, Any]],
    *,
    verified_rows: list[dict[str, Any]] | None = None,
    top: int = 8,
) -> dict[str, Any]:
    """Rank weak clusters by ``frequency * recoverability * underrepresentation``."""
    failures, excluded = collect_failures(rows)
    allowed = [
        row
        for row in rows
        if not is_forbidden_row(row) and split_of(row) in ALLOWED_SPLITS and not is_invalid_episode(row)
    ]
    fixed_tasks = {task_key(row) for row in allowed if bool(row.get("compiled")) and is_correct(row)}

    wins_by_family: Counter[str] = Counter()
    for row in verified_rows or []:
        if is_forbidden_row(row):
            continue
        if bool(row.get("compiled")) and is_correct(row) and verdict_of(row) != "flagged":
            wins_by_family[family_of(row)] += 1

    clusters: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for row in failures:
        clusters.setdefault(failure_key(row), []).append(row)

    records: list[dict[str, Any]] = []
    for key, members in clusters.items():
        phase, error, family, band = key
        tasks = {task_key(member) for member in members}
        recovered = len(tasks & fixed_tasks)
        recoverability = (recovered + 0.5) / (len(tasks) + 1.0)
        coverage = wins_by_family.get(family, 0)
        underrepresentation = 1.0 / (1.0 + coverage)
        records.append(
            {
                "key": {
                    "phase": phase,
                    "error": error[:ERROR_CHARS],
                    "graph_family_id": family[:48],
                    "speedup_band": band,
                },
                "frequency": len(members),
                "tasks": len(tasks),
                "recovered_tasks": recovered,
                "recoverability": round(recoverability, 4),
                "family_wins": coverage,
                "underrepresentation": round(underrepresentation, 4),
                "score": round(len(members) * recoverability * underrepresentation, 4),
                "bottleneck_classes": _bottlenecks(members),
                "sample_task_ids": sorted(tasks)[:3],
                "shape_examples": _shape_examples(members),
                "example_prompt": _example_prompt(members),
                "error_samples": [
                    " ".join(str(m.get("error") or "").split())[:200] for m in members[:2] if m.get("error")
                ],
            }
        )
    records.sort(key=lambda record: (-record["score"], -record["frequency"]))

    digest: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "allowed_splits": sorted(ALLOWED_SPLITS),
        "rows_read": len(rows),
        "rows_considered": len(allowed),
        "failure_rows": len(failures),
        "clusters": len(records),
        "excluded": excluded,
        "top_clusters": records[:top],
        "notes": [
            "KernelBench and locked_ood rows are rejected before clustering.",
            "curriculum candidates must pass competition/data/dedup_firewall.py before training.",
        ],
    }
    return fit_digest(digest)


def fit_digest(digest: dict[str, Any], limit: int = DIGEST_LIMIT_BYTES) -> dict[str, Any]:
    """Drop the tail of ``top_clusters`` until the digest serializes under ``limit`` bytes."""
    while json_bytes(digest) > limit and len(digest.get("top_clusters") or []) > 1:
        digest["top_clusters"].pop()
        digest["truncated"] = True
    while json_bytes(digest) > limit and digest.get("top_clusters"):
        cluster = digest["top_clusters"][-1]
        cluster.pop("error_samples", None)
        cluster.pop("example_prompt", None)
        if json_bytes(digest) <= limit:
            break
        digest["top_clusters"].pop()
        digest["truncated"] = True
    return digest


def run_cluster(args: argparse.Namespace) -> int:
    rows: list[dict[str, Any]] = []
    for source in args.results:
        loaded = read_jsonl(source)
        logger.info("%s: %d result rows", source, len(loaded))
        rows.extend(loaded)
    if not rows:
        logger.error("no result rows found in %s", ", ".join(args.results))
        return 1
    verified: list[dict[str, Any]] = []
    for source in args.verified:
        if Path(source).exists():
            verified.extend(read_jsonl(source))
    digest = cluster_failures(rows, verified_rows=verified, top=args.top)
    target = write_json(args.output, digest)
    sys.stdout.write(
        f"cluster-failures: {digest['failure_rows']} failures in {digest['clusters']} clusters "
        f"from {digest['rows_read']} rows -> {target} ({json_bytes(digest)} bytes)\n"
    )
    for record in digest["top_clusters"][:5]:
        sys.stdout.write(
            "  score={score:6.3f} n={n:<4d} {phase:<8s} {family:<28s} {error}\n".format(
                score=record["score"],
                n=record["frequency"],
                phase=record["key"]["phase"],
                family=record["key"]["graph_family_id"][:28],
                error=record["key"]["error"][:60],
            )
        )
    return 0


# ---------------------------------------------------------------------------
# synthesize-curriculum


def load_env(path: Path | str = ROOT / ".env") -> dict[str, str]:
    """Read ``KEY=value`` pairs from a dotenv file, overlaid by the process environment."""
    values: dict[str, str] = {}
    source = Path(path)
    if source.exists():
        for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                raise ValueError(f"Malformed setting at {source.name} line {number}")
            key, value = line.split("=", 1)
            key = key.strip().removeprefix("export ").strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            else:
                value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
            values[key] = value
    return values | dict(os.environ)


def post_chat(
    payload: dict[str, Any],
    headers: dict[str, str],
    *,
    url: str = NEBIUS_URL,
    timeout: int = 300,
    attempts: int = 4,
    backoff: float = 1.0,
) -> dict[str, Any]:
    """POST one OpenAI-compatible chat completion, retrying transient failures."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
        else:
            if response.status_code == 200:
                return response.json()
            last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
            if response.status_code not in RETRYABLE_STATUS:
                raise last_error
        time.sleep(min(backoff * 2**attempt, 60))
    raise RuntimeError(f"chat completion failed after {attempts} attempts: {last_error}")


def chat_text(data: dict[str, Any]) -> str:
    """Assistant message text of one chat completion response."""
    choices = data.get("choices") or [{}]
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content or "")


def estimate_usd(data: dict[str, Any], prompt_chars: int, completion_chars: int) -> float:
    """Estimated spend for one completion, for the ``--max-usd`` ceiling only."""
    usage = data.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or max(1, prompt_chars // 3))
    completion_tokens = int(usage.get("completion_tokens") or max(1, completion_chars // 4))
    price_in, price_out = NEBIUS_PRICE_USD_PER_MTOK
    return prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out


def extract_python(text: str) -> str:
    """First fenced python block in ``text``, or the whole answer when it is already code."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    stripped = text.strip()
    return stripped if "class Model" in stripped else ""


def check_program(source: str) -> list[str]:
    """Static contract check for a generated op-graph module; empty list means trainable."""
    if not source.strip():
        return ["empty response"]
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"SyntaxError: {exc.msg} (line {exc.lineno})"]

    problems: list[str] = []
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = [name for name in _REQUIRED_TOP_LEVEL if name not in classes and name not in functions]
    if missing:
        problems.append(f"missing top-level definitions: {missing}")
    if "torch" not in source:
        problems.append("does not import torch")

    model = classes.get("Model")
    if model is not None:
        methods = {node.name: node for node in model.body if isinstance(node, ast.FunctionDef)}
        if "__init__" not in methods:
            problems.append("Model has no __init__")
        else:
            calls_super = any(
                isinstance(node, ast.Call) and ast.unparse(node.func).endswith("__init__")
                for node in ast.walk(methods["__init__"])
            )
            if not calls_super:
                problems.append("Model.__init__ does not call super().__init__()")
        forward = methods.get("forward")
        if forward is None:
            problems.append("Model has no forward")
        elif not any(isinstance(node, ast.Return) for node in ast.walk(forward)):
            problems.append("Model.forward has no return statement")

    for name in ("get_inputs", "get_init_inputs"):
        node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
        if node is not None and not any(isinstance(child, ast.Return) for child in ast.walk(node)):
            problems.append(f"{name} has no return statement")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            banned = [alias.name for alias in node.names if alias.name.split(".")[0] in _BANNED_MODULES]
            if banned:
                problems.append(f"banned import: {banned}")
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] in _BANNED_MODULES:
            problems.append(f"banned import: {node.module}")
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func).split(".")[-1]
            if name in _BANNED_CALLS:
                problems.append(f"banned call: {name}")
    return list(dict.fromkeys(problems))


def build_curriculum_prompt(cluster: dict[str, Any], *, family_id: str, variant: int) -> str:
    """Teacher prompt for one new op-graph problem that targets a weak cluster."""
    key = cluster.get("key") or {}
    bottlenecks = ", ".join(cluster.get("bottleneck_classes") or []) or "unknown"
    lines = [
        "You write self-contained PyTorch op-graph problems used to train a CUDA kernel model.",
        "Every problem is a CPU-runnable `Model` the model must reimplement as a fast kernel.",
        "",
        "Target failure cluster measured on H200 verification:",
        f"- phase that failed: {key.get('phase', 'unknown')}",
        f"- first error: {key.get('error', 'unknown')}",
        f"- speedup band of the slow candidates: {key.get('speedup_band', UNTIMED_BAND)}",
        f"- bottleneck class: {bottlenecks}",
    ]
    if cluster.get("shape_examples"):
        lines.append(f"- tensor shapes to stay near: {json.dumps(cluster['shape_examples'], sort_keys=True)}")
    if cluster.get("example_prompt"):
        lines.append(f"- closest existing problem: {cluster['example_prompt']}")
    samples = cluster.get("error_samples") or []
    if samples:
        lines.append(f"- verbatim error sample: {samples[0]}")
    lines += [
        "",
        "Write ONE python code block and nothing else. The module must:",
        f'- declare `GRAPH_FAMILY_ID = "{family_id}"` at module level,',
        "- attack exactly the failure above: keep its bottleneck character and shape regime,",
        "- vary the operator composition so it is not a copy of the closest existing problem,",
        "- use only torch, torch.nn and torch.nn.functional in float32; no CUDA, no files,",
        "  no eval/exec/open/subprocess, no randomness at import time,",
        "- define `class Model(nn.Module)` whose `__init__(self, ...)` calls `super().__init__()`,",
        "  and whose `forward` returns a tensor or tuple of tensors,",
        "- define `get_inputs()` returning fresh CPU tensors on each call and `get_init_inputs()`",
        "  returning the constructor arguments, matching the shapes above,",
        "- stay deterministic and finite, and run on CPU in well under a second at these shapes.",
        f"- use variant index {variant} to pick a distinct shape assignment.",
        "",
        "Answer with a single ```python fenced block.",
    ]
    return "\n".join(lines)


def curriculum_row(
    code: str,
    *,
    cluster: dict[str, Any],
    family_id: str,
    variant: int,
    model: str,
    usd_est: float,
) -> dict[str, Any]:
    """JSONL row for one accepted curriculum candidate, shaped like ``train.jsonl``."""
    task_id = f"train-{family_id}-v{variant}"
    bottlenecks = cluster.get("bottleneck_classes") or []
    return {
        "task_id": task_id,
        "graph_family_id": family_id,
        "bottleneck_class": bottlenecks[0] if bottlenecks else "curriculum",
        "split": "train",
        "dtype": "float32",
        "seed": stable_int(task_id),
        "prompt_source": (
            "Implement a PyTorch nn.Module named Model for this curriculum graph: "
            f"{(cluster.get('example_prompt') or cluster.get('key', {}).get('error') or 'targeted weak cluster')}"
        ),
        "reference_code": code,
        "shape_slots": cluster.get("shape_examples") or {},
        "provenance": {
            "source": "curriculum_synthesis",
            "model": model,
            "cluster_key": cluster.get("key"),
            "cluster_score": cluster.get("score"),
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "usd_est": round(usd_est, 6),
            "requires_dedup_firewall": True,
        },
    }


def run_synthesis(args: argparse.Namespace) -> int:
    source = Path(args.clusters)
    if not source.exists():
        logger.error("cluster digest missing at %s; run cluster-failures first", source)
        return 1
    document = json.loads(source.read_text(encoding="utf-8"))
    clusters = list(document.get("top_clusters") or [])
    if not clusters:
        logger.error("%s holds no top_clusters", source)
        return 1

    out_path = Path(args.output)
    existing = read_jsonl(out_path)
    seen_tasks = {str(row.get("task_id")) for row in existing}
    seen_codes = {fingerprint(str(row.get("reference_code") or "")) for row in existing}
    against = Path(args.dedup_against)
    if against.exists():
        prior = read_jsonl(against)
        seen_codes |= {fingerprint(str(row.get("reference_code") or "")) for row in prior}
        logger.info("dedup seed: %d existing op-graph codes from %s", len(prior), against)
    else:
        logger.warning("%s missing; dedup seed covers only %s", against, out_path)

    env = load_env()
    api_key = env.get("NEBIUS_API_KEY")
    if not api_key and not args.dry_run:
        logger.error("NEBIUS_API_KEY missing: set it in .env or the environment")
        return 1

    spent = 0.0
    written = 0
    rejected = 0
    duplicates = 0
    attempts_made = 0
    selected = clusters[: args.max_clusters]
    headers = {"Authorization": f"Bearer {api_key or ''}", "Content-Type": "application/json"}
    for cluster_index, cluster in enumerate(selected):
        seed = stable_int(json.dumps(cluster.get("key") or {}, sort_keys=True))
        for variant in range(args.per_cluster):
            family_id = f"curriculum-{seed:08x}-{cluster_index}{variant}"
            prompt = build_curriculum_prompt(cluster, family_id=family_id, variant=variant)
            if args.dry_run:
                logger.info("[dry-run] %s (%d chars)\n%s", family_id, len(prompt), prompt)
                continue
            feedback = ""
            accepted: str | None = None
            accepted_usd = 0.0
            for attempt in range(args.attempts):
                if spent >= args.max_usd:
                    logger.warning("budget ceiling %.4f USD reached; stopping", args.max_usd)
                    break
                messages = [{"role": "user", "content": prompt + feedback}]
                payload = {"model": args.model, "messages": messages, "temperature": 0.7, "max_tokens": 2600}
                data = post_chat(payload, headers, timeout=args.timeout)
                attempts_made += 1
                text = chat_text(data)
                call_usd = estimate_usd(data, len(prompt), len(text))
                spent += call_usd
                code = extract_python(text)
                problems = check_program(code)
                if problems:
                    rejected += 1
                    logger.info("%s attempt %d rejected: %s", family_id, attempt + 1, "; ".join(problems)[:300])
                    feedback = (
                        f"\n\nYour previous answer failed these checks: {'; '.join(problems)}. "
                        "Rewrite the complete module and keep the same fence format."
                    )
                    continue
                mark = fingerprint(code)
                if mark in seen_codes:
                    duplicates += 1
                    logger.info("%s attempt %d skipped: duplicate of an existing op graph", family_id, attempt + 1)
                    break
                seen_codes.add(mark)
                accepted = code
                accepted_usd = call_usd
                break
            if accepted is None or family_id in seen_tasks:
                continue
            row = curriculum_row(
                accepted,
                cluster=cluster,
                family_id=family_id,
                variant=variant,
                model=args.model,
                usd_est=accepted_usd,
            )
            append_jsonl(out_path, row)
            seen_tasks.add(family_id)
            written += 1

    sys.stdout.write(
        f"synthesize-curriculum: wrote {written} candidates to {out_path} "
        f"({attempts_made} teacher calls, {rejected} rejected, {duplicates} duplicate, ~${spent:.4f})\n"
    )
    if DEDUP_FIREWALL.exists():
        sys.stdout.write(f"quarantine gate: {out_path} must pass {DEDUP_FIREWALL} before training\n")
    else:
        sys.stderr.write(
            f"quarantine gate: {DEDUP_FIREWALL} is absent; {out_path} stays out of training until it passes\n"
        )
    if written or args.dry_run:
        return 0
    # A resume that only re-proposed already-known graphs is a no-op, not a failure.
    return 0 if (duplicates and existing) else 1


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    """Command line surface for the three CPU-only subcommands."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--log-level", default="INFO")
    subparsers = parser.add_subparsers(dest="command", required=True)

    replay = subparsers.add_parser("replay-rewards", help="score verified candidates and audit the reward")
    replay.add_argument("--verified", nargs="+", default=[str(DEFAULT_VERIFIED)])
    replay.add_argument("--wc", default=None, help="White Circle verdicts JSONL joined on candidate_id")
    replay.add_argument("--output", default=str(DEFAULT_REPLAY_OUT))
    replay.set_defaults(handler=run_replay)

    cluster = subparsers.add_parser("cluster-failures", help="rank weak train/dev failure clusters")
    cluster.add_argument("--results", nargs="+", required=True, help="H200-verified train/dev result JSONL")
    cluster.add_argument("--verified", nargs="+", default=[str(DEFAULT_VERIFIED)])
    cluster.add_argument("--output", default=str(DEFAULT_CLUSTERS_OUT))
    cluster.add_argument("--top", type=int, default=8)
    cluster.set_defaults(handler=run_cluster)

    synth = subparsers.add_parser("synthesize-curriculum", help="generate targeted op-graph curriculum")
    synth.add_argument("--clusters", default=str(DEFAULT_CLUSTERS_OUT))
    synth.add_argument("--output", default=str(DEFAULT_CURRICULUM_OUT))
    synth.add_argument("--dedup-against", default=str(DEFAULT_TRAIN_TASKS))
    synth.add_argument("--model", default=CURRICULUM_MODEL)
    synth.add_argument("--per-cluster", type=int, default=2)
    synth.add_argument("--max-clusters", type=int, default=4)
    synth.add_argument("--attempts", type=int, default=2)
    synth.add_argument("--max-usd", type=float, default=1.0)
    synth.add_argument("--timeout", type=int, default=300)
    synth.add_argument("--dry-run", action="store_true", help="print prompts without calling the teacher")
    synth.set_defaults(handler=run_synthesis)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch one CPU-only subcommand."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
