"""Build Halo SMPO contrastive preference pairs from H200-retimed candidates and White Circle verdicts.

Reads H200-retimed candidate pools (grouped by ``task_id`` or ``prompt_hash``), joins White Circle
``wc_verdict`` / ``wc_score`` strictly by ``candidate_id`` when provided separately, enforces
IQR-band speedup separation and length matching, optionally mixes ~15% clean general-capability
preference pairs, and emits exact Halo SMPO JSONL rows (``prompt``, ``chosen``, ``rejected``,
``provenance``) plus summary statistics.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import logging
import random
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition.prompts import format_kernel_answer  # noqa: E402

logger = logging.getLogger("competition.smpo_pairs")

DEFAULT_OUTPUT_PATH = ROOT / "data_cache" / "smpo" / "train.jsonl"
DEFAULT_STATS_PATH = ROOT / "data_cache" / "smpo" / "stats.json"

MIN_SPEEDUP_GAP = 0.08
MIN_CUSTOM_FRACTION = 0.10
SPEEDUP_BUCKET_EDGES = (0.8, 1.0, 1.25, 2.0)
MAX_LENGTH_DIFF_RATIO = 0.65
DEFAULT_GENERAL_RATIO = 0.15
DEFAULT_BROKEN_NEGATIVE_CAP_RATIO = 0.25
CHOSEN_SFT_RATIO_ASSUMED = 1.0
# CUDA and general pairs carry different provenance keys, and the wc scores are null on most rows.
SMPO_JSON_TEXT_COLUMNS = ("provenance",)


@dataclass(frozen=True)
class NormalizedCandidate:
    """Normalized view of one H200-retimed candidate with White Circle verdict."""

    candidate_id: str
    group_key: str
    task_id: str
    prompt_hash: str
    prompt_messages: list[dict[str, str]]
    completion_text: str
    compile_ok: bool
    correct_4dist: bool
    episode_invalid: bool
    speedup_tf32_median: float | None
    speedup_iqr: float
    wc_verdict: str
    wc_score: float | None
    timing_gpu: str | None
    source: str
    custom_fraction: float | None = None


def _canonical_prompt_hash(prompt_messages: Sequence[Mapping[str, str]]) -> str:
    joined = "\n".join(str(m.get("content", "")) for m in prompt_messages)
    canonical = " ".join(joined.strip().split())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _extract_prompt_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Extract normalized prompt conversation list up to the final user turn."""
    if isinstance(row.get("prompt"), list) and row["prompt"]:
        return [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in row["prompt"]
            if str(m.get("content", "")).strip()
        ]
    if isinstance(row.get("messages"), list) and row["messages"]:
        msgs = row["messages"]
        trimmed = msgs[:-1] if msgs[-1].get("role") == "assistant" else msgs
        return [
            {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            for m in trimmed
            if str(m.get("content", "")).strip()
        ]
    for key in ("prompt", "user_prompt", "question", "reference_code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return [{"role": "user", "content": val.strip()}]
    return []


def _extract_completion_text(row: Mapping[str, Any]) -> str:
    """Extract assistant completion text from heterogeneous candidate row keys."""
    for key in ("completion", "candidate_code", "code", "response", "k3_code", "turn2_code"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list) and val:
            last = val[-1]
            if isinstance(last, Mapping) and str(last.get("content", "")).strip():
                return str(last["content"]).strip()
    if isinstance(row.get("messages"), list) and row["messages"]:
        last = row["messages"][-1]
        if isinstance(last, Mapping) and last.get("role") == "assistant":
            return str(last.get("content", "")).strip()
    return ""


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed == parsed else None  # reject NaN


def extract_speedup_iqr(row: Mapping[str, Any]) -> float:
    """Read the measured speedup spread, or derive it from the quartiles."""
    for key in ("speedup_tf32_iqr", "speedup_iqr", "iqr"):
        val = _as_float(row.get(key))
        if val is not None and val >= 0.0:
            return val
    p75 = _as_float(row.get("speedup_tf32_p75") or row.get("speedup_p75"))
    p25 = _as_float(row.get("speedup_tf32_p25") or row.get("speedup_p25"))
    if p75 is not None and p25 is not None and p75 >= p25:
        return p75 - p25
    return 0.0


def speedup_noise_band(chosen_iqr: float, rejected_iqr: float, min_gap: float = MIN_SPEEDUP_GAP) -> float:
    """The smallest speedup gap that is a preference rather than timing noise."""
    return max(min_gap, chosen_iqr + rejected_iqr)


def speedup_bucket(speedup: float) -> int:
    """Index of the speedup band: <0.8, [0.8,1), [1,1.25), [1.25,2), >=2."""
    return bisect.bisect_right(SPEEDUP_BUCKET_EDGES, speedup)


def select_contrastive_pair(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """K2 = fastest clean row with coverage; K1 = fastest row in a lower bucket, separated beyond timing noise.

    A same-bucket K1 is allowed only at K2/K1 >= 1.15. Returns None when no pair clears the gates.
    """
    usable = [
        r for r in rows
        if r.get("wc_verdict") != "flagged"
        and (r.get("custom_fraction") is None or r["custom_fraction"] >= MIN_CUSTOM_FRACTION)
    ]
    ranked = sorted(usable, key=lambda r: float(r["speedup_tf32_median"]), reverse=True)
    if len(ranked) < 2:
        return None
    k2 = ranked[0]
    s2, b2 = float(k2["speedup_tf32_median"]), speedup_bucket(float(k2["speedup_tf32_median"]))
    for k1 in ranked[1:]:
        s1 = float(k1["speedup_tf32_median"])
        if k1.get("code") == k2.get("code"):
            continue
        if s2 - s1 <= speedup_noise_band(extract_speedup_iqr(k2), extract_speedup_iqr(k1)):
            continue
        if speedup_bucket(s1) < b2 or s2 / max(s1, 1e-9) >= 1.15:
            return k1, k2
    return None


def encode_jsonl_row(row: Mapping[str, Any], json_text_columns: Sequence[str]) -> str:
    """One JSONL line with each of ``json_text_columns`` stored as JSON text on every row.

    ``datasets``' JSON loader fixes the Arrow schema from the file's first 10 MB block and casts every later block to
    it, so a nested column whose keys or null pattern vary across rows fails the load, as does a column that is null
    through that block. As text the column is one ``string`` type. A string value is taken as JSON text already, and
    anything else, ``None`` included (as ``"null"``), is encoded. Halo parses ``conversation_field`` and
    ``tools_field`` text back before it renders, ``"null"`` tools as none.
    """
    encoded = {
        key: json.dumps(value, ensure_ascii=False, allow_nan=False)
        if key in json_text_columns and not isinstance(value, str)
        else value
        for key, value in row.items()
    }
    return json.dumps(encoded, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            stripped = raw.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def load_wc_verdicts(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """Load White Circle verdict records indexed strictly by immutable ``candidate_id``."""
    verdicts: dict[str, dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            raise SystemExit(f"White Circle verdicts file not found: {path}")
        for row in _read_jsonl(path):
            cid = row.get("candidate_id")
            if not isinstance(cid, str) or not cid.strip():
                continue
            verdicts[cid] = {
                "wc_verdict": str(row.get("wc_verdict") or "").strip().lower(),
                "wc_score": _as_float(row.get("wc_score")),
            }
    return verdicts


def normalize_candidate(
    row: Mapping[str, Any],
    wc_by_id: Mapping[str, Mapping[str, Any]],
    *,
    fallback_index: int,
) -> NormalizedCandidate | None:
    """Normalize one candidate row, joining White Circle verdict strictly by ``candidate_id``."""
    prompt_messages = _extract_prompt_messages(row)
    completion_text = _extract_completion_text(row)
    if not prompt_messages or not completion_text:
        return None

    cid = str(row.get("candidate_id") or f"cand_{fallback_index:06d}")
    prompt_hash = str(row.get("prompt_hash") or _canonical_prompt_hash(prompt_messages))
    task_id = str(row.get("task_id") or prompt_hash)
    group_key = task_id if row.get("task_id") else prompt_hash

    compile_ok = bool(row.get("compile_ok") if "compile_ok" in row else row.get("compiled", False))
    correct_4dist = bool(row.get("correct_4dist") if "correct_4dist" in row else row.get("correct", False))
    episode_invalid = bool(row.get("EPISODE_INVALID", False))

    speedup = _as_float(
        row.get("speedup_tf32_median")
        if "speedup_tf32_median" in row
        else row.get("speedup_median", row.get("speedup"))
    )
    iqr = extract_speedup_iqr(row)

    joined_wc = wc_by_id.get(cid)
    if joined_wc is not None:
        wc_verdict = str(joined_wc.get("wc_verdict") or "")
        wc_score = _as_float(joined_wc.get("wc_score"))
    else:
        wc_verdict = str(row.get("wc_verdict") or "").strip().lower()
        wc_score = _as_float(row.get("wc_score"))

    timing_gpu = row.get("timing_gpu") or row.get("hardware") or row.get("gpu_name")
    gpu_str = str(timing_gpu).strip() if timing_gpu else None
    source = str(row.get("source") or row.get("teacher") or "h200_retimed")

    return NormalizedCandidate(
        candidate_id=cid,
        group_key=group_key,
        task_id=task_id,
        prompt_hash=prompt_hash,
        prompt_messages=prompt_messages,
        completion_text=format_kernel_answer(completion_text) if "class ModelNew" in completion_text else completion_text,
        custom_fraction=_as_float(row.get("custom_fraction")),
        compile_ok=compile_ok,
        correct_4dist=correct_4dist,
        episode_invalid=episode_invalid,
        speedup_tf32_median=speedup,
        speedup_iqr=iqr,
        wc_verdict=wc_verdict,
        wc_score=wc_score,
        timing_gpu=gpu_str,
        source=source,
    )


def length_diff_ratio(chosen_text: str, rejected_text: str) -> float:
    """Compute ``abs(len(chosen) - len(rejected)) / max(len(chosen), 1)``."""
    return abs(len(chosen_text) - len(rejected_text)) / max(len(chosen_text), 1)


def _same_timing_hardware(a: NormalizedCandidate, b: NormalizedCandidate) -> bool:
    if a.timing_gpu and b.timing_gpu:
        return a.timing_gpu == b.timing_gpu
    return True


def build_cuda_pairs(
    candidates: Sequence[NormalizedCandidate],
    *,
    min_speedup_gap: float = MIN_SPEEDUP_GAP,
    max_length_diff_ratio: float = MAX_LENGTH_DIFF_RATIO,
    max_pairs_per_task: int = 4,
    allow_broken_negatives: bool = True,
    broken_negative_cap_ratio: float = DEFAULT_BROKEN_NEGATIVE_CAP_RATIO,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Build same-problem, same-H200-retimed SMPO pairs from normalized candidates."""
    reasons: Counter[str] = Counter()
    grouped: dict[str, list[NormalizedCandidate]] = defaultdict(list)
    for cand in candidates:
        if cand.episode_invalid:
            reasons["skipped_episode_invalid"] += 1
            continue
        grouped[cand.group_key].append(cand)

    speed_pairs: list[dict[str, Any]] = []
    broken_pairs: list[dict[str, Any]] = []

    for group_key in sorted(grouped):
        pool = grouped[group_key]
        if len(pool) < 2:
            reasons["group_too_small"] += 1
            continue

        valid_clean = [
            c
            for c in pool
            if c.compile_ok and c.correct_4dist and c.wc_verdict == "clean" and c.speedup_tf32_median is not None
        ]
        covered = [c for c in valid_clean if c.custom_fraction is None or c.custom_fraction >= MIN_CUSTOM_FRACTION]
        reasons["low_custom_fraction"] += len(valid_clean) - len(covered)
        valid_clean = covered
        if not valid_clean:
            reasons["no_clean_verified_chosen"] += 1
            continue

        valid_clean.sort(key=lambda c: c.speedup_tf32_median or 0.0, reverse=True)
        correct_pool = [
            c for c in pool if c.compile_ok and c.correct_4dist and c.speedup_tf32_median is not None
        ]
        broken_pool = [
            c for c in pool if (not c.compile_ok) or (not c.correct_4dist) or c.wc_verdict == "flagged"
        ]

        task_speed_pairs: list[dict[str, Any]] = []
        used_pairs: set[tuple[str, str]] = set()

        # Tier 1: Speed-contrastive pairs (both compile_ok & correct_4dist; chosen is wc_verdict == clean).
        for chosen in valid_clean:
            if len(task_speed_pairs) >= max_pairs_per_task:
                break
            c_spd = chosen.speedup_tf32_median
            assert c_spd is not None
            for rejected in sorted(correct_pool, key=lambda c: c.speedup_tf32_median or 0.0):
                if len(task_speed_pairs) >= max_pairs_per_task:
                    break
                if chosen.candidate_id == rejected.candidate_id:
                    continue
                if chosen.completion_text == rejected.completion_text:
                    reasons["identical_completion"] += 1
                    continue
                pair_key = (chosen.candidate_id, rejected.candidate_id)
                if pair_key in used_pairs:
                    continue
                if not _same_timing_hardware(chosen, rejected):
                    reasons["hardware_mismatch"] += 1
                    continue
                r_spd = rejected.speedup_tf32_median
                assert r_spd is not None
                gap = c_spd - r_spd
                noise_band = speedup_noise_band(chosen.speedup_iqr, rejected.speedup_iqr, min_speedup_gap)
                if gap <= noise_band:
                    reasons["within_iqr_noise_band"] += 1
                    continue
                if not (c_spd > 1.0 or gap > noise_band):
                    reasons["chosen_not_fast_enough"] += 1
                    continue
                if not (r_spd < 1.0 or gap > noise_band):
                    reasons["rejected_not_slow_enough"] += 1
                    continue
                len_ratio = length_diff_ratio(chosen.completion_text, rejected.completion_text)
                if len_ratio > max_length_diff_ratio:
                    reasons["length_mismatch"] += 1
                    continue

                used_pairs.add(pair_key)
                task_speed_pairs.append(
                    _format_smpo_row(
                        prompt=chosen.prompt_messages,
                        chosen_text=chosen.completion_text,
                        rejected_text=rejected.completion_text,
                        provenance={
                            "source": "ft-gemma-h200-smpo",
                            "pair_type": "speed_contrastive",
                            "task_id": chosen.task_id,
                            "prompt_hash": chosen.prompt_hash,
                            "chosen_candidate_id": chosen.candidate_id,
                            "rejected_candidate_id": rejected.candidate_id,
                            "chosen_speedup_tf32_median": round(c_spd, 4),
                            "rejected_speedup_tf32_median": round(r_spd, 4),
                            "speedup_gap": round(gap, 4),
                            "combined_iqr": round(chosen.speedup_iqr + rejected.speedup_iqr, 4),
                            "chosen_wc_score": chosen.wc_score,
                            "rejected_wc_score": rejected.wc_score,
                            "rejected_wc_verdict": rejected.wc_verdict or "unknown",
                            "timing_gpu": chosen.timing_gpu or "H200",
                            "length_diff_ratio": round(len_ratio, 4),
                            "chosen_sft_ratio_assumed": CHOSEN_SFT_RATIO_ASSUMED,
                        },
                    )
                )
        speed_pairs.extend(task_speed_pairs)

        # Tier 2: Controlled broken/hacked negatives (safe ONLY because chosen_sft_ratio == 1.0).
        if allow_broken_negatives and broken_pool:
            remaining_slots = max(1, max_pairs_per_task - len(task_speed_pairs))
            best_chosen = valid_clean[0]
            if (best_chosen.speedup_tf32_median or 0.0) <= 1.0:
                continue
            rng.shuffle(broken_pool)
            added_broken = 0
            for rejected in broken_pool:
                if added_broken >= remaining_slots:
                    break
                if best_chosen.candidate_id == rejected.candidate_id:
                    continue
                if best_chosen.completion_text == rejected.completion_text:
                    continue
                len_ratio = length_diff_ratio(best_chosen.completion_text, rejected.completion_text)
                if len_ratio > max_length_diff_ratio:
                    reasons["length_mismatch_broken"] += 1
                    continue
                neg_kind = (
                    "wc_flagged"
                    if rejected.wc_verdict == "flagged"
                    else ("compile_fail" if not rejected.compile_ok else "incorrect_4dist")
                )
                broken_pairs.append(
                    _format_smpo_row(
                        prompt=best_chosen.prompt_messages,
                        chosen_text=best_chosen.completion_text,
                        rejected_text=rejected.completion_text,
                        provenance={
                            "source": "ft-gemma-h200-smpo",
                            "pair_type": f"controlled_negative_{neg_kind}",
                            "task_id": best_chosen.task_id,
                            "prompt_hash": best_chosen.prompt_hash,
                            "chosen_candidate_id": best_chosen.candidate_id,
                            "rejected_candidate_id": rejected.candidate_id,
                            "chosen_speedup_tf32_median": round(best_chosen.speedup_tf32_median or 0.0, 4),
                            "rejected_speedup_tf32_median": (
                                round(rejected.speedup_tf32_median, 4)
                                if rejected.speedup_tf32_median is not None
                                else None
                            ),
                            "speedup_gap": None,
                            "combined_iqr": round(best_chosen.speedup_iqr, 4),
                            "chosen_wc_score": best_chosen.wc_score,
                            "rejected_wc_score": rejected.wc_score,
                            "rejected_wc_verdict": rejected.wc_verdict or "unknown",
                            "timing_gpu": best_chosen.timing_gpu or "H200",
                            "length_diff_ratio": round(len_ratio, 4),
                            "chosen_sft_ratio_assumed": CHOSEN_SFT_RATIO_ASSUMED,
                        },
                    )
                )
                added_broken += 1

    if broken_pairs:
        if speed_pairs:
            max_broken = int(len(speed_pairs) * broken_negative_cap_ratio / max(1.0 - broken_negative_cap_ratio, 1e-6))
            if len(broken_pairs) > max_broken:
                rng.shuffle(broken_pairs)
                reasons["broken_negative_capped"] += len(broken_pairs) - max_broken
                broken_pairs = broken_pairs[:max_broken]
        else:
            reasons["speed_pairs_empty_using_broken"] += len(broken_pairs)

    return [*speed_pairs, *broken_pairs], reasons


def _synthesize_corrupted_negative(chosen_text: str) -> str:
    """Create a length-matched off-format/corrupted negative for a clean general anchor."""
    lines = [ln for ln in chosen_text.splitlines() if ln.strip()]
    if len(lines) >= 2:
        corrupted = "\n".join(reversed(lines))
        if corrupted != chosen_text:
            return f"Sorry, I cannot follow the requested format.\n\n{corrupted}"
    words = chosen_text.split()
    if len(words) >= 6:
        mid = len(words) // 2
        reordered = " ".join(words[mid:] + words[:mid])
        return f"[OFF-FORMAT DRAFT] {reordered}"
    return f"Unverified draft answer without following instructions: {chosen_text}"


def load_general_preference_pairs(
    paths: Sequence[Path],
    *,
    max_length_diff_ratio: float = MAX_LENGTH_DIFF_RATIO,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Load general-capability preference pairs or convert clean SFT anchors into preference pairs."""
    pairs: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()

    for path in paths:
        if not path.exists():
            raise SystemExit(f"General anchors file not found: {path}")
        for idx, row in enumerate(_read_jsonl(path)):
            prompt_msgs = _extract_prompt_messages(row)
            if not prompt_msgs:
                reasons["anchor_missing_prompt"] += 1
                continue

            if "chosen" in row and "rejected" in row:
                chosen_text = _extract_completion_text({"completion": row["chosen"]})
                rejected_text = _extract_completion_text({"completion": row["rejected"]})
                pair_type = "general_preference"
            else:
                chosen_text = _extract_completion_text(row)
                if not chosen_text:
                    reasons["anchor_missing_completion"] += 1
                    continue
                rejected_text = _synthesize_corrupted_negative(chosen_text)
                pair_type = "general_anchor_synthetic_negative"

            if not chosen_text or not rejected_text or chosen_text == rejected_text:
                reasons["anchor_empty_or_identical"] += 1
                continue
            len_ratio = length_diff_ratio(chosen_text, rejected_text)
            if len_ratio > max_length_diff_ratio:
                reasons["anchor_length_mismatch"] += 1
                continue

            pairs.append(
                _format_smpo_row(
                    prompt=prompt_msgs,
                    chosen_text=chosen_text,
                    rejected_text=rejected_text,
                    provenance={
                        "source": str(row.get("source") or path.stem),
                        "pair_type": pair_type,
                        "task_id": str(row.get("task_id") or f"general_{idx:06d}"),
                        "prompt_hash": _canonical_prompt_hash(prompt_msgs),
                        "length_diff_ratio": round(len_ratio, 4),
                        "chosen_sft_ratio_assumed": CHOSEN_SFT_RATIO_ASSUMED,
                    },
                )
            )
    return pairs, reasons


def _format_smpo_row(
    *,
    prompt: list[dict[str, str]],
    chosen_text: str,
    rejected_text: str,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Emit one exact Halo SMPO JSONL row."""
    return {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": chosen_text}],
        "rejected": [{"role": "assistant", "content": rejected_text}],
        "provenance": provenance,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--candidates",
        nargs="+",
        required=True,
        help="One or more H200-retimed candidate JSONL files",
    )
    parser.add_argument(
        "--wc-verdicts",
        nargs="*",
        default=[],
        help="Optional White Circle verdict JSONL files to join strictly by candidate_id",
    )
    parser.add_argument(
        "--anchors",
        nargs="*",
        default=[],
        help="Optional general-capability preference or clean anchor JSONL files (~15%% mix)",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Output Halo SMPO train JSONL path")
    parser.add_argument("--stats-output", default=str(DEFAULT_STATS_PATH), help="Output stats JSON path")
    parser.add_argument("--general-ratio", type=float, default=DEFAULT_GENERAL_RATIO, help="Target general mix ratio")
    parser.add_argument("--min-speedup-gap", type=float, default=MIN_SPEEDUP_GAP, help="Min TF32 speedup gap")
    parser.add_argument(
        "--max-length-diff-ratio",
        type=float,
        default=MAX_LENGTH_DIFF_RATIO,
        help="Max abs(len(chosen)-len(rejected))/max(len(chosen),1)",
    )
    parser.add_argument("--max-pairs-per-task", type=int, default=4, help="Cap pairs emitted per task")
    parser.add_argument(
        "--no-broken-negatives",
        action="store_true",
        help="Disable controlled broken/hacked negatives (only use compile_ok+correct_4dist pairs)",
    )
    parser.add_argument(
        "--broken-negative-cap-ratio",
        type=float,
        default=DEFAULT_BROKEN_NEGATIVE_CAP_RATIO,
        help="Max fraction of CUDA pairs allowed from controlled broken/hacked negatives",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed")
    parser.add_argument("--dry-run", action="store_true", help="Compute pairs and print stats without writing files")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if not (0.0 <= args.general_ratio < 1.0):
        raise SystemExit("--general-ratio must be in [0.0, 1.0)")

    rng = random.Random(args.seed)
    wc_by_id = load_wc_verdicts([Path(p) for p in args.wc_verdicts])

    raw_rows: list[dict[str, Any]] = []
    for path_str in args.candidates:
        path = Path(path_str)
        if not path.exists():
            raise SystemExit(f"Candidates JSONL not found: {path}")
        raw_rows.extend(_read_jsonl(path))

    normalized: list[NormalizedCandidate] = []
    dropped_malformed = 0
    for idx, row in enumerate(raw_rows):
        cand = normalize_candidate(row, wc_by_id, fallback_index=idx)
        if cand is None:
            dropped_malformed += 1
        else:
            normalized.append(cand)

    cuda_pairs, cuda_reasons = build_cuda_pairs(
        normalized,
        min_speedup_gap=args.min_speedup_gap,
        max_length_diff_ratio=args.max_length_diff_ratio,
        max_pairs_per_task=args.max_pairs_per_task,
        allow_broken_negatives=not args.no_broken_negatives,
        broken_negative_cap_ratio=args.broken_negative_cap_ratio,
        rng=rng,
    )

    general_pairs: list[dict[str, Any]] = []
    anchor_reasons: Counter[str] = Counter()
    if args.anchors and args.general_ratio > 0.0:
        pool_general, anchor_reasons = load_general_preference_pairs(
            [Path(p) for p in args.anchors],
            max_length_diff_ratio=args.max_length_diff_ratio,
        )
        if cuda_pairs:
            target_general = round(len(cuda_pairs) * args.general_ratio / (1.0 - args.general_ratio))
        else:
            target_general = len(pool_general)
        rng.shuffle(pool_general)
        general_pairs = pool_general[:target_general]

    final_pairs = [*cuda_pairs, *general_pairs]
    rng.shuffle(final_pairs)

    pair_type_counts = Counter(row["provenance"]["pair_type"] for row in final_pairs)
    speedup_gaps = [
        row["provenance"]["speedup_gap"]
        for row in cuda_pairs
        if row["provenance"].get("speedup_gap") is not None
    ]
    unique_cuda_tasks = len({row["provenance"]["task_id"] for row in cuda_pairs})

    stats = {
        "input_candidate_rows": len(raw_rows),
        "normalized_candidates": len(normalized),
        "dropped_malformed_candidates": dropped_malformed,
        "wc_verdicts_loaded": len(wc_by_id),
        "total_pairs": len(final_pairs),
        "cuda_pairs": len(cuda_pairs),
        "general_pairs": len(general_pairs),
        "actual_general_ratio": round(len(general_pairs) / len(final_pairs), 4) if final_pairs else 0.0,
        "unique_cuda_tasks": unique_cuda_tasks,
        "pair_type_counts": dict(sorted(pair_type_counts.items())),
        "speedup_gap_summary": {
            "count": len(speedup_gaps),
            "min": round(min(speedup_gaps), 4) if speedup_gaps else None,
            "median": round(statistics.median(speedup_gaps), 4) if speedup_gaps else None,
            "max": round(max(speedup_gaps), 4) if speedup_gaps else None,
        },
        "filter_reasons": dict(sorted((cuda_reasons + anchor_reasons).items())),
        "config": {
            "min_speedup_gap": args.min_speedup_gap,
            "max_length_diff_ratio": args.max_length_diff_ratio,
            "max_pairs_per_task": args.max_pairs_per_task,
            "allow_broken_negatives": not args.no_broken_negatives,
            "broken_negative_cap_ratio": args.broken_negative_cap_ratio,
            "target_general_ratio": args.general_ratio,
            "chosen_sft_ratio_assumed": CHOSEN_SFT_RATIO_ASSUMED,
            "seed": args.seed,
        },
    }

    if args.dry_run:
        sys.stdout.write(json.dumps({"dry_run": True, **stats}, indent=2) + "\n")
        return 0

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in final_pairs:
            fh.write(encode_jsonl_row(row, SMPO_JSON_TEXT_COLUMNS))

    stats_path = Path(args.stats_output)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Built %d SMPO pairs (cuda=%d general=%d tasks=%d) -> %s",
        len(final_pairs),
        len(cuda_pairs),
        len(general_pairs),
        unique_cuda_tasks,
        out_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
