"""Build the final ft-gemma SFT mix (direct CUDA, repaired CUDA and 25% general anchors).

Inputs are H200-verified JSONL pools plus the cudaLLM parquet pool and the
4-domain general anchors. The mix is enforced by supervised assistant tokens,
not by row count. Every output row is
``{"messages": "<JSON text>", "tools": "<JSON text>", "provenance": "<JSON text>", "assistant_tokens": int}``:
tool turns carry keys the other turns lack and most rows hold no tools, so these columns go out as text on every
row, no tools as ``"null"`` (``encode_jsonl_row``), and the file loads under one Arrow schema. Halo parses JSON-text ``messages``, ``tools`` and tool-call ``arguments``
before it renders (``resolve_json_value``, ``resolve_row_tools``, ``parse_tool_call_arguments``). Provenance is
validated with ``competition.data.provenance`` when importable.

Assistant token weights use the exact ``google/gemma-4-26B-A4B-it`` tokenizer when
``transformers`` can load it (the HF Job image); otherwise a deterministic
``len(text) / 3.5`` estimator is used and the mode is logged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from importlib import import_module
from itertools import zip_longest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition.prompts import build_direct_cuda_prompt, format_kernel_answer  # noqa: E402
from competition.scripts.smpo_pair_builder import (  # noqa: E402
    MIN_CUSTOM_FRACTION,
    encode_jsonl_row,
    extract_speedup_iqr,
    speedup_noise_band,
)

logger = logging.getLogger("pipeline.sft")

MODEL_ID = "google/gemma-4-26B-A4B-it"
HUB_DATASET_ID = "dear-basketball/ft-gemma-cuda-data"

DIRECT_PCT = 0.60
REPAIR_PCT = 0.20
ANCHOR_PCT = 0.25
ANCHOR_DOMAINS = ("instruction_following", "knowledge", "math", "tool")
SFT_JSON_TEXT_COLUMNS = ("messages", "tools", "provenance")

DEFAULTS = {
    "cudallm": ROOT / "data_cache" / "cleaned" / "verified_cudallm.jsonl",
    "direct": ROOT / "data_cache" / "teachers" / "verified_direct.jsonl",
    "repair": ROOT / "data_cache" / "teachers" / "verified_repair.jsonl",
    "contrastive": ROOT / "data_cache" / "teachers" / "verified_contrastive.jsonl",
    "anchors": ROOT / "data_cache" / "general_anchors" / "anchors_4domains.jsonl",
    "out_dir": ROOT / "data_cache" / "final_sft",
    "smpo": ROOT / "data_cache" / "smpo_seed_pairs.jsonl",
}

DEFAULT_LICENSE = "Apache-2.0"
DEFAULT_SOURCE = "kernelbench-op-graphs"


# ---------------------------------------------------------------------------
# token counting


def _load_tokenizer() -> Any:
    try:
        auto_tokenizer = import_module("transformers").AutoTokenizer
        return auto_tokenizer.from_pretrained(MODEL_ID)
    except Exception as exc:  # offline host or missing model weights
        logger.warning("exact %s tokenizer unavailable (%s); using char estimator", MODEL_ID, exc)
        return None


def audit_render_lengths(rows: list[dict[str, Any]], tokenizer: Any) -> dict[str, int]:
    """Count oversized generation prompts and full examples under the training chat template."""
    conversation = import_module("halo.data.conversation")
    template = (ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja").read_text()
    counts = {"prompts_over_4096": 0, "full_renders_over_8192": 0}
    for row in rows:
        messages = conversation.parse_tool_call_arguments(row["messages"])
        kwargs = {
            "chat_template": template,
            "tools": conversation.resolve_row_tools(row, "tools"),
            "tokenize": True,
            "return_dict": False,
        }
        last = max(i for i, msg in enumerate(messages) if msg["role"] == "assistant")
        prompt = tokenizer.apply_chat_template(messages[:last], add_generation_prompt=True, **kwargs)
        full = tokenizer.apply_chat_template(messages, add_generation_prompt=False, **kwargs)
        counts["prompts_over_4096"] += len(prompt) > 4096
        counts["full_renders_over_8192"] += len(full) > 8192
    return counts


# ---------------------------------------------------------------------------
# IO helpers


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def read_tabular(path: Path) -> list[dict[str, Any]]:
    """Read a .jsonl/.parquet table into a list of dicts."""
    if not path.exists():
        return []
    if path.suffix == ".parquet":
        try:
            pandas = import_module("pandas")
            return pandas.read_parquet(path).to_dict(orient="records")
        except Exception as exc:
            logger.warning("cannot read %s (%s); trying jsonl fallback", path, exc)
            return read_jsonl(path.with_suffix(".jsonl"))
    return read_jsonl(path)


MESSAGE_KEYS = ("tool_calls", "tool_call_id", "name", "reasoning_content")


def _message(m: dict[str, Any]) -> dict[str, Any]:
    """Keep the role, the text and every tool or reasoning field a turn carries."""
    content = m.get("content")
    message: dict[str, Any] = {"role": str(m.get("role", "user")), "content": "" if content is None else str(content)}
    for key in MESSAGE_KEYS:
        value = m.get(key)
        if value is not None and (not isinstance(value, str) or value.strip()) and (key != "tool_calls" or len(value)):
            message[key] = list(value) if key == "tool_calls" else str(value)
    return message


def _kernel_code(row: dict[str, Any]) -> str:
    return row.get("turn2_code") or row.get("k3_code") or row.get("code") or row.get("candidate_code") or ""


def _kernel_reasoning(row: dict[str, Any]) -> str:
    return row.get("turn2_reasoning") or row.get("k3_reasoning") or row.get("reasoning_content") or ""


def messages_of(row: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Render kernels under the current eval prompt and preserve anchor conversations."""
    user = row.get("prompt") or row.get("prompts") or row.get("user_prompt") or row.get("question")
    code = _kernel_code(row)
    if code:
        ref = row.get("ref_code") or row.get("reference_code")
        user = build_direct_cuda_prompt(ref) if ref else user
        if not user and row.get("messages"):
            user = user_text(row["messages"][:1])
        assistant: dict[str, Any] = {"role": "assistant", "content": format_kernel_answer(code)}
        reasoning = _kernel_reasoning(row)
        if reasoning:
            assistant["reasoning_content"] = reasoning
    elif row.get("messages"):
        return [_message(m) for m in row["messages"]]
    else:
        assistant = row.get("response") or row.get("responses")
    if user and assistant:
        message = assistant if isinstance(assistant, dict) else {"role": "assistant", "content": str(assistant)}
        return [{"role": "user", "content": str(user)}, message]
    return None


def assistant_text(messages: list[dict[str, Any]]) -> str:
    """All supervised assistant text: tool calls, reasoning and content."""
    return "".join(
        (json.dumps(m["tool_calls"], ensure_ascii=False) if m.get("tool_calls") else "")
        + (m.get("reasoning_content") or "")
        + (m.get("content") or "")
        for m in messages
        if m.get("role") == "assistant"
    )


def tools_text(tools: Any) -> str | None:
    """Tool declarations as JSON text, ``None`` where the row declares none."""
    if isinstance(tools, str):
        return tools if tools.strip() else None
    if isinstance(tools, list | dict) and tools:
        return json.dumps(tools, ensure_ascii=False)
    return None


def user_text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(m["content"] for m in messages if m.get("role") == "user")


# ---------------------------------------------------------------------------
# provenance


def _provenance_module():
    try:
        return import_module("competition.data.provenance")
    except Exception:
        return None


def compute_prompt_hash(text: str) -> str:
    prov = _provenance_module()
    if prov is not None:
        return prov.compute_prompt_hash(text)

    canonical = " ".join(text.strip().split())
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_provenance(
    *,
    candidate_id: str,
    row: dict[str, Any],
    split: str,
    source_dataset: str,
    teacher_service: str | None,
    teacher_model: str | None,
    verified: bool,
    retention_reason: str,
    user_text_value: str,
) -> dict[str, Any]:
    prov_row = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    speedup = _metric(row, "speedup_tf32_median", "speedup")
    speedup = float(speedup) if isinstance(speedup, (int, float)) and not isinstance(speedup, bool) else None
    fraction = _metric(row, "custom_fraction")
    compiled = _metric(row, "compile_ok", "compiled")
    correct = _metric(row, "correct_4dist", "correct")
    record = {
        "candidate_id": str(candidate_id),
        "source_dataset": str(row.get("source_dataset", prov_row.get("source_dataset", source_dataset))),
        "source_revision": str(row.get("source_revision", prov_row.get("source_revision", "unknown"))),
        "source_license": str(row.get("source_license", prov_row.get("source_license", DEFAULT_LICENSE))),
        "graph_family_id": str(row.get("graph_family_id", prov_row.get("graph_family_id", candidate_id))),
        "split": split,
        "teacher_service": teacher_service,
        "teacher_model": teacher_model,
        "prompt_hash": compute_prompt_hash(user_text_value),
        "verifier_version": str(row.get("verifier_version", prov_row.get("verifier_version", "h200-batch"))),
        "compile_ok": bool(verified if compiled is None else compiled),
        "correct_4dist": bool(verified if correct is None else correct),
        "speedup_tf32_median": speedup,
        "custom_fraction": float(fraction) if fraction is not None else None,
        "speedup_iqr": row.get("speedup_iqr", prov_row.get("speedup_iqr")),
        "mem_ratio": row.get("mem_ratio", prov_row.get("mem_ratio")),
        "wc_verdict": str(row.get("wc_verdict", prov_row.get("wc_verdict", "verified" if verified else "unverified"))),
        "retention_reason": retention_reason,
    }
    if isinstance(record["speedup_iqr"], (int, float)):
        record["speedup_iqr"] = float(record["speedup_iqr"])
    if isinstance(record["mem_ratio"], (int, float)):
        record["mem_ratio"] = float(record["mem_ratio"])
        if record["mem_ratio"] <= 0:
            record["mem_ratio"] = None
    if record["speedup_iqr"] is not None and record["speedup_iqr"] < 0:
        record["speedup_iqr"] = None
    if speedup is not None and speedup <= 0:
        record["speedup_tf32_median"] = None
    return record


# ---------------------------------------------------------------------------
# candidate pools


def _metric(row: dict[str, Any], *keys: str) -> Any:
    """First non-null value of ``keys`` on the row, then on its provenance.

    Teacher rows say ``compile_ok``/``correct_4dist``/``speedup_tf32_median``; ``batch_verify_h200.py`` rows say
    ``compiled``/``correct``/``speedup``.
    """
    prov_row = row.get("provenance") if isinstance(row.get("provenance"), dict) else {}
    for source in (row, prov_row):
        for key in keys:
            if source.get(key) is not None:
                return source[key]
    return None


_CONTROL_STRING = re.compile(
    r"<\|(?:turn|channel|tool_call|tool_response|tool)>|<(?:turn|channel|tool_call|tool_response|tool)\|>|<\|think\|>|<bos>|<eos>"
)


def kernel_row_problems(row: dict[str, Any]) -> list[str]:
    """Return the reasons a kernel is ineligible for supervision."""
    code = _kernel_code(row)
    problems = []
    if len(re.findall(r"^\s*class ModelNew\b", code, re.MULTILINE)) != 1:
        problems.append("no_modelnew")
    content = "\n".join((code, row.get("ref_code") or row.get("reference_code") or row.get("prompt") or ""))
    if _CONTROL_STRING.search(content):
        problems.append("control_string")
    if re.search(r"</?think>", content, re.IGNORECASE):
        problems.append("think_tag")
    fraction = _metric(row, "custom_fraction")
    if fraction is not None and not MIN_CUSTOM_FRACTION <= fraction <= 1:
        problems.append("low_custom_fraction")
    if _metric(row, "wc_verdict") == "flagged":
        problems.append("wc_flagged")
    return problems


def order_kernel_rows(rows: list[dict[str, Any]], max_per_task: int = 3) -> list[dict[str, Any]]:
    """Cycle through tasks, taking the fastest distinct implementations first."""
    grouped = defaultdict(dict)
    for index, row in enumerate(rows):
        key = row.get("task_id") or row.get("row_id") or row.get("candidate_id") or index
        digest = hashlib.sha256(" ".join(_kernel_code(row).split()).encode()).digest()
        speed = _metric(row, "speedup_tf32_median", "speedup") or 0.0
        previous = grouped[key].get(digest)
        if previous is None or speed > previous[0]:
            grouped[key][digest] = (speed, row)
    ranked = [sorted(group.values(), key=lambda pair: -pair[0])[:max_per_task] for group in grouped.values()]
    return [pair[1] for batch in zip_longest(*ranked) for pair in batch if pair is not None]


def is_verified_win(row: dict[str, Any], min_speedup: float) -> bool:
    speedup = _metric(row, "speedup_tf32_median", "speedup")
    return bool(
        _metric(row, "compile_ok", "compiled")
        and _metric(row, "correct_4dist", "correct")
        and not (row.get("EPISODE_INVALID") or row.get("infra_invalid"))
        and isinstance(speedup, int | float)
        and not isinstance(speedup, bool)
        and float(speedup) >= min_speedup
    )


def load_verified(path: Path, min_speedup: float) -> list[dict[str, Any]]:
    return [row for row in read_jsonl(path) if is_verified_win(row, min_speedup)]


def sft_row(
    messages: list[dict[str, Any]],
    tools: str | None,
    provenance: dict[str, Any],
    count_tokens: Callable[[str], int],
) -> dict[str, Any]:
    return {
        "messages": messages,
        "tools": tools_text(tools),
        "provenance": provenance,
        "assistant_tokens": count_tokens(assistant_text(messages)),
    }


def collect_pool(
    rows: list[dict[str, Any]],
    *,
    split: str,
    source_dataset: str,
    retention_reason: str | Callable[[dict[str, Any]], str],
    count_tokens: Callable[[str], int],
    verified: bool = True,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        messages = messages_of(row)
        if not messages or not assistant_text(messages):
            continue
        cid = str(row.get("candidate_id") or f"{split}-{index}")
        tools = tools_text(row.get("tools"))
        prov = build_provenance(
            candidate_id=cid,
            row=row,
            split=split,
            source_dataset=source_dataset,
            teacher_service=row.get("teacher_service"),
            teacher_model=row.get("teacher_model"),
            verified=verified,
            retention_reason=retention_reason(row) if callable(retention_reason) else retention_reason,
            user_text_value=user_text(messages),
        )
        out.append(sft_row(messages, tools, prov, count_tokens))
    return out


def normalize_anchor_domain(row: dict[str, Any], index: int) -> str:
    raw = str(row.get("domain") or row.get("category") or row.get("source_domain") or row.get("task")).lower()
    for domain in ANCHOR_DOMAINS:
        if domain in raw:
            return domain
    aliases = {
        "if": "instruction_following",
        "instr": "instruction_following",
        "know": "knowledge",
        "tool": "tool",
        "math": "math",
    }
    for token, domain in aliases.items():
        if token in raw:
            return domain
    return ANCHOR_DOMAINS[index % len(ANCHOR_DOMAINS)]


# ---------------------------------------------------------------------------
# mix enforcement


def select_to_budget(pool: list[dict[str, Any]], token_budget: int) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    used = 0
    for row in pool:
        if used + row["assistant_tokens"] > token_budget:
            continue
        chosen.append(row)
        used += row["assistant_tokens"]
    return chosen


def build_sft_dataset(
    *,
    direct_rows: list[dict[str, Any]],
    cudallm_rows: list[dict[str, Any]],
    cudallm_verified: bool = True,
    repair_rows: list[dict[str, Any]],
    contrastive_rows: list[dict[str, Any]],
    anchor_rows: list[dict[str, Any]],
    count_tokens: Callable[[str], int],
    total_target_tokens: int,
    min_speedup: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assemble the token-weighted CUDA and four-domain anchor mix."""
    contrastive_ids = {id(row) for row in contrastive_rows}
    direct_pool = collect_pool(
        order_kernel_rows(direct_rows + contrastive_rows),
        split="train",
        source_dataset=DEFAULT_SOURCE,
        retention_reason=lambda row: "verified_contrastive_k3_win"
        if id(row) in contrastive_ids
        else "verified_direct_win",
        count_tokens=count_tokens,
    )
    direct_pool.extend(
        collect_pool(
            order_kernel_rows(cudallm_rows),
            split="train",
            source_dataset="sft_cuda_llm_r1",
            retention_reason="cudallm_verified" if cudallm_verified else "cudallm_unverified_pool",
            count_tokens=count_tokens,
            verified=cudallm_verified,
        )
    )
    repair_pool = collect_pool(
        order_kernel_rows(repair_rows),
        split="train",
        source_dataset=DEFAULT_SOURCE,
        retention_reason="verified_repair_win",
        count_tokens=count_tokens,
    )

    anchors_by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in ANCHOR_DOMAINS}
    for index, row in enumerate(anchor_rows):
        domain = normalize_anchor_domain(row, index)
        messages = messages_of(row)
        if not messages or not assistant_text(messages):
            continue
        tools = tools_text(row.get("tools"))
        cid = str(row.get("candidate_id") or f"anchor-{domain}-{index}")
        prov = build_provenance(
            candidate_id=cid,
            row=row,
            split="anchor",
            source_dataset="general_anchors",
            teacher_service=None,
            teacher_model=None,
            verified=False,
            retention_reason=f"general_anchor_{domain}",
            user_text_value=user_text(messages),
        )
        anchors_by_domain[domain].append(sft_row(messages, tools, prov, count_tokens))

    repair_selected = select_to_budget(repair_pool, int(total_target_tokens * REPAIR_PCT))
    cuda_budget = int(total_target_tokens * (1 - ANCHOR_PCT))
    direct_budget = cuda_budget - sum(row["assistant_tokens"] for row in repair_selected)
    selected = select_to_budget(direct_pool, direct_budget) + repair_selected
    cuda_tokens = sum(row["assistant_tokens"] for row in selected)
    anchor_budget = min(
        int(total_target_tokens * ANCHOR_PCT),
        int(cuda_tokens * ANCHOR_PCT / max(1e-6, 1.0 - ANCHOR_PCT)),
    )
    anchor_budget_each = anchor_budget // len(ANCHOR_DOMAINS)
    anchor_fill = {}
    for domain in ANCHOR_DOMAINS:
        anchors = select_to_budget(anchors_by_domain[domain], anchor_budget_each)
        selected.extend(anchors)
        anchor_fill[domain] = (
            sum(r["assistant_tokens"] for r in anchors) / anchor_budget_each if anchor_budget_each else 1.0
        )

    total_tokens = sum(r["assistant_tokens"] for r in selected)
    stats = {
        "rows": len(selected),
        "anchor_fill": anchor_fill,
        "assistant_tokens_total": total_tokens,
        "token_mode": getattr(count_tokens, "__name__", "custom"),
        "by_retention_reason_tokens": {},
        "by_retention_reason_rows": {},
    }
    for row in selected:
        reason = row["provenance"]["retention_reason"]
        stats["by_retention_reason_tokens"][reason] = (
            stats["by_retention_reason_tokens"].get(reason, 0) + row["assistant_tokens"]
        )
        stats["by_retention_reason_rows"][reason] = stats["by_retention_reason_rows"].get(reason, 0) + 1
    for reason, tokens in stats["by_retention_reason_tokens"].items():
        stats["by_retention_reason_tokens"][reason] = {
            "tokens": tokens,
            "pct": round(100.0 * tokens / total_tokens, 2) if total_tokens else 0.0,
        }
    return selected, stats


# ---------------------------------------------------------------------------
# SMPO contrastive preference pairs


def build_smpo_pairs(
    contrastive_rows: list[dict[str, Any]],
    verified_pool: list[dict[str, Any]],
    count_tokens: Callable[[str], int],
) -> list[dict[str, Any]]:
    """Emit (K3 chosen, K1 rejected) pairs where both siblings are verified.

    Rows follow Halo's preference contract (``prompt``/``chosen``/``rejected`` message lists). The prompt is the
    direct prompt that eval sends, so SMPO learns to prefer the faster kernel under the eval prompt.
    """
    by_cid = {str(r.get("candidate_id")): r for r in verified_pool if r.get("candidate_id")}
    pairs: list[dict[str, Any]] = []
    for row in contrastive_rows:
        k1 = by_cid.get(str(row.get("k1_candidate_id")))
        k3_code = row.get("k3_code") or row.get("code")
        if not (k1 and k3_code):
            continue
        if not is_verified_win(row, 1.0):
            continue
        k1_speedup = _metric(k1, "speedup_tf32_median", "speedup")
        k3_speedup = _metric(row, "speedup_tf32_median", "speedup")
        if not (isinstance(k1_speedup, int | float) and float(k1_speedup) < float(k3_speedup)):
            continue
        gap = float(k3_speedup) - float(k1_speedup)
        iqr3, iqr1 = extract_speedup_iqr(row), extract_speedup_iqr(k1)
        fraction = _metric(row, "custom_fraction")
        if gap <= speedup_noise_band(iqr3, iqr1) or (fraction is not None and fraction < MIN_CUSTOM_FRACTION):
            continue
        ref = row.get("ref_code") or row.get("reference_code") or row.get("prompt_source")
        prompt = build_direct_cuda_prompt(ref) if ref else row.get("prompt") or user_text(messages_of(row) or [])
        k1_code = str(k1.get("code") or k1.get("candidate_code") or "")
        if not (prompt and k1_code.strip()):
            continue
        chosen, rejected = format_kernel_answer(k3_code), format_kernel_answer(k1_code)
        pairs.append(
            {
                "candidate_id": str(row.get("candidate_id") or f"smpo-{row.get('task_id')}"),
                "task_id": row.get("task_id"),
                "prompt_hash": compute_prompt_hash(prompt),
                "reference_code": ref,
                "rejected_candidate_id": k1["candidate_id"],
                "hidden_test_spec": row.get("hidden_test_spec"),
                "prompt": [{"role": "user", "content": prompt}],
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
                "chosen_tokens": count_tokens(chosen),
                "speedup_gap": gap,
                "combined_iqr": iqr3 + iqr1,
                "k3_custom_fraction": fraction,
                "rejected_tokens": count_tokens(rejected),
                "k1_speedup_tf32_median": _metric(k1, "speedup_tf32_median", "speedup"),
                "k3_speedup_tf32_median": _metric(row, "speedup_tf32_median", "speedup"),
            }
        )
    return pairs


# ---------------------------------------------------------------------------
# hub upload


def push_to_hub(train_path: Path, repo_id: str = HUB_DATASET_ID) -> str:
    try:
        hf_api = import_module("huggingface_hub").HfApi
    except Exception as exc:
        raise SystemExit(f"huggingface_hub unavailable: {exc}") from exc
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN missing; cannot push to the Hub")
    api = hf_api(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    url = api.upload_file(
        path_or_fileobj=str(train_path),
        path_in_repo=train_path.name,
        repo_id=repo_id,
        repo_type="dataset",
    )
    return str(url)


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the final ft-gemma SFT mix dataset")
    parser.add_argument(
        "--cudallm",
        default=str(DEFAULTS["cudallm"]),
        help="Verified cudaLLM rows (batch_verify_h200.py keys). A raw pool needs --allow-unverified-cudallm.",
    )
    parser.add_argument(
        "--allow-unverified-cudallm",
        action="store_true",
        help="Take --cudallm rows as is, without a verified win, and mark them unverified in provenance.",
    )
    parser.add_argument("--allow-anchor-underfill", action="store_true")
    parser.add_argument("--direct", default=str(DEFAULTS["direct"]))
    parser.add_argument("--repair", default=str(DEFAULTS["repair"]))
    parser.add_argument("--contrastive", default=str(DEFAULTS["contrastive"]))
    parser.add_argument("--anchors", default=str(DEFAULTS["anchors"]))
    parser.add_argument("--out-dir", default=str(DEFAULTS["out_dir"]))
    parser.add_argument("--smpo-out", default=str(DEFAULTS["smpo"]))
    parser.add_argument("--total-target-tokens", type=int, default=20_000_000)
    parser.add_argument("--min-speedup", type=float, default=1.0)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-repo", default=HUB_DATASET_ID)
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    tokenizer = _load_tokenizer()
    mode = "exact" if tokenizer is not None else "estimate(len/3.5)"

    def count_tokens(text: str) -> int:
        return len(tokenizer(text)["input_ids"]) if tokenizer is not None else int(len(text) / 3.5)

    logger.info("assistant token counter mode: %s", mode)

    direct = load_verified(Path(args.direct), args.min_speedup)
    repair = load_verified(Path(args.repair), args.min_speedup)
    contrastive = load_verified(Path(args.contrastive), args.min_speedup)
    if args.allow_unverified_cudallm:
        cudallm = read_tabular(Path(args.cudallm))
        logger.warning("cudaLLM rows from %s are UNVERIFIED (--allow-unverified-cudallm)", args.cudallm)
    else:
        cudallm = [row for row in read_tabular(Path(args.cudallm)) if is_verified_win(row, args.min_speedup)]
        if not cudallm and Path(args.cudallm).exists():
            logger.warning(
                "no verified wins in %s; pass --allow-unverified-cudallm to take a raw pool explicitly", args.cudallm
            )
    rejections = Counter()
    coverage_unknown = 0
    for pool in (direct, repair, contrastive, cudallm):
        accepted = []
        for row in pool:
            problems = kernel_row_problems(row)
            if problems:
                rejections.update(problems)
            else:
                accepted.append(row)
                coverage_unknown += _metric(row, "custom_fraction") is None
        pool[:] = accepted
    anchors = read_jsonl(Path(args.anchors))
    if not (direct or contrastive or repair or cudallm):
        raise SystemExit("no direct or cudaLLM rows available; nothing to build")
    if not anchors:
        logger.warning("no general anchors found at %s; anchor share will be 0%%", args.anchors)
    logger.info(
        "pools: direct=%d cudallm=%d repair=%d contrastive=%d anchors=%d",
        len(direct),
        len(cudallm),
        len(repair),
        len(contrastive),
        len(anchors),
    )

    rows, stats = build_sft_dataset(
        direct_rows=direct,
        cudallm_rows=cudallm,
        cudallm_verified=not args.allow_unverified_cudallm,
        repair_rows=repair,
        contrastive_rows=contrastive,
        anchor_rows=anchors,
        count_tokens=count_tokens,
        total_target_tokens=args.total_target_tokens,
        min_speedup=args.min_speedup,
    )
    stats["token_mode"] = mode
    stats["kernel_rejections"] = dict(rejections)
    stats["coverage_unknown"] = coverage_unknown
    underfilled = {domain: fill for domain, fill in stats["anchor_fill"].items() if fill < 0.5}
    if underfilled and not args.allow_anchor_underfill:
        raise SystemExit(f"Anchor domains below 50% of budget: {underfilled}; override with --allow-anchor-underfill")
    stats["token_audit"] = audit_render_lengths(rows, tokenizer) if tokenizer is not None else None

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(encode_jsonl_row(row, SFT_JSON_TEXT_COLUMNS))

    # SMPO seed pairs from verified contrastive K3 wins with verified K1 siblings.
    verified_pool = (
        load_verified(Path(args.direct), 0.0)
        + load_verified(Path(args.repair), 0.0)
        + load_verified(Path(args.contrastive), 0.0)
    )
    pairs = build_smpo_pairs(contrastive, verified_pool, count_tokens)
    smpo_path = Path(args.smpo_out)
    smpo_path.parent.mkdir(parents=True, exist_ok=True)
    with smpo_path.open("w", encoding="utf-8") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    stats["smpo_pairs"] = len(pairs)
    stats["smpo_out"] = str(smpo_path) if pairs else None

    # Schema/provenance validation (dynamic, safe fallback).
    prov = _provenance_module()
    if prov is not None:
        summary = prov.validate_dataset_jsonl(train_path, require_kernel_metrics=False)
        stats["provenance_validation"] = summary
    else:
        logger.warning("competition.data.provenance unavailable; skipping schema validation")
        stats["provenance_validation"] = None

    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, default=str) + "\n", encoding="utf-8")
    logger.info("sft stats: %s", json.dumps(stats, indent=2, default=str))

    if args.push_to_hub:
        url = push_to_hub(train_path, args.hub_repo)
        logger.info("pushed_to: %s", url)
    return stats


if __name__ == "__main__":
    main()
