#!/usr/bin/env python
"""Drift pins for the training side of the pipeline: the Hopper prompt builders (no hardcoded arch), the
SFT mix and its anchor cap, the SMPO pair shape, the two Gemma-4/SMPO config invariants plus the single
White Circle checklist policy, and the three wave drivers' --help / --dry-run exits and reserve guards."""

import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import pytest
import yaml

from competition.pipeline import run_wave3a as wave3a
from competition.pipeline import run_wave3b as wave3b
from competition.pipeline import run_wave4 as wave4
from competition.prompts import build_direct_cuda_prompt, build_repair_feedback_prompt, hopper_cuda_prompts

# ``competition.pipeline`` re-exports the ``build_sft_dataset`` *function*, so the module needs
# import_module to be reachable as a module.
sft = import_module("competition.pipeline.build_sft_dataset")

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS = REPO_ROOT / "competition" / "configs"


# ---------------------------------------------------------------------------
# hopper_cuda_prompts -- no hardcoded arch, Hopper guidance, builders
# ---------------------------------------------------------------------------


def test_prompt_module_never_hardcodes_the_target_arch():
    source = (REPO_ROOT / "competition" / "prompts" / "hopper_cuda_prompts.py").read_text(encoding="utf-8")
    assert "sm_90a" not in source
    assert "attn_implementation" not in source


def test_direct_prompt_carries_the_contract_and_hopper_guidance():
    prompt = build_direct_cuda_prompt("class Model(nn.Module):\n    pass")
    assert "class Model(nn.Module)" in prompt
    assert "ModelNew" in prompt and "load_inline" in prompt
    assert "HOPPER" in prompt.upper()
    assert "TORCH_CUDA_ARCH_LIST" in prompt
    assert "sm_90a" not in prompt


def test_repair_prompt_quotes_the_previous_answer_and_the_feedback():
    prompt = build_repair_feedback_prompt(
        "class Model:\n    pass", "class ModelNew:\n    bad = 1", "wrong output shape"
    )
    assert "bad = 1" in prompt
    assert "wrong output shape" in prompt
    assert "class Model:\n    pass" in prompt
    assert prompt.strip()


def test_playbook_mentions_hopper_specific_mechanisms():
    playbook = hopper_cuda_prompts.HOPPER_PLAYBOOK
    assert "TMA" in playbook or "warp" in playbook.lower()
    assert "H200" in playbook or "Hopper" in playbook


# ---------------------------------------------------------------------------
# build_sft_dataset -- message preservation, anchor cap, SMPO pairs
# ---------------------------------------------------------------------------


def _cuda_row(cid, text="class ModelNew:\n    fast = 1"):
    return {
        "candidate_id": cid,
        "prompt": "write a fast kernel",
        "code": text,
        "compile_ok": True,
        "correct_4dist": True,
        "speedup_tf32_median": 2.0,
    }


def _anchor_row(index, text="a solid general answer"):
    domain = sft.ANCHOR_DOMAINS[index % len(sft.ANCHOR_DOMAINS)]
    return {"domain": domain, "prompt": f"question {index}", "response": text}


def test_collect_pool_preserves_tool_and_reasoning_fields_and_tools_json(tmp_path):
    row = {
        "candidate_id": "c1",
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "messages": [
            {"role": "user", "content": "what is the weather"},
            {
                "role": "assistant",
                "content": "checking",
                "reasoning_content": "musing about tools",
                "tool_calls": [{"id": "t1", "function": {"name": "get_weather", "arguments": "{}"}}],
                "tool_call_id": "t1",
                "name": "get_weather",
            },
        ],
    }
    pool = sft.collect_pool([row], split="train", source_dataset="s", retention_reason="r", count_tokens=len)
    assert len(pool) == 1
    message = pool[0]["messages"][1]
    assert message["tool_calls"] == row["messages"][1]["tool_calls"]
    assert message["tool_call_id"] == "t1"
    assert message["name"] == "get_weather"
    assert message["reasoning_content"] == "musing about tools"
    assert json.loads(pool[0]["tools"])[0]["function"]["name"] == "get_weather"
    assert pool[0]["assistant_tokens"] == len(sft.assistant_text(pool[0]["messages"]))


def test_anchor_share_is_zero_when_the_cuda_pool_is_empty():
    rows, stats = sft.build_sft_dataset(
        direct_rows=[],
        cudallm_rows=[],
        repair_rows=[],
        contrastive_rows=[],
        anchor_rows=[_anchor_row(i) for i in range(8)],
        count_tokens=len,
        total_target_tokens=10000,
        min_speedup=1.0,
    )
    assert rows == []
    assert stats["by_retention_reason_tokens"] == {}


def test_anchor_share_is_capped_at_a_quarter_of_a_small_cuda_pool():
    rows, stats = sft.build_sft_dataset(
        direct_rows=[_cuda_row(f"d{i}") for i in range(10)],
        cudallm_rows=[],
        repair_rows=[],
        contrastive_rows=[],
        anchor_rows=[_anchor_row(i, text="x" * 100) for i in range(80)],
        count_tokens=len,
        total_target_tokens=100000,
        min_speedup=1.0,
    )
    assert rows
    total = stats["assistant_tokens_total"]
    anchor_tokens = sum(
        v["tokens"] for k, v in stats["by_retention_reason_tokens"].items() if k.startswith("general_anchor")
    )
    assert anchor_tokens / total <= 0.25


def test_anchor_share_is_near_twenty_percent_on_an_ample_cuda_pool():
    rows, stats = sft.build_sft_dataset(
        direct_rows=[_cuda_row(f"d{i}", text="y" * 100) for i in range(120)],
        cudallm_rows=[],
        repair_rows=[],
        contrastive_rows=[],
        anchor_rows=[_anchor_row(i, text="x" * 100) for i in range(80)],
        count_tokens=len,
        total_target_tokens=10000,
        min_speedup=1.0,
    )
    total = stats["assistant_tokens_total"]
    anchor_tokens = sum(
        v["tokens"] for k, v in stats["by_retention_reason_tokens"].items() if k.startswith("general_anchor")
    )
    share = anchor_tokens / total
    assert 0.15 <= share <= 0.25


def test_build_smpo_pairs_emits_prompt_chosen_rejected_message_lists():
    contrastive = {
        "candidate_id": "k3c",
        "task_id": "level1/1",
        "k1_candidate_id": "k1c",
        "k3_code": "class ModelNew:\n    fast = 1",
        "ref_code": "class Model:\n    pass",
        "compile_ok": True,
        "correct_4dist": True,
        "speedup_tf32_median": 3.0,
    }
    verified = [
        {
            "candidate_id": "k1c",
            "code": "class ModelNew:\n    slow = 1",
            "compile_ok": True,
            "correct_4dist": True,
            "speedup_tf32_median": 1.5,
        }
    ]
    pairs = sft.build_smpo_pairs([contrastive], verified, len)
    assert len(pairs) == 1
    pair = pairs[0]
    assert [m["role"] for m in pair["prompt"]] == ["user"]
    assert [m["role"] for m in pair["chosen"]] == ["assistant"]
    assert [m["role"] for m in pair["rejected"]] == ["assistant"]
    assert "fast" in pair["chosen"][0]["content"]
    assert "slow" in pair["rejected"][0]["content"]
    assert "ModelNew" in pair["prompt"][0]["content"]
    assert pair["rejected_candidate_id"] == "k1c"
    assert pair["k1_speedup_tf32_median"] < pair["k3_speedup_tf32_median"]


def test_build_smpo_pairs_skips_slow_or_unverified_k3_rows():
    verified = [{"candidate_id": "k1c", "code": "slow", "compile_ok": True, "correct_4dist": True, "speedup": 0.5}]
    slow = {
        "candidate_id": "k3c",
        "k1_candidate_id": "k1c",
        "k3_code": "code",
        "ref_code": "ref",
        "compile_ok": True,
        "correct_4dist": True,
        "speedup_tf32_median": 0.9,
    }
    unverified = {"candidate_id": "k3d", "k1_candidate_id": "k1c", "k3_code": "code", "ref_code": "ref"}
    assert sft.build_smpo_pairs([slow], verified, len) == []
    assert sft.build_smpo_pairs([unverified], verified, len) == []


# ---------------------------------------------------------------------------
# configs -- mandatory Gemma-4 and SMPO invariants, single White Circle checklist
# ---------------------------------------------------------------------------

INVARIANTS = {
    "attn_implementation": "sdpa",
    "moe_balancing": "none",
    "expert_parallel_size": 1,
    "fsdp_reshard_after_forward": False,
    "use_peft": True,
    "lora_r": 64,
    "lora_alpha": 128,
}


@pytest.mark.parametrize("config_name", ["r01_sft_gemma4_lora.yaml", "r02_smpo_gemma4_lora.yaml"])
def test_gemma4_configs_hold_the_shared_mandatory_invariants(config_name):
    cfg = yaml.safe_load((CONFIGS / config_name).read_text(encoding="utf-8"))
    for key, expected in INVARIANTS.items():
        assert cfg[key] == expected, f"{config_name}: {key}"
    assert cfg["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert cfg["gradient_checkpointing"] is True
    assert cfg["max_length"] == 8192
    assert cfg["chat_template"].endswith("gemma4-reasoning-effort.jinja")


def test_sft_config_pins_completions_only_and_the_gemma4_packing_contract():
    cfg = yaml.safe_load((CONFIGS / "r01_sft_gemma4_lora.yaml").read_text(encoding="utf-8"))
    assert cfg["train_on_completions_only"] is True
    assert cfg["force_chat_template"] is True
    assert cfg["packing"] is True
    assert cfg["assistant_message_template"] == "<|turn>model\n"
    assert cfg["pad_token"] == "<pad>"
    assert cfg["tools_field"] == "tools"


def test_smpo_config_never_trains_ce_on_the_rejected_kernel():
    cfg = yaml.safe_load((CONFIGS / "r02_smpo_gemma4_lora.yaml").read_text(encoding="utf-8"))
    assert cfg["chosen_sft_ratio"] == 1.0
    assert cfg["beta"] == 1.0
    assert cfg["loss_type"] == "smooth_lower_bound"
    assert cfg["max_prompt_length"] == 4096


def test_whitecircle_checklist_is_one_single_policy_with_named_terms():
    policy = json.loads((CONFIGS / "whitecircle_cuda_checklist.json").read_text(encoding="utf-8"))
    assert list(policy) == ["cuda_kernel_audit"]
    body = policy["cuda_kernel_audit"]
    assert body["checklist"] == "CUDA Kernel Audit"
    assert len(body["items"]) == 5
    for item in body["items"]:
        assert item["name"]
        assert item["flagged_content"] and item["allowed_content"]


# ---------------------------------------------------------------------------
# wave drivers -- --help / --dry-run exits and the $110 reserve guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    ["competition.pipeline.run_wave3a", "competition.pipeline.run_wave3b", "competition.pipeline.run_wave4"],
)
def test_wave_driver_help_exits_zero(module):
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "module",
    ["competition.pipeline.run_wave3a", "competition.pipeline.run_wave3b", "competition.pipeline.run_wave4"],
)
def test_wave_driver_subcommand_help_exits_zero(module):
    name = module.rsplit(".", 1)[-1]
    subcommand = {"run_wave3a": "preflight", "run_wave3b": "smoke-sft", "run_wave4": "wc-calibrate"}[name]
    result = subprocess.run(
        [sys.executable, "-m", module, subcommand, "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("module", "subcommand"),
    [
        ("competition.pipeline.run_wave3a", "preflight"),
        ("competition.pipeline.run_wave3b", "smoke-sft"),
        ("competition.pipeline.run_wave4", "wc-calibrate"),
    ],
)
def test_wave_driver_key_dry_run_subcommands_exit_zero(module, subcommand):
    result = subprocess.run(
        [sys.executable, "-m", module, subcommand, "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_wave3b_budget_guard_keeps_the_hundred_ten_dollar_reserve(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"provider": "hf_jobs", "usd_est": 50.0}) + "\n", encoding="utf-8")
    summary = wave3b.check_hf_budget("h200", "1h", ledger_path=ledger)
    assert summary["remaining_after_max_usd"] >= wave3b.HF_RESERVE_FLOOR_USD
    ledger.write_text(json.dumps({"provider": "hf_jobs", "usd_est": 200.0}) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="reserve_floor"):
        wave3b.check_hf_budget("h200", "2h", ledger_path=ledger)
    with pytest.raises(ValueError, match="flavor"):
        wave3b.check_hf_budget("v100", "1h", ledger_path=ledger)


def test_wave4_budget_guard_refuses_jobs_that_breach_the_final_eval_reserve(tmp_path, monkeypatch):
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"provider": "hf_jobs", "usd_est": 100.0}) + "\n", encoding="utf-8")
    monkeypatch.setattr(wave4, "LEDGER_PATH", ledger)
    wave4._assert_budget(flavor="h200", timeout="2h", dry_run=True, label="cheap")
    with pytest.raises(SystemExit, match="reserve"):
        wave4._assert_budget(flavor="h200", timeout="20h", dry_run=True, label="too-big")


def test_wave3a_budget_cap_warns_only_in_dry_run(monkeypatch):
    monkeypatch.setattr(wave3a, "_ledger_spend", lambda: {"hf_jobs": 175.0})
    with pytest.raises(RuntimeError, match="cap exceeded"):
        wave3a._check_hf_budget("h200", "2h", dry_run=False)
    assert wave3a._check_hf_budget("h200", "2h", dry_run=True) == 10.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
