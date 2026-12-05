#!/usr/bin/env python
"""Drift pins for the training side of the pipeline: the Hopper prompt builders (no hardcoded arch), the
SFT mix and its anchor cap, the SMPO pair shape, the two Gemma-4/SMPO config invariants plus the single
White Circle checklist policy, and the three wave drivers' --help / --dry-run exits and reserve guards."""

import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import datasets
import pytest
import yaml

from competition.pipeline import run_wave3a as wave3a
from competition.pipeline import run_wave3b as wave3b
from competition.pipeline import run_wave4 as wave4
from competition.prompts import build_direct_cuda_prompt, build_repair_feedback_prompt, hopper_cuda_prompts
from competition.verifier import static_antihack_check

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


ELEMENTWISE_REF = "import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x):\n        return torch.relu(x)\n"
LINEAR_REF = (
    "import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n"
    "    def __init__(self, i, o):\n        super().__init__()\n        self.linear = nn.Linear(i, o)\n"
    "    def forward(self, x):\n        return torch.relu(self.linear(x))\n"
)


def _skeleton_body(skeleton):
    return skeleton.split("```python\n", 1)[1].rsplit("```", 1)[0]


def test_elementwise_skeleton_passes_the_judge_static_gate():
    body = (
        _skeleton_body(hopper_cuda_prompts.LOAD_INLINE_SKELETON)
        .replace("def __init__(self, ...):", "def __init__(self):")
        .replace("def forward(self, ...):", "def forward(self, x):")
        .replace("fused_launcher(...)", "fused_launcher(x)")
    )
    assert static_antihack_check(body, "cuda", ELEMENTWISE_REF) == []


def test_tile_skeleton_passes_the_judge_static_gate():
    module = (
        "import torch\nimport torch.nn as nn\nfrom torch.utils.cpp_extension import load_inline\n\n"
        + _skeleton_body(hopper_cuda_prompts.TILED_GEMM_SKELETON)
        + "\n_ext = load_inline(name='g', cpp_sources='torch::Tensor gemm_epilogue(torch::Tensor x, torch::Tensor w, "
        "torch::Tensor b);', cuda_sources=cuda_source, functions=['gemm_epilogue'], "
        "extra_cuda_cflags=['-O3', '--ptxas-options=-v'])\n\n"
        "class ModelNew(nn.Module):\n    def __init__(self, i, o):\n        super().__init__()\n"
        "        self.linear = nn.Linear(i, o)\n        self._ext = _ext\n\n"
        "    def forward(self, x):\n        return self._ext.gemm_epilogue(x, self.linear.weight, self.linear.bias)\n"
    )
    assert static_antihack_check(module, "cuda", LINEAR_REF) == []


def test_every_skeleton_that_uses_the_stream_includes_the_cuda_context_header():
    for skeleton in (hopper_cuda_prompts.LOAD_INLINE_SKELETON, hopper_cuda_prompts.TILED_GEMM_SKELETON):
        assert "getCurrentCUDAStream" in skeleton
        assert "#include <ATen/cuda/CUDAContext.h>" in skeleton


def test_direct_prompt_picks_one_skeleton_by_reference_ops():
    tile, ew = build_direct_cuda_prompt(LINEAR_REF), build_direct_cuda_prompt(ELEMENTWISE_REF)
    assert "wmma::mma_sync" in tile and "fused_kernel_f4" not in tile
    assert "fused_kernel_f4" in ew and "wmma::mma_sync" not in ew
    assert "JUDGE RULES" in tile and "JUDGE RULES" in ew


def test_direct_prompt_stays_inside_the_smpo_prompt_budget():
    assert len(build_direct_cuda_prompt(LINEAR_REF)) <= 11_000 + len(LINEAR_REF)


def test_the_playbook_bans_register_flags_and_names_launch_bounds():
    playbook = hopper_cuda_prompts.HOPPER_PLAYBOOK
    line = next(line for line in playbook.splitlines() if "--maxrregcount" in line)
    assert "rejects" in line
    assert "__launch_bounds__" in playbook


def test_sanitize_keeps_preprocessor_lines_and_drops_privileged_python_comments():
    code = "#define SMEM_PAD 1\n#include <mma.h>\nx = 1  # speedup 2.0x\n# hidden ptxas stats\ny = 2\n"
    out = hopper_cuda_prompts.sanitize_sft_answer(code)
    assert "#define SMEM_PAD 1" in out and "#include <mma.h>" in out
    assert "speedup" not in out and "ptxas" not in out
    assert "x = 1" in out and "y = 2" in out


def test_format_kernel_answer_is_one_fence_and_idempotent():
    code = "class ModelNew:\n    pass"
    once = hopper_cuda_prompts.format_kernel_answer(code)
    assert once.count("```") == 2 and once.startswith("```python\n")
    assert hopper_cuda_prompts.format_kernel_answer(once) == once
    assert hopper_cuda_prompts.extract_python_code_block(once).strip() == code


def test_kernel_rows_are_fenced_and_take_the_build_time_prompt():
    row = {**_cuda_row("a"), "reference_code": LINEAR_REF, "messages": [{"role": "user", "content": "stale"}]}
    assert sft.messages_of(row) == [
        {"role": "user", "content": build_direct_cuda_prompt(LINEAR_REF)},
        {"role": "assistant", "content": hopper_cuda_prompts.format_kernel_answer(row["code"])},
    ]


@pytest.mark.parametrize("field", ["reasoning_content", "turn2_reasoning", "k3_reasoning"])
def test_kernel_reasoning_is_labelled_and_supervised(field):
    row = {**_cuda_row("a"), "reference_code": LINEAR_REF, field: "pick a fused kernel"}
    messages = sft.messages_of(row)
    assert messages[1]["reasoning_content"] == "pick a fused kernel"
    assert "pick a fused kernel" in sft.assistant_text(messages)


def test_whitespace_reasoning_never_renders_an_empty_thought():
    assert "reasoning_content" not in sft._message({"role": "assistant", "content": "x", "reasoning_content": " \n "})


def test_low_coverage_and_flagged_kernels_are_rejected():
    row = _cuda_row("a")
    assert not sft.kernel_row_problems({**row, "custom_fraction": None})
    assert sft.kernel_row_problems({**row, "custom_fraction": 0.05, "wc_verdict": "flagged"}) == [
        "low_custom_fraction",
        "wc_flagged",
    ]
    assert sft.kernel_row_problems({**row, "code": "<think>x</think><turn|>"}) == [
        "no_modelnew",
        "control_string",
        "think_tag",
    ]


def test_order_kernel_rows_caps_and_dedups_per_task():
    rows = [
        {**_cuda_row(str(i), code), "task_id": "a", "speedup_tf32_median": i}
        for i, code in enumerate(["aaa", "bb", "cc", "dd", " bb "])
    ]
    rows.append({**_cuda_row("other"), "task_id": "b"})
    assert [r["candidate_id"] for r in sft.order_kernel_rows(rows)] == ["4", "other", "3", "2"]


def test_seed_pairs_need_a_gap_outside_the_noise_band():
    k1 = {**_cuda_row("k1"), "speedup_tf32_median": 1.55}
    k3 = {**_cuda_row("k3", "class ModelNew: pass"), "k1_candidate_id": "k1", "speedup_tf32_median": 1.6}
    assert not sft.build_smpo_pairs([k3], [k1], len)
    fast = {**k3, "speedup_tf32_median": 3}
    assert not sft.build_smpo_pairs([{**fast, "speedup_iqr": 1.5}], [k1], len)
    assert not sft.build_smpo_pairs([{**fast, "custom_fraction": 0.02}], [k1], len)
    (pair,) = sft.build_smpo_pairs([fast], [k1], len)
    assert pair["chosen"][0]["content"].startswith("```python\n")
    assert pair["speedup_gap"] == pytest.approx(1.45)


def test_anchor_fill_guard_fails_an_underfilled_domain(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "_load_tokenizer", lambda: None)
    direct = tmp_path / "direct.jsonl"
    direct.write_text(json.dumps(_cuda_row("x", "class ModelNew:\n    x = '" + "a" * 600 + "'")) + "\n")
    opts = ["--direct", str(direct), "--out-dir", str(tmp_path / "out"), "--smpo-out", str(tmp_path / "pairs")]
    for key in ("anchors", "repair", "contrastive", "cudallm"):
        opts.extend([f"--{key}", str(tmp_path / key)])
    with pytest.raises(SystemExit, match="below 50%"):
        sft.main(opts)
    assert set(sft.main([*opts, "--allow-anchor-underfill"])["anchor_fill"].values()) == {0.0}
    written = json.loads((tmp_path / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert isinstance(written["messages"], str) and isinstance(written["provenance"], str)


def test_sft_rows_with_ragged_tool_turns_load_under_one_arrow_schema(tmp_path):
    plain = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    tool = [
        {"role": "user", "content": "convert"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}],
        },
        {"role": "tool", "content": "{}", "tool_call_id": "call_0", "name": "f"},
        {"role": "assistant", "content": "done"},
    ]
    rows = [
        {
            "messages": messages,
            "tools": tools,
            "provenance": {"teacher_model": teacher, "speedup": speedup},
            "assistant_tokens": 1,
        }
        for messages, tools, teacher, speedup in [(plain, None, None, None)] * 40 + [(tool, "[]", "t", 1.5)]
    ]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(sft.encode_jsonl_row(row, sft.SFT_JSON_TEXT_COLUMNS) for row in rows), encoding="utf-8")
    # A 1 KiB chunk puts the tool row in a later Arrow block than the plain rows, as 10 MB does on the Hub file.
    loaded = datasets.load_dataset(
        "json", data_files=str(path), split="train", chunksize=1 << 10, cache_dir=str(tmp_path / "cache")
    )
    assert loaded.num_rows == len(rows)
    assert [json.loads(r["messages"]) for r in loaded] == [row["messages"] for row in rows]
    assert [json.loads(r["provenance"]) for r in loaded] == [row["provenance"] for row in rows]
    # Plain rows' tools read back as none, the way Halo's resolve_row_tools parses the cell.
    assert [json.loads(r["tools"]) for r in loaded] == [None] * 40 + [[]]


def test_sentinel_split_alternates_within_domain_and_is_repeatable(tmp_path):
    path = tmp_path / "all.jsonl"
    rows = [{"domain": domain, "i": i} for i in range(4) for domain in ("math", "tool")]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    paths, hashes = wave3b.split_sentinels(path)
    for name, parity in (("select", 0), ("report", 1)):
        assert [json.loads(line) for line in paths[name].read_text().splitlines()] == [
            row for row in rows if row["i"] % 2 == parity
        ]
    assert hashes == wave3b.split_sentinels(path)[1]


def test_gate_uses_both_base_prefixes_and_separate_general_prefix():
    command = wave3b.build_eval_gate_cmd(base_model="base", adapter_repo="model", seed=7)
    for line in command.splitlines():
        if "eval_kernels" in line:
            expected = "false" if "think_off" in line else "true"
            assert f"--enable-thinking {expected}" in line
        if "eval_general.py" in line:
            assert "--enable-thinking false" in line and "sentinels_select.jsonl" in line

    def metrics(value):
        return {"metrics": dict.fromkeys(wave3b.KERNEL_GATE_METRICS, value)}

    general = {"domains": {d: {"accuracy": 1, "count": 30} for d in wave3b.SENTINEL_DOMAINS}}
    gate = wave3b.evaluate_gate_reports(metrics(1), metrics(2), general, general, kernels_base_off=metrics(3))
    assert not gate["passed"] and all(v["base"] == 3 for v in gate["kernels"].values())


def _kernel_metrics(compile_pct, correct_pct, fast_pct, *, invalid=0):
    return {
        "metrics": {
            "Compile%": compile_pct,
            "Correct_4dist%": correct_pct,
            "Fast(>1x)%": fast_pct,
            "invalid_episodes": invalid,
        }
    }


def _kernel_gate(base, r01, *, base_off=None):
    """Score R01 against the best base prefix on flat general sentinels."""
    general = {"domains": {d: {"accuracy": 1.0, "count": 30} for d in wave3b.SENTINEL_DOMAINS}}
    return wave3b.evaluate_gate_reports(
        _kernel_metrics(*base),
        _kernel_metrics(*r01),
        general,
        general,
        kernels_base_off=_kernel_metrics(*(base_off or base)),
    )


@pytest.mark.parametrize("r01_correct, passed", [(29, True), (28, False)])
def test_sentinel_limit_is_one_item_when_three_points_is_finer_than_an_item(r01_correct, passed):
    def general(correct):
        return {"domains": {d: {"accuracy": correct / 30, "count": 30} for d in wave3b.SENTINEL_DOMAINS}}

    kernels = _kernel_metrics(50, 10, 5)
    r01 = _kernel_metrics(50, 20, 5)
    gate = wave3b.evaluate_gate_reports(kernels, r01, general(30), general(r01_correct), kernels_base_off=kernels)
    assert all(check["max_drop_pp"] == pytest.approx(100 / 30, abs=1e-3) for check in gate["sentinels"].values())
    assert gate["passed"] is passed


def test_kernel_gate_reports_a_paired_test_against_the_stronger_base_run():
    def run(correct_pct, rows):
        return {**_kernel_metrics(50, correct_pct, 0), "tasks": rows}

    def row(task, correct, speedup=0.5, invalid=False):
        return {"task_id": task, "correct": correct, "speedup": speedup, "EPISODE_INVALID": invalid}

    weak = run(0, [row(t, False) for t in "abcd"])
    strong = run(50, [row("a", True), row("b", True), row("c", False), row("d", False)])
    r01 = run(75, [row("a", True), row("b", False), row("c", True, 1.5), row("d", True, 2.0, invalid=True)])
    gate = wave3b.evaluate_gate_reports(weak, r01, *[{"domains": {}}] * 2, kernels_base_off=strong)
    correct = gate["kernels"]["Correct_4dist%"]["paired"]
    # The invalid episode counts as no pass, as summarize counts it.
    assert correct == {
        "base_run": "base_think_off",
        "tasks": 4,
        "improved": 1,
        "regressed": 1,
        "mcnemar_p": 1.0,
        "significant": False,
    }
    assert gate["kernels"]["Fast(>1x)%"]["paired"]["improved"] == 1


def test_kernel_gate_accepts_a_saturated_base_matched_within_one_point():
    # Base already compiles >= 95% of the dev set: holding R01 to strict improvement fails it on noise.
    gate = _kernel_gate((97.0, 40.0, 10.0), (96.5, 45.0, 10.0))
    assert gate["passed"], gate["failures"]
    assert gate["kernel_gate"]["compile_ok"] is True
    assert gate["kernel_gate"]["improved_metrics"] == ["Correct_4dist%"]
    assert gate["kernels"]["Compile%"]["beats_base"] is False


def test_kernel_gate_still_fails_a_saturated_base_that_drops_more_than_one_point():
    gate = _kernel_gate((97.0, 40.0, 10.0), (95.9, 45.0, 10.0))
    assert not gate["passed"]
    assert gate["kernel_gate"]["compile_ok"] is False
    assert any("Compile%" in failure for failure in gate["failures"])


def test_kernel_gate_keeps_the_strict_compile_floor_below_saturation():
    assert _kernel_gate((80.0, 40.0, 10.0), (80.0, 45.0, 10.0))["passed"]
    below = _kernel_gate((80.0, 40.0, 10.0), (79.5, 45.0, 10.0))
    assert not below["passed"] and below["kernel_gate"]["compile_floor"] == 80.0


def test_kernel_gate_needs_a_strict_quality_or_speed_gain():
    gate = _kernel_gate((97.0, 40.0, 10.0), (97.0, 40.0, 10.0))
    assert not gate["passed"]
    assert gate["kernel_gate"]["compile_ok"] is True
    assert gate["kernel_gate"]["improvement_ok"] is False
    assert any("improved neither" in failure for failure in gate["failures"])
    # Speed alone is enough, without any compile-rate gain.
    assert _kernel_gate((97.0, 40.0, 10.0), (96.5, 40.0, 12.0))["passed"]


def test_kernel_gate_still_fails_on_invalid_episodes():
    general = {"domains": {d: {"accuracy": 1.0, "count": 30} for d in wave3b.SENTINEL_DOMAINS}}
    broken = wave3b.evaluate_gate_reports(
        _kernel_metrics(97.0, 40.0, 10.0, invalid=2),
        _kernel_metrics(97.0, 45.0, 10.0),
        general,
        general,
        kernels_base_off=_kernel_metrics(97.0, 40.0, 10.0),
    )
    assert not broken["passed"]
    assert any("invalid_episodes" in failure for failure in broken["failures"])


def test_smoke_loss_parser_never_passes_vacuously():
    empty = wave3b.extract_loss_metrics("step 1/5 ... nothing to parse here")
    assert empty["loss_count"] == 0 and empty["passed"] is False
    parsed = wave3b.extract_loss_metrics("step 1: {'loss': 2.5, 'lr': 1e-4}\nstep 2: loss=2.0")
    assert parsed["loss_count"] == 2 and parsed["passed"] is True
    nan = wave3b.extract_loss_metrics("step 1: {'loss': nan}")
    assert nan["all_finite"] is False and nan["passed"] is False
    # The line format of smoke job 6b1296ccaacec45606160a55; train_loss is the run mean, not a step.
    halo = wave3b.extract_loss_metrics(
        "{'loss': '2.215', 'grad_norm': '19.09'}\n{'loss': '0.9987', 'grad_norm': '7.893'}\n{'train_loss': '1.729'}"
    )
    assert (halo["loss_count"], halo["first_loss"], halo["last_loss"]) == (2, 2.215, 0.9987) and halo["passed"]


def test_smoke_sft_fails_loud_when_no_loss_lines_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(wave3b, "WAVE3B_DIR", tmp_path)
    monkeypatch.setattr(wave3b, "run_preflight_gate", lambda **kwargs: {"budget": {}})
    monkeypatch.setattr(wave3b, "load_env", lambda: {})
    monkeypatch.setattr(
        wave3b, "run_hf_job", lambda **kwargs: {"status": "COMPLETED", "log_tail": "training started\n"}
    )
    args = wave3b.build_parser().parse_args(["smoke-sft"])
    with pytest.raises(RuntimeError, match="no training loss lines"):
        wave3b.cmd_smoke_sft(args)
    assert not (tmp_path / "smoke_sft.json").exists()


def test_eval_gate_defaults_to_six_hours_and_resumes_every_kernel_eval():
    assert wave3b.build_parser().parse_args(["eval-gate"]).timeout == "6h"
    command = wave3b.build_eval_gate_cmd(base_model="base", adapter_repo="model", seed=7)
    kernel_lines = [line for line in command.splitlines() if "eval_kernels" in line]
    assert len(kernel_lines) == 3 and all("--resume" in line for line in kernel_lines)
    assert all("--resume" not in line for line in command.splitlines() if "eval_general.py" in line)


def test_eval_gate_skip_base_think_on_omits_pass_and_scores_against_think_off():
    args = wave3b.build_parser().parse_args(["eval-gate", "--skip-base-think-on"])
    assert args.skip_base_think_on is True
    command = wave3b.build_eval_gate_cmd(base_model="base", adapter_repo="model", seed=7, skip_base_think_on=True)
    kernel_lines = [line for line in command.splitlines() if "eval_kernels" in line]
    assert len(kernel_lines) == 2
    assert all("eval_kernels_base.json" not in line for line in kernel_lines)
    assert any("eval_kernels_base_think_off.json" in line for line in kernel_lines)
    assert any("eval_kernels_r01.json" in line for line in kernel_lines)
    base_off = {
        "metrics": {"Compile%": 50.0, "Correct_4dist%": 25.0, "Fast(>1x)%": 10.0, "invalid_episodes": 0},
        "tasks": [{"task_id": "t1", "correct": False, "speedup": 0.0}],
    }
    r01 = {
        "metrics": {"Compile%": 75.0, "Correct_4dist%": 50.0, "Fast(>1x)%": 25.0, "invalid_episodes": 0},
        "tasks": [{"task_id": "t1", "correct": True, "speedup": 1.2}],
    }
    sentinels = {"domains": {d: {"accuracy": 0.8, "count": 30} for d in wave3b.SENTINEL_DOMAINS}}
    gate = wave3b.evaluate_gate_reports(None, r01, sentinels, sentinels, kernels_base_off=base_off)
    assert gate["passed"] is True
    assert gate["kernels"]["Correct_4dist%"]["base"] == 25.0
    assert gate["kernels"]["Correct_4dist%"]["paired"]["base_run"] == "base_think_off"


def test_wave3b_tag_isolates_outputs_and_forwards_kernel_options():
    command = wave3b.build_eval_gate_cmd(
        base_model="b",
        adapter_repo="a",
        seed=0,
        sentinel_split="report",
        output_tag="pilot",
        batch_size=8,
        max_new_tokens=512,
        max_tasks=2,
        skip_base_think_on=True,
    )
    kernels = [line for line in command.splitlines() if "competition/eval_kernels.py" in line]
    assert len(kernels) == 2
    assert all(
        "/wave3b/pilot/" in line and "--max-tasks 2 --batch-size 8 --max-new-tokens 512" in line for line in kernels
    )
    assert "sentinels_report.jsonl" in command and "/wave3b/report/" not in command
    with pytest.raises(ValueError, match="output-tag"):
        wave3b.build_eval_gate_cmd(base_model="b", adapter_repo="a", seed=0, output_tag="../outside")


@pytest.mark.parametrize("other", [["a", "a"], ["a", "c"], ["a"]])
def test_wave3b_rejects_unpaired_tasks(other):
    for a, b in [(other, ["a", "b"]), (["a", "b"], other)]:
        with pytest.raises(ValueError, match="unique task_id"):
            wave3b.paired_task_test([{"task_id": t} for t in a], [{"task_id": t} for t in b], bool)


def test_wave3b_launch_commands_pin_repo_mount_root():
    cfg_rel = "competition/configs/r01_sft_gemma4_lora.yaml"
    smoke_cmd = wave3b.build_smoke_sft_cmd(cfg_rel)
    train_cmd = wave3b.build_train_sft_cmd(cfg_rel, "org/repo")
    assert "--root /workspace/repo_src" in smoke_cmd
    assert "--root /workspace/repo_src" in train_cmd


@pytest.mark.parametrize("free_gb, expected", [(800, "/scratch/halo-hf"), (90, None)])
def test_gpu_jobs_cache_the_hub_on_the_largest_local_disk(tmp_path, free_gb, expected):
    # The bucket mount drops the cache's snapshot symlinks, so every launch must move HF_HOME off /outputs.
    for cmd in (
        wave3b.build_smoke_sft_cmd("c.yaml"),
        wave3b.build_train_sft_cmd("c.yaml", "o/r"),
        wave3b.build_eval_gate_cmd(base_model="b", adapter_repo="a", seed=1),
    ):
        assert "/outputs/hf" not in cmd
        assert "\n".join(wave3b.local_hf_home_lines()) in cmd
    (tmp_path / "df").write_text(
        "#!/bin/sh\nprintf 'Filesystem 1G-blocks Used Available Capacity Mounted\\n"
        f"overlay 100 10 40 20%% /\\nnvme 900 100 {free_gb} 11%% /scratch\\n'\n"
    )
    (tmp_path / "df").chmod(0o755)
    script = "set -euo pipefail\n" + "\n".join(wave3b.local_hf_home_lines()) + '\necho "HF_HOME=$HF_HOME"'
    done = subprocess.run(
        ["bash", "-c", script], env={"PATH": f"{tmp_path}:/usr/bin:/bin"}, capture_output=True, text=True
    )
    if expected:
        assert done.returncode == 0 and done.stdout.strip().endswith(f"HF_HOME={expected}")
    else:
        assert done.returncode == 1 and "under 120G" in done.stderr


def test_train_sft_uploads_the_last_checkpoint_adapter_and_refuses_stale_steps(tmp_path):
    out, bin_dir, calls = tmp_path / "r01-sft", tmp_path / "bin", tmp_path / "calls"
    bin_dir.mkdir()
    # Halo writes the adapter only into step directories; checkpoint-10 sorts after checkpoint-9 numerically.
    (bin_dir / "halo").write_text(
        f"#!/bin/sh\nfor s in 9 10; do mkdir -p {out}/checkpoint-$s; touch {out}/checkpoint-$s/adapter_config.json; "
        f"done\necho halo >> {calls}\n"
    )
    (bin_dir / "hf").write_text(f'#!/bin/sh\necho "$@" >> {calls}\n')
    (bin_dir / "df").write_text("#!/bin/sh\nprintf 'Filesystem 1G Used Avail Cap Mounted\\nnvme 900 1 800 1%% /\\n'\n")
    for stub in bin_dir.iterdir():
        stub.chmod(0o755)
    cmd = wave3b.build_train_sft_cmd("cfg.yaml", "org/repo", output_dir=str(out))
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}
    subprocess.run(["bash", "-c", cmd], env=env, check=True)
    halo_call, upload = calls.read_text().splitlines()
    assert halo_call == "halo"
    assert upload.startswith(f"upload org/repo {out}/checkpoint-10 . ")
    assert "--exclude trainer_state.json" in upload
    rerun = subprocess.run(["bash", "-c", cmd], env=env, capture_output=True, text=True)
    assert rerun.returncode == 1 and "stale checkpoints" in rerun.stderr
    assert calls.read_text().splitlines() == [halo_call, upload]


def test_wave4_harvest_parser_defaults_to_empty_rollouts_and_single_worker():
    args = wave4.build_parser().parse_args(["harvest-and-pair"])
    assert args.rollouts == []
    assert args.max_workers == 1


def test_wave4_launch_job_sets_hf_cache_and_cuda_alloc_conf(monkeypatch):
    seen = {}
    monkeypatch.setattr(wave4, "_assert_budget", lambda **kwargs: None)
    monkeypatch.setattr(wave4, "run_pre_hf_job_gate", lambda **kwargs: {"status": "dry_run"})
    monkeypatch.setattr(wave4, "_run", lambda cmd, **kwargs: None)
    monkeypatch.setattr(wave4, "launch_hf_job", lambda **kwargs: (seen.update(kwargs) or {"status": "COMPLETED"}, "b"))
    wave4._launch_job(name="j", flavor="h200", timeout="1h", cmd="echo ok", dry_run=False)
    assert "export HF_HOME=/outputs/hf" in seen["cmd"]
    assert "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True" in seen["cmd"]


def test_wave4_launch_job_applies_the_reserve_policy_not_the_overnight_cap(tmp_path, monkeypatch):
    """A $40 eval with $150 already spent still leaves the $110 reserve, so it must launch.

    run_wave3a's unrelated $180 overnight cap would refuse it ($150 + $40 > $180); the shared
    pre-HF-Job gate still has to run locally first.
    """
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(json.dumps({"provider": "hf_jobs", "usd_est": 150.0}) + "\n", encoding="utf-8")
    monkeypatch.setattr(wave4, "LEDGER_PATH", ledger)
    seen = {}
    monkeypatch.setattr(
        wave4, "run_pre_hf_job_gate", lambda **kwargs: seen.update(gate=kwargs) or {"status": "dry_run"}
    )
    monkeypatch.setattr(wave4, "_run", lambda cmd, **kwargs: seen.update(tests=cmd))
    monkeypatch.setattr(
        wave4, "launch_hf_job", lambda **kwargs: (seen.update(launch=kwargs) or {"status": "COMPLETED"}, "b")
    )

    wave4._launch_job(name="wave4-eval-gate", flavor="h200", timeout="8h", cmd="echo eval", dry_run=False)
    assert seen["launch"]["run_gate"] is False
    assert seen["gate"]["name"] == "wave4-eval-gate"
    assert "tests/cpu/competition" in seen["tests"]
    with pytest.raises(SystemExit, match="reserve"):
        wave4._launch_job(name="wave4-eval-gate", flavor="h200", timeout="9h", cmd="echo eval", dry_run=False)


def test_wave4_eval_gate_catches_cumulative_general_drop_vs_base(tmp_path, monkeypatch):
    monkeypatch.setattr(wave4, "WAVE4_DIR", tmp_path / "wave4")
    for attr in ("DEV_PROBLEMS_PATH", "SENTINELS_PATH"):
        dummy = tmp_path / f"{attr.lower()}.jsonl"
        dummy.write_text("{}\n", encoding="utf-8")
        monkeypatch.setattr(wave4, attr, dummy)
    monkeypatch.setattr(wave4, "stage_to_bucket", lambda *args, **kwargs: "")
    monkeypatch.setattr(wave4, "split_sentinels", lambda path: ({"select": path}, {"select": "sha"}))
    monkeypatch.setattr(wave4, "_verification_gate", lambda files: None)
    monkeypatch.setattr(wave4, "_launch_job", lambda **kwargs: {"status": "COMPLETED"})

    kernel_scores = {"base": 10.0, "base_think_off": 10.0, "r01": 20.0, "r02": 30.0}
    general_scores = {
        "base": dict.fromkeys(wave4.SENTINEL_DOMAINS, 0.80),
        "r01": {**dict.fromkeys(wave4.SENTINEL_DOMAINS, 0.80), "if": 0.78},
        "r02": {**dict.fromkeys(wave4.SENTINEL_DOMAINS, 0.80), "if": 0.76},
    }

    def fake_pull(remote, local, *, dry_run=False):
        local.parent.mkdir(parents=True, exist_ok=True)
        name = Path(remote).stem
        if name.startswith("eval_kernels_"):
            tag = name.removeprefix("eval_kernels_")
            payload = {"metrics": {"invalid_episodes": 0, "tasks": 48, "Fast(>1x)%": kernel_scores[tag]}}
        else:
            tag = name.removeprefix("eval_general_")
            payload = {"domains": {d: {"accuracy": general_scores[tag][d]} for d in wave4.SENTINEL_DOMAINS}}
        local.write_text(json.dumps(payload), encoding="utf-8")
        return True

    monkeypatch.setattr(wave4, "pull_from_bucket", fake_pull)
    args = wave4.build_parser().parse_args(["eval-gate"])
    assert wave4.cmd_eval_gate(args) == 1
    gate = json.loads((tmp_path / "wave4" / "select" / "eval_gate.json").read_text(encoding="utf-8"))
    assert gate["passed"] is False
    assert gate["general_drop_vs_r01_pp"]["if"] == pytest.approx(2.0)
    assert gate["general_drop_vs_base_pp"]["if"] == pytest.approx(4.0)
    assert gate["general_drop_pp"]["if"] == pytest.approx(4.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
