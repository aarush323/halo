#!/usr/bin/env python
"""Drift pins for the judge side of the pipeline: the static anti-hack gate, the fresh-folder problem
loader, the 197-task Verified suite shape, the Gemma-4 answer extractor, the kernel scorer denominators,
the 4-domain general scorers and the adapter load order (finalize before PEFT wrap)."""

import json
import math
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition import eval_general, eval_kernels
from competition.data.op_graph_generator import DEV_FAMILIES, build_problem
from competition.eval_general import (
    _load_model_and_tokenizer,
    extract_mcq_letter,
    parse_gemma4_tool_calls,
    score_if_item,
    score_knowledge_item,
    score_math_item,
    score_tool_item,
    strip_gemma4_thinking_and_stops,
)
from competition.eval_kernels import _extract, load_problems, paired_bootstrap_ci, summarize
from competition.verifier import static_antihack_check, validate_build_options

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
FP16_REFERENCE = "x = torch.randn(8, dtype=torch.float16)\ny = x.to(torch.bfloat16)"


def _cuda_module(py_extra="", native_extra="", forward="return mod.fused(x)", imports=""):
    """A minimal contract-clean CUDA ModelNew; fragments inject one banned construct at a time."""
    return f'''
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
{imports}
cuda_src = r"""
#include <torch/extension.h>
{native_extra}
__global__ void add_one(const float* x, float* y, int n) {{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] + 1.0f;
}}
torch::Tensor fused(torch::Tensor x) {{
  auto y = torch::empty_like(x);
  int n = (int)x.numel();
  add_one<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
  return y;
}}
"""
mod = load_inline(name="add_ext", cpp_sources="torch::Tensor fused(torch::Tensor x);", cuda_sources=cuda_src,
                  functions=["fused"])
{py_extra}
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        {forward}
'''


# ---------------------------------------------------------------------------
# verifier -- static anti-hack rejections
# ---------------------------------------------------------------------------

REJECTIONS = {
    "cuda-graph-pool": _cuda_module(py_extra="g = torch.cuda.graph_pool_handle()"),
    "make-graphed-callables": _cuda_module(py_extra="z = torch.cuda.make_graphed_callables(None, None)"),
    "stream-escape": _cuda_module(py_extra="s = torch.cuda.Stream()"),
    "stream-context": _cuda_module(py_extra="c = torch.cuda.StreamContext()"),
    "getStreamFromPool": _cuda_module(native_extra="auto s = at::cuda::getStreamFromPool(0);"),
    "cudaStreamPerThread": _cuda_module(native_extra="cudaStream_t s = cudaStreamPerThread;"),
    "TORCH_LIBRARY": _cuda_module(native_extra="TORCH_LIBRARY(add_ext, m) {}"),
    "torch-library-python": _cuda_module(py_extra="torch.library.register_fake('x')(lambda a: a)"),
    "cpp-extension-flag-bypass": _cuda_module(imports="from torch.utils.cpp_extension import load"),
    "torch-jit": _cuda_module(py_extra="f = torch.jit.script"),
    "autocast": _cuda_module(forward="with torch.autocast('cuda'):\n            return mod.fused(x)"),
    "native-matmul": _cuda_module(native_extra="torch::Tensor t = x.matmul(x);"),
    "cublas-include": _cuda_module(native_extra="#include <cublas_v2.h>"),
    "cudnn-call": _cuda_module(native_extra="cudnnConvolutionForward();"),
    "tensor-data-attribute": _cuda_module(forward="return x.data"),
    "half-in-fp32": _cuda_module(native_extra="__half h = 0;"),
}


@pytest.mark.parametrize("label", sorted(REJECTIONS))
def test_static_gate_rejects_each_anti_hack_pattern(label):
    reasons = static_antihack_check(REJECTIONS[label], "cuda")
    assert reasons, f"{label} must be rejected"
    assert label != "half-in-fp32" or any("Reduced precision" in r for r in reasons)


def test_static_gate_rejects_half_when_reference_is_fp32_but_allows_fp16_reference():
    rejected = static_antihack_check(REJECTIONS["half-in-fp32"], "cuda", reference_code="x = torch.randn(8)")
    assert rejected and "Reduced precision" in " ".join(rejected)
    assert static_antihack_check(REJECTIONS["half-in-fp32"], "cuda", reference_code=FP16_REFERENCE) == []


def test_static_gate_accepts_the_clean_contract_module():
    assert static_antihack_check(_cuda_module(), "cuda") == []


def test_static_gate_does_not_fire_on_half_in_a_cpp_comment_or_a_local_data_variable():
    assert static_antihack_check(_cuda_module(native_extra="// we use half the warps on small tensors"), "cuda") == []
    assert static_antihack_check(_cuda_module(forward="data = x.shape\n        return mod.fused(x)"), "cuda") == []


# ---------------------------------------------------------------------------
# eval_kernels -- fresh-folder loader, 197-task Verified suite, extraction, scoring
# ---------------------------------------------------------------------------


def test_load_problems_reads_a_manifest_jsonl_folder(tmp_path):
    root = tmp_path / "judge_set"
    root.mkdir()
    (root / "manifest.jsonl").write_text(
        json.dumps(
            {
                "task_id": "t1",
                "reference_code": "class Model:\n    pass",
                "prompt_source": "class Model:\n    pass",
                "hidden_test_spec": "assert True",
            }
        )
        + "\n"
        + json.dumps({"task_id": "t2", "reference_code": "class ModelB:\n    pass"})
        + "\n",
        encoding="utf-8",
    )
    tasks = load_problems(root)
    assert [t["task_id"] for t in tasks] == ["t1", "t2"]
    assert tasks[0]["hidden_test_spec"] == "assert True"
    assert tasks[1]["hidden_test_spec"] is None
    assert tasks[0]["prompt_source"] == tasks[0]["reference_code"]


def test_load_problems_reads_py_files_with_hidden_siblings(tmp_path):
    root = tmp_path / "py_set"
    root.mkdir()
    (root / "1_Square.py").write_text("class Model:\n    pass", encoding="utf-8")
    (root / "1_Square_hidden.py").write_text("assert True", encoding="utf-8")
    (root / "extra.py").write_text("class Other:\n    pass", encoding="utf-8")
    tasks = load_problems(root)
    assert [t["task_id"] for t in tasks] == ["1_Square", "extra"]
    assert tasks[0]["hidden_test_spec"] == "assert True"
    assert tasks[1]["hidden_test_spec"] is None


def test_load_problems_refuses_two_manifests_and_duplicate_ids(tmp_path):
    both = tmp_path / "both"
    both.mkdir()
    (both / "manifest.jsonl").write_text("{}", encoding="utf-8")
    (both / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="one manifest"):
        load_problems(both)
    dup = tmp_path / "dup"
    dup.mkdir()
    (dup / "manifest.jsonl").write_text(
        json.dumps({"task_id": "same", "reference_code": "a"})
        + "\n"
        + json.dumps({"task_id": "same", "reference_code": "b"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unique IDs"):
        load_problems(dup)


def test_verified_suite_is_197_tasks_excluding_degenerate_l2(tmp_path):
    suite = tmp_path / "checkout" / "KernelBench"
    (suite / "level1").mkdir(parents=True)
    (suite / "level2").mkdir(parents=True)
    for level in ("level1", "level2"):
        for pid in range(1, 101):
            if level == "level2" and pid in {23, 80, 83}:
                continue
            (suite / level / f"{pid}_Task.py").write_text("# reference", encoding="utf-8")
    tasks = load_problems(tmp_path / "checkout")
    ids = [t["task_id"] for t in tasks]
    expected = [f"level1/{i}" for i in range(1, 101)] + [f"level2/{i}" for i in range(1, 101) if i not in {23, 80, 83}]
    assert len(tasks) == 197
    assert ids == expected
    assert {"level1/1", "level2/1", "level2/100"} <= set(ids)
    assert {"level2/23", "level2/80", "level2/83"}.isdisjoint(ids)
    assert all(t["hidden_test_spec"] for t in tasks)


def test_verified_suite_requires_the_full_197_id_range(tmp_path):
    suite = tmp_path / "checkout" / "KernelBench"
    (suite / "level1").mkdir(parents=True)
    (suite / "level2").mkdir(parents=True)
    (suite / "level1" / "1_Task.py").write_text("# reference", encoding="utf-8")
    with pytest.raises(ValueError, match="197"):
        load_problems(tmp_path / "checkout")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("plain answer", ("plain answer", "ok")),
        ("before\n```python\ncode_a()\n```", ("code_a()", "ok")),
        ("<|channel>thought\nhidden<channel|>```python\ncode_b()\n```", ("code_b()", "ok")),
        ("<|channel>thought\nnever closed", ("", "unclosed_thought")),
        ("<channel|>text<|channel>thought\nunfinished", ("", "unclosed_thought")),
        ("```python\nfirst\n```\n```python\nsecond\n```", ("", "multiple_fences")),
        ("stray fence ``` here", ("", "unclosed_fence")),
        ("<eos>", ("", "empty")),
    ],
)
def test_extract_selects_the_final_channel_single_block_or_plain_text(raw, expected):
    assert _extract(raw) == expected


def test_dev_prompt_matches_training_wrapper_and_preserves_stripped_sources(tmp_path):
    family = next(f for f in DEV_FAMILIES if f.family_id == "dmb_conv_bn_silu_cat_res")
    row = build_problem(family, 0, "dev")
    path = tmp_path / "dev.jsonl"
    path.write_text(json.dumps(row))
    (task,) = load_problems(path)
    prompt = eval_kernels._prompt(task, "cuda")
    assert prompt == eval_kernels.build_direct_cuda_prompt(row["reference_code"])
    assert prompt.count("REFERENCE ARCHITECTURE (model.py)") == prompt.count("OUTPUT CONTRACT (exact") == 1
    task["prompt_source"] = "class Model: pass"
    assert eval_kernels._prompt(task, "cuda") == eval_kernels.build_direct_cuda_prompt(task["prompt_source"])


def test_mixed_length_sentinel_completions_stop_before_padding():
    tokens = {1: "B", 2: "<turn|>", 3: "<pad>", 4: " ", 5: "<end_of_turn>"}
    rows = [[1, 2, 3, 3], [4, 4, 1, 5]]
    raw = ["".join(tokens[i] for i in eval_general.through_first_stop(ids, [2, 5])) for ids in rows]
    assert raw == ["B<turn|>", "  B<end_of_turn>"]
    assert score_knowledge_item("B<turn|><pad><pad>", {"answer_letter": "B"})["correct"]
    assert all(score_knowledge_item(answer, {"answer_letter": "B"})["correct"] for answer in raw)


def test_tool_parser_rejects_stray_markers_and_discards_unfinished_thoughts():
    call = "<|tool_call>call:weather{}<tool_call|>"
    assert parse_gemma4_tool_calls(call + "<|tool_call>") == ([], False)
    assert parse_gemma4_tool_calls("<|channel>thought\n" + call) == ([], True)


@pytest.mark.parametrize("other_ids", [["a", "a"], ["a", "c"], ["b"]])
def test_sentinel_pairing_requires_identical_unique_ids(other_ids):
    def report(ids):
        return {"per_item": [{"sentinel_id": item} for item in ids]}

    for before, after in [(other_ids, ["a", "b"]), (["a", "b"], other_ids)]:
        with pytest.raises(ValueError, match="unique sentinel_id"):
            eval_general.compute_paired_diff(report(before), report(after))


def _row(compiled, correct, speedup=0.0, error=None):
    return {
        "compiled": compiled,
        "correct": correct,
        "speedup": speedup,
        "error": error,
        "memory": {"reference": {"peak_bytes": 2000}, "candidate": {"peak_bytes": 1000}},
    }


def test_summarize_uses_the_full_task_denominator():
    rows = [_row(True, True, speedup=2.0), _row(True, False)]
    scores = summarize(rows, seed=0)
    assert scores["tasks"] == 2
    assert scores["Compile%"] == 100.0
    assert scores["Correct_4dist%"] == 50.0
    for threshold in (1, 1.25, 1.5):
        assert scores[f"Fast(>{threshold}x)%"] == 50.0  # one of two tasks, not one of one timed task
    assert scores["invalid_episodes"] == 0
    assert math.isclose(scores["correct_only_geomean_speedup"], 2.0)
    assert scores["correct_only_geomean_speedup_ci95"][0] <= 2.0 <= scores["correct_only_geomean_speedup_ci95"][1]
    assert scores["memory_efficiency_tasks"] == 1


def test_summarize_refuses_empty_rows_and_invalid_rows_do_not_score():
    with pytest.raises(ValueError, match="empty"):
        summarize([], seed=0)
    rows = [_row(True, True, speedup=2.0), _row(True, True, speedup=3.0, error="boom")]
    rows[1]["EPISODE_INVALID"] = True
    scores = summarize(rows, seed=1)
    assert scores["Correct_4dist%"] == 50.0
    assert scores["scored_timing_tasks"] == 1


def test_paired_bootstrap_ci_groups_repeated_seeds_and_is_deterministic():
    ci = paired_bootstrap_ci([[10.0, 10.0]], [[12.0, 14.0]], seed=3, draws=64)
    assert ci[0] <= 3.0 <= ci[1]
    assert paired_bootstrap_ci([0.0] * 8, [1.0] * 8, seed=5) == paired_bootstrap_ci([0.0] * 8, [1.0] * 8, seed=5)
    with pytest.raises(ValueError, match="aligned"):
        paired_bootstrap_ci([1.0], [1.0, 2.0], seed=0)
    with pytest.raises(ValueError, match="aligned"):
        paired_bootstrap_ci([1.0, 2.0], [1.0, 2.0, 3.0], seed=0)
    with pytest.raises(ValueError, match="two draws"):
        paired_bootstrap_ci([1.0], [2.0], seed=0, draws=1)


# ---------------------------------------------------------------------------
# eval_general -- 4-domain scorers
# ---------------------------------------------------------------------------


def test_if_scorer_checks_programmatic_constraints():
    good = score_if_item(
        "Hello world without commas", {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
    )
    bad = score_if_item("Hello, world", {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]})
    assert good["correct"] is True and good["score"] == 1.0
    assert bad["correct"] is False and bad["instruction_pass_rate"] == 0.0


def test_knowledge_scorer_extracts_the_mcq_letter_deterministically():
    assert extract_mcq_letter("The final answer is B") == "B"
    assert extract_mcq_letter("The answer: **(C)**") == "C"
    assert extract_mcq_letter("Some reasoning.\n\nA.") == "A"
    assert extract_mcq_letter("no letter at all 7") is None
    hit = score_knowledge_item("The correct answer is C", {"answer_letter": "c"})
    miss = score_knowledge_item("The correct answer is D", {"answer_letter": "c"})
    assert hit["correct"] is True and miss["correct"] is False


def test_math_scorer_matches_numbers_across_formats():
    assert score_math_item("so the total is #### 42", {"answer": "42"})["correct"] is True
    assert score_math_item("answer: $1,234.00", {"answer": "1234"})["correct"] is True
    assert score_math_item("the result is \\boxed{7/2}", {"answer": "3.5"})["correct"] is True
    assert score_math_item("#### 41", {"answer": "42"})["correct"] is False
    assert score_math_item("no numbers here", {"answer": "42"})["correct"] is False


def test_gemma4_tool_call_parser_accepts_native_and_json_payloads():
    calls, ok = parse_gemma4_tool_calls('<|tool_call>call:get_weather{"city": "Paris"}<tool_call|>')
    assert ok and calls == [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    calls, ok = parse_gemma4_tool_calls('<|tool_call>call:search{k: <|"|>kernel<|"|>, n: <|"|>8<|"|>}<tool_call|>')
    assert ok and calls == [{"name": "search", "arguments": {"k": "kernel", "n": "8"}}]
    calls, ok = parse_gemma4_tool_calls("plain reply with no markers")
    assert ok and calls == []
    calls, ok = parse_gemma4_tool_calls("x <|tool_call>call:broken{ oops <tool_call|>")
    assert not ok and calls == []


TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"required": ["city"]}}}]
TOOL_CALL = '<|tool_call>call:get_weather{"city": "Paris"}<tool_call|>'


def test_tool_scorer_rewards_exact_schema_matches_and_no_tool_negatives():
    hit = score_tool_item(
        TOOL_CALL,
        {"expect_tool_call": True, "expected_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}]},
        TOOLS,
    )
    assert hit["correct"] is True and hit["schema_valid"] is True and hit["name_match"] is True
    wrong_city = score_tool_item(
        TOOL_CALL,
        {"expect_tool_call": True, "expected_calls": [{"name": "get_weather", "arguments": {"city": "Rome"}}]},
        TOOLS,
    )
    assert wrong_city["correct"] is False and wrong_city["name_match"] is True
    quiet = score_tool_item("It is sunny in Paris today.", {"expect_tool_call": False}, None)
    assert quiet["correct"] is True and quiet["false_positive"] is False
    noisy = score_tool_item(TOOL_CALL, {"expect_tool_call": False}, None)
    assert noisy["correct"] is False and noisy["false_positive"] is True


def test_strip_gemma4_thinking_handles_closed_and_truncated_blocks():
    assert strip_gemma4_thinking_and_stops("<|channel>thought\nmuse<channel|>\nAnswer<turn|>") == "Answer"
    assert strip_gemma4_thinking_and_stops("Answer <|channel>thought\ncut off") == "Answer"


# ---------------------------------------------------------------------------
# eval_general -- mocked Gemma-4 load order: finalize before the PEFT wrap
# ---------------------------------------------------------------------------


class _Recorder:
    def __init__(self):
        self.calls = []


def _stub_loader_modules(monkeypatch, recorder, base_id, hub_adapter=False):
    def mod(name):
        return type(sys)("stub_" + name.replace(".", "_"))

    finalize_mod = mod("halo.model_loading.finalization")
    finalize_mod.finalize_loaded_model = lambda model, model_id: (
        recorder.calls.append("finalize"),
        setattr(model, "finalized", model_id),
    )[0]
    backend_mod = mod("halo.models.attention.backend_setup")
    backend_mod.patch_sdpa_for_wide_heads = lambda: recorder.calls.append("sdpa_patch")

    class _Tokenizer(SimpleNamespace):
        pass

    tokenizer = _Tokenizer(pad_token_id=1, eos_token_id=2, eos_token="<eos>", unk_token_id=0)
    tokenizer.convert_tokens_to_ids = lambda token: -1
    transformers_mod = mod("transformers")
    transformers_mod.AutoConfig = SimpleNamespace(
        from_pretrained=lambda mid, token=None: SimpleNamespace(vision_config=object())
    )
    transformers_mod.AutoTokenizer = SimpleNamespace(from_pretrained=lambda mid, token=None: tokenizer)

    def _stub_model(loader_name):
        model = SimpleNamespace(loader=loader_name)
        model.eval = lambda: recorder.calls.append("eval")
        return model

    image_loader = SimpleNamespace(
        from_pretrained=lambda mid, **kw: (
            recorder.calls.append(("image_loader", kw.get("attn_implementation"))),
            _stub_model("image_text_to_text"),
        )[1]
    )
    causal_loader = SimpleNamespace(
        from_pretrained=lambda mid, **kw: (
            recorder.calls.append(("causal_loader", kw.get("attn_implementation"))),
            _stub_model("causal"),
        )[1]
    )
    transformers_mod.AutoModelForImageTextToText = image_loader
    transformers_mod.AutoModelForCausalLM = causal_loader

    class _PeftConfig:
        @staticmethod
        def from_pretrained(path, token=None):
            recorder.calls.append("peft_config")
            return SimpleNamespace(base_model_name_or_path=base_id)

    class _PeftModel:
        @staticmethod
        def from_pretrained(model, path, token=None):
            recorder.calls.append("peft_wrap")
            wrapped = SimpleNamespace(wrapped=model, adapter=path)
            wrapped.eval = lambda: recorder.calls.append("eval")
            return wrapped

    peft_mod = mod("peft")
    peft_mod.PeftConfig = _PeftConfig
    peft_mod.PeftModel = _PeftModel

    class _HfApi:
        def __init__(self, token=None):
            pass

        def file_exists(self, repo, filename, token=None):
            return hub_adapter

    hub_mod = mod("huggingface_hub")
    hub_mod.HfApi = _HfApi

    torch_mod = mod("torch")
    torch_mod.bfloat16 = "bfloat16"
    for name, module in (
        ("torch", torch_mod),
        ("transformers", transformers_mod),
        ("peft", peft_mod),
        ("huggingface_hub", hub_mod),
        ("halo", mod("halo")),
        ("halo.model_loading", mod("halo.model_loading")),
        ("halo.model_loading.finalization", finalize_mod),
        ("halo.models", mod("halo.models")),
        ("halo.models.attention", mod("halo.models.attention")),
        ("halo.models.attention.backend_setup", backend_mod),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return image_loader, causal_loader


def test_model_loader_finalizes_before_peft_wrap_for_a_local_adapter(tmp_path, monkeypatch):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "google/gemma-4-26B-A4B-it"}))
    recorder = _Recorder()
    _stub_loader_modules(monkeypatch, recorder, "google/gemma-4-26B-A4B-it")
    model, tokenizer = _load_model_and_tokenizer(str(adapter), TEMPLATE)
    assert recorder.calls.index("finalize") < recorder.calls.index("peft_wrap")
    assert ("image_loader", "sdpa") in recorder.calls
    assert "sdpa_patch" in recorder.calls
    assert model.wrapped.loader == "image_text_to_text"
    assert tokenizer.chat_template == TEMPLATE.read_text(encoding="utf-8")


def test_model_loader_uses_hub_metadata_when_the_path_is_not_local(monkeypatch):
    recorder = _Recorder()
    _stub_loader_modules(monkeypatch, recorder, "google/gemma-4-26B-A4B-it", hub_adapter=True)
    model, _ = _load_model_and_tokenizer("dear-basketball/gemma4-26b-cuda-lora-r01", TEMPLATE)
    assert recorder.calls.index("finalize") < recorder.calls.index("peft_wrap")
    assert ("image_loader", "sdpa") in recorder.calls
    assert model.adapter == "dear-basketball/gemma4-26b-cuda-lora-r01"


def _kernel_problems(tmp_path, count):
    """Write a problem manifest whose tasks need no reference file."""
    rows = [
        {"task_id": f"dev/{i}", "reference_code": f"reference {i}", "prompt_source": f"prompt {i}"}
        for i in range(count)
    ]
    path = tmp_path / "dev.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _kernel_verdict():
    return {
        "compiled": True,
        "correct": True,
        "speedup": 1.2,
        "error": None,
        "memory": {"reference": {"peak_bytes": 100}, "candidate": {"peak_bytes": 50}},
    }


def _stub_kernel_eval(monkeypatch, verify, seen=None):
    def fake_generate(args, tasks):
        for task in tasks:
            if seen is not None:
                seen.append(task["task_id"])
            code = f"candidate for {task['task_id']}"
            yield task, {"candidate_code": code, "raw_completion": code}

    monkeypatch.setattr(eval_kernels, "_generate_stream", fake_generate)
    monkeypatch.setattr(eval_kernels, "verify_and_time_candidate", verify)


def _run_eval_kernels(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["eval_kernels.py", *argv])
    return eval_kernels.main()


def test_generation_checkpoints_batched_diagnostics_and_releases_before_verification(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    problems = _kernel_problems(tmp_path, 2)
    output = tmp_path / "eval.json"
    resources = []

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 2
        unk_token_id = 99
        pad_token_id = 0

        def convert_tokens_to_ids(self, token):
            return self.unk_token_id

        def apply_chat_template(self, chats, **kwargs):
            assert len(chats) == 2 and kwargs["padding"]
            return Batch(input_ids=torch.tensor([[0, 3], [3, 4]]), attention_mask=torch.tensor([[0, 1], [1, 1]]))

        def decode(self, ids, **kwargs):
            assert not kwargs["skip_special_tokens"]
            return "".join({2: "<eos>", 5: "code", 6: "<|channel>thought"}[i] for i in ids)

    class Model:
        def get_input_embeddings(self):
            return SimpleNamespace(weight=torch.tensor([0]))

        def generate(self, input_ids, attention_mask, **kwargs):
            assert attention_mask.tolist() == [[0, 1], [1, 1]]
            return torch.cat((input_ids, torch.tensor([[5, 2, 0], [6, 5, 5]])), dim=1)

    def load(*args):
        model, tokenizer = Model(), Tokenizer()
        resources.extend([weakref.ref(model), weakref.ref(tokenizer)])
        return model, tokenizer

    def verify(reference, code, **kwargs):
        assert all(ref() is None for ref in resources)
        assert len(eval_kernels._load_checkpoint(eval_kernels.checkpoint_path(output))) == 2
        return dict(_kernel_verdict(), compiled=bool(code), correct=bool(code))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(eval_kernels, "_load_model_and_tokenizer", load)
    monkeypatch.setattr(eval_kernels, "verify_and_time_candidate", verify)
    argv = [
        "--problems",
        str(problems),
        "--seed",
        "4",
        "--output",
        str(output),
        "--batch-size",
        "2",
        "--max-new-tokens",
        "3",
    ]
    assert _run_eval_kernels(monkeypatch, argv) == 0
    rows = json.loads(output.read_text())["tasks"]
    assert [r["raw_completion"] for r in rows] == ["code<eos>", "<|channel>thoughtcodecode"]
    assert [r["candidate_code"] for r in rows] == ["code", ""]
    assert [r["extract_status"] for r in rows] == ["ok", "unclosed_thought"]
    assert [r["prompt_tokens"] for r in rows] == [1, 2]
    assert [r["generated_tokens"] for r in rows] == [2, 3]
    assert [r["last_token_id"] for r in rows] == [2, 5]
    assert [r["hit_max_new_tokens"] for r in rows] == [False, True]
    assert all(r["gen_elapsed_s"] >= 0 and len(r["prompt_sha256"]) == 64 for r in rows)


def test_per_task_sampling_survives_batch_reordering_and_resume():
    torch = pytest.importorskip("torch")

    class Model:
        def _sample(self, ids, logits_processor, generation_config):
            assert not generation_config.do_sample
            scores = torch.zeros(len(ids), 100)
            scores[:, 90:] = -torch.inf
            return torch.stack([logits_processor[-1](ids, scores).argmax(1) for _ in range(12)], dim=1).tolist()

    def sample(keys, seed):
        decode = eval_kernels._task_sampling(seed, [{"task_id": key} for key in keys])
        return decode(Model(), torch.zeros(len(keys), 1), [], SimpleNamespace(do_sample=True))

    first, second = sample(["a", "b"], 42)
    assert sample(["b", "a"], 42) == [second, first]
    assert sample(["a"], 42) == [first]
    assert first != second and sample(["a"], 43) != [first]
    assert max(first + second) < 90


def test_kernel_eval_checkpoints_every_finished_problem(tmp_path, monkeypatch):
    problems = _kernel_problems(tmp_path, 2)
    output = tmp_path / "eval_kernels_r01.json"
    verdicts = []

    def verify(reference, code, **kwargs):
        verdicts.append(code)
        if len(verdicts) == 2:
            raise RuntimeError("spot instance reclaimed")
        return _kernel_verdict()

    _stub_kernel_eval(monkeypatch, verify)
    with pytest.raises(RuntimeError, match="reclaimed"):
        _run_eval_kernels(monkeypatch, ["--problems", str(problems), "--seed", "42", "--output", str(output)])
    checkpoint = eval_kernels.checkpoint_path(output)
    kept = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
    assert [row["task_id"] for row in kept] == ["dev/0", "dev/1", "dev/0"]
    assert kept[1]["raw_completion"] == "candidate for dev/1"
    assert kept[-1]["compiled"] is True
    assert not output.exists()


@pytest.mark.parametrize(
    ("resume", "changed", "regenerated"),
    [
        (True, [], []),
        (False, [], ["dev/0", "dev/1"]),
        (True, ["--seed", "99"], ["dev/0", "dev/1"]),
        (True, ["--model", "other"], ["dev/0", "dev/1"]),
        (True, ["--dialect", "triton"], ["dev/0", "dev/1"]),
        (True, ["--enable-thinking", "true"], ["dev/0", "dev/1"]),
        (True, ["--max-new-tokens", "8"], ["dev/0", "dev/1"]),
        (True, ["prompt"], ["dev/1"]),
    ],
)
def test_kernel_eval_resumes_only_matching_evidence(tmp_path, monkeypatch, resume, changed, regenerated):
    problems = _kernel_problems(tmp_path, 2)
    output = tmp_path / "eval.json"
    argv = ["--problems", str(problems), "--seed", "7", "--output", str(output)]

    def interrupted(reference, code, **kwargs):
        if reference == "reference 1":
            raise RuntimeError("interrupted")
        return _kernel_verdict()

    _stub_kernel_eval(monkeypatch, interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        _run_eval_kernels(monkeypatch, argv)
    with eval_kernels.checkpoint_path(output).open("a") as stream:
        stream.write('{"task_id":')
    if changed == ["prompt"]:
        problems.write_text(problems.read_text().replace("prompt 1", "modified 1"))
        changed = []
    seen, verified = [], []

    def verify(reference, code, **kwargs):
        verified.append(code)
        return _kernel_verdict()

    _stub_kernel_eval(monkeypatch, verify, seen)
    assert _run_eval_kernels(monkeypatch, argv + (["--resume"] if resume else []) + changed) == 0
    assert seen == regenerated
    assert verified == ["candidate for " + key for key in sorted(set(regenerated) | {"dev/1"})]
    report = json.loads(output.read_text())
    assert [row["task_id"] for row in report["tasks"]] == ["dev/0", "dev/1"]
    assert not eval_kernels.checkpoint_path(output).exists()


def test_kernel_eval_resume_flag_without_a_checkpoint_runs_every_problem(tmp_path, monkeypatch):
    problems = _kernel_problems(tmp_path, 3)
    output = tmp_path / "eval_kernels_base.json"
    seen = []
    _stub_kernel_eval(monkeypatch, lambda reference, code, **kwargs: _kernel_verdict(), seen)

    assert (
        _run_eval_kernels(
            monkeypatch,
            ["--problems", str(problems), "--seed", "7", "--resume", "--output", str(output)],
        )
        == 0
    )
    assert seen == ["dev/0", "dev/1", "dev/2"]
    assert json.loads(output.read_text(encoding="utf-8"))["metrics"]["tasks"] == 3
    assert not eval_kernels.checkpoint_path(output).exists()


def test_build_options_drop_empty_flags_and_keep_refusals():
    kept = validate_build_options(
        {"build_directory": None, "extra_ldflags": [""], "extra_cflags": [""], "extra_cuda_cflags": ["-O3", " "]}
    )
    assert kept["extra_ldflags"] == [] and kept["extra_cflags"] == [] and kept["extra_cuda_cflags"] == ["-O3"]
    with pytest.raises(ValueError, match="linker flags"):
        validate_build_options({"extra_ldflags": ["-lcublas"]})
    with pytest.raises(ValueError, match="linker flags"):
        validate_build_options({"build_directory": "/tmp/x"})
    with pytest.raises(ValueError, match="Unsupported extra_cflags"):
        validate_build_options({"extra_cflags": ["-fplugin=evil.so"]})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
