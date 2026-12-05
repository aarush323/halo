"""Drift pins for the one-command eval: engine selection, the two stage commands, and their shared protocol."""

import json
import sys

import pytest

from competition.pipeline import score_kb197


def _spec_finder(found):
    return lambda name: object() if name == found else None


def test_an_explicit_engine_never_falls_back(monkeypatch):
    assert score_kb197.resolve_engine("transformers") == "transformers"
    monkeypatch.setattr(score_kb197.importlib.util, "find_spec", _spec_finder(None))
    with pytest.raises(SystemExit, match="vLLM image"):
        score_kb197.resolve_engine("vllm")
    assert score_kb197.resolve_engine("auto") == "transformers"
    monkeypatch.setattr(score_kb197.importlib.util, "find_spec", _spec_finder("vllm"))
    assert score_kb197.resolve_engine("auto") == "vllm"


def test_the_vllm_engine_generates_then_verifies_the_same_protocol():
    stages = score_kb197.commands("some/adapter", 42, "/tmp/out", "vllm")
    assert list(stages) == ["generate", "verify"]
    generate, verify = stages["generate"], stages["verify"]

    def option(argv, flag):
        return argv[argv.index(flag) + 1]

    assert generate[1] == "competition/eval_vllm_generate.py"
    assert option(generate, "--problems") == "kernel_bench_verified"
    assert option(generate, "--model") == "some/adapter"
    assert option(generate, "--enable-thinking-list") == "true"
    assert option(generate, "--max-new-tokens") == str(score_kb197.MAX_NEW_TOKENS)
    assert option(generate, "--max-model-len") == str(score_kb197.MAX_MODEL_LEN)
    assert option(generate, "--output") == "/tmp/out/candidates.jsonl"

    assert verify[1] == "competition/eval_kernels.py"
    assert option(verify, "--verify-candidates") == "/tmp/out/candidates.jsonl"
    assert option(verify, "--timing-mode") == "hardened"
    assert option(verify, "--mode") == "final_4dist"
    assert option(verify, "--seed") == "42"


def test_the_transformers_engine_scores_in_one_run():
    stages = score_kb197.commands("base", 7, "/tmp/out", "transformers", batch_size=4, max_tasks=3)
    assert list(stages) == ["generate"]
    argv = stages["generate"]
    assert "--verify-candidates" not in argv
    assert argv[argv.index("--enable-thinking") + 1] == "true"
    assert argv[argv.index("--seed") + 1] == "7"
    assert argv[argv.index("--batch-size") + 1] == "4"
    assert argv[argv.index("--max-tasks") + 1] == "3"


def test_the_smoke_cap_reaches_the_vllm_generation(tmp_path):
    stages = score_kb197.commands("m", 42, tmp_path, "vllm", max_tasks=2)
    assert stages["generate"][stages["generate"].index("--max-tasks") + 1] == "2"


def test_metrics_read_the_report_the_harness_writes(tmp_path):
    report = {"settings": {}, "metrics": {"compiled": 93, "correct": 22}, "tasks": [{}, {}]}
    (tmp_path / "kernels.json").write_text(json.dumps(report))
    assert score_kb197.metrics(tmp_path) == {"tasks": 2, "metrics": {"compiled": 93, "correct": 22}}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
