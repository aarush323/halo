"""Drift pins for the one-command ComputeEval eval: the pinned download, the two stage commands and the
sampling settings both sides must share."""

import hashlib
import json
from pathlib import Path

import pytest

from competition import score_compute_eval as scorer

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "competition" / "configs" / "compute_eval_diagnostic.json"


def selection():
    return scorer.load_selection(CONFIG_PATH)


def option(argv, flag):
    return argv[argv.index(flag) + 1]


def test_the_selection_pin_is_the_cuda_kernels_datapack():
    config = selection()
    assert config["dataset"] == "nvidia/compute-eval"
    assert config["revision"] == "60301f090273ee64967105ebb2eb5bad0aed3595"
    assert config["source_sha256"] == "323970eaecb8d0a4d934bae781641748b75592630c3abe2fe89cb6d415985fb6"
    assert len(config["ids"]) == 24


def test_the_datapack_is_refused_when_its_bytes_are_not_the_pinned_ones(monkeypatch, tmp_path):
    problems = tmp_path / "problems.jsonl"
    problems.write_text('{"task_id": "CUDA/1"}\n')
    monkeypatch.setattr(scorer, "hf_hub_download", lambda **_: str(problems))
    with pytest.raises(SystemExit, match="selection pins"):
        scorer.datapack(selection())


def test_the_datapack_download_asks_for_the_pinned_revision(monkeypatch, tmp_path):
    config = selection()
    problems = tmp_path / "problems.jsonl"
    problems.write_bytes(b"pinned bytes")
    calls = {}

    def fake_download(**kwargs):
        calls.update(kwargs)
        return str(problems)

    monkeypatch.setattr(scorer, "hf_hub_download", fake_download)
    monkeypatch.setitem(config, "source_sha256", hashlib.sha256(b"pinned bytes").hexdigest())
    assert scorer.datapack(config) == problems
    assert calls == {
        "repo_id": "nvidia/compute-eval",
        "repo_type": "dataset",
        "filename": "data/problems.jsonl",
        "revision": config["revision"],
    }


def test_generation_and_grading_share_the_pinned_selection_and_settings():
    config = selection()
    stages = scorer.commands("some/adapter", 43, "/tmp/ce", Path("/cache/problems.jsonl"), config)
    assert list(stages) == ["generate", "grade"]
    generate, grade = stages["generate"], stages["grade"]
    settings = config["settings"]
    assert option(generate, "--selection") == str(CONFIG_PATH)
    assert option(generate, "--model") == "some/adapter"
    assert option(generate, "--arm") == "model"
    assert option(generate, "--enable-thinking-list") == "true"
    assert option(generate, "--temperature") == str(settings["temperature"])
    assert option(generate, "--top-p") == str(settings["top_p"])
    assert option(generate, "--max-new-tokens") == str(settings["max_new_tokens"])
    assert option(generate, "--max-model-len") == str(settings["max_model_len"])
    assert option(generate, "--seed") == "43"
    assert option(grade, "--candidates") == "/tmp/ce/candidates/candidates_model_think-on.jsonl"
    assert option(grade, "--selection") == str(CONFIG_PATH)
    assert option(grade, "--workdir") == "/tmp/ce/grade-work"
    assert "--baseline-check" in grade


def test_the_summary_counts_each_problem_once(tmp_path):
    rows = [{"task_id": "CUDA/1"}, {"task_id": "CUDA/2"}, {"task_id": "CUDA/1"}]
    (tmp_path / "grade.json").write_text(json.dumps({"compiled": 2, "passed": 1, "rows": rows}))
    assert scorer.metrics(tmp_path) == {"tasks": 2, "compiled": 2, "passed": 1}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
