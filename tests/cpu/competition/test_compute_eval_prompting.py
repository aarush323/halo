#!/usr/bin/env python
"""The ComputeEval diagnostic is only worth its dollars if the text a model saw, the file it produced and
the file the released tests compile are upstream's own. These tests pin that contract to NVIDIA's release
2026.2.1 through goldens that release produced: a changed fence, system prompt, stop list or extraction
rule fails here instead of quietly moving a reported count. The frozen selection is pinned too, so an arm
can never score a different task set than the one the log names.
"""

import json
from pathlib import Path

import pytest

from competition import compute_eval_prompting as prompting
from competition.eval_compute_eval import answer_text, baseline_candidate, candidate_file, parse_thinking_list
from competition.pipeline import run_compute_eval as stage

ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "competition" / "configs" / "compute_eval_diagnostic.json"
# Digests produced by compute_eval.generation.prompting at 0970b85c (Release 2026.2.1).
CPP_PROMPT_SHA256 = "2e8e914dc6b29a8363f1502f9c554533085cc31951e0adc0156e4ab95dc94bdf"
PY_PROMPT_SHA256 = "4f40e251d6cd57b9cd423e7153875820361ac658b944fa24c83c8fa6a0bac77a"
CPP_PROMPT_CHARS = 827
PY_PROMPT_CHARS = 794


def cpp_problem():
    return {
        "task_id": "CUDA/9001",
        "prompt": "Add two vectors.",
        "group": "cuda-kernels",
        "build_command": "nvcc -I include -o test.out solution.cu test/*.cu",
        "test_command": "./test.out",
        "metadata": {"difficulty": "medium", "tags": ["probe"], "releases": ["2026-2"], "do_not_release": False},
        "context_files": [{"path": "include/add.h", "content": "#pragma once\nvoid add(float*);\n"}],
        "test_files": [{"path": "test/test_main.cu", "content": "int main(){return 0;}\n"}],
        "baseline_solution": {
            "schema_version": 1,
            "type": "file",
            "task_id": "CUDA/9001",
            "files": [{"path": "solution.cu", "content": "/* COMPUTE_EVAL_COMPLETION */\n"}],
        },
    }


def python_problem():
    return {
        "task_id": "cutile/9001",
        "prompt": "Double every element.",
        "group": "cutile",
        "build_command": "python3 test_check.py",
        "test_command": "python3 test_check.py",
        "metadata": {"difficulty": "medium", "tags": ["probe"], "releases": ["2026-2"], "do_not_release": False},
        "context_files": [{"path": "helper.py", "content": "def helper():\n    return 1\n"}],
        "test_files": [{"path": "test_check.py", "content": "print('ok')\n"}],
        "baseline_solution": {
            "schema_version": 1,
            "type": "file",
            "task_id": "cutile/9001",
            "files": [{"path": "solution.py", "content": "# COMPUTE_EVAL_COMPLETION\n"}],
        },
    }


# ---------------------------------------------------------------------------
# the prompt upstream asks a model for


def test_cpp_prompt_matches_upstream_release():
    task = prompting.build_completion_task(cpp_problem())
    assert task["prompt_sha256"] == CPP_PROMPT_SHA256
    assert len(task["text_prompt"]) == CPP_PROMPT_CHARS


def test_python_prompt_matches_upstream_release():
    task = prompting.build_completion_task(python_problem())
    assert task["prompt_sha256"] == PY_PROMPT_SHA256
    assert len(task["text_prompt"]) == PY_PROMPT_CHARS


def test_prompt_carries_the_contract_the_extraction_expects():
    task = prompting.build_completion_task(cpp_problem())
    assert task["system_prompt"] == prompting.ZERO_SHOT_SYSTEM_PROMPT
    assert task["prompt_format_version"] == prompting.PROMPT_FORMAT_VERSION
    assert task["stop_sequences"] == list(prompting.DEFAULT_STOP_SEQUENCES)
    assert "```cuda" in task["user_prompt"]
    assert "// file: solution.cu" in task["user_prompt"]
    assert task["user_prompt"].endswith("Completed solution:\n")
    assert task["text_prompt"] == f"{task['system_prompt'].rstrip()}\n\n{task['user_prompt']}"


def test_python_prompt_switches_fence_and_comment():
    task = prompting.build_completion_task(python_problem())
    assert "```python" in task["user_prompt"]
    assert "# file: solution.py" in task["user_prompt"]
    assert "# COMPUTE_EVAL_COMPLETION" in task["user_prompt"]


def test_messages_are_a_system_turn_then_the_task():
    task = prompting.build_completion_task(cpp_problem())
    messages = prompting.build_messages(task)
    assert [message["role"] for message in messages] == ["system", "user"]
    assert messages[1]["content"] == task["user_prompt"]


@pytest.mark.parametrize(
    "solution",
    [
        {},
        {"files": []},
        {"files": [{"path": "solution.cu"}, {"path": "extra.cu"}]},
        {"files": [{"path": "solution.txt"}]},
    ],
)
def test_target_file_rules_refuse_anything_but_one_supported_file(solution):
    problem = {**cpp_problem(), "baseline_solution": solution}
    with pytest.raises(ValueError):
        prompting.build_completion_task(problem)


# ---------------------------------------------------------------------------
# the extraction upstream scores through


EXTRACTION_CASES = {
    # name: (completion, target path, expected path, expected content) as upstream 0970b85c produced it.
    "path_comment": ("```cuda\n// file: solution.cu\nCODE```\n<|END_SOLUTION|>", "solution.cu", "solution.cu", "CODE"),
    "no_comment_single": ("```cuda\nCODE```", "solution.cu", "solution.cu", "CODE"),
    "second_block_named": (
        "```cpp\n// file: other.cu\nint x;\n```\n```cuda\n// file: solution.cu\nCODE```",
        "solution.cu",
        "solution.cu",
        "CODE",
    ),
    "external_path": ("--- file: solution.cu\n```cuda\nCODE```", "solution.cu", "solution.cu", "CODE"),
    "crlf": ("```cuda\r\n// file: solution.cu\r\nCODE```\r\n", "solution.cu", "solution.cu", "CODE"),
    "unclosed": ("```cuda\n// file: solution.cu\nCODE", "solution.cu", "solution.cu", "CODE"),
    "python": ("```python\n# file: solution.py\nCODE```", "solution.py", "solution.py", "CODE"),
    "external_wrong": ("--- file: wrong.cu\n```cuda\nCODE```", "solution.cu", None, None),
    "no_code": ("no code at all", "solution.cu", None, None),
    "two_unnamed": ("```cuda\nCODE```\n```cuda\nCODE```", "solution.cu", None, None),
    "wrong_only": ("```cuda\n// file: other.cu\nint x;\n```", "solution.cu", None, None),
}


@pytest.mark.parametrize("case", sorted(EXTRACTION_CASES))
def test_extraction_matches_upstream_release(case):
    text, target, expected_path, expected_content = EXTRACTION_CASES[case]
    code = "x = 1\n" if target == "solution.py" else "int main(){return 0;}\n"
    extracted = prompting.parse_generated_file(text.replace("CODE", code), target)
    if expected_path is None:
        assert extracted is None
        return
    assert extracted == {"path": expected_path, "content": expected_content.replace("CODE", code)}


# ---------------------------------------------------------------------------
# the think channel, the arm names and the frozen selection


def test_answer_text_drops_a_leading_thought_channel():
    completion = "<|channel>thought\nweighing options<channel|>```cuda\n// file: solution.cu\nX\n```"
    assert answer_text(completion).startswith("```cuda")


def test_answer_text_keeps_plain_completions_and_unclosed_channels():
    plain = "```cuda\n// file: solution.cu\nX\n```"
    assert answer_text(plain) == plain
    unclosed = "<|channel>thought\nstill thinking"
    assert answer_text(unclosed) == unclosed


def test_thinking_list_rejects_anything_but_booleans():
    assert parse_thinking_list("true,false") == [True, False]
    assert parse_thinking_list("false") == [False]
    with pytest.raises(ValueError):
        parse_thinking_list("yes")


def test_three_arms_map_to_three_distinct_candidate_files():
    names = {candidate_file("base", True), candidate_file("base", False), candidate_file("r01", True)}
    assert names == {
        "candidates_base_think-on.jsonl",
        "candidates_base_think-off.jsonl",
        "candidates_r01_think-on.jsonl",
    }


def test_frozen_selection_is_the_one_the_logs_name():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert len(config["ids"]) == 24
    assert len(set(config["ids"])) == 24
    assert set(config["prompt_sha256"]) == set(config["ids"])
    assert config["counts"] == {"easy": 1, "medium": 15, "hard": 8}
    assert config["settings"]["prompt_format_version"] == prompting.PROMPT_FORMAT_VERSION
    assert config["settings"]["seed"] == 42
    assert config["settings"]["temperature"] == 0.2
    assert config["settings"]["top_p"] == 0.95
    assert config["settings"]["max_new_tokens"] == 24576


def test_arms_pair_the_same_settings():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    arms = config["arms"]
    assert list(arms) == ["base", "r01"]
    assert arms["base"]["model"] == "google/gemma-4-26B-A4B-it"
    assert arms["r01"]["model"] == "dear-basketball/gemma4-26b-cuda-lora-r01"
    # The engine load renders the same weights twice only for the base arm; R01 has one thinking setting.
    assert arms["base"]["enable_thinking"] == [True, False]
    assert arms["r01"]["enable_thinking"] == [True]
    assert {candidate_file(arm, thinking) for arm in arms for thinking in arms[arm]["enable_thinking"]} == {
        "candidates_base_think-on.jsonl",
        "candidates_base_think-off.jsonl",
        "candidates_r01_think-on.jsonl",
    }


def test_limited_selection_binds_the_staged_payload():
    config = stage.load_config()
    cut = stage.limited_selection(config, 5)
    assert cut["ids"] == config["ids"][:5]
    assert len(cut["ids"]) == 5
    assert set(cut["prompt_sha256"]) == set(cut["ids"])
    assert cut["settings"] == config["settings"]
    assert stage.limited_selection(config, None) == config
    with pytest.raises(ValueError):
        stage.limited_selection(config, 0)


@pytest.mark.skipif(not stage.PROBLEMS_PATH.is_file(), reason="ComputeEval problems not downloaded")
def test_every_stage_of_a_batch_reads_the_same_cut_selection():
    config = stage.load_config()
    cut = stage.limited_selection(config, 5)
    problems = stage.selected_problems(config, limit=5)
    assert [problem["task_id"] for problem in problems] == cut["ids"]


def test_generation_and_grading_payloads_name_the_cut_ids():
    config = stage.limited_selection(stage.load_config(), 5)
    tag = "probe-n5"
    generate = stage.generation_specs(config, tag, stage.staged_paths(tag), dry_run=True)
    grade = stage.grading_spec(config, tag, dry_run=True)
    assert len(config["ids"]) == 5
    # Both stages point at the staged selection the cut wrote, never at the frozen 24-task config.
    for spec in generate:
        assert f"{stage.INPUTS_PREFIX}/{tag}/selection.json" in spec["cmd"]
        assert "--max-tasks" not in spec["cmd"]
    assert f"{stage.INPUTS_PREFIX}/{tag}/selection.json" in grade["cmd"]
    graded = [name for name in grade["cmd"].split() if "/candidates_" in name]
    assert graded == [
        f"/outputs/{stage.OUTPUTS_PREFIX}/{tag}/base/candidates_base_think-on.jsonl",
        f"/outputs/{stage.OUTPUTS_PREFIX}/{tag}/base/candidates_base_think-off.jsonl",
        f"/outputs/{stage.OUTPUTS_PREFIX}/{tag}/r01/candidates_r01_think-on.jsonl",
    ]


def test_baseline_candidate_grades_the_released_solution():
    problem = cpp_problem()
    candidate = baseline_candidate(problem)
    released = problem["baseline_solution"]["files"][0]
    assert candidate["extracted"] == {"path": released["path"], "content": released["content"]}
    assert candidate["task_id"] == problem["task_id"]
    assert candidate["arm"] == "baseline"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
