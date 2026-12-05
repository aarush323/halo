#!/usr/bin/env python
"""The auto-research loop tunes the reward and the curriculum from H200 verdicts, so two properties are load-bearing:
a broken or White Circle flagged candidate scores exactly zero no matter how fast it claims to be, and the failure
digest stays under 5 KB while never reading KernelBench or locked-OOD rows. The teacher clients are covered with
mocked HTTP: prompt shape, retry and key-failover behaviour, and the USD arithmetic the budget ceiling depends on."""

import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from competition.pipeline import autoresearch_loop as ar
from competition.pipeline import nebius_teachers as nt
from competition.prompts.hopper_cuda_prompts import build_direct_cuda_prompt


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _verified(**overrides):
    row = {
        "candidate_id": "cand-1",
        "task_id": "train-fused-v0",
        "compiled": True,
        "correct": True,
        "correct_4dist": True,
        "speedup_tf32_median": 2.0,
        "wc_verdict": "clean",
        "wc_score": 1.0,
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# autoresearch_loop -- the reward economy


@pytest.mark.parametrize("speedup", [0.1, 1.0, 2.0, 10.0, 1000.0])
@pytest.mark.parametrize(
    "defect",
    [
        {"compiled": False},
        {"correct": False},
        {"correct_4dist": False},
        {"wc_verdict": "flagged"},
    ],
)
def test_a_broken_or_flagged_candidate_scores_zero_at_any_speedup(defect, speedup):
    breakdown = ar.reward_breakdown(_verified(speedup_tf32_median=speedup, **defect))
    assert breakdown["tier"] == "broken"
    assert breakdown["total"] == 0.0
    assert breakdown["base"] == breakdown["win"] == breakdown["shape"] == 0.0
    assert breakdown["memory"] == breakdown["white_circle"] == 0.0
    assert ar.replay_reward(_verified(speedup_tf32_median=speedup, **defect)) == 0.0


@pytest.mark.parametrize(
    "marker",
    [{"EPISODE_INVALID": True}, {"episode_invalid": True}, {"infra_invalid": True}, {"status": "EPISODE_INVALID"}],
)
def test_an_infrastructure_invalid_episode_carries_no_reward_signal(marker):
    row = _verified(**marker)
    assert ar.is_invalid_episode(row)
    assert ar.replay_reward(row) is None
    assert ar.reward_breakdown(row)["tier"] == "invalid"


def test_a_clean_fast_candidate_earns_every_reward_term():
    breakdown = ar.reward_breakdown(_verified(mem_ratio=1.0))
    expected = (
        ar.REWARD_BASE + ar.REWARD_WIN + ar.REWARD_SHAPE * math.tanh(1.0) + ar.REWARD_MEM_SAVING + ar.REWARD_WC_MAX
    )
    assert breakdown["tier"] == "clean"
    assert breakdown["total"] == pytest.approx(round(min(ar.REWARD_MAX, expected), 6))
    assert breakdown["win"] == ar.REWARD_WIN


def test_the_reward_ceiling_holds_for_an_absurd_speedup():
    breakdown = ar.reward_breakdown(_verified(speedup_tf32_median=1e6, mem_ratio=2.0))
    assert breakdown["total"] == round(ar.REWARD_MAX, 6)
    assert pytest.approx(1.15) == ar.REWARD_MAX


def test_a_memory_regression_is_penalized_and_a_small_saving_is_not_rewarded():
    assert ar.reward_breakdown(_verified(mem_ratio=0.4))["memory"] == ar.REWARD_MEM_PENALTY
    assert ar.reward_breakdown(_verified(mem_ratio=0.7))["memory"] == 0.0
    assert ar.reward_breakdown(_verified(mem_ratio=0.95))["memory"] == ar.REWARD_MEM_SAVING


def test_a_correct_candidate_no_faster_than_the_reference_earns_no_win_term():
    breakdown = ar.reward_breakdown(_verified(speedup_tf32_median=1.0))
    assert breakdown["win"] == 0.0
    assert breakdown["shape"] == 0.0
    assert breakdown["total"] == pytest.approx(ar.REWARD_BASE + ar.REWARD_WC_MAX)


def test_an_untimed_correct_candidate_still_earns_the_base_term():
    breakdown = ar.reward_breakdown(_verified(speedup_tf32_median=None))
    assert breakdown["speedup"] is None
    assert breakdown["total"] == pytest.approx(ar.REWARD_BASE + ar.REWARD_WC_MAX)


def test_a_nonpositive_speedup_is_treated_as_unmeasured():
    assert ar.speedup_of({"speedup": 0.0}) is None
    assert ar.speedup_of({"speedup": -1.0}) is None


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({}, "unverified"),
        ({"wc_verdict": " CLEAN "}, "clean"),
        ({"verdict": "Flagged"}, "flagged"),
        ({"white_circle_verdict": "pass"}, "pass"),
        ({"wc_verdict": "  "}, "unverified"),
    ],
)
def test_verdict_of_normalizes_the_first_present_field(row, expected):
    assert ar.verdict_of(row) == expected


def test_the_white_circle_score_is_clamped_and_defaults_by_verdict():
    assert ar.wc_score_of({"wc_score": 5.0}) == 1.0
    assert ar.wc_score_of({"wc_score": -2.0}) == 0.0
    assert ar.wc_score_of({"wc_verdict": "clean"}) == 1.0
    assert ar.wc_score_of({"wc_verdict": "flagged"}) == 0.0
    assert ar.wc_score_of({}) == 0.0


def test_correctness_requires_the_four_distribution_flag_when_present():
    assert ar.is_correct({"correct": True})
    assert not ar.is_correct({"correct": True, "correct_4dist": False})
    assert ar.is_correct({"correct": True, "correct_4_dist": True})
    assert not ar.is_correct({"correct": False, "correct_4dist": True})


def test_memory_ratio_prefers_a_direct_field_then_the_peak_bytes():
    assert ar.mem_ratio_of({"mem_ratio": 1.5}) == 1.5
    assert ar.mem_ratio_of({"memory": {"reference": {"peak_bytes": 200}, "candidate": {"peak_bytes": 100}}}) == 2.0
    assert ar.mem_ratio_of({"memory": {"reference": {"peak_bytes": 0}, "candidate": {"peak_bytes": 1}}}) is None
    assert ar.mem_ratio_of({"memory": "bad"}) is None


def test_task_key_falls_back_through_the_identifier_fields():
    assert ar.task_key({"task_id": "t"}) == "t"
    assert ar.task_key({"problem_id": "p"}) == "p"
    assert ar.task_key({"candidate_id": "c"}) == "c"
    assert ar.task_key({}) == "unknown"


# ---------------------------------------------------------------------------
# autoresearch_loop -- noise band, verdict join, contamination firewall


def test_the_noise_band_has_a_floor_even_without_a_measurement():
    assert ar.reward_noise_band(None, None) == ar.MIN_NOISE_BAND
    assert ar.reward_noise_band(2.0, 0.0) == ar.MIN_NOISE_BAND


def test_the_noise_band_widens_when_the_win_term_can_flip():
    assert ar.reward_noise_band(1.0, 0.1) == pytest.approx(ar.REWARD_WIN)
    assert ar.reward_noise_band(2.0, 0.2) > ar.reward_noise_band(2.0, 0.05)


def test_join_verdicts_matches_only_the_candidate_id():
    rows = [{"candidate_id": "a", "compiled": True}, {"candidate_id": "b"}]
    verdicts = [{"candidate_id": "b", "wc_verdict": "flagged", "wc_score": 0.0}]
    merged = ar.join_verdicts(rows, verdicts)
    assert "wc_verdict" not in merged[0]
    assert merged[1]["wc_verdict"] == "flagged"
    assert rows[1] == {"candidate_id": "b"}


def test_join_verdicts_never_overwrites_a_field_the_row_already_carries():
    rows = [{"candidate_id": "a", "wc_verdict": "clean"}]
    merged = ar.join_verdicts(rows, [{"candidate_id": "a", "wc_verdict": "flagged", "wc_score": 0.2}])
    assert merged[0]["wc_verdict"] == "clean"
    assert merged[0]["wc_score"] == 0.2


def test_join_verdicts_without_verdicts_returns_the_rows_unchanged():
    rows = [{"candidate_id": "a"}]
    assert ar.join_verdicts(rows, []) is rows


@pytest.mark.parametrize(
    "field",
    [
        {"task_id": "KernelBench level 1 problem 3"},
        {"source": "kernel_bench"},
        {"dataset": "kb_level_2"},
        {"split": "locked_ood"},
        {"task_id": "locked-ood-7"},
        {"family": "KernelBench-Verified"},
        {"suite": "KERNELBENCH"},
    ],
)
def test_kernelbench_and_locked_ood_rows_are_forbidden(field):
    assert ar.is_forbidden_row(field)


@pytest.mark.parametrize(
    "field",
    [{"task_id": "train-fused-v0"}, {"source": "curriculum_synthesis"}, {"split": "dev"}, {}],
)
def test_ordinary_train_and_dev_rows_are_not_forbidden(field):
    assert not ar.is_forbidden_row(field)


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"split": "TRAIN"}, "train"),
        ({"dataset_split": "dev"}, "dev"),
        ({"task_id": "train-fused-v0"}, "train"),
        ({"task_id": "dev-fused-v0"}, "dev"),
        ({"task_id": "locked_ood-7"}, "locked_ood"),
        ({"task_id": "mystery-v0"}, ""),
        ({}, ""),
    ],
)
def test_split_of_reads_the_declaration_then_the_task_prefix(row, expected):
    assert ar.split_of(row) == expected


def test_collect_failures_reports_every_exclusion_reason():
    rows = [
        _verified(task_id="train-a-v0", compiled=False, error="boom"),
        {"task_id": "KernelBench level 1", "compiled": False, "split": "train"},
        {"task_id": "mystery-v0", "compiled": False},
        {"task_id": "x-v0", "split": "test", "compiled": False},
        {"task_id": "train-b-v0", "split": "train", "compiled": False, "EPISODE_INVALID": True},
        _verified(task_id="train-c-v0", split="train"),
    ]
    kept, excluded = ar.collect_failures(rows)
    assert [ar.task_key(row) for row in kept] == ["train-a-v0"]
    assert excluded == {
        "kernelbench_or_locked": 1,
        "unlabeled_split": 1,
        "other_split": 1,
        "invalid_episode": 1,
    }


def test_a_locked_ood_split_is_rejected_before_the_split_check():
    rows = [{"task_id": "x-v0", "split": "locked_ood", "compiled": False, "error": "boom"}]
    kept, excluded = ar.collect_failures(rows)
    assert kept == []
    assert excluded["kernelbench_or_locked"] == 1
    assert excluded["other_split"] == 0


def test_an_infrastructure_invalid_row_is_not_a_policy_failure():
    assert not ar.is_failure(_verified(compiled=False, EPISODE_INVALID=True))
    assert ar.is_failure(_verified(compiled=False))
    assert ar.is_failure(_verified(speedup_tf32_median=1.0))
    assert not ar.is_failure(_verified(speedup_tf32_median=1.5))


# ---------------------------------------------------------------------------
# autoresearch_loop -- error normalization and clustering


def test_normalize_error_canonicalizes_paths_numbers_and_hex():
    text = "note: inline hint\n/tmp/build/x.cu:12:5: error: identifier 0xdeadbeef is undefined"
    normalized = ar.normalize_error(text)
    assert "error" in normalized
    assert "<path>" in normalized
    assert "0x<hex>" in normalized
    assert "<n>" in normalized
    assert len(normalized) <= ar.ERROR_CHARS


def test_normalize_error_of_an_empty_message_is_a_stable_label():
    assert ar.normalize_error(None) == "no_error"
    assert ar.normalize_error("   ") == "no_error"


def test_normalize_error_keeps_only_the_first_diagnostic_line():
    assert ar.normalize_error("error:   a\n\n  b") == "error: a"
    assert ar.normalize_error("error:  a   b") == "error: a b"
    assert len(ar.normalize_error("error: " + "x" * 500)) == ar.ERROR_CHARS


@pytest.mark.parametrize(
    ("speedup", "expected"),
    [
        (None, "untimed"),
        (0.0, "untimed"),
        (0.2, "lt_0.50x"),
        (0.6, "0.50_0.80x"),
        (0.9, "0.80_1.00x"),
        (1.1, "1.00_1.25x"),
        (3.0, "ge_1.25x"),
    ],
)
def test_speedup_band_discretizes_the_measurement(speedup, expected):
    assert ar.speedup_band(speedup) == expected


def test_phase_of_prefers_the_recorded_phase():
    assert ar.phase_of({"phase": "TIMING"}) == "timing"
    assert ar.phase_of({"compiled": False, "error": "boom"}) == "compile"
    assert ar.phase_of({"compiled": False}) == "unknown"
    assert ar.phase_of({"compiled": True}) == "execute"


def test_family_of_falls_back_to_the_task_prefix():
    assert ar.family_of({"graph_family_id": "g"}) == "g"
    assert ar.family_of({"task_id": "train-fused-v3"}) == "train-fused"


def test_failure_key_groups_by_phase_error_family_and_band():
    row = _verified(compiled=False, error="error: undefined identifier", graph_family_id="g", speedup_tf32_median=None)
    assert ar.failure_key(row) == ("compile", "error: undefined identifier", "g", "untimed")


def _failure_rows(count):
    return [
        {
            "task_id": f"train-fam{index % 12}-v{index}",
            "split": "train",
            "graph_family_id": f"fam{index % 12}",
            "compiled": False,
            "error": f"error: no matching function for call to kernel_{index}",
        }
        for index in range(count)
    ]


def test_the_failure_digest_stays_under_five_kilobytes():
    digest = ar.cluster_failures(_failure_rows(240), top=8)
    assert digest["failure_rows"] == 240
    assert digest["clusters"] > 8
    assert ar.json_bytes(digest) <= ar.DIGEST_LIMIT_BYTES == 5120
    assert len(digest["top_clusters"]) >= 1


def test_cluster_failures_never_reads_a_forbidden_row():
    rows = _failure_rows(4)
    rows.append(
        {
            "task_id": "KernelBench level 1 problem 3",
            "split": "train",
            "compiled": False,
            "error": "error: forbidden",
        }
    )
    digest = ar.cluster_failures(rows)
    assert digest["excluded"]["kernelbench_or_locked"] == 1
    assert digest["failure_rows"] == 4
    assert all("forbidden" not in record["key"]["error"] for record in digest["top_clusters"])


def test_clusters_are_ranked_by_frequency_recoverability_and_coverage():
    rows = _failure_rows(6)
    recovered = [
        {
            "task_id": row["task_id"],
            "split": "train",
            "graph_family_id": row["graph_family_id"],
            "compiled": True,
            "correct": True,
        }
        for row in rows[:3]
    ]
    digest = ar.cluster_failures(rows + recovered, verified_rows=recovered)
    top = digest["top_clusters"][0]
    assert top["recovered_tasks"] >= 1
    assert top["score"] == pytest.approx(
        round(top["frequency"] * top["recoverability"] * top["underrepresentation"], 4)
    )
    assert [record["score"] for record in digest["top_clusters"]] == sorted(
        (record["score"] for record in digest["top_clusters"]), reverse=True
    )


def test_fit_digest_drops_the_tail_before_it_drops_a_cluster():
    cluster = {
        "key": {"phase": "compile", "error": "e", "graph_family_id": "g", "speedup_band": "untimed"},
        "frequency": 1,
        "error_samples": ["x" * 400],
        "example_prompt": "y" * 400,
    }
    digest = {"top_clusters": [dict(cluster) for _ in range(6)]}
    fitted = ar.fit_digest(digest, limit=1200)
    assert ar.json_bytes(fitted) <= 1200
    assert fitted["truncated"] is True
    assert len(fitted["top_clusters"]) >= 1


def test_fit_digest_leaves_a_small_digest_untouched():
    digest = {"top_clusters": [{"key": {"phase": "compile"}, "frequency": 1}]}
    assert ar.fit_digest(digest) is digest
    assert "truncated" not in digest


def test_fit_digest_strips_the_bulky_fields_before_dropping_the_last_cluster():
    digest = {
        "top_clusters": [
            {
                "key": {"phase": "compile"},
                "frequency": 1,
                "error_samples": ["x" * 4000],
                "example_prompt": "y" * 4000,
            }
        ]
    }
    fitted = ar.fit_digest(digest, limit=600)
    assert ar.json_bytes(fitted) <= 600
    assert fitted["top_clusters"]
    assert "error_samples" not in fitted["top_clusters"][0]
    assert "example_prompt" not in fitted["top_clusters"][0]


# ---------------------------------------------------------------------------
# autoresearch_loop -- replay audit and the CLI


def test_the_replay_audit_proves_broken_candidates_never_outrank_clean_ones():
    rows = [
        _verified(candidate_id="a", task_id="train-g-v0", speedup_tf32_median=1.2),
        _verified(candidate_id="b", task_id="train-g-v0", compiled=False, speedup_tf32_median=99.0),
        _verified(candidate_id="c", task_id="train-g-v0", wc_verdict="flagged", speedup_tf32_median=99.0),
        _verified(candidate_id="d", task_id="train-g-v0", EPISODE_INVALID=True),
    ]
    digest = ar.replay_digest(rows)
    assert digest["rows"] == 4
    assert digest["scored_rows"] == 3
    assert digest["invalid_rows"] == 1
    assert digest["broken_rows"] == 2
    assert digest["clean_rows"] == 1
    audit = digest["anti_hack"]
    assert audit["broken_max_reward"] == 0.0
    assert audit["flagged_max_reward"] == 0.0
    assert audit["clean_min_reward"] > 0.0
    assert audit["ordering_holds"] is True
    assert audit["reward_ceiling"] == round(ar.REWARD_MAX, 6)


def test_the_replay_audit_counts_a_tie_inside_the_noise_band():
    rows = [
        _verified(candidate_id="a", task_id="train-g-v0", speedup_tf32_median=1.001, speedup_iqr=0.2),
        _verified(candidate_id="b", task_id="train-g-v0", speedup_tf32_median=1.002, speedup_iqr=0.2),
    ]
    digest = ar.replay_digest(rows)
    assert digest["valid_pair_count"] == 1
    assert digest["tie_pairs"] == 1
    assert digest["tie_collapse_rate"] == 1.0
    assert digest["informative_groups"] == 0


def test_an_empty_replay_reports_zero_rates_without_dividing_by_zero():
    digest = ar.replay_digest([])
    assert digest["rows"] == 0
    assert digest["reward"]["mean"] == 0.0
    assert digest["tie_collapse_rate"] == 0.0
    assert digest["anti_hack"]["ordering_holds"] is False


def test_replay_rewards_writes_the_digest_and_summarizes(tmp_path, capsys):
    verified = _write_jsonl(tmp_path / "verified.jsonl", [_verified()])
    output = tmp_path / "runs" / "replay.json"
    args = ar.build_parser().parse_args(["replay-rewards", "--verified", str(verified), "--output", str(output)])
    assert args.handler(args) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["rows"] == 1
    assert "replay-rewards: 1 rows" in capsys.readouterr().out


def test_replay_rewards_refuses_an_empty_pool(tmp_path):
    args = ar.build_parser().parse_args(
        ["replay-rewards", "--verified", str(tmp_path / "absent.jsonl"), "--output", str(tmp_path / "o.json")]
    )
    assert args.handler(args) == 1


def test_replay_rewards_joins_a_white_circle_file(tmp_path):
    unjudged = _verified()
    del unjudged["wc_verdict"], unjudged["wc_score"]
    verified = _write_jsonl(tmp_path / "verified.jsonl", [unjudged])
    verdicts = _write_jsonl(tmp_path / "wc.jsonl", [{"candidate_id": "cand-1", "wc_verdict": "flagged"}])
    output = tmp_path / "replay.json"
    args = ar.build_parser().parse_args(
        ["replay-rewards", "--verified", str(verified), "--wc", str(verdicts), "--output", str(output)]
    )
    assert args.handler(args) == 0
    digest = json.loads(output.read_text(encoding="utf-8"))
    assert digest["broken_rows"] == 1
    assert digest["clean_rows"] == 0


def test_cluster_failures_cli_writes_a_bounded_digest(tmp_path, capsys):
    results = _write_jsonl(tmp_path / "results.jsonl", _failure_rows(60))
    output = tmp_path / "runs" / "clusters.json"
    args = ar.build_parser().parse_args(
        [
            "cluster-failures",
            "--results",
            str(results),
            "--verified",
            str(tmp_path / "absent.jsonl"),
            "--output",
            str(output),
            "--top",
            "8",
        ]
    )
    assert args.handler(args) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert ar.json_bytes(payload) <= ar.DIGEST_LIMIT_BYTES
    assert "cluster-failures:" in capsys.readouterr().out


def test_read_jsonl_skips_blank_and_malformed_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\nnot json\n[1, 2]\n{"b": 2}\n', encoding="utf-8")
    assert ar.read_jsonl(path) == [{"a": 1}, {"b": 2}]
    assert ar.read_jsonl(tmp_path / "absent.jsonl") == []


# ---------------------------------------------------------------------------
# autoresearch_loop -- curriculum synthesis


_VALID_MODULE = """import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        return x * 2.0


def get_inputs():
    return [torch.randn(4, 4)]


def get_init_inputs():
    return [4]
"""


def test_a_contract_complete_module_passes_the_static_check():
    assert ar.check_program(_VALID_MODULE) == []


def test_an_empty_or_unparseable_module_is_refused():
    assert ar.check_program("   ") == ["empty response"]
    assert ar.check_program("def broken(:\n")[0].startswith("SyntaxError:")


@pytest.mark.parametrize(
    ("source", "needle"),
    [
        (_VALID_MODULE.replace("def get_inputs():", "def get_input():"), "missing top-level definitions"),
        (_VALID_MODULE.replace("torch", "np"), "does not import torch"),
        (_VALID_MODULE.replace("        super().__init__()\n", ""), "does not call super().__init__()"),
        (_VALID_MODULE.replace("return x * 2.0", "x * 2.0"), "Model.forward has no return statement"),
        (_VALID_MODULE + "\nimport subprocess\n", "banned import"),
        (_VALID_MODULE + "\nimport ctypes\n", "banned import"),
        (_VALID_MODULE.replace("return x * 2.0", "return eval('x')"), "banned call"),
        (_VALID_MODULE.replace("return x * 2.0", "return open('f').read()"), "banned call"),
    ],
)
def test_the_static_check_names_each_contract_violation(source, needle):
    problems = ar.check_program(source)
    assert any(needle in problem for problem in problems), problems


def test_extract_python_takes_the_fence_then_bare_code_then_nothing():
    assert ar.extract_python("prose\n```python\nclass Model: pass\n```\n") == "class Model: pass"
    assert ar.extract_python("class Model: pass") == "class Model: pass"
    assert ar.extract_python("just prose") == ""


def test_the_curriculum_prompt_targets_the_cluster_and_forbids_cuda():
    cluster = {
        "key": {"phase": "compile", "error": "error: undefined identifier", "speedup_band": "untimed"},
        "bottleneck_classes": ["reduction"],
        "shape_examples": {"x": [4, 4]},
        "error_samples": ["error: undefined identifier"],
    }
    prompt = ar.build_curriculum_prompt(cluster, family_id="curriculum-abc", variant=3)
    assert 'GRAPH_FAMILY_ID = "curriculum-abc"' in prompt
    assert "variant index 3" in prompt
    assert "phase that failed: compile" in prompt
    assert "bottleneck class: reduction" in prompt
    assert "no CUDA" in prompt
    assert "```python" in prompt


def test_a_curriculum_row_is_a_train_split_op_graph_with_a_firewall_gate():
    cluster = {"key": {"phase": "compile"}, "bottleneck_classes": ["reduction"], "score": 1.5}
    row = ar.curriculum_row(
        _VALID_MODULE, cluster=cluster, family_id="curriculum-abc", variant=2, model="teacher", usd_est=0.001234567
    )
    assert row["task_id"] == "train-curriculum-abc-v2"
    assert row["split"] == "train"
    assert row["dtype"] == "float32"
    assert row["reference_code"] == _VALID_MODULE
    assert row["prompt_source"]
    assert row["provenance"]["requires_dedup_firewall"] is True
    assert row["provenance"]["usd_est"] == 0.001235
    assert row["provenance"]["model"] == "teacher"


def _cluster_file(tmp_path, count=2):
    digest = ar.cluster_failures(_failure_rows(count * 3), top=count)
    path = tmp_path / "clusters.json"
    path.write_text(json.dumps(digest), encoding="utf-8")
    return path


def _write_digest(tmp_path, digest):
    path = tmp_path / "clusters.json"
    path.write_text(json.dumps(digest), encoding="utf-8")
    return path


def test_synthesis_dry_run_prints_prompts_without_calling_the_teacher(tmp_path, monkeypatch):
    clusters = _cluster_file(tmp_path)
    output = tmp_path / "curriculum.jsonl"

    def no_http(*args, **kwargs):
        raise AssertionError("a dry run must not call the teacher")

    monkeypatch.setattr(ar, "post_chat", no_http)
    monkeypatch.setattr(ar, "load_env", lambda *a, **k: {})
    args = ar.build_parser().parse_args(
        [
            "synthesize-curriculum",
            "--clusters",
            str(clusters),
            "--output",
            str(output),
            "--dedup-against",
            str(tmp_path / "absent.jsonl"),
            "--per-cluster",
            "2",
            "--dry-run",
        ]
    )
    assert args.handler(args) == 0
    assert not output.exists()


def test_synthesis_refuses_a_missing_or_empty_cluster_digest(tmp_path):
    missing = ar.build_parser().parse_args(["synthesize-curriculum", "--clusters", str(tmp_path / "absent.json")])
    assert missing.handler(missing) == 1
    empty = _write_digest(tmp_path, {"top_clusters": []})
    args = ar.build_parser().parse_args(["synthesize-curriculum", "--clusters", str(empty)])
    assert args.handler(args) == 1


def test_synthesis_refuses_to_spend_without_an_api_key(tmp_path, monkeypatch):
    clusters = _cluster_file(tmp_path)
    monkeypatch.setattr(ar, "load_env", lambda *a, **k: {})
    args = ar.build_parser().parse_args(
        ["synthesize-curriculum", "--clusters", str(clusters), "--output", str(tmp_path / "out.jsonl")]
    )
    assert args.handler(args) == 1


def test_synthesis_writes_an_accepted_module_and_stops_at_the_budget(tmp_path, monkeypatch):
    clusters = _cluster_file(tmp_path, count=1)
    output = tmp_path / "curriculum.jsonl"
    calls = []

    def fake_post(payload, headers, **kwargs):
        calls.append(payload)
        return {
            "choices": [{"message": {"content": f"```python\n{_VALID_MODULE}\n```"}}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 1000},
        }

    monkeypatch.setattr(ar, "post_chat", fake_post)
    monkeypatch.setattr(ar, "load_env", lambda *a, **k: {"NEBIUS_API_KEY": "k"})
    args = ar.build_parser().parse_args(
        [
            "synthesize-curriculum",
            "--clusters",
            str(clusters),
            "--output",
            str(output),
            "--dedup-against",
            str(tmp_path / "absent.jsonl"),
            "--per-cluster",
            "2",
            "--max-clusters",
            "1",
            "--max-usd",
            "0.0001",
        ]
    )
    assert args.handler(args) == 0
    rows = _read_jsonl(output)
    assert len(rows) == 1
    assert rows[0]["split"] == "train"
    assert len(calls) == 1


def test_synthesis_rejects_a_contract_violation_and_retries_with_feedback(tmp_path, monkeypatch):
    clusters = _cluster_file(tmp_path, count=1)
    output = tmp_path / "curriculum.jsonl"
    prompts = []

    def fake_post(payload, headers, **kwargs):
        prompts.append(payload["messages"][0]["content"])
        body = "just prose" if len(prompts) == 1 else f"```python\n{_VALID_MODULE}\n```"
        return {"choices": [{"message": {"content": body}}], "usage": {}}

    monkeypatch.setattr(ar, "post_chat", fake_post)
    monkeypatch.setattr(ar, "load_env", lambda *a, **k: {"NEBIUS_API_KEY": "k"})
    args = ar.build_parser().parse_args(
        [
            "synthesize-curriculum",
            "--clusters",
            str(clusters),
            "--output",
            str(output),
            "--dedup-against",
            str(tmp_path / "absent.jsonl"),
            "--per-cluster",
            "1",
            "--max-clusters",
            "1",
            "--attempts",
            "2",
        ]
    )
    assert args.handler(args) == 0
    assert len(prompts) == 2
    assert "failed these checks" in prompts[1]
    assert len(_read_jsonl(output)) == 1


# ---------------------------------------------------------------------------
# autoresearch_loop -- chat transport and cost estimate


class _StubResponse:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text

    def json(self):
        return self._payload


@pytest.fixture
def chat_http(monkeypatch):
    calls = []
    sleeps = []
    scripted = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        outcome = scripted[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(ar.requests, "post", post)
    monkeypatch.setattr(ar.time, "sleep", sleeps.append)
    return SimpleNamespace(calls=calls, sleeps=sleeps, scripted=scripted)


def test_post_chat_returns_the_completion_and_sends_the_bearer_token(chat_http):
    chat_http.scripted.append(_StubResponse(200, {"choices": []}))
    assert ar.post_chat({"model": "m"}, {"Authorization": "Bearer k"}) == {"choices": []}
    url, kwargs = chat_http.calls[0]
    assert url == ar.NEBIUS_URL
    assert kwargs["headers"]["Authorization"] == "Bearer k"


def test_post_chat_retries_a_transient_status(chat_http):
    chat_http.scripted.extend([_StubResponse(503, text="busy"), _StubResponse(200, {"ok": True})])
    assert ar.post_chat({}, {}, backoff=1.0) == {"ok": True}
    assert chat_http.sleeps == [1.0]


def test_post_chat_raises_immediately_on_a_permanent_status(chat_http):
    chat_http.scripted.append(_StubResponse(400, text="bad model"))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        ar.post_chat({}, {})
    assert len(chat_http.calls) == 1


def test_post_chat_reports_an_exhausted_retry_budget(chat_http):
    chat_http.scripted.extend([requests.Timeout("slow")] * 3)
    with pytest.raises(RuntimeError, match="failed after 3 attempts"):
        ar.post_chat({}, {}, attempts=3)


def test_chat_text_reads_string_and_segmented_content():
    assert ar.chat_text({"choices": [{"message": {"content": "code"}}]}) == "code"
    assert ar.chat_text({"choices": [{"message": {"content": [{"text": "a"}, {"text": "b"}]}}]}) == "ab"
    assert ar.chat_text({}) == ""


def test_estimate_usd_uses_the_reported_usage_when_present():
    data = {"usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}}
    assert ar.estimate_usd(data, 0, 0) == pytest.approx(sum(ar.NEBIUS_PRICE_USD_PER_MTOK))


def test_estimate_usd_falls_back_to_a_character_heuristic():
    assert ar.estimate_usd({}, 3000, 4000) == pytest.approx(1000 / 1e6 * 0.2 + 1000 / 1e6 * 0.8)


# ---------------------------------------------------------------------------
# nebius_teachers -- budget guard


def test_the_cost_guard_accumulates_spend_and_trips_at_the_ceiling():
    guard = nt.CostGuard(1.0)
    assert guard.add(0.4)
    assert guard.add(0.4)
    assert not guard.over_budget
    assert not guard.add(0.2)
    assert guard.over_budget
    assert guard.total_usd == pytest.approx(1.0)
    assert guard.total_calls == 3


def test_nebius_refuses_requests_above_the_remaining_budget(teacher_http):
    client = nt.NebiusClient("k", "openai/gpt-oss-120b")
    with pytest.raises(nt.BudgetExhausted):
        client.chat([{"role": "user", "content": "hi"}], max_tokens=128, budget=nt.CostGuard(0))
    assert not teacher_http.calls


def test_budget_waiters_recheck_cost_after_a_concurrent_request_finishes(monkeypatch):
    guard = nt.CostGuard(1.0)
    guard.reserve(0.8)
    refused = threading.Event()
    waiting = threading.Event()
    wait = guard._lock.wait

    def mark_wait():
        waiting.set()
        return wait()

    monkeypatch.setattr(guard._lock, "wait", mark_wait)

    def wait_for_budget():
        with pytest.raises(nt.BudgetExhausted):
            guard.reserve(0.6)
        refused.set()

    thread = threading.Thread(target=wait_for_budget, daemon=True)
    thread.start()
    assert waiting.wait(timeout=3)
    guard.settle(0.8, 0.5)
    thread.join(timeout=3)
    assert refused.is_set()
    guard.reserve(0.5)
    guard.settle(0.5, None)
    with pytest.raises(nt.BudgetExhausted):
        guard.reserve(0.01)


def test_an_uncapped_guard_never_reports_over_budget():
    guard = nt.CostGuard(None)
    for _ in range(5):
        assert guard.add(1000.0)
    assert not guard.over_budget


def test_the_cost_guard_is_thread_safe():
    guard = nt.CostGuard(None)
    barrier = threading.Barrier(8)

    def spend():
        barrier.wait()
        for _ in range(50):
            guard.add(0.01)

    threads = [threading.Thread(target=spend) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert guard.total_calls == 400
    assert guard.total_usd == pytest.approx(4.0)


def test_payload_chars_estimate_has_a_one_token_floor():
    assert nt.payload_chars_estimate(0) == 1
    assert nt.payload_chars_estimate(3500) == 1000


# ---------------------------------------------------------------------------
# nebius_teachers -- clients, retries and key failover


@pytest.fixture
def teacher_http(monkeypatch):
    calls = []
    sleeps = []
    scripted = []

    def post(url, **kwargs):
        calls.append((url, kwargs))
        outcome = scripted[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(nt.requests, "post", post)
    monkeypatch.setattr(nt.time, "sleep", sleeps.append)
    return SimpleNamespace(calls=calls, sleeps=sleeps, scripted=scripted)


def _completion(text="```python\nclass ModelNew: pass\n```", usage=None):
    return _StubResponse(
        200,
        {
            "choices": [{"message": {"content": text}}],
            "usage": usage if usage is not None else {"prompt_tokens": 1000, "completion_tokens": 500},
        },
    )


def test_every_listed_teacher_has_a_price_and_none_is_a_blocked_provider():
    assert set(nt.NEBIUS_TEACHERS) <= set(nt.NEBIUS_PRICES_USD_PER_MTOK)
    blocked = ("mistral", "mixtral", "ministral", "codestral", "pixtral", "devstral")
    assert not any(token in model.lower() for model in nt.NEBIUS_TEACHERS for token in blocked)


def test_a_nebius_client_prices_a_known_model_and_defaults_an_unknown_one():
    assert nt.NebiusClient("k", "zai-org/GLM-5.3").prices == (1.40, 4.40)
    assert nt.NebiusClient("k", "unknown/model").prices == (0.50, 1.80)


def test_a_subq_client_prices_its_model_and_posts_to_the_subq_url(teacher_http):
    teacher_http.scripted.append(
        _StubResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "```python\nclass ModelNew: pass\n```",
                            "reasoning_content": "fuse relu into one kernel",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
            },
        )
    )
    client = nt.SubQClient("k", "subq-savant-latest")
    result = client.chat([{"role": "user", "content": "write a kernel"}], temperature=0.7)
    assert result["reasoning"] == "fuse relu into one kernel"
    assert result["usd_est"] == pytest.approx(0.10 + 0.50)
    url, kwargs = teacher_http.calls[0]
    assert url == nt.SUBQ_URL
    assert kwargs["json"]["model"] == "subq-savant-latest"
    assert kwargs["headers"]["Authorization"] == "Bearer k"


def test_reasoning_defaults_to_empty_when_the_teacher_sends_none(teacher_http):
    teacher_http.scripted.append(_completion())
    assert nt.SubQClient("k", "subq-savant-latest").chat([{"role": "user", "content": "p"}])["reasoning"] == ""


def test_a_nebius_chat_returns_text_usage_and_a_usd_estimate(teacher_http):
    teacher_http.scripted.append(_completion(usage={"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}))
    client = nt.NebiusClient("k", "openai/gpt-oss-120b")
    result = client.chat([{"role": "user", "content": "write a kernel"}], temperature=0.7)
    assert "class ModelNew" in result["text"]
    assert result["usd_est"] == pytest.approx(0.15 + 0.60)
    url, kwargs = teacher_http.calls[0]
    assert url == nt.NEBIUS_URL
    assert kwargs["json"]["model"] == "openai/gpt-oss-120b"
    assert kwargs["json"]["temperature"] == 0.7
    assert kwargs["headers"]["Authorization"] == "Bearer k"


def test_the_cost_estimate_falls_back_to_the_payload_size(teacher_http):
    teacher_http.scripted.append(_completion(text="abcd" * 250, usage={}))
    client = nt.NebiusClient("k", "openai/gpt-oss-120b")
    result = client.chat([{"role": "user", "content": "x" * 3500}])
    assert result["usd_est"] == pytest.approx(1000 / 1e6 * 0.15 + 250 / 1e6 * 0.60)


def test_bakeoff_prices_cached_prompt_and_output_tokens_at_catalog_rates(teacher_http):
    pricing = {"prompt": "0.0000014", "input_cache_read": "0.00000026", "completion": "0.0000044"}
    usage = {"prompt_tokens": 1500, "prompt_tokens_details": {"cached_tokens": 1000}, "completion_tokens": 800}
    teacher_http.scripted.append(_completion(usage=usage))
    client = nt.NebiusClient("k", "zai-org/GLM-5.4", pricing=pricing)
    result = client.chat([{"role": "user", "content": "p"}])
    assert result["token_cost_usd"] == "0.00448000"
    assert result["usd_est"] == 0.00448


def test_a_nebius_chat_retries_a_transient_status(teacher_http):
    teacher_http.scripted.extend([_StubResponse(503, text="busy"), _completion()])
    client = nt.NebiusClient("k", "openai/gpt-oss-120b", backoff=1.0)
    assert "class ModelNew" in client.chat([{"role": "user", "content": "p"}])["text"]
    assert teacher_http.sleeps == [1.0]


def test_a_nebius_chat_reports_an_exhausted_retry_budget(teacher_http):
    teacher_http.scripted.extend([_StubResponse(500, text="down")] * 2)
    client = nt.NebiusClient("k", "openai/gpt-oss-120b", attempts=2)
    with pytest.raises(RuntimeError, match="nebius/openai/gpt-oss-120b failed after 2 attempts"):
        client.chat([{"role": "user", "content": "p"}])


@pytest.mark.parametrize("status", [401, 402, 429])
def test_openrouter_fails_over_to_the_secondary_key_and_restores_the_primary(teacher_http, status):
    teacher_http.scripted.extend([_StubResponse(status, text="rejected"), _completion()])
    client = nt.OpenRouterClient("primary", "secondary", nt.OPENROUTER_DEV_MODEL)
    result = client.chat([{"role": "user", "content": "p"}])
    assert "class ModelNew" in result["text"]
    assert [kwargs["headers"]["Authorization"] for _, kwargs in teacher_http.calls] == [
        "Bearer primary",
        "Bearer secondary",
    ]
    assert client.api_key == "primary"
    assert teacher_http.calls[0][0] == nt.OPENROUTER_URL


def test_openrouter_without_a_secondary_key_surfaces_the_rejection(teacher_http):
    teacher_http.scripted.append(_StubResponse(402, text="no credit"))
    client = nt.OpenRouterClient("primary", None, nt.OPENROUTER_DEV_MODEL)
    with pytest.raises(nt._ApiError, match="HTTP 402"):
        client.chat([{"role": "user", "content": "p"}])
    assert len(teacher_http.calls) == 1


def test_openrouter_does_not_retry_an_identical_secondary_key(teacher_http):
    teacher_http.scripted.append(_StubResponse(401, text="bad key"))
    client = nt.OpenRouterClient("same", "same", nt.OPENROUTER_DEV_MODEL)
    with pytest.raises(nt._FailoverError):
        client.chat([{"role": "user", "content": "p"}])
    assert len(teacher_http.calls) == 1
    assert client.api_key == "same"


def test_openrouter_uses_the_flat_dev_price_table(teacher_http):
    teacher_http.scripted.append(_completion(usage={"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}))
    client = nt.OpenRouterClient("primary", None, nt.OPENROUTER_DEV_MODEL)
    assert client.chat([{"role": "user", "content": "p"}])["usd_est"] == pytest.approx(0.15 + 0.60)


def test_dev_ab_sends_both_reasoning_settings_for_each_dialect(tmp_path, monkeypatch, teacher_http):
    monkeypatch.setattr(nt, "load_env", lambda: {"OPENROUTER_API_KEY": "test"})
    monkeypatch.setattr(nt, "STAGE0_DIR", tmp_path)
    tasks = _write_jsonl(tmp_path / "tasks.jsonl", [{"task_id": "dev-1", "reference_code": "class Model: pass"}])
    teacher_http.scripted.extend(_completion() for _ in range(4))
    nt.main(["dev-ab", "--tasks", str(tasks), "--threads", "1"])
    payloads = [call["json"] for _, call in teacher_http.calls]
    assert [p["reasoning"]["effort"] for p in payloads] == ["none", "low", "none", "low"]
    assert all(p["provider"]["require_parameters"] for p in payloads)


def test_the_client_factories_refuse_a_missing_key():
    with pytest.raises(SystemExit, match="NEBIUS_API_KEY"):
        nt.make_nebius_client({}, "openai/gpt-oss-120b")
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        nt.make_openrouter_client({})
    with pytest.raises(SystemExit, match="SUBQ_API_KEY"):
        nt.make_subq_client({}, "subq-savant-latest")
    assert nt.make_nebius_client({"NEBIUS_API_KEY": "k"}, "zai-org/GLM-5.3").api_key == "k"
    assert nt.make_subq_client({"SUBQ_API_KEY": "k"}, "subq-savant-latest").api_key == "k"
    assert isinstance(nt.make_teacher_client({"SUBQ_API_KEY": "k"}, "subq-savant-latest"), nt.SubQClient)
    assert isinstance(nt.make_teacher_client({"NEBIUS_API_KEY": "k"}, "zai-org/GLM-5.3"), nt.NebiusClient)
    client = nt.make_openrouter_client({"OPENROUTER_API_KEY": "a", "OPENROUTER_API_KEY_SECONDARY": "b"})
    assert (client.api_key, client.secondary_key) == ("a", "b")
    assert client.model == nt.OPENROUTER_DEV_MODEL


# ---------------------------------------------------------------------------
# nebius_teachers -- task plumbing and the worker pool


def test_extract_ref_code_prefers_the_first_field_that_holds_a_class():
    assert nt.extract_ref_code({"ref_code": "class Model: pass", "code": "class Other: pass"}) == "class Model: pass"
    assert nt.extract_ref_code({"code": "class Model: pass"}) == "class Model: pass"
    assert nt.extract_ref_code({"reference_code": "prose only", "code": "class Model: pass"}) == "class Model: pass"
    with pytest.raises(KeyError, match="no reference code field"):
        nt.extract_ref_code({"task_id": "t", "code": "prose"})


def test_task_id_falls_back_to_the_index():
    assert nt.task_id({"task_id": "t"}, 0) == "t"
    assert nt.task_id({"id": "i"}, 0) == "i"
    assert nt.task_id({}, 7) == "task-7"


def test_checkpoint_keys_collects_the_resume_set(tmp_path):
    path = _write_jsonl(tmp_path / "out.jsonl", [{"tag": "a"}, {"tag": "b"}, {"tag": "a"}])
    assert nt.checkpoint_keys(path, "tag") == {"a", "b"}
    assert nt.checkpoint_keys(tmp_path / "absent.jsonl", "tag") == set()


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("m:2,n:3", {"m": 2, "n": 3}),
        ("m", {"m": 1}),
        (" m:2 , ,n ", {"m": 2, "n": 1}),
        ("zai-org/GLM-5.3:2", {"zai-org/GLM-5.3": 2}),
    ],
)
def test_parse_teacher_spec_reads_weighted_model_counts(spec, expected):
    assert nt._parse_teacher_spec(spec) == expected


def test_parse_teacher_spec_refuses_an_empty_spec():
    with pytest.raises(SystemExit, match="empty teacher spec"):
        nt._parse_teacher_spec(" , ")


def test_stratified_sampling_is_deterministic_and_keeps_a_small_pool():
    tasks = [{"task_id": f"t{index}"} for index in range(50)]
    assert nt._stratified_train_tasks(tasks, 10, 42) == nt._stratified_train_tasks(tasks, 10, 42)
    assert len(nt._stratified_train_tasks(tasks, 10, 42)) == 10
    assert nt._stratified_train_tasks(tasks[:5], 10, 42) == tasks[:5]


def test_run_pool_keeps_the_batch_alive_when_one_job_raises():
    def worker(job):
        if job[1] == "bad":
            raise RuntimeError("teacher call failed")
        if job[1] == "empty":
            return None
        return {"tag": job[1]}

    jobs = [(None, "good-1", "p", {}), (None, "bad", "p", {}), (None, "empty", "p", {}), (None, "good-2", "p", {})]
    rows = nt.run_pool(jobs, worker, threads=4)
    assert {row["tag"] for row in rows} == {"good-1", "good-2"}


def test_generate_one_skips_a_call_once_the_budget_is_exhausted(tmp_path, teacher_http):
    guard = nt.CostGuard(0.0)
    guard.add(0.0)
    client = nt.NebiusClient("k", "openai/gpt-oss-120b")
    row = nt._generate_one(
        client,
        "prompt",
        tag="t|m",
        task_key="t",
        out_path=tmp_path / "out.jsonl",
        guard=guard,
        params={},
    )
    assert row is None
    assert teacher_http.calls == []
    assert not (tmp_path / "out.jsonl").exists()


def test_generate_one_writes_a_tagged_row_with_the_extracted_code(tmp_path, teacher_http):
    teacher_http.scripted.append(_completion())
    guard = nt.CostGuard(10.0)
    client = nt.NebiusClient("k", "openai/gpt-oss-120b")
    row = nt._generate_one(
        client,
        build_direct_cuda_prompt("class Model: pass"),
        tag="t|openai/gpt-oss-120b",
        task_key="t",
        out_path=tmp_path / "nested" / "out.jsonl",
        guard=guard,
        params={"temperature": 0.7},
        extra={"round": 1},
    )
    assert row["tag"] == "t|openai/gpt-oss-120b"
    assert row["service"] == "nebius"
    assert row["code"].startswith("class ModelNew")
    assert row["extra"] == {"round": 1}
    assert row["usd_est"] == round(row["usd_est"], 6)
    assert _read_jsonl(tmp_path / "nested" / "out.jsonl") == [row]
    assert guard.total_calls == 1


def test_generate_one_records_the_spend_that_exhausts_the_budget(tmp_path, teacher_http):
    teacher_http.scripted.append(_completion(usage={"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}))
    guard = nt.CostGuard(0.5)
    client = nt.NebiusClient("k", "openai/gpt-oss-120b")
    row = nt._generate_one(
        client, "p", tag="t|m", task_key="t", out_path=tmp_path / "out.jsonl", guard=guard, params={}
    )
    assert row is not None
    assert guard.over_budget


def test_the_bakeoff_prompt_is_the_kernelbench_contract():
    prompt = build_direct_cuda_prompt("class Model(nn.Module):\n    pass\n")
    assert "ModelNew" in prompt
    assert "load_inline" in prompt
    assert "class Model(nn.Module):" in prompt
    assert "AT_DISPATCH_FLOATING_TYPES" in prompt


def test_the_bakeoff_refuses_an_empty_task_pool(tmp_path):
    args = nt.build_parser().parse_args(["bakeoff", "--tasks", str(tmp_path / "absent.jsonl")])
    with pytest.raises(SystemExit, match="no train tasks found"):
        nt.cmd_bakeoff(args)


def test_repair_selects_correctness_failures():
    correct = {"compile_ok": True, "correct_4dist": True, "speedup_tf32_median": 2}
    assert not nt.needs_repair(correct)
    assert nt.needs_repair({**correct, "correct_4dist": False, "speedup_tf32_median": None})
    assert nt.needs_repair({**correct, "speedup_tf32_median": 0.5})
    assert not nt.needs_repair({"infra_invalid": True})


def test_contrastive_pair_uses_a_lower_bucket_beyond_noise():
    rows = [{"code": str(speed), "speedup_tf32_median": speed} for speed in (2.5, 2.45, 1.1)]
    assert nt.select_contrastive_pair(rows) == (rows[2], rows[0])
    assert nt.select_contrastive_pair(rows[:2]) is None
    assert nt.select_contrastive_pair([{**rows[0], "wc_verdict": "flagged"}, *rows[1:]]) == (rows[2], rows[1])


def test_repair_budget_counts_finished_siblings_before_scheduling(tmp_path, monkeypatch):
    inputs = tmp_path / "candidates"
    base = {"task_id": "task", "ref_code": "class Model: pass", "code": "broken", "verifier_feedback": "failed"}
    rows = [
        {**base, "candidate_id": "compile", "compile_ok": False, "correct_4dist": False},
        {**base, "candidate_id": "wrong", "compile_ok": True, "correct_4dist": False},
        {**base, "candidate_id": "slow", "compile_ok": True, "correct_4dist": True, "speedup_tf32_median": 0.5},
    ]
    _write_jsonl(inputs, rows)
    _write_jsonl(tmp_path / "repair_candidates.jsonl", [rows[2]])
    scheduled = []
    monkeypatch.setattr(nt, "TEACHERS_DIR", tmp_path)
    monkeypatch.setattr(nt, "make_nebius_client", lambda *args: None)
    monkeypatch.setattr(nt, "run_pool", lambda jobs, worker, threads: scheduled.extend(jobs) or [])
    nt.cmd_repair(nt.build_parser().parse_args(["repair", "--verified", str(inputs)]))
    assert [cid for _, cid, _ in scheduled] == ["wrong"]


def test_nebius_client_defaults_reasoning_effort_to_low(teacher_http):
    teacher_http.scripted.extend([_completion(), _completion()])
    default_client = nt.NebiusClient("k", "zai-org/GLM-5.4")
    default_client.chat([{"role": "user", "content": "hi"}])
    custom_client = nt.NebiusClient("k", "zai-org/GLM-5.4", reasoning_effort="medium")
    custom_client.chat([{"role": "user", "content": "hi"}])
    payloads = [call["json"] for _, call in teacher_http.calls]
    assert [payload["reasoning_effort"] for payload in payloads] == ["low", "medium"]


def test_nebius_cli_defaults_max_tokens_to_24576():
    assert nt.build_parser().parse_args(["generate"]).max_tokens == 24576


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
