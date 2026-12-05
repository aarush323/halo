"""Regression tests for v3 grader evidence and dataset selection."""

from types import SimpleNamespace

from build_v3 import (
    MODAL_REGRADE,
    MODAL_REPORT,
    Candidate,
    Grade,
    dedupe_modal_grades,
    matches_shard,
    normalized_code,
    rank_task,
    select_rows,
)


def build_candidate(task, name, speedup, *, gpu="l4", cls="compute_gemm", family=None, code=None, length=5):
    grade = Grade({"task_id": task, "candidate_id": name, "speedup": speedup}, "gemma26b-vllm", gpu, "test")
    return Candidate(grade, [], length, 1.0, cls, family or task, code or name)


def test_rank_uses_raw_speed_only_within_a_device():
    h200 = build_candidate("task", "h200", 1.11, gpu="h200")
    l4 = build_candidate("task", "l4", 3.5, length=10)
    l4_slower = build_candidate("task", "l4_slower", 2.5, length=2)
    t4 = build_candidate("task", "t4", 1.2, gpu="t4", length=3)
    assert rank_task([l4_slower, l4, h200, t4]) == [h200, t4, l4, l4_slower]


def test_dedupe_preserves_indentation_semantics():
    inside = "if flag:\n    work()\n    finish()\n"
    outside = "if flag:\n    work()\nfinish()\n"
    reformatted = "if flag:\n  work() # same implementation\n  finish()\n"
    assert normalized_code(inside) != normalized_code(outside)
    assert normalized_code(inside) == normalized_code(reformatted)


def test_modal_regrade_keeps_one_candidate_with_a_valid_grade():
    row = {"candidate_id": "same", "task_id": "task", "candidate_code": "code", "correct": False}
    original = Grade(row, "gemma26b-vllm", "l4", MODAL_REPORT)
    regrade = Grade({**row, "correct": True}, original.generator, original.gpu, MODAL_REGRADE)
    dropped = []
    grades = list(dedupe_modal_grades([original, regrade], lambda grade, reason: dropped.append((grade, reason))))
    assert grades == [regrade]
    assert dropped == [(original, "duplicate_modal_candidate")]


def test_report_candidate_ids_must_match_the_named_shard():
    expected = {frozenset({"a", "b"})}
    assert matches_shard([{"candidate_id": "b"}, {"candidate_id": "a"}], expected)
    assert not matches_shard([{"candidate_id": "a"}, {"candidate_id": "c"}], expected)
    assert not matches_shard([{"candidate_id": "a"}, {"candidate_id": "a"}, {"candidate_id": "b"}], expected)


def test_family_limit_ranks_evidence_before_task_id_and_retains_slow_singleton():
    low_id = build_candidate("a", "less-evidence", 4.0, family="shared")
    strong = build_candidate("z", "strong", 1.2, gpu="h200", family="shared")
    slow_alternative = build_candidate("z", "slow-alternative", 0.3, family="shared")
    slow_singleton = build_candidate("only", "slow-singleton", 0.2)
    below_parity = build_candidate("valid", "below-parity", 0.8)
    dropped = {}
    args = SimpleNamespace(per_task=2, per_family=1, reduction_share=0.30)
    rows = select_rows(
        [low_id, strong, slow_alternative, slow_singleton, below_parity],
        args,
        lambda grade, reason: dropped.update({grade.row["candidate_id"]: reason}),
    )
    assert rows == [strong, slow_singleton, below_parity]
    assert dropped == {"slow-alternative": "slow_with_alternative", "less-evidence": "family_cap"}


def test_second_answer_needs_distinct_code_and_clear_speed_evidence():
    primary = build_candidate("a", "primary", 1.6, code="same")
    duplicate = build_candidate("a", "duplicate", 1.5, code="same")
    alternate = build_candidate("a", "alternate", 1.2)
    weak = build_candidate("a", "weak", 0.9)
    other_class = [build_candidate(str(i), str(i), 1.2, cls="memory_bound") for i in range(3)]
    dropped = {}
    args = SimpleNamespace(per_task=2, per_family=8, reduction_share=0.30)
    rows = select_rows(
        [primary, duplicate, alternate, weak, *other_class],
        args,
        lambda grade, reason: dropped.update({grade.row["candidate_id"]: reason}),
    )
    assert rows == [primary, *other_class, alternate]
    assert dropped == {"duplicate": "duplicate_code", "weak": "second_lacks_speed_evidence"}


def test_class_imbalance_keeps_eligible_tasks():
    slow = build_candidate("slow", "slow", 0.2)
    faster = build_candidate("faster", "faster", 1.8)
    other = build_candidate("other", "other", 1.8, cls="memory_bound")
    dropped = []
    args = SimpleNamespace(per_task=2, per_family=8, reduction_share=0.30)
    rows = select_rows([slow, faster, other], args, lambda grade, reason: dropped.append((grade, reason)))
    assert rows == [slow, faster, other]
    assert not dropped
