#!/usr/bin/env python
"""The contamination firewall is the last line before tuning: a banned dataset, a leaked holdout
signature, or a surviving near-duplicate would poison the whole corpus. These tests pin every layer
against generated op-graph problems — the same text the firewall fingerprints — and hold the
committed audit to its own verdict, so a regenerated corpus that regressed could never be committed
as clean."""

import json
from pathlib import Path

import pytest

from competition.data import dedup_firewall as fw
from competition.data import op_graph_generator as og

ROOT = Path(__file__).resolve().parents[3]
AUDIT_PATH = ROOT / "artifacts" / "dedup_audit.json"
MAX_AUDIT_BYTES = 10 * 1024 * 1024


def _record(row_id, code, source="probe"):
    return fw.Record(source=source, row_id=row_id, code=code)


def _problem(split, family_index=0, variant=0):
    registry = og.families_for(split)
    return og.build_problem(registry[family_index], variant, split)


# ---------------------------------------------------------------------------
# layer 0: the hard ban list


@pytest.mark.parametrize(
    "repo_id",
    [
        "GPUMODE/KernelBook",
        "gpumode/kernelbook",
        "SakanaAI/AI-CUDA-Engineer-Archive",
        "hkust-nlp/drkernel-validation-data",
        "marin-community/glm-5.2-kernelgym-rollouts",
        "Infatoshi/kernelbench-level1",
        "Infatoshi/kernelbench-samples",
        "ScalingIntelligence/kernelbench-samples",
        "kcxain/KernelZero-CUDA-SFT",
    ],
)
def test_a_banned_dataset_is_refused(repo_id):
    with pytest.raises(PermissionError, match="hard ban list|banned prefix"):
        fw.assert_dataset_allowed(repo_id)


@pytest.mark.parametrize(
    "repo_id",
    [
        "ScalingIntelligence/KernelBench",
        "nvidia/compute-eval",
        "BytedTsinghua-SIA/CUDA-Agent-Ops-6K",
        "ByteDance-Seed/cudaLLM-data",
        "hkust-nlp/drkernel-rl-data",
    ],
)
def test_an_allowed_source_pool_passes_the_ban_list(repo_id):
    fw.assert_dataset_allowed(repo_id)


def test_every_declared_pool_and_reference_survives_the_ban_list():
    for repo_id in fw.HF_ENDPOINTS.values():
        fw.assert_dataset_allowed(repo_id)


# ---------------------------------------------------------------------------
# layers 2 and 3: op-DAG signatures and 5-gram Jaccard against the holdouts


def test_shingles_jaccard_separates_a_copy_from_a_stranger():
    near = _record("near", _problem("train")["reference_code"])
    same_family = _record("twin", _problem("train", variant=1)["reference_code"])
    stranger = _record("stranger", _problem("train", family_index=30)["reference_code"])
    assert fw.jaccard(near.shingle, same_family.shingle) >= fw.JACCARD_DROP
    assert fw.jaccard(near.shingle, stranger.shingle) < fw.JACCARD_DROP


def test_layer3_drops_at_half_and_keeps_below_it():
    reference = _record("ref", _problem("train")["reference_code"])
    index = fw.ReferenceIndex()
    index.add("holdout", [reference])
    leaked = _record("leak", _problem("train", variant=1)["reference_code"])
    distinct = _record("ok", _problem("train", family_index=30)["reference_code"])
    kept, dropped, worst = fw.layer3_jaccard([leaked, distinct], index, fw.JACCARD_DROP)
    assert [record.row_id for record in kept] == ["ok"]
    assert [(row_id, where) for row_id, where, _ in dropped] == [("leak", "probe:ref")]
    assert dropped[0][2] >= fw.JACCARD_DROP
    assert 0.0 <= worst < fw.JACCARD_DROP


def test_op_dag_signature_flags_an_exact_call_sequence_match():
    held_out = _record("ref", _problem("train")["reference_code"])
    clone = _record("clone", _problem("train", variant=1)["reference_code"])
    distinct = _record("ok", _problem("train", family_index=30)["reference_code"])
    assert held_out.ops is not None and held_out.ops == clone.ops
    assert held_out.ops != distinct.ops
    kept, dropped, no_ops = fw.layer2_op_dag([clone, distinct], {held_out.ops})
    assert [record.row_id for record in kept] == ["ok"]
    assert [(row_id, reason) for row_id, reason in dropped] == [("clone", "op-dag match")]
    assert no_ops == 0


# ---------------------------------------------------------------------------
# layer 4: cross-dataset deduplication


def test_layer4_collapses_an_identical_normalized_ast():
    original = _record("a", _problem("train")["reference_code"])
    verbatim = _record("a-copy", _problem("train")["reference_code"])
    kept, dropped, _ = fw.layer4_cross_dataset([original, verbatim], fw.JACCARD_DEDUP)
    assert [record.row_id for record in kept] == ["a"]
    assert [(drop["row_id"], drop["reason"]) for drop in dropped] == [("a-copy", "exact normalized AST")]


def test_layer4_collapses_a_near_duplicate_above_zero_point_eight_five():
    base = _problem("train")["reference_code"]
    original = _record("a", base)
    renamed = _record("b", base.replace("skip", "resid"))
    kept, dropped, _ = fw.layer4_cross_dataset([original, renamed], fw.JACCARD_DEDUP)
    assert fw.JACCARD_DEDUP <= fw.jaccard(original.shingle, renamed.shingle) < 1.0
    assert original.ast_digest != renamed.ast_digest
    assert [record.row_id for record in kept] == ["a"]
    assert [(drop["row_id"], drop["reason"]) for drop in dropped] == [("b", "near-duplicate graph")]


def test_layer4_keeps_two_distinct_topologies():
    first = _record("a", _problem("train")["reference_code"])
    second = _record("b", _problem("train", family_index=30)["reference_code"])
    kept, dropped, _ = fw.layer4_cross_dataset([first, second], fw.JACCARD_DEDUP)
    assert [record.row_id for record in kept] == ["a", "b"]
    assert dropped == []


# ---------------------------------------------------------------------------
# the generator: self-contained prompts and family-disjoint splits


@pytest.mark.parametrize("split", ["train", "dev", "locked_ood"])
def test_prompt_source_is_self_contained_and_asks_for_model_new(split):
    row = _problem(split)
    prompt = row["prompt_source"]
    for fragment in ("class Model(nn.Module):", "def get_inputs():", "def get_init_inputs():"):
        assert fragment in prompt
    assert row["reference_code"].rstrip() in prompt
    assert "class ModelNew(nn.Module)" in prompt
    assert "```python" in prompt


def test_the_split_registries_hold_the_declared_family_counts():
    assert len(og.families_for("train")) == 60
    assert len(og.families_for("dev")) == 48
    assert len(og.families_for("locked_ood")) == 100


def test_the_splits_hold_the_declared_problem_counts():
    assert len(og.problems_for("train")) == 600
    assert len(og.problems_for("dev")) == 48
    assert len(og.problems_for("locked_ood")) == 100


def test_no_family_id_crosses_a_split_boundary():
    ids = {split: {family.family_id for family in og.families_for(split)} for split in og.SPLITS}
    assert not (ids["train"] & ids["dev"])
    assert not (ids["train"] & ids["locked_ood"])
    assert not (ids["dev"] & ids["locked_ood"])


def test_the_registry_disjointness_assertion_passes():
    og.assert_registries_disjoint()


# ---------------------------------------------------------------------------
# the committed audit


def _audit():
    assert AUDIT_PATH.is_file(), "artifacts/dedup_audit.json is not committed"
    assert AUDIT_PATH.stat().st_size < MAX_AUDIT_BYTES
    return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))


def test_the_committed_audit_passes_and_stays_under_the_jaccard_bound():
    audit = _audit()
    assert audit["pass"] is True
    assert audit["family_disjointness"]["clean"] is True
    assert audit["cross_split_clean"]["clean"] is True
    assert audit["max_remaining_jaccard_any_split"] < fw.JACCARD_DROP


@pytest.mark.parametrize("section", ["cleaned_pool_vs_holdout", "split_audit"])
def test_the_committed_audit_reports_no_surviving_overlap(section):
    audit = _audit()
    blocks = audit[section].values()
    entries = [entry for block in blocks for entry in (block.values() if section == "split_audit" else [block])]
    assert entries, f"{section} is empty"
    for entry in entries:
        assert entry["jaccard_overlaps"] == 0
        assert entry["op_dag_overlaps"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
