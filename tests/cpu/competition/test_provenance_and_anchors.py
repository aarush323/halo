#!/usr/bin/env python
"""Provenance is the contamination firewall in code: a viral or non-commercial license, a KernelBook source, or a
Mistral-family teacher must be refused before a row can reach training. The general anchor and sentinel caches are
verified against their own manifests when they are present on disk, and skipped cleanly when they are not, so this
file passes on a fresh clone that has not downloaded them."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

from competition.data import provenance as pv

ROOT = Path(__file__).resolve().parents[3]
ANCHOR_DIR = ROOT / "data_cache" / "general_anchors"
SENTINEL_DIR = ROOT / "data_cache" / "general_sentinels"


def _record(**overrides):
    record = {
        "candidate_id": "cand-0001",
        "source_dataset": "hkust-nlp/drkernel-rl-data",
        "source_revision": "0123456789abcdef",
        "source_license": "Apache-2.0",
        "graph_family_id": "fused-softmax",
        "split": "train",
        "teacher_service": "nebius",
        "teacher_model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "prompt_hash": "a" * 64,
        "verifier_version": "wave1c-v1.0",
        "compile_ok": True,
        "correct_4dist": True,
        "speedup_tf32_median": 1.4,
        "speedup_iqr": 0.02,
        "mem_ratio": 1.1,
        "wc_verdict": "clean",
        "retention_reason": "verified_speedup",
    }
    record.update(overrides)
    return record


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# license allowlist


@pytest.mark.parametrize("license_value", sorted(pv.ALLOWED_LICENSES))
def test_an_allowlisted_license_passes_through_unchanged(license_value):
    assert pv.validate_license(license_value) == license_value


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("apache-2.0", "Apache-2.0"),
        ("apache 2.0", "Apache-2.0"),
        ("apache2", "Apache-2.0"),
        ("mit", "MIT"),
        ("cc by 4.0", "CC-BY-4.0"),
        ("cc-by-sa-4", "CC-BY-SA-4.0"),
        ("bsd-3", "BSD-3-Clause"),
    ],
)
def test_a_license_alias_normalizes_to_its_spdx_tag(alias, canonical):
    assert pv.validate_license(alias) == canonical


@pytest.mark.parametrize(
    "license_value",
    [
        "GPL-3.0",
        "gpl",
        "AGPL-3.0-only",
        "LGPL-2.1",
        "copyleft",
        "CC-BY-NC-4.0",
        "Cc-By-Nc-Sa-4.0",
        "NonCommercial",
        "KernelBook-Reciprocity",
    ],
)
def test_a_viral_or_noncommercial_license_is_refused(license_value):
    with pytest.raises(pv.ProvenanceValidationError, match="disallowed/viral license"):
        pv.validate_license(license_value)


@pytest.mark.parametrize("license_value", ["Unlicense", "Proprietary", "WTFPL", "", "   ", None, 42])
def test_a_license_outside_the_allowlist_is_refused(license_value):
    with pytest.raises(pv.ProvenanceValidationError):
        pv.validate_license(license_value)


def test_the_allowlist_holds_no_copyleft_or_noncommercial_tag():
    assert {"Apache-2.0", "MIT", "CC-BY-4.0", "CC-BY-SA-4.0", "BSD-3-Clause"} == pv.ALLOWED_LICENSES
    for tag in pv.ALLOWED_LICENSES:
        assert not any(token in tag.lower() for token in pv.FORBIDDEN_LICENSE_TOKENS)


# ---------------------------------------------------------------------------
# banned sources and teacher families


@pytest.mark.parametrize("dataset", ["GPUMODE/KernelBook", "kernelbook", "some/KernelBook-mirror"])
def test_a_kernelbook_source_dataset_is_refused(dataset):
    with pytest.raises(pv.ProvenanceValidationError, match="banned source dataset"):
        pv.validate_provenance_record(_record(source_dataset=dataset))


@pytest.mark.parametrize(
    "model",
    [
        "mistral-large-4-0",
        "mistralai/Mixtral-8x7B",
        "mistralai/Ministral-8B",
        "mistralai/Codestral-2501",
        "mistralai/Pixtral-12B",
        "mistralai/Devstral-Small",
    ],
)
def test_a_mistral_family_teacher_model_is_refused(model):
    with pytest.raises(pv.ProvenanceValidationError, match="disallowed teacher model"):
        pv.validate_provenance_record(_record(teacher_model=model))


def test_a_mistral_teacher_service_is_refused():
    with pytest.raises(pv.ProvenanceValidationError, match="disallowed teacher family"):
        pv.validate_provenance_record(_record(teacher_service="Mistral"))


@pytest.mark.parametrize(
    "model",
    ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.3", "openai/gpt-oss-120b", "google/gemma-4-26b-a4b-it"],
)
def test_an_approved_teacher_model_is_accepted(model):
    assert pv.validate_provenance_record(_record(teacher_model=model))["teacher_model"] == model


def test_blank_teacher_fields_normalize_to_none():
    normalized = pv.validate_provenance_record(_record(teacher_service="  ", teacher_model=""))
    assert normalized["teacher_service"] is None
    assert normalized["teacher_model"] is None


# ---------------------------------------------------------------------------
# record schema


def test_a_complete_record_normalizes_every_field():
    normalized = pv.validate_provenance_record(
        _record(source_license="apache-2.0", split="TRAIN", wc_verdict=" CLEAN ", candidate_id="  cand-0001  ")
    )
    assert set(normalized) == set(pv.PROVENANCE_FIELDS)
    assert normalized["source_license"] == "Apache-2.0"
    assert normalized["split"] == "train"
    assert normalized["wc_verdict"] == "clean"
    assert normalized["candidate_id"] == "cand-0001"


@pytest.mark.parametrize("field", pv.PROVENANCE_FIELDS)
def test_a_missing_required_field_is_named(field):
    record = _record()
    del record[field]
    with pytest.raises(pv.ProvenanceValidationError, match="missing required fields"):
        pv.validate_provenance_record(record)


def test_a_non_mapping_record_is_refused():
    with pytest.raises(pv.ProvenanceValidationError, match="must be a dict"):
        pv.validate_provenance_record(["not", "a", "dict"])


@pytest.mark.parametrize("split", ["eval", "holdout", "locked_ood", ""])
def test_a_split_outside_the_allowlist_is_refused(split):
    with pytest.raises(pv.ProvenanceValidationError, match="Field 'split'"):
        pv.validate_provenance_record(_record(split=split))


@pytest.mark.parametrize("split", sorted(pv.ALLOWED_SPLITS))
def test_every_allowlisted_split_is_accepted(split):
    assert pv.validate_provenance_record(_record(split=split))["split"] == split


@pytest.mark.parametrize("prompt_hash", ["abc", "z" * 64, "a" * 15, ""])
def test_a_malformed_prompt_hash_is_refused(prompt_hash):
    with pytest.raises(pv.ProvenanceValidationError, match="prompt_hash"):
        pv.validate_provenance_record(_record(prompt_hash=prompt_hash))


def test_an_uppercase_prompt_hash_is_lowercased():
    assert pv.validate_provenance_record(_record(prompt_hash="AB" * 32))["prompt_hash"] == "ab" * 32


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("speedup_tf32_median", 0.0),
        ("speedup_tf32_median", -1.0),
        ("mem_ratio", 0.0),
        ("speedup_iqr", -0.1),
        ("speedup_tf32_median", float("nan")),
        ("speedup_iqr", float("inf")),
        ("mem_ratio", True),
        ("speedup_tf32_median", "1.5"),
    ],
)
def test_a_malformed_kernel_metric_is_refused(field, value):
    with pytest.raises(pv.ProvenanceValidationError, match=field):
        pv.validate_provenance_record(_record(**{field: value}))


def test_absent_kernel_metrics_are_allowed_by_default():
    normalized = pv.validate_provenance_record(
        _record(compile_ok=None, correct_4dist=None, speedup_tf32_median=None, speedup_iqr=None, mem_ratio=None)
    )
    assert normalized["compile_ok"] is None
    assert normalized["speedup_tf32_median"] is None


def test_kernel_metrics_can_be_made_mandatory():
    with pytest.raises(pv.ProvenanceValidationError, match="compile_ok"):
        pv.validate_provenance_record(_record(compile_ok=None), require_kernel_metrics=True)
    with pytest.raises(pv.ProvenanceValidationError, match="correct_4dist"):
        pv.validate_provenance_record(_record(correct_4dist=None), require_kernel_metrics=True)


@pytest.mark.parametrize("value", [1, "true", 0.0])
def test_a_non_boolean_correctness_flag_is_refused(value):
    with pytest.raises(pv.ProvenanceValidationError, match="compile_ok"):
        pv.validate_provenance_record(_record(compile_ok=value))


def test_a_zero_speedup_iqr_is_a_valid_measurement():
    assert pv.validate_provenance_record(_record(speedup_iqr=0.0))["speedup_iqr"] == 0.0


# ---------------------------------------------------------------------------
# prompt hashing


def test_the_prompt_hash_is_a_deterministic_sha256_digest():
    digest = pv.compute_prompt_hash("optimize   Model\n now")
    assert digest == pv.compute_prompt_hash("optimize Model now")
    assert len(digest) == 64
    assert digest == hashlib.sha256(b"optimize Model now").hexdigest()


def test_the_prompt_hash_of_a_message_list_is_key_order_insensitive():
    left = [{"role": "user", "content": "a"}]
    right = [{"content": "a", "role": "user"}]
    assert pv.compute_prompt_hash(left) == pv.compute_prompt_hash(right)
    assert pv.compute_prompt_hash(left) != pv.compute_prompt_hash([{"role": "user", "content": "b"}])


# ---------------------------------------------------------------------------
# dataset validation


def test_flat_provenance_rows_validate_and_summarize(tmp_path):
    path = _write_jsonl(tmp_path / "rows.jsonl", [_record(), _record(candidate_id="cand-0002", split="val")])
    summary = pv.validate_dataset_jsonl(path)
    assert summary["total_rows"] == 2
    assert summary["unique_candidate_ids"] == 2
    assert summary["splits"] == {"train": 1, "val": 1}
    assert summary["licenses"] == {"Apache-2.0": 2}
    assert summary["retention_reasons"] == {"verified_speedup": 2}


def test_a_nested_provenance_object_is_accepted(tmp_path):
    row = {"prompt": "p", "provenance": _record()}
    path = _write_jsonl(tmp_path / "rows.jsonl", [row])
    assert pv.validate_dataset_jsonl(path)["total_rows"] == 1


def test_a_json_encoded_provenance_string_is_accepted(tmp_path):
    row = {"provenance": json.dumps(_record())}
    path = _write_jsonl(tmp_path / "rows.jsonl", [row])
    assert pv.validate_dataset_jsonl(path)["total_rows"] == 1


def test_a_malformed_provenance_string_is_refused(tmp_path):
    path = _write_jsonl(tmp_path / "rows.jsonl", [{"provenance": "{not json"}])
    with pytest.raises(pv.ProvenanceValidationError, match="invalid JSON string"):
        pv.validate_dataset_jsonl(path)


def test_a_non_object_provenance_is_refused(tmp_path):
    path = _write_jsonl(tmp_path / "rows.jsonl", [{"provenance": ["a"]}])
    with pytest.raises(pv.ProvenanceValidationError, match="must be a JSON object"):
        pv.validate_dataset_jsonl(path)


def test_a_duplicate_candidate_id_is_refused(tmp_path):
    path = _write_jsonl(tmp_path / "rows.jsonl", [_record(), _record()])
    with pytest.raises(pv.ProvenanceValidationError, match="duplicate candidate_id"):
        pv.validate_dataset_jsonl(path)
    assert pv.validate_dataset_jsonl(path, require_unique_ids=False)["unique_candidate_ids"] == 1


def test_a_banned_row_anywhere_in_the_file_fails_the_whole_file(tmp_path):
    path = _write_jsonl(
        tmp_path / "rows.jsonl", [_record(), _record(candidate_id="cand-0002", source_license="GPL-3.0")]
    )
    with pytest.raises(pv.ProvenanceValidationError, match="1 error"):
        pv.validate_dataset_jsonl(path)


def test_malformed_and_non_object_lines_are_reported(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\nnot json\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(pv.ProvenanceValidationError) as excinfo:
        pv.validate_dataset_jsonl(path)
    assert "invalid JSON" in str(excinfo.value)
    assert "expected JSON object" in str(excinfo.value)


def test_the_error_preview_caps_at_twenty_lines(tmp_path):
    rows = [_record(candidate_id=f"cand-{index}", source_license="GPL-3.0") for index in range(25)]
    path = _write_jsonl(tmp_path / "rows.jsonl", rows)
    with pytest.raises(pv.ProvenanceValidationError, match=r"\.\.\. \(\+5 more errors\)"):
        pv.validate_dataset_jsonl(path)


def test_an_empty_dataset_is_refused(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(pv.ProvenanceValidationError, match="is empty"):
        pv.validate_dataset_jsonl(path)


def test_a_missing_dataset_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        pv.validate_dataset_jsonl(tmp_path / "absent.jsonl")


def test_kernel_metrics_can_be_required_across_a_file(tmp_path):
    path = _write_jsonl(tmp_path / "rows.jsonl", [_record(compile_ok=None)])
    with pytest.raises(pv.ProvenanceValidationError, match="compile_ok"):
        pv.validate_dataset_jsonl(path, require_kernel_metrics=True)


# ---------------------------------------------------------------------------
# audit sampling


def test_audit_sampling_is_deterministic_for_a_seed(tmp_path):
    rows = [_record(candidate_id=f"cand-{index:04d}") for index in range(40)]
    path = _write_jsonl(tmp_path / "rows.jsonl", rows)
    first = pv.sample_audit_rows(path, n=10, seed=42)
    assert first == pv.sample_audit_rows(path, n=10, seed=42)
    assert len(first) == 10
    assert first != pv.sample_audit_rows(path, n=10, seed=7)


def test_audit_sampling_returns_every_row_when_n_exceeds_the_file(tmp_path):
    path = _write_jsonl(tmp_path / "rows.jsonl", [_record(), _record(candidate_id="cand-0002")])
    assert len(pv.sample_audit_rows(path, n=100)) == 2


def test_audit_sampling_writes_the_sample_and_can_skip_validation(tmp_path):
    path = _write_jsonl(tmp_path / "rows.jsonl", [_record(candidate_id=f"cand-{index:04d}") for index in range(5)])
    output = tmp_path / "audit" / "sample.jsonl"
    sampled = pv.sample_audit_rows(path, n=3, output_path=output)
    assert _read_jsonl(output) == sampled
    invalid = _write_jsonl(tmp_path / "invalid.jsonl", [{"candidate_id": "x"}])
    assert len(pv.sample_audit_rows(invalid, n=1, validate_all=False)) == 1
    with pytest.raises(pv.ProvenanceValidationError):
        pv.sample_audit_rows(invalid, n=1)


@pytest.mark.parametrize("n", [0, -1])
def test_audit_sampling_refuses_a_nonpositive_size(tmp_path, n):
    path = _write_jsonl(tmp_path / "rows.jsonl", [_record()])
    with pytest.raises(ValueError, match="must be > 0"):
        pv.sample_audit_rows(path, n=n)


# ---------------------------------------------------------------------------
# CLI


def test_the_validate_command_prints_the_summary(tmp_path, monkeypatch, capsys):
    path = _write_jsonl(tmp_path / "rows.jsonl", [_record()])
    monkeypatch.setattr(sys, "argv", ["provenance.py", "validate", str(path)])
    pv.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_rows"] == 1
    assert payload["licenses"] == {"Apache-2.0": 1}


def test_the_sample_command_prints_the_sample_metadata(tmp_path, monkeypatch, capsys):
    path = _write_jsonl(tmp_path / "rows.jsonl", [_record(candidate_id=f"cand-{index:04d}") for index in range(6)])
    output = tmp_path / "sample.jsonl"
    monkeypatch.setattr(
        sys, "argv", ["provenance.py", "sample", str(path), "--n", "2", "--seed", "7", "--output", str(output)]
    )
    pv.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"sampled_rows": 2, "seed": 7, "output": str(output)}
    assert len(_read_jsonl(output)) == 2


# ---------------------------------------------------------------------------
# the on-disk anchor and sentinel caches


def _load_manifest(directory):
    if not (directory / "manifest.json").is_file():
        pytest.skip(f"{directory.name} cache is not present on disk")
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def _load_rows(directory, manifest, block):
    path = Path(manifest[block]["path"])
    if not path.is_file():
        path = directory / Path(path).name
    if not path.is_file():
        pytest.skip(f"{path.name} is not present on disk")
    return path, _read_jsonl(path)


def test_the_anchor_cache_matches_its_manifest():
    manifest = _load_manifest(ANCHOR_DIR)
    path, rows = _load_rows(ANCHOR_DIR, manifest, "anchors")
    summary = pv.validate_dataset_jsonl(path)
    declared = manifest["anchors"]["provenance_summary"]
    for key in (
        "total_rows",
        "unique_candidate_ids",
        "unique_prompt_hashes",
        "licenses",
        "datasets",
        "splits",
        "retention_reasons",
    ):
        assert summary[key] == declared[key], key
    assert summary["total_rows"] == manifest["anchors"]["total_rows"] == len(rows)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["anchors"]["sha256"]


def test_the_anchor_cache_covers_four_domains_evenly():
    manifest = _load_manifest(ANCHOR_DIR)
    _, rows = _load_rows(ANCHOR_DIR, manifest, "anchors")
    per_domain = manifest["anchors"]["per_domain"]
    assert set(per_domain) == {"if", "knowledge", "math", "tool"}
    assert Counter(row["domain"] for row in rows) == Counter(per_domain)
    assert len(set(per_domain.values())) == 1


def test_every_anchor_row_carries_an_allowlisted_license_and_a_clean_provenance():
    manifest = _load_manifest(ANCHOR_DIR)
    _, rows = _load_rows(ANCHOR_DIR, manifest, "anchors")
    for row in rows:
        provenance = row["provenance"]
        assert provenance["source_license"] in pv.ALLOWED_LICENSES
        assert provenance["split"] == "train"
        assert provenance["wc_verdict"] == "anchor_verified"
        assert provenance["verifier_version"] == manifest["verifier_version"]
        assert not any(token in provenance["source_dataset"].lower() for token in pv.FORBIDDEN_DATASET_PATTERNS)
        assert provenance["teacher_model"] is None or not any(
            token in provenance["teacher_model"].lower() for token in pv.FORBIDDEN_TEACHER_PATTERNS
        )


def test_the_sentinel_cache_matches_its_manifest():
    manifest = _load_manifest(SENTINEL_DIR)
    path, rows = _load_rows(SENTINEL_DIR, manifest, "sentinels")
    block = manifest["sentinels"]
    assert len(rows) == block["total_rows"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == block["sha256"]
    assert Counter(row["domain"] for row in rows) == Counter(block["per_domain"])
    assert Counter(row["source_license"] for row in rows) == block["licenses"]
    assert Counter(row["source_dataset"] for row in rows) == block["datasets"]
    assert len({row["sentinel_id"] for row in rows}) == len(rows)
    assert len({row["prompt_hash"] for row in rows}) == len(rows)


def test_every_sentinel_license_is_allowlisted_and_no_source_is_banned():
    manifest = _load_manifest(SENTINEL_DIR)
    _, rows = _load_rows(SENTINEL_DIR, manifest, "sentinels")
    for row in rows:
        assert row["source_license"] in pv.ALLOWED_LICENSES
        assert not any(token in row["source_dataset"].lower() for token in pv.FORBIDDEN_DATASET_PATTERNS)
        assert len(row["prompt_hash"]) == 64
        assert all(character in "0123456789abcdef" for character in row["prompt_hash"])


def test_the_two_manifests_agree_on_the_sentinel_block_and_the_overlap_check():
    anchors = _load_manifest(ANCHOR_DIR)
    sentinels = _load_manifest(SENTINEL_DIR)
    assert anchors["sentinels"] == sentinels["sentinels"]
    assert anchors["overlap_check"] == sentinels["overlap_check"]
    assert anchors["seed"] == sentinels["seed"] == 42


def test_the_recorded_overlap_check_reports_no_contamination():
    manifest = _load_manifest(ANCHOR_DIR)
    overlap = manifest["overlap_check"]
    assert overlap["exact_hash_or_text_overlaps"] == 0
    assert overlap["jaccard_overlaps_ge_threshold"] == 0
    assert overlap["max_observed_jaccard"] < overlap["jaccard_threshold"]


def test_anchor_and_sentinel_prompts_are_disjoint():
    anchor_manifest = _load_manifest(ANCHOR_DIR)
    sentinel_manifest = _load_manifest(SENTINEL_DIR)
    _, anchor_rows = _load_rows(ANCHOR_DIR, anchor_manifest, "anchors")
    _, sentinel_rows = _load_rows(SENTINEL_DIR, sentinel_manifest, "sentinels")
    anchor_hashes = {row["provenance"]["prompt_hash"] for row in anchor_rows}
    sentinel_hashes = {row["prompt_hash"] for row in sentinel_rows}
    assert anchor_hashes & sentinel_hashes == set()

    def user_text(row):
        return " ".join(
            " ".join(message["content"].split()) for message in row["messages"] if message["role"] == "user"
        )

    assert {user_text(row) for row in anchor_rows} & {user_text(row) for row in sentinel_rows} == set()


def test_the_anchor_rendering_check_accounted_for_every_row():
    manifest = _load_manifest(ANCHOR_DIR)
    check = manifest["template_and_arrow_check"]
    assert check["rendered_anchors"] == manifest["anchors"]["total_rows"]
    assert check["rendered_sentinels"] == manifest["sentinels"]["total_rows"]
    assert check["tool_call_anchor_rows"] + check["no_tool_anchor_rows_with_tools"] <= check["rendered_anchors"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
