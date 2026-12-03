#!/usr/bin/env python
"""Self-distillation of the 4-domain anchors is only trustworthy if every kept Gemma-4
completion is strictly verified against the dataset ground truth, empty completions (a
model that emitted only ``reasoning_content``) never reach the dataset, the expanded pool
stays disjoint from the pinned sentinels, every domain clears the estimated-token floor,
and spend records carry the full ledger schema. These tests pin all of that without any
network access."""

import json
from pathlib import Path

import pytest

from competition.data import general_anchors as ga
from competition.data import self_distill_anchors as sd
from competition.infra.env_utils import append_ledger

ROOT = Path(__file__).resolve().parents[3]
SENTINELS_PATH = ROOT / "data_cache" / "general_sentinels" / "sentinels_4domains.jsonl"


# ---------------------------------------------------------------------------
# completion extraction (empty reasoning_content suppression)


def test_extract_completion_returns_stripped_content():
    message = {"role": "assistant", "content": "  Step 1.\n\n#### 42\n"}
    assert sd.extract_completion(message) == "Step 1.\n\n#### 42"


def test_extract_completion_suppresses_empty_content_with_reasoning():
    message = {"role": "assistant", "content": "", "reasoning_content": "thinking only"}
    assert sd.extract_completion(message) is None


def test_extract_completion_suppresses_whitespace_and_missing_content():
    assert sd.extract_completion({"role": "assistant", "content": "   \n\t"}) is None
    assert sd.extract_completion({"role": "assistant"}) is None
    assert sd.extract_completion({}) is None


def test_extract_completion_never_returns_reasoning_content():
    message = {"role": "assistant", "content": "final", "reasoning_content": "secret chain"}
    result = sd.extract_completion(message)
    assert result == "final"
    assert "secret" not in (result or "")


# ---------------------------------------------------------------------------
# ground-truth extraction and answer verification


def test_extract_math_ground_truth_from_gsm8k_completion():
    original = "Natalia sold 48/2 = 24 clips in May.\n\n#### 72"
    assert sd.extract_math_ground_truth(original) == "72"


def test_extract_math_ground_truth_missing_returns_none():
    assert sd.extract_math_ground_truth("No final marker here.") is None


def test_math_answers_match_normalizes_currency_and_commas():
    assert sd.math_answers_match("$1,200", "1200")
    assert sd.math_answers_match("72.0", "72")
    assert not sd.math_answers_match("73", "72")
    assert not sd.math_answers_match("", "72")


def test_extract_knowledge_ground_truth_uses_last_answer_line():
    original = "The correct answer is A: text.\n\nAnswer: C (mass)"
    assert sd.extract_knowledge_ground_truth(original) == "C"


def test_verify_sdft_completion_math_requires_matching_final_answer():
    assert sd.verify_sdft_completion("math", "Steps...\n\n#### 72", "72")
    assert not sd.verify_sdft_completion("math", "Steps...\n\n#### 73", "72")
    assert not sd.verify_sdft_completion("math", "Steps with no final line.", "72")
    assert not sd.verify_sdft_completion("math", "#### 72", None)


def test_verify_sdft_completion_knowledge_requires_matching_letter():
    assert sd.verify_sdft_completion("knowledge", "Reasoning...\n\nAnswer: D", "d")
    assert not sd.verify_sdft_completion("knowledge", "Reasoning...\n\nAnswer: B", "D")
    assert not sd.verify_sdft_completion("knowledge", "No answer line at all.", "D")


def test_verify_sdft_completion_rejects_unsupported_domain():
    assert not sd.verify_sdft_completion("tool", "anything", "anything")


def test_build_sdft_instruction_carries_anchor_and_format():
    message = sd.build_sdft_instruction("math", "What is 2+2?")
    assert message["role"] == "user"
    assert "What is 2+2?" in message["content"]
    assert "#### <number>" in message["content"]
    knowledge = sd.build_sdft_instruction("knowledge", "Question?")
    assert "Answer: <LETTER>" in knowledge["content"]
    with pytest.raises(ValueError, match="knowledge/math"):
        sd.build_sdft_instruction("tool", "Question?")


# ---------------------------------------------------------------------------
# token estimation and threshold


def _row(domain, content="x" * 350):
    return {
        "messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": content},
        ],
        "tools": None,
        "domain": domain,
        "provenance": {"candidate_id": f"cand-{domain}"},
    }


def test_row_chars_counts_contents_and_tools():
    row = {
        "messages": [
            {"role": "user", "content": "abcd"},
            {"role": "assistant", "content": "efgh"},
        ],
        "tools": json.dumps([{"type": "function"}]),
        "domain": "tool",
    }
    assert sd.row_chars(row) == 8 + len(row["tools"])


def test_per_domain_estimated_tokens_uses_chars_over_3_5():
    tokens = sd.per_domain_estimated_tokens([_row("math", "a" * 350)])
    assert tokens["math"] == pytest.approx(200.0)


def test_assert_token_threshold_raises_under_floor():
    with pytest.raises(RuntimeError, match="estimated tokens"):
        sd.assert_token_threshold([_row("math")], min_tokens=180_000.0)


def test_assert_token_threshold_passes_at_floor():
    rows = [_row("math", "a" * 350) for _ in range(2)]
    tokens = sd.assert_token_threshold(rows, min_tokens=180.0)
    assert tokens["math"] >= 180.0


# ---------------------------------------------------------------------------
# overlap guard


def test_assert_zero_overlap_passes_for_disjoint_prompt():
    sentinels = [
        {
            "sentinel_id": "sentinel_math_0000",
            "messages": [{"role": "user", "content": "Completely unrelated sentinel prompt text."}],
            "reference": {"raw_question": "Completely unrelated sentinel prompt text."},
        }
    ]
    report = sd.assert_zero_overlap([_row("math", "A disjoint anchor question body here.")], sentinels)
    assert report["exact_hash_or_text_overlaps"] == 0
    assert report["jaccard_overlaps_ge_threshold"] == 0


def test_assert_zero_overlap_raises_on_exact_duplicate():
    sentinels = [
        {
            "sentinel_id": "sentinel_math_0000",
            "messages": [{"role": "user", "content": "identical prompt"}],
            "reference": {"raw_question": "identical prompt"},
        }
    ]
    with pytest.raises(RuntimeError, match="overlap"):
        sd.assert_zero_overlap([_row("math", "identical prompt")], sentinels)


@pytest.mark.skipif(not SENTINELS_PATH.is_file(), reason="pinned sentinels not downloaded")
def test_real_sentinels_file_loads_and_is_wellformed():
    sentinels = sd.load_sentinels(SENTINELS_PATH)
    assert sentinels, "sentinel file is empty"
    assert all("sentinel_id" in s and "messages" in s for s in sentinels)


# ---------------------------------------------------------------------------
# assembly


def _raw_row(domain, candidate_id, assistant):
    return {
        "messages": [
            {"role": "user", "content": f"question {candidate_id}"},
            {"role": "assistant", "content": assistant},
        ],
        "tools": None,
        "domain": domain,
        "provenance": ga._make_anchor_row(
            domain=domain,
            candidate_id=candidate_id,
            source_dataset="openai/gsm8k:main@train",
            source_revision="0" * 40,
            source_license="MIT",
            split="train",
            messages=[
                {"role": "user", "content": f"question {candidate_id}"},
                {"role": "assistant", "content": assistant},
            ],
        )["provenance"],
    }


def test_assemble_sdft_keeps_verified_and_falls_back_to_original():
    rows = [
        _raw_row("math", "anchor_math_gsm8k_0000", "steps\n\n#### 5"),
        _raw_row("math", "anchor_math_gsm8k_0001", "steps\n\n#### 7"),
        _raw_row("if", "anchor_if_nemotron_0000", "ok"),
    ]
    cache = {
        "anchor_math_gsm8k_0000": {
            "candidate_id": "anchor_math_gsm8k_0000",
            "domain": "math",
            "status": "verified",
            "text": "gemma steps\n\n#### 5",
        },
        "anchor_math_gsm8k_0001": {
            "candidate_id": "anchor_math_gsm8k_0001",
            "domain": "math",
            "status": "wrong_answer",
            "text": "gemma steps\n\n#### 6",
        },
    }
    out_rows, keep_counts = sd.assemble_sdft(rows, cache, if_rows=1)
    assert keep_counts["sdft_kept"] == {"math": 1}
    assert keep_counts["original_kept"] == {"math": 1, "if": 1}
    verified = next(r for r in out_rows if r["provenance"]["candidate_id"] == "sdft_anchor_math_gsm8k_0000")
    assert verified["messages"][1]["content"] == "gemma steps\n\n#### 5"
    assert verified["provenance"]["teacher_service"] == "openrouter"
    assert verified["provenance"]["teacher_model"] == sd.GEMMA4_SDFT_MODEL
    assert verified["provenance"]["verifier_version"] == sd.SDFT_VERIFIER_VERSION
    fallback = next(r for r in out_rows if r["provenance"]["candidate_id"] == "sdft_anchor_math_gsm8k_0001")
    assert fallback["messages"][1]["content"] == "steps\n\n#### 7"
    assert fallback["provenance"]["teacher_service"] is None
    assert all(r["provenance"]["candidate_id"].startswith("sdft_") for r in out_rows)


def test_assemble_sdft_caps_if_rows():
    rows = [_raw_row("if", f"anchor_if_nemotron_{i:04d}", "ok") for i in range(5)]
    out_rows, keep_counts = sd.assemble_sdft(rows, {}, if_rows=2)
    assert len(out_rows) == 2
    assert keep_counts["original_kept"]["if"] == 2


def test_assemble_sdft_preserves_tool_schema_intact():
    tools = json.dumps([{"type": "function", "function": {"name": "get_current_weather"}}])
    row = {
        "messages": [
            {"role": "user", "content": "weather in tokyo?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "get_current_weather", "arguments": '{"city": "Tokyo"}'},
                    }
                ],
            },
        ],
        "tools": tools,
        "domain": "tool",
        "provenance": ga._make_anchor_row(
            domain="tool",
            candidate_id="anchor_tool_glaive_call_0000",
            source_dataset="glaiveai/glaive-function-calling-v2@train",
            source_revision="0" * 40,
            source_license="Apache-2.0",
            split="train",
            messages=[{"role": "user", "content": "weather in tokyo?"}],
            tools=[{"type": "function", "function": {"name": "get_current_weather"}}],
        )["provenance"],
    }
    out_rows, _ = sd.assemble_sdft([row], {}, if_rows=0)
    assert out_rows[0]["tools"] == tools
    assert out_rows[0]["messages"][1]["tool_calls"][0]["function"]["name"] == "get_current_weather"
    assert out_rows[0]["provenance"]["teacher_service"] is None


# ---------------------------------------------------------------------------
# ledger schema


def test_build_ledger_entry_has_required_fields():
    entry = sd.build_ledger_entry(
        usd_est=0.5,
        stage=sd.SDFT_STAGE,
        commit="0" * 40,
        metrics={"api_calls": 3},
    )
    assert entry["provider"] == "openrouter"
    assert entry["account"] == "primary"
    assert entry["usd_est"] == 0.5
    assert entry["split"] == "train"
    missing = {"provider", "account", "usd_est", "stage", "commit", "split", "metrics"} - entry.keys()
    assert not missing


def test_append_ledger_rejects_entries_with_missing_fields(tmp_path):
    with pytest.raises(ValueError, match="Missing ledger fields"):
        append_ledger({"provider": "openrouter"})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
