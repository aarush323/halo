"""Cover conversion of cleaned cudaLLM answers and verified repair targets."""

import json
import math

import pytest

from competition.pipeline import run_wave3a as wave
from competition.prompts import build_direct_cuda_prompt, format_kernel_answer


def test_enrich_repair_rows_are_single_turn_direct_prompt_rows(tmp_path):
    candidate = {"ref_code": "ref", "turn1_code": "broken", "turn2_code": "fixed", "repair_prompt": "debug"}
    row, = wave.enrich_verified_rows([{"candidate_id": "id", "speedup_iqr": 0.0}], {"id": candidate}, {},
                                     tmp_path / "rows", kind="repair")
    assert row["messages"] == [{"role": "user", "content": build_direct_cuda_prompt("ref")},
                               {"role": "assistant", "content": format_kernel_answer("fixed")}]
    assert row["turn1_code"] == "broken" and row["speedup_iqr_source"] == "pairs"


def test_convert_cudallm_joins_responses_by_row_id(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_text(json.dumps({"row_id": "cudallm-sft-1", "reference_code": "ref"}))
    code = "class ModelNew: pass"
    n, index = wave.convert_cudallm_for_verifier(source, target, ["wrong", f"reasoning\n```python\n{code}\n```"])
    assert n == 1 and index["cudallm-sft-1"]["candidate_code"] == json.loads(target.read_text())["candidate_code"] == code


def test_approx_speedup_iqr():
    row = {"speedup": 2, "reference_ms": 1, "candidate_ms": 0.5, "reference_iqr_ms": 0.1, "candidate_iqr_ms": 0.05}
    assert wave._approx_speedup_iqr(row) == pytest.approx(2 * math.hypot(0.1, 0.1), abs=1e-6)
    assert wave._approx_speedup_iqr({**row, "candidate_ms": 0}) is None


def test_max_rows_stratifies_by_ops(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    rows = [{"ops": group, "row_id": f"{group}-{i}", "reference_code": "ref", "code": "class ModelNew: pass"}
            for group in ("a", "b", "c") for i in range(4)]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    n, index = wave.convert_cudallm_for_verifier(source, target, max_rows=3)
    assert n == 3 and list(index) == ["a-0", "b-0", "c-0"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
