"""Cover conversion of cleaned cudaLLM answers and verified repair targets."""

import json
import math
import time
from importlib import import_module

import pytest

from competition.pipeline import run_wave3a as wave
from competition.prompts import build_direct_cuda_prompt, format_kernel_answer

build_sft_mod = import_module("competition.pipeline.build_sft_dataset")


def test_enrich_repair_rows_are_single_turn_direct_prompt_rows(tmp_path):
    candidate = {"ref_code": "ref", "turn1_code": "broken", "turn2_code": "fixed", "repair_prompt": "debug"}
    (row,) = wave.enrich_verified_rows(
        [{"candidate_id": "id", "speedup_iqr": 0.0}], {"id": candidate}, {}, tmp_path / "rows", kind="repair"
    )
    assert row["messages"] == [
        {"role": "user", "content": build_direct_cuda_prompt("ref")},
        {"role": "assistant", "content": format_kernel_answer("fixed")},
    ]
    assert row["turn1_code"] == "broken" and row["speedup_iqr_source"] == "pairs"


def test_convert_cudallm_joins_responses_by_row_id(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_text(json.dumps({"row_id": "cudallm-sft-1", "reference_code": "ref"}))
    code = "class ModelNew: pass"
    n, index = wave.convert_cudallm_for_verifier(source, target, ["wrong", f"reasoning\n```python\n{code}\n```"])
    assert (
        n == 1 and index["cudallm-sft-1"]["candidate_code"] == json.loads(target.read_text())["candidate_code"] == code
    )


def test_approx_speedup_iqr():
    row = {"speedup": 2, "reference_ms": 1, "candidate_ms": 0.5, "reference_iqr_ms": 0.1, "candidate_iqr_ms": 0.05}
    assert wave._approx_speedup_iqr(row) == pytest.approx(2 * math.hypot(0.1, 0.1), abs=1e-6)
    assert wave._approx_speedup_iqr({**row, "candidate_ms": 0}) is None


def test_max_rows_stratifies_by_ops(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    rows = [
        {"ops": group, "row_id": f"{group}-{i}", "reference_code": "ref", "code": "class ModelNew: pass"}
        for group in ("a", "b", "c")
        for i in range(4)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    n, index = wave.convert_cudallm_for_verifier(source, target, max_rows=3)
    assert n == 3 and list(index) == ["a-0", "b-0", "c-0"]


def test_parallel_sharded_h200_verify_runs_single_gate_and_merges_in_shard_order(tmp_path, monkeypatch):
    gate_calls = []
    budget_calls = []
    pytest_calls = []
    launch_calls = []

    monkeypatch.setattr(wave, "stage_to_bucket", lambda *args, **kwargs: "/outputs/in.jsonl")
    monkeypatch.setattr(
        wave, "run_pre_hf_job_gate", lambda **kwargs: gate_calls.append(kwargs) or {"status": "dry_run"}
    )
    monkeypatch.setattr(wave, "_check_hf_budget", lambda *args, **kwargs: budget_calls.append(kwargs) or 60.0)
    monkeypatch.setattr(wave.subprocess, "run", lambda cmd, **kwargs: pytest_calls.append(cmd))

    def fake_launch_hf_job(**kwargs):
        launch_calls.append(kwargs)
        shard_idx = int(kwargs["name"].split("-s")[-1].split("of")[0])
        time.sleep((2 - shard_idx) * 0.015)
        return {"status": "COMPLETED", "running_secs": 10.0 + shard_idx}, "acct/bucket"

    def fake_pull(remote_relpath, local_path, *, bucket, dry_run, required=True):
        if remote_relpath.endswith(".summary.json"):
            return False
        shard_idx = int(remote_relpath.split("verified_shard_")[-1].split("_of_")[0])
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_text(json.dumps({"shard": shard_idx}) + "\n", encoding="utf-8")
        return True

    monkeypatch.setattr(wave, "launch_hf_job", fake_launch_hf_job)
    monkeypatch.setattr(wave, "pull_from_bucket", fake_pull)

    rows, elapsed = wave._run_sharded_h200_verify(
        job_prefix="wave3a-verify-direct",
        local_input=tmp_path / "in.jsonl",
        bucket_input_rel="in.jsonl",
        bucket_output_dir="out",
        local_verified_dir=tmp_path / "shards",
        num_shards=3,
        shard_indices=[0, 1, 2],
        flavor="h200",
        timeout="4h",
        mode="final_4dist",
        timing_mode="hardened",
        dry_run=False,
        parallel_shards=3,
    )
    assert len(gate_calls) == 1
    assert len(budget_calls) == 1 and budget_calls[0]["num_jobs"] == 3
    assert len(pytest_calls) == 1
    assert len(launch_calls) == 3 and all(call["run_gate"] is False for call in launch_calls)
    assert all("--precompile-workers 8 --precompile-batch-size 32" in call["cmd"] for call in launch_calls)
    assert [row["shard"] for row in rows] == [0, 1, 2]
    assert elapsed == pytest.approx(33.0)


def test_build_sft_dataset_main_writes_stats_json(tmp_path, monkeypatch):
    direct = tmp_path / "direct.jsonl"
    anchors = tmp_path / "anchors.jsonl"
    out_dir = tmp_path / "out"
    smpo_out = tmp_path / "smpo.jsonl"
    direct.write_text(
        json.dumps(
            {
                "candidate_id": "c1",
                "task_id": "t1",
                "prompt": "write cuda kernel",
                "code": "class ModelNew:\n    pass",
                "compile_ok": True,
                "correct_4dist": True,
                "speedup_tf32_median": 2.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    anchors.write_text(
        "".join(
            json.dumps({"domain": domain, "prompt": f"q {domain}", "response": "answer"}) + "\n"
            for domain in build_sft_mod.ANCHOR_DOMAINS
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(build_sft_mod, "_load_tokenizer", lambda: None)
    stats = build_sft_mod.main(
        [
            "--direct",
            str(direct),
            "--repair",
            str(tmp_path / "missing_repair.jsonl"),
            "--contrastive",
            str(tmp_path / "missing_contrastive.jsonl"),
            "--cudallm",
            str(tmp_path / "missing_cudallm.jsonl"),
            "--anchors",
            str(anchors),
            "--out-dir",
            str(out_dir),
            "--smpo-out",
            str(smpo_out),
            "--allow-anchor-underfill",
        ]
    )
    stats_file = out_dir / "stats.json"
    assert (out_dir / "train.jsonl").is_file()
    assert stats_file.is_file()
    loaded = json.loads(stats_file.read_text(encoding="utf-8"))
    assert loaded["rows"] == stats["rows"]
    assert loaded["token_mode"] == "estimate(len/3.5)"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
