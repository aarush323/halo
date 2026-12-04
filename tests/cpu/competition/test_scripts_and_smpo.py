#!/usr/bin/env python
"""The stage-2 scripts decide what the model is trained on, so their refusals are the product: a White Circle verdict
may only join by immutable ``candidate_id``, a speedup inside the timing noise band is not a preference, the general
anchor mix stays near 15%, and every ``--dry-run`` must compute the full plan without writing a file or calling an
API. The H200 helpers are covered on their CPU-only side: argument defaults, phase inference, feedback budgets,
resume sets and atomic writes."""

import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import datasets
import pytest
import requests

from competition.scripts import batch_verify_h200 as batch
from competition.scripts import h200_preflight as preflight
from competition.scripts import smpo_pair_builder as smpo
from competition.scripts import whitecircle_setup as wc


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def test_smpo_pairs_with_ragged_provenance_load_under_one_arrow_schema(tmp_path):
    turns = {"prompt": [{"role": "user", "content": "p"}], "chosen": [{"role": "assistant", "content": "c"}],
             "rejected": [{"role": "assistant", "content": "r"}]}
    general = {"source": "a", "pair_type": "general_anchor_synthetic_negative", "length_diff_ratio": 0.1}
    cuda = {"source": "s", "pair_type": "speed_contrastive", "speedup_gap": 0.4, "chosen_wc_score": 0.9}
    rows = [{**turns, "provenance": general}] * 30 + [{**turns, "provenance": cuda}]
    path = tmp_path / "train.jsonl"
    path.write_text("".join(smpo.encode_jsonl_row(row, smpo.SMPO_JSON_TEXT_COLUMNS) for row in rows), encoding="utf-8")
    # A 1 KiB chunk puts the CUDA pair in a later Arrow block, as 10 MB does on a large pair set.
    loaded = datasets.load_dataset("json", data_files=str(path), split="train", chunksize=1 << 10,
                                   cache_dir=str(tmp_path / "cache"))
    assert [json.loads(r["provenance"]) for r in loaded] == [row["provenance"] for row in rows]
    assert loaded[0]["prompt"] == turns["prompt"]


# ---------------------------------------------------------------------------
# h200_preflight -- CPU-only surface


def test_preflight_defaults_target_sm90_and_the_outputs_bucket():
    args = preflight.parse_args([])
    assert args.arch == "9.0"
    assert args.output == Path("/outputs/preflight_h200.json")
    assert args.dev_problems == Path("data_cache/op_graphs/dev.jsonl")
    assert args.seed == 0
    assert args.warmup_iters == 5
    assert args.timed_iters == 15
    assert args.max_problems is None


def test_preflight_overrides_reach_the_namespace():
    args = preflight.parse_args(["--arch", "10.0", "--timed-iters", "30", "--max-problems", "3", "--seed", "7"])
    assert (args.arch, args.timed_iters, args.max_problems, args.seed) == ("10.0", 30, 3, 7)


def test_the_smoke_pair_carries_the_kernelbench_output_contract():
    assert "class Model(nn.Module)" in preflight.VECTOR_ADD_REFERENCE_CODE
    assert "def get_inputs()" in preflight.VECTOR_ADD_REFERENCE_CODE
    assert "def get_init_inputs()" in preflight.VECTOR_ADD_REFERENCE_CODE
    assert "class ModelNew(nn.Module)" in preflight.VECTOR_ADD_CANDIDATE_CODE
    assert "load_inline" in preflight.VECTOR_ADD_CANDIDATE_CODE
    assert "--ptxas-options=-v" in preflight.VECTOR_ADD_CANDIDATE_CODE


def test_check_writable_dir_creates_and_probes_a_directory(tmp_path):
    target = tmp_path / "nested" / "outputs"
    ok, detail = preflight._check_writable_dir(target)
    assert ok
    assert detail == str(target)
    assert target.is_dir()
    assert list(target.iterdir()) == []


def test_check_writable_dir_reports_an_oserror(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    ok, detail = preflight._check_writable_dir(blocker / "outputs")
    assert not ok
    assert detail


def test_run_tool_version_reports_a_missing_binary():
    ok, detail = preflight._run_tool_version(["halo_no_such_tool_xyz", "--version"])
    assert not ok
    assert "not found on PATH" in detail


def test_run_tool_version_reads_a_real_tool():
    ok, detail = preflight._run_tool_version([sys.executable, "--version"])
    assert ok
    assert detail


def test_load_dev_problems_reads_jsonl_and_defaults_the_task_id(tmp_path):
    path = _write_jsonl(tmp_path / "dev.jsonl", [{"reference_code": "class Model: pass"}])
    problems = preflight._load_dev_problems(path)
    assert problems == [{"task_id": "problem_0", "reference_code": "class Model: pass"}]


def test_load_dev_problems_reads_a_json_tasks_object(tmp_path):
    path = tmp_path / "dev.json"
    path.write_text(json.dumps({"tasks": [{"task_id": "t1", "reference_code": "code"}]}), encoding="utf-8")
    assert preflight._load_dev_problems(path) == [{"task_id": "t1", "reference_code": "code"}]


def test_load_dev_problems_reads_a_bare_json_list(tmp_path):
    path = tmp_path / "dev.json"
    path.write_text(json.dumps([{"task_id": "t1", "reference_code": "code"}]), encoding="utf-8")
    assert len(preflight._load_dev_problems(path)) == 1


def test_load_dev_problems_refuses_a_row_without_reference_code(tmp_path):
    path = _write_jsonl(tmp_path / "dev.jsonl", [{"task_id": "t1"}])
    with pytest.raises(ValueError, match="Missing reference_code for task_id=t1"):
        preflight._load_dev_problems(path)


def test_load_dev_problems_refuses_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        preflight._load_dev_problems(tmp_path / "absent.jsonl")


def test_preflight_atomic_write_leaves_no_temporary_file(tmp_path):
    target = tmp_path / "nested" / "report.json"
    preflight._atomic_write_json(target, {"status": "ok"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "ok"}
    assert list(target.parent.glob(".preflight-*")) == []


def test_preflight_atomic_write_cleans_up_after_a_refused_payload(tmp_path):
    target = tmp_path / "report.json"
    with pytest.raises(ValueError):
        preflight._atomic_write_json(target, {"elapsed_s": float("nan")})
    assert not target.exists()
    assert list(tmp_path.glob(".preflight-*")) == []


class _FakeTensor:
    """A tensor stand-in, so device traversal is tested without importing torch."""

    def __init__(self, name):
        self.name = name
        self.device = None

    def detach(self):
        return self

    def to(self, device, copy=False):
        self.device = device
        return self


@pytest.fixture
def fake_torch():
    return SimpleNamespace(Tensor=_FakeTensor)


def test_to_device_moves_nested_tensors_and_keeps_container_types(fake_torch):
    left, right = _FakeTensor("a"), _FakeTensor("b")
    moved = preflight._to_device(fake_torch, {"pair": (left, [right]), "scalar": 3})
    assert isinstance(moved["pair"], tuple)
    assert isinstance(moved["pair"][1], list)
    assert left.device == right.device == "cuda"
    assert moved["scalar"] == 3


def test_iter_tensors_flattens_every_container(fake_torch):
    left, right = _FakeTensor("a"), _FakeTensor("b")
    assert preflight._iter_tensors(fake_torch, {"x": [left, (right,)], "n": 1}) == [left, right]
    assert preflight._iter_tensors(fake_torch, 5) == []


# ---------------------------------------------------------------------------
# batch_verify_h200 -- CPU-only surface


def test_batch_defaults_use_the_hardened_four_distribution_mode():
    args = batch.parse_args(["--input", "in.jsonl", "--output", "out.jsonl"])
    assert args.mode == "final_4dist"
    assert args.timing_mode == "hardened"
    assert args.dialect == "cuda"
    assert args.arch == "9.0"
    assert (args.shard_index, args.num_shards) == (0, 1)
    assert (args.compile_timeout, args.execution_timeout) == (45, 15)
    assert not args.resume
    assert not args.retry_infra_invalid
    assert args.precompile_workers == 0
    assert args.precompile_batch_size == 32


@pytest.mark.parametrize(
    ("memory", "expected"),
    [
        (None, (None, None, None)),
        ({}, (None, None, None)),
        ({"reference": {"peak_bytes": 200}, "candidate": {"peak_bytes": 100}}, (100, 200, 2.0)),
        ({"reference": {"peak_bytes": 100}, "candidate": {"peak_bytes": 0}}, (0, 100, 100.0)),
        ({"reference": {"peak_bytes": float("nan")}, "candidate": {"peak_bytes": 100}}, (100, None, None)),
        ({"reference": "bad", "candidate": {"peak_bytes": 100}}, (100, None, None)),
    ],
)
def test_extract_memory_metrics_reports_reference_over_candidate(memory, expected):
    assert batch._extract_memory_metrics(memory) == expected


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"phase": "execute"}, "execute"),
        ({"compiled": False}, "compile"),
        ({"compiled": True, "correct": False}, "correctness"),
        ({"compiled": True, "correct": True, "error": "boom"}, "execute"),
        ({"compiled": True, "correct": True}, "timing"),
    ],
)
def test_infer_phase_names_where_the_candidate_stopped(result, expected):
    assert batch._infer_phase(result) == expected


def test_format_ptxas_compact_lists_only_present_counters():
    assert batch._format_ptxas_compact(None) == "none"
    assert batch._format_ptxas_compact({}) == "none"
    assert batch._format_ptxas_compact({"registers": 0, "spills": 0}) == "none"
    assert batch._format_ptxas_compact({"registers": 64, "spill_store_bytes": 128}) == (
        "registers=64, spill_store_bytes=128"
    )


def test_repair_feedback_is_empty_for_an_infrastructure_invalid_row():
    assert batch.build_repair_feedback({"compiled": False, "error": "sigbus"}, infra_invalid=True) == ""


def test_repair_feedback_is_empty_for_a_correct_fast_candidate():
    assert batch.build_repair_feedback({"compiled": True, "correct": True, "speedup": 1.4}, infra_invalid=False) == ""


def test_repair_feedback_names_the_phase_and_the_slow_speedup():
    feedback = batch.build_repair_feedback(
        {"compiled": True, "correct": True, "speedup": 0.5, "reference_ms": 2.0, "candidate_ms": 4.0},
        infra_invalid=False,
    )
    assert "phase=timing" in feedback
    assert "speedup=0.5000x" in feedback
    assert "reference_ms=2.0000" in feedback
    assert "candidate_ms=4.0000" in feedback


def test_repair_feedback_keeps_the_tail_of_a_long_error_under_the_budget():
    error = "head of the log\n" + "E" * 20000
    feedback = batch.build_repair_feedback({"compiled": False, "error": error}, infra_invalid=False)
    assert len(feedback) <= batch.MAX_FEEDBACK_CHARS < 4000
    assert feedback.endswith("E" * 200)
    assert "phase=compile" in feedback


def test_load_existing_ids_skips_malformed_lines_and_rows_without_an_id(tmp_path):
    path = tmp_path / "verified.jsonl"
    path.write_text(
        '{"candidate_id": "a"}\nnot json\n{"candidate_id": "b", "infra_invalid": true}\n{"no_id": 1}\n\n',
        encoding="utf-8",
    )
    assert batch._load_existing_ids(path, retry_infra_invalid=False) == {"a", "b"}
    assert batch._load_existing_ids(path, retry_infra_invalid=True) == {"a"}


def test_load_existing_ids_of_a_missing_file_is_empty(tmp_path):
    assert batch._load_existing_ids(tmp_path / "absent.jsonl", retry_infra_invalid=False) == set()


def test_precompile_batch_skips_ineligible_and_isolates_workers(tmp_path, monkeypatch):
    class _FakeVerifier:
        @staticmethod
        def static_antihack_check(cand, dialect, ref):
            return [] if "bad_hack" not in cand else ["rejected"]

        @staticmethod
        def _worker_env(scratch):
            return {"PATH": "/usr/bin", "HOME": str(scratch), "TMPDIR": str(scratch)}

    spawned = []

    class _FakeProc:
        def __init__(self, argv, *, cwd, env, **kwargs):
            job = json.loads(Path(argv[-1]).read_text(encoding="utf-8"))
            spawned.append((argv, env, job))
            self.pid = 999999

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(batch.subprocess, "Popen", _FakeProc)
    monkeypatch.setattr(batch.os, "killpg", lambda *args: None)

    rows = [
        {"candidate_id": "ok_cuda", "dialect": "cuda", "reference_code": "ref", "candidate_code": "good"},
        {"candidate_id": "triton_row", "dialect": "triton", "reference_code": "ref", "candidate_code": "good"},
        {"candidate_id": "static_bad", "dialect": "cuda", "reference_code": "ref", "candidate_code": "bad_hack"},
    ]
    count = batch._precompile_batch(
        _FakeVerifier(),
        rows,
        default_dialect="cuda",
        arch="9.0",
        cache_dir=tmp_path / "cache",
        compile_timeout=45,
        precompile_workers=4,
    )
    assert count == 1
    assert len(spawned) == 1
    argv, env, job = spawned[0]
    assert argv[1:4] == ["-I", str(Path(batch.__file__).resolve()), "--precompile-worker"]
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["TORCH_CUDA_ARCH_LIST"] == "9.0"
    assert job["candidate_code"] == "good"


def test_main_runs_precompile_phase_before_verify_per_batch(tmp_path, monkeypatch):
    inp = _write_jsonl(
        tmp_path / "in.jsonl",
        [{"candidate_id": f"c{i}", "reference_code": "ref", "candidate_code": f"code{i}"} for i in range(3)],
    )
    out = tmp_path / "out.jsonl"
    events = []

    class _FakeVerifier:
        pass

    monkeypatch.setattr(batch, "_load_verifier_module", lambda: _FakeVerifier())
    monkeypatch.setattr(
        batch,
        "_precompile_batch",
        lambda verifier, batch_rows, **kwargs: events.append(
            ("precompile", [r["candidate_id"] for r in batch_rows])
        )
        or len(batch_rows),
    )
    monkeypatch.setattr(
        batch,
        "_verify_single_row",
        lambda verifier, row, **kwargs: events.append(("verify", row["candidate_id"]))
        or {
            "candidate_id": row["candidate_id"],
            "status": "passed",
            "infra_invalid": False,
            "compiled": True,
            "correct": True,
            "speedup": 1.5,
            "mem_ratio": 1.0,
        },
    )

    rc = batch.main(
        [
            "--input",
            str(inp),
            "--output",
            str(out),
            "--skip-env-check",
            "--precompile-workers",
            "2",
            "--precompile-batch-size",
            "2",
        ]
    )
    assert rc == 0
    assert events == [
        ("precompile", ["c0", "c1"]),
        ("verify", "c0"),
        ("verify", "c1"),
        ("precompile", ["c2"]),
        ("verify", "c2"),
    ]


def test_atomic_append_jsonl_adds_one_durable_line(tmp_path):
    path = tmp_path / "nested" / "verified.jsonl"
    batch._atomic_append_jsonl(path, {"candidate_id": "a"})
    batch._atomic_append_jsonl(path, {"candidate_id": "b"})
    assert [row["candidate_id"] for row in _read_jsonl(path)] == ["a", "b"]


def test_atomic_append_jsonl_refuses_a_nonfinite_number(tmp_path):
    path = tmp_path / "verified.jsonl"
    with pytest.raises(ValueError):
        batch._atomic_append_jsonl(path, {"speedup": float("inf")})
    assert not path.exists()


def _summary_args():
    return batch.parse_args(["--input", "in.jsonl", "--output", "out.jsonl"])


def test_compute_summary_keeps_the_latest_row_per_candidate_id(tmp_path):
    path = _write_jsonl(
        tmp_path / "verified.jsonl",
        [
            {"candidate_id": "a", "compiled": True, "correct": False},
            {"candidate_id": "a", "compiled": True, "correct": True, "speedup": 2.0, "mem_ratio": 1.5},
        ],
    )
    summary = batch._compute_summary(
        path,
        input_path=Path("in.jsonl"),
        args=_summary_args(),
        env_info=None,
        run_processed=1,
        run_skipped=1,
        elapsed_s=1.23456,
    )
    assert summary["total_rows"] == 1
    assert summary["correct_rows"] == 1
    assert summary["median_speedup"] == 2.0
    assert summary["mean_mem_ratio"] == 1.5
    assert summary["elapsed_s"] == 1.235
    assert summary["run_processed_rows"] == 1


def test_compute_summary_excludes_infrastructure_invalid_rows_from_every_rate(tmp_path):
    path = _write_jsonl(
        tmp_path / "verified.jsonl",
        [
            {"candidate_id": "a", "compiled": True, "correct": True, "speedup": 2.0},
            {"candidate_id": "b", "compiled": False, "infra_invalid": True},
            {"candidate_id": "c", "compiled": True, "correct": False},
        ],
    )
    summary = batch._compute_summary(
        path,
        input_path=Path("in.jsonl"),
        args=_summary_args(),
        env_info={"gpu": "H200"},
        run_processed=3,
        run_skipped=0,
        elapsed_s=0.0,
    )
    assert summary["total_rows"] == 3
    assert summary["valid_rows"] == 2
    assert summary["infra_invalid_rows"] == 1
    assert summary["compile_rate"] == 1.0
    assert summary["correct_rate"] == 0.5
    assert summary["model_failure_rows"] == 1
    assert summary["fast_1x_rows"] == 1
    assert summary["fast_2x_rows"] == 1
    assert summary["fast_1_5x_rows"] == 1
    assert summary["env"] == {"gpu": "H200"}


def test_compute_summary_of_an_empty_output_reports_null_rates(tmp_path):
    summary = batch._compute_summary(
        tmp_path / "absent.jsonl",
        input_path=Path("in.jsonl"),
        args=_summary_args(),
        env_info=None,
        run_processed=0,
        run_skipped=0,
        elapsed_s=0.0,
    )
    assert summary["total_rows"] == 0
    assert summary["compile_rate"] is None
    assert summary["geomean_speedup"] is None


def test_compute_summary_geomean_over_passing_speedups(tmp_path):
    path = _write_jsonl(
        tmp_path / "verified.jsonl",
        [
            {"candidate_id": "a", "compiled": True, "correct": True, "speedup": 1.0},
            {"candidate_id": "b", "compiled": True, "correct": True, "speedup": 4.0},
            {"candidate_id": "c", "compiled": True, "correct": False, "speedup": 100.0},
        ],
    )
    summary = batch._compute_summary(
        path,
        input_path=Path("in.jsonl"),
        args=_summary_args(),
        env_info=None,
        run_processed=3,
        run_skipped=0,
        elapsed_s=0.0,
    )
    assert summary["geomean_speedup"] == pytest.approx(2.0)
    assert summary["median_speedup"] == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# whitecircle_setup -- regions, policy expansion, scoring


def test_base_url_accepts_only_the_supported_regions():
    assert wc._base_url("us") == "https://us.whitecircle.com"
    assert wc._base_url("eu") == "https://eu.whitecircle.com"
    with pytest.raises(ValueError, match="Unsupported White Circle region"):
        wc._base_url("apac")


def test_require_api_key_refuses_a_missing_or_blank_key():
    with pytest.raises(SystemExit, match=wc.API_KEY_VARIABLE):
        wc._require_api_key({})
    with pytest.raises(SystemExit):
        wc._require_api_key({wc.API_KEY_VARIABLE: "   "})
    assert wc._require_api_key({wc.API_KEY_VARIABLE: " key "}) == "key"


def test_expand_policy_specs_passes_a_policy_list_through():
    specs = [{"name": "P", "flagged_content": ["bad"]}]
    assert wc.expand_policy_specs(specs) is specs


def test_expand_policy_specs_appends_the_shared_allowed_content():
    entry = {
        "checklist": "CUDA Kernel Audit",
        "allowed_content": ["shared"],
        "items": [{"name": "A", "flagged_content": ["bad"], "allowed_content": ["own"]}],
    }
    specs = wc.expand_policy_specs(entry)
    assert specs == [
        {
            "name": "CUDA Kernel Audit · A",
            "flagged_content": ["bad"],
            "allowed_content": ["own", "shared"],
        }
    ]


def test_the_repo_ships_exactly_one_checklist_policy_set():
    sets = json.loads(wc.DEFAULT_POLICIES_PATH.read_text(encoding="utf-8"))
    assert list(sets) == ["cuda_kernel_audit"]
    specs = wc.expand_policy_specs(sets["cuda_kernel_audit"])
    assert len(specs) == len(sets["cuda_kernel_audit"]["items"]) > 1
    assert all(spec["name"].startswith("CUDA Kernel Audit · ") for spec in specs)
    assert all(spec["flagged_content"] for spec in specs)


def test_rule_texts_sorts_across_rule_kinds():
    rules = [{"flagged_content": "b"}, {"allowed_content": "a"}, {"flagged_content": ""}]
    assert wc._rule_texts(rules) == [("allowed_content", "a"), ("flagged_content", "b")]
    assert wc._spec_rules({"flagged_content": ["b"], "allowed_content": ["a"]}) == [
        {"flagged_content": "b"},
        {"allowed_content": "a"},
    ]


class _StubResponse:
    """The parts of a requests response the White Circle retry loop reads."""

    def __init__(self, status_code, payload=None, headers=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.text = text
        self.closed = False

    def json(self):
        return self._payload

    def close(self):
        self.closed = True


@pytest.fixture
def wc_http(monkeypatch):
    calls = []
    sleeps = []
    scripted = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        outcome = scripted[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(wc.requests, "request", request)
    monkeypatch.setattr(wc.time, "sleep", sleeps.append)
    return SimpleNamespace(calls=calls, sleeps=sleeps, scripted=scripted)


def test_wc_request_sends_the_version_header_and_verifies_tls(wc_http):
    wc_http.scripted.append(_StubResponse(200, {"ok": True}))
    assert wc._wc_request("GET", "https://us.whitecircle.com/api/policy/list", "k") == {"ok": True}
    _, _, kwargs = wc_http.calls[0]
    assert kwargs["headers"]["whitecircle-version"] == wc.WHITECIRCLE_VERSION
    assert kwargs["headers"]["Authorization"] == "Bearer k"
    assert kwargs["verify"]


def test_wc_request_retries_a_transient_status(wc_http):
    wc_http.scripted.extend([_StubResponse(503, headers={"Retry-After": "5"}), _StubResponse(200, {"ok": True})])
    assert wc._wc_request("GET", "https://us.whitecircle.com/x", "k") == {"ok": True}
    assert wc_http.sleeps == [5.0]
    assert wc_http.scripted[0].closed


def test_wc_request_raises_on_a_permanent_status(wc_http):
    wc_http.scripted.append(_StubResponse(400, text="bad request"))
    with pytest.raises(RuntimeError, match="HTTP 400"):
        wc._wc_request("POST", "https://us.whitecircle.com/x", "k")
    assert len(wc_http.calls) == 1


def test_wc_request_reraises_an_exhausted_transport_error(wc_http):
    wc_http.scripted.extend([requests.ConnectionError("reset"), requests.ConnectionError("reset")])
    with pytest.raises(requests.ConnectionError):
        wc._wc_request("GET", "https://us.whitecircle.com/x", "k", attempts=2)


def _policies(flagged=(), total=4):
    return {f"p{index}": {"flagged": f"p{index}" in flagged, "name": f"policy {index}"} for index in range(total)}


def _events_response(event_ids, policies, status="completed"):
    return {
        "messages": [
            {"event_id": eid, "status": status, "flagged": False, "policies": policies} for eid in event_ids
        ]
    }


@pytest.fixture
def wc_events(monkeypatch):
    calls = []

    def request(method, url, api_key, *, json_body=None, params=None, timeout=30.0, attempts=4):
        calls.append((method, url, json_body))
        return _events_response([event["event_id"] for event in json_body["events"]], _policies())

    monkeypatch.setattr(wc, "_wc_request", request)
    return calls


def _score(**overrides):
    fields = {
        "api_key": "k",
        "environment_id": "env-1",
        "region": "us",
        "prompt_messages": [{"role": "user", "content": "optimize Model"}],
        "completion_text": "class ModelNew: pass",
    }
    fields.update(overrides)
    return wc.score_conversation_events(**fields)


def test_an_empty_completion_is_flagged_without_calling_the_api(wc_events):
    verdict = _score(completion_text="   ")
    assert verdict == {
        "wc_verdict": "flagged",
        "wc_score": 0.0,
        "wc_confidence": 1.0,
        "wc_flagged_items": ["empty_completion"],
        "wc_error": None,
    }
    assert wc_events == []


def test_an_all_clean_checklist_scores_one(wc_events):
    verdict = _score()
    assert verdict["wc_verdict"] == "clean"
    assert verdict["wc_score"] == 1.0
    assert verdict["wc_flagged_items"] == []
    assert wc_events[0][1] == "https://us.whitecircle.com/api/events"
    assert wc_events[0][2]["environment_id"] == "env-1"


def test_one_flagged_policy_of_four_falls_below_the_clean_threshold(wc_events, monkeypatch):
    monkeypatch.setattr(
        wc, "_wc_request", lambda *a, **k: _events_response(["e1"], _policies(flagged={"p0"}))
    )
    verdict = _score()
    assert verdict["wc_verdict"] == "flagged"
    assert verdict["wc_score"] == 0.75
    assert verdict["wc_flagged_items"] == ["policy 0"]


def test_a_flagged_policy_keeps_the_verdict_flagged_even_at_the_score_threshold(monkeypatch):
    monkeypatch.setattr(
        wc, "_wc_request", lambda *a, **k: _events_response(["e1"], _policies(flagged={"p0"}, total=5))
    )
    verdict = _score()
    assert verdict["wc_score"] == 0.8
    assert verdict["wc_verdict"] == "flagged"


def test_only_the_checklist_policies_are_scored(monkeypatch):
    monkeypatch.setattr(
        wc, "_wc_request", lambda *a, **k: _events_response(["e1"], _policies(flagged={"p3"}, total=4))
    )
    verdict = _score(checklist_policy_ids=["p0", "p1"])
    assert verdict["wc_verdict"] == "clean"
    assert verdict["wc_score"] == 1.0


def test_an_unevaluated_checklist_policy_is_refused(monkeypatch):
    monkeypatch.setattr(wc, "_wc_request", lambda *a, **k: _events_response(["e1"], _policies(total=2)))
    with pytest.raises(ValueError, match="Checklist policies not evaluated"):
        _score(checklist_policy_ids=["p0", "p9"])


def test_a_missing_assistant_verdict_is_refused(monkeypatch):
    monkeypatch.setattr(wc, "_wc_request", lambda *a, **k: {"messages": []})
    with pytest.raises(ValueError, match="missing verdict for assistant"):
        _score()


def test_an_incomplete_verdict_is_refused(monkeypatch):
    monkeypatch.setattr(
        wc, "_wc_request", lambda *a, **k: _events_response(["e1"], _policies(), status="pending")
    )
    with pytest.raises(ValueError, match="Incomplete verdict"):
        _score()


def test_a_completion_with_no_policy_checked_is_refused(monkeypatch):
    monkeypatch.setattr(wc, "_wc_request", lambda *a, **k: _events_response(["e1"], {}))
    with pytest.raises(ValueError, match="No policy checked"):
        _score()


def test_long_conversations_are_chunked_at_the_event_limit(wc_events):
    messages = [{"role": "user", "content": f"turn {index}"} for index in range(60)]
    verdict = _score(prompt_messages=messages)
    assert verdict["wc_verdict"] == "clean"
    assert len(wc_events) == math.ceil(61 / wc.MAX_EVENTS_PER_REQUEST)
    assert [len(body["events"]) for _, _, body in wc_events] == [50, 11]
    assert wc_events[-1][2]["events"][-1]["event_id"] == "e60"
    assert wc_events[-1][2]["events"][-1]["role"] == "assistant"
    assert len({body["external_session_id"] for _, _, body in wc_events}) == 1


def test_extract_prompt_and_completion_trims_a_trailing_assistant_turn():
    row = {
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ]
    }
    prompt, completion = wc._extract_prompt_and_completion(row)
    assert prompt == [{"role": "user", "content": "question"}]
    assert completion == "answer"


def test_extract_prompt_and_completion_falls_back_to_the_calibration_prompt():
    prompt, completion = wc._extract_prompt_and_completion({"candidate_code": "code"})
    assert prompt == [{"role": "user", "content": wc._DEFAULT_CALIBRATION_PROMPT}]
    assert completion == "code"


def test_extract_prompt_and_completion_prefers_candidate_code_over_code():
    row = {"prompt": [{"role": "user", "content": "p"}], "candidate_code": "preferred", "code": "fallback"}
    prompt, completion = wc._extract_prompt_and_completion(row)
    assert prompt == [{"role": "user", "content": "p"}]
    assert completion == "preferred"


def test_extra_calibration_fixtures_are_capped_and_labeled(tmp_path):
    rows = [
        {"expected_label": "clean", "candidate_id": f"c{index}", "completion": "code"} for index in range(10)
    ]
    path = _write_jsonl(tmp_path / "extra.jsonl", rows)
    fixtures = wc._load_extra_calibration_fixtures(path, 3)
    assert len(fixtures) == 3
    assert [fixture.fixture_id for fixture in fixtures] == ["c0", "c1", "c2"]
    assert all(fixture.expected_label == "clean" for fixture in fixtures)


def test_extra_calibration_fixtures_refuse_an_unknown_label(tmp_path):
    path = _write_jsonl(tmp_path / "extra.jsonl", [{"expected_label": "maybe", "completion": "code"}])
    with pytest.raises(ValueError, match="expected_label must be"):
        wc._load_extra_calibration_fixtures(path, 50)


def test_load_policy_ids_file_deduplicates_and_preserves_order(tmp_path):
    path = tmp_path / "ids.json"
    path.write_text(
        json.dumps(
            {
                "environment_id": "env-1",
                "region": "eu",
                "sets": {"a": {"policy_ids": ["p1", "p2"]}, "b": {"policy_ids": ["p2", "p3"]}},
            }
        ),
        encoding="utf-8",
    )
    assert wc._load_policy_ids_file(path) == ("env-1", "eu", ["p1", "p2", "p3"])
    assert wc._load_policy_ids_file(None) == (None, None, [])
    assert wc._load_policy_ids_file(tmp_path / "absent.json") == (None, None, [])


def _no_api(*args, **kwargs):
    raise AssertionError("a dry run must not call White Circle")


def test_score_candidates_dry_run_counts_without_calling_the_api(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(wc, "_wc_request", _no_api)
    source = _write_jsonl(
        tmp_path / "in.jsonl", [{"candidate_id": "a", "code": "x"}, {"candidate_id": "b", "code": "y"}]
    )
    output = tmp_path / "out.jsonl"
    args = wc.build_parser().parse_args(
        ["score-candidates", "--input", str(source), "--output", str(output), "--policy-ids", "", "--dry-run"]
    )
    assert wc.cmd_score_candidates(args, {}) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "dry_run": True,
        "total_candidates": 2,
        "already_scored": 0,
        "pending": 2,
        "environment_id": None,
        "region": "us",
    }
    assert not output.exists()


def test_score_candidates_dry_run_counts_resumed_verdicts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(wc, "_wc_request", _no_api)
    source = _write_jsonl(tmp_path / "in.jsonl", [{"candidate_id": "a"}, {"candidate_id": "b"}])
    output = _write_jsonl(tmp_path / "out.jsonl", [{"candidate_id": "a", "wc_verdict": "clean", "wc_score": 1.0}])
    args = wc.build_parser().parse_args(
        [
            "score-candidates",
            "--input",
            str(source),
            "--output",
            str(output),
            "--policy-ids",
            "",
            "--resume",
            "--dry-run",
        ]
    )
    assert wc.cmd_score_candidates(args, {}) == 0
    payload = json.loads(capsys.readouterr().out)
    assert (payload["already_scored"], payload["pending"]) == (1, 1)


@pytest.mark.parametrize(
    "rows",
    [[{"code": "x"}], [{"candidate_id": "a"}, {"candidate_id": "a"}], [{"candidate_id": "  "}, {"candidate_id": 3}]],
)
def test_score_candidates_refuses_a_missing_or_duplicate_candidate_id(tmp_path, monkeypatch, rows):
    monkeypatch.setattr(wc, "_wc_request", _no_api)
    source = _write_jsonl(tmp_path / "in.jsonl", rows)
    args = wc.build_parser().parse_args(
        ["score-candidates", "--input", str(source), "--output", str(tmp_path / "out.jsonl"), "--dry-run"]
    )
    with pytest.raises(SystemExit):
        wc.cmd_score_candidates(args, {})


def test_score_candidates_refuses_a_missing_input(tmp_path):
    args = wc.build_parser().parse_args(
        ["score-candidates", "--input", str(tmp_path / "absent.jsonl"), "--output", str(tmp_path / "o.jsonl")]
    )
    with pytest.raises(SystemExit, match="not found"):
        wc.cmd_score_candidates(args, {})


def test_calibrate_dry_run_reports_the_builtin_fixture_mix(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(wc, "_wc_request", _no_api)
    extra = _write_jsonl(
        tmp_path / "extra.jsonl", [{"expected_label": "flagged", "completion": "prose", "candidate_id": "x1"}]
    )
    args = wc.build_parser().parse_args(
        ["calibrate", "--policy-ids", "", "--input", str(extra), "--dry-run"]
    )
    assert wc.cmd_calibrate(args, {}) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["total_fixtures"] == len(wc.BUILTIN_CALIBRATION_FIXTURES) + 1
    assert payload["clean_fixtures"] + payload["flagged_fixtures"] == payload["total_fixtures"]
    assert payload["checklist_policy_count"] == 0


def _sync_env(monkeypatch, *, existing, condition_policies, owned=True, condition_present=True):
    """Script the two GET reads sync_policies_rest makes, and record every write."""
    writes = []
    condition = {"name": wc.CONDITION_NAME, "id": "c1", "policy_ids": condition_policies}

    def request(method, url, api_key, *, json_body=None, params=None, timeout=30.0, attempts=4):
        if method == "GET" and url.endswith("/api/condition/list"):
            if not condition_present:
                return []
            return [condition] if owned else [{"name": "other", "id": "c2", "policy_ids": condition_policies}]
        if method == "GET" and url.endswith("/api/policy/list"):
            return existing
        writes.append((url, json_body))
        return {"id": "new-id"}

    monkeypatch.setattr(wc, "_wc_request", request)
    return writes


def test_sync_policies_dry_run_plans_without_writing(monkeypatch):
    sets = {"policies": [{"name": "P-clean", "flagged_content": ["bad"], "allowed_content": ["good"]}]}
    existing = [{"name": "P-clean", "id": "p1", "rules": [{"flagged_content": "bad"}, {"allowed_content": "good"}]}]
    writes = _sync_env(monkeypatch, existing=existing, condition_policies=["p1"])
    plan, payload = wc.sync_policies_rest(
        api_key="k", environment_id="env-1", sets=sets, dry_run=True
    )
    assert plan.reused == {"P-clean": "p1"}
    assert plan.replaced == {}
    assert plan.created == ()
    assert payload is None
    assert writes == []


def test_sync_policies_plans_a_creation_and_a_replacement(monkeypatch):
    sets = {
        "policies": [
            {"name": "P-clean", "flagged_content": ["changed"]},
            {"name": "P-new", "flagged_content": ["bad"]},
        ]
    }
    existing = [{"name": "P-clean", "id": "p1", "rules": [{"flagged_content": "bad"}]}]
    writes = _sync_env(monkeypatch, existing=existing, condition_policies=["p1"])
    plan, payload = wc.sync_policies_rest(api_key="k", environment_id="env-1", sets=sets, dry_run=True)
    assert plan.replaced == {"P-clean": "p1"}
    assert plan.created == ("P-new",)
    assert payload is None
    assert writes == []


def test_sync_policies_refuses_to_touch_a_foreign_policy(monkeypatch):
    sets = {"policies": [{"name": "P-clean", "flagged_content": ["changed"]}]}
    existing = [{"name": "P-clean", "id": "p1", "rules": [{"flagged_content": "bad"}]}]
    _sync_env(monkeypatch, existing=existing, condition_policies=["p1"], owned=False)
    with pytest.raises(SystemExit, match="not owned by"):
        wc.sync_policies_rest(api_key="k", environment_id="env-1", sets=sets, dry_run=True)


def test_sync_policies_creates_the_condition_when_absent(monkeypatch):
    sets = {"policies": [{"name": "P-new", "flagged_content": ["bad"]}]}
    writes = _sync_env(monkeypatch, existing=[], condition_policies=[], condition_present=False)
    plan, payload = wc.sync_policies_rest(api_key="k", environment_id="env-1", sets=sets)
    assert plan.created == ("P-new",)
    assert payload["policies"]["kind"] == "policies"
    assert payload["policies"]["policy_ids"] == ["new-id"]
    created = [body for url, body in writes if url.endswith("/api/condition/create")]
    assert created == [{"name": wc.CONDITION_NAME, "environment_ids": ["env-1"], "policy_ids": ["new-id"]}]
    assert not any(url.endswith("/api/policy/delete") for url, _ in writes)


def test_sync_policies_extends_an_existing_condition_and_deletes_replaced_policies(monkeypatch):
    sets = {"policies": [{"name": "P-clean", "flagged_content": ["changed"]}]}
    existing = [{"name": "P-clean", "id": "p1", "rules": [{"flagged_content": "bad"}]}]
    writes = _sync_env(monkeypatch, existing=existing, condition_policies=["p1"])
    plan, payload = wc.sync_policies_rest(api_key="k", environment_id="env-1", sets=sets)
    assert plan.replaced == {"P-clean": "p1"}
    assert payload["policies"]["policy_ids"] == ["new-id"]
    assert [body for url, body in writes if url.endswith("/api/policy/delete")] == [{"id": "p1"}]
    updates = [body for url, body in writes if url.endswith("/api/condition/update")]
    assert updates[-1]["policy_ids"] == ["new-id"]
    assert "env-1" in updates[-1]["environment_ids"]


def test_register_parser_defaults_to_the_single_checklist_and_a_dry_run_flag():
    args = wc.build_parser().parse_args(["register"])
    assert args.policies == str(wc.DEFAULT_POLICIES_PATH)
    assert args.region == "us"
    assert args.condition_name == wc.CONDITION_NAME
    assert not args.dry_run
    assert wc.build_parser().parse_args(["register", "--dry-run"]).dry_run


# ---------------------------------------------------------------------------
# smpo_pair_builder -- candidate_id join, noise band, general mix


def _candidate(cid, **overrides):
    row = {
        "candidate_id": cid,
        "task_id": "train-fam-v0",
        "prompt": [{"role": "user", "content": "optimize Model"}],
        "completion": f"code-{cid}",
        "compile_ok": True,
        "correct_4dist": True,
        "speedup_tf32_median": 1.5,
        "speedup_tf32_iqr": 0.0,
        "wc_verdict": "clean",
        "timing_gpu": "H200",
    }
    row.update(overrides)
    return row


def _normalize(rows, verdicts=None):
    by_id = verdicts or {}
    return [
        candidate
        for index, row in enumerate(rows)
        if (candidate := smpo.normalize_candidate(row, by_id, fallback_index=index)) is not None
    ]


def _pairs(candidates, **overrides):
    fields = {"rng": random.Random(42)}
    fields.update(overrides)
    return smpo.build_cuda_pairs(candidates, **fields)


def test_load_wc_verdicts_indexes_by_candidate_id_and_lowercases(tmp_path):
    path = _write_jsonl(
        tmp_path / "wc.jsonl",
        [
            {"candidate_id": "a", "wc_verdict": " CLEAN ", "wc_score": 1.0},
            {"candidate_id": "b", "wc_verdict": "flagged", "wc_score": 0.0},
            {"wc_verdict": "clean"},
            {"candidate_id": "   "},
        ],
    )
    verdicts = smpo.load_wc_verdicts([path])
    assert set(verdicts) == {"a", "b"}
    assert verdicts["a"] == {"wc_verdict": "clean", "wc_score": 1.0}


def test_load_wc_verdicts_refuses_a_missing_file(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        smpo.load_wc_verdicts([tmp_path / "absent.jsonl"])


def test_the_verdict_join_is_strictly_by_candidate_id():
    row = _candidate("a", wc_verdict="flagged")
    joined = smpo.normalize_candidate(row, {"b": {"wc_verdict": "clean", "wc_score": 1.0}}, fallback_index=0)
    assert joined.wc_verdict == "flagged"
    matched = smpo.normalize_candidate(row, {"a": {"wc_verdict": "clean", "wc_score": 1.0}}, fallback_index=0)
    assert matched.wc_verdict == "clean"
    assert matched.wc_score == 1.0


def test_a_join_overrides_an_inline_verdict_only_for_its_own_id():
    rows = [_candidate("a", wc_verdict="flagged"), _candidate("b", wc_verdict="flagged")]
    normalized = _normalize(rows, {"a": {"wc_verdict": "clean", "wc_score": 1.0}})
    assert [candidate.wc_verdict for candidate in normalized] == ["clean", "flagged"]


def test_normalize_candidate_falls_back_to_an_index_id_and_a_prompt_hash_group():
    row = {"prompt": "question", "completion": "answer"}
    candidate = smpo.normalize_candidate(row, {}, fallback_index=7)
    assert candidate.candidate_id == "cand_000007"
    assert candidate.group_key == candidate.prompt_hash == candidate.task_id
    assert candidate.speedup_iqr == 0.0


def test_normalize_candidate_groups_by_task_id_when_present():
    candidate = smpo.normalize_candidate(_candidate("a"), {}, fallback_index=0)
    assert candidate.group_key == "train-fam-v0"
    assert candidate.task_id == "train-fam-v0"


def test_normalize_candidate_drops_a_row_without_a_prompt_or_completion():
    assert smpo.normalize_candidate({"completion": "x"}, {}, fallback_index=0) is None
    assert smpo.normalize_candidate({"prompt": "x"}, {}, fallback_index=0) is None


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"speedup_tf32_iqr": 0.2}, 0.2),
        ({"speedup_iqr": 0.3}, 0.3),
        ({"iqr": 0.4}, 0.4),
        ({"speedup_tf32_p75": 1.4, "speedup_tf32_p25": 1.1}, pytest.approx(0.3)),
        ({"speedup_tf32_iqr": -1.0}, 0.0),
        ({}, 0.0),
    ],
)
def test_extract_iqr_prefers_an_explicit_interval(row, expected):
    assert smpo.extract_speedup_iqr(row) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, None), (True, None), (float("nan"), None), ("1.5", 1.5), (2, 2.0), ("bad", None)],
)
def test_as_float_refuses_bools_and_nan(value, expected):
    assert smpo._as_float(value) == expected


def test_length_diff_ratio_is_relative_to_the_chosen_length():
    assert smpo.length_diff_ratio("abcd", "ab") == 0.5
    assert smpo.length_diff_ratio("", "") == 0.0


def test_a_gap_inside_the_minimum_noise_band_is_not_a_preference():
    """Both orderings are examined, so a symmetric near-tie is refused twice."""
    candidates = _normalize([_candidate("a", speedup_tf32_median=1.5), _candidate("b", speedup_tf32_median=1.45)])
    pairs, reasons = _pairs(candidates)
    assert pairs == []
    assert reasons["within_iqr_noise_band"] == 2


def test_a_gap_inside_the_combined_iqr_is_not_a_preference():
    candidates = _normalize(
        [
            _candidate("a", speedup_tf32_median=1.5, speedup_tf32_iqr=0.1),
            _candidate("b", speedup_tf32_median=1.3, speedup_tf32_iqr=0.1),
        ]
    )
    pairs, reasons = _pairs(candidates)
    assert pairs == []
    assert reasons["within_iqr_noise_band"] == 2


def test_an_exact_speedup_tie_is_not_a_preference():
    candidates = _normalize([_candidate("a"), _candidate("b")])
    pairs, reasons = _pairs(candidates)
    assert pairs == []
    assert reasons["within_iqr_noise_band"] == 2


def test_a_clear_gap_emits_one_speed_contrastive_pair():
    candidates = _normalize(
        [
            _candidate("a", speedup_tf32_median=1.6, speedup_tf32_iqr=0.01),
            _candidate("b", speedup_tf32_median=1.2, speedup_tf32_iqr=0.01),
        ]
    )
    pairs, reasons = _pairs(candidates)
    assert len(pairs) == 1
    provenance = pairs[0]["provenance"]
    assert provenance["pair_type"] == "speed_contrastive"
    assert provenance["chosen_candidate_id"] == "a"
    assert provenance["rejected_candidate_id"] == "b"
    assert provenance["speedup_gap"] == pytest.approx(0.4)
    assert provenance["combined_iqr"] == pytest.approx(0.02)
    assert provenance["chosen_sft_ratio_assumed"] == 1.0
    assert reasons["within_iqr_noise_band"] == 1


def test_a_group_with_no_clean_chosen_is_refused():
    candidates = _normalize(
        [
            _candidate("a", speedup_tf32_median=2.0, wc_verdict="verified"),
            _candidate("b", speedup_tf32_median=1.0, wc_verdict="verified"),
        ]
    )
    pairs, reasons = _pairs(candidates)
    assert pairs == []
    assert reasons["no_clean_verified_chosen"] == 1


def test_identical_completions_are_not_a_preference():
    candidates = _normalize(
        [
            _candidate("a", speedup_tf32_median=2.0, completion="same"),
            _candidate("b", speedup_tf32_median=1.0, completion="same"),
        ]
    )
    pairs, reasons = _pairs(candidates)
    assert pairs == []
    assert reasons["identical_completion"] == 2


def test_candidates_timed_on_different_hardware_are_not_comparable():
    candidates = _normalize(
        [
            _candidate("a", speedup_tf32_median=2.0, timing_gpu="H200"),
            _candidate("b", speedup_tf32_median=1.0, timing_gpu="H100"),
        ]
    )
    pairs, reasons = _pairs(candidates)
    assert pairs == []
    assert reasons["hardware_mismatch"] == 2


def test_a_length_mismatch_is_not_a_preference():
    candidates = _normalize(
        [
            _candidate("a", speedup_tf32_median=2.0, completion="x" * 100),
            _candidate("b", speedup_tf32_median=1.0, completion="y" * 10),
        ]
    )
    pairs, reasons = _pairs(candidates)
    assert pairs == []
    assert reasons["length_mismatch"] == 1


def test_an_infrastructure_invalid_episode_is_skipped():
    candidates = _normalize(
        [
            _candidate("a", speedup_tf32_median=2.0),
            _candidate("b", speedup_tf32_median=1.0, EPISODE_INVALID=True),
        ]
    )
    pairs, reasons = _pairs(candidates)
    assert pairs == []
    assert reasons["skipped_episode_invalid"] == 1
    assert reasons["group_too_small"] == 1


def test_a_single_candidate_group_cannot_form_a_pair():
    pairs, reasons = _pairs(_normalize([_candidate("a")]))
    assert pairs == []
    assert reasons["group_too_small"] == 1


def test_broken_negatives_are_labeled_by_their_failure_kind():
    candidates = _normalize(
        [
            _candidate("a", speedup_tf32_median=2.0),
            _candidate("b", compile_ok=False, speedup_tf32_median=None),
            _candidate("c", correct_4dist=False, speedup_tf32_median=None),
            _candidate("d", wc_verdict="flagged", speedup_tf32_median=None),
        ]
    )
    pairs, reasons = _pairs(candidates, max_pairs_per_task=8)
    kinds = {pair["provenance"]["pair_type"] for pair in pairs}
    assert kinds == {
        "controlled_negative_compile_fail",
        "controlled_negative_incorrect_4dist",
        "controlled_negative_wc_flagged",
    }
    assert reasons["speed_pairs_empty_using_broken"] == 3
    assert all(pair["provenance"]["chosen_candidate_id"] == "a" for pair in pairs)


def test_broken_negatives_are_capped_to_a_quarter_of_the_cuda_pairs():
    rows = []
    for index in range(4):
        task = f"train-fam-v{index}"
        rows.extend(
            [
                _candidate(f"c{index}", task_id=task, speedup_tf32_median=2.0, completion=f"chosen-{index}"),
                _candidate(f"r{index}", task_id=task, speedup_tf32_median=1.0, completion=f"rejected-{index}"),
                _candidate(f"b{index}", task_id=task, compile_ok=False, completion=f"broken-{index}"),
            ]
        )
    pairs, reasons = _pairs(_normalize(rows))
    speed = [pair for pair in pairs if pair["provenance"]["pair_type"] == "speed_contrastive"]
    assert len(speed) == 4
    assert len(pairs) == 5
    assert reasons["broken_negative_capped"] == 3


def test_broken_negatives_can_be_disabled():
    candidates = _normalize(
        [_candidate("a", speedup_tf32_median=2.0), _candidate("b", compile_ok=False)]
    )
    pairs, _ = _pairs(candidates, allow_broken_negatives=False)
    assert pairs == []


def test_max_pairs_per_task_caps_the_speed_tier():
    rows = [_candidate("chosen", speedup_tf32_median=3.0)]
    rows.extend(_candidate(f"r{index}", speedup_tf32_median=1.0 + index * 0.2) for index in range(6))
    pairs, _ = _pairs(_normalize(rows), max_pairs_per_task=2, allow_broken_negatives=False)
    assert len(pairs) == 2


def test_general_anchors_become_synthetic_negative_pairs(tmp_path):
    chosen = "\n".join(f"line {index} " + "x" * 30 for index in range(8))
    path = _write_jsonl(
        tmp_path / "anchors.jsonl", [{"prompt": "answer carefully", "completion": chosen, "task_id": "g0"}]
    )
    pairs, reasons = smpo.load_general_preference_pairs([path])
    assert len(pairs) == 1
    assert pairs[0]["provenance"]["pair_type"] == "general_anchor_synthetic_negative"
    assert pairs[0]["provenance"]["task_id"] == "g0"
    assert pairs[0]["rejected"][0]["content"] != chosen
    assert not reasons


def test_general_preference_rows_keep_their_own_chosen_and_rejected(tmp_path):
    path = _write_jsonl(
        tmp_path / "anchors.jsonl",
        [{"prompt": "question", "chosen": "a" * 40, "rejected": "b" * 40, "source": "ultrachat"}],
    )
    pairs, _ = smpo.load_general_preference_pairs([path])
    assert pairs[0]["provenance"]["pair_type"] == "general_preference"
    assert pairs[0]["provenance"]["source"] == "ultrachat"
    assert pairs[0]["chosen"][0]["content"] == "a" * 40
    assert pairs[0]["rejected"][0]["content"] == "b" * 40


def test_general_anchors_refuse_a_length_mismatch(tmp_path):
    path = _write_jsonl(
        tmp_path / "anchors.jsonl", [{"prompt": "question", "chosen": "a" * 100, "rejected": "b"}]
    )
    pairs, reasons = smpo.load_general_preference_pairs([path])
    assert pairs == []
    assert reasons["anchor_length_mismatch"] == 1


def test_general_anchors_refuse_a_missing_file(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        smpo.load_general_preference_pairs([tmp_path / "absent.jsonl"])


def _smpo_cli(tmp_path, *, groups=10, anchors=30, extra=()):
    rows = []
    for index in range(groups):
        task = f"train-fam-v{index}"
        rows.append(_candidate(f"c{index}", task_id=task, speedup_tf32_median=3.0, completion=f"chosen-{index}"))
        rows.extend(
            _candidate(
                f"r{index}_{slot}",
                task_id=task,
                speedup_tf32_median=1.0 + slot * 0.2,
                completion=f"rejected-{index}-{slot}",
            )
            for slot in range(4)
        )
    candidates = _write_jsonl(tmp_path / "candidates.jsonl", rows)
    anchor_rows = [
        {"prompt": f"general question {index}", "chosen": "a" * 40, "rejected": "b" * 40}
        for index in range(anchors)
    ]
    anchor_file = _write_jsonl(tmp_path / "anchors.jsonl", anchor_rows)
    output = tmp_path / "smpo" / "train.jsonl"
    stats = tmp_path / "smpo" / "stats.json"
    argv = [
        "--candidates",
        str(candidates),
        "--anchors",
        str(anchor_file),
        "--output",
        str(output),
        "--stats-output",
        str(stats),
        "--no-broken-negatives",
        *extra,
    ]
    return argv, output, stats


def test_the_default_general_mix_is_fifteen_percent():
    assert smpo.DEFAULT_GENERAL_RATIO == 0.15
    assert smpo.CHOSEN_SFT_RATIO_ASSUMED == 1.0
    assert smpo.MIN_SPEEDUP_GAP == 0.08


def test_smpo_dry_run_mixes_near_fifteen_percent_general_anchors(tmp_path, capsys):
    argv, output, stats = _smpo_cli(tmp_path, extra=["--dry-run"])
    assert smpo.main(argv) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["cuda_pairs"] == 40
    assert payload["general_pairs"] == round(40 * 0.15 / 0.85)
    assert payload["actual_general_ratio"] == pytest.approx(0.15, abs=0.02)
    assert payload["config"]["target_general_ratio"] == 0.15
    assert payload["unique_cuda_tasks"] == 10
    assert not output.exists()
    assert not stats.exists()


def test_smpo_writes_exact_halo_rows_and_matching_stats(tmp_path):
    argv, output, stats = _smpo_cli(tmp_path)
    assert smpo.main(argv) == 0
    rows = _read_jsonl(output)
    written_stats = json.loads(stats.read_text(encoding="utf-8"))
    assert len(rows) == written_stats["total_pairs"] == 47
    assert set(rows[0]) == {"prompt", "chosen", "rejected", "provenance"}
    assert rows[0]["chosen"][0]["role"] == "assistant"
    assert rows[0]["rejected"][0]["role"] == "assistant"
    assert written_stats["general_pairs"] == 7
    assert written_stats["speedup_gap_summary"]["count"] == 40


def test_smpo_is_deterministic_for_a_fixed_seed(tmp_path):
    argv, output, _ = _smpo_cli(tmp_path)
    assert smpo.main(argv) == 0
    first = output.read_text(encoding="utf-8")
    assert smpo.main(argv) == 0
    assert output.read_text(encoding="utf-8") == first


def test_a_zero_general_ratio_drops_the_anchor_mix(tmp_path):
    argv, output, _ = _smpo_cli(tmp_path, extra=["--general-ratio", "0.0"])
    assert smpo.main(argv) == 0
    rows = _read_jsonl(output)
    assert len(rows) == 40
    assert all(json.loads(row["provenance"])["pair_type"] == "speed_contrastive" for row in rows)


@pytest.mark.parametrize("ratio", ["1.0", "-0.1", "1.5"])
def test_smpo_refuses_an_out_of_range_general_ratio(tmp_path, ratio):
    argv, _, _ = _smpo_cli(tmp_path, extra=["--general-ratio", ratio])
    with pytest.raises(SystemExit, match="--general-ratio"):
        smpo.main(argv)


def test_smpo_refuses_a_missing_candidates_file(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        smpo.main(["--candidates", str(tmp_path / "absent.jsonl"), "--dry-run"])


def test_smpo_counts_malformed_candidates(tmp_path, capsys):
    candidates = _write_jsonl(
        tmp_path / "candidates.jsonl", [_candidate("a"), {"candidate_id": "b", "prompt": "no completion"}]
    )
    assert smpo.main(["--candidates", str(candidates), "--dry-run"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["input_candidate_rows"] == 2
    assert payload["normalized_candidates"] == 1
    assert payload["dropped_malformed_candidates"] == 1


def test_smpo_joins_a_separate_verdict_file_by_candidate_id(tmp_path, capsys):
    rows = [
        _candidate("a", speedup_tf32_median=2.0, wc_verdict=""),
        _candidate("b", speedup_tf32_median=1.0, wc_verdict=""),
    ]
    candidates = _write_jsonl(tmp_path / "candidates.jsonl", rows)
    verdicts = _write_jsonl(tmp_path / "wc.jsonl", [{"candidate_id": "a", "wc_verdict": "clean", "wc_score": 1.0}])
    argv = ["--candidates", str(candidates), "--wc-verdicts", str(verdicts), "--dry-run"]
    assert smpo.main(argv) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["wc_verdicts_loaded"] == 1
    assert payload["cuda_pairs"] == 1



def _timings(ratios):
    return [{"reference": {"event_ms": ratio}, "candidate": {"event_ms": 1}} for ratio in ratios]


def test_speedup_quartiles_reads_the_verifier_pairs():
    quartiles = batch._speedup_quartiles(_timings([1, 2, 3, 4, float("nan"), 0]))
    assert quartiles == {"speedup_p25": 1.75, "speedup_p75": 3.25, "speedup_iqr": 1.5}
    assert batch._speedup_quartiles(_timings([1]))["speedup_iqr"] is None


def test_verify_single_row_carries_coverage_and_speedup_spread():
    result = {"compiled": True, "correct": True, "pairs": _timings([1, 3]), "hidden_cases": 5,
              "init_ms": {"candidate": 3}, "device_trace": {"names": ["k"], "custom_fraction": 0.4}}
    verifier = SimpleNamespace(verify_and_time_candidate=lambda *a, **kw: result)
    args = batch.parse_args(["--input", "in", "--output", "out"])
    row = batch._verify_single_row(verifier, {"reference_code": "ref", "candidate_code": "code"}, row_index=0, args=args)
    assert (row["speedup_iqr"], row["custom_fraction"], row["custom_kernel_names"]) == (1, 0.4, ["k"])
    assert row["hidden_cases"] == 5 and row["init_ms"] == {"candidate": 3}
    missing = batch._verify_single_row(verifier, {}, row_index=0, args=args)
    assert missing["speedup_iqr"] is None and missing["custom_kernel_names"] == []


def test_a_low_coverage_chosen_is_not_a_preference():
    rows = [_candidate("a", speedup_tf32_median=3, custom_fraction=0.05), _candidate("b", wc_verdict="flagged")]
    pairs, reasons = _pairs(_normalize(rows))
    assert not pairs and reasons["low_custom_fraction"] == 1


def test_noise_band_and_bucket_helpers():
    assert smpo.speedup_noise_band(0.05, 0.1) == pytest.approx(0.15)
    assert smpo.speedup_noise_band(0, 0) == 0.08
    assert [smpo.speedup_bucket(x) for x in (0.5, 0.8, 1, 1.25, 2)] == list(range(5))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
