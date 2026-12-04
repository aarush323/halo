#!/usr/bin/env python
"""The job runner is the only paid-launch path, so its refusals are load-bearing: a failure must land in the right
diagnosis bucket, a secret must never reach a log, a billing refusal must move to the secondary account with that
account's own bucket, and every attempt must leave one durable ledger record. ``env_utils`` carries the dotenv read,
the HTTP retry and the locked append those guarantees rest on."""

import argparse
import fcntl
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from huggingface_hub.errors import HfHubHTTPError

from competition.infra import env_utils
from competition.infra import hf_job_runner as runner

PRIMARY_TOKEN = "hf_primarytoken0001"
SECONDARY_TOKEN = "hf_secondarytoken0002"


def _settings_path(tmp_path, text):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# env_utils -- dotenv, HTTP retry, locked append


def test_load_env_reads_quotes_exports_and_inline_comments(tmp_path, monkeypatch):
    monkeypatch.delenv("WC_TEST_ALPHA", raising=False)
    monkeypatch.delenv("WC_TEST_BETA", raising=False)
    monkeypatch.delenv("WC_TEST_GAMMA", raising=False)
    path = _settings_path(
        tmp_path,
        "# a comment\n\nexport WC_TEST_ALPHA=plain\nWC_TEST_BETA=\"quoted value\"  # trailing\nWC_TEST_GAMMA='single'\n",
    )
    values = env_utils.load_env(path)
    assert values["WC_TEST_ALPHA"] == "plain"
    assert values["WC_TEST_BETA"] == "quoted value"
    assert values["WC_TEST_GAMMA"] == "single"


def test_load_env_keeps_a_hash_inside_a_quoted_value(tmp_path):
    path = _settings_path(tmp_path, 'WC_TEST_HASH="a#b"\n')
    assert env_utils.load_env(path)["WC_TEST_HASH"] == "a#b"


def test_load_env_lets_the_process_environment_win(tmp_path, monkeypatch):
    monkeypatch.setenv("WC_TEST_OVERRIDE", "from-process")
    path = _settings_path(tmp_path, "WC_TEST_OVERRIDE=from-file\n")
    assert env_utils.load_env(path)["WC_TEST_OVERRIDE"] == "from-process"


def test_load_env_without_a_file_is_just_the_process_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("WC_TEST_PRESENT", "yes")
    values = env_utils.load_env(tmp_path / "absent.env")
    assert values["WC_TEST_PRESENT"] == "yes"
    assert "WC_TEST_ABSENT" not in values


@pytest.mark.parametrize(
    "text",
    ["this line has no equals sign\n", 'WC_TEST_BAD="unterminated\n', "WC_TEST_BAD='unterminated\n"],
)
def test_load_env_refuses_a_malformed_setting(tmp_path, text):
    with pytest.raises(ValueError, match="Malformed"):
        env_utils.load_env(_settings_path(tmp_path, text))


class _StubResponse:
    """The parts of a requests response the retry loop reads."""

    def __init__(self, status_code, headers=None):
        self.status_code = status_code
        self.headers = headers or {}
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def close(self):
        self.closed = True


@pytest.fixture
def http_calls(monkeypatch):
    """Record every request and every backoff sleep, with no real network and no real waiting."""
    calls = []
    sleeps = []
    scripted = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        outcome = scripted[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(env_utils.requests, "request", request)
    monkeypatch.setattr(env_utils.time, "sleep", sleeps.append)
    return SimpleNamespace(calls=calls, sleeps=sleeps, scripted=scripted)


def test_http_retry_recovers_from_a_transient_status(http_calls):
    http_calls.scripted.extend([_StubResponse(503), _StubResponse(200)])
    response = env_utils.http_request_with_retry("GET", "https://example.invalid/x", backoff=1.0)
    assert response.status_code == 200
    assert len(http_calls.calls) == 2
    assert http_calls.sleeps == [1.0]
    assert http_calls.scripted[0].closed


def test_http_retry_honours_retry_after(http_calls):
    http_calls.scripted.extend([_StubResponse(429, {"Retry-After": "7"}), _StubResponse(200)])
    env_utils.http_request_with_retry("GET", "https://example.invalid/x", backoff=1.0)
    assert http_calls.sleeps == [7.0]


def test_http_retry_caps_the_backoff_at_sixty_seconds(http_calls):
    http_calls.scripted.extend([_StubResponse(500, {"Retry-After": "600"}), _StubResponse(200)])
    env_utils.http_request_with_retry("GET", "https://example.invalid/x")
    assert http_calls.sleeps == [60.0]


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_http_retry_does_not_retry_a_permanent_status(http_calls, status):
    http_calls.scripted.append(_StubResponse(status))
    with pytest.raises(requests.HTTPError):
        env_utils.http_request_with_retry("GET", "https://example.invalid/x")
    assert len(http_calls.calls) == 1
    assert http_calls.sleeps == []


def test_http_retry_gives_up_on_the_last_attempt(http_calls):
    http_calls.scripted.extend([_StubResponse(503), _StubResponse(503)])
    with pytest.raises(requests.HTTPError):
        env_utils.http_request_with_retry("GET", "https://example.invalid/x", attempts=2)
    assert len(http_calls.calls) == 2


def test_http_retry_recovers_from_a_transport_error(http_calls):
    http_calls.scripted.extend([requests.ConnectionError("reset"), _StubResponse(200)])
    assert env_utils.http_request_with_retry("GET", "https://example.invalid/x").status_code == 200


def test_http_retry_reraises_an_exhausted_transport_error(http_calls):
    http_calls.scripted.extend([requests.Timeout("slow"), requests.Timeout("slow")])
    with pytest.raises(requests.Timeout):
        env_utils.http_request_with_retry("GET", "https://example.invalid/x", attempts=2)


def test_http_retry_refuses_a_nonpositive_attempt_count(http_calls):
    with pytest.raises(ValueError, match="attempts must be positive"):
        env_utils.http_request_with_retry("GET", "https://example.invalid/x", attempts=0)
    assert http_calls.calls == []


def test_append_jsonl_creates_parents_and_writes_one_compact_line(tmp_path):
    path = tmp_path / "nested" / "runs" / "ledger.jsonl"
    env_utils.append_jsonl(path, {"b": 2, "a": 1})
    env_utils.append_jsonl(path, {"c": 3})
    assert path.read_text(encoding="utf-8") == '{"b":2,"a":1}\n{"c":3}\n'


def test_append_jsonl_refuses_a_nonfinite_number_before_touching_disk(tmp_path):
    path = tmp_path / "runs" / "ledger.jsonl"
    with pytest.raises(ValueError):
        env_utils.append_jsonl(path, {"usd_est": float("nan")})
    assert not path.exists()


def test_append_jsonl_takes_an_exclusive_lock_and_fsyncs(tmp_path, monkeypatch):
    events = []
    real_flock = env_utils.fcntl.flock
    real_fsync = env_utils.os.fsync

    def flock(stream, operation):
        events.append(("flock", operation))
        return real_flock(stream, operation)

    def fsync(fd):
        events.append(("fsync", fd))
        return real_fsync(fd)

    monkeypatch.setattr(env_utils.fcntl, "flock", flock)
    monkeypatch.setattr(env_utils.os, "fsync", fsync)
    env_utils.append_jsonl(tmp_path / "ledger.jsonl", {"a": 1})
    assert ("flock", fcntl.LOCK_EX) in events
    assert any(kind == "fsync" for kind, _ in events)


def test_concurrent_appends_never_interleave_a_record(tmp_path):
    path = tmp_path / "ledger.jsonl"
    per_thread = 6

    def worker(index):
        for step in range(per_thread):
            env_utils.append_jsonl(path, {"thread": index, "step": step, "payload": "x" * 400})

    threads = [threading.Thread(target=worker, args=(index,)) for index in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8 * per_thread
    assert {(row["thread"], row["step"]) for row in rows} == {
        (index, step) for index in range(8) for step in range(per_thread)
    }


def test_append_ledger_names_every_missing_field(tmp_path, monkeypatch):
    monkeypatch.setattr(env_utils, "RUNS", tmp_path)
    with pytest.raises(ValueError) as excinfo:
        env_utils.append_ledger({"provider": "hf_jobs"})
    message = str(excinfo.value)
    for field in ("account", "commit", "metrics", "split", "stage", "usd_est"):
        assert field in message
    assert not (tmp_path / "ledger.jsonl").exists()


def test_append_ledger_accepts_an_unknown_cost_and_split(tmp_path, monkeypatch):
    monkeypatch.setattr(env_utils, "RUNS", tmp_path)
    env_utils.append_ledger(
        {
            "provider": "hf_jobs",
            "account": "prathameshk421",
            "usd_est": None,
            "stage": "smoke",
            "commit": "abc123",
            "split": None,
            "metrics": {"job_id": "j1"},
        }
    )
    record = json.loads((tmp_path / "ledger.jsonl").read_text(encoding="utf-8"))
    assert record["usd_est"] is None
    assert record["split"] is None


# ---------------------------------------------------------------------------
# hf_job_runner -- diagnosis and redaction


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("SIGBUS (core dumped)", "sigbus"),
        ("Bus error while writing shared memory", "sigbus"),
        ("shared memory is insufficient for 8 workers", "sigbus"),
        ("Payment required: add a payment method", "billing"),
        ("insufficient credits to schedule this flavor", "billing"),
        ("spending limit reached for this namespace", "billing"),
        ("out of credits", "billing"),
        ("Your balance is too low", "billing"),
        ("quota exceeded for h200", "billing"),
        ("CUDA out of memory. Tried to allocate 20.00 GiB", "oom"),
        ("OOMKilled", "oom"),
        ("RuntimeError: OOM", "oom"),
        ("ImagePullBackOff for public.ecr.aws/whitecircle/halo", "transient"),
        ("connection reset by peer", "transient"),
        ("503 Service Unavailable", "transient"),
        ("ReadTimeout on POST /api/jobs", "transient"),
        ("i/o timeout", "transient"),
        ("network unreachable", "transient"),
        ("temporary failure in name resolution", "transient"),
        ("job deadline exceeded", "timeout"),
        ("Timeout", "timeout"),
        ("KeyError: 'batch_size'", "code_or_configuration"),
        ("SyntaxError: invalid syntax", "code_or_configuration"),
        ("unrecognized arguments: --not_a_flag", "code_or_configuration"),
    ],
)
def test_classify_error_routes_each_failure_to_its_bucket(message, expected):
    assert runner.classify_error(message) == expected


def test_sigbus_outranks_a_billing_word_in_the_same_message():
    assert runner.classify_error("SIGBUS after a quota warning") == "sigbus"


def test_oom_outranks_a_transient_word_in_the_same_message():
    assert runner.classify_error("CUDA out of memory during registry pull") == "oom"


def test_redact_removes_every_secret_bearing_setting():
    settings = {"HF_TOKEN": "hf_abc12345678", "NEBIUS_API_KEY": "nb-super-secret", "HF_HUB_VERBOSITY": "debug"}
    message = "auth hf_abc12345678 failed for nb-super-secret at debug"
    assert runner.redact(message, settings) == "auth [redacted] failed for [redacted] at debug"


def test_redact_scrubs_an_unlisted_hub_token_by_shape():
    assert runner.redact("leaked hf_zzz999988887777 here", {}) == "leaked [redacted] here"


def test_redact_matches_secret_key_names_case_insensitively():
    settings = {"my_password": "p4ss", "Some_Secret": "shh", "ACCESS_KEY_ID": "AKIA123"}
    assert runner.redact("p4ss shh AKIA123", settings) == "[redacted] [redacted] [redacted]"


def test_redact_ignores_an_empty_setting_value():
    assert runner.redact("nothing to hide", {"HF_TOKEN": ""}) == "nothing to hide"


def test_redact_leaves_a_non_secret_setting_visible():
    assert runner.redact("flavor h200", {"HF_FLAVOR": "h200"}) == "flavor h200"


# ---------------------------------------------------------------------------
# hf_job_runner -- volumes and the dry-run spec


def test_prepare_volumes_dry_run_mounts_only_the_primary_bucket(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not reach the Hub")

    monkeypatch.setattr(runner, "HfApi", refuse)
    volumes = runner.prepare_volumes(None, None, dry_run=True)
    assert len(volumes) == 1
    assert volumes[0].source == runner.BUCKET == "prathameshk421/halo-runs"
    assert volumes[0].mount_path == "/outputs"


@pytest.mark.parametrize(
    "mount",
    ["relative:dest", "/tmp:relative/dest", "/tmp:/dest:rw", "/tmp", "/tmp:/dest:ro:extra"],
)
def test_prepare_volumes_refuses_a_malformed_mount(tmp_path, mount):
    with pytest.raises(ValueError, match="--mount-local expects"):
        runner.prepare_volumes(mount, None, dry_run=True)


def test_prepare_volumes_refuses_a_missing_mount_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        runner.prepare_volumes(f"{tmp_path / 'absent'}:/inputs:ro", None, dry_run=True)


def test_prepare_volumes_refuses_a_file_as_mount_source(tmp_path):
    source = tmp_path / "file.txt"
    source.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a directory"):
        runner.prepare_volumes(f"{source}:/inputs:ro", None, dry_run=True)


@pytest.fixture
def mount_tree(tmp_path, monkeypatch):
    """A mount source whose git listing is scripted, so eligibility is tested without a repository."""
    folder = tmp_path / "mount"
    folder.mkdir()
    (folder / "train.py").write_text("x", encoding="utf-8")
    (folder / ".env").write_text("HF_TOKEN=secret", encoding="utf-8")
    (folder / ".env.local").write_text("HF_TOKEN=secret", encoding="utf-8")
    nested = folder / "pkg"
    nested.mkdir()
    (nested / "mod.py").write_text("y", encoding="utf-8")
    (folder / "link.py").symlink_to(folder / "train.py")
    listing = "train.py\0.env\0.env.local\0pkg/mod.py\0link.py\0missing.py\0"
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: listing.encode())
    return folder


def test_prepare_volumes_drops_secrets_symlinks_and_absent_files(mount_tree):
    volumes = runner.prepare_volumes(f"{mount_tree}:/inputs:ro", None, dry_run=True)
    assert len(volumes) == 2
    assert volumes[1].mount_path == "/inputs"
    assert volumes[1].read_only is True
    assert volumes[1].path.startswith("job-inputs/")


def test_prepare_volumes_uploads_only_eligible_files(mount_tree, monkeypatch):
    uploaded = []

    class _Api:
        def __init__(self, token=None):
            self.token = token

        def bucket_info(self, bucket):
            return SimpleNamespace(private=True)

        def batch_bucket_files(self, bucket, add):
            uploaded.append((bucket, add))

    monkeypatch.setattr(runner, "HfApi", _Api)
    runner.prepare_volumes(f"{mount_tree}:/inputs:ro", PRIMARY_TOKEN, dry_run=False)
    bucket, files = uploaded[0]
    assert bucket == runner.BUCKET
    assert sorted(source.name for source, _ in files) == ["mod.py", "train.py"]
    assert all(target.startswith("job-inputs/") for _, target in files)


def test_prepare_volumes_refuses_a_mount_with_no_eligible_file(tmp_path, monkeypatch):
    folder = tmp_path / "only_secrets"
    folder.mkdir()
    (folder / ".env").write_text("HF_TOKEN=secret", encoding="utf-8")
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: b".env\0")
    with pytest.raises(ValueError, match="no eligible files"):
        runner.prepare_volumes(f"{folder}:/inputs:ro", None, dry_run=True)


def test_prepare_volumes_refuses_a_public_bucket(monkeypatch):
    class _Api:
        def __init__(self, token=None):
            self.token = token

        def bucket_info(self, bucket):
            return SimpleNamespace(private=False)

    monkeypatch.setattr(runner, "HfApi", _Api)
    with pytest.raises(ValueError, match="require a private bucket"):
        runner.prepare_volumes(None, PRIMARY_TOKEN, dry_run=False)


def _args(**overrides):
    fields = {
        "name": "smoke",
        "flavor": "h200",
        "timeout": "1h",
        "cmd": "python scripts/training/sft.py config.yaml",
        "mount_local": None,
        "dry_run": False,
        "failover": True,
    }
    fields.update(overrides)
    return argparse.Namespace(**fields)


def test_supervise_dry_run_returns_the_spec_without_a_token(monkeypatch):
    monkeypatch.setattr(runner, "load_env", dict)

    def refuse(*args, **kwargs):
        raise AssertionError("a dry run must not reach the Hub")

    monkeypatch.setattr(runner, "HfApi", refuse)
    spec = runner.supervise(_args(dry_run=True, name="preflight", flavor="h200x2", timeout="2h", failover=False))
    assert spec == {
        "status": "dry_run",
        "name": "preflight",
        "account": runner.PRIMARY,
        "image": runner.IMAGE,
        "flavor": "h200x2",
        "timeout": "2h",
        "failover": False,
        "mounts": ["/outputs"],
    }


def test_supervise_dry_run_lists_a_local_mount(monkeypatch, mount_tree):
    monkeypatch.setattr(runner, "load_env", dict)
    spec = runner.supervise(_args(dry_run=True, mount_local=f"{mount_tree}:/inputs:ro"))
    assert spec["mounts"] == ["/outputs", "/inputs"]


def test_supervise_refuses_a_literal_secret_in_the_command(monkeypatch):
    monkeypatch.setattr(runner, "load_env", lambda: {"HF_TOKEN": PRIMARY_TOKEN})
    with pytest.raises(ValueError, match="environment variable references"):
        runner.supervise(_args(cmd=f"echo {PRIMARY_TOKEN}"))


def test_supervise_refuses_to_submit_without_a_primary_token(monkeypatch):
    monkeypatch.setattr(runner, "load_env", dict)
    with pytest.raises(ValueError, match="Set HF_TOKEN"):
        runner.supervise(_args())


# ---------------------------------------------------------------------------
# hf_job_runner -- supervision, failover routing and the ledger


def _http_response(status_code):
    response = requests.Response()
    response.status_code = status_code
    return response


def _fake_api(state):
    """An HfApi stand-in: scripted run_job outcomes, recorded calls, one h200 hourly rate."""

    class _Api:
        def __init__(self, token=None):
            self.token = token

        def bucket_info(self, bucket):
            state["bucket_info"].append((self.token, bucket))
            status = state["bucket_status"].get((self.token, bucket))
            if status is not None:
                raise HfHubHTTPError(f"HTTP {status}", response=_http_response(status))
            return SimpleNamespace(private=state["private"])

        def run_job(self, **kwargs):
            index = len(state["run_job"])
            state["run_job"].append((self.token, kwargs))
            outcome = state["outcomes"][index]
            if isinstance(outcome, Exception):
                raise outcome
            return SimpleNamespace(id=outcome)

        def list_jobs_hardware(self):
            return [SimpleNamespace(name="h200", unit_label="hour", unit_cost_usd=5.0)]

        def list_jobs(self, **kwargs):
            state["list_jobs"].append(kwargs)
            if state["list_jobs_error"] is not None:
                raise state["list_jobs_error"]
            return iter([])

    return _Api


@pytest.fixture
def job_env(tmp_path, monkeypatch):
    """A supervised run with no network, no git and no writes outside tmp_path."""
    runs = tmp_path / "runs"
    state = {
        "settings": {"HF_TOKEN": PRIMARY_TOKEN, "HF_TOKEN_SECONDARY": SECONDARY_TOKEN},
        "outcomes": ["job-1"],
        "stages": [("COMPLETED", "", 3600.0)],
        "run_job": [],
        "bucket_info": [],
        "list_jobs": [],
        "list_jobs_error": None,
        "bucket_status": {},
        "private": True,
    }
    monkeypatch.setattr(runner, "RUNS", runs)
    monkeypatch.setattr(env_utils, "RUNS", runs)
    monkeypatch.setattr(runner, "load_env", lambda: state["settings"])
    monkeypatch.setattr(runner, "HfApi", _fake_api(state))
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "c0ffee1234567890\n")
    monkeypatch.setattr(runner, "_hf_read", lambda *a, **k: "nvcc fatal: unsupported gpu architecture")
    monkeypatch.setattr(runner, "_wait", lambda *a, **k: state["stages"].pop(0))
    state["runs"] = runs
    return state


def _ledger(runs):
    return [json.loads(line) for line in (runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]


def _jobs(runs):
    return [json.loads(line) for line in (runs / "jobs.jsonl").read_text(encoding="utf-8").splitlines()]


def test_a_completed_run_writes_one_job_pair_and_one_ledger_record(job_env):
    result = runner.supervise(_args())
    assert result["status"] == "COMPLETED"
    assert result["diagnosis"] is None
    assert result["account"] == runner.PRIMARY
    assert result["usd_est"] == pytest.approx(5.0)
    assert result["commit"] == "c0ffee1234567890"
    assert [entry["status"] for entry in _jobs(job_env["runs"])] == ["submitted", "COMPLETED"]
    ledger = _ledger(job_env["runs"])
    assert len(ledger) == 1
    assert ledger[0]["provider"] == "hf_jobs"
    assert ledger[0]["account"] == runner.PRIMARY
    assert ledger[0]["stage"] == "smoke"
    assert ledger[0]["split"] is None
    assert ledger[0]["metrics"] == {"job_id": "job-1", "status": "COMPLETED", "diagnosis": None}


def test_the_container_always_receive_the_primary_hub_token(job_env):
    runner.supervise(_args())
    _, kwargs = job_env["run_job"][0]
    assert kwargs["secrets"] == {"HF_TOKEN": PRIMARY_TOKEN}
    assert kwargs["namespace"] == runner.PRIMARY
    assert kwargs["image"] == runner.IMAGE
    assert kwargs["volumes"][0].source == "prathameshk421/halo-runs"
    assert kwargs["command"][0:2] == ["bash", "-lc"]
    assert "cd /workspace" in kwargs["command"][2]


def test_tokenizer_parallelism_is_a_public_boolean_setting():
    assert runner.redact("--enable-thinking false", {"TOKENIZERS_PARALLELISM": "false"}) == "--enable-thinking false"


def test_runner_passes_selected_image_to_hf(job_env):
    image = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    result = runner.supervise(_args(image=image))
    assert result["image"] == image
    assert job_env["run_job"][0][1]["image"] == image


def test_a_failed_run_keeps_its_redacted_log(job_env):
    job_env["settings"]["NEBIUS_API_KEY"] = "nb-super-secret"
    job_env["stages"] = [("ERROR", "nb-super-secret rejected by nvcc", 60.0)]
    result = runner.supervise(_args())
    assert result["diagnosis"] == "code_or_configuration"
    assert "nb-super-secret" not in result["log_tail"]
    assert "[redacted]" in result["log_tail"]
    written = Path(result["log"]).read_text(encoding="utf-8")
    assert "nb-super-secret" not in written
    assert "nvcc fatal" in written


def test_an_unmeasurable_duration_leaves_the_cost_null(job_env):
    job_env["stages"] = [("COMPLETED", "", None)]
    result = runner.supervise(_args())
    assert result["usd_est"] is None
    assert _ledger(job_env["runs"])[0]["usd_est"] is None


def test_billing_failover_moves_to_the_secondary_account_and_bucket(job_env):
    job_env["outcomes"] = ["job-primary", "job-secondary"]
    job_env["stages"] = [
        ("ERROR", "Payment required: insufficient credits", 3600.0),
        ("COMPLETED", "", 1800.0),
    ]
    job_env["bucket_status"][(SECONDARY_TOKEN, runner.BUCKET)] = 404
    result = runner.supervise(_args())
    assert result["status"] == "COMPLETED"
    assert result["account"] == runner.SECONDARY == "aarush323"
    assert result["usd_est"] == pytest.approx(2.5)
    first, second = job_env["run_job"]
    assert first[1]["namespace"] == runner.PRIMARY
    assert first[1]["volumes"][0].source == "prathameshk421/halo-runs"
    assert second[0] == SECONDARY_TOKEN
    assert second[1]["namespace"] == runner.SECONDARY
    assert second[1]["volumes"][0].source == "aarush323/halo-runs"
    assert second[1]["secrets"] == {"HF_TOKEN": PRIMARY_TOKEN}
    assert [entry["account"] for entry in _ledger(job_env["runs"])] == [runner.PRIMARY, runner.SECONDARY]
    assert result["outputs"] == "hf://buckets/aarush323/halo-runs"


def test_failover_keeps_the_primary_bucket_when_the_secondary_can_read_it(job_env):
    job_env["outcomes"] = ["job-primary", "job-secondary"]
    job_env["stages"] = [("ERROR", "out of credits", 60.0), ("COMPLETED", "", 60.0)]
    runner.supervise(_args())
    assert job_env["run_job"][1][1]["volumes"][0].source == "prathameshk421/halo-runs"


@pytest.mark.parametrize("status", [401, 403, 404])
def test_failover_rebuilds_volumes_on_any_authorization_refusal(job_env, status):
    job_env["outcomes"] = ["job-primary", "job-secondary"]
    job_env["stages"] = [("ERROR", "insufficient funds", 60.0), ("COMPLETED", "", 60.0)]
    job_env["bucket_status"][(SECONDARY_TOKEN, runner.BUCKET)] = status
    runner.supervise(_args())
    assert job_env["run_job"][1][1]["volumes"][0].source == "aarush323/halo-runs"


def test_failover_reraises_a_non_authorization_hub_error(job_env):
    job_env["stages"] = [("ERROR", "Payment required", 60.0)]
    job_env["bucket_status"][(SECONDARY_TOKEN, runner.BUCKET)] = 500
    with pytest.raises(HfHubHTTPError):
        runner.supervise(_args())


def test_no_failover_stops_on_the_primary_billing_refusal(job_env):
    job_env["stages"] = [("ERROR", "Payment required", 60.0)]
    result = runner.supervise(_args(failover=False))
    assert result["account"] == runner.PRIMARY
    assert result["diagnosis"] == "billing"
    assert len(job_env["run_job"]) == 1


def test_failover_without_a_secondary_token_stops_on_the_primary(job_env):
    job_env["settings"] = {"HF_TOKEN": PRIMARY_TOKEN}
    job_env["stages"] = [("ERROR", "Payment required", 60.0)]
    result = runner.supervise(_args())
    assert result["account"] == runner.PRIMARY
    assert len(job_env["run_job"]) == 1


def test_a_billing_refusal_on_the_secondary_does_not_loop(job_env):
    job_env["outcomes"] = ["job-primary", "job-secondary"]
    job_env["stages"] = [("ERROR", "Payment required", 60.0), ("ERROR", "out of credits", 60.0)]
    job_env["bucket_status"][(SECONDARY_TOKEN, runner.BUCKET)] = 404
    result = runner.supervise(_args())
    assert result["account"] == runner.SECONDARY
    assert result["diagnosis"] == "billing"
    assert len(job_env["run_job"]) == 2


def test_a_transient_failure_is_retried_once_on_the_same_account(job_env):
    job_env["outcomes"] = ["job-a", "job-b", "job-c"]
    job_env["stages"] = [
        ("ERROR", "connection reset by peer", 60.0),
        ("ERROR", "503 Service Unavailable", 60.0),
        ("COMPLETED", "", 60.0),
    ]
    result = runner.supervise(_args())
    assert result["status"] == "ERROR"
    assert result["diagnosis"] == "transient"
    assert len(job_env["run_job"]) == 2
    assert all(token == PRIMARY_TOKEN for token, _ in job_env["run_job"])
    assert job_env["run_job"][0][1]["command"] == job_env["run_job"][1][1]["command"]


def test_a_sigbus_retry_disables_dataloader_workers(job_env):
    job_env["outcomes"] = ["job-a", "job-b"]
    job_env["stages"] = [("ERROR", "Bus error (core dumped)", 60.0), ("COMPLETED", "", 60.0)]
    runner.supervise(_args(cmd="python train.py --dataloader_num_workers=4"))
    assert "--dataloader_num_workers=4" in job_env["run_job"][0][1]["command"][2]
    assert "--dataloader_num_workers=4" not in job_env["run_job"][1][1]["command"][2]
    assert "--dataloader_num_workers=0" in job_env["run_job"][1][1]["command"][2]


def test_a_canceled_job_is_diagnosed_as_canceled(job_env):
    job_env["stages"] = [("CANCELED", "", 60.0)]
    result = runner.supervise(_args())
    assert result["diagnosis"] == "canceled"
    assert len(job_env["run_job"]) == 1


def test_an_unreachable_status_endpoint_does_not_claim_the_job_stopped(job_env, monkeypatch):
    def unreachable(*args, **kwargs):
        raise RuntimeError("hf jobs inspect timed out")

    monkeypatch.setattr(runner, "_wait", unreachable)
    result = runner.supervise(_args())
    assert result["status"] == "inspect_error"
    assert "timed out" in result["diagnosis"]
    assert [entry["status"] for entry in _jobs(job_env["runs"])] == ["submitted", "inspect_error"]
    assert not (job_env["runs"] / "ledger.jsonl").exists()


def test_a_transient_submission_error_recovers_the_job_by_label(job_env):
    job_env["outcomes"] = [requests.ConnectionError("connection reset by peer")]
    job_env["list_jobs_error"] = RuntimeError("registry unreachable")
    result = runner.supervise(_args())
    assert result["status"] == "submission_status_unknown"
    assert result["account"] == runner.PRIMARY
    assert "label" in result
    assert job_env["list_jobs"][0]["namespace"] == runner.PRIMARY
    assert "registry unreachable" in result["diagnosis"]


def test_a_permanent_submission_error_is_reported_without_a_wait(job_env):
    job_env["outcomes"] = [ValueError("unknown flavor h999")]
    job_env["stages"] = []
    result = runner.supervise(_args())
    assert result["status"] == "SUBMISSION_ERROR"
    assert result["diagnosis"] == "code_or_configuration"
    assert result["usd_est"] is None
    assert _ledger(job_env["runs"])[0]["metrics"]["job_id"] is None


def test_a_secret_in_a_hub_exception_never_reaches_the_result(job_env):
    job_env["settings"]["NEBIUS_API_KEY"] = "nb-super-secret"
    job_env["outcomes"] = [ValueError("rejected nb-super-secret")]
    job_env["stages"] = []
    result = runner.supervise(_args())
    assert "nb-super-secret" not in json.dumps(result)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("torchrun x.py --dataloader_num_workers=4", "torchrun x.py --dataloader_num_workers=0"),
        ("torchrun x.py --dataloader_num_workers 8", "torchrun x.py --dataloader_num_workers=0"),
        ("python train.py", "python train.py --dataloader_num_workers=0"),
        ("python3 competition/eval_vllm_generate.py", "python3 competition/eval_vllm_generate.py"),
        (
            "torchrun --nproc_per_node=8 sft.py cfg.yaml > /outputs/log.txt 2>&1",
            "torchrun --nproc_per_node=8 sft.py cfg.yaml --dataloader_num_workers=0 > /outputs/log.txt 2>&1",
        ),
        (
            "halo launch sft cfg.yaml -n 1 && rm -rf scratch",
            "halo launch sft cfg.yaml -n 1 --dataloader_num_workers=0 && rm -rf scratch",
        ),
    ],
)
def test_retry_with_no_workers_places_the_flag_before_shell_operators(command, expected):
    """Token order is the contract: the flag must precede a redirect, a pipe or a cleanup step."""
    assert runner._retry_with_no_workers(command).split() == expected.split()


def test_main_returns_zero_for_a_dry_run(monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_env", dict)
    monkeypatch.setattr(
        runner.sys, "argv", ["hf_job_runner.py", "run", "--name", "smoke", "--cmd", "python train.py", "--dry-run"]
    )
    assert runner.main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "dry_run"


def test_main_reports_a_runner_error_without_leaking_a_secret(monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_env", lambda: {"HF_TOKEN": "hf_leakedtoken9999"})

    def explode(args):
        raise ValueError("bad request carrying hf_leakedtoken9999")

    monkeypatch.setattr(runner, "supervise", explode)
    monkeypatch.setattr(runner.sys, "argv", ["hf_job_runner.py", "run", "--name", "smoke", "--cmd", "python train.py"])
    assert runner.main() == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "runner_error"
    assert "hf_leakedtoken9999" not in json.dumps(payload)


def test_the_runner_constants_pin_the_image_and_the_two_accounts():
    assert runner.IMAGE == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert runner.PRIMARY == "prathameshk421"
    assert runner.SECONDARY == "aarush323"
    assert runner.BUCKET == "prathameshk421/halo-runs"
    assert "RUNNING" in runner.ACTIVE
    assert "COMPLETED" in runner.TERMINAL
    assert not runner.ACTIVE & runner.TERMINAL


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
