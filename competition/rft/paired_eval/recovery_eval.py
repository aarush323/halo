"""Recovery-only paired evaluation over the frozen dev batches, in separately launched stages.

Reads the ten materialised ``dev_batch_*.jsonl`` files, proves each row equals the frozen dev record,
and derives the generation and verification commands from the Wave 3B baseline settings. Generation
runs in the vLLM image and verification in the Halo image, as two jobs per batch, so a later batch
never re-generates or re-grades an earlier one. Nothing here launches a job or uploads a byte unless
``--execute`` is passed on the stage that does that work.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import certifi
from huggingface_hub import HfApi

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition.eval_kernels import _prompt, summarize, task_seeds  # noqa: E402
from competition.infra.env_utils import append_ledger, load_env  # noqa: E402
from competition.pipeline.run_wave3b import (  # noqa: E402
    _TASK_PASSES,
    FLAVOR_HOURLY_USD,
    REPO_MOUNT_DST,
    REPO_MOUNT_SPEC,
    VERIFY_IMAGE,
    VLLM_IMAGE,
    check_hf_budget,
    local_hf_home_lines,
    paired_task_test,
    parse_timeout_hours,
    run_hf_job,
)

DEV_GRAPH_PATH = ROOT / "data_cache" / "op_graphs" / "dev.jsonl"
DEV_GRAPH_SHA256 = "bf6d6a5ffccc6e9adf450b0d4b9bfcd817fd6ba4de9c07749313a0bd6039a4d3"
FROZEN_GROUPS_PATH = HERE.parent / "recovery_checkpoint_eval.json"
BASELINE_REPORT_PATH = ROOT / "runs" / "wave3b" / "dev48-vllm-r01-01" / "eval_kernels_base.json"
TEMPLATE_PATH = ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"

PLAN_PATH = HERE / "plan.json"
STATE_PATH = HERE / "state.json"
STAGE_INPUTS_PATH = HERE / "stage_inputs.json"
DRY_RUN_PATH = HERE / "dry_run.json"
HANDOFF_PATH = HERE / "handoff.json"
INPUTS_DIR = HERE / "inputs"
REPORT_DIR = HERE / "reports"
FAILURES_PATH = HERE / "failures.jsonl"

BASE_MODEL = "google/gemma-4-26B-A4B-it"
BASE_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DEFAULT_BUCKET = "prathameshk421/halo-runs"
DEFAULT_REMOTE_PREFIX = "wave3b_recovery_pilot/paired_eval"
DEFAULT_ADAPTER_PATH = "wave3b_recovery_pilot/paired_eval/adapter"
BUCKET_MOUNT_DST = "/outputs"
FLAVOR = "h200"
JOB_NAME_PREFIX = "w3b-recovery"

#: The one arm this driver measures. A base arm, the sentinels and ComputeEval are out of scope.
ARMS = ("recovery",)

#: Read from job 6b12ca09dccc34da944dc5ae's base arm: the settings a paired comparison must reuse.
BASELINE_SETTINGS: dict[str, Any] = {
    "model": BASE_MODEL,
    "seed": 42,
    "dialect": "cuda",
    "enable_thinking": True,
    "max_new_tokens": 16384,
    "max_model_len": 24576,
    "mode": "final_4dist",
    "timing_mode": "hardened",
    "compile_timeout": 45,
    "execution_timeout": 15,
    "arch": "9.0",
    "precompile_workers": 8,
    "precompile_batch_size": 32,
    "samples": 1,
    "turns": 1,
    "engine": "vllm",
}

#: Per-job ceilings. Generation pays one engine load per batch, so its ceiling is the larger one.
GENERATION_TIMEOUT = "15m"
VERIFICATION_TIMEOUT = "10m"
GENERATION_CAP_USD = 15.0
VERIFICATION_CAP_USD = 10.0
RUN_CAP_USD = 25.0
BUDGET_TOTAL_USD = 300.0
RESERVE_FLOOR_USD = 110.0
TIMEOUT_MARGIN_S = 120

#: Fields the driver may read from a prior report. Outcomes and code are deliberately absent.
BASELINE_PROVENANCE_FIELDS = ("task_id", "prompt_sha256", "reference_sha256", "sampling_seed")
REPORT_SETTING_FIELDS = ("seed", "dialect", "enable_thinking", "max_new_tokens", "mode", "timing_mode", "arch")
ACTIVE_STATUSES = frozenset({"submitted", "inspect_error", "submission_status_unknown"})


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_json(payload: object) -> str:
    return _sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write one artifact atomically, so an interrupted stage leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)
    return path


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write rows verbatim, one JSON object per line, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    Path(stream.name).replace(path)
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_state() -> dict[str, Any]:
    if not STATE_PATH.is_file():
        return {"batches": {}, "stages": {}}
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    state.setdefault("batches", {})
    state.setdefault("stages", {})
    return state


def record_state(section: str, key: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Merge one receipt into the state file and return the whole state."""
    state = read_state()
    state[section].setdefault(key, {}).update({**payload, "at": _utc_now()})
    write_json(STATE_PATH, state)
    return state


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


# ---------------------------------------------------------------------------
# Frozen batch inventory and its validation


def batch_paths() -> list[Path]:
    """The ten dev batch files in numeric order, refusing any other name in the directory."""
    paths = sorted(HERE.glob("dev_batch_*.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No dev_batch_*.jsonl under {HERE}")
    names = [path.name for path in paths]
    expected = [f"dev_batch_{index:02d}.jsonl" for index in range(1, len(paths) + 1)]
    if names != expected:
        raise ValueError(f"Dev batches are not a numbered 01..{len(paths)} run: {names}")
    return paths


def load_batches() -> list[dict[str, Any]]:
    """One entry per batch file: its path, digest and rows, in file order."""
    batches = []
    for index, path in enumerate(batch_paths(), 1):
        if "locked" in path.name.lower():
            raise PermissionError(f"Refusing to read the locked split at {path}")
        rows = read_jsonl(path)
        if not rows:
            raise ValueError(f"{path} holds no rows")
        batches.append({"batch": index, "path": path, "sha256": _file_sha256(path), "rows": rows})
    return batches


def load_dev_graph() -> dict[str, dict[str, Any]]:
    """The frozen dev split by task id, after proving the file is the digest the pilot pinned."""
    if not DEV_GRAPH_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen dev split: {DEV_GRAPH_PATH}")
    digest = _file_sha256(DEV_GRAPH_PATH)
    if digest != DEV_GRAPH_SHA256:
        raise ValueError(f"{DEV_GRAPH_PATH} has sha256 {digest}, the pilot pins {DEV_GRAPH_SHA256}")
    return {row["task_id"]: row for row in read_jsonl(DEV_GRAPH_PATH)}


def prompt_digest(row: dict[str, Any]) -> str:
    """The SHA-256 the vLLM generator puts in ``prompt_sha256`` for this row, at dialect cuda."""
    task = {
        "prompt_source": row["prompt_source"],
        "reference_code": row["reference_code"],
        "hidden_test_spec": row.get("hidden_test_spec"),
    }
    return _sha256_bytes(_prompt(task, "cuda").encode())


def sampling_seed(row: dict[str, Any]) -> int:
    """The per-task request seed the vLLM generator draws, wrapped exactly as it wraps it."""
    return task_seeds(BASELINE_SETTINGS["seed"], [{"task_id": row["task_id"]}])[0] % (1 << 63)


def load_baseline_provenance(path: Path = BASELINE_REPORT_PATH) -> dict[str, dict[str, Any]]:
    """Per-task prompt hash and sampling seed from a prior report, with outcomes dropped on read."""
    report = json.loads(path.read_text(encoding="utf-8"))
    provenance = {}
    for row in report.get("tasks", []):
        provenance[row["task_id"]] = {name: row[name] for name in BASELINE_PROVENANCE_FIELDS if name in row}
    return provenance


def validate_inventory(*, baseline_report: Path | None = BASELINE_REPORT_PATH) -> dict[str, Any]:
    """Prove the batches are the frozen dev rows, in the frozen order, with no duplicate task.

    A row that differs from ``data_cache/op_graphs/dev.jsonl`` in any field is a silently edited
    prompt, so the whole record is compared. When a prior report is available its per-task prompt
    digest and request seed must match too, which is what makes a later batch comparable to it.
    """
    dev = load_dev_graph()
    batches = load_batches()
    frozen_groups = json.loads(FROZEN_GROUPS_PATH.read_text(encoding="utf-8"))["batches"]
    problems: list[str] = []
    seen: dict[str, int] = {}
    per_task: dict[str, dict[str, Any]] = {}
    group_ids: list[list[str]] = []

    for entry in batches:
        ids = []
        for row in entry["rows"]:
            task_id = row.get("task_id")
            if not task_id:
                problems.append(f"batch {entry['batch']}: a row has no task_id")
                continue
            if task_id in seen:
                problems.append(f"{task_id}: duplicated in batches {seen[task_id]} and {entry['batch']}")
                continue
            seen[task_id] = entry["batch"]
            if row.get("split") != "dev":
                problems.append(f"{task_id}: split is {row.get('split')!r}, expected 'dev'")
            if task_id not in dev:
                problems.append(f"{task_id}: absent from the frozen dev split")
                continue
            if row != dev[task_id]:
                differing = sorted(
                    key for key in set(row) | set(dev[task_id]) if row.get(key) != dev[task_id].get(key)
                )
                problems.append(f"{task_id}: differs from the frozen dev row on {differing}")
                continue
            ids.append(task_id)
            per_task[task_id] = {
                "batch": entry["batch"],
                "prompt_sha256": prompt_digest(row),
                "reference_sha256": _sha256_bytes(row["reference_code"].encode()),
                "sampling_seed": sampling_seed(row),
                "graph_family_id": row.get("graph_family_id"),
                "bottleneck_class": row.get("bottleneck_class"),
            }
        group_ids.append(ids)

    if group_ids != frozen_groups:
        problems.append("derived batch groups differ from recovery_checkpoint_eval.json")

    baseline_check: dict[str, Any] = {"path": None, "checked": False, "tasks": 0, "mismatches": []}
    if baseline_report is not None and Path(baseline_report).is_file():
        provenance = load_baseline_provenance(Path(baseline_report))
        mismatches = []
        for task_id, task in per_task.items():
            known = provenance.get(task_id)
            if known is None:
                continue
            for name in ("prompt_sha256", "reference_sha256", "sampling_seed"):
                if name in known and known[name] != task[name]:
                    mismatches.append(
                        {"task_id": task_id, "field": name, "baseline": known[name], "derived": task[name]}
                    )
        if mismatches:
            problems.append(f"{len(mismatches)} task(s) disagree with the prior baseline report")
        baseline_check = {
            "path": str(Path(baseline_report)),
            "checked": True,
            "tasks": sum(1 for task_id in per_task if task_id in provenance),
            "mismatches": mismatches,
        }

    if problems:
        raise ValueError("Batch inventory refused:\n  " + "\n  ".join(problems))
    return {
        "task_count": len(per_task),
        "batch_count": len(batches),
        "batch_sizes": [len(ids) for ids in group_ids],
        "dev_graph_sha256": DEV_GRAPH_SHA256,
        "batches": [
            {
                "batch": entry["batch"],
                "path": str(entry["path"].relative_to(ROOT)),
                "sha256": entry["sha256"],
                "tasks": group_ids[entry["batch"] - 1],
            }
            for entry in batches
        ],
        "tasks": per_task,
        "baseline": baseline_check,
    }


def parse_batches(spec: str | None, batch_count: int) -> list[int]:
    """Resolve ``1``, ``1-3`` or ``1,2,5`` into an ordered list of batch numbers, refusing any gap."""
    if spec is None:
        return [1]
    chosen: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Empty batch selector in {spec!r}")
        if "-" in part:
            low, _, high = part.partition("-")
            if not (low.isdigit() and high.isdigit()):
                raise ValueError(f"Batch range {part!r} is not <n>-<n>")
            chosen.update(range(int(low), int(high) + 1))
        elif part.isdigit():
            chosen.add(int(part))
        else:
            raise ValueError(f"Batch selector {part!r} is neither a number nor a range")
    ordered = sorted(chosen)
    bad = [batch for batch in ordered if not 1 <= batch <= batch_count]
    if bad:
        raise ValueError(f"Batches {bad} are outside 1..{batch_count}")
    if ordered != list(range(1, ordered[-1] + 1)):
        raise ValueError(f"Batches {ordered} leave a gap; a cumulative run takes a prefix of 1..n")
    return ordered


# ---------------------------------------------------------------------------
# Identity, paths and the frozen settings digest


def resolve_settings(adapter_bucket_path: str) -> dict[str, Any]:
    """The settings a job runs with: the frozen baseline plus the one arm and the adapter it serves."""
    reject_bucket_path(adapter_bucket_path)
    return {
        **BASELINE_SETTINGS,
        "arm": ARMS[0],
        "adapter_bucket_path": adapter_bucket_path,
        "base_revision": BASE_REVISION,
        "template_sha256": _file_sha256(TEMPLATE_PATH),
        "vllm_image": VLLM_IMAGE,
        "verify_image": VERIFY_IMAGE,
    }


def run_digest(settings: dict[str, Any]) -> str:
    """Eight hex characters naming every artifact of one settings-and-adapter pair."""
    return _sha256_json(settings)[:8]


def reject_bucket_path(path: str) -> None:
    """Refuse anything that is not a bucket-relative posix path under the mounted ``/outputs``."""
    if not path or path.strip() != path:
        raise ValueError("--adapter-bucket-path must be a non-empty path with no surrounding space")
    if path.startswith("/") or path.startswith("~"):
        raise ValueError(f"--adapter-bucket-path must be bucket-relative, got {path!r}")
    parts = Path(path).parts
    if any(part in {"..", "."} for part in parts):
        raise ValueError(f"--adapter-bucket-path must not hold . or .. segments: {path!r}")
    if len(parts) < 2:
        raise ValueError(f"--adapter-bucket-path needs a prefix and a directory, got {path!r}")


def remote_prefix(prefix: str) -> str:
    """Normalise the bucket prefix that holds this run's inputs, outputs and adapter."""
    cleaned = prefix.strip("/")
    if not cleaned or any(part in {"..", "."} for part in Path(cleaned).parts):
        raise ValueError(f"--remote-prefix is not a clean bucket prefix: {prefix!r}")
    return cleaned


def remote_path(prefix: str, *parts: str) -> str:
    return "/".join((remote_prefix(prefix), *parts))


def container_path(prefix: str, *parts: str) -> str:
    return "/".join((BUCKET_MOUNT_DST, remote_prefix(prefix), *parts))


def batch_artifact_names(settings: dict[str, Any]) -> dict[str, str]:
    digest = run_digest(settings)
    return {"candidates": f"candidates_{ARMS[0]}.{digest}.jsonl", "report": f"verify_{ARMS[0]}.{digest}.json"}


# ---------------------------------------------------------------------------
# Commands


def hard_timeout_seconds(timeout: str, margin_s: int = TIMEOUT_MARGIN_S) -> int:
    """Seconds an in-container ``timeout`` guard allows, so a hung stage fails cleanly before the kill."""
    total = int(round(parse_timeout_hours(timeout) * 3600))
    if total <= margin_s * 2:
        raise ValueError(f"Timeout {timeout!r} leaves no room for a {margin_s}s margin")
    return total - margin_s


def build_generation_cmd(
    *,
    prefix: str,
    settings: dict[str, Any],
    problems: str,
    candidates: str,
    timeout: str,
) -> str:
    """One engine load over one batch, writing its candidates file and a digest sidecar."""
    adapter = f"{BUCKET_MOUNT_DST}/{settings['adapter_bucket_path']}"
    command = [
        "python3",
        "competition/eval_vllm_generate.py",
        "--mode",
        "kernels",
        "--model",
        adapter,
        "--problems",
        problems,
        "--output",
        candidates,
        "--seed",
        str(settings["seed"]),
        "--dialect",
        settings["dialect"],
        "--enable-thinking-list",
        "true" if settings["enable_thinking"] else "false",
        "--max-new-tokens",
        str(settings["max_new_tokens"]),
        "--max-model-len",
        str(settings["max_model_len"]),
        "--template",
        "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
    ]
    return "\n".join(
        [
            "set -euo pipefail",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "export PYTHONPATH=/workspace/repo_src",
            *local_hf_home_lines(),
            f'mkdir -p "{Path(candidates).parent}"',
            f'test -f "{adapter}/adapter_config.json"',
            f'test -n "$(ls "{adapter}"/adapter_model*.safetensors 2>/dev/null | head -n 1)"',
            "python3 - <<'PY'\n"
            "from pathlib import Path\n"
            "from huggingface_hub import snapshot_download\n"
            f"base = Path(snapshot_download({settings['model']!r}))\n"
            f"if base.name != {settings['base_revision']!r}:\n"
            "    raise SystemExit(f'Unexpected Gemma base revision: {base.name}')\n"
            "print(f'Verified Gemma base revision: {base.name}')\n"
            "PY",
            "export HF_HUB_OFFLINE=1",
            f"timeout --signal=TERM --kill-after=60s {hard_timeout_seconds(timeout)} \\",
            "  " + shlex.join(command),
            shlex.join(["sha256sum", candidates]) + f" > {candidates}.sha256",
        ]
    )


def build_verification_cmd(
    *,
    settings: dict[str, Any],
    candidates: str,
    report: str,
    timeout: str,
) -> str:
    """One Halo grading job over one batch's candidates, resuming from its own checkpoint sibling."""
    adapter = f"{BUCKET_MOUNT_DST}/{settings['adapter_bucket_path']}"
    command = [
        "python3",
        "competition/eval_kernels.py",
        "--verify-candidates",
        candidates,
        "--model",
        adapter,
        "--output",
        report,
        "--seed",
        str(settings["seed"]),
        "--dialect",
        settings["dialect"],
        "--enable-thinking",
        "true" if settings["enable_thinking"] else "false",
        "--mode",
        settings["mode"],
        "--timing-mode",
        settings["timing_mode"],
        "--max-new-tokens",
        str(settings["max_new_tokens"]),
        "--compile-timeout",
        str(settings["compile_timeout"]),
        "--execution-timeout",
        str(settings["execution_timeout"]),
        "--arch",
        settings["arch"],
        "--precompile-workers",
        str(settings["precompile_workers"]),
        "--precompile-batch-size",
        str(settings["precompile_batch_size"]),
        "--resume",
    ]
    return "\n".join(
        [
            "set -euo pipefail",
            "export PYTHONPATH=/workspace/repo_src",
            f'mkdir -p "{Path(report).parent}"',
            f"timeout --signal=TERM --kill-after=60s {hard_timeout_seconds(timeout)} \\",
            "  " + shlex.join(command),
        ]
    )


def job_spec(
    *,
    stage: str,
    batch: int,
    settings: dict[str, Any],
    timeout: str,
    cmd: str,
) -> dict[str, Any]:
    """One HF Jobs request: a hard platform timeout, one image per stage, and no failover duplicate."""
    digest = run_digest(settings)
    return {
        "name": f"{JOB_NAME_PREFIX}-{stage}-b{batch:02d}-{digest}",
        "flavor": FLAVOR,
        "timeout": timeout,
        "image": settings["vllm_image"] if stage == "generate" else settings["verify_image"],
        "cmd": cmd,
        "mount_local": REPO_MOUNT_SPEC,
        "dry_run": False,
        "failover": False,
    }


def planned_usd(timeout: str, jobs: int = 1) -> float:
    return round(FLAVOR_HOURLY_USD[FLAVOR] * parse_timeout_hours(timeout) * max(1, jobs), 4)


def check_stage_budget(stage: str, planned: float, state: dict[str, Any]) -> dict[str, Any]:
    """Refuse a stage that would break its own ceiling, and refuse a run past the run ceiling."""
    caps = {"generate": GENERATION_CAP_USD, "verify": VERIFICATION_CAP_USD}
    cap = caps[stage]
    spent_stage = sum(
        float(entry[stage].get("usd_est") or 0.0)
        for entry in state["batches"].values()
        if isinstance(entry.get(stage), dict)
    )
    spent_run = sum(
        float(receipt.get("usd_est") or 0.0)
        for entry in state["batches"].values()
        for receipt in entry.values()
        if isinstance(receipt, dict)
    )
    summary = {
        "stage": stage,
        "stage_cap_usd": cap,
        "stage_spent_usd": round(spent_stage, 4),
        "planned_usd": planned,
        "stage_after_launch_usd": round(spent_stage + planned, 4),
        "run_cap_usd": RUN_CAP_USD,
        "run_after_launch_usd": round(spent_run + planned, 4),
    }
    if summary["stage_after_launch_usd"] > cap:
        raise RuntimeError(
            f"{stage} ceiling would break: {summary['stage_after_launch_usd']} > {cap}; "
            "shorten --timeout or take fewer batches"
        )
    if summary["run_after_launch_usd"] > RUN_CAP_USD:
        raise RuntimeError(f"Run ceiling would break: {summary['run_after_launch_usd']} > {RUN_CAP_USD}")
    return summary


def active_jobs() -> list[dict[str, Any]]:
    """Our own jobs the runner recorded but never closed, from runs/jobs.jsonl."""
    path = ROOT / "runs" / "jobs.jsonl"
    if not path.is_file():
        return []
    latest: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        if not str(row.get("name", "")).startswith(JOB_NAME_PREFIX):
            continue
        latest[row.get("id") or row.get("name")] = {**latest.get(row.get("id") or row.get("name"), {}), **row}
    return [row for row in latest.values() if row.get("status") in ACTIVE_STATUSES and row.get("id")]


def reject_duplicate_launch() -> None:
    """A job of ours still running means a relaunch would pay for the same work twice."""
    active = active_jobs()
    if active:
        raise RuntimeError(f"A recovery job is still active: {[row['id'] for row in active]}")


# ---------------------------------------------------------------------------
# Bucket access, only from an executed stage


def bucket_api() -> HfApi:
    """The Hub client for bucket reads and writes, trusting the local CA bundle as the other stages do."""
    bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", bundle)
    token = load_env().get("HF_TOKEN")
    if not token:
        raise ValueError("Set HF_TOKEN to read or write the private bucket")
    return HfApi(token=token)


def bucket_listing(bucket: str, prefix: str) -> set[str]:
    """Remote paths under one prefix; a missing prefix is an empty set, not an error."""
    api = bucket_api()
    try:
        entries = api.list_bucket_tree(bucket, prefix=prefix, recursive=True)
    except Exception as error:  # a first run has no prefix yet
        if "404" in str(error) or "not found" in str(error).lower():
            return set()
        raise
    return {entry.path for entry in entries if getattr(entry, "type", "") == "file"}


def require_private_bucket(bucket: str) -> None:
    api = bucket_api()
    info = api.bucket_info(bucket)
    if not info.private:
        raise ValueError(f"Refusing to stage recovery inputs into a non-private bucket: {bucket}")


def verify_adapter_present(bucket: str, adapter_bucket_path: str) -> dict[str, Any]:
    """Fail loud unless the bucket path holds a PEFT adapter, so no job loads a half adapter."""
    listing = bucket_listing(bucket, adapter_bucket_path.rstrip("/"))
    names = sorted(
        Path(path).name for path in listing if Path(path).parent.as_posix().endswith(adapter_bucket_path.rstrip("/"))
    )
    has_config = "adapter_config.json" in names
    weights = [name for name in names if name.startswith("adapter_model") and name.endswith(".safetensors")]
    if not has_config or not weights:
        raise FileNotFoundError(
            f"Adapter path {adapter_bucket_path!r} in {bucket} holds config={has_config} weights={weights}"
        )
    return {"path": adapter_bucket_path, "files": names}


def upload_inputs(bucket: str, prefix: str, files: list[Path]) -> list[str]:
    """Upload the prepared batch problems and the plan digest, and nothing else."""
    require_private_bucket(bucket)
    api = bucket_api()
    uploaded = []
    for path in files:
        relative = path.relative_to(INPUTS_DIR).as_posix()
        remote = remote_path(prefix, "inputs", relative)
        api.batch_bucket_files(bucket, add=[(path, remote)])
        uploaded.append(remote)
    return uploaded


def pull_artifact(bucket: str, remote: str, local: Path) -> Path:
    api = bucket_api()
    local.parent.mkdir(parents=True, exist_ok=True)
    api.download_bucket_files(bucket, files=[(remote, local)], raise_on_missing_files=True)
    return local


# ---------------------------------------------------------------------------
# Local preparation


def prepare_inputs(plan: dict[str, Any]) -> list[Path]:
    """Write one problems file per frozen batch, plus an index, all byte-identical to the frozen rows.

    Every batch is written, not only the selected one, so a later ``stage-inputs`` of a new batch needs
    no new plan and no new generation of earlier batches.
    """
    written = []
    for entry in plan["inventory"]["batches"]:
        rows = read_jsonl(ROOT / entry["path"])
        path = INPUTS_DIR / f"batch{entry['batch']:02d}.jsonl"
        write_jsonl(path, rows)
        digest = _file_sha256(path)
        if digest != entry["sha256"]:
            raise ValueError(f"{path} does not reproduce {entry['path']}: {digest} != {entry['sha256']}")
        written.append(path)
    index = {
        "artifact": "wave3b-recovery-paired-eval-inputs-v1",
        "created_at": _utc_now(),
        "dev_graph_sha256": plan["inventory"]["dev_graph_sha256"],
        "batches": [
            {
                "batch": entry["batch"],
                "file": f"batch{entry['batch']:02d}.jsonl",
                "tasks": entry["tasks"],
                "sha256": entry["sha256"],
            }
            for entry in plan["inventory"]["batches"]
        ],
    }
    written.append(write_json(INPUTS_DIR / "index.json", index))
    return written


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Everything a coordinator needs: inventory proof, frozen settings, paths, commands, ceilings."""
    settings = resolve_settings(args.adapter_bucket_path)
    baseline = getattr(args, "baseline_report", BASELINE_REPORT_PATH)
    inventory = validate_inventory(baseline_report=None if getattr(args, "no_baseline_check", False) else baseline)
    batches = parse_batches(args.batches, inventory["batch_count"])
    names = batch_artifact_names(settings)
    prefix = remote_prefix(args.remote_prefix)
    digest = run_digest(settings)
    generation_timeout = getattr(args, "generation_timeout", GENERATION_TIMEOUT)
    verification_timeout = getattr(args, "verification_timeout", VERIFICATION_TIMEOUT)

    jobs = []
    for batch in range(1, inventory["batch_count"] + 1):
        problems = container_path(prefix, "inputs", f"batch{batch:02d}.jsonl")
        candidates = container_path(prefix, "outputs", f"batch{batch:02d}", names["candidates"])
        report = container_path(prefix, "outputs", f"batch{batch:02d}", names["report"])
        jobs.append(
            {
                "batch": batch,
                "generate": job_spec(
                    stage="generate",
                    batch=batch,
                    settings=settings,
                    timeout=generation_timeout,
                    cmd=build_generation_cmd(
                        prefix=prefix,
                        settings=settings,
                        problems=problems,
                        candidates=candidates,
                        timeout=generation_timeout,
                    ),
                ),
                "verify": job_spec(
                    stage="verify",
                    batch=batch,
                    settings=settings,
                    timeout=verification_timeout,
                    cmd=build_verification_cmd(
                        settings=settings,
                        candidates=candidates,
                        report=report,
                        timeout=verification_timeout,
                    ),
                ),
                "remote": {
                    "candidates": remote_path(prefix, "outputs", f"batch{batch:02d}", names["candidates"]),
                    "report": remote_path(prefix, "outputs", f"batch{batch:02d}", names["report"]),
                },
                "container": {"problems": problems, "candidates": candidates, "report": report},
            }
        )

    return {
        "artifact": "wave3b-recovery-paired-eval-plan-v1",
        "created_at": _utc_now(),
        "commit": git_head(),
        "arm": ARMS[0],
        "run_digest": digest,
        "batches": batches,
        "selected_tasks": [
            task for entry in inventory["batches"] if entry["batch"] in batches for task in entry["tasks"]
        ],
        "inventory": inventory,
        "settings": settings,
        "images": {"generate": VLLM_IMAGE, "verify": VERIFY_IMAGE},
        "bucket": {
            "id": args.bucket,
            "prefix": prefix,
            "mount": BUCKET_MOUNT_DST,
            "repo_mount": {"spec": REPO_MOUNT_SPEC, "dst": REPO_MOUNT_DST},
        },
        "adapter": {
            "bucket_path": args.adapter_bucket_path,
            "container_path": f"{BUCKET_MOUNT_DST}/{args.adapter_bucket_path}",
            "hub_repo": None,
        },
        "jobs": jobs,
        "budget": {
            "flavor": FLAVOR,
            "generation_timeout": generation_timeout,
            "verification_timeout": verification_timeout,
            "generation_planned_usd": planned_usd(generation_timeout, len(batches)),
            "verification_planned_usd": planned_usd(verification_timeout, len(batches)),
            "generation_cap_usd": GENERATION_CAP_USD,
            "verification_cap_usd": VERIFICATION_CAP_USD,
            "run_cap_usd": RUN_CAP_USD,
            "reserve_floor_usd": RESERVE_FLOOR_USD,
            "budget_total_usd": BUDGET_TOTAL_USD,
        },
    }


# ---------------------------------------------------------------------------
# Stages


def load_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Read the plan on disk and refuse any override that disagrees with what it froze.

    A stage that quietly ran under a different bucket, prefix or adapter than the plan recorded would
    write artifacts the next stage never finds, so every override must match the plan or the stage stops.
    """
    if not PLAN_PATH.is_file():
        raise FileNotFoundError(f"No plan at {PLAN_PATH}; run `plan` first")
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if plan.get("artifact") != "wave3b-recovery-paired-eval-plan-v1":
        raise ValueError(f"{PLAN_PATH} is not a recovery paired-eval plan")
    frozen = plan["settings"]
    if run_digest(frozen) != plan["run_digest"]:
        raise ValueError(f"{PLAN_PATH} does not match its own run_digest; rebuild it with `plan`")
    overrides = {
        "bucket": (getattr(args, "bucket", None), plan["bucket"]["id"]),
        "remote_prefix": (getattr(args, "remote_prefix", None), plan["bucket"]["prefix"]),
        "adapter_bucket_path": (getattr(args, "adapter_bucket_path", None), plan["adapter"]["bucket_path"]),
    }
    for name, (given, recorded) in overrides.items():
        if given is not None and given != recorded:
            raise ValueError(f"--{name.replace('_', '-')}={given!r} disagrees with the plan's {recorded!r}")
    return plan


def cmd_plan(args: argparse.Namespace) -> int:
    """Validate the frozen batches, write the plan and the prepared inputs, and never touch the network."""
    plan = build_plan(args)
    write_json(PLAN_PATH, plan)
    prepare_inputs(plan)
    payload = {
        "status": "planned",
        "plan": str(PLAN_PATH),
        "run_digest": plan["run_digest"],
        "batches": plan["batches"],
        "tasks": len(plan["selected_tasks"]),
        "baseline_checked": plan["inventory"]["baseline"]["checked"],
        "baseline_tasks": plan["inventory"]["baseline"]["tasks"],
        "inputs": str(INPUTS_DIR),
        "budget": plan["budget"],
    }
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


def cmd_stage_inputs(args: argparse.Namespace) -> int:
    """Upload the prepared batch problems to the private bucket, only when ``--execute`` is given."""
    plan = load_plan(args)
    batches = parse_batches(args.batches, plan["inventory"]["batch_count"])
    if not args.execute:
        payload = {
            "status": "dry_run",
            "would_upload": [
                remote_path(plan["bucket"]["prefix"], "inputs", f"batch{batch:02d}.jsonl") for batch in batches
            ],
            "bucket": plan["bucket"]["id"],
            "note": "nothing was uploaded; pass --execute to stage these inputs",
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0
    files = [INPUTS_DIR / f"batch{batch:02d}.jsonl" for batch in batches]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Run `plan` first; missing prepared inputs {missing}")
    files.append(INPUTS_DIR / "index.json")
    uploaded = upload_inputs(plan["bucket"]["id"], plan["bucket"]["prefix"], files)
    receipt = {"status": "staged", "at": _utc_now(), "bucket": plan["bucket"]["id"], "uploaded": uploaded}
    write_json(STAGE_INPUTS_PATH, receipt)
    sys.stdout.write(json.dumps(receipt, indent=2) + "\n")
    return 0


def _stage(args: argparse.Namespace, stage: str) -> int:
    """Shared body of the generate and verify stages: skip what exists, launch only what is missing."""
    plan = load_plan(args)
    batch_count = plan["inventory"]["batch_count"]
    batches = parse_batches(args.batches, batch_count)
    jobs_by_batch = {job["batch"]: job for job in plan["jobs"]}
    # The plan froze each job's timeout, so both the ledger estimate and the submission use that one;
    # a CLI override the plan did not record cannot make the estimate disagree with the request.
    key = "generation_timeout" if stage == "generate" else "verification_timeout"
    flag = getattr(args, key, None)
    if flag is not None and flag != plan["budget"][key]:
        raise ValueError(f"--{key.replace('_', '-')}={flag!r} disagrees with the plan's {plan['budget'][key]!r}")
    timeout = plan["budget"][key]

    existing = bucket_listing(args.bucket, remote_path(plan["bucket"]["prefix"], "outputs")) if args.execute else set()
    pending = []
    for batch in batches:
        job = jobs_by_batch.get(batch)
        if job is None:
            raise ValueError(f"Batch {batch} is absent from {PLAN_PATH}; rebuild the plan for this range")
        remote = job["remote"]["candidates" if stage == "generate" else "report"]
        if remote in existing:
            continue
        pending.append(job)

    if not pending:
        sys.stdout.write(
            json.dumps({"status": "already-complete", "stage": stage, "batches": batches}, indent=2) + "\n"
        )
        return 0

    state = read_state()
    budget = check_stage_budget(stage, planned_usd(timeout, len(pending)), state)
    if args.execute:
        check_hf_budget(
            FLAVOR, timeout, budget_total=BUDGET_TOTAL_USD, reserve_floor=RESERVE_FLOOR_USD, job_count=len(pending)
        )
        reject_duplicate_launch()
        if stage == "generate":
            verify_adapter_present(args.bucket, plan["adapter"]["bucket_path"])
        else:
            missing = [job["remote"]["candidates"] for job in pending if job["remote"]["candidates"] not in existing]
            if missing:
                raise FileNotFoundError(f"Generate these batches first; their candidates are missing: {missing}")

    if not args.execute:
        payload = {
            "status": "dry_run",
            "stage": stage,
            "batches": [job["batch"] for job in pending],
            "budget": budget,
            "jobs": [jobs_by_batch[job["batch"]][stage] for job in pending],
            "note": "nothing was launched; pass --execute to submit these jobs",
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    results = []
    for job in pending:
        spec = job[stage]
        result = run_hf_job(**spec)
        record = {
            "job_id": result.get("id"),
            "status": result.get("status"),
            "diagnosis": result.get("diagnosis"),
            "running_secs": result.get("running_secs"),
            "usd_est": result.get("usd_est"),
            "image": spec["image"],
            "timeout": spec["timeout"],
            "remote": job["remote"]["candidates" if stage == "generate" else "report"],
        }
        record_state("batches", str(job["batch"]), {stage: record})
        append_ledger(
            {
                "provider": "hf_jobs",
                "account": result.get("account"),
                "usd_est": None,
                "stage": f"{JOB_NAME_PREFIX}-{stage}",
                "commit": git_head(),
                "split": f"dev_batch_{job['batch']:02d}",
                "metrics": {"job_id": record["job_id"], "status": record["status"], "cost_logged_by_runner": True},
            }
        )
        results.append({"batch": job["batch"], **record})
        if result.get("status") != "COMPLETED":
            sys.stdout.write(json.dumps({"status": "failed", "stage": stage, "results": results}, indent=2) + "\n")
            return 2
    sys.stdout.write(json.dumps({"status": "completed", "stage": stage, "results": results}, indent=2) + "\n")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    """Generate candidates for the missing batches only."""
    return _stage(args, "generate")


def cmd_verify(args: argparse.Namespace) -> int:
    """Grade the missing batches only, resuming each report from its own checkpoint."""
    return _stage(args, "verify")


def validate_report(report: dict[str, Any], *, batch: int, expected: list[str]) -> list[dict[str, Any]]:
    """Prove one pulled report scored every task of its batch once, under the frozen settings."""
    settings = report.get("settings", {})
    drift = {
        name: {"expected": BASELINE_SETTINGS[name], "found": settings.get(name)}
        for name in REPORT_SETTING_FIELDS
        if settings.get(name) != BASELINE_SETTINGS[name]
    }
    if drift:
        raise ValueError(f"batch {batch}: report settings drifted from the frozen baseline: {drift}")
    rows = report.get("tasks", [])
    ids = [row.get("task_id") for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"batch {batch}: report repeats a task id")
    if sorted(ids) != sorted(expected):
        missing = sorted(set(expected) - set(ids))
        extra = sorted(set(ids) - set(expected))
        raise ValueError(f"batch {batch}: report does not cover its batch (missing={missing}, extra={extra})")
    if int(settings.get("verified_rows", len(rows))) != len(rows):
        raise ValueError(f"batch {batch}: report claims {settings['verified_rows']} rows and holds {len(rows)}")
    return rows


def failure_of(row: dict[str, Any]) -> dict[str, Any]:
    """Every non-passing row, kept whole: a failure is a result, not a row to drop."""
    if row.get("correct") and not row.get("EPISODE_INVALID"):
        return {}
    return {
        "task_id": row.get("task_id"),
        "graph_family_id": row.get("graph_family_id"),
        "compiled": bool(row.get("compiled")),
        "correct": bool(row.get("correct")),
        "episode_invalid": bool(row.get("EPISODE_INVALID")),
        "phase": row.get("phase"),
        "error": row.get("error"),
        "extract_status": row.get("extract_status"),
        "hidden_cases": row.get("hidden_cases"),
        "candidate_sha256": row.get("candidate_sha256"),
    }


def metric_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A copy safe for ``summarize``: a null speedup counts as no measurement, never as a pass."""
    return [row if row.get("speedup") is not None else {**row, "speedup": 0} for row in rows]


def compare_to_base(rows):
    expected_hash = json.loads((HERE / "decision_before_training.json").read_text())["complete_eval_sha256"]["on"]
    if _file_sha256(BASELINE_REPORT_PATH) != expected_hash:
        raise ValueError("Saved thinking-on baseline differs from preregistration")
    archive = {r["task_id"]: r for r in json.loads(BASELINE_REPORT_PATH.read_text())["tasks"]}
    base = [archive[r["task_id"]] for r in rows]
    for reference, candidate in zip(base, rows, strict=True):
        if any(
            candidate.get(field) != reference[field]
            for field in ("prompt_sha256", "reference_sha256", "sampling_seed")
        ):
            raise ValueError(f"Paired prompt, reference or seed differs for {reference['task_id']}")
    results = {}
    for name, passes in _TASK_PASSES.items():
        pair = paired_task_test(base, rows, passes)
        results[name] = {
            **pair,
            "net": pair["improved"] - pair["regressed"],
            "base": sum(map(passes, base)),
            "candidate": sum(map(passes, rows)),
        }
    invalid = [
        r["task_id"] for r, b in zip(rows, base, strict=True) if r.get("EPISODE_INVALID") or b.get("EPISODE_INVALID")
    ]
    generation = {}
    for arm, records in (("base", base), ("candidate", rows)):
        lengths = []
        for rec in records:
            raw = rec.get("raw_completion") or ""
            _, marker, rest = raw.partition("<|channel>thought\n")
            lengths.append(len(rest.partition("<channel|>")[0].strip()) if marker else 0)
        tokens = [rec["generated_tokens"] for rec in records if isinstance(rec.get("generated_tokens"), int)]
        generation[arm] = {
            "compiled": sum(bool(rec.get("compiled")) for rec in records),
            "extracted": sum(rec.get("extract_status") == "ok" for rec in records),
            "nonempty_thoughts": sum(length > 0 for length in lengths),
            "median_thought_characters": statistics.median(lengths),
            "median_generated_tokens": statistics.median(tokens) if tokens else None,
            "token_cap_hits": sum(bool(rec.get("hit_max_new_tokens")) for rec in records),
        }
    return {
        "metrics": results,
        "generation": generation,
        "invalid_pairs": invalid,
        "complete_valid_comparison": not invalid,
    }


def cmd_report(args: argparse.Namespace) -> int:
    """Merge the selected batches' reports and recompute cumulative metrics, grading nothing.

    ``--execute`` pulls each report from the bucket first; without it the reports already on disk are
    used, so a local re-scoring never needs the network and never invents a missing batch.
    """
    plan = load_plan(args)
    names = batch_artifact_names(plan["settings"])
    batches = parse_batches(args.batches, plan["inventory"]["batch_count"])
    by_task = dict(plan["inventory"]["tasks"])
    expected_by_batch = {
        entry["batch"]: entry["tasks"] for entry in plan["inventory"]["batches"] if entry["batch"] in batches
    }

    merged: dict[str, dict[str, Any]] = {}
    per_batch: dict[str, Any] = {}
    for batch in batches:
        remote = remote_path(plan["bucket"]["prefix"], "outputs", f"batch{batch:02d}", names["report"])
        local = REPORT_DIR / f"batch{batch:02d}" / names["report"]
        if args.execute:
            pull_artifact(args.bucket, remote, local)
        elif not local.is_file():
            raise FileNotFoundError(f"Missing local report {local}; pass --execute to pull {remote}")
        report = json.loads(local.read_text(encoding="utf-8"))
        rows = validate_report(report, batch=batch, expected=expected_by_batch[batch])
        for row in rows:
            provenance = by_task.get(row["task_id"], {})
            merged[row["task_id"]] = {
                **row,
                "graph_family_id": row.get("graph_family_id") or provenance.get("graph_family_id"),
                "bottleneck_class": provenance.get("bottleneck_class"),
            }
        per_batch[str(batch)] = {"metrics": report.get("metrics", {}), "tasks": len(rows)}

    expected_ids = [task for batch in batches for task in expected_by_batch[batch]]
    missing = sorted(set(expected_ids) - set(merged))
    if missing:
        raise ValueError(f"Cumulative report is missing {len(missing)} task(s): {missing[:5]}")
    ordered = [merged[task] for task in expected_ids]

    failures = [entry for entry in (failure_of(row) for row in ordered) if entry]
    write_jsonl(FAILURES_PATH, failures)
    cumulative = summarize(metric_rows(ordered), BASELINE_SETTINGS["seed"])
    payload = {
        "artifact": "wave3b-recovery-paired-eval-report-v1",
        "created_at": _utc_now(),
        "commit": git_head(),
        "run_digest": plan["run_digest"],
        "arm": plan["arm"],
        "adapter": plan["adapter"],
        "batches": batches,
        "settings": BASELINE_SETTINGS,
        "metrics": cumulative,
        "paired_against_thinking_base": compare_to_base(ordered),
        "per_batch": per_batch,
        "failures": {
            "count": len(failures),
            "compiled_false": sum(1 for entry in failures if not entry["compiled"]),
            "correct_false": sum(1 for entry in failures if not entry["correct"]),
            "episode_invalid": sum(1 for entry in failures if entry["episode_invalid"]),
            "by_bottleneck_class": _count_by(ordered, failures, "bottleneck_class"),
            "path": str(FAILURES_PATH),
        },
        "retained_tasks": len(ordered),
    }
    write_json(REPORT_DIR / f"cumulative_b{batches[0]:02d}-b{batches[-1]:02d}.json", payload)
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


def _count_by(rows: list[dict[str, Any]], failures: list[dict[str, Any]], field: str) -> dict[str, Any]:
    """Failures per class next to the total, so a class that fails everywhere is visible."""
    totals: dict[str, int] = {}
    for row in rows:
        key = str(row.get(field) or "unknown")
        totals[key] = totals.get(key, 0) + 1
    failed: dict[str, int] = {}
    for entry in failures:
        match = next((row for row in rows if row.get("task_id") == entry["task_id"]), None)
        key = str((match or {}).get(field) or "unknown")
        failed[key] = failed.get(key, 0) + 1
    return {key: {"tasks": totals[key], "failed": failed.get(key, 0)} for key in sorted(totals)}


def cmd_status(args: argparse.Namespace) -> int:
    """What the local receipts and the bucket already hold, without launching or uploading anything."""
    plan = load_plan(args)
    names = batch_artifact_names(plan["settings"])
    existing = bucket_listing(args.bucket, remote_path(plan["bucket"]["prefix"], "outputs")) if args.execute else set()
    rows = []
    for entry in plan["inventory"]["batches"]:
        batch = entry["batch"]
        rows.append(
            {
                "batch": batch,
                "tasks": len(entry["tasks"]),
                "candidates": remote_path(
                    plan["bucket"]["prefix"], "outputs", f"batch{batch:02d}", names["candidates"]
                )
                in existing,
                "report": remote_path(plan["bucket"]["prefix"], "outputs", f"batch{batch:02d}", names["report"])
                in existing,
            }
        )
    payload = {
        "status": "status",
        "bucket_checked": bool(args.execute),
        "run_digest": plan["run_digest"],
        "batches": rows,
    }
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


def cmd_handoff(args: argparse.Namespace) -> int:
    """Write the exact commands a coordinator runs, in order, with the ceilings they are gated by.

    The plan is rebuilt here rather than only read, so the first handoff of a run needs no earlier
    command and a stale plan on disk cannot be quoted back as if it were the current one.
    """
    if args.adapter_bucket_path is None:
        args.adapter_bucket_path = DEFAULT_ADAPTER_PATH
    plan = build_plan(args)
    write_json(PLAN_PATH, plan)
    prepare_inputs(plan)
    batches = parse_batches(args.batches, plan["inventory"]["batch_count"])
    python = f"python3 {Path(__file__).relative_to(ROOT)}"
    adapter = plan["adapter"]["bucket_path"]
    lines = [f"{python} plan --batches {_batch_spec(batches)} --adapter-bucket-path {adapter}"]
    lines.append(f"{python} stage-inputs --batches {_batch_spec(batches)} --execute")
    lines.extend(f"{python} {stage} --batches {_batch_spec(batches)} --execute" for stage in ("generate", "verify"))
    lines.append(f"{python} report --batches {_batch_spec(batches)} --execute")
    payload = {
        "artifact": "wave3b-recovery-paired-eval-handoff-v1",
        "created_at": _utc_now(),
        "commit": git_head(),
        "run_digest": plan["run_digest"],
        "batches": batches,
        "cumulative": len(batches) > 1,
        "tasks": sum(len(entry["tasks"]) for entry in plan["inventory"]["batches"] if entry["batch"] in batches),
        "adapter_bucket_path": adapter,
        "adapter_container_path": plan["adapter"]["container_path"],
        "bucket": plan["bucket"],
        "images": plan["images"],
        "budget": plan["budget"],
        "commands": lines,
        "notes": [
            "Each command is idempotent: a batch whose artifact is in the bucket is skipped, never resubmitted.",
            "Only stage-inputs writes to the bucket, and only the prepared problems and index.",
            "Generation and verification are separate jobs, so a new batch never re-grades an earlier one.",
            "Every job carries a hard platform timeout and an in-container `timeout` guard 120 s shorter.",
            f"Without --execute every stage prints its plan and launches nothing; a run spends at most ${RUN_CAP_USD:.2f}.",
        ],
    }
    write_json(HANDOFF_PATH, payload)
    write_json(DRY_RUN_PATH, payload)
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


def _batch_spec(batches: list[int]) -> str:
    return str(batches[0]) if len(batches) == 1 else f"{batches[0]}-{batches[-1]}"


# ---------------------------------------------------------------------------
# CLI


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--remote-prefix", default=DEFAULT_REMOTE_PREFIX)
    parser.add_argument("--batches", default=None, help="1, 1-3 or 1,2 — always a prefix of 1..n.")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI: one subcommand per stage, and no stage acts remotely without --execute."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    plan = sub.add_parser("plan", help="Validate the frozen batches and write the plan and inputs.")
    _add_common(plan)
    plan.add_argument("--adapter-bucket-path", default=DEFAULT_ADAPTER_PATH)
    plan.add_argument("--baseline-report", type=Path, default=BASELINE_REPORT_PATH)
    plan.add_argument("--no-baseline-check", action="store_true", help="Skip the prior-report cross-check.")
    plan.add_argument("--generation-timeout", default=GENERATION_TIMEOUT)
    plan.add_argument("--verification-timeout", default=VERIFICATION_TIMEOUT)
    plan.set_defaults(func=cmd_plan, execute=False)

    stage_inputs = sub.add_parser("stage-inputs", help="Upload the prepared batch problems to the private bucket.")
    _add_common(stage_inputs)
    stage_inputs.add_argument("--execute", action="store_true")
    stage_inputs.set_defaults(func=cmd_stage_inputs)

    for name, func, help_text in (
        ("generate", cmd_generate, "Generate candidates for batches that have none."),
        ("verify", cmd_verify, "Grade the batches that have candidates but no report."),
    ):
        stage = sub.add_parser(name, help=help_text)
        _add_common(stage)
        stage.add_argument("--execute", action="store_true")
        stage.add_argument("--generation-timeout", default=None)
        stage.add_argument("--verification-timeout", default=None)
        stage.set_defaults(func=func)

    report = sub.add_parser("report", help="Merge the selected reports and recompute cumulative metrics.")
    _add_common(report)
    report.add_argument("--execute", action="store_true", help="Pull the reports from the bucket.")
    report.set_defaults(func=cmd_report)

    status = sub.add_parser("status", help="Show what the bucket already holds for each batch.")
    _add_common(status)
    status.add_argument("--execute", action="store_true")
    status.set_defaults(func=cmd_status)

    handoff = sub.add_parser("handoff", help="Write the coordinator's exact command list.")
    _add_common(handoff)
    handoff.add_argument("--adapter-bucket-path", default=None)
    handoff.set_defaults(func=cmd_handoff, execute=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one stage, turning a refusal into a one-line error instead of a traceback."""
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, PermissionError, RuntimeError) as error:
        sys.stderr.write(f"refused: {error}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
