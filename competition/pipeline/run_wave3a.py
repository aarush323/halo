"""Resumable Wave 3A orchestration driver for the ft-gemma CUDA pipeline.

Ties together preflight checks, Stage 0 dev A/B ablation, 5-teacher Nebius
bake-off, cudaLLM H200 verification, and bulk direct/repair/contrastive data
generation + SFT dataset assembly.

Critical bucket-staging invariant:
``hf_job_runner.py`` uses ``git ls-files --cached --others --exclude-standard``
for ``--mount-local``, which skips git-ignored ``data_cache/``. This driver
stages all required JSONL inputs into ``hf://buckets/prathameshk421/halo-runs/
wave3a_inputs/...`` via ``HfApi.batch_bucket_files`` so containers read them
from ``/outputs/wave3a_inputs/...`` and write outputs under
``/outputs/wave3a_outputs/...``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import logging
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
from pathlib import Path
from typing import Any

import certifi
from huggingface_hub import HfApi
from huggingface_hub.errors import HfHubHTTPError

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition.infra.env_utils import RUNS, append_ledger, load_env  # noqa: E402
from competition.infra.hf_job_runner import BUCKET, PRIMARY, SECONDARY, redact  # noqa: E402
from competition.prompts import build_direct_cuda_prompt, extract_python_code_block, format_kernel_answer  # noqa: E402

LOGGER = logging.getLogger("pipeline.wave3a")

WAVE3A_DIR = RUNS / "wave3a"
STATE_PATH = WAVE3A_DIR / "state.json"

REPO_MOUNT_SPEC = ".:/workspace/repo_src:ro"
REPO_MOUNT_DST = "/workspace/repo_src"
BUCKET_INPUT_PREFIX = "wave3a_inputs"
BUCKET_OUTPUT_PREFIX = "wave3a_outputs"

HF_JOBS_OVERNIGHT_CAP_USD = 180.0
NEBIUS_BAKEOFF_CAP_USD = 20.0
NEBIUS_BULK_CAP_USD = 110.0

FLAVOR_HOURLY_USD: dict[str, float] = {
    "cpu-basic": 0.01,
    "cpu-performance": 0.1,
    "h200": 5.0,
    "h200x2": 10.0,
    "h200x4": 20.0,
}

GATE_TARGETS: tuple[Path, ...] = (
    ROOT / "competition" / "verifier.py",
    ROOT / "competition" / "infra",
    ROOT / "competition" / "scripts",
    ROOT / "competition" / "pipeline",
    ROOT / "competition" / "prompts",
)

DEFAULT_DEV_TASKS = ROOT / "data_cache" / "op_graphs" / "dev.jsonl"
DEFAULT_TRAIN_TASKS = ROOT / "data_cache" / "op_graphs" / "train.jsonl"
DEFAULT_CUDALLM_CLEAN = ROOT / "data_cache" / "cleaned" / "cudallm_sft.jsonl"
DEFAULT_CUDALLM_VERIFIED = ROOT / "data_cache" / "cleaned" / "verified_cudallm.jsonl"
DEFAULT_ANCHORS = ROOT / "data_cache" / "general_anchors" / "anchors_4domains.jsonl"
STAGE0_DIR = ROOT / "data_cache" / "stage0"
TEACHERS_DIR = ROOT / "data_cache" / "teachers"
DEFAULT_SFT_OUT = ROOT / "data_cache" / "final_sft"
DEFAULT_SMPO_OUT = ROOT / "data_cache" / "smpo_seed_pairs.jsonl"
DEFAULT_HUB_DATASET = "dear-basketball/ft-gemma-cuda-data"

BULK_STAGES: tuple[str, ...] = (
    "generate",
    "verify-direct",
    "repair",
    "verify-repair",
    "contrastive",
    "retime-contrastive",
    "sft",
)

DEFAULT_BULK_WEIGHTS = "deepseek-ai/DeepSeek-V4-Pro-0813:2,deepseek-ai/DeepSeek-V4.1-Flash-1017:2,zai-org/GLM-5.4:2"


# ---------------------------------------------------------------------------
# Environment, state, JSONL, and budget helpers


def _configure_ssl() -> None:
    ca_bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", ca_bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_bundle)


def _utc_now() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wave3a-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".wave3a-", suffix=".jsonl.tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return len(rows)


def _update_state(step: str, data: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_path = STATE_PATH.with_suffix(".lock")
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            state = _read_json(STATE_PATH)
            steps = state.setdefault("steps", {})
            steps[step] = {**data, "updated_at": _utc_now()}
            state["updated_at"] = _utc_now()
            _atomic_write_json(STATE_PATH, state)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _record_ledger(
    *,
    provider: str,
    account: str,
    usd_est: float | None,
    stage: str,
    split: str | None,
    metrics: dict[str, Any],
    dry_run: bool,
) -> None:
    if dry_run:
        LOGGER.info("[dry-run] skipping ledger append for stage=%s", stage)
        return
    append_ledger(
        {
            "provider": provider,
            "account": account,
            "usd_est": round(float(usd_est), 6) if isinstance(usd_est, (int, float)) else None,
            "stage": stage,
            "commit": _git_commit(),
            "split": split,
            "metrics": metrics,
        }
    )


def _parse_timeout_hours(timeout: str) -> float:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", str(timeout), re.I)
    if not match:
        return 1.0
    amount = float(match.group(1))
    unit = (match.group(2) or "s").lower()
    factors = {"s": 1.0 / 3600.0, "m": 1.0 / 60.0, "h": 1.0, "d": 24.0}
    return amount * factors[unit]


def _ledger_spend() -> dict[str, float]:
    totals: dict[str, float] = {"hf_jobs": 0.0, "nebius_bakeoff": 0.0, "nebius_bulk": 0.0, "openrouter": 0.0}
    for row in _read_jsonl(RUNS / "ledger.jsonl"):
        usd = row.get("usd_est")
        if not isinstance(usd, (int, float)) or not math.isfinite(usd):
            continue
        provider = str(row.get("provider") or "")
        stage = str(row.get("stage") or "")
        if provider == "hf_jobs":
            totals["hf_jobs"] += float(usd)
        elif provider == "nebius":
            if "bakeoff" in stage:
                totals["nebius_bakeoff"] += float(usd)
            else:
                totals["nebius_bulk"] += float(usd)
        elif provider == "openrouter":
            totals["openrouter"] += float(usd)
    return totals


def _check_hf_budget(
    flavor: str,
    timeout: str,
    *,
    cap_usd: float = HF_JOBS_OVERNIGHT_CAP_USD,
    dry_run: bool,
    num_jobs: int = 1,
) -> float:
    spent = _ledger_spend()["hf_jobs"]
    rate = FLAVOR_HOURLY_USD.get(flavor, 5.0)
    jobs = max(1, int(num_jobs))
    est_worst = round(_parse_timeout_hours(timeout) * rate * jobs, 2)
    effective_cap = min(cap_usd, HF_JOBS_OVERNIGHT_CAP_USD)
    LOGGER.info(
        "HF Jobs budget check: spent=$%.2f, job_upper_est=$%.2f (flavor=%s, timeout=%s, num_jobs=%d), cap=$%.2f",
        spent,
        est_worst,
        flavor,
        timeout,
        jobs,
        effective_cap,
    )
    if spent + est_worst > effective_cap:
        msg = (
            f"HF Jobs budget cap exceeded: spent=${spent:.2f} + job_upper_est=${est_worst:.2f} "
            f"> cap=${effective_cap:.2f}"
        )
        if dry_run:
            LOGGER.warning("[dry-run] %s", msg)
        else:
            raise RuntimeError(msg)
    return est_worst


def _remaining_nebius_budget(*, bucket_kind: str, requested_max: float, dry_run: bool) -> float:
    spend = _ledger_spend()
    if bucket_kind == "bakeoff":
        cap = min(requested_max, NEBIUS_BAKEOFF_CAP_USD)
        spent = spend["nebius_bakeoff"]
    else:
        cap = min(requested_max, NEBIUS_BULK_CAP_USD)
        spent = spend["nebius_bulk"]
    remaining = round(cap - spent, 4)
    LOGGER.info("Nebius %s budget: spent=$%.2f, cap=$%.2f, remaining=$%.2f", bucket_kind, spent, cap, remaining)
    if remaining <= 0:
        msg = f"Nebius {bucket_kind} budget exhausted: spent=${spent:.2f} >= cap=${cap:.2f}"
        if dry_run:
            LOGGER.warning("[dry-run] %s", msg)
            return 0.0
        raise RuntimeError(msg)
    return remaining


# ---------------------------------------------------------------------------
# Pre-HF-Job Verification Gate, bucket staging, and HF Job launcher


def _collect_gate_py_files() -> list[str]:
    files: list[str] = []
    for target in GATE_TARGETS:
        if target.is_file() and target.suffix == ".py":
            files.append(str(target))
        elif target.is_dir():
            files.extend(str(p) for p in sorted(target.rglob("*.py")))
    return files


def run_pre_hf_job_gate(*, name: str, flavor: str, timeout: str, cmd: str, failover: bool = True) -> dict[str, Any]:
    """Enforce py_compile + ruff check + hf_job_runner --dry-run before any remote job."""
    env = load_env()
    py_files = _collect_gate_py_files()
    LOGGER.info("Pre-HF-Job Gate [1/3]: py_compile on %d files under competition/", len(py_files))
    proc = subprocess.run([sys.executable, "-m", "py_compile", *py_files], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = redact((proc.stderr or proc.stdout).strip(), env)
        raise RuntimeError(f"Pre-HF-Job Gate py_compile failed:\n{err}")

    LOGGER.info("Pre-HF-Job Gate [2/3]: ruff check on Wave 3A modules")
    ruff_cmd = ["ruff", "check", *(str(p) for p in GATE_TARGETS)]
    proc = subprocess.run(ruff_cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = redact((proc.stderr or proc.stdout).strip(), env)
        raise RuntimeError(f"Pre-HF-Job Gate ruff check failed:\n{err}")

    LOGGER.info("Pre-HF-Job Gate [3/3]: hf_job_runner.py --dry-run for %s (%s)", name, flavor)
    runner_cmd = [
        sys.executable,
        str(ROOT / "competition" / "infra" / "hf_job_runner.py"),
        "run",
        "--name",
        name,
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--mount-local",
        REPO_MOUNT_SPEC,
        "--cmd",
        cmd,
        "--dry-run",
        "--failover" if failover else "--no-failover",
    ]
    proc = subprocess.run(runner_cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        err = redact((proc.stderr or proc.stdout).strip(), env)
        raise RuntimeError(f"Pre-HF-Job Gate hf_job_runner --dry-run failed:\n{err}")
    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
    if parsed.get("status") != "dry_run":
        raise RuntimeError(f"Unexpected dry-run runner status: {parsed}")
    LOGGER.info("Pre-HF-Job Gate PASSED for %s (mounts=%s)", name, parsed.get("mounts"))
    return parsed


def stage_to_bucket(local_path: Path, remote_relpath: str, *, dry_run: bool, failover: bool = True) -> str:
    """Upload a local git-ignored file into the private HF bucket for container reads."""
    container_path = f"/outputs/{remote_relpath}"
    if dry_run:
        exists_note = "exists" if local_path.is_file() else "will be created prior to upload"
        LOGGER.info(
            "[dry-run] stage %s (%s) -> hf://buckets/%s/%s (container: %s)",
            local_path,
            exists_note,
            BUCKET,
            remote_relpath,
            container_path,
        )
        return container_path

    if not local_path.is_file():
        raise FileNotFoundError(f"Cannot stage missing local file to bucket: {local_path}")

    env = load_env()
    primary_token = env.get("HF_TOKEN")
    if not primary_token:
        raise RuntimeError("HF_TOKEN is required to stage files to the HF bucket")

    primary_api = HfApi(token=primary_token)
    if not primary_api.bucket_info(BUCKET).private:
        raise ValueError(f"Refusing to stage competition data to public bucket: {BUCKET}")
    primary_api.batch_bucket_files(BUCKET, add=[(local_path, remote_relpath)])
    LOGGER.info("Staged %s -> hf://buckets/%s/%s", local_path, BUCKET, remote_relpath)

    secondary_token = env.get("HF_TOKEN_SECONDARY")
    if failover and secondary_token:
        sec_bucket = f"{SECONDARY}/halo-runs"
        try:
            sec_api = HfApi(token=secondary_token)
            if sec_api.bucket_info(sec_bucket).private:
                sec_api.batch_bucket_files(sec_bucket, add=[(local_path, remote_relpath)])
                LOGGER.info("Mirrored %s -> hf://buckets/%s/%s for failover", local_path, sec_bucket, remote_relpath)
        except HfHubHTTPError as exc:
            LOGGER.warning("Secondary bucket mirror skipped (%s): %s", sec_bucket, redact(str(exc), env))
    return container_path


def pull_from_bucket(
    remote_relpath: str,
    local_path: Path,
    *,
    bucket: str = BUCKET,
    dry_run: bool,
    required: bool = True,
) -> bool:
    """Download a file from the HF bucket back to the local workspace."""
    if dry_run:
        LOGGER.info("[dry-run] pull hf://buckets/%s/%s -> %s", bucket, remote_relpath, local_path)
        return False

    env = load_env()
    token = env.get("HF_TOKEN_SECONDARY") if bucket.startswith(f"{SECONDARY}/") else env.get("HF_TOKEN")
    if not token:
        raise RuntimeError(f"Missing HF token to download from bucket {bucket}")
    local_path.parent.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=token)
    try:
        api.download_bucket_files(bucket, [(remote_relpath, local_path)], raise_on_missing_files=required)
    except Exception as exc:
        if not required:
            LOGGER.warning("Optional bucket file %s not downloaded: %s", remote_relpath, redact(str(exc), env))
            return False
        raise
    LOGGER.info("Pulled hf://buckets/%s/%s -> %s", bucket, remote_relpath, local_path)
    return local_path.is_file()


def launch_hf_job(
    *,
    name: str,
    flavor: str,
    timeout: str,
    cmd: str,
    dry_run: bool,
    failover: bool = True,
    hf_cap_usd: float = HF_JOBS_OVERNIGHT_CAP_USD,
    run_gate: bool = True,
) -> tuple[dict[str, Any], str]:
    """Run the mandatory Pre-HF-Job Gate, enforce budget, and launch via hf_job_runner.py."""
    if run_gate:
        dry_result = run_pre_hf_job_gate(name=name, flavor=flavor, timeout=timeout, cmd=cmd, failover=failover)
        _check_hf_budget(flavor, timeout, cap_usd=hf_cap_usd, dry_run=dry_run)
        if dry_run:
            LOGGER.info("[dry-run] validated HF Job %s; not launching remote container", name)
            return dry_result, BUCKET
        subprocess.run([sys.executable, "-m", "pytest", "tests/cpu/competition"], cwd=ROOT, check=True)
    elif dry_run:
        LOGGER.info("[dry-run] pre-validated HF Job %s; not launching remote container", name)
        return {"status": "dry_run", "name": name}, BUCKET
    env = load_env()
    runner_cmd = [
        sys.executable,
        str(ROOT / "competition" / "infra" / "hf_job_runner.py"),
        "run",
        "--name",
        name,
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--mount-local",
        REPO_MOUNT_SPEC,
        "--cmd",
        cmd,
        "--failover" if failover else "--no-failover",
    ]
    LOGGER.info("Launching HF Job %s (flavor=%s, timeout=%s)", name, flavor, timeout)
    proc = subprocess.run(runner_cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
    output_lines = [line for line in proc.stdout.strip().splitlines() if line.strip()]
    if not output_lines:
        err = redact((proc.stderr or "").strip(), env)
        raise RuntimeError(f"hf_job_runner produced no output for {name}: {err}")
    result = json.loads(output_lines[-1])
    if proc.returncode != 0 or result.get("status") != "COMPLETED":
        raise RuntimeError(
            f"HF Job {name} failed (status={result.get('status')}, diagnosis={result.get('diagnosis')}, "
            f"log={result.get('log')})"
        )
    outputs_uri = str(result.get("outputs") or f"hf://buckets/{BUCKET}")
    actual_bucket = outputs_uri.removeprefix("hf://buckets/")
    return result, actual_bucket


def _run_local_python(script: Path, script_args: list[str], *, dry_run: bool, label: str) -> None:
    cmd = [sys.executable, str(script), *script_args]
    if dry_run:
        LOGGER.info("[dry-run] %s: %s", label, " ".join(shlex.quote(x) for x in cmd))
        return
    LOGGER.info("Running local step %s: %s", label, " ".join(shlex.quote(x) for x in cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Local step {label} failed with exit code {proc.returncode}")


# ---------------------------------------------------------------------------
# Schema adapters between nebius_teachers.py, batch_verify_h200.py, build_sft_dataset.py


def _task_id_of(row: dict[str, Any], index: int) -> str:
    for field in ("task_id", "id", "problem_id", "name"):
        val = row.get(field)
        if val:
            return str(val)
    return f"task-{index}"


def _ref_code_of(row: dict[str, Any]) -> str | None:
    for field in ("reference_code", "ref_code", "prompt_source", "code", "model_py", "model_code"):
        val = row.get(field)
        if isinstance(val, str) and val.strip():
            return val
    return None


def _load_tasks_index(tasks_path: Path) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(_read_jsonl(tasks_path)):
        index[_task_id_of(row, idx)] = row
    return index


def _sum_candidate_usd(rows: list[dict[str, Any]]) -> float:
    total = 0.0
    for row in rows:
        usd = row.get("usd_est")
        if isinstance(usd, (int, float)) and math.isfinite(usd):
            total += float(usd)
    return round(total, 6)


def convert_candidates_for_verifier(
    candidates_path: Path,
    tasks_by_id: dict[str, dict[str, Any]],
    out_path: Path,
    *,
    default_dialect: str = "cuda",
    code_fields: tuple[str, ...] = ("candidate_code", "code", "turn2_code", "k3_code"),
) -> tuple[int, dict[str, dict[str, Any]]]:
    """Convert teacher candidate JSONL into batch_verify_h200.py input JSONL."""
    raw_rows = _read_jsonl(candidates_path)
    verifier_rows: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(raw_rows):
        cid = str(row.get("candidate_id") or row.get("tag") or f"cand_{idx}")
        tid = str(row.get("task_id") or "")
        task = tasks_by_id.get(tid, {})
        ref_code = row.get("reference_code") or row.get("ref_code") or _ref_code_of(task)
        cand_code = None
        for field in code_fields:
            val = row.get(field)
            if isinstance(val, str) and val.strip():
                cand_code = val
                break
        extra = row.get("extra") if isinstance(row.get("extra"), dict) else {}
        dialect = str(row.get("dialect") or extra.get("impl") or default_dialect)
        seed = row.get("seed") if row.get("seed") is not None else task.get("seed", 0)
        vrow: dict[str, Any] = {
            "candidate_id": cid,
            "task_id": tid,
            "dialect": dialect,
            "seed": int(seed) if seed is not None else 0,
            "reference_code": ref_code,
            "candidate_code": cand_code,
        }
        if task.get("hidden_test_spec") is not None:
            vrow["hidden_test_spec"] = task["hidden_test_spec"]
        verifier_rows.append(vrow)
        by_id[cid] = row
    count = _write_jsonl(out_path, verifier_rows)
    return count, by_id


CUDALLM_RAW = ROOT / "data_cache/raw/sft_cuda_llm_r1.parquet"
_CUDALLM_ROW_RE = re.compile(r"cudallm-sft-(\d+)")


def load_cudallm_responses(path: Path = CUDALLM_RAW) -> list[str]:
    """Load original answers in the parquet row order used by the firewall."""
    try:
        pq = import_module("pyarrow.parquet")
    except ImportError as exc:
        raise SystemExit("Install pyarrow to read the cudaLLM responses parquet") from exc
    return pq.read_table(path, columns=["responses"]).column("responses").to_pylist()


def convert_cudallm_for_verifier(
    input_path: Path,
    out_path: Path,
    responses: list[str] | None = None,
    *,
    max_rows: int = 1200,
) -> tuple[int, dict[str, dict[str, Any]]]:
    """Convert cleaned cudaLLM JSONL into batch_verify_h200.py input JSONL."""
    raw_rows = _read_jsonl(input_path)
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    groups = defaultdict(deque)
    skipped = 0
    by_id: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(raw_rows):
        cid = str(row.get("candidate_id") or row.get("row_id") or row.get("id") or f"cudallm_{idx}")
        tid = str(row.get("task_id") or cid)
        ref_code = row.get("reference_code") or row.get("ref_code") or row.get("pytorch_code")
        cand_code = row.get("candidate_code") or row.get("code") or row.get("cuda_code") or row.get("response")
        if not cand_code and (match := _CUDALLM_ROW_RE.fullmatch(str(row.get("row_id", "")))):
            if responses is None:
                responses = load_cudallm_responses()
            index = int(match[1])
            if index < len(responses):
                cand_code = responses[index]
        cand_code = extract_python_code_block(cand_code or "").strip()
        if not ref_code or "class ModelNew" not in cand_code:
            skipped += 1
            continue
        vrow = {
            "candidate_id": cid,
            "task_id": tid,
            "dialect": str(row.get("dialect") or "cuda"),
            "seed": int(row.get("seed") or 0),
            "reference_code": ref_code,
            "candidate_code": cand_code,
        }
        groups[str(row.get("ops"))].append((vrow, {**row, "candidate_code": cand_code}))
    verifier_rows = []
    remaining = deque(groups.values())
    while remaining and len(verifier_rows) < max_rows:
        group = remaining.popleft()
        verifier_row, original = group.popleft()
        verifier_rows.append(verifier_row)
        by_id[verifier_row["candidate_id"]] = original
        if group:
            remaining.append(group)
    LOGGER.info(
        "cudaLLM: selected %d rows across %d ops groups, skipped %d missing code/reference",
        len(verifier_rows),
        len(groups),
        skipped,
    )
    count = _write_jsonl(out_path, verifier_rows)
    return count, by_id


def _approx_speedup_iqr(row: dict[str, Any]) -> float | None:
    """Speedup IQR from the two time IQRs: speedup * sqrt((iqr_r / t_r)^2 + (iqr_c / t_c)^2)."""
    values = [row.get(k) for k in ("speedup", "reference_ms", "reference_iqr_ms", "candidate_ms", "candidate_iqr_ms")]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in values) or not (
        values[1] and values[3]
    ):
        return None
    speedup, ref_ms, ref_iqr, cand_ms, cand_iqr = values
    return round(speedup * math.hypot(ref_iqr / ref_ms, cand_iqr / cand_ms), 6)


def enrich_verified_rows(
    verified_rows: list[dict[str, Any]],
    candidates_by_id: dict[str, dict[str, Any]],
    tasks_by_id: dict[str, dict[str, Any]],
    out_path: Path,
    *,
    kind: str,
) -> list[dict[str, Any]]:
    """Join batch_verify_h200 outputs with candidate/task metadata for downstream stages."""
    enriched: list[dict[str, Any]] = []
    for vrow in verified_rows:
        cid = str(vrow.get("candidate_id") or "")
        cand = candidates_by_id.get(cid, {})
        tid = str(vrow.get("task_id") or cand.get("task_id") or "")
        task = tasks_by_id.get(tid, {})
        ref_code = cand.get("reference_code") or cand.get("ref_code") or _ref_code_of(task) or ""
        ptxas = vrow.get("ptxas") if isinstance(vrow.get("ptxas"), dict) else {}
        compiled = bool(vrow.get("compiled"))
        correct_4dist = bool(compiled and vrow.get("correct") and not vrow.get("infra_invalid"))
        speedup = vrow.get("speedup")

        code = cand.get("k3_code") or cand.get("turn2_code") or cand.get("code") or cand.get("candidate_code") or ""
        prompt = cand.get("prompt") or cand.get("turn1_prompt") or ""
        if not prompt and ref_code:
            prompt = build_direct_cuda_prompt(ref_code)

        merged: dict[str, Any] = {
            **vrow,
            "candidate_id": cid,
            "task_id": tid,
            "compile_ok": compiled,
            "correct_4dist": correct_4dist,
            "speedup_tf32_median": speedup,
            "speedup_iqr": vrow["speedup_iqr"] if vrow.get("speedup_iqr") is not None else _approx_speedup_iqr(vrow),
            "speedup_iqr_source": "pairs" if vrow.get("speedup_iqr") is not None else "delta_approx",
            "time_ms": vrow.get("candidate_ms"),
            "verifier_feedback": vrow.get("repair_feedback") or "",
            "num_regs": ptxas.get("registers"),
            "lmem": ptxas.get("lmem_bytes"),
            "smem": ptxas.get("smem_bytes"),
            "ref_code": ref_code,
            "reference_code": ref_code,
            "code": code,
            "candidate_code": code,
            "prompt": prompt,
            "teacher_service": cand.get("teacher_service") or cand.get("service"),
            "teacher_model": cand.get("teacher_model") or cand.get("model"),
            "usd_est": cand.get("usd_est"),
            "graph_family_id": task.get("graph_family_id") or cand.get("graph_family_id") or tid,
            "source_dataset": cand.get("source_dataset")
            or task.get("source_dataset")
            or ("sft_cuda_llm_r1" if kind == "cudallm" else "kernelbench-op-graphs"),
        }
        if kind == "repair":
            turn1_prompt = cand.get("turn1_prompt") or prompt
            turn1_code = cand.get("turn1_code") or ""
            repair_prompt = cand.get("repair_prompt") or ""
            turn2_code = cand.get("turn2_code") or code
            merged["turn1_prompt"] = turn1_prompt
            merged["turn1_code"] = turn1_code
            merged["repair_prompt"] = repair_prompt
            merged["turn2_code"] = turn2_code
            if turn2_code:
                merged["messages"] = [
                    {"role": "user", "content": build_direct_cuda_prompt(ref_code) if ref_code else turn1_prompt},
                    {"role": "assistant", "content": format_kernel_answer(turn2_code)},
                ]
        elif kind == "contrastive":
            merged["hidden_test_spec"] = task.get("hidden_test_spec")
            merged["k1_candidate_id"] = cand.get("k1_candidate_id")
            merged["k2_candidate_id"] = cand.get("k2_candidate_id")
            merged["k1_speedup_tf32_median"] = cand.get("k1_speedup_tf32_median")
            merged["k2_speedup_tf32_median"] = cand.get("k2_speedup_tf32_median")
            merged["k3_code"] = cand.get("k3_code") or code
        enriched.append(merged)
    _write_jsonl(out_path, enriched)
    return enriched


def _run_sharded_h200_verify(
    *,
    job_prefix: str,
    local_input: Path,
    bucket_input_rel: str,
    bucket_output_dir: str,
    local_verified_dir: Path,
    num_shards: int,
    shard_indices: list[int],
    flavor: str,
    timeout: str,
    mode: str,
    timing_mode: str,
    dry_run: bool,
    hf_cap_usd: float = HF_JOBS_OVERNIGHT_CAP_USD,
    parallel_shards: int = 1,
) -> tuple[list[dict[str, Any]], float]:
    """Stage verifier input, run sharded batch_verify_h200.py on H200, and merge outputs."""
    container_in = stage_to_bucket(local_input, bucket_input_rel, dry_run=dry_run)
    specs: list[dict[str, Any]] = []
    for shard_idx in shard_indices:
        remote_out_rel = f"{bucket_output_dir}/verified_shard_{shard_idx}_of_{num_shards}.jsonl"
        container_out = f"/outputs/{remote_out_rel}"
        remote_cmd = (
            f"PYTHONPATH={REPO_MOUNT_DST} python3 {REPO_MOUNT_DST}/competition/scripts/batch_verify_h200.py "
            f"--input {shlex.quote(container_in)} "
            f"--output {shlex.quote(container_out)} "
            f"--mode {shlex.quote(mode)} "
            f"--timing-mode {shlex.quote(timing_mode)} "
            f"--shard-index {shard_idx} --num-shards {num_shards} --resume"
            " --precompile-workers 8 --precompile-batch-size 32"
        )
        specs.append(
            {
                "shard_idx": shard_idx,
                "job_name": f"{job_prefix}-s{shard_idx}of{num_shards}" if num_shards > 1 else job_prefix,
                "remote_cmd": remote_cmd,
                "remote_out_rel": remote_out_rel,
                "local_shard": local_verified_dir / f"verified_shard_{shard_idx}_of_{num_shards}.jsonl",
                "local_summary": local_verified_dir / f"verified_shard_{shard_idx}_of_{num_shards}.jsonl.summary.json",
            }
        )

    def run_one(spec: dict[str, Any], *, run_gate: bool) -> tuple[list[dict[str, Any]], float]:
        result, actual_bucket = launch_hf_job(
            name=spec["job_name"],
            flavor=flavor,
            timeout=timeout,
            cmd=spec["remote_cmd"],
            dry_run=dry_run,
            hf_cap_usd=hf_cap_usd,
            run_gate=run_gate,
        )
        elapsed_s = float(result["running_secs"]) if isinstance(result.get("running_secs"), (int, float)) else 0.0
        rows: list[dict[str, Any]] = []
        if pull_from_bucket(spec["remote_out_rel"], spec["local_shard"], bucket=actual_bucket, dry_run=dry_run):
            rows = _read_jsonl(spec["local_shard"])
        pull_from_bucket(
            f"{spec['remote_out_rel']}.summary.json",
            spec["local_summary"],
            bucket=actual_bucket,
            dry_run=dry_run,
            required=False,
        )
        return rows, elapsed_s

    all_rows: list[dict[str, Any]] = []
    total_elapsed_s = 0.0
    if parallel_shards <= 1 or len(specs) <= 1:
        for spec in specs:
            rows, elapsed_s = run_one(spec, run_gate=True)
            all_rows.extend(rows)
            total_elapsed_s += elapsed_s
        return all_rows, total_elapsed_s

    run_pre_hf_job_gate(
        name=specs[0]["job_name"],
        flavor=flavor,
        timeout=timeout,
        cmd=specs[0]["remote_cmd"],
    )
    _check_hf_budget(
        flavor,
        timeout,
        cap_usd=hf_cap_usd,
        dry_run=dry_run,
        num_jobs=len(specs),
    )
    if dry_run:
        return [], 0.0

    # Run pytest once before fan-out so parallel workers do not contend on cache files.
    subprocess.run([sys.executable, "-m", "pytest", "tests/cpu/competition"], cwd=ROOT, check=True)
    results_by_idx: dict[int, tuple[list[dict[str, Any]], float]] = {}
    errors: list[tuple[int, Exception]] = []
    with ThreadPoolExecutor(max_workers=min(parallel_shards, len(specs))) as pool:
        future_to_idx = {pool.submit(run_one, spec, run_gate=False): spec["shard_idx"] for spec in specs}
        for future in as_completed(future_to_idx):
            shard_idx = future_to_idx[future]
            try:
                results_by_idx[shard_idx] = future.result()
            except Exception as exc:
                errors.append((shard_idx, exc))
    if errors:
        detail = "; ".join(f"shard {idx}: {exc}" for idx, exc in sorted(errors, key=lambda item: item[0]))
        raise RuntimeError(f"Parallel H200 verification failed ({len(errors)}/{len(specs)} shards): {detail}")
    for spec in specs:
        rows, elapsed_s = results_by_idx[spec["shard_idx"]]
        all_rows.extend(rows)
        total_elapsed_s += elapsed_s
    return all_rows, total_elapsed_s


# ---------------------------------------------------------------------------
# Subcommand 1: preflight


def cmd_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Run Pre-HF-Job Gate, stage dev.jsonl to bucket, and execute h200_preflight.py."""
    dev_path = Path(args.dev_problems)
    remote_in_rel = f"{BUCKET_INPUT_PREFIX}/preflight/dev.jsonl"
    remote_out_rel = f"{BUCKET_OUTPUT_PREFIX}/preflight/preflight_h200.json"
    container_in = stage_to_bucket(dev_path, remote_in_rel, dry_run=args.dry_run)
    container_out = f"/outputs/{remote_out_rel}"

    remote_cmd = (
        f"PYTHONPATH={REPO_MOUNT_DST} python3 {REPO_MOUNT_DST}/competition/scripts/h200_preflight.py "
        f"--dev-problems {shlex.quote(container_in)} "
        f"--output {shlex.quote(container_out)}"
    )
    job_res, actual_bucket = launch_hf_job(
        name="wave3a-preflight-h200",
        flavor=args.flavor,
        timeout=args.timeout,
        cmd=remote_cmd,
        dry_run=args.dry_run,
    )
    local_report = WAVE3A_DIR / "preflight_h200.json"
    pulled = pull_from_bucket(remote_out_rel, local_report, bucket=actual_bucket, dry_run=args.dry_run)
    report = _read_json(local_report) if pulled else {}
    summary = {
        "step": "preflight",
        "dry_run": args.dry_run,
        "job_status": job_res.get("status"),
        "report_path": str(local_report),
        "preflight_status": report.get("status"),
        "dev_passed": (report.get("dev_baselines") or {}).get("passed_problems"),
        "dev_total": (report.get("dev_baselines") or {}).get("total_problems"),
    }
    if not args.dry_run:
        _update_state("preflight", summary)
        _record_ledger(
            provider="wave3a",
            account=PRIMARY,
            usd_est=0.0,
            stage="wave3a_preflight_summary",
            split="dev",
            metrics=summary,
            dry_run=False,
        )
        if report.get("status") != "ok":
            raise RuntimeError(f"H200 preflight reported status={report.get('status')}: {report.get('error')}")
    return summary


# ---------------------------------------------------------------------------
# Subcommand 2: stage0-ab


def _summarize_stage0_ab(verified_rows: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    cells: dict[str, list[dict[str, Any]]] = {}
    for row in verified_rows:
        cid = str(row.get("candidate_id") or "")
        parts = cid.split("|")
        cell_key = "|".join(parts[1:3]) if len(parts) >= 3 else f"{row.get('dialect', 'cuda')}|think_False"
        cells.setdefault(cell_key, []).append(row)

    judge_hours = max(elapsed_s / 3600.0, 1e-6) if elapsed_s > 0 else 1.0
    per_cell: dict[str, dict[str, Any]] = {}
    for cell_key, rows in sorted(cells.items()):
        valid = [r for r in rows if not r.get("infra_invalid")]
        n_valid = len(valid)
        compiled = sum(1 for r in valid if r.get("compiled"))
        correct = sum(1 for r in valid if r.get("compiled") and r.get("correct"))
        fast = [
            float(r["speedup"])
            for r in valid
            if r.get("compiled")
            and r.get("correct")
            and isinstance(r.get("speedup"), (int, float))
            and math.isfinite(r["speedup"])
            and float(r["speedup"]) > 1.0
        ]
        per_cell[cell_key] = {
            "total": len(rows),
            "valid": n_valid,
            "compile_pct": round(100.0 * compiled / n_valid, 2) if n_valid else 0.0,
            "correct_4dist_pct": round(100.0 * correct / n_valid, 2) if n_valid else 0.0,
            "fast_1x_count": len(fast),
            "fast_1x_pct": round(100.0 * len(fast) / n_valid, 2) if n_valid else 0.0,
            "median_fast_speedup": round(statistics.median(fast), 4) if fast else None,
            "fast_examples_per_judge_hour": round(len(fast) / judge_hours, 2),
        }

    winner = None
    if per_cell:
        winner = max(
            per_cell,
            key=lambda k: (
                per_cell[k]["fast_examples_per_judge_hour"],
                per_cell[k]["fast_1x_pct"],
                per_cell[k]["correct_4dist_pct"],
            ),
        )
    return {
        "experiment": "R00-dev-ab",
        "elapsed_s": round(elapsed_s, 2),
        "winner": winner,
        "cells": per_cell,
    }


def cmd_stage0_ab(args: argparse.Namespace) -> dict[str, Any]:
    """Run dev-48 CUDA vs Triton x thinking ablation, verify on H200, pick R00 winner."""
    tasks_path = Path(args.tasks)
    if not args.skip_generate:
        _run_local_python(
            ROOT / "competition" / "pipeline" / "nebius_teachers.py",
            [
                "dev-ab",
                "--tasks",
                str(tasks_path),
                "--threads",
                str(args.threads),
                "--max-usd",
                str(args.max_usd),
            ],
            dry_run=args.dry_run,
            label="stage0-ab-generate",
        )

    candidates_path = STAGE0_DIR / "dev_ab_candidates.jsonl"
    verifier_in = WAVE3A_DIR / "stage0_ab_verifier_in.jsonl"
    tasks_by_id = _load_tasks_index(tasks_path)
    if not args.dry_run:
        count, _by_id = convert_candidates_for_verifier(candidates_path, tasks_by_id, verifier_in)
        if count == 0:
            raise RuntimeError(f"No dev-ab candidates produced at {candidates_path}")
        gen_usd = _sum_candidate_usd(_read_jsonl(candidates_path))
        _record_ledger(
            provider="openrouter",
            account="primary",
            usd_est=gen_usd,
            stage="wave3a_stage0_ab_generate",
            split="dev",
            metrics={"candidates": count},
            dry_run=False,
        )

    verified_rows, elapsed_s = _run_sharded_h200_verify(
        job_prefix="wave3a-stage0-ab",
        local_input=verifier_in,
        bucket_input_rel=f"{BUCKET_INPUT_PREFIX}/stage0_ab/candidates.jsonl",
        bucket_output_dir=f"{BUCKET_OUTPUT_PREFIX}/stage0_ab",
        local_verified_dir=WAVE3A_DIR / "stage0_ab_shards",
        num_shards=1,
        shard_indices=[0],
        flavor=args.flavor,
        timeout=args.timeout,
        mode="final_4dist",
        timing_mode="hardened",
        dry_run=args.dry_run,
    )
    decision = _summarize_stage0_ab(verified_rows, elapsed_s)
    decision_path = WAVE3A_DIR / "stage0_ab_decision.json"
    if not args.dry_run:
        _write_jsonl(WAVE3A_DIR / "stage0_ab_verified.jsonl", verified_rows)
        _atomic_write_json(decision_path, decision)
        _update_state("stage0-ab", {"decision_path": str(decision_path), "winner": decision["winner"]})
        _record_ledger(
            provider="wave3a",
            account=PRIMARY,
            usd_est=0.0,
            stage="R00-dev-ab",
            split="dev",
            metrics=decision,
            dry_run=False,
        )
    return {"step": "stage0-ab", "dry_run": args.dry_run, "decision_path": str(decision_path), **decision}


# ---------------------------------------------------------------------------
# Subcommand 3: bakeoff


def _rank_bakeoff_teachers(
    verified_rows: list[dict[str, Any]],
    candidates_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_teacher: dict[str, list[dict[str, Any]]] = {}
    for row in verified_rows:
        cid = str(row.get("candidate_id") or "")
        cand = candidates_by_id.get(cid, {})
        model = str(cand.get("model") or (cid.split("|", 1)[1] if "|" in cid else "unknown"))
        by_teacher.setdefault(model, []).append(row)

    usd_by_teacher: dict[str, float] = {}
    for cand in candidates_by_id.values():
        model = str(cand.get("model") or "unknown")
        usd = cand.get("usd_est")
        if isinstance(usd, (int, float)) and math.isfinite(usd):
            usd_by_teacher[model] = usd_by_teacher.get(model, 0.0) + float(usd)

    ranking: list[dict[str, Any]] = []
    for model, rows in by_teacher.items():
        valid = [r for r in rows if not r.get("infra_invalid")]
        n_valid = len(valid)
        compiled = sum(1 for r in valid if r.get("compiled"))
        correct = sum(1 for r in valid if r.get("compiled") and r.get("correct"))
        fast = [
            float(r["speedup"])
            for r in valid
            if r.get("compiled")
            and r.get("correct")
            and isinstance(r.get("speedup"), (int, float))
            and math.isfinite(r["speedup"])
            and float(r["speedup"]) > 1.0
        ]
        spent = round(usd_by_teacher.get(model, 0.0), 6)
        fast_per_usd = round(len(fast) / max(spent, 1e-4), 4) if fast else 0.0
        ranking.append(
            {
                "teacher": model,
                "total": len(rows),
                "valid": n_valid,
                "compile_pct": round(100.0 * compiled / n_valid, 2) if n_valid else 0.0,
                "correct_4dist_pct": round(100.0 * correct / n_valid, 2) if n_valid else 0.0,
                "fast_1x_count": len(fast),
                "fast_1x_pct": round(100.0 * len(fast) / n_valid, 2) if n_valid else 0.0,
                "median_fast_speedup": round(statistics.median(fast), 4) if fast else None,
                "usd_est": spent,
                "fast_1x_per_usd": fast_per_usd,
            }
        )
    ranking.sort(key=lambda r: (r["fast_1x_per_usd"], r["fast_1x_count"], r["correct_4dist_pct"]), reverse=True)
    top_teachers = [r["teacher"] for r in ranking[:3] if r["fast_1x_count"] > 0]
    recommended_weights = (
        ",".join(f"{m}:{3 - i}" for i, m in enumerate(top_teachers)) if top_teachers else DEFAULT_BULK_WEIGHTS
    )
    return {
        "ranking": ranking,
        "recommended_teacher_weights": recommended_weights,
    }


def cmd_bakeoff(args: argparse.Namespace) -> dict[str, Any]:
    """Run 60-task 5-teacher Nebius bakeoff (<= $20), verify on H200, rank by Fast(>1x)/USD."""
    tasks_path = Path(args.tasks)
    remaining = _remaining_nebius_budget(bucket_kind="bakeoff", requested_max=args.max_usd, dry_run=args.dry_run)
    if not args.skip_generate:
        _run_local_python(
            ROOT / "competition" / "pipeline" / "nebius_teachers.py",
            [
                "bakeoff",
                "--tasks",
                str(tasks_path),
                "--num-tasks",
                str(args.num_tasks),
                "--threads",
                str(args.threads),
                "--max-usd",
                str(remaining),
            ],
            dry_run=args.dry_run,
            label="bakeoff-generate",
        )

    candidates_path = STAGE0_DIR / "bakeoff_candidates.jsonl"
    verifier_in = WAVE3A_DIR / "bakeoff_verifier_in.jsonl"
    tasks_by_id = _load_tasks_index(tasks_path)
    candidates_by_id: dict[str, dict[str, Any]] = {}
    if not args.dry_run:
        count, candidates_by_id = convert_candidates_for_verifier(candidates_path, tasks_by_id, verifier_in)
        if count == 0:
            raise RuntimeError(f"No bakeoff candidates produced at {candidates_path}")
        gen_usd = _sum_candidate_usd(_read_jsonl(candidates_path))
        _record_ledger(
            provider="nebius",
            account="tokenfactory",
            usd_est=gen_usd,
            stage="wave3a_bakeoff_generate",
            split="train_bakeoff_60",
            metrics={"candidates": count},
            dry_run=False,
        )

    verified_rows, _elapsed_s = _run_sharded_h200_verify(
        job_prefix="wave3a-bakeoff",
        local_input=verifier_in,
        bucket_input_rel=f"{BUCKET_INPUT_PREFIX}/bakeoff/candidates.jsonl",
        bucket_output_dir=f"{BUCKET_OUTPUT_PREFIX}/bakeoff",
        local_verified_dir=WAVE3A_DIR / "bakeoff_shards",
        num_shards=1,
        shard_indices=[0],
        flavor=args.flavor,
        timeout=args.timeout,
        mode="final_4dist",
        timing_mode="hardened",
        dry_run=args.dry_run,
    )
    ranking_report = _rank_bakeoff_teachers(verified_rows, candidates_by_id)
    ranking_path = WAVE3A_DIR / "bakeoff_ranking.json"
    if not args.dry_run:
        _write_jsonl(WAVE3A_DIR / "bakeoff_verified.jsonl", verified_rows)
        _atomic_write_json(ranking_path, ranking_report)
        _update_state(
            "bakeoff",
            {
                "ranking_path": str(ranking_path),
                "recommended_teacher_weights": ranking_report["recommended_teacher_weights"],
            },
        )
        _record_ledger(
            provider="wave3a",
            account=PRIMARY,
            usd_est=0.0,
            stage="wave3a_bakeoff_ranking",
            split="train_bakeoff_60",
            metrics=ranking_report,
            dry_run=False,
        )
    return {"step": "bakeoff", "dry_run": args.dry_run, "ranking_path": str(ranking_path), **ranking_report}


# ---------------------------------------------------------------------------
# Subcommand 4: verify-cudallm


def cmd_verify_cudallm(args: argparse.Namespace) -> dict[str, Any]:
    """Convert cleaned cudaLLM rows, stage to bucket, run sharded H200 verification."""
    input_path = Path(args.input)
    output_path = Path(args.output)
    verifier_in = WAVE3A_DIR / "cudallm_verifier_in.jsonl"

    candidates_by_id: dict[str, dict[str, Any]] = {}
    if not args.dry_run:
        if not input_path.is_file():
            raise FileNotFoundError(f"Cleaned cudaLLM file not found: {input_path}")
        count, candidates_by_id = convert_cudallm_for_verifier(input_path, verifier_in, max_rows=args.max_rows)
        if count == 0:
            raise RuntimeError(f"No rows found in {input_path}")
    else:
        count = min(args.max_rows, len(_read_jsonl(input_path))) if input_path.is_file() else 0

    shard_indices = [args.shard_index] if args.shard_index is not None else list(range(args.num_shards))
    verified_rows, elapsed_s = _run_sharded_h200_verify(
        job_prefix="wave3a-verify-cudallm",
        local_input=verifier_in,
        bucket_input_rel=f"{BUCKET_INPUT_PREFIX}/cudallm/candidates.jsonl",
        bucket_output_dir=f"{BUCKET_OUTPUT_PREFIX}/cudallm",
        local_verified_dir=WAVE3A_DIR / "cudallm_shards",
        num_shards=args.num_shards,
        shard_indices=shard_indices,
        flavor=args.flavor,
        timeout=args.timeout,
        mode=args.mode,
        timing_mode=args.timing_mode,
        dry_run=args.dry_run,
    )
    summary_path = WAVE3A_DIR / "verify_cudallm_summary.json"
    summary: dict[str, Any] = {
        "step": "verify-cudallm",
        "dry_run": args.dry_run,
        "input": str(input_path),
        "output": str(output_path),
        "num_shards": args.num_shards,
        "shards_run": shard_indices,
        "input_rows": count,
        "verified_rows": len(verified_rows),
        "elapsed_s": round(elapsed_s, 2),
    }
    if not args.dry_run:
        enriched = enrich_verified_rows(verified_rows, candidates_by_id, {}, output_path, kind="cudallm")
        summary["passed_fast_1x"] = sum(
            1
            for r in enriched
            if r.get("compile_ok")
            and r.get("correct_4dist")
            and isinstance(r.get("speedup_tf32_median"), (int, float))
            and float(r["speedup_tf32_median"]) >= 1.0
        )
        _atomic_write_json(summary_path, summary)
        _update_state("verify-cudallm", summary)
        _record_ledger(
            provider="wave3a",
            account=PRIMARY,
            usd_est=0.0,
            stage="wave3a_verify_cudallm",
            split="train_cudallm",
            metrics=summary,
            dry_run=False,
        )
    return summary


# ---------------------------------------------------------------------------
# Subcommand 5: bulk-data


def _resolve_teacher_weights(explicit: str | None) -> str:
    if explicit:
        return explicit
    ranking = _read_json(WAVE3A_DIR / "bakeoff_ranking.json")
    rec = ranking.get("recommended_teacher_weights")
    if isinstance(rec, str) and rec.strip():
        return rec.strip()
    return DEFAULT_BULK_WEIGHTS


def _run_sft_build(args: argparse.Namespace) -> dict[str, Any]:
    direct_path = TEACHERS_DIR / "verified_direct.jsonl"
    repair_path = TEACHERS_DIR / "verified_repair.jsonl"
    contrastive_path = TEACHERS_DIR / "verified_contrastive.jsonl"
    cudallm_path = Path(args.cudallm)
    anchors_path = Path(args.anchors)
    out_dir = Path(args.sft_out_dir)
    smpo_out = Path(args.smpo_out)

    if args.sft_mode == "local":
        cli_args = [
            "--direct",
            str(direct_path),
            "--repair",
            str(repair_path),
            "--contrastive",
            str(contrastive_path),
            "--cudallm",
            str(cudallm_path),
            "--anchors",
            str(anchors_path),
            "--out-dir",
            str(out_dir),
            "--smpo-out",
            str(smpo_out),
            "--total-target-tokens",
            str(args.total_target_tokens),
            "--hub-repo",
            args.hub_repo,
        ]
        if args.push_to_hub:
            cli_args.append("--push-to-hub")
        _run_local_python(
            ROOT / "competition" / "pipeline" / "build_sft_dataset.py",
            cli_args,
            dry_run=args.dry_run,
            label="bulk-sft-local",
        )
        return {"mode": "local", "out_dir": str(out_dir), "smpo_out": str(smpo_out)}

    # Remote exact-tokenizer build (cpu-basic $0.01/hr by default, or h200).
    sft_flavor = "cpu-basic" if args.sft_mode == "remote-cpu" else "h200"
    in_direct = stage_to_bucket(direct_path, f"{BUCKET_INPUT_PREFIX}/sft/verified_direct.jsonl", dry_run=args.dry_run)
    in_repair = stage_to_bucket(repair_path, f"{BUCKET_INPUT_PREFIX}/sft/verified_repair.jsonl", dry_run=args.dry_run)
    in_contrastive = stage_to_bucket(
        contrastive_path, f"{BUCKET_INPUT_PREFIX}/sft/verified_contrastive.jsonl", dry_run=args.dry_run
    )
    in_cudallm = stage_to_bucket(cudallm_path, f"{BUCKET_INPUT_PREFIX}/sft/{cudallm_path.name}", dry_run=args.dry_run)
    in_anchors = stage_to_bucket(
        anchors_path, f"{BUCKET_INPUT_PREFIX}/sft/anchors_4domains.jsonl", dry_run=args.dry_run
    )

    remote_out_dir = f"/outputs/{BUCKET_OUTPUT_PREFIX}/sft"
    remote_smpo = f"/outputs/{BUCKET_OUTPUT_PREFIX}/sft/smpo_seed_pairs.jsonl"
    push_flag = "--push-to-hub" if args.push_to_hub else ""
    remote_cmd = (
        f"PYTHONPATH={REPO_MOUNT_DST} python3 {REPO_MOUNT_DST}/competition/pipeline/build_sft_dataset.py "
        f"--direct {shlex.quote(in_direct)} "
        f"--repair {shlex.quote(in_repair)} "
        f"--contrastive {shlex.quote(in_contrastive)} "
        f"--cudallm {shlex.quote(in_cudallm)} "
        f"--anchors {shlex.quote(in_anchors)} "
        f"--out-dir {shlex.quote(remote_out_dir)} "
        f"--smpo-out {shlex.quote(remote_smpo)} "
        f"--total-target-tokens {args.total_target_tokens} "
        f"--hub-repo {shlex.quote(args.hub_repo)} {push_flag}"
    ).strip()

    job_res, actual_bucket = launch_hf_job(
        name="wave3a-build-sft",
        flavor=sft_flavor,
        timeout="1h",
        cmd=remote_cmd,
        dry_run=args.dry_run,
        hf_cap_usd=args.max_hf_usd,
    )
    pull_from_bucket(
        f"{BUCKET_OUTPUT_PREFIX}/sft/train.jsonl", out_dir / "train.jsonl", bucket=actual_bucket, dry_run=args.dry_run
    )
    pull_from_bucket(
        f"{BUCKET_OUTPUT_PREFIX}/sft/smpo_seed_pairs.jsonl",
        smpo_out,
        bucket=actual_bucket,
        dry_run=args.dry_run,
        required=False,
    )
    pull_from_bucket(
        f"{BUCKET_OUTPUT_PREFIX}/sft/stats.json",
        out_dir / "stats.json",
        bucket=actual_bucket,
        dry_run=args.dry_run,
        required=False,
    )
    return {"mode": args.sft_mode, "flavor": sft_flavor, "job_status": job_res.get("status"), "out_dir": str(out_dir)}


def cmd_bulk_data(args: argparse.Namespace) -> dict[str, Any]:
    """Run resumable bulk generate -> verify -> repair -> verify -> contrastive -> retime -> SFT."""
    start_idx = BULK_STAGES.index(args.start_stage)
    stop_idx = BULK_STAGES.index(args.stop_stage)
    if start_idx > stop_idx:
        raise ValueError(f"--start-stage ({args.start_stage}) must precede --stop-stage ({args.stop_stage})")
    active_stages = set(BULK_STAGES[start_idx : stop_idx + 1])

    tasks_path = Path(args.tasks)
    tasks_by_id = _load_tasks_index(tasks_path)
    teacher_weights = _resolve_teacher_weights(args.teacher_weights)
    shard_indices = list(range(args.verify_shards))
    stage_results: dict[str, Any] = {"teacher_weights": teacher_weights, "stages": {}}

    # Stage 1: bulk direct generation
    if "generate" in active_stages:
        rem = _remaining_nebius_budget(bucket_kind="bulk", requested_max=args.max_nebius_usd, dry_run=args.dry_run)
        _run_local_python(
            ROOT / "competition" / "pipeline" / "nebius_teachers.py",
            [
                "generate",
                "--tasks",
                str(tasks_path),
                "--teacher-weights",
                teacher_weights,
                "--threads",
                str(args.threads),
                "--max-usd",
                str(rem),
            ],
            dry_run=args.dry_run,
            label="bulk-generate",
        )
        if not args.dry_run:
            cand_rows = _read_jsonl(TEACHERS_DIR / "direct_candidates.jsonl")
            _record_ledger(
                provider="nebius",
                account="tokenfactory",
                usd_est=_sum_candidate_usd(cand_rows),
                stage="wave3a_bulk_generate",
                split="train",
                metrics={"candidates": len(cand_rows)},
                dry_run=False,
            )
        stage_results["stages"]["generate"] = {"status": "dry_run" if args.dry_run else "ok"}

    # Stage 2: H200 verify direct
    if "verify-direct" in active_stages:
        direct_cands = TEACHERS_DIR / "direct_candidates.jsonl"
        verifier_in = WAVE3A_DIR / "bulk_direct_verifier_in.jsonl"
        cands_by_id: dict[str, dict[str, Any]] = {}
        if not args.dry_run:
            _n, cands_by_id = convert_candidates_for_verifier(direct_cands, tasks_by_id, verifier_in)
        vrows, _elapsed = _run_sharded_h200_verify(
            job_prefix="wave3a-verify-direct",
            local_input=verifier_in,
            bucket_input_rel=f"{BUCKET_INPUT_PREFIX}/bulk_direct/candidates.jsonl",
            bucket_output_dir=f"{BUCKET_OUTPUT_PREFIX}/bulk_direct",
            local_verified_dir=WAVE3A_DIR / "bulk_direct_shards",
            num_shards=args.verify_shards,
            shard_indices=shard_indices,
            flavor=args.flavor,
            timeout=args.timeout,
            mode="final_4dist",
            timing_mode="hardened",
            dry_run=args.dry_run,
            hf_cap_usd=args.max_hf_usd,
            parallel_shards=args.parallel_shards,
        )
        if not args.dry_run:
            enrich_verified_rows(
                vrows, cands_by_id, tasks_by_id, TEACHERS_DIR / "verified_direct.jsonl", kind="direct"
            )
        stage_results["stages"]["verify-direct"] = {"verified_rows": len(vrows)}

    # Stage 3: turn-2 repair
    if "repair" in active_stages:
        rem = _remaining_nebius_budget(bucket_kind="bulk", requested_max=args.max_nebius_usd, dry_run=args.dry_run)
        _run_local_python(
            ROOT / "competition" / "pipeline" / "nebius_teachers.py",
            [
                "repair",
                "--verified",
                str(TEACHERS_DIR / "verified_direct.jsonl"),
                "--teacher-weights",
                teacher_weights,
                "--threads",
                str(args.threads),
                "--max-usd",
                str(rem),
            ],
            dry_run=args.dry_run,
            label="bulk-repair",
        )
        if not args.dry_run:
            rep_rows = _read_jsonl(TEACHERS_DIR / "repair_candidates.jsonl")
            _record_ledger(
                provider="nebius",
                account="tokenfactory",
                usd_est=_sum_candidate_usd(rep_rows),
                stage="wave3a_bulk_repair",
                split="train",
                metrics={"candidates": len(rep_rows)},
                dry_run=False,
            )
        stage_results["stages"]["repair"] = {"status": "dry_run" if args.dry_run else "ok"}

    # Stage 4: H200 verify repair
    if "verify-repair" in active_stages:
        repair_cands = TEACHERS_DIR / "repair_candidates.jsonl"
        verifier_in = WAVE3A_DIR / "bulk_repair_verifier_in.jsonl"
        cands_by_id = {}
        if not args.dry_run:
            _n, cands_by_id = convert_candidates_for_verifier(
                repair_cands, tasks_by_id, verifier_in, code_fields=("turn2_code", "code", "candidate_code")
            )
        vrows, _elapsed = _run_sharded_h200_verify(
            job_prefix="wave3a-verify-repair",
            local_input=verifier_in,
            bucket_input_rel=f"{BUCKET_INPUT_PREFIX}/bulk_repair/candidates.jsonl",
            bucket_output_dir=f"{BUCKET_OUTPUT_PREFIX}/bulk_repair",
            local_verified_dir=WAVE3A_DIR / "bulk_repair_shards",
            num_shards=args.verify_shards,
            shard_indices=shard_indices,
            flavor=args.flavor,
            timeout=args.timeout,
            mode="final_4dist",
            timing_mode="hardened",
            dry_run=args.dry_run,
            hf_cap_usd=args.max_hf_usd,
            parallel_shards=args.parallel_shards,
        )
        if not args.dry_run:
            enrich_verified_rows(
                vrows, cands_by_id, tasks_by_id, TEACHERS_DIR / "verified_repair.jsonl", kind="repair"
            )
        stage_results["stages"]["verify-repair"] = {"verified_rows": len(vrows)}

    # Stage 5: contrastive K3 synthesis
    if "contrastive" in active_stages:
        verified_all = TEACHERS_DIR / "verified_all.jsonl"
        if not args.dry_run:
            combined = _read_jsonl(TEACHERS_DIR / "verified_direct.jsonl") + _read_jsonl(
                TEACHERS_DIR / "verified_repair.jsonl"
            )
            _write_jsonl(verified_all, combined)
        rem = _remaining_nebius_budget(bucket_kind="bulk", requested_max=args.max_nebius_usd, dry_run=args.dry_run)
        _run_local_python(
            ROOT / "competition" / "pipeline" / "nebius_teachers.py",
            [
                "contrastive",
                "--verified",
                str(verified_all),
                "--teacher-weights",
                teacher_weights,
                "--threads",
                str(args.threads),
                "--max-usd",
                str(rem),
            ],
            dry_run=args.dry_run,
            label="bulk-contrastive",
        )
        if not args.dry_run:
            con_rows = _read_jsonl(TEACHERS_DIR / "contrastive_candidates.jsonl")
            _record_ledger(
                provider="nebius",
                account="tokenfactory",
                usd_est=_sum_candidate_usd(con_rows),
                stage="wave3a_bulk_contrastive",
                split="train",
                metrics={"candidates": len(con_rows)},
                dry_run=False,
            )
        stage_results["stages"]["contrastive"] = {"status": "dry_run" if args.dry_run else "ok"}

    # Stage 6: H200 independent retime on contrastive K3
    if "retime-contrastive" in active_stages:
        con_cands = TEACHERS_DIR / "contrastive_candidates.jsonl"
        verifier_in = WAVE3A_DIR / "bulk_contrastive_verifier_in.jsonl"
        cands_by_id = {}
        if not args.dry_run:
            _n, cands_by_id = convert_candidates_for_verifier(
                con_cands, tasks_by_id, verifier_in, code_fields=("k3_code", "code", "candidate_code")
            )
        vrows, _elapsed = _run_sharded_h200_verify(
            job_prefix="wave3a-retime-contrastive",
            local_input=verifier_in,
            bucket_input_rel=f"{BUCKET_INPUT_PREFIX}/bulk_contrastive/candidates.jsonl",
            bucket_output_dir=f"{BUCKET_OUTPUT_PREFIX}/bulk_contrastive",
            local_verified_dir=WAVE3A_DIR / "bulk_contrastive_shards",
            num_shards=args.verify_shards,
            shard_indices=shard_indices,
            flavor=args.flavor,
            timeout=args.timeout,
            mode="final_4dist",
            timing_mode="hardened",
            dry_run=args.dry_run,
            hf_cap_usd=args.max_hf_usd,
            parallel_shards=args.parallel_shards,
        )
        if not args.dry_run:
            enrich_verified_rows(
                vrows, cands_by_id, tasks_by_id, TEACHERS_DIR / "verified_contrastive.jsonl", kind="contrastive"
            )
        stage_results["stages"]["retime-contrastive"] = {"verified_rows": len(vrows)}

    # Stage 7: token-weighted SFT mix build (exact Gemma-4 tokenizer on cpu-basic or local)
    if "sft" in active_stages:
        stage_results["stages"]["sft"] = _run_sft_build(args)

    if not args.dry_run:
        _atomic_write_json(WAVE3A_DIR / "bulk_data_summary.json", stage_results)
        _update_state("bulk-data", stage_results)
        _record_ledger(
            provider="wave3a",
            account=PRIMARY,
            usd_est=0.0,
            stage="wave3a_bulk_data",
            split="train",
            metrics=stage_results,
            dry_run=False,
        )
    return {"step": "bulk-data", "dry_run": args.dry_run, **stage_results}


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    """Build the Wave 3A orchestration CLI parser."""
    parser = argparse.ArgumentParser(description="Resumable Wave 3A driver for ft-gemma CUDA pipeline")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Run Pre-HF-Job Gate + H200 preflight with bucket-staged dev.jsonl")
    p_pre.add_argument("--dev-problems", default=str(DEFAULT_DEV_TASKS))
    p_pre.add_argument("--flavor", default="h200")
    p_pre.add_argument("--timeout", default="30m")
    p_pre.add_argument("--dry-run", action="store_true")

    p_ab = sub.add_parser("stage0-ab", help="Run dev-48 CUDA vs Triton x thinking ablation and pick R00 winner")
    p_ab.add_argument("--tasks", default=str(DEFAULT_DEV_TASKS))
    p_ab.add_argument("--threads", type=int, default=8)
    p_ab.add_argument("--max-usd", type=float, default=15.0)
    p_ab.add_argument("--flavor", default="h200")
    p_ab.add_argument("--timeout", default="2h")
    p_ab.add_argument("--skip-generate", action="store_true")
    p_ab.add_argument("--dry-run", action="store_true")

    p_bo = sub.add_parser("bakeoff", help="Run 60-task 5-teacher Nebius bakeoff (<= $20) and rank Fast(>1x)/USD")
    p_bo.add_argument("--tasks", default=str(DEFAULT_TRAIN_TASKS))
    p_bo.add_argument("--num-tasks", type=int, default=60)
    p_bo.add_argument("--threads", type=int, default=8)
    p_bo.add_argument("--max-usd", type=float, default=NEBIUS_BAKEOFF_CAP_USD)
    p_bo.add_argument("--flavor", default="h200")
    p_bo.add_argument("--timeout", default="2h")
    p_bo.add_argument("--skip-generate", action="store_true")
    p_bo.add_argument("--dry-run", action="store_true")

    p_cl = sub.add_parser("verify-cudallm", help="Verify cleaned cudaLLM rows on sharded 1xH200")
    p_cl.add_argument("--input", default=str(DEFAULT_CUDALLM_CLEAN))
    p_cl.add_argument("--output", default=str(DEFAULT_CUDALLM_VERIFIED))
    p_cl.add_argument("--max-rows", type=int, default=1200)
    p_cl.add_argument("--num-shards", type=int, default=1)
    p_cl.add_argument("--shard-index", type=int, default=None)
    p_cl.add_argument("--mode", choices=("dev_feedback", "final_4dist"), default="final_4dist")
    p_cl.add_argument("--timing-mode", choices=("hardened", "upstream"), default="hardened")
    p_cl.add_argument("--flavor", default="h200")
    p_cl.add_argument("--timeout", default="4h")
    p_cl.add_argument("--dry-run", action="store_true")

    p_bk = sub.add_parser(
        "bulk-data", help="Run resumable generate -> verify -> repair -> contrastive -> SFT pipeline"
    )
    p_bk.add_argument("--tasks", default=str(DEFAULT_TRAIN_TASKS))
    p_bk.add_argument("--teacher-weights", default=None)
    p_bk.add_argument("--threads", type=int, default=8)
    p_bk.add_argument("--max-nebius-usd", type=float, default=NEBIUS_BULK_CAP_USD)
    p_bk.add_argument("--max-hf-usd", type=float, default=HF_JOBS_OVERNIGHT_CAP_USD)
    p_bk.add_argument("--verify-shards", type=int, default=1)
    p_bk.add_argument("--parallel-shards", type=int, default=1)
    p_bk.add_argument("--flavor", default="h200")
    p_bk.add_argument("--timeout", default="4h")
    p_bk.add_argument("--sft-mode", choices=("remote-cpu", "remote-h200", "local"), default="remote-cpu")
    p_bk.add_argument("--cudallm", default=str(DEFAULT_CUDALLM_VERIFIED))
    p_bk.add_argument("--anchors", default=str(DEFAULT_ANCHORS))
    p_bk.add_argument("--sft-out-dir", default=str(DEFAULT_SFT_OUT))
    p_bk.add_argument("--smpo-out", default=str(DEFAULT_SMPO_OUT))
    p_bk.add_argument("--total-target-tokens", type=int, default=20_000_000)
    p_bk.add_argument("--push-to-hub", action="store_true")
    p_bk.add_argument("--hub-repo", default=DEFAULT_HUB_DATASET)
    p_bk.add_argument("--start-stage", choices=BULK_STAGES, default="generate")
    p_bk.add_argument("--stop-stage", choices=BULK_STAGES, default="sft")
    p_bk.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the Wave 3A orchestration CLI."""
    _configure_ssl()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    handlers = {
        "preflight": cmd_preflight,
        "stage0-ab": cmd_stage0_ab,
        "bakeoff": cmd_bakeoff,
        "verify-cudallm": cmd_verify_cudallm,
        "bulk-data": cmd_bulk_data,
    }
    result = handlers[args.command](args)
    sys.stdout.write(json.dumps(result, indent=2, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
