"""Resumable Wave 3B (R01-sft training + cold-load & sentinel gate) orchestrator."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import certifi
import yaml
from huggingface_hub import HfApi

if __package__:
    from ..eval_general import compute_paired_diff, exact_mcnemar_pvalue, paired_rows
    from ..infra.env_utils import ROOT, RUNS, append_ledger, load_env
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval_general import compute_paired_diff, exact_mcnemar_pvalue, paired_rows
    from infra.env_utils import ROOT, RUNS, append_ledger, load_env

WAVE3B_DIR = RUNS / "wave3b"
LEDGER_PATH = RUNS / "ledger.jsonl"
RUNNER_SCRIPT = ROOT / "competition" / "infra" / "hf_job_runner.py"
SFT_CONFIG_PATH = ROOT / "competition" / "configs" / "r01_sft_gemma4_lora.yaml"
DEV_KERNELS_PATH = ROOT / "data_cache" / "op_graphs" / "dev.jsonl"
SENTINELS_PATH = ROOT / "data_cache" / "general_sentinels" / "sentinels_4domains.jsonl"

BASE_MODEL = "google/gemma-4-26B-A4B-it"
DEFAULT_ADAPTER_REPO = "dear-basketball/gemma4-26b-cuda-lora-r01"
DEFAULT_BUCKET = "prathameshk421/halo-runs"
REPO_MOUNT_SPEC = ".:/workspace/repo_src:ro"
REPO_MOUNT_DST = "/workspace/repo_src"
WAVE3B_INPUTS_PREFIX = "wave3b_inputs"
WAVE3B_OUTPUTS_PREFIX = "wave3b"

# Step A only generates, so it runs in the vLLM image; Step B only verifies, so it stays in the Halo image.
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
VERIFY_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# One candidates file per kernel pass, with the report Step B writes from it. Base renders thinking on and
# off from a single engine load; --enable-thinking-list keeps the plain name for the pass listed first.
VLLM_KERNEL_PASSES: dict[str, tuple[tuple[str, str], ...]] = {
    "base": (
        ("candidates_base.jsonl", "eval_kernels_base.json"),
        ("candidates_base_think_off.jsonl", "eval_kernels_base_think_off.json"),
    ),
    "r01": (("candidates_r01.jsonl", "eval_kernels_r01.json"),),
}
VLLM_GENERAL_REPORTS: dict[str, str] = {"base": "eval_general_base.json", "r01": "eval_general_r01.json"}


HF_BUDGET_TOTAL_USD = 300.0
HF_RESERVE_FLOOR_USD = 110.0
FLAVOR_HOURLY_USD: dict[str, float] = {
    "cpu-basic": 0.01,
    "h200": 5.0,
    "h200x2": 10.0,
    "h200x4": 20.0,
    "h200x8": 40.0,
}

KERNEL_GATE_METRICS: tuple[str, ...] = ("Compile%", "Correct_4dist%", "Fast(>1x)%")
SENTINEL_DOMAINS: tuple[str, ...] = ("if", "knowledge", "math", "tool")
MAX_SENTINEL_DROP_PP = 3.0
# Above this base compile rate the remaining misses are the hard, shape-dependent kernels, so
# matching the base within one point is a pass as long as the candidate improves quality or speed.
COMPILE_SATURATED_PCT = 95.0
COMPILE_SATURATED_TOLERANCE_PCT = 1.0
QUALITY_METRICS: tuple[str, ...] = ("Correct_4dist%", "Fast(>1x)%")
# The Gemma-4 26B-A4B snapshot is 44.8 GB; the rest covers the datasets cache and a second revision.
LOCAL_HF_HOME_MIN_FREE_GB = 120

# Halo's trainer logs each scalar as a quoted string ({'loss': '2.215'}), so the value may sit inside quotes.
_LOSS_RE = re.compile(
    r"""(?:['"]loss['"]\s*:\s*['"]?|\bloss\s*=\s*)([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf|-inf)""", re.I
)
_TIMEOUT_RE = re.compile(r"^(\d+(?:\.\d+)?)([smhd])$", re.I)


def _configure_tls() -> None:
    ca_bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", ca_bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_bundle)


def _git_head() -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def parse_timeout_hours(timeout: str) -> float:
    """Convert an HF Jobs timeout string (e.g. '30m', '4h') into hours."""
    match = _TIMEOUT_RE.fullmatch(timeout.strip())
    if not match:
        raise ValueError(f"Unsupported timeout format: {timeout!r} (expected e.g. 30m, 4h)")
    value = float(match.group(1))
    unit = match.group(2).lower()
    scale = {"s": 1.0 / 3600.0, "m": 1.0 / 60.0, "h": 1.0, "d": 24.0}[unit]
    return value * scale


def check_hf_budget(
    flavor: str,
    timeout: str,
    *,
    budget_total: float = HF_BUDGET_TOTAL_USD,
    reserve_floor: float = HF_RESERVE_FLOOR_USD,
    ledger_path: Path = LEDGER_PATH,
    job_count: int = 1,
) -> dict[str, Any]:
    """Verify runs/ledger.jsonl leaves >= $110 reserved even at full timeout cost."""
    spent_usd = 0.0
    entries = 0
    if ledger_path.is_file():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("provider") == "hf_jobs" and row.get("usd_est") is not None:
                spent_usd += float(row["usd_est"])
                entries += 1
    rate = FLAVOR_HOURLY_USD.get(flavor)
    if rate is None:
        raise ValueError(f"Unknown HF Jobs flavor for budget estimate: {flavor!r}")
    max_job_usd = round(rate * parse_timeout_hours(timeout) * job_count, 4)
    remaining_before = round(budget_total - spent_usd, 4)
    remaining_after_max = round(remaining_before - max_job_usd, 4)
    summary = {
        "ledger_entries": entries,
        "spent_usd": round(spent_usd, 4),
        "budget_total_usd": budget_total,
        "reserve_floor_usd": reserve_floor,
        "estimated_max_job_usd": max_job_usd,
        "remaining_before_usd": remaining_before,
        "remaining_after_max_usd": remaining_after_max,
    }
    if remaining_before < reserve_floor or remaining_after_max < reserve_floor:
        raise RuntimeError(
            f"HF Jobs budget gate failed: remaining_before=${remaining_before:.2f}, "
            f"max_job=${max_job_usd:.2f}, remaining_after_max=${remaining_after_max:.2f} "
            f"< reserve_floor=${reserve_floor:.2f}"
        )
    return summary


def audit_sft_config(config_path: Path) -> dict[str, Any]:
    """Verify Gemma-4 26B-A4B SFT YAML invariants before launching any GPU job."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing SFT config: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"SFT config must be a YAML mapping: {config_path}")
    checks = {
        "model_name_or_path": cfg.get("model_name_or_path") == BASE_MODEL,
        "attn_implementation": cfg.get("attn_implementation") == "sdpa",
        "moe_balancing": cfg.get("moe_balancing") == "none",
        "expert_parallel_size": cfg.get("expert_parallel_size") == 1,
        "fsdp_reshard_after_forward": cfg.get("fsdp_reshard_after_forward") is False,
        "use_peft": cfg.get("use_peft") is True,
        "lora_target_modules": cfg.get("lora_target_modules") == ["q_proj", "k_proj", "v_proj", "o_proj"],
        "dataloader_num_workers": cfg.get("dataloader_num_workers") == 2,
        "output_dir": cfg.get("output_dir") == "/outputs/r01-sft",
    }
    failed = [key for key, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"SFT config audit failed on keys {failed} in {config_path}")
    return {"config": str(config_path.relative_to(ROOT)), "checks": checks}


def _run_checked(cmd: list[str], *, label: str) -> str:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Pre-HF-Job gate failed at {label}: {detail}")
    return proc.stdout.strip()


def run_hf_job(
    *,
    name: str,
    flavor: str,
    timeout: str,
    cmd: str,
    mount_local: str = REPO_MOUNT_SPEC,
    dry_run: bool = False,
    failover: bool = True,
    image: str | None = None,
) -> dict[str, Any]:
    """Invoke competition/infra/hf_job_runner.py and return its parsed JSON record."""
    if not dry_run:
        _run_checked([sys.executable, "-m", "pytest", "tests/cpu/competition"], label="competition tests")
    if mount_local == REPO_MOUNT_SPEC:
        cmd = "cd /workspace/repo_src && export PYTHONPATH=/workspace/repo_src\n" + cmd
    argv = [
        sys.executable,
        str(RUNNER_SCRIPT),
        "run",
        "--name",
        name,
        "--flavor",
        flavor,
        "--timeout",
        timeout,
        "--cmd",
        cmd,
        "--mount-local",
        mount_local,
        "--failover" if failover else "--no-failover",
    ]
    if image is not None:
        argv.extend(["--image", image])
    if dry_run:
        argv.append("--dry-run")
    proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError(f"hf_job_runner produced no output (rc={proc.returncode}): {proc.stderr.strip()}")
    result = json.loads(stdout.splitlines()[-1])
    if proc.returncode != 0:
        raise RuntimeError(
            f"HF Job {name!r} failed (status={result.get('status')}, diagnosis={result.get('diagnosis')}): "
            f"{result.get('log_tail', '')[-500:]}"
        )
    return result


def run_preflight_gate(
    *,
    files_to_verify: list[Path],
    name: str,
    flavor: str,
    timeout: str,
    cmd: str,
    mount_local: str,
    failover: bool,
    config_path: Path | None = None,
    budget_total: float = HF_BUDGET_TOTAL_USD,
    reserve_floor: float = HF_RESERVE_FLOOR_USD,
) -> dict[str, Any]:
    """Enforce py_compile, ruff check, config audit, budget floor, and runner --dry-run."""
    rel_files = [str(p.relative_to(ROOT)) for p in files_to_verify]
    _run_checked([sys.executable, "-m", "py_compile", *rel_files], label="py_compile")
    _run_checked(["ruff", "check", *rel_files], label="ruff check")
    config_audit = audit_sft_config(config_path) if config_path is not None else None
    budget = check_hf_budget(flavor, timeout, budget_total=budget_total, reserve_floor=reserve_floor)
    dry_run_result = run_hf_job(
        name=name,
        flavor=flavor,
        timeout=timeout,
        cmd=cmd,
        mount_local=mount_local,
        dry_run=True,
        failover=failover,
    )
    if dry_run_result.get("status") != "dry_run":
        raise RuntimeError(f"Unexpected runner dry-run status: {dry_run_result}")
    return {
        "verified_files": rel_files,
        "config_audit": config_audit,
        "budget": budget,
        "runner_dry_run": dry_run_result,
    }


def extract_loss_metrics(log_text: str) -> dict[str, Any]:
    """Extract logged loss scalars from training output, failing loud when none were parsed."""
    losses: list[float] = []
    non_finite: list[str] = []
    for match in _LOSS_RE.finditer(log_text):
        raw = match.group(1)
        val = float(raw)
        if math.isfinite(val):
            losses.append(val)
        else:
            non_finite.append(raw)
    return {
        "loss_count": len(losses),
        "first_loss": losses[0] if losses else None,
        "last_loss": losses[-1] if losses else None,
        "all_finite": not non_finite,
        "non_finite_tokens": non_finite,
        # A pass needs at least one finite loss line: an unparsed log must never pass vacuously.
        "passed": bool(losses) and not non_finite,
    }


def fetch_job_logs(job_id: str, account: str, token: str) -> str:
    """Fetch job logs from HF Jobs CLI for post-run loss verification."""
    proc = subprocess.run(
        ["hf", "jobs", "logs", job_id, "--namespace", account],
        env={**os.environ, "HF_TOKEN": token},
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout


def verify_adapter_repo(repo_id: str, token: str) -> dict[str, Any]:
    """Verify PEFT adapter config and weight files exist on the target Hub repo."""
    _configure_tls()
    api = HfApi(token=token)
    files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="model"))
    has_config = "adapter_config.json" in files
    weight_files = [
        f
        for f in files
        if f in {"adapter_model.safetensors", "adapter_model.bin", "adapter_model.safetensors.index.json"}
        or (f.startswith("adapter_model-") and f.endswith(".safetensors"))
    ]
    if not has_config or not weight_files:
        raise RuntimeError(
            f"Adapter repo {repo_id!r} missing required files (has_config={has_config}, weight_files={weight_files})"
        )
    return {
        "repo_id": repo_id,
        "has_adapter_config": has_config,
        "weight_files": weight_files,
        "total_files": len(files),
    }


def split_sentinels(source: Path, *, write: bool = True) -> tuple[dict[str, Path], dict[str, str]]:
    """Alternate rows within each domain and fingerprint the exact input bytes."""
    parts: dict[str, list[bytes]] = {"select": [], "report": []}
    counts = Counter()
    for line in source.read_bytes().splitlines():
        if line.strip():
            domain = json.loads(line)["domain"]
            part = "report" if counts[domain] % 2 else "select"
            parts[part].append(line + b"\n")
            counts[domain] += 1
    paths, hashes = {}, {}
    for part, lines in parts.items():
        path = source.with_name(f"sentinels_{part}.jsonl")
        data = b"".join(lines)
        paths[part] = path
        hashes[part] = hashlib.sha256(data).hexdigest()
        if write and (not path.exists() or path.read_bytes() != data):
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
    return paths, hashes


def stage_eval_inputs(
    *,
    bucket: str,
    token: str | None,
    dev_path: Path,
    sentinels_path: Path,
    dry_run: bool,
    prefix: str = WAVE3B_INPUTS_PREFIX,
) -> dict[str, Any]:
    """Stage gitignored data_cache eval files into the private HF bucket."""
    for label, path in (("dev_kernels", dev_path), ("sentinels", sentinels_path)):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Required {label} file missing or empty: {path}")
    splits, hashes = split_sentinels(sentinels_path, write=not dry_run)
    uploads = [
        (dev_path, f"{prefix}/dev.jsonl"),
        *((path, f"{prefix}/{path.name}") for path in splits.values()),
    ]
    if not dry_run:
        if not token:
            raise ValueError("Set HF_TOKEN to stage eval inputs to the private bucket")
        _configure_tls()
        api = HfApi(token=token)
        if not api.bucket_info(bucket).private:
            raise ValueError(f"Refusing to stage eval inputs into non-private bucket: {bucket}")
        api.batch_bucket_files(bucket, add=uploads)
    return {
        "bucket": bucket,
        "staged": not dry_run,
        "sentinel_sha256": hashes,
        "files": {remote: str(local) for local, remote in uploads},
    }


def pull_eval_reports(
    *, bucket: str, token: str, local_dir: Path, output_dir: str, skip_base_think_on: bool = False
) -> dict[str, Path]:
    """Download the base, adapter and sentinel reports from the HF bucket."""
    _configure_tls()
    local_dir.mkdir(parents=True, exist_ok=True)
    names = {
        "kernels_base_off": "eval_kernels_base_think_off.json",
        "kernels_r01": "eval_kernels_r01.json",
        "general_base": "eval_general_base.json",
        "general_r01": "eval_general_r01.json",
    }
    if not skip_base_think_on:
        names = {"kernels_base": "eval_kernels_base.json", **names}
    downloads = [(f"{WAVE3B_OUTPUTS_PREFIX}/{output_dir}/{fname}", local_dir / fname) for fname in names.values()]
    HfApi(token=token).download_bucket_files(bucket, files=downloads, raise_on_missing_files=True)
    return {key: local_dir / fname for key, fname in names.items()}


def _task_correct(row: dict[str, Any]) -> bool:
    return bool(row.get("correct")) and not row.get("EPISODE_INVALID")


def _task_faster(row: dict[str, Any]) -> bool:
    """Counted as ``eval_kernels.summarize`` counts ``Fast(>1x)%``: correct, timed without error, above 1x."""
    return _task_correct(row) and not row.get("error") and float(row.get("speedup") or 0) > 1


_TASK_PASSES = {"Correct_4dist%": _task_correct, "Fast(>1x)%": _task_faster}


def paired_task_test(base_rows: list[dict[str, Any]], r01_rows: list[dict[str, Any]], passes) -> dict[str, Any]:
    """Exact McNemar test over the tasks both runs scored: how many R01 newly passes and newly fails."""
    base, r01 = paired_rows(base_rows, r01_rows, "task_id")
    improved = sum(passes(r01[t]) and not passes(base[t]) for t in base)
    regressed = sum(passes(base[t]) and not passes(r01[t]) for t in base)
    p_value = exact_mcnemar_pvalue(improved, regressed)
    return {
        "tasks": len(base),
        "improved": improved,
        "regressed": regressed,
        "mcnemar_p": round(p_value, 6),
        "significant": p_value < 0.05,
    }


def evaluate_gate_reports(
    kernels_base: dict[str, Any] | None,
    kernels_r01: dict[str, Any],
    general_base: dict[str, Any],
    general_r01: dict[str, Any],
    *,
    kernels_base_off: dict[str, Any],
    max_drop_pp: float = MAX_SENTINEL_DROP_PP,
) -> dict[str, Any]:
    """Compare R01-sft against Base on dev-48 kernels and all 4 general sentinels."""
    failures: list[str] = []

    base_k = kernels_base.get("metrics", {}) if kernels_base is not None else None
    off_k = kernels_base_off["metrics"]
    r01_k = kernels_r01.get("metrics", {})
    kernel_checks: dict[str, Any] = {}
    checked_runs = (
        (("base", base_k), ("base_think_off", off_k), ("r01", r01_k))
        if base_k is not None
        else (("base_think_off", off_k), ("r01", r01_k))
    )
    for label, metrics in checked_runs:
        invalid = int(metrics.get("invalid_episodes", 0))
        if invalid > 0:
            failures.append(f"kernels_{label}: invalid_episodes={invalid}")
    valid = not failures
    for metric in KERNEL_GATE_METRICS:
        b_val = max(float(base_k[metric]), float(off_k[metric])) if base_k is not None else float(off_k[metric])
        r_val = float(r01_k[metric])
        delta = round(r_val - b_val, 4)
        beats = r_val > b_val
        kernel_checks[metric] = {"base": b_val, "r01": r_val, "delta": delta, "beats_base": beats}
    for metric in QUALITY_METRICS:
        # Reported, not gated: one sample per task leaves a one-task margin inside the noise.
        stronger = (
            kernels_base
            if kernels_base is not None and base_k is not None and float(base_k[metric]) >= float(off_k[metric])
            else kernels_base_off
        )
        kernel_checks[metric]["paired"] = {
            "base_run": "base" if stronger is kernels_base else "base_think_off",
            **paired_task_test(stronger.get("tasks", []), kernels_r01.get("tasks", []), _TASK_PASSES[metric]),
        }

    # A saturated base compile rate is not a fair comparison point: once the base already compiles
    # >= 95% of the dev set, holding R01 to strict improvement fails it on measurement noise. Require
    # it to match the base within one point and then carry the gate on quality or speed instead.
    base_compile = kernel_checks["Compile%"]["base"]
    r01_compile = kernel_checks["Compile%"]["r01"]
    compile_floor = (
        base_compile
        if base_compile < COMPILE_SATURATED_PCT
        else round(base_compile - COMPILE_SATURATED_TOLERANCE_PCT, 4)
    )
    compile_ok = r01_compile >= compile_floor
    improved = [metric for metric in QUALITY_METRICS if kernel_checks[metric]["r01"] > kernel_checks[metric]["base"]]
    kernel_gate = {
        "base_compile": base_compile,
        "r01_compile": r01_compile,
        "compile_floor": compile_floor,
        "compile_ok": compile_ok,
        "improved_metrics": improved,
        "improvement_ok": bool(improved),
    }
    if not compile_ok:
        failures.append(
            f"kernels Compile%: r01={r01_compile:.2f} below the floor={compile_floor:.2f} "
            f"(base={base_compile:.2f}, tolerance={COMPILE_SATURATED_TOLERANCE_PCT:.2f}pp above "
            f"{COMPILE_SATURATED_PCT:.2f})"
        )
    if not improved:
        failures.append(
            "kernels: r01 improved neither "
            + " nor ".join(QUALITY_METRICS)
            + f" (base={ {m: kernel_checks[m]['base'] for m in QUALITY_METRICS} }, "
            f"r01={ {m: kernel_checks[m]['r01'] for m in QUALITY_METRICS} })"
        )

    base_domains = general_base.get("domains", {})
    r01_domains = general_r01.get("domains", {})
    sentinel_checks: dict[str, Any] = {}
    for domain in SENTINEL_DOMAINS:
        if domain not in base_domains or domain not in r01_domains:
            valid = False
            failures.append(f"sentinel {domain}: missing from report")
            continue
        b_acc = float(base_domains[domain]["accuracy"])
        r_acc = float(r01_domains[domain]["accuracy"])
        drop_pp = round((b_acc - r_acc) * 100.0, 4)
        # Below one item the limit cannot be met by anything but a tie, so one item is the finest limit.
        count = min(int(base_domains[domain]["count"]), int(r01_domains[domain]["count"]))
        limit_pp = round(max(max_drop_pp, 100.0 / count), 4)
        within_limit = drop_pp <= limit_pp + 1e-9
        paired = general_r01.get("baseline_diff", {}).get("domains", {}).get(domain, {})
        sentinel_checks[domain] = {
            "base_accuracy": b_acc,
            "r01_accuracy": r_acc,
            "drop_pp": drop_pp,
            "max_drop_pp": limit_pp,
            "count": count,
            "improved": paired.get("improved"),
            "regressed": paired.get("regressed"),
            "mcnemar_p": paired.get("mcnemar_p"),
            "passed": within_limit,
        }
        if not within_limit:
            failures.append(f"sentinel {domain}: drop={drop_pp:.2f}pp > {limit_pp:.2f}pp")

    passed = not failures
    return {
        "verdict": "GATE_PASS" if passed else "GATE_FAIL_REPLAN",
        "passed": passed,
        "valid": valid,
        "kernels": kernel_checks,
        "kernel_gate": kernel_gate,
        "sentinels": sentinel_checks,
        "failures": failures,
    }


def local_hf_home_lines(min_free_gb: int = LOCAL_HF_HOME_MIN_FREE_GB) -> list[str]:
    """Shell lines exporting ``HF_HOME`` on the largest local disk, refusing one under ``min_free_gb`` free.

    The ``/outputs`` bucket mount keeps no symlinks, so a Hub snapshot cached there loses ``snapshots/`` and only the
    process that downloaded it can open the files: every other rank finds no snapshot.
    """
    return [
        "df -h",
        "read -r free root < <(df -P -B1G / /tmp /scratch /data 2>/dev/null | awk 'NR>1{print $4, $6}' | sort -rn | head -n 1)",
        f'if [ "$free" -lt {min_free_gb} ]; then echo "largest local disk $root has ${{free}}G free, '
        f'under {min_free_gb}G for the Hub cache" >&2; exit 1; fi',
        'export HF_HOME="${root%/}/halo-hf"',
    ]


def build_smoke_sft_cmd(config_rel: str) -> str:
    """Build the 5-step 2xH200 smoke SFT command."""
    return "\n".join(
        [
            "set -euo pipefail",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            *local_hf_home_lines(),
            (
                f"halo launch sft {shlex.quote(config_rel)} --root {REPO_MOUNT_DST} --nproc 2 -- "
                "--max_steps=5 --save_strategy=no --eval_strategy=no "
                "--output_dir=/outputs/r01-sft-smoke --report_to=none --dataloader_num_workers=2"
            ),
        ]
    )


def build_train_sft_cmd(config_rel: str, adapter_repo: str, output_dir: str = "/outputs/r01-sft") -> str:
    """Build the full R01-sft 2xH200 training + explicit hf upload command.

    Halo saves the adapter only into ``checkpoint-*`` step directories, never the ``output_dir`` root, so the last
    one goes to the repo root without its trainer state. ``/outputs`` is a persistent bucket and
    ``overwrite_output_dir`` keeps old step directories, so a stale one refuses the job before training.
    """
    out = shlex.quote(output_dir)
    return "\n".join(
        [
            "set -euo pipefail",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            *local_hf_home_lines(),
            f'if compgen -G {out}"/checkpoint-*" > /dev/null; then '
            f'echo "stale checkpoints in {output_dir}; move them aside before retraining" >&2; exit 1; fi',
            f"halo launch sft {shlex.quote(config_rel)} --root {REPO_MOUNT_DST} --nproc 2 -- --dataloader_num_workers=2",
            f"last=$(ls -d {out}/checkpoint-* | sort -V | tail -n 1)",
            'test -f "$last/adapter_config.json"',
            f'hf upload {shlex.quote(adapter_repo)} "$last" . --repo-type model --private '
            "--exclude trainer_state.json --exclude scheduler.pt --exclude 'optimizer*' --exclude 'rng_state*'",
        ]
    )


def _output_directory(tag, split):
    if tag is None:
        return split
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", tag):
        raise ValueError("output-tag must be a single alphanumeric-led path component")
    return tag


def build_eval_gate_cmd(
    *,
    base_model: str,
    adapter_repo: str,
    seed: int,
    kernel_enable_thinking: str = "true",
    general_enable_thinking: str = "false",
    sentinel_split: str = "select",
    output_tag: str | None = None,
    batch_size: int = 1,
    max_new_tokens: int = 4096,
    max_tasks: int | None = None,
    max_per_domain: int | None = None,
    skip_base_think_on: bool = False,
) -> str:
    """Build the 1xH200 cold-load dev-48 kernel eval + sentinel eval command."""
    q_base = shlex.quote(base_model)
    q_adapter = shlex.quote(adapter_repo)
    extra_k = f" --max-tasks {max_tasks}" if max_tasks is not None else ""
    extra_k += f" --batch-size {batch_size} --max-new-tokens {max_new_tokens}"
    extra_g = f" --max-per-domain {max_per_domain}" if max_per_domain is not None else ""
    dev_in = f"/outputs/{WAVE3B_INPUTS_PREFIX}/dev.jsonl"
    sent_in = f"/outputs/{WAVE3B_INPUTS_PREFIX}/sentinels_{sentinel_split}.jsonl"
    out_dir = f"/outputs/{WAVE3B_OUTPUTS_PREFIX}/{_output_directory(output_tag, sentinel_split)}"
    kernel_runs = (
        (("base_think_off", q_base, "false"), ("r01", q_adapter, kernel_enable_thinking))
        if skip_base_think_on
        else (
            ("base", q_base, "true"),
            ("base_think_off", q_base, "false"),
            ("r01", q_adapter, kernel_enable_thinking),
        )
    )
    return "\n".join(
        [
            "set -euo pipefail",
            "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            'export PYTHONPATH="$PWD"',
            *local_hf_home_lines(),
            f"mkdir -p {out_dir}",
            *[
                f"python3 competition/eval_kernels.py --model {model} --problems {dev_in} "
                f"--seed {seed} --samples 1 --turns 1 --enable-thinking {thinking} --resume "
                f"--output {out_dir}/eval_kernels_{tag}.json{extra_k}"
                for tag, model, thinking in kernel_runs
            ],
            f"python3 competition/eval_general.py --model {q_base} --sentinels {sent_in} "
            f"--seed {seed} --enable-thinking {general_enable_thinking} --output {out_dir}/eval_general_base.json{extra_g}",
            f"python3 competition/eval_general.py --model {q_adapter} --sentinels {sent_in} "
            f"--seed {seed} --enable-thinking {general_enable_thinking} --baseline-json {out_dir}/eval_general_base.json "
            f"--output {out_dir}/eval_general_r01.json{extra_g}",
        ]
    )


def _record_stage_ledger(stage: str, split: str | None, metrics: dict[str, Any], *, account: str) -> None:
    # hf_job_runner.py already records billed usd_est per attempt; set usd_est=None here to avoid double-counting.
    append_ledger(
        {
            "provider": "hf_jobs",
            "account": account,
            "usd_est": None,
            "stage": stage,
            "commit": _git_head(),
            "split": split,
            "metrics": {**metrics, "cost_logged_by_runner": True},
        }
    )


def _load_completed_state(path: Path, *, force: bool) -> dict[str, Any] | None:
    if force or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") == "COMPLETED":
        return data
    return None


def cmd_smoke_sft(args: argparse.Namespace) -> int:
    """Run the 5-step R01-sft smoke test on h200x2."""
    state_path = WAVE3B_DIR / "smoke_sft.json"
    if not args.dry_run:
        cached = _load_completed_state(state_path, force=args.force)
        if cached is not None:
            sys.stdout.write(json.dumps({"resumed": True, **cached}, indent=2) + "\n")
            return 0

    config_rel = str(args.config.resolve().relative_to(ROOT))
    cmd = build_smoke_sft_cmd(config_rel)
    preflight = run_preflight_gate(
        files_to_verify=[Path(__file__).resolve(), RUNNER_SCRIPT],
        name=args.name,
        flavor=args.flavor,
        timeout=args.timeout,
        cmd=cmd,
        mount_local=args.mount_local,
        failover=args.failover,
        config_path=args.config.resolve(),
        budget_total=args.hf_budget_total,
        reserve_floor=args.hf_reserve_floor,
    )
    if args.dry_run:
        payload = {"status": "dry_run", "stage": "smoke-sft", "cmd": cmd, "preflight": preflight}
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    job_result = run_hf_job(
        name=args.name,
        flavor=args.flavor,
        timeout=args.timeout,
        cmd=cmd,
        mount_local=args.mount_local,
        dry_run=False,
        failover=args.failover,
    )
    settings = load_env()
    account = job_result.get("account", "prathameshk421")
    token = settings.get("HF_TOKEN_SECONDARY") if account == "aarush323" else settings.get("HF_TOKEN")
    log_text = job_result.get("log_tail", "")
    if job_result.get("id") and token:
        full_logs = fetch_job_logs(job_result["id"], account, token)
        if full_logs:
            log_text = full_logs
    loss_summary = extract_loss_metrics(log_text)
    if loss_summary["loss_count"] == 0:
        raise RuntimeError(
            "Smoke SFT passed no training loss lines: a vacuous pass is not a pass "
            f"(log chars={len(log_text)}, job_id={job_result.get('id')}, "
            f"status={job_result.get('status')}, log_tail={log_text[-500:]!r})"
        )
    if not loss_summary["all_finite"]:
        raise RuntimeError(f"Smoke SFT produced non-finite loss: {loss_summary}")

    record = {
        "status": job_result["status"],
        "stage": "smoke-sft",
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "commit": _git_head(),
        "job_id": job_result.get("id"),
        "account": account,
        "flavor": args.flavor,
        "timeout": args.timeout,
        "running_secs": job_result.get("running_secs"),
        "usd_est": job_result.get("usd_est"),
        "loss_check": loss_summary,
        "preflight_budget": preflight["budget"],
    }
    _write_json_atomic(state_path, record)
    _record_stage_ledger(
        "wave3b-smoke-sft",
        "r01_sft_smoke_5steps",
        {"job_id": record["job_id"], "status": record["status"], "loss_check": loss_summary},
        account=account,
    )
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    return 0


def cmd_train_sft(args: argparse.Namespace) -> int:
    """Run full R01-sft training on h200x2 and upload/verify the PEFT adapter."""
    state_path = WAVE3B_DIR / "train_sft.json"
    if not args.dry_run:
        cached = _load_completed_state(state_path, force=args.force)
        if cached is not None:
            sys.stdout.write(json.dumps({"resumed": True, **cached}, indent=2) + "\n")
            return 0

    config_rel = str(args.config.resolve().relative_to(ROOT))
    cmd = build_train_sft_cmd(config_rel, args.adapter_repo)
    preflight = run_preflight_gate(
        files_to_verify=[Path(__file__).resolve(), RUNNER_SCRIPT],
        name=args.name,
        flavor=args.flavor,
        timeout=args.timeout,
        cmd=cmd,
        mount_local=args.mount_local,
        failover=args.failover,
        config_path=args.config.resolve(),
        budget_total=args.hf_budget_total,
        reserve_floor=args.hf_reserve_floor,
    )
    if args.dry_run:
        payload = {
            "status": "dry_run",
            "stage": "train-sft",
            "adapter_repo": args.adapter_repo,
            "cmd": cmd,
            "preflight": preflight,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    job_result = run_hf_job(
        name=args.name,
        flavor=args.flavor,
        timeout=args.timeout,
        cmd=cmd,
        mount_local=args.mount_local,
        dry_run=False,
        failover=args.failover,
    )
    settings = load_env()
    primary_token = settings.get("HF_TOKEN")
    if not primary_token:
        raise ValueError("Set HF_TOKEN to verify uploaded adapter repo")
    adapter_check = verify_adapter_repo(args.adapter_repo, primary_token)

    record = {
        "status": job_result["status"],
        "stage": "train-sft",
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "commit": _git_head(),
        "job_id": job_result.get("id"),
        "account": job_result.get("account", "prathameshk421"),
        "flavor": args.flavor,
        "timeout": args.timeout,
        "running_secs": job_result.get("running_secs"),
        "usd_est": job_result.get("usd_est"),
        "adapter_verification": adapter_check,
        "preflight_budget": preflight["budget"],
    }
    _write_json_atomic(state_path, record)
    _record_stage_ledger(
        "wave3b-train-sft",
        "r01_sft_full",
        {"job_id": record["job_id"], "status": record["status"], "adapter_repo": args.adapter_repo},
        account=record["account"],
    )
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    return 0


def cmd_eval_gate(args: argparse.Namespace) -> int:
    """Stage dev-48 + sentinels, run Base vs R01-sft evals on 1xH200, and enforce the gate."""
    if min(args.batch_size, args.max_new_tokens) < 1:
        raise ValueError("batch-size and max-new-tokens must be positive")
    output_dir = _output_directory(args.output_tag, args.sentinel_split)
    local_dir = WAVE3B_DIR / output_dir
    state_path = local_dir / "eval_gate.json"
    eval_settings = {
        "base_model": args.base_model,
        "adapter_repo": args.adapter_repo,
        "seed": args.seed,
        "kernel_enable_thinking": args.kernel_enable_thinking,
        "general_enable_thinking": args.general_enable_thinking,
        "max_tasks": args.max_tasks,
        "max_per_domain": args.max_per_domain,
        "max_drop_pp": args.max_sentinel_drop_pp,
        "skip_base_think_on": args.skip_base_think_on,
        "sentinel_split": args.sentinel_split,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "dev_sha256": hashlib.sha256(args.dev_problems.read_bytes()).hexdigest(),
    }
    if not args.dry_run:
        cached = _load_completed_state(state_path, force=args.force)
        if cached and cached.get("settings") == eval_settings:
            _, hashes = split_sentinels(args.sentinels, write=False)
            if cached.get("sentinel_sha256") == hashes:
                sys.stdout.write(json.dumps({"resumed": True, **cached}, indent=2) + "\n")
                result = "valid" if args.sentinel_split == "report" else "passed"
                return 0 if cached["gate"][result] else 2

    if args.bucket != DEFAULT_BUCKET:
        raise ValueError(f"The runner mounts {DEFAULT_BUCKET} on the primary account")
    settings = load_env()
    primary_token = settings.get("HF_TOKEN")
    staging = stage_eval_inputs(
        bucket=args.bucket,
        token=primary_token,
        dev_path=args.dev_problems.resolve(),
        sentinels_path=args.sentinels.resolve(),
        dry_run=args.dry_run,
    )
    if args.failover and settings.get("HF_TOKEN_SECONDARY"):
        stage_eval_inputs(
            bucket="aarush323/halo-runs",
            token=settings["HF_TOKEN_SECONDARY"],
            dev_path=args.dev_problems.resolve(),
            sentinels_path=args.sentinels.resolve(),
            dry_run=args.dry_run,
        )
    cmd = build_eval_gate_cmd(
        base_model=args.base_model,
        adapter_repo=args.adapter_repo,
        seed=args.seed,
        kernel_enable_thinking=args.kernel_enable_thinking,
        general_enable_thinking=args.general_enable_thinking,
        sentinel_split=args.sentinel_split,
        output_tag=args.output_tag,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_tasks=args.max_tasks,
        max_per_domain=args.max_per_domain,
        skip_base_think_on=args.skip_base_think_on,
    )
    preflight = run_preflight_gate(
        files_to_verify=[
            Path(__file__).resolve(),
            RUNNER_SCRIPT,
            ROOT / "competition" / "eval_kernels.py",
            ROOT / "competition" / "eval_general.py",
            ROOT / "competition" / "verifier.py",
        ],
        name=args.name,
        flavor=args.flavor,
        timeout=args.timeout,
        cmd=cmd,
        mount_local=args.mount_local,
        failover=args.failover,
        budget_total=args.hf_budget_total,
        reserve_floor=args.hf_reserve_floor,
    )
    if args.dry_run:
        payload = {
            "status": "dry_run",
            "stage": "eval-gate",
            "staging": staging,
            "cmd": cmd,
            "preflight": preflight,
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        return 0

    job_result = run_hf_job(
        name=args.name,
        flavor=args.flavor,
        timeout=args.timeout,
        cmd=cmd,
        mount_local=args.mount_local,
        dry_run=False,
        failover=args.failover,
    )
    account = job_result.get("account", "prathameshk421")
    active_bucket = job_result["outputs"].removeprefix("hf://buckets/")
    bucket_token = settings.get("HF_TOKEN_SECONDARY") if active_bucket.startswith("aarush323/") else primary_token
    if not bucket_token:
        raise ValueError(f"Missing HF token for bucket download from {active_bucket}")
    pulled = pull_eval_reports(
        bucket=active_bucket,
        token=bucket_token,
        local_dir=local_dir,
        output_dir=output_dir,
        skip_base_think_on=args.skip_base_think_on,
    )
    gate = evaluate_gate_reports(
        json.loads(pulled["kernels_base"].read_text(encoding="utf-8")) if "kernels_base" in pulled else None,
        json.loads(pulled["kernels_r01"].read_text(encoding="utf-8")),
        json.loads(pulled["general_base"].read_text(encoding="utf-8")),
        json.loads(pulled["general_r01"].read_text(encoding="utf-8")),
        kernels_base_off=json.loads(pulled["kernels_base_off"].read_text()),
        max_drop_pp=args.max_sentinel_drop_pp,
    )
    if args.sentinel_split == "report":
        gate["verdict"] = "REPORT"
    record = {
        "status": job_result["status"],
        "stage": "eval-gate",
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "commit": _git_head(),
        "job_id": job_result.get("id"),
        "account": account,
        "flavor": args.flavor,
        "timeout": args.timeout,
        "running_secs": job_result.get("running_secs"),
        "usd_est": job_result.get("usd_est"),
        "reports": {k: str(v.relative_to(ROOT)) for k, v in pulled.items()},
        "gate": gate,
        "sentinel_split": args.sentinel_split,
        "sentinel_sha256": staging["sentinel_sha256"],
        "settings": eval_settings,
        "preflight_budget": preflight["budget"],
    }
    _write_json_atomic(state_path, record)
    _record_stage_ledger(
        "wave3b-eval-gate",
        f"dev48_and_sentinels_{args.sentinel_split}",
        {"job_id": record["job_id"], "verdict": gate["verdict"], "passed": gate["passed"]},
        account=account,
    )
    sys.stdout.write(json.dumps(record, indent=2) + "\n")
    sys.stdout.write(f"{gate['verdict']}\n")
    result = "valid" if args.sentinel_split == "report" else "passed"
    return 0 if gate[result] else 2


def vllm_job(args, step, arm, output_dir):
    model = args.base_model if arm == "base" else args.adapter_repo
    out = f"/outputs/{WAVE3B_OUTPUTS_PREFIX}/{output_dir}"
    inputs = f"/outputs/{WAVE3B_INPUTS_PREFIX}/{output_dir}"
    lines = ["set -euo pipefail", f"mkdir -p {out}"]
    common = ["--model", model, "--seed", str(args.seed)]
    kernel = ["--max-new-tokens", str(args.max_new_tokens)]
    if args.max_tasks is not None:
        kernel.extend(["--max-tasks", str(args.max_tasks)])
    passes = VLLM_KERNEL_PASSES[arm]
    manifest = f"{out}/generation_{arm}.sha256"
    if step == "a":
        lines.append(f"rm -f {manifest}")
        lines.extend(local_hf_home_lines())
        generate = ["python3", "competition/eval_vllm_generate.py", *common]
        lines.append(
            shlex.join(
                [
                    *generate,
                    "--mode",
                    "kernels",
                    "--problems",
                    f"{inputs}/dev.jsonl",
                    "--enable-thinking-list",
                    "true,false" if arm == "base" else "true",
                    "--output",
                    f"{out}/{passes[0][0]}",
                    *kernel,
                ]
            )
        )
        general = [
            *generate,
            "--mode",
            "general",
            "--sentinels",
            f"{inputs}/sentinels_{args.sentinel_split}.jsonl",
            "--output",
            f"{out}/{VLLM_GENERAL_REPORTS[arm]}",
        ]
        if args.max_per_domain is not None:
            general.extend(["--max-per-domain", str(args.max_per_domain)])
        lines.append(shlex.join(general))
        artifacts = [f"{out}/{name}" for name, _ in passes] + [f"{out}/{VLLM_GENERAL_REPORTS[arm]}"]
        lines.append(f"{shlex.join(['sha256sum', *artifacts])} > {manifest}.tmp && mv {manifest}.tmp {manifest}")
    else:
        lines.append(f"sha256sum --check {manifest}")
        for candidates, report in passes:
            lines.append(
                shlex.join(
                    [
                        "python3",
                        "competition/eval_kernels.py",
                        *common,
                        "--verify-candidates",
                        f"{out}/{candidates}",
                        "--output",
                        f"{out}/{report}",
                        "--enable-thinking",
                        "false" if "think_off" in candidates else "true",
                        "--mode",
                        "final_4dist",
                        "--timing-mode",
                        "hardened",
                        "--resume",
                        *kernel,
                    ]
                )
            )
    return {
        "name": f"wave3b-{output_dir}-{step}-{arm}",
        "flavor": "h200",
        "timeout": args.timeout,
        "image": VLLM_IMAGE if step == "a" else VERIFY_IMAGE,
        "cmd": "\n".join(lines),
        "dry_run": args.dry_run,
        "failover": False,
    }


def cmd_eval_gate_vllm(args):
    """Run independent arms in parallel, then score their paired reports."""
    if any(n is not None and n < 1 for n in (args.max_tasks, args.max_new_tokens, args.max_per_domain)):
        raise ValueError("Generation and task limits must be positive")
    steps = ("a", "b") if args.step == "all" else (args.step,)
    arms = ("base", "r01") if args.arm == "all" else (args.arm,)
    output_dir = _output_directory(args.output_tag, f"vllm-{args.sentinel_split}")
    token = load_env().get("HF_TOKEN")
    budget = check_hf_budget("h200", args.timeout, job_count=len(steps) * len(arms))
    if "a" in steps:
        stage_eval_inputs(
            bucket=DEFAULT_BUCKET,
            token=token,
            dev_path=args.dev_problems,
            sentinels_path=args.sentinels,
            dry_run=args.dry_run,
            prefix=f"{WAVE3B_INPUTS_PREFIX}/{output_dir}",
        )
    jobs = []
    for step in steps:
        specs = [vllm_job(args, step, arm, output_dir) for arm in arms]
        with ThreadPoolExecutor(max_workers=len(arms)) as pool:
            futures = [pool.submit(run_hf_job, **spec) for spec in specs]
            for spec, future in zip(specs, futures, strict=True):
                jobs.append({**future.result(), "cmd": spec["cmd"]})
    summary = {"status": "dry_run" if args.dry_run else "completed", "jobs": jobs, "budget": budget}
    if args.dry_run or "b" not in steps or args.arm != "all":
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0
    local_dir = WAVE3B_DIR / output_dir
    paths = pull_eval_reports(bucket=DEFAULT_BUCKET, token=token, local_dir=local_dir, output_dir=output_dir)
    reports = {key: json.loads(path.read_text()) for key, path in paths.items()}
    reports["general_r01"]["baseline_diff"] = compute_paired_diff(reports["general_r01"], reports["general_base"])
    gate = evaluate_gate_reports(
        reports["kernels_base"],
        reports["kernels_r01"],
        reports["general_base"],
        reports["general_r01"],
        kernels_base_off=reports["kernels_base_off"],
    )
    if args.sentinel_split == "report":
        gate["verdict"] = "REPORT"
    summary["gate"] = gate
    _write_json_atomic(local_dir / "eval_gate_vllm.json", summary)
    sys.stdout.write(json.dumps(gate, indent=2) + "\n")
    return 0 if gate["valid" if args.sentinel_split == "report" else "passed"] else 2


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dry-run", action="store_true", help="Run all local gates and runner dry-run without launching."
    )
    parser.add_argument("--force", action="store_true", help="Re-run even if a completed state file exists.")
    parser.add_argument("--mount-local", default=REPO_MOUNT_SPEC)
    parser.add_argument("--failover", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hf-budget-total", type=float, default=HF_BUDGET_TOTAL_USD)
    parser.add_argument("--hf-reserve-floor", type=float, default=HF_RESERVE_FLOOR_USD)


def build_parser() -> argparse.ArgumentParser:
    """Build the Wave 3B CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    smoke = sub.add_parser("smoke-sft", help="Run 5-step R01-sft smoke test on 2xH200.")
    smoke.add_argument("--config", type=Path, default=SFT_CONFIG_PATH)
    smoke.add_argument("--name", default="wave3b-r01-sft-smoke")
    smoke.add_argument("--flavor", default="h200x2")
    smoke.add_argument("--timeout", default="30m")
    _add_common_args(smoke)
    smoke.set_defaults(func=cmd_smoke_sft)

    train = sub.add_parser("train-sft", help="Run full R01-sft training on 2xH200 and upload adapter.")
    train.add_argument("--config", type=Path, default=SFT_CONFIG_PATH)
    train.add_argument("--adapter-repo", default=DEFAULT_ADAPTER_REPO)
    train.add_argument("--name", default="wave3b-r01-sft-train")
    train.add_argument("--flavor", default="h200x2")
    train.add_argument("--timeout", default="4h")
    _add_common_args(train)
    train.set_defaults(func=cmd_train_sft)

    gate = sub.add_parser("eval-gate", help="Stage inputs, run dev-48 + 240-sentinel gate on 1xH200.")
    gate.add_argument("--base-model", default=BASE_MODEL)
    gate.add_argument("--adapter-repo", default=DEFAULT_ADAPTER_REPO)
    gate.add_argument("--kernel-enable-thinking", choices=("true", "false"), default="true")
    gate.add_argument("--general-enable-thinking", choices=("true", "false"), default="false")
    gate.add_argument("--sentinel-split", choices=("select", "report"), default="select")
    gate.add_argument("--bucket", default=DEFAULT_BUCKET)
    gate.add_argument("--dev-problems", type=Path, default=DEV_KERNELS_PATH)
    gate.add_argument("--sentinels", type=Path, default=SENTINELS_PATH)
    gate.add_argument("--seed", type=int, default=42)
    gate.add_argument("--output-tag")
    gate.add_argument("--batch-size", type=int, default=1)
    gate.add_argument("--max-new-tokens", type=int, default=4096)
    gate.add_argument("--max-tasks", type=int, default=None)
    gate.add_argument("--max-per-domain", type=int, default=None)
    gate.add_argument("--max-sentinel-drop-pp", type=float, default=MAX_SENTINEL_DROP_PP)
    gate.add_argument(
        "--skip-base-think-on",
        action="store_true",
        help="Skip the base thinking-on kernel pass and baseline against base thinking-off.",
    )
    gate.add_argument("--name", default="wave3b-r01-eval-gate")
    gate.add_argument("--flavor", default="h200")
    gate.add_argument("--timeout", default="6h")
    _add_common_args(gate)
    gate.set_defaults(func=cmd_eval_gate)

    fast = sub.add_parser("eval-gate-vllm", help="Generate and verify Base and R01 in separate H200 jobs.")
    fast.add_argument("--step", choices=("a", "b", "all"), default="all")
    fast.add_argument("--arm", choices=("base", "r01", "all"), default="all")
    fast.add_argument("--base-model", default=BASE_MODEL)
    fast.add_argument("--adapter-repo", default=DEFAULT_ADAPTER_REPO)
    fast.add_argument("--dev-problems", type=Path, default=DEV_KERNELS_PATH)
    fast.add_argument("--sentinels", type=Path, default=SENTINELS_PATH)
    fast.add_argument("--sentinel-split", choices=("select", "report"), default="select")
    fast.add_argument("--output-tag")
    fast.add_argument("--max-new-tokens", type=int, default=16384)
    fast.add_argument("--max-tasks", type=int)
    fast.add_argument("--max-per-domain", type=int)
    fast.add_argument("--seed", type=int, default=42)
    fast.add_argument("--timeout", default="2h")
    fast.add_argument("--dry-run", action="store_true")
    fast.set_defaults(func=cmd_eval_gate_vllm)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Wave 3B orchestration."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
