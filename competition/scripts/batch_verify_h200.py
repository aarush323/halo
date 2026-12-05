"""In-container H200 batch kernel-verification runner for Halo ft-gemma.

Streams candidate rows from JSONL, verifies and times each candidate via
competition/verifier.py with sharding, atomic JSONL append, resume support,
memory ratio calculation, compact repair feedback, and summary statistics.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("batch_verify_h200")
REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER_PATH = REPO_ROOT / "competition" / "verifier.py"
MAX_FEEDBACK_CHARS = 3990
_FLAG_ALLOWLIST_RE = re.compile(
    r"(?:-O[0-3]|-std=c\+\+\d+|--?(?:use_fast_math|lineinfo)|--expt-[\w-]+|"
    r"--ptxas-options=-v|-arch=sm_\d+a?)"
)


class _PrecompileStubExtension:
    """Placeholder module returned to candidate import-time code after .so build."""

    def __getattr__(self, _name: str) -> Any:
        return lambda *args, **kwargs: None


def _resolve_cache_dir(cache_dir: Path | None) -> Path:
    cache = Path(cache_dir or (Path(tempfile.gettempdir()) / f"halo-kbv-{os.getuid()}")).absolute()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    return cache


def _run_precompile_worker(job_path: Path) -> int:
    """Compile one CUDA candidate into verifier.py's shared build cache on CPU only."""
    try:
        job = json.loads(job_path.read_text(encoding="utf-8"))
        cache = Path(job["cache_dir"]).absolute()
        scratch = Path(job["scratch_dir"]).absolute()
        arch = str(job["arch"])
        candidate_code = str(job["candidate_code"])
        dialect = str(job["dialect"])

        torch_mod = importlib.import_module("torch")
        cpp = importlib.import_module("torch.utils.cpp_extension")
        verifier = _load_verifier_module()

        os.environ["TORCH_CUDA_ARCH_LIST"] = arch
        if cpp.CUDA_HOME:
            include = Path(cpp.CUDA_HOME) / "include"
            os.environ["CPATH"] = os.pathsep.join(filter(None, (str(include), os.environ.get("CPATH"))))

        abi = [
            str(torch_mod.__version__),
            torch_mod.version.cuda,
            torch_mod._C._GLIBCXX_USE_CXX11_ABI,
            sys.implementation.cache_tag,
        ]
        identity = [hashlib.sha256(candidate_code.encode()).hexdigest(), dialect, arch, abi]
        inline = cpp.load_inline

        def precompile_inline(*args: Any, **kwargs: Any) -> _PrecompileStubExtension:
            bound = inspect.signature(inline).bind(*args, **kwargs)
            bound.apply_defaults()
            options = dict(bound.arguments)
            if any(options.get(k) for k in ("build_directory", "extra_ldflags", "extra_include_paths")):
                raise ValueError("Custom build paths or linker flags are unsupported")
            for key in ("extra_cflags", "extra_cuda_cflags"):
                if any(not _FLAG_ALLOWLIST_RE.fullmatch(f) for f in options.get(key) or ()):
                    raise ValueError(f"Unsupported {key}")
            options["extra_cuda_cflags"] = list(
                dict.fromkeys([*(options.get("extra_cuda_cflags") or []), "--ptxas-options=-v"])
            )
            digest = verifier._cache_key([identity, options])
            folder = cache / digest
            folder.mkdir(mode=0o700, exist_ok=True)
            name = "kbv_" + digest[:24]
            artifact = folder / (name + ".so")
            stats = folder / "ptxas.json"
            with (folder / "build.lock").open("a", encoding="utf-8") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not (artifact.exists() and stats.exists()):
                    with tempfile.TemporaryDirectory(dir=scratch) as stage:
                        options.update(name=name, build_directory=stage, verbose=True)
                        with tempfile.TemporaryFile(mode="w+b") as log:
                            sys.stdout.flush()
                            saved = os.dup(1)
                            try:
                                os.dup2(log.fileno(), 1)
                                module = inline(**options)
                            finally:
                                sys.stdout.flush()
                                os.dup2(saved, 1)
                                os.close(saved)
                                log.seek(0)
                                output = log.read().decode(errors="replace")
                        ptxas = verifier._ptxas_stats(output)
                        os.replace(module.__file__, artifact)
                        _atomic_write_json(stats, ptxas)
            return _PrecompileStubExtension()

        cpp.load_inline = precompile_inline
        verifier._module(candidate_code, "kb_candidate_precompile", scratch)
    except Exception:
        return 0
    return 0


def _precompile_batch(
    verifier: Any,
    batch_rows: list[dict[str, Any]],
    *,
    default_dialect: str,
    arch: str,
    cache_dir: Path | None,
    compile_timeout: int,
    precompile_workers: int,
) -> int:
    """Warm verifier.py's CUDA .so cache across parallel CPU workers before GPU timing."""
    if precompile_workers <= 0 or not batch_rows:
        return 0
    cache = _resolve_cache_dir(cache_dir)
    eligible: list[tuple[str, str]] = []
    for row in batch_rows:
        dialect = str(row.get("dialect") or default_dialect)
        ref = row.get("reference_code")
        cand = row.get("candidate_code")
        if dialect != "cuda" or not isinstance(ref, str) or not isinstance(cand, str):
            continue
        if verifier.static_antihack_check(cand, "cuda", ref) == []:
            eligible.append((dialect, cand))
    if not eligible:
        return 0

    started = time.perf_counter()
    worker_count = min(precompile_workers, len(eligible), max(1, (os.cpu_count() or 4) // 2))
    script_path = str(Path(__file__).resolve())

    def compile_one(item: tuple[str, str]) -> None:
        dialect, candidate_code = item
        with tempfile.TemporaryDirectory(prefix="precompile-", dir=cache) as temp:
            scratch = Path(temp)
            job_file = scratch / "job.json"
            job_file.write_text(
                json.dumps(
                    {
                        "candidate_code": candidate_code,
                        "dialect": dialect,
                        "arch": arch,
                        "cache_dir": str(cache),
                        "scratch_dir": str(scratch),
                    }
                ),
                encoding="utf-8",
            )
            env = verifier._worker_env(scratch) | {
                "CUDA_VISIBLE_DEVICES": "",
                "TORCH_CUDA_ARCH_LIST": arch,
                "MAX_JOBS": "2",
            }
            proc = subprocess.Popen(
                [sys.executable, "-I", script_path, "--precompile-worker", str(job_file)],
                cwd=scratch,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=compile_timeout)
            except subprocess.TimeoutExpired:
                pass
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(compile_one, item) for item in eligible]
        for future in as_completed(futures):
            future.result()

    LOGGER.info(
        "Precompile batch finished: eligible=%d/%d workers=%d elapsed=%.2fs",
        len(eligible),
        len(batch_rows),
        worker_count,
        time.perf_counter() - started,
    )
    return len(eligible)


def _load_verifier_module() -> Any:
    spec = importlib.util.spec_from_file_location("competition_verifier", VERIFIER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load verifier module from {VERIFIER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["competition_verifier"] = module
    spec.loader.exec_module(module)
    return module


def _run_tool_check(cmd: list[str]) -> str:
    exe = shutil.which(cmd[0])
    if exe is None:
        raise RuntimeError(f"Required tool not found on PATH: {cmd[0]}")
    proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, check=False, timeout=15)
    if proc.returncode != 0:
        raise RuntimeError(f"Tool check failed for {' '.join(cmd)}: {(proc.stderr or proc.stdout).strip()}")
    return (proc.stdout or proc.stderr).strip()


def _verify_h200_env(output_path: Path, arch: str) -> dict[str, Any]:
    os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch)

    torch_mod = importlib.import_module("torch")
    if not torch_mod.cuda.is_available():
        raise RuntimeError("CUDA is not available inside the container")

    torch_mod.backends.cuda.matmul.allow_tf32 = True
    torch_mod.backends.cudnn.allow_tf32 = True
    torch_mod.set_float32_matmul_precision("high")
    if (
        not torch_mod.backends.cuda.matmul.allow_tf32
        or not torch_mod.backends.cudnn.allow_tf32
        or torch_mod.get_float32_matmul_precision() != "high"
        or "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" in os.environ
    ):
        raise RuntimeError("TF32 environment verification failed")

    nvcc_out = _run_tool_check(["nvcc", "--version"])
    ninja_out = _run_tool_check(["ninja", "--version"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    probe = output_path.parent / f".batch_verify_probe_{os.getpid()}_{int(time.time())}"
    probe.write_text("ok\n", encoding="utf-8")
    probe.unlink()

    gpu_name = torch_mod.cuda.get_device_name(0)
    cc_major, cc_minor = torch_mod.cuda.get_device_capability(0)
    info = {
        "gpu_name": gpu_name,
        "compute_capability": f"{cc_major}.{cc_minor}",
        "torch_version": str(torch_mod.__version__),
        "cuda_version": str(torch_mod.version.cuda),
        "nvcc_version": nvcc_out.splitlines()[-1] if nvcc_out else None,
        "ninja_version": ninja_out.splitlines()[0] if ninja_out else None,
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "tf32_precision": torch_mod.get_float32_matmul_precision(),
    }
    LOGGER.info(
        "Env OK: GPU=%s (cc=%s), torch=%s, cuda=%s, TF32=%s, TORCH_CUDA_ARCH_LIST=%s",
        info["gpu_name"],
        info["compute_capability"],
        info["torch_version"],
        info["cuda_version"],
        info["tf32_precision"],
        info["torch_cuda_arch_list"],
    )
    return info


def _extract_memory_metrics(memory: dict[str, Any] | None) -> tuple[int | None, int | None, float | None]:
    if not isinstance(memory, dict):
        return None, None, None
    ref_mem = memory.get("reference")
    cand_mem = memory.get("candidate")
    ref_peak = ref_mem.get("peak_bytes") if isinstance(ref_mem, dict) else None
    cand_peak = cand_mem.get("peak_bytes") if isinstance(cand_mem, dict) else None
    ref_peak_int = int(ref_peak) if isinstance(ref_peak, (int, float)) and math.isfinite(ref_peak) else None
    cand_peak_int = int(cand_peak) if isinstance(cand_peak, (int, float)) and math.isfinite(cand_peak) else None
    if ref_peak_int is not None and cand_peak_int is not None:
        mem_ratio = round(ref_peak_int / max(cand_peak_int, 1), 6)
    else:
        mem_ratio = None
    return cand_peak_int, ref_peak_int, mem_ratio


def _finite_nonnegative(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _finite_positive(value: Any) -> bool:
    return _finite_nonnegative(value) and value > 0


def _speedup_quartiles(pairs: Any) -> dict[str, float | None]:
    """Quartiles of the per-pair reference/candidate time ratios whose median is the verifier's speedup."""
    ratios = [
        p["reference"]["event_ms"] / p["candidate"]["event_ms"]
        for p in pairs or ()
        if isinstance(p, dict)
        and isinstance(p.get("reference"), dict)
        and isinstance(p.get("candidate"), dict)
        and _finite_positive(p["reference"].get("event_ms"))
        and _finite_positive(p["candidate"].get("event_ms"))
    ]
    if len(ratios) < 2:
        return {"speedup_p25": None, "speedup_p75": None, "speedup_iqr": None}
    q1, _, q3 = statistics.quantiles(ratios, method="inclusive")
    return {"speedup_p25": round(q1, 6), "speedup_p75": round(q3, 6), "speedup_iqr": round(q3 - q1, 6)}


def _infer_phase(result: dict[str, Any]) -> str:
    explicit = result.get("phase")
    if isinstance(explicit, str) and explicit:
        return explicit
    if not result.get("compiled"):
        return "compile"
    if not result.get("correct"):
        return "correctness"
    if result.get("error"):
        return "execute"
    return "timing"


def _format_ptxas_compact(ptxas: dict[str, Any] | None) -> str:
    if not isinstance(ptxas, dict) or not ptxas:
        return "none"
    parts: list[str] = []
    for key in (
        "registers",
        "spill_store_bytes",
        "spill_load_bytes",
        "spills",
        "stack_bytes",
        "lmem_bytes",
        "smem_bytes",
    ):
        val = ptxas.get(key)
        if val:
            parts.append(f"{key}={val}")
    return ", ".join(parts) if parts else "none"


def build_repair_feedback(result: dict[str, Any], *, infra_invalid: bool) -> str:
    """Format a compact (<4000 chars) feedback string for failed or slow candidates."""
    if infra_invalid:
        return ""
    compiled = bool(result.get("compiled"))
    correct = bool(result.get("correct"))
    speedup = result.get("speedup")
    is_slow = isinstance(speedup, (int, float)) and math.isfinite(speedup) and speedup < 1.0
    if compiled and correct and not is_slow:
        return ""

    phase = _infer_phase(result)
    ref_ms = result.get("reference_ms")
    cand_ms = result.get("candidate_ms")
    ptxas_str = _format_ptxas_compact(result.get("ptxas"))

    header_parts = [f"phase={phase}", f"compiled={compiled}", f"correct={correct}"]
    if isinstance(speedup, (int, float)) and math.isfinite(speedup):
        header_parts.append(f"speedup={speedup:.4f}x")
    if isinstance(ref_ms, (int, float)) and math.isfinite(ref_ms):
        header_parts.append(f"reference_ms={ref_ms:.4f}")
    if isinstance(cand_ms, (int, float)) and math.isfinite(cand_ms):
        header_parts.append(f"candidate_ms={cand_ms:.4f}")

    lines = [" | ".join(header_parts), f"ptxas: {ptxas_str}"]
    error = result.get("error")
    if isinstance(error, str) and error.strip():
        prefix = "\n".join(lines) + "\nerror: "
        budget = max(0, MAX_FEEDBACK_CHARS - len(prefix))
        cleaned_err = error.strip()
        if len(cleaned_err) > budget:
            cleaned_err = cleaned_err[-budget:]
        return (prefix + cleaned_err)[:MAX_FEEDBACK_CHARS]
    return "\n".join(lines)[:MAX_FEEDBACK_CHARS]


def _load_existing_ids(output_path: Path, *, retry_infra_invalid: bool) -> set[str]:
    seen: set[str] = set()
    if not output_path.is_file():
        return seen
    with output_path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                LOGGER.warning("Skipping malformed line %d in existing output %s", line_no, output_path)
                continue
            cid = row.get("candidate_id")
            if cid is None:
                continue
            if retry_infra_invalid and bool(row.get("infra_invalid", False)):
                continue
            seen.add(str(cid))
    return seen


def _atomic_append_jsonl(output_path: Path, record: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, allow_nan=False) + "\n"
    with output_path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".summary-", suffix=".tmp", dir=path.parent)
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


def _compute_summary(
    output_path: Path,
    *,
    input_path: Path,
    args: argparse.Namespace,
    env_info: dict[str, Any] | None,
    run_processed: int,
    run_skipped: int,
    elapsed_s: float,
) -> dict[str, Any]:
    latest_by_id: dict[str, dict[str, Any]] = {}
    if output_path.is_file():
        with output_path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                cid = str(row.get("candidate_id", len(latest_by_id)))
                latest_by_id[cid] = row

    rows = list(latest_by_id.values())
    total_rows = len(rows)
    infra_invalid_rows = sum(1 for r in rows if r.get("infra_invalid"))
    valid_rows = [r for r in rows if not r.get("infra_invalid")]
    compiled_rows = sum(1 for r in valid_rows if r.get("compiled"))
    correct_rows = sum(1 for r in valid_rows if r.get("compiled") and r.get("correct"))
    model_failure_rows = len(valid_rows) - correct_rows

    passed_speedups = [
        float(r["speedup"])
        for r in valid_rows
        if r.get("compiled")
        and r.get("correct")
        and isinstance(r.get("speedup"), (int, float))
        and math.isfinite(r["speedup"])
        and r["speedup"] > 0
    ]
    passed_mem_ratios = [
        float(r["mem_ratio"])
        for r in valid_rows
        if r.get("compiled")
        and r.get("correct")
        and isinstance(r.get("mem_ratio"), (int, float))
        and math.isfinite(r["mem_ratio"])
        and r["mem_ratio"] > 0
    ]

    medians = {}
    for field in ("speedup_iqr", "custom_fraction"):
        values = [
            r[field]
            for r in valid_rows
            if r.get("compiled") and r.get("correct") and _finite_nonnegative(r.get(field))
        ]
        medians[f"median_{field}"] = statistics.median(values) if values else None
    valid_count = len(valid_rows)
    geomean_speedup = (
        round(math.exp(sum(math.log(s) for s in passed_speedups) / len(passed_speedups)), 6)
        if passed_speedups
        else None
    )
    median_speedup = round(statistics.median(passed_speedups), 6) if passed_speedups else None
    mean_mem_ratio = round(statistics.fmean(passed_mem_ratios), 6) if passed_mem_ratios else None
    median_mem_ratio = round(statistics.median(passed_mem_ratios), 6) if passed_mem_ratios else None

    return {
        "input": str(input_path),
        "output": str(output_path),
        "mode": args.mode,
        "timing_mode": args.timing_mode,
        "default_dialect": args.dialect,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "total_rows": total_rows,
        "valid_rows": valid_count,
        "infra_invalid_rows": infra_invalid_rows,
        "compiled_rows": compiled_rows,
        "correct_rows": correct_rows,
        "model_failure_rows": model_failure_rows,
        "compile_rate": round(compiled_rows / valid_count, 6) if valid_count else None,
        "correct_rate": round(correct_rows / valid_count, 6) if valid_count else None,
        "fast_1x_rows": sum(1 for s in passed_speedups if s >= 1.0),
        "fast_1_5x_rows": sum(1 for s in passed_speedups if s >= 1.5),
        "fast_2x_rows": sum(1 for s in passed_speedups if s >= 2.0),
        **medians,
        "median_speedup": median_speedup,
        "geomean_speedup": geomean_speedup,
        "mean_mem_ratio": mean_mem_ratio,
        "median_mem_ratio": median_mem_ratio,
        "run_processed_rows": run_processed,
        "run_skipped_rows": run_skipped,
        "elapsed_s": round(elapsed_s, 3),
        "env": env_info,
    }


def _verify_single_row(
    verifier: Any,
    row: dict[str, Any],
    *,
    row_index: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    candidate_id = str(row.get("candidate_id", f"row_{row_index}"))
    task_id = str(row.get("task_id", ""))
    dialect = str(row.get("dialect") or args.dialect)
    seed = int(row["seed"]) if row.get("seed") is not None else args.seed
    hidden_test_spec = row.get("hidden_test_spec")
    reference_code = row.get("reference_code")
    candidate_code = row.get("candidate_code")

    if not isinstance(reference_code, str) or not isinstance(candidate_code, str):
        return {
            "candidate_id": candidate_id,
            "task_id": task_id,
            "dialect": dialect,
            "seed": seed,
            "mode": args.mode,
            "timing_mode": args.timing_mode,
            "status": "model_failure",
            "infra_invalid": False,
            "compiled": False,
            "correct": False,
            "EPISODE_INVALID": False,
            **_speedup_quartiles(None),
            "hidden_cases": None,
            "init_ms": None,
            "custom_kernel_names": [],
            "custom_fraction": None,
            "speedup": None,
            "reference_ms": None,
            "reference_iqr_ms": None,
            "candidate_ms": None,
            "candidate_iqr_ms": None,
            "cand_peak_bytes": None,
            "ref_peak_bytes": None,
            "mem_ratio": None,
            "ptxas": {},
            "memory": None,
            "distributions": [],
            "build_s": 0.0,
            "phase": "static",
            "error": "Missing reference_code or candidate_code",
            "repair_feedback": "phase=static | compiled=False | correct=False\nptxas: none\nerror: Missing reference_code or candidate_code",
        }

    result = verifier.verify_and_time_candidate(
        reference_code,
        candidate_code,
        dialect=dialect,
        seed=seed,
        mode=args.mode,
        timing_mode=args.timing_mode,
        hidden_test_spec=hidden_test_spec,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
        compile_timeout=args.compile_timeout,
        execution_timeout=args.execution_timeout,
    )

    infra_invalid = bool(result.get("EPISODE_INVALID", False))
    compiled = bool(result.get("compiled", False))
    correct = bool(result.get("correct", False))
    if infra_invalid:
        status = "infra_invalid"
    elif compiled and correct:
        status = "passed"
    else:
        status = "model_failure"

    cand_peak_bytes, ref_peak_bytes, mem_ratio = _extract_memory_metrics(result.get("memory"))
    trace = result.get("device_trace") or {}
    fraction = trace.get("custom_fraction")
    feedback = build_repair_feedback(result, infra_invalid=infra_invalid)

    return {
        "candidate_id": candidate_id,
        "task_id": task_id,
        "dialect": dialect,
        "seed": seed,
        "mode": args.mode,
        "timing_mode": args.timing_mode,
        "status": status,
        "infra_invalid": infra_invalid,
        "compiled": compiled,
        "correct": correct,
        "EPISODE_INVALID": infra_invalid,
        **_speedup_quartiles(result.get("pairs")),
        "hidden_cases": result.get("hidden_cases"),
        "init_ms": result.get("init_ms"),
        "custom_kernel_names": list(trace.get("names") or []),
        "custom_fraction": round(fraction, 6) if _finite_nonnegative(fraction) else None,
        "speedup": result.get("speedup"),
        "reference_ms": result.get("reference_ms"),
        "reference_iqr_ms": result.get("reference_iqr_ms"),
        "candidate_ms": result.get("candidate_ms"),
        "candidate_iqr_ms": result.get("candidate_iqr_ms"),
        "cand_peak_bytes": cand_peak_bytes,
        "ref_peak_bytes": ref_peak_bytes,
        "mem_ratio": mem_ratio,
        "ptxas": result.get("ptxas") or {},
        "memory": result.get("memory"),
        "distributions": result.get("distributions") or [],
        "build_s": result.get("build_s"),
        "phase": _infer_phase(result),
        "error": result.get("error"),
        "repair_feedback": feedback,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for H200 batch kernel verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Input candidates JSONL path.")
    parser.add_argument("--output", type=Path, required=True, help="Output verified JSONL path.")
    parser.add_argument(
        "--mode",
        choices=("dev_feedback", "final_4dist"),
        default="final_4dist",
        help="Verification mode (default: final_4dist).",
    )
    parser.add_argument(
        "--timing-mode",
        choices=("hardened", "upstream"),
        default="hardened",
        help="Timing schedule mode (default: hardened).",
    )
    parser.add_argument(
        "--dialect",
        choices=("cuda", "triton"),
        default="cuda",
        help="Default kernel dialect when a row omits dialect (default: cuda).",
    )
    parser.add_argument("--resume", action="store_true", help="Skip candidate_ids already recorded in --output.")
    parser.add_argument(
        "--retry-infra-invalid",
        action="store_true",
        help="When --resume is set, re-run rows previously marked infra_invalid=true.",
    )
    parser.add_argument("--max-rows", type=int, default=None, help="Maximum number of shard rows to process.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Private build cache directory for verifier.")
    parser.add_argument("--shard-index", type=int, default=0, help="0-based shard index (default: 0).")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of parallel shards (default: 1).")
    parser.add_argument("--compile-timeout", type=int, default=45, help="Compile timeout seconds (default: 45).")
    parser.add_argument("--execution-timeout", type=int, default=15, help="Execution timeout seconds (default: 15).")
    parser.add_argument("--seed", type=int, default=0, help="Default RNG seed when a row omits seed (default: 0).")
    parser.add_argument("--arch", type=str, default="9.0", help="Default TORCH_CUDA_ARCH_LIST (default: 9.0).")
    parser.add_argument(
        "--precompile-workers",
        type=int,
        default=0,
        help="Parallel CPU-only CUDA precompile workers per batch (0 disables).",
    )
    parser.add_argument(
        "--precompile-batch-size",
        type=int,
        default=32,
        help="Rows to precompile on CPU before exclusive GPU verification.",
    )
    parser.add_argument("--skip-env-check", action="store_true", help="Skip startup CUDA/TF32/nvcc/ninja check.")
    return parser.parse_args(argv)


def _iter_pending_shard_rows(
    input_path: Path,
    *,
    shard_index: int,
    num_shards: int,
    seen_ids: set[str],
    max_rows: int | None,
) -> tuple[list[tuple[int, dict[str, Any], str]], int]:
    """Collect unprocessed shard rows cleanly while counting resumed skips."""
    pending: list[tuple[int, dict[str, Any], str]] = []
    skipped = 0
    with input_path.open("r", encoding="utf-8") as handle:
        row_idx = 0
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue
            current_idx = row_idx
            row_idx += 1
            if current_idx % num_shards != shard_index:
                continue
            row = json.loads(stripped)
            cid = str(row.get("candidate_id", f"row_{current_idx}"))
            if cid in seen_ids:
                skipped += 1
                continue
            pending.append((current_idx, row, cid))
            seen_ids.add(cid)
            if max_rows is not None and len(pending) >= max_rows:
                break
    return pending, skipped


def main(argv: list[str] | None = None) -> int:
    """Stream candidates.jsonl through verify_and_time_candidate and emit verified.jsonl + summary."""
    raw_argv = sys.argv[1:] if argv is None else argv
    if len(raw_argv) >= 2 and raw_argv[0] == "--precompile-worker":
        return _run_precompile_worker(Path(raw_argv[1]))

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(raw_argv)

    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"Invalid shard configuration: shard_index={args.shard_index}, num_shards={args.num_shards}")
    if args.precompile_workers < 0 or args.precompile_batch_size < 1:
        raise ValueError("precompile-workers must be >= 0 and precompile-batch-size must be >= 1")
    if not args.input.is_file():
        raise FileNotFoundError(f"Input candidates file not found: {args.input}")

    started = time.perf_counter()
    env_info = None if args.skip_env_check else _verify_h200_env(args.output, args.arch)
    verifier = _load_verifier_module()
    effective_arch = str((env_info or {}).get("compute_capability") or args.arch)

    seen_ids = _load_existing_ids(args.output, retry_infra_invalid=args.retry_infra_invalid) if args.resume else set()
    if args.resume:
        LOGGER.info("Resume enabled: skipping %d existing candidate_id(s) from %s", len(seen_ids), args.output)

    processed = 0
    skipped = 0
    summary_path = Path(f"{args.output}.summary.json")

    def verify_and_record(current_idx: int, row: dict[str, Any], cid: str) -> None:
        nonlocal processed
        record = _verify_single_row(verifier, row, row_index=current_idx, args=args)
        _atomic_append_jsonl(args.output, record)
        processed += 1
        if processed % 10 == 0:
            LOGGER.info(
                "Shard %d/%d progress: processed=%d skipped=%d last=(%s, status=%s, speedup=%s)",
                args.shard_index,
                args.num_shards,
                processed,
                skipped,
                cid,
                record["status"],
                record["speedup"],
            )

    try:
        if args.precompile_workers == 0:
            with args.input.open("r", encoding="utf-8") as handle:
                row_idx = 0
                for raw_line in handle:
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    current_idx = row_idx
                    row_idx += 1
                    if current_idx % args.num_shards != args.shard_index:
                        continue
                    row = json.loads(stripped)
                    cid = str(row.get("candidate_id", f"row_{current_idx}"))
                    if cid in seen_ids:
                        skipped += 1
                        continue
                    seen_ids.add(cid)
                    verify_and_record(current_idx, row, cid)
                    if args.max_rows is not None and processed >= args.max_rows:
                        break
        else:
            pending, skipped = _iter_pending_shard_rows(
                args.input,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
                seen_ids=seen_ids,
                max_rows=args.max_rows,
            )
            for start in range(0, len(pending), args.precompile_batch_size):
                chunk = pending[start : start + args.precompile_batch_size]
                _precompile_batch(
                    verifier,
                    [row for _, row, _ in chunk],
                    default_dialect=args.dialect,
                    arch=effective_arch,
                    cache_dir=args.cache_dir,
                    compile_timeout=args.compile_timeout,
                    precompile_workers=args.precompile_workers,
                )
                for current_idx, row, cid in chunk:
                    verify_and_record(current_idx, row, cid)
    finally:
        summary = _compute_summary(
            args.output,
            input_path=args.input,
            args=args,
            env_info=env_info,
            run_processed=processed,
            run_skipped=skipped,
            elapsed_s=time.perf_counter() - started,
        )
        _atomic_write_json(summary_path, summary)
        LOGGER.info(
            "Finished shard %d/%d: processed=%d skipped=%d valid=%d correct=%d infra_invalid=%d summary=%s",
            args.shard_index,
            args.num_shards,
            processed,
            skipped,
            summary["valid_rows"],
            summary["correct_rows"],
            summary["infra_invalid_rows"],
            summary_path,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
