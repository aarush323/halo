"""In-container H200 preflight check for Halo ft-gemma kernel verification.

Verifies GPU/CUDA/PyTorch/nvcc/ninja environment, TF32 cuBLAS override removal,
SM90 load_inline + ptxas parsing via competition/verifier.py, writable /outputs
storage, and clean TF32 reference execution across all dev problems.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import json
import logging
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("h200_preflight")
REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER_PATH = REPO_ROOT / "competition" / "verifier.py"

VECTOR_ADD_REFERENCE_CODE = """\
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a + b


def get_inputs():
    return [
        torch.randn(1 << 20, dtype=torch.float32),
        torch.randn(1 << 20, dtype=torch.float32),
    ]


def get_init_inputs():
    return []
"""

VECTOR_ADD_CANDIDATE_CODE = """\
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>

__global__ void vec_add_kernel(const float* __restrict__ a,
                               const float* __restrict__ b,
                               float* __restrict__ out,
                               int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

torch::Tensor vec_add_cuda(torch::Tensor a, torch::Tensor b) {
    auto a_c = a.contiguous();
    auto b_c = b.contiguous();
    auto out = torch::empty_like(a_c);
    int n = static_cast<int>(a_c.numel());
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 0) {
        vec_add_kernel<<<blocks, threads>>>(
            a_c.data_ptr<float>(),
            b_c.data_ptr<float>(),
            out.data_ptr<float>(),
            n
        );
    }
    return out;
}
'''

_CPP_SRC = "torch::Tensor vec_add_cuda(torch::Tensor a, torch::Tensor b);"

_VEC_ADD_EXT = load_inline(
    name="preflight_sm90_vec_add",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["vec_add_cuda"],
    extra_cuda_cflags=["-O3", "--ptxas-options=-v"],
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return _VEC_ADD_EXT.vec_add_cuda(a, b)
"""


def _load_verifier_module() -> Any:
    spec = importlib.util.spec_from_file_location("competition_verifier", VERIFIER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load verifier module from {VERIFIER_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["competition_verifier"] = module
    spec.loader.exec_module(module)
    return module


def _run_tool_version(cmd: list[str]) -> tuple[bool, str]:
    exe = shutil.which(cmd[0])
    if exe is None:
        return False, f"{cmd[0]} not found on PATH"
    proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, check=False, timeout=15)
    output = (proc.stdout or proc.stderr).strip()
    return proc.returncode == 0, output


def _check_writable_dir(directory: Path) -> tuple[bool, str]:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".preflight_write_probe_{os.getpid()}_{int(time.time())}"
        probe.write_text("ok\n", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        return False, str(exc)
    return True, str(directory)


def _to_device(torch_mod: Any, value: Any) -> Any:
    if isinstance(value, torch_mod.Tensor):
        return value.detach().to("cuda", copy=True)
    if isinstance(value, (list, tuple)):
        return type(value)(_to_device(torch_mod, item) for item in value)
    if isinstance(value, dict):
        return {k: _to_device(torch_mod, v) for k, v in value.items()}
    return value


def _iter_tensors(torch_mod: Any, value: Any) -> list[Any]:
    if isinstance(value, torch_mod.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        tensors: list[Any] = []
        for item in value:
            tensors.extend(_iter_tensors(torch_mod, item))
        return tensors
    if isinstance(value, dict):
        tensors = []
        for item in value.values():
            tensors.extend(_iter_tensors(torch_mod, item))
        return tensors
    return []


def _load_dev_problems(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dev problems file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        parsed = json.loads(text)
        records = parsed.get("tasks", [parsed]) if isinstance(parsed, dict) else parsed
    problems: list[dict[str, str]] = []
    for idx, record in enumerate(records):
        task_id = str(record.get("task_id", f"problem_{idx}"))
        ref_code = record.get("reference_code")
        if not isinstance(ref_code, str) or not ref_code.strip():
            raise ValueError(f"Missing reference_code for task_id={task_id}")
        problems.append({"task_id": task_id, "reference_code": ref_code})
    return problems


def _step1_env_and_tf32(arch: str, output_path: Path) -> tuple[Any, dict[str, Any]]:
    initial_override = os.environ.pop("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", None)
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch

    torch_mod = importlib.import_module("torch")
    if not torch_mod.cuda.is_available():
        raise RuntimeError("CUDA is not available inside the container")

    torch_mod.backends.cuda.matmul.allow_tf32 = True
    torch_mod.backends.cudnn.allow_tf32 = True
    torch_mod.set_float32_matmul_precision("high")

    matmul_tf32 = bool(torch_mod.backends.cuda.matmul.allow_tf32)
    cudnn_tf32 = bool(torch_mod.backends.cudnn.allow_tf32)
    fp32_prec = str(torch_mod.get_float32_matmul_precision())
    override_removed = "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" not in os.environ

    if not (matmul_tf32 and cudnn_tf32 and fp32_prec == "high" and override_removed):
        raise RuntimeError(
            "TF32 configuration assertion failed: "
            f"matmul={matmul_tf32}, cudnn={cudnn_tf32}, precision={fp32_prec}, override_removed={override_removed}"
        )

    props = torch_mod.cuda.get_device_properties(0)
    cc_major, cc_minor = torch_mod.cuda.get_device_capability(0)
    nvcc_ok, nvcc_out = _run_tool_version(["nvcc", "--version"])
    ninja_ok, ninja_out = _run_tool_version(["ninja", "--version"])
    smi_ok, smi_out = _run_tool_version(
        ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"]
    )
    if not nvcc_ok:
        raise RuntimeError(f"nvcc check failed: {nvcc_out}")
    if not ninja_ok:
        raise RuntimeError(f"ninja check failed: {ninja_out}")

    outputs_dir = Path("/outputs")
    target_dir = output_path.parent
    outputs_writable, outputs_msg = _check_writable_dir(outputs_dir)
    target_writable, target_msg = _check_writable_dir(target_dir)
    if not target_writable:
        raise RuntimeError(f"Output directory is not writable ({target_dir}): {target_msg}")
    if not outputs_writable:
        raise RuntimeError(f"/outputs directory is not writable: {outputs_msg}")

    env_report: dict[str, Any] = {
        "gpu_name": props.name,
        "gpu_count": int(torch_mod.cuda.device_count()),
        "compute_capability": f"{cc_major}.{cc_minor}",
        "total_vram_mb": round(props.total_memory / (1024**2), 2),
        "torch_version": str(torch_mod.__version__),
        "cuda_version": str(torch_mod.version.cuda),
        "cudnn_version": torch_mod.backends.cudnn.version(),
        "nvidia_smi": smi_out if smi_ok else None,
        "nvcc_version": nvcc_out.splitlines()[-1] if nvcc_out else None,
        "ninja_version": ninja_out.splitlines()[0] if ninja_out else None,
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "tf32": {
            "initial_env_override": initial_override,
            "override_removed": override_removed,
            "cuda_matmul_allow_tf32": matmul_tf32,
            "cudnn_allow_tf32": cudnn_tf32,
            "float32_matmul_precision": fp32_prec,
        },
        "storage": {
            "outputs_dir_writable": outputs_writable,
            "output_parent_writable": target_writable,
            "output_path": str(output_path),
        },
    }
    LOGGER.info(
        "Step 1 OK: GPU=%s (cc=%s, %.0f MB), torch=%s, cuda=%s, TF32=high, nvcc=%s, ninja=%s",
        env_report["gpu_name"],
        env_report["compute_capability"],
        env_report["total_vram_mb"],
        env_report["torch_version"],
        env_report["cuda_version"],
        env_report["nvcc_version"],
        env_report["ninja_version"],
    )
    return torch_mod, env_report


def _step2_smoke_verify(cache_dir: Path | None, seed: int) -> dict[str, Any]:
    verifier = _load_verifier_module()
    result = verifier.verify_and_time_candidate(
        VECTOR_ADD_REFERENCE_CODE,
        VECTOR_ADD_CANDIDATE_CODE,
        dialect="cuda",
        seed=seed,
        mode="final_4dist",
        timing_mode="hardened",
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    ptxas = result.get("ptxas") or {}
    ptxas_parsed = bool(ptxas.get("registers"))
    ok = (
        bool(result.get("compiled"))
        and bool(result.get("correct"))
        and not bool(result.get("EPISODE_INVALID"))
        and ptxas_parsed
    )
    smoke_report = {
        "ok": ok,
        "compiled": bool(result.get("compiled")),
        "correct": bool(result.get("correct")),
        "episode_invalid": bool(result.get("EPISODE_INVALID")),
        "ptxas_parsed": ptxas_parsed,
        "ptxas": ptxas,
        "speedup": result.get("speedup"),
        "reference_ms": result.get("reference_ms"),
        "candidate_ms": result.get("candidate_ms"),
        "build_s": result.get("build_s"),
        "error": result.get("error"),
    }
    if not ok:
        raise RuntimeError(f"Step 2 SM90 vector-add smoke test failed: {json.dumps(smoke_report)}")
    LOGGER.info(
        "Step 2 OK: vector-add compiled=%s correct=%s ptxas_regs=%s speedup=%.3fx (ref=%.4fms, cand=%.4fms)",
        smoke_report["compiled"],
        smoke_report["correct"],
        ptxas.get("registers"),
        smoke_report["speedup"] or 0.0,
        smoke_report["reference_ms"] or 0.0,
        smoke_report["candidate_ms"] or 0.0,
    )
    return smoke_report


def _time_reference_problem(
    torch_mod: Any,
    task_id: str,
    reference_code: str,
    *,
    seed: int,
    warmup_iters: int,
    timed_iters: int,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="preflight-ref-") as tmp_dir:
        mod_path = Path(tmp_dir) / "ref_problem.py"
        mod_path.write_text(reference_code, encoding="utf-8")
        mod_name = f"_preflight_ref_{abs(hash(task_id))}"
        spec = importlib.util.spec_from_file_location(mod_name, mod_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load module spec for {task_id}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

    random.seed(seed)
    torch_mod.manual_seed(seed)
    init_inputs = module.get_init_inputs() if hasattr(module, "get_init_inputs") else []
    model = module.Model(*init_inputs).eval().cuda()
    inputs = _to_device(torch_mod, module.get_inputs())

    with torch_mod.no_grad():
        torch_mod.cuda.synchronize()
        torch_mod.cuda.empty_cache()
        torch_mod.cuda.reset_peak_memory_stats()

        out = model(*inputs)
        torch_mod.cuda.synchronize()
        peak_mem_mb = torch_mod.cuda.max_memory_allocated() / (1024**2)

        nonfinite_count = 0
        output_tensors = _iter_tensors(torch_mod, out)
        for tensor in output_tensors:
            if tensor.is_floating_point():
                nonfinite_count += int((~torch_mod.isfinite(tensor)).sum().item())
        if nonfinite_count > 0:
            raise ValueError(f"Reference output contained {nonfinite_count} NaN/Inf values")

        del out
        for _ in range(warmup_iters):
            _ = model(*inputs)
        torch_mod.cuda.synchronize()

        times_ms: list[float] = []
        for _ in range(timed_iters):
            start_ev = torch_mod.cuda.Event(enable_timing=True)
            end_ev = torch_mod.cuda.Event(enable_timing=True)
            start_ev.record()
            _ = model(*inputs)
            end_ev.record()
            end_ev.synchronize()
            elapsed_ms = float(start_ev.elapsed_time(end_ev))
            if not math.isfinite(elapsed_ms) or elapsed_ms <= 0:
                raise ValueError(f"Invalid CUDA event timing: {elapsed_ms}")
            times_ms.append(elapsed_ms)

    median_ms = statistics.median(times_ms)
    if len(times_ms) >= 4:
        q1, _, q3 = statistics.quantiles(times_ms, method="inclusive")
        iqr_ms = q3 - q1
    else:
        iqr_ms = 0.0

    del model, inputs
    gc.collect()
    torch_mod.cuda.empty_cache()

    return {
        "task_id": task_id,
        "ok": True,
        "nonfinite_count": nonfinite_count,
        "reference_ms": round(median_ms, 6),
        "reference_iqr_ms": round(iqr_ms, 6),
        "peak_mem_mb": round(peak_mem_mb, 3),
        "error": None,
    }


def _step3_dev_baselines(
    torch_mod: Any,
    dev_problems_path: Path,
    *,
    seed: int,
    warmup_iters: int,
    timed_iters: int,
    max_problems: int | None,
) -> dict[str, Any]:
    problems = _load_dev_problems(dev_problems_path)
    if max_problems is not None:
        problems = problems[:max_problems]

    results: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for idx, problem in enumerate(problems):
        task_id = problem["task_id"]
        try:
            row = _time_reference_problem(
                torch_mod,
                task_id,
                problem["reference_code"],
                seed=seed,
                warmup_iters=warmup_iters,
                timed_iters=timed_iters,
            )
            results.append(row)
        except Exception as exc:
            err_row = {
                "task_id": task_id,
                "ok": False,
                "nonfinite_count": None,
                "reference_ms": None,
                "reference_iqr_ms": None,
                "peak_mem_mb": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
            results.append(err_row)
            failed.append(err_row)
            LOGGER.error("Dev problem %s failed: %s", task_id, err_row["error"])
            gc.collect()
            torch_mod.cuda.empty_cache()
        if (idx + 1) % 10 == 0 or (idx + 1) == len(problems):
            LOGGER.info("Step 3 progress: %d/%d dev problems checked (%d failed)", idx + 1, len(problems), len(failed))

    return {
        "ok": len(failed) == 0,
        "dev_problems_path": str(dev_problems_path),
        "total_problems": len(problems),
        "passed_problems": len(problems) - len(failed),
        "failed_problems": len(failed),
        "warmup_iters": warmup_iters,
        "timed_iters": timed_iters,
        "baselines": results,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".preflight-", suffix=".tmp", dir=path.parent)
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for H200 preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dev-problems",
        type=Path,
        default=Path("data_cache/op_graphs/dev.jsonl"),
        help="Path to dev problems JSONL/JSON file (default: data_cache/op_graphs/dev.jsonl).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/outputs/preflight_h200.json"),
        help="Output JSON report path (default: /outputs/preflight_h200.json).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional build cache directory for verify_and_time_candidate.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default="9.0",
        help="TORCH_CUDA_ARCH_LIST value to verify (default: 9.0 for H200 SM90).",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for smoke test and dev baselines.")
    parser.add_argument("--warmup-iters", type=int, default=5, help="Warmup iterations per dev reference problem.")
    parser.add_argument("--timed-iters", type=int, default=15, help="Timed iterations per dev reference problem.")
    parser.add_argument("--max-problems", type=int, default=None, help="Optional cap on dev problems to run.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run all H200 preflight checks and write the structured JSON report."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    started = time.perf_counter()

    report: dict[str, Any] = {
        "status": "failed",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env": None,
        "smoke_test": None,
        "dev_baselines": None,
        "elapsed_s": 0.0,
        "error": None,
    }

    try:
        torch_mod, env_report = _step1_env_and_tf32(args.arch, args.output)
        report["env"] = env_report
        report["smoke_test"] = _step2_smoke_verify(args.cache_dir, args.seed)
        report["dev_baselines"] = _step3_dev_baselines(
            torch_mod,
            args.dev_problems,
            seed=args.seed,
            warmup_iters=args.warmup_iters,
            timed_iters=args.timed_iters,
            max_problems=args.max_problems,
        )
        if report["dev_baselines"]["ok"]:
            report["status"] = "ok"
        else:
            report["error"] = f"{report['dev_baselines']['failed_problems']} dev problem(s) failed reference execution"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        LOGGER.exception("H200 preflight failed")
    finally:
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        try:
            _atomic_write_json(args.output, report)
            LOGGER.info("Wrote preflight report to %s (status=%s)", args.output, report["status"])
        except OSError:
            LOGGER.exception("Failed to write preflight report to %s", args.output)

    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
