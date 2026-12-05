"""Run upstream ``scripts/eval_from_generations.py`` unchanged except for its ``batch_eval``.

Upstream spawns a fresh pool per sample and waits for it, so process start and the torch import (about 20 s)
sit on the GPU's critical path. This ``batch_eval`` still runs upstream's own ``evaluate_single_sample`` in a fresh
spawned process per sample, but the next process starts and imports while the current one evaluates. A lock keeps
GPU work to one sample at a time, so timing stays isolated. Config parsing, the work list, timeout and exception
records and the result file are upstream's. Run from a kernel_bench_verified checkout with PYTHONPATH set to it,
with the same pydra arguments as upstream, on one GPU.
"""

import time

STARTED = time.time()  # each spawned worker re-imports this module, so this is its own start time

import multiprocessing as mp  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

# src.eval evaluates ``torch.cuda.current_device()`` as a default argument at import, which creates a CUDA context.
# A worker imports while the other one times its kernel, so return the same value (0) without touching the GPU.
_current_device, torch.cuda.current_device = torch.cuda.current_device, lambda: 0
from src.eval import KernelExecResult  # noqa: E402

import scripts.eval_from_generations as upstream  # noqa: E402

torch.cuda.current_device = _current_device


def _evaluate(lock, work, config, dataset, run_dir):
    ready = time.time()
    with lock:
        start = time.time()
        result = upstream.evaluate_single_sample(work, config, dataset, run_dir)
        # Upstream's clock also covers process start and imports; the wait for the lock is not upstream's.
        return result, ready - STARTED, start - ready, time.time() - start


def _failed(status, config, problem_id, sample_id, **extra):
    # Upstream's remove_cache_dir means to drop this sample's build but deletes the whole build root, which
    # would throw away every build that build_cache compiled ahead. Builds never change a score.
    shutil.rmtree(
        Path(config.kernel_eval_build_dir, config.run_name, str(problem_id), str(sample_id)), ignore_errors=True
    )
    return KernelExecResult(compiled=True, correctness=False, metadata={"eval_status": status, **extra})


def batch_eval(total_work, config, curr_level_dataset, run_dir, eval_file_path):
    assert config.num_gpu_devices == 1, "fast_eval serializes GPU work on one device"
    ctx = mp.get_context("spawn")
    work = list(total_work)
    began = time.time()
    while work:
        # A fresh lock per pool: a terminated worker would leave the old one held forever.
        lock = ctx.Manager().Lock()
        with ctx.Pool(2, maxtasksperchild=1) as pool:
            pending = [
                (
                    p,
                    s,
                    pool.apply_async(
                        _evaluate,
                        (lock, upstream.WorkArgs(p, s, torch.device("cuda:0")), config, curr_level_dataset, run_dir),
                    ),
                )
                for p, s in work
            ]
            work = []
            for i, (p, s, handle) in enumerate(pending):
                failure = None
                try:
                    # The previous sample has returned by now, so this one holds the lock within seconds.
                    result, boot, wait, run = handle.get(timeout=config.timeout + 60)
                    print(f"[fast_eval] {p}_{s} boot {boot:.1f}s wait {wait:.1f}s eval {run:.1f}s", flush=True)
                    if boot + run > config.timeout:
                        failure = ("timeout", {"timeout_s": config.timeout})
                except mp.TimeoutError:
                    print(f"[WARNING] Evaluation TIMED OUT for Problem ID: {p}, Sample ID: {s}", flush=True)
                    # The hung worker holds the lock: stop both workers, then requeue the rest.
                    pool.terminate()
                    work = [(q, t) for q, t, _ in pending[i + 1 :]]
                    result = _failed("timeout", config, p, s, timeout_s=config.timeout)
                except Exception as e:
                    print(f"[ERROR] Evaluation FAILED for Problem ID: {p}, Sample ID: {s}: {e}", flush=True)
                    failure = ("eval_exception", {"error": str(e)})
                if failure:
                    result = _failed(failure[0], config, p, s, **failure[1])
                if result is not None:
                    upstream.add_to_eval_results_file(p, s, result, eval_file_path)
                if work:
                    break
    print(f"[fast_eval] {len(total_work)} samples in {time.time() - began:.1f}s", flush=True)


if __name__ == "__main__":
    upstream.batch_eval = batch_eval
    upstream.main()
