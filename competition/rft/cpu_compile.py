"""Compile CUDA candidates on a CPU-only host into the verifier's build cache, and record which ones compiled.

Runs inside the Halo hopper image. The H200 grader reuses the cache (same code, arch and torch ABI give the
same cache key), so the GPU only executes candidates that already built.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "/workspace/repo_src/competition/scripts")
import batch_verify_h200 as batch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--arch", default="9.0")
    parser.add_argument("--compile-timeout", type=int, default=180)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    verifier = batch._load_verifier_module()
    rows = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
    work = Path("/tmp/cpu-compile")
    status, todo = {}, []
    for row in rows:
        code = row.get("candidate_code") or ""
        if not code:
            status[row["candidate_id"]] = "empty"
        elif verifier.static_antihack_check(code, "cuda", row.get("reference_code")):
            status[row["candidate_id"]] = "static"
        else:
            todo.append(row)

    def build(row):
        own = work / row["candidate_id"].replace("/", "_").replace(":", "_")
        scratch = own / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        job = scratch / "job.json"
        job.write_text(
            json.dumps(
                {
                    "candidate_code": row["candidate_code"],
                    "dialect": "cuda",
                    "arch": args.arch,
                    "cache_dir": str(own / "cache"),
                    "scratch_dir": str(scratch),
                }
            )
        )
        (own / "cache").mkdir(exist_ok=True)
        env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "TORCH_CUDA_ARCH_LIST": args.arch, "MAX_JOBS": "2"}
        try:
            subprocess.run(
                [sys.executable, "-I", batch.__file__, "--precompile-worker", str(job)],
                cwd=scratch,
                env=env,
                timeout=args.compile_timeout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return row["candidate_id"], "compile_timeout"
        built = any((own / "cache").rglob("*.so"))
        return row["candidate_id"], "built" if built else "compile_failed"

    workers = args.workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cid, state in pool.map(build, todo):
            status[cid] = state
            print(f"{state} {cid}", flush=True)
    cache = work / "merged"
    cache.mkdir(parents=True, exist_ok=True)
    for so in work.rglob("*.so"):
        folder = so.parent
        if folder.parent.name == "cache" and not (cache / folder.name).exists():
            shutil.copytree(folder, cache / folder.name, ignore=shutil.ignore_patterns("build.lock"))
    args.out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.out / "cache.tar", "w") as tar:
        tar.add(cache, arcname="cache")
    (args.out / "status.json").write_text(json.dumps(status, indent=1))
    counts = {s: sum(v == s for v in status.values()) for s in set(status.values())}
    print(json.dumps({"workers": workers, "counts": counts}), flush=True)


if __name__ == "__main__":
    main()
