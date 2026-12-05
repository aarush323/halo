"""Two-stage grading: compile on cheap CPU jobs, then run only the built candidates on one H200 with the cache.

Usage: grade_fast.py <local candidates.jsonl> <bucket prefix> [--cpu-shards N]
Writes <prefix>/grade.json (H200 report of built candidates) and <prefix>/cpu_status.json locally next to the input.
"""

import argparse
import json
import shlex
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "paired_eval"))
import recovery_eval as e  # noqa: E402

SETTINGS = {**e.BASELINE_SETTINGS, "adapter_bucket_path": "unused"}


def upload(local, remote):
    e.bucket_api().batch_bucket_files(e.DEFAULT_BUCKET, add=[(local, remote)])
    return f"/outputs/{remote}", e._file_sha256(local)


def cpu_shard(index, rows, prefix, local_dir):
    path = local_dir / f"cpu_in{index}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    remote, digest = upload(path, f"{prefix}/cpu_in{index}.jsonl")
    script, sdigest = upload(HERE / "cpu_compile.py", f"{prefix}/cpu_compile.py")
    cmd = "\n".join(
        [
            "set -euo pipefail",
            f"echo {shlex.quote(digest + '  ' + remote)} | sha256sum -c -",
            f"echo {shlex.quote(sdigest + '  ' + script)} | sha256sum -c -",
            f"python3 {script} {remote} /outputs/{prefix}/cpu{index} --workers 2 | tail -3",
        ]
    )
    e.run_hf_job(
        name=f"gf-cpu-{prefix.split('/')[-1]}-{index}",
        flavor="cpu-upgrade",
        timeout="90m",
        cmd=cmd,
        failover=False,
        image=e.VERIFY_IMAGE,
    )
    status = local_dir / f"cpu_status{index}.json"
    e.pull_artifact(e.DEFAULT_BUCKET, f"{prefix}/cpu{index}/status.json", status)
    return json.loads(status.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("prefix")
    parser.add_argument("--cpu-shards", type=int, default=4)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.candidates.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r.get("candidate_code")]
    local = args.candidates.parent
    shards = [rows[i :: args.cpu_shards] for i in range(args.cpu_shards)]
    with ThreadPoolExecutor(args.cpu_shards) as pool:
        statuses = list(pool.map(lambda i: cpu_shard(i, shards[i], args.prefix, local), range(args.cpu_shards)))
    status = {k: v for s in statuses for k, v in s.items()}
    (local / "cpu_status.json").write_text(json.dumps(status, indent=1))
    built = [r for r in rows if status.get(r["candidate_id"]) == "built"]
    print(json.dumps({"candidates": len(rows), "built": len(built)}), flush=True)
    if not built:
        return
    path = local / "built.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in built))
    remote, digest = upload(path, f"{args.prefix}/built.jsonl")
    report = f"/outputs/{args.prefix}/grade.json"
    verify = e.build_verification_cmd(settings=SETTINGS, candidates=remote, report=report, timeout="40m")
    verify = verify.replace("--model /outputs/unused", f"--model {e.BASE_MODEL}")
    verify = verify.replace("--precompile-workers 8", "--precompile-workers 0 --cache-dir /tmp/kbcache")
    unpack = [
        f"mkdir -p /tmp/kbcache && tar -xf /outputs/{args.prefix}/cpu{i}/cache.tar -C /tmp/kbcache "
        f"--strip-components=1"
        for i in range(args.cpu_shards)
    ]
    cmd = "\n".join(
        [f"echo {shlex.quote(digest + '  ' + remote)} | sha256sum -c -", *unpack, "ls /tmp/kbcache | wc -l", verify]
    )
    try:
        e.run_hf_job(
            name=f"gf-gpu-{args.prefix.split('/')[-1]}",
            flavor="h200",
            timeout="40m",
            cmd=cmd,
            failover=False,
            image=e.VERIFY_IMAGE,
        )
    finally:
        e.pull_artifact(e.DEFAULT_BUCKET, f"{args.prefix}/grade.json", local / "grade.json")
    tasks = json.loads((local / "grade.json").read_text())["tasks"]
    print(
        json.dumps(
            {
                "graded": len(tasks),
                "correct": sum(bool(t.get("correct")) for t in tasks),
                "build_s_median": sorted(t.get("build_s") or 0 for t in tasks)[len(tasks) // 2],
            }
        )
    )


if __name__ == "__main__":
    main()
