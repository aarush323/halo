"""Feed new OpenRouter answers to the Colab grading queues, after the free local rule check.

Keeps state in or26/dispatch.json. Each batch has unique task_ids (the grader requires it) and goes to the next
session in turn. Loops until generation has finished and every answer is dispatched.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "competition" / "scripts"))
import batch_verify_h200 as batch  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", default="halo-verify,halo-v2")
    parser.add_argument("--batch", type=int, default=40)
    parser.add_argument("--gen-pid", type=int, required=True)
    args = parser.parse_args()
    verifier = batch._load_verifier_module()
    src = HERE / "or26" / "candidates.jsonl"
    state_path = HERE / "or26" / "dispatch.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"sent": {}, "static": {}, "n": 0}
    sessions = args.sessions.split(",")
    work = HERE / "or26" / "batches"
    work.mkdir(exist_ok=True)
    while True:
        gen_alive = subprocess.run(["kill", "-0", str(args.gen_pid)], capture_output=True).returncode == 0
        rows = [json.loads(line) for line in src.open()] if src.exists() else []
        fresh = []
        for r in rows:
            cid = r["candidate_id"]
            if r["extract_status"] == "api_error" or cid in state["sent"] or cid in state["static"]:
                continue
            reason = None if r["candidate_code"] else f"no_code:{r['extract_status']}"
            reason = reason or verifier.static_antihack_check(r["candidate_code"], "cuda", r["reference_code"])
            if reason:
                state["static"][cid] = str(reason)[:200]
            else:
                fresh.append(r)
        while fresh and (len(fresh) >= args.batch or not gen_alive):
            seen, chunk, rest = set(), [], []
            for r in fresh:
                (rest if r["task_id"] in seen or len(chunk) >= args.batch else chunk).append(r)
                if chunk and chunk[-1] is r:
                    seen.add(r["task_id"])
            fresh = rest
            name = f"b{state['n']:03d}"
            session = sessions[state["n"] % len(sessions)]
            path = work / f"{name}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in chunk))
            up = subprocess.run(
                ["colab", "upload", "-s", session, str(path), f"/content/q/{name}.jsonl"],
                capture_output=True,
                text=True,
                timeout=300,
            )
            if up.returncode != 0:
                print(f"upload failed {name} -> {session}: {up.stderr[-200:]}", flush=True)
                break
            for r in chunk:
                state["sent"][r["candidate_id"]] = [name, session]
            state["n"] += 1
            print(f"{name}: {len(chunk)} -> {session}", flush=True)
        state_path.write_text(json.dumps(state))
        print(
            f"gen_alive={gen_alive} rows={len(rows)} sent={len(state['sent'])} static={len(state['static'])}",
            flush=True,
        )
        if not gen_alive and not fresh:
            break
        time.sleep(120)


if __name__ == "__main__":
    main()
