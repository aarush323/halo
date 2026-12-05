"""Send every new rule-clean OpenRouter answer to the Modal L4 grader in one wave, then record what was sent.

Usage: modal_wave.py  (run again for each new wave; state in or26/modal_state.json, results in or26/modal_out.jsonl)
"""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "competition" / "scripts"))
import batch_verify_h200 as batch  # noqa: E402

GRADER = Path(
    "/private/tmp/claude-501/-Volumes-SSD-Projects-Hackathons-white-circle-halo-halo-private/"
    "76337e81-8329-4643-8f4d-efa85442154f/scratchpad/colabpkg/modal/grade_l4.py"
)
SHARD = 30


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "or26" / "candidates.jsonl"
    verifier = batch._load_verifier_module()
    state_path = HERE / "or26" / "modal_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"sent": [], "static": {}, "wave": 0}
    sent = set(state["sent"])
    fresh = []
    for line in src.open():
        r = json.loads(line)
        cid = r["candidate_id"]
        if r["extract_status"] == "api_error" or cid in sent or cid in state["static"]:
            continue
        reason = None if r["candidate_code"] else f"no_code:{r['extract_status']}"
        reason = reason or verifier.static_antihack_check(r["candidate_code"], "cuda", r["reference_code"])
        if reason:
            state["static"][cid] = str(reason)[:200]
        else:
            fresh.append(r)
    shards = []
    while fresh:
        seen, chunk, rest = set(), [], []
        for r in fresh:
            if r["task_id"] in seen or len(chunk) >= SHARD:
                rest.append(r)
            else:
                chunk.append(r)
                seen.add(r["task_id"])
        shards.append(chunk)
        fresh = rest
    wave_dir = HERE / "or26" / f"wave{state['wave']:02d}"
    wave_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for i, chunk in enumerate(shards):
        path = wave_dir / f"s{i:03d}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in chunk))
        files.append(str(path))
    print(
        json.dumps(
            {
                "wave": state["wave"],
                "answers": sum(map(len, shards)),
                "shards": len(shards),
                "static_total": len(state["static"]),
            }
        ),
        flush=True,
    )
    if not files:
        state_path.write_text(json.dumps(state))
        return
    subprocess.run(
        [
            "modal",
            "run",
            str(GRADER),
            "--files",
            ",".join(files),
            "--shard",
            str(SHARD),
            "--out",
            str(HERE / "or26" / "modal_out.jsonl"),
        ],
        check=True,
        cwd=GRADER.parent,
    )
    state["sent"] += [r["candidate_id"] for chunk in shards for r in chunk]
    state["wave"] += 1
    state_path.write_text(json.dumps(state))


if __name__ == "__main__":
    main()
