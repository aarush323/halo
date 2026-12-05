"""Ask a big model to make the smallest fix to Gemma's failed CUDA answers, using the grader's real error.

Writes candidate rows (same format as the grader input) with the fixed code, plus edit-size stats.
"""

import argparse
import difflib
import glob
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from competition.eval_kernels import _extract, _prompt  # noqa: E402
from competition.infra.env_utils import load_env  # noqa: E402

URL = "https://inference.baseten.co/v1/chat/completions"
FIX_PROMPT = """You are fixing a CUDA kernel answer that failed an automatic grader.

TASK GIVEN TO THE STUDENT:
{task}

STUDENT ANSWER (failed):
```python
{code}
```

GRADER RESULT: failed at stage "{phase}".
ERROR:
{error}

Make the SMALLEST change that fixes this failure. Keep the student's kernel design, names, structure and comments.
Change only the lines that must change. Follow every rule in the task (a real CUDA kernel via load_inline must do the
core work; no computation in __init__; load_inline needs name=). Return the complete corrected file in exactly one
```python code block and nothing else."""


def ask(key, model, prompt):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 12000,
        "reasoning_effort": "low",
    }
    err = None
    for attempt in range(4):
        try:
            r = requests.post(URL, json=body, timeout=600, headers={"Authorization": f"Api-Key {key}"}).json()
            if "choices" in r:
                return r
            err = r
        except Exception as exc:  # noqa: BLE001
            err = str(exc)
        time.sleep(5 * (attempt + 1))
    return {"error": str(err)[:300]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash")
    parser.add_argument("--out", type=Path, default=HERE / "fix" / "candidates.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    key = load_env()["BASETEN_API_KEY"]
    tasks = {json.loads(line)["task_id"]: json.loads(line) for line in (HERE / "train192.jsonl").open()}
    failed = [
        t
        for f in sorted(glob.glob(str(HERE / "grade" / "shard*.json")))
        for t in json.loads(Path(f).read_text())["tasks"]
        if not t.get("correct") and t.get("candidate_code")
    ]
    if args.limit:
        failed = failed[: args.limit]

    def one(t):
        prompt = FIX_PROMPT.format(
            task=_prompt(tasks[t["task_id"]], "cuda"),
            code=t["candidate_code"],
            phase=t.get("phase"),
            error=str(t.get("error"))[-3000:],
        )
        r = ask(key, args.model, prompt)
        base = {
            k: v
            for k, v in t.items()
            if k
            in ("task_id", "dialect", "reference_sha256", "sampling_seed", "seed", "prompt_sha256", "raw_completion")
        }
        row = {
            **base,
            "candidate_id": t["candidate_id"] + "-fix",
            "orig_phase": t.get("phase"),
            "orig_code": t["candidate_code"],
            "fixer_model": args.model,
        }
        if "error" in r:
            return {**row, "candidate_code": "", "extract_status": "api_error", "fixer_error": r["error"]}
        text = r["choices"][0]["message"].get("content") or ""
        code, status = _extract(f"<|channel>thought\n<channel|>{text}<turn|>")
        old, new = t["candidate_code"].splitlines(), code.splitlines()
        changed = sum(1 for op in difflib.ndiff(old, new) if op[:2] in ("+ ", "- "))
        usage = r.get("usage", {})
        return {
            **row,
            "candidate_code": code,
            "candidate_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "extract_status": status,
            "lines_changed": changed,
            "orig_lines": len(old),
            "similarity": round(difflib.SequenceMatcher(None, t["candidate_code"], code).ratio(), 3),
            "fixer_tokens": usage.get("completion_tokens"),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("w") as f:
        for row in pool.map(one, failed):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(
                row["task_id"],
                row["orig_phase"],
                row["extract_status"],
                row.get("lines_changed"),
                row.get("similarity"),
                flush=True,
            )


if __name__ == "__main__":
    main()
