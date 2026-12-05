"""Sample the student (Gemma 4 26B) on the train pool through OpenRouter, in the grader's candidate format.

Sampling matches the vLLM runs: Gemma's generation_config (T=1.0, top_p=0.95, top_k=64), thinking on, 16384 max
tokens, full-precision (bf16) providers only. Requests are spread over the given API keys.
"""

import argparse
import hashlib
import itertools
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from competition.eval_kernels import _extract, _prompt, load_problems  # noqa: E402
from competition.infra.env_utils import load_env  # noqa: E402

MODEL = "google/gemma-4-26b-a4b-it"
URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOKENS = 16384


def ask(key, prompt, seed):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": MAX_TOKENS,
        "seed": seed,
        "reasoning": {"enabled": True},
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "provider": {"quantizations": ["bf16"]},
    }
    err = None
    for attempt in range(6):
        try:
            r = requests.post(URL, json=body, timeout=900, headers={"Authorization": f"Bearer {key}"}).json()
            if "choices" in r:
                return r
            err = r.get("error") or r
        except Exception as exc:  # noqa: BLE001
            err = str(exc)
        time.sleep(10 * (attempt + 1))
    return {"error": str(err)[:300]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        default="reduction_scan:1,layout_odd_tail:2,memory_bound:2,compute_gemm:2",
        help="samples per task, per bottleneck class",
    )
    parser.add_argument("--keys", default="OPENROUTER_API_KEY,OPENROUTER_API_KEY_SECONDARY")
    parser.add_argument("--out", type=Path, default=HERE / "or26" / "candidates.jsonl")
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--first-seed", type=int, default=101)
    parser.add_argument("--plan", type=Path, help="JSON {task_id: samples}; overrides --samples")
    args = parser.parse_args()
    env = load_env()
    keys = [env[k] for k in args.keys.split(",")]
    pool = ROOT / "data_cache" / "op_graphs" / "train.jsonl"
    meta = {json.loads(line)["task_id"]: json.loads(line) for line in pool.open()}
    tasks = load_problems(str(pool))
    per_class = {c: int(n) for c, n in (x.split(":") for x in args.samples.split(","))}
    plan = json.loads(args.plan.read_text()) if args.plan else None
    count = (
        (lambda t: plan.get(t["task_id"], 0))
        if plan
        else (lambda t: per_class[meta[t["task_id"]]["bottleneck_class"]])
    )
    jobs = [(t, args.first_seed + i) for t in tasks for i in range(count(t))]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {r["candidate_id"] for r in map(json.loads, args.out.open()) if r["extract_status"] != "api_error"}
        kept = [line for line in args.out.open() if json.loads(line)["candidate_id"] in done]
        args.out.write_text("".join(kept))
    jobs = [(t, s) for t, s in jobs if f"{t['task_id']}::cuda::or26-{s}" not in done]
    print(f"{len(jobs)} requests to send", flush=True)
    key_cycle = itertools.cycle(keys)
    lock = threading.Lock()

    def one(job):
        task, seed = job
        with lock:
            key = next(key_cycle)
        prompt = _prompt(task, "cuda")
        r = ask(key, prompt, seed)
        row = {
            "candidate_id": f"{task['task_id']}::cuda::or26-{seed}",
            "task_id": task["task_id"],
            "dialect": "cuda",
            "sampling_seed": seed,
            "seed": 42,
            "reference_code": task["reference_code"],
            "hidden_test_spec": task["hidden_test_spec"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "bottleneck_class": meta[task["task_id"]]["bottleneck_class"],
            "graph_family_id": meta[task["task_id"]]["graph_family_id"],
        }
        if "error" in r:
            return {
                **row,
                "candidate_code": "",
                "raw_completion": "",
                "extract_status": "api_error",
                "gen_error": r["error"],
            }
        choice = r["choices"][0]
        m = choice["message"]
        raw = f"<|channel>thought\n{m.get('reasoning') or ''}<channel|>{m.get('content') or ''}<turn|>"
        code, status = _extract(raw)
        usage = r.get("usage", {})
        return {
            **row,
            "candidate_code": code,
            "candidate_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "raw_completion": raw,
            "extract_status": status,
            "generated_tokens": usage.get("completion_tokens"),
            "hit_max_new_tokens": choice.get("finish_reason") == "length",
            "finish_reason": choice.get("finish_reason"),
            "gen_provider": r.get("provider"),
            "gen_usd": usage.get("cost"),
        }

    with ThreadPoolExecutor(args.workers) as ex, args.out.open("a") as f:
        for i, row in enumerate(ex.map(one, jobs), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    rows = [json.loads(line) for line in args.out.open()]
    print(
        json.dumps(
            {
                "rows": len(rows),
                "usd": round(sum(r.get("gen_usd") or 0 for r in rows), 3),
                "ok": sum(r["extract_status"] == "ok" for r in rows),
                "api_error": sum(r["extract_status"] == "api_error" for r in rows),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
