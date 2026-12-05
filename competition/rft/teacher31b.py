"""Generate teacher answers (default Gemma 4 31B) on OpenRouter in the grader's candidate format, reusing the 26B rows as templates."""

import argparse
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

MAX_TOKENS = 32768
URLS = {
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "nebius": "https://api.studio.nebius.com/v1/chat/completions",
    "mistral": "https://api.mistral.ai/v1/chat/completions",
}


def ask(key, provider, model, prompt, seed, think_tokens, max_tokens=MAX_TOKENS, student=False):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "seed": seed}
    if student:  # Gemma's own generation_config sampling, full-precision providers only
        body.update(temperature=1.0, top_p=0.95, top_k=64, provider={"quantizations": ["bf16"]})
    if provider == "mistral":
        body["random_seed"] = body.pop("seed")
    if provider == "openrouter":
        body["reasoning"] = {"max_tokens": think_tokens} if think_tokens else {"enabled": True}
    elif think_tokens:
        body["reasoning_effort"] = "medium"
    for attempt in range(4):
        try:
            r = requests.post(
                URLS[provider], json=body, timeout=900, headers={"Authorization": f"Bearer {key}"}
            ).json()
            if "choices" in r:
                return r
            err = r.get("error")
        except Exception as exc:  # noqa: BLE001
            err = str(exc)
        time.sleep(5 * (attempt + 1))
    return {"error": str(err)[:300]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", default="compute_gemm:40,memory_bound:20")
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--model", default="google/gemma-4-31b-it")
    parser.add_argument("--tag", default="t31")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--student", action="store_true", help="sample like the student's vLLM runs")
    parser.add_argument("--key-name", default="")
    parser.add_argument("--provider", choices=["openrouter", "nebius", "mistral"], default="openrouter")
    parser.add_argument("--think-tokens", type=int, default=0, help="reasoning budget; 0 leaves it to the provider")
    parser.add_argument("--out", type=Path, default=HERE / "t31" / "candidates.jsonl")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    key = (
        load_env()[args.key_name]
        if args.key_name
        else load_env()[
            {"nebius": "NEBIUS_API_KEY", "mistral": "MISTRAL_API_KEY"}.get(args.provider, "OPENROUTER_API_KEY")
        ]
    )
    tasks = {json.loads(line)["task_id"]: json.loads(line) for line in (HERE / "train192.jsonl").open()}
    templates = {json.loads(line)["task_id"]: json.loads(line) for line in (HERE / "gen" / "candidates.jsonl").open()}
    want = dict(item.split(":") for item in args.classes.split(","))
    picked = []
    for cls, n in want.items():
        picked += [t for t in tasks.values() if t["bottleneck_class"] == cls][: int(n)]

    def one(task):
        prompt = _prompt(task, "cuda")
        r = ask(key, args.provider, args.model, prompt, args.seed, args.think_tokens, args.max_tokens, args.student)
        base = templates[task["task_id"]]
        if "error" in r:
            return {
                **base,
                "candidate_id": f"{task['task_id']}::cuda::{args.tag}-{args.seed}",
                "candidate_code": "",
                "raw_completion": "",
                "extract_status": "api_error",
                "teacher_error": r["error"],
            }
        m = r["choices"][0]["message"]
        thought, final = m.get("reasoning") or m.get("reasoning_content") or "", m.get("content") or ""
        if isinstance(final, list):  # Magistral returns thinking and text chunks
            thought = "".join(t.get("text", "") for c in final if c.get("type") == "thinking" for t in c["thinking"])
            final = "".join(c.get("text", "") for c in final if c.get("type") == "text")
        raw = f"<|channel>thought\n{thought}<channel|>{final}<turn|>"
        code, status = _extract(raw)
        usage = r.get("usage", {})
        return {
            **base,
            "candidate_id": f"{task['task_id']}::cuda::{args.tag}-{args.seed}",
            "candidate_code": code,
            "candidate_sha256": hashlib.sha256(code.encode()).hexdigest(),
            "raw_completion": raw,
            "extract_status": status,
            "generated_tokens": usage.get("completion_tokens"),
            "hit_max_new_tokens": r["choices"][0].get("finish_reason") == "length",
            "teacher_model": args.model,
            "teacher_provider": r.get("provider"),
            "finish_reason": r["choices"][0].get("finish_reason"),
            "teacher_usd": usage.get("cost"),
            "sampling_seed": args.seed,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.out.open()] if args.out.exists() else []
    done = {r["task_id"] for r in rows if r["extract_status"] != "api_error"}
    rows = [r for r in rows if r["task_id"] in done]
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    picked = [t for t in picked if t["task_id"] not in done]
    with ThreadPoolExecutor(args.workers) as pool, args.out.open("a") as f:
        for row in pool.map(one, picked):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(row["task_id"], row["extract_status"], row.get("generated_tokens"), flush=True)
    cost = sum(r.get("teacher_usd") or 0 for r in rows)
    print(json.dumps({"rows": len(rows), "usd": round(cost, 3), "ok": sum(r["extract_status"] == "ok" for r in rows)}))


if __name__ == "__main__":
    main()
