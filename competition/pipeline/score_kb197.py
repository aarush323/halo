"""Score one model on the 197 KernelBench-Verified L1/L2 tasks — the submission's eval command.

The reported numbers come from this protocol: thinking on, one sample per task, seed 42 (or the seed you
pass), 16384 new tokens, Halo's prompt and template, hardened timing, and the four input distributions.
Generation uses the vLLM engine when it is importable (the configuration that produced the reported
numbers) and the transformers engine otherwise; both draw the same per-task sample from the same seed.
The header line ``engine=...`` records which one ran.

Examples:
    python competition/pipeline/score_kb197.py --model google/gemma-4-26B-A4B-it --seed 42 --output /tmp/base-42
    python competition/pipeline/score_kb197.py --model <hub-repo-or-adapter> --seed 42 --output /tmp/v3-42
"""

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBLEMS = "kernel_bench_verified"
TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
MAX_NEW_TOKENS = 16384
MAX_MODEL_LEN = 24576


def resolve_engine(requested):
    """Pick the generation engine; an explicit engine that cannot run is an error, not a fallback."""
    if requested == "transformers":
        return "transformers"
    if requested == "vllm":
        if importlib.util.find_spec("vllm") is None:
            raise SystemExit("--engine vllm needs the Halo vLLM image (vllm is not importable here)")
        return "vllm"
    return "vllm" if importlib.util.find_spec("vllm") is not None else "transformers"


def commands(model, seed, output, engine, *, batch_size=8, max_tasks=None):
    """The argv of every stage, generation first. The transformers engine generates and verifies in one run."""
    output = Path(output)
    common = ["--seed", str(seed), "--dialect", "cuda", "--mode", "final_4dist", "--timing-mode", "hardened"]
    caps = ["--max-tasks", str(max_tasks)] if max_tasks else []
    verify = [
        sys.executable,
        "competition/eval_kernels.py",
        "--verify-candidates",
        str(output / "candidates.jsonl"),
        "--problems",
        PROBLEMS,
        "--output",
        str(output / "kernels.json"),
        *common,
        "--arch",
        "9.0",
    ]
    if engine == "vllm":
        generate = [
            sys.executable,
            "competition/eval_vllm_generate.py",
            "--mode",
            "kernels",
            "--model",
            model,
            "--problems",
            PROBLEMS,
            "--output",
            str(output / "candidates.jsonl"),
            "--seed",
            str(seed),
            "--dialect",
            "cuda",
            "--enable-thinking-list",
            "true",
            "--max-new-tokens",
            str(MAX_NEW_TOKENS),
            "--max-model-len",
            str(MAX_MODEL_LEN),
            "--template",
            TEMPLATE,
            *caps,
        ]
        return {"generate": generate, "verify": verify}
    generate = [
        sys.executable,
        "competition/eval_kernels.py",
        "--model",
        model,
        "--problems",
        PROBLEMS,
        "--output",
        str(output / "kernels.json"),
        *common,
        "--enable-thinking",
        "true",
        "--max-new-tokens",
        str(MAX_NEW_TOKENS),
        "--batch-size",
        str(batch_size),
        "--arch",
        "9.0",
        *caps,
    ]
    return {"generate": generate}


def run(stage, argv):
    sys.stderr.write(f"stage={stage}\n$ {shlex.join(argv)}\n")
    env = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep)}
    subprocess.run(argv, cwd=REPO, env=env, check=True)


def metrics(output):
    report = json.loads((Path(output) / "kernels.json").read_text())
    return {"tasks": len(report["tasks"]), "metrics": report["metrics"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hub id, local checkpoint, or PEFT adapter.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", choices=["auto", "vllm", "transformers"], default="auto")
    parser.add_argument("--batch-size", type=int, default=8, help="transformers engine only.")
    parser.add_argument("--max-tasks", type=int, help="Score only the first N tasks (smoke test).")
    args = parser.parse_args()
    engine = resolve_engine(args.engine)
    sys.stderr.write(f"engine={engine}\n")
    args.output.mkdir(parents=True, exist_ok=True)
    for stage, argv in commands(
        args.model, args.seed, args.output, engine, batch_size=args.batch_size, max_tasks=args.max_tasks
    ).items():
        run(stage, argv)
    summary = {"model": args.model, "seed": args.seed, "engine": engine, **metrics(args.output)}
    (args.output / "score.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
