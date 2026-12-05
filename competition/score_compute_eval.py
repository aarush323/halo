"""Score one model on the 24 frozen NVIDIA ComputeEval problems — the submission's eval command.

The problems are not redistributed with this repository: they are downloaded from ``nvidia/compute-eval``
at the revision the selection pins (``data/problems.jsonl``, NVIDIA Evaluation Dataset License) and the
bytes are checked against the selection's ``source_sha256`` before anything runs. Generation serves the
model (or the PEFT adapter merged into it) with vLLM, temperature 0.2, top_p 0.95 and one shared seed, and
the released test files then compile and run against each generated file as an unprivileged user. Needs the
Halo vLLM image and one GPU.

Examples:
    python competition/score_compute_eval.py --model google/gemma-4-26B-A4B-it --seed 42 --output /tmp/ce-base-42
    python competition/score_compute_eval.py --model <hub-repo-or-adapter> --seed 42 --output /tmp/ce-v3-42
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = Path(__file__).resolve().parents[1]
SELECTION = REPO / "competition/configs/compute_eval_diagnostic.json"
DATASET_FILE = "data/problems.jsonl"
TOKENIZER = "google/gemma-4-26B-A4B-it"
TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
GRADE_WORKERS = 4


def load_selection(path=SELECTION):
    """The frozen selection: dataset repo, revision, digest, ids and every sampling setting."""
    selection = json.loads(Path(path).read_text(encoding="utf-8"))
    if selection["group"] != "cuda-kernels":
        raise SystemExit(f"selection group is {selection['group']!r}, expected cuda-kernels")
    return selection


def datapack(selection):
    """Download the pinned problems file and refuse anything but the bytes the selection names."""
    path = Path(
        hf_hub_download(
            repo_id=selection["dataset"],
            repo_type="dataset",
            filename=DATASET_FILE,
            revision=selection["revision"],
        )
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != selection["source_sha256"]:
        raise SystemExit(
            f"downloaded {selection['dataset']}@{selection['revision']} hashes to {digest}, "
            f"selection pins {selection['source_sha256']}"
        )
    return path


def commands(model, seed, output, problems, selection):
    """The argv of both stages: the model writes one file per problem, then the released tests grade them."""
    output = Path(output)
    settings = selection["settings"]
    generate = [
        sys.executable,
        "competition/eval_compute_eval.py",
        "generate",
        "--problems",
        str(problems),
        "--selection",
        str(SELECTION),
        "--model",
        model,
        "--tokenizer",
        TOKENIZER,
        "--template",
        TEMPLATE,
        "--arm",
        "model",
        "--enable-thinking-list",
        "true",
        "--output-dir",
        str(output / "candidates"),
        "--max-new-tokens",
        str(settings["max_new_tokens"]),
        "--max-model-len",
        str(settings["max_model_len"]),
        "--temperature",
        str(settings["temperature"]),
        "--top-p",
        str(settings["top_p"]),
        "--seed",
        str(seed),
    ]
    candidates = output / "candidates" / "candidates_model_think-on.jsonl"
    grade = [
        sys.executable,
        "competition/eval_compute_eval.py",
        "grade",
        "--problems",
        str(problems),
        "--selection",
        str(SELECTION),
        "--candidates",
        str(candidates),
        "--output",
        str(output / "grade.json"),
        "--workdir",
        str(output / "grade-work"),
        "--max-workers",
        str(GRADE_WORKERS),
        "--baseline-check",
    ]
    return {"generate": generate, "grade": grade}


def run(stage, argv):
    sys.stderr.write(f"stage={stage}\n$ {shlex.join(argv)}\n")
    env = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}".rstrip(os.pathsep)}
    subprocess.run(argv, cwd=REPO, env=env, check=True)


def metrics(output):
    summary = json.loads((Path(output) / "grade.json").read_text())
    return {
        "tasks": len({row["task_id"] for row in summary["rows"]}),
        "compiled": summary["compiled"],
        "passed": summary["passed"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Base model, or the PEFT adapter to merge and serve.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", required=True, help="Directory for candidates and the grade record; outside the repo."
    )
    args = parser.parse_args()
    if importlib.util.find_spec("vllm") is None:
        raise SystemExit("ComputeEval generation serves the model with vLLM: run this in the Halo vLLM image")
    selection = load_selection()
    problems = datapack(selection)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    argv = commands(args.model, args.seed, output, problems, selection)
    run("generate", argv["generate"])
    run("grade", argv["grade"])
    report = {
        "model": args.model,
        "seed": args.seed,
        **metrics(output),
        "temperature": selection["settings"]["temperature"],
        "top_p": selection["settings"]["top_p"],
        "dataset": selection["dataset"],
        "revision": selection["revision"],
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    sys.stdout.write(json.dumps(report) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
