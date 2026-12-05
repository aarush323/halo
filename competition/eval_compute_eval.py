"""NVIDIA ComputeEval diagnostic: one vLLM engine writes files, the Halo image runs the released tests.

Step A (``generate``, ``halo:vllm``) asks one engine for the complete target file of every frozen task in
each arm, through the pinned upstream prompt in :mod:`competition.compute_eval_prompting` and upstream's
own extraction. Step B (``grade``, ``halo:hopper``) compiles each problem's released test files against
that file in a throwaway directory and runs the released test command, so a count is "the released tests
passed", never a harness of our own. The problem spec supplies every command Step B runs; a model
contributes one source file.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from . import verifier
    from .compute_eval_prompting import build_completion_task, build_messages, parse_generated_file
    from .eval_general import decode_generation, resolve_stop_token_ids
    from .eval_vllm_generate import (
        build_engine,
        check_fit,
        encode_prompt,
        load_tokenizer,
        resolve_model,
        sampling_params,
        write_json,
        write_jsonl,
    )
else:
    import verifier
    from compute_eval_prompting import build_completion_task, build_messages, parse_generated_file
    from eval_general import decode_generation, resolve_stop_token_ids
    from eval_vllm_generate import (
        build_engine,
        check_fit,
        encode_prompt,
        load_tokenizer,
        resolve_model,
        sampling_params,
        write_json,
        write_jsonl,
    )

THINKING_TAG = "<|channel>thought"
THINKING_END = "<channel|>"
TAIL_CHARS = 4000
BUILD_TIMEOUT_SECONDS = 900
DEFAULT_TEST_TIMEOUT_SECONDS = 120.0
# The released commands run as an unprivileged user, so candidate code reaches neither the job's secrets nor
# the private bucket the job mounted as root.
UNPRIVILEGED_UID = 65534
UNPRIVILEGED_GID = 65534


def log(message):
    """Progress on stderr, so stdout stays one machine-readable record."""
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def candidate_file(arm, enable_thinking):
    """The one name an arm's candidates file carries, here and in the bucket the job wrote it to."""
    return f"candidates_{arm}_think-{'on' if enable_thinking else 'off'}.jsonl"


def load_problems(path, selection_path):
    """The frozen tasks in selection order: the same problems every arm is asked for."""
    by_id = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                problem = json.loads(line)
                by_id[problem["task_id"]] = problem
    selection = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    missing = [task_id for task_id in selection["ids"] if task_id not in by_id]
    if missing:
        raise ValueError(f"Selection names {len(missing)} problem(s) the datapack lacks: {missing[:5]}")
    return [by_id[task_id] for task_id in selection["ids"]]


def answer_text(completion):
    """The assistant turn a chat client would receive: a leading thought channel is not part of it."""
    text = completion.lstrip()
    if not text.startswith(THINKING_TAG):
        return completion
    end = text.find(THINKING_END)
    return completion if end < 0 else text[end + len(THINKING_END) :].lstrip("\n")


def sampling_kwargs(task, *, max_new_tokens, stop_token_ids, seed, temperature, top_p):
    """One request's knobs: upstream's stop strings, the template's turn ends, one shared seed."""
    return {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_new_tokens,
        "stop": list(task["stop_sequences"]),
        "stop_token_ids": list(stop_token_ids),
        "skip_special_tokens": False,
        "include_stop_str_in_output": True,
        "seed": seed,
    }


def render_prompt(tokenizer, task, *, enable_thinking):
    """Render the upstream chat turns through the checkout's template, the way a chat endpoint would."""
    rendered = tokenizer.apply_chat_template(
        build_messages(task),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return encode_prompt(tokenizer, rendered)


def candidate_row(task, problem, *, arm, enable_thinking, completion, prompt_tokens, completion_tokens, settings):
    """One candidate: what was asked, what came back, and the file the released tests will compile."""
    return {
        "task_id": task["task_id"],
        "arm": arm,
        "group": problem["group"],
        "difficulty": problem["metadata"]["difficulty"],
        "enable_thinking": enable_thinking,
        "target_path": task["target_path"],
        "prompt_sha256": task["prompt_sha256"],
        "prompt_format_version": task["prompt_format_version"],
        "stop_sequences": task["stop_sequences"],
        "settings": settings,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "completion": completion,
        "extracted": parse_generated_file(answer_text(completion), task["target_path"]),
    }


def parse_thinking_list(value):
    """Read ``--enable-thinking-list``: ``true,false`` renders both passes from a single engine load."""
    items = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not items or any(item not in {"true", "false"} for item in items):
        raise ValueError("--enable-thinking-list needs one or more of: true, false")
    return [item == "true" for item in items]


def generation_settings(args, tasks):
    """The one settings block every arm shares, so a comparison differs by adapter and thinking only."""
    return {
        "engine": "vllm",
        "model": args.model,
        "tokenizer": args.tokenizer,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "prompt_format_version": tasks[0]["prompt_format_version"],
        "tasks": len(tasks),
    }


def generate_pass(llm, tokenizer, problems, tasks, args, *, arm, enable_thinking, stop_ids, settings, output):
    """One engine load renders one thinking setting for every frozen task."""
    prompt_ids = [render_prompt(tokenizer, task, enable_thinking=enable_thinking) for task in tasks]
    check_fit(args, [len(ids) for ids in prompt_ids])
    params = sampling_params(
        [
            sampling_kwargs(
                task,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=stop_ids,
                seed=args.seed,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            for task in tasks
        ]
    )
    log(f"{arm} thinking={enable_thinking}: {len(tasks)} prompts, longest {max(len(i) for i in prompt_ids)} tokens")
    started = time.time()
    requests = llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params, use_tqdm=False)
    rows = []
    for problem, task, request in zip(problems, tasks, requests, strict=True):
        completion = decode_generation(tokenizer, list(request.outputs[0].token_ids), stop_ids)
        rows.append(
            candidate_row(
                task,
                problem,
                arm=arm,
                enable_thinking=enable_thinking,
                completion=completion,
                prompt_tokens=len(request.prompt_token_ids),
                completion_tokens=len(request.outputs[0].token_ids),
                settings=settings,
            )
        )
    write_jsonl(output, rows)
    extracted = sum(1 for row in rows if row["extracted"] is not None)
    log(f"{arm} thinking={enable_thinking}: {extracted}/{len(rows)} files extracted in {time.time() - started:.0f}s")
    return rows


def cmd_generate(args):
    """Generate every frozen task for one arm, one candidates JSONL per thinking setting."""
    problems = load_problems(args.problems, args.selection)
    if args.max_tasks is not None:
        problems = problems[: args.max_tasks]
    tasks = [build_completion_task(problem) for problem in problems]
    tokenizer = load_tokenizer(args.tokenizer, args.template)
    stop_ids = resolve_stop_token_ids(tokenizer)
    settings = generation_settings(args, tasks)
    llm = build_engine(
        resolve_model(args.model),
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for enable_thinking in parse_thinking_list(args.enable_thinking_list):
        output = out_dir / candidate_file(args.arm, enable_thinking)
        generate_pass(
            llm,
            tokenizer,
            problems,
            tasks,
            args,
            arm=args.arm,
            enable_thinking=enable_thinking,
            stop_ids=stop_ids,
            settings=settings,
            output=output,
        )
        written.append(str(output))
    write_json(out_dir / f"generation_{args.arm}.json", {"arm": args.arm, "settings": settings, "files": written})
    sys.stdout.write(json.dumps({"status": "generated", "arm": args.arm, "files": written}) + "\n")
    return 0


def write_task_tree(problem, candidate, scratch):
    """Lay out the released context, test and solution files exactly where the spec's commands expect them."""
    for source in problem.get("context_files") or ():
        write_source(scratch, source["path"], source["content"])
    for source in problem.get("test_files") or ():
        write_source(scratch, source["path"], source["content"])
    write_source(scratch, candidate["extracted"]["path"], candidate["extracted"]["content"])


def write_source(scratch, relative, content):
    """Write one file inside the scratch tree, refusing a path that would escape it."""
    path = (scratch / relative).resolve()
    if not path.is_relative_to(scratch.resolve()):
        raise ValueError(f"Refusing to write outside the scratch tree: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def sandbox_prefix():
    """The unprivileged wrapper every released command runs behind, or a refusal when it is unavailable."""
    if shutil.which("setpriv") is None:
        raise ValueError("Grading runs the released commands as an unprivileged user: setpriv is missing")
    probe = subprocess.run(
        ["setpriv", f"--reuid={UNPRIVILEGED_UID}", f"--regid={UNPRIVILEGED_GID}", "--clear-groups", "true"],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        raise ValueError(f"setpriv cannot drop to uid {UNPRIVILEGED_UID}: {probe.stderr.strip()}")
    return ["setpriv", f"--reuid={UNPRIVILEGED_UID}", f"--regid={UNPRIVILEGED_GID}", "--clear-groups"]


def run_step(command, scratch, timeout, prefix):
    """Run one released command in the scratch tree, in its own process group, with a scrubbed environment."""
    started = time.time()
    process = subprocess.Popen(
        [*prefix, "bash", "-c", command],
        cwd=scratch,
        env=verifier._worker_env(scratch),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        timed_out = True
    return {
        "command": command,
        "returncode": None if timed_out else process.returncode,
        "timed_out": timed_out,
        "elapsed_s": round(time.time() - started, 3),
        "stdout_tail": (stdout or "")[-TAIL_CHARS:],
        "stderr_tail": (stderr or "")[-TAIL_CHARS:],
    }


def scratch_name(candidate):
    """A directory name carrying the arm, the thinking setting and the task, with no slash."""
    return f"{candidate['arm']}-{'on' if candidate['enable_thinking'] else 'off'}-{candidate['task_id'].replace('/', '-')}"


def grade_candidate(candidate, problem, workdir, prefix):
    """Compile and run the released tests against one candidate's file."""
    scratch = workdir / scratch_name(candidate)
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    scratch.chmod(0o777)
    row = {
        "task_id": candidate["task_id"],
        "arm": candidate["arm"],
        "enable_thinking": candidate["enable_thinking"],
        "difficulty": candidate["difficulty"],
        "extracted": candidate["extracted"] is not None,
    }
    if candidate["extracted"] is None:
        return {**row, "compiled": False, "passed": False, "reason": "no_file"}
    write_task_tree(problem, candidate, scratch)
    build = run_step(problem["build_command"], scratch, BUILD_TIMEOUT_SECONDS, prefix)
    row["build"] = build
    if build["timed_out"] or build["returncode"] != 0:
        return {**row, "compiled": False, "passed": False, "reason": "compile"}
    timeout = float(problem.get("timeout_seconds") or DEFAULT_TEST_TIMEOUT_SECONDS)
    test = run_step(problem["test_command"], scratch, timeout, prefix)
    row["test"] = test
    passed = (not test["timed_out"]) and test["returncode"] == 0
    return {**row, "compiled": True, "passed": passed, "reason": "pass" if passed else "test"}


def baseline_candidate(problem):
    """The released reference solution, shaped like a candidate so the same code path grades it."""
    solution = problem["baseline_solution"]["files"][0]
    return {
        "task_id": problem["task_id"],
        "arm": "baseline",
        "enable_thinking": False,
        "difficulty": problem["metadata"]["difficulty"],
        "extracted": {"path": solution["path"], "content": solution["content"]},
    }


def baseline_check(problems, workdir, prefix, graded_ids):
    """Prove the harness itself: every released reference solution must compile and pass its own tests."""
    rows = [
        grade_candidate(baseline_candidate(problems[task_id]), problems[task_id], workdir, prefix)
        for task_id in sorted(graded_ids)
    ]
    return {
        "tasks": len(rows),
        "compiled": sum(1 for row in rows if row["compiled"]),
        "passed": sum(1 for row in rows if row["passed"]),
        "rows": [
            {"task_id": row["task_id"], "compiled": row["compiled"], "passed": row["passed"], "reason": row["reason"]}
            for row in rows
        ],
    }


def cmd_grade(args):
    """Grade every candidate against the released tests, one isolated scratch tree each."""
    problems = {problem["task_id"]: problem for problem in load_problems(args.problems, args.selection)}
    candidates = []
    for path in args.candidates:
        with Path(path).open(encoding="utf-8") as stream:
            candidates.extend(json.loads(line) for line in stream if line.strip())
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    prefix = sandbox_prefix()
    log(f"grading {len(candidates)} candidate(s) on {args.max_workers} worker(s) as uid {UNPRIVILEGED_UID}")
    with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
        rows = list(
            pool.map(
                lambda candidate: grade_candidate(candidate, problems[candidate["task_id"]], workdir, prefix),
                candidates,
            )
        )
    for row in rows:
        shutil.rmtree(workdir / scratch_name(row), ignore_errors=True)
    summary = {
        "candidates": len(rows),
        "compiled": sum(1 for row in rows if row["compiled"]),
        "passed": sum(1 for row in rows if row["passed"]),
        "isolation": {"uid": UNPRIVILEGED_UID, "env": "allowlist", "workdir": str(workdir)},
        "rows": rows,
    }
    if args.baseline_check:
        summary["baseline"] = baseline_check(
            problems, workdir, prefix, {candidate["task_id"] for candidate in candidates}
        )
        log(f"baseline: {summary['baseline']['passed']}/{summary['baseline']['tasks']} released solutions pass")
    write_json(Path(args.output), summary)
    sys.stdout.write(json.dumps({key: summary[key] for key in ("candidates", "compiled", "passed")}) + "\n")
    if args.baseline_check and summary["baseline"]["passed"] != summary["baseline"]["tasks"]:
        failed = [row["task_id"] for row in summary["baseline"]["rows"] if not row["passed"]]
        raise SystemExit(f"The harness cannot reproduce the released solutions: {failed}")
    return 0


def build_parser():
    """Build the CLI: both modes share the frozen selection and the datapack path."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--problems", required=True, help="compute-eval datapack JSONL")
    common.add_argument("--selection", required=True, help="frozen selection JSON naming ids and arms")
    generate = modes.add_parser("generate", parents=[common], help="Step A: generate candidates with vLLM.")
    generate.add_argument("--model", required=True, help="Base model, or the PEFT adapter to merge and serve.")
    generate.add_argument("--tokenizer", required=True, help="Tokenizer source shared by every arm.")
    generate.add_argument("--template", required=True, help="The checkout's chat template file.")
    generate.add_argument("--arm", required=True)
    generate.add_argument("--output-dir", required=True)
    generate.add_argument("--enable-thinking-list", default="true")
    generate.add_argument("--max-tasks", type=int, default=None)
    generate.add_argument("--max-new-tokens", type=int, default=24576)
    generate.add_argument("--max-model-len", type=int, default=40960)
    generate.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    generate.add_argument("--temperature", type=float, default=0.2)
    generate.add_argument("--top-p", type=float, default=0.95)
    generate.add_argument("--seed", type=int, default=42)
    generate.set_defaults(func=cmd_generate)
    grade = modes.add_parser("grade", parents=[common], help="Step B: run the released tests.")
    grade.add_argument("--candidates", nargs="+", required=True)
    grade.add_argument("--output", required=True)
    grade.add_argument("--workdir", default="/tmp/compute-eval-grade")
    grade.add_argument("--max-workers", type=int, default=4)
    grade.add_argument(
        "--baseline-check", action="store_true", help="Refuse a harness that fails a released solution."
    )
    grade.set_defaults(func=cmd_grade)
    return parser


def main():
    """Run one mode and return its exit code."""
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
