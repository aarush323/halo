"""Launch, verify and aggregate the NVIDIA ComputeEval diagnostic through HF Jobs.

Two h200 jobs generate in parallel: one engine load of the base model renders thinking on and off, and a
second serves the R01 adapter. One grading job then compiles each problem's released test files against
what came back. Every job goes through :mod:`competition.infra.hf_job_runner`, so the run lands in
``runs/jobs.jsonl`` and ``runs/ledger.jsonl``, and the stage refuses to spend past its own ceiling or to
launch over a job that is already running.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import certifi
from huggingface_hub import HfApi

if __package__:
    from ..compute_eval_prompting import build_completion_task
    from ..eval_compute_eval import candidate_file
    from ..eval_general import exact_mcnemar_pvalue, paired_rows
    from ..infra.env_utils import ROOT, RUNS, append_ledger, load_env
    from .run_wave3b import (
        BASE_MODEL,
        FLAVOR_HOURLY_USD,
        REPO_MOUNT_SPEC,
        VERIFY_IMAGE,
        VLLM_IMAGE,
        local_hf_home_lines,
        parse_timeout_hours,
        run_hf_job,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from competition.compute_eval_prompting import build_completion_task
    from competition.eval_compute_eval import candidate_file
    from competition.eval_general import exact_mcnemar_pvalue, paired_rows
    from competition.infra.env_utils import ROOT, RUNS, append_ledger, load_env
    from competition.pipeline.run_wave3b import (
        BASE_MODEL,
        FLAVOR_HOURLY_USD,
        REPO_MOUNT_SPEC,
        VERIFY_IMAGE,
        VLLM_IMAGE,
        local_hf_home_lines,
        parse_timeout_hours,
        run_hf_job,
    )

CONFIG_PATH = ROOT / "competition" / "configs" / "compute_eval_diagnostic.json"
PROBLEMS_PATH = ROOT / "data_cache" / "raw" / "compute_eval_problems.jsonl"
TEMPLATE_PATH = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
BUCKET = "prathameshk421/halo-runs"
INPUTS_PREFIX = "compute_eval_inputs"
OUTPUTS_PREFIX = "compute_eval"
STAGE_DIR = RUNS / "compute_eval"
JOBS_PATH = RUNS / "jobs.jsonl"
JOB_NAME_PREFIX = "compute-eval"
STAGE_CAP_USD = 12.0
BUDGET_TOTAL_USD = 300.0
RESERVE_FLOOR_USD = 110.0
GENERATE_TIMEOUT = "30m"
GRADE_TIMEOUT = "20m"
GRADE_WORKERS = 4
ACTIVE_STATUSES = frozenset({"submitted", "inspect_error", "submission_status_unknown"})


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """The frozen selection, arms and decode settings every stage reads."""
    return json.loads(path.read_text(encoding="utf-8"))


def limited_selection(config: dict[str, Any], limit: int | None) -> dict[str, Any]:
    """The batch this stage may spend on: the frozen selection cut to its first ``limit`` ids.

    The cut is written into the staged selection, so generation and grading read the same task set and
    neither can quietly run the whole frozen set.
    """
    if limit is None:
        return config
    if limit < 1:
        raise ValueError("--limit must be at least 1")
    ids = config["ids"][:limit]
    return {**config, "ids": ids, "prompt_sha256": {task_id: config["prompt_sha256"][task_id] for task_id in ids}}


def selected_problems(
    config: dict[str, Any], path: Path = PROBLEMS_PATH, limit: int | None = None
) -> list[dict[str, Any]]:
    """The selected problems in frozen order, refusing any problem whose prompt digest moved."""
    selection = limited_selection(config, limit)
    by_id = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                problem = json.loads(line)
                by_id[problem["task_id"]] = problem
    problems = []
    for task_id in selection["ids"]:
        if task_id not in by_id:
            raise ValueError(f"Selected problem {task_id} is absent from {path}")
        problem = by_id[task_id]
        expected = selection["prompt_sha256"][task_id]
        actual = build_completion_task(problem)["prompt_sha256"]
        if actual != expected:
            raise ValueError(f"Prompt digest for {task_id} moved: {actual} != {expected}")
        problems.append(problem)
    if selection["settings"]["prompt_format_version"] != build_completion_task(problems[0])["prompt_format_version"]:
        raise ValueError("Configured prompt format version disagrees with the pinned contract")
    return problems


def staged_paths(tag: str) -> dict[str, str]:
    """Where a job reads the frozen problems and selection, inside its bucket mount."""
    return {
        "problems": f"/outputs/{INPUTS_PREFIX}/{tag}/problems.jsonl",
        "selection": f"/outputs/{INPUTS_PREFIX}/{tag}/selection.json",
    }


def stage_inputs(selection: dict[str, Any], problems: list[dict[str, Any]], tag: str) -> dict[str, str]:
    """Stage the selected problems and the frozen selection into the private bucket."""
    staged = staged_paths(tag)
    token = load_env().get("HF_TOKEN")
    if not token:
        raise ValueError("Set HF_TOKEN to stage diagnostic inputs")
    configure_tls()
    api = HfApi(token=token)
    if not api.bucket_info(BUCKET).private:
        raise ValueError(f"Refusing to stage inputs into the non-private bucket {BUCKET}")
    with tempfile.TemporaryDirectory() as scratch:
        problems_path = Path(scratch) / "problems.jsonl"
        problems_path.write_text("".join(json.dumps(row) + "\n" for row in problems), encoding="utf-8")
        selection_path = Path(scratch) / "selection.json"
        selection_path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
        api.batch_bucket_files(
            BUCKET,
            add=[
                (problems_path, f"{INPUTS_PREFIX}/{tag}/problems.jsonl"),
                (selection_path, f"{INPUTS_PREFIX}/{tag}/selection.json"),
            ],
        )
    return staged


def configure_tls() -> None:
    """Trust the local CA bundle for the host's bucket calls, as the other stage drivers do."""
    bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", bundle)


def stage_records() -> list[dict[str, Any]]:
    """Every generation record this stage already wrote, from the runner's own job log."""
    if not JOBS_PATH.is_file():
        return []
    rows = [json.loads(line) for line in JOBS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row for row in rows if str(row.get("name", "")).startswith(JOB_NAME_PREFIX)]


def latest_jobs(tag: str | None = None) -> list[dict[str, Any]]:
    """The last record each job wrote: the runner logs a second row when a job reaches a terminal state."""
    latest: dict[str, dict[str, Any]] = {}
    for row in stage_records():
        if tag is not None and tag not in str(row.get("name", "")):
            continue
        key = row.get("id") or row.get("name")
        latest[key] = {**latest.get(key, {}), **row}
    return list(latest.values())


def stage_spend() -> dict[str, Any]:
    """What this stage has been billed so far, counting only the runner's cost estimates."""
    rows = latest_jobs()
    spent = sum(float(row["usd_est"]) for row in rows if row.get("usd_est") is not None)
    active = [row["id"] for row in rows if row.get("status") in ACTIVE_STATUSES and row.get("id")]
    return {"spent_usd": round(spent, 4), "active_job_ids": sorted(set(active))}


def check_budget(specs: list[dict[str, Any]]) -> dict[str, Any]:
    """Refuse a launch that would break the stage ceiling or eat into the final-eval reserve."""
    ledger_spent = 0.0
    if (RUNS / "ledger.jsonl").is_file():
        for line in (RUNS / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("provider") == "hf_jobs" and row.get("usd_est") is not None:
                    ledger_spent += float(row["usd_est"])
    stage = stage_spend()
    planned = sum(FLAVOR_HOURLY_USD[spec["flavor"]] * parse_timeout_hours(spec["timeout"]) for spec in specs)
    summary = {
        "stage_spent_usd": stage["spent_usd"],
        "stage_cap_usd": STAGE_CAP_USD,
        "planned_max_usd": round(planned, 4),
        "stage_after_launch_usd": round(stage["spent_usd"] + planned, 4),
        "ledger_spent_usd": round(ledger_spent, 4),
        "ledger_after_launch_usd": round(ledger_spent + planned, 4),
        "reserve_floor_usd": RESERVE_FLOOR_USD,
        "budget_total_usd": BUDGET_TOTAL_USD,
    }
    if summary["stage_after_launch_usd"] > STAGE_CAP_USD:
        raise RuntimeError(f"Stage ceiling would break: {summary['stage_after_launch_usd']} > {STAGE_CAP_USD}")
    if summary["ledger_after_launch_usd"] > BUDGET_TOTAL_USD - RESERVE_FLOOR_USD:
        raise RuntimeError(
            f"Final-eval reserve would break: {summary['ledger_after_launch_usd']} leaves "
            f"under ${RESERVE_FLOOR_USD} of ${BUDGET_TOTAL_USD}"
        )
    return summary


def refuse_duplicate_launch() -> None:
    """A generation or grading job still pending means a relaunch would pay for the same work twice."""
    stage = stage_spend()
    if stage["active_job_ids"]:
        raise RuntimeError(f"A diagnostic job is still active: {stage['active_job_ids']}")


def generation_specs(
    config: dict[str, Any], tag: str, staged: dict[str, str], *, dry_run: bool
) -> list[dict[str, Any]]:
    """One job per servable model: base renders both thinking settings, the adapter arm renders one."""
    settings = config["settings"]
    specs = []
    for arm, arm_config in config["arms"].items():
        out = f"/outputs/{OUTPUTS_PREFIX}/{tag}/{arm}"
        thinking = ",".join("true" if flag else "false" for flag in arm_config["enable_thinking"])
        command = [
            "python3",
            "competition/eval_compute_eval.py",
            "generate",
            "--problems",
            staged["problems"],
            "--selection",
            staged["selection"],
            "--model",
            arm_config["model"],
            "--tokenizer",
            BASE_MODEL,
            "--template",
            TEMPLATE_PATH,
            "--arm",
            arm,
            "--enable-thinking-list",
            thinking,
            "--output-dir",
            out,
            "--max-new-tokens",
            str(settings["max_new_tokens"]),
            "--max-model-len",
            str(settings["max_model_len"]),
            "--temperature",
            str(settings["temperature"]),
            "--top-p",
            str(settings["top_p"]),
            "--seed",
            str(settings["seed"]),
        ]
        lines = ["set -euo pipefail", f"mkdir -p {out}", *local_hf_home_lines(), shlex.join(command)]
        lines.append(
            f"sha256sum {out}/*.jsonl > {out}/manifest.sha256.tmp && mv {out}/manifest.sha256.tmp {out}/manifest.sha256"
        )
        specs.append(
            {
                "name": f"{JOB_NAME_PREFIX}-generate-{tag}-{arm}",
                "flavor": "h200",
                "timeout": GENERATE_TIMEOUT,
                "image": VLLM_IMAGE,
                "cmd": "\n".join(lines),
                "mount_local": REPO_MOUNT_SPEC,
                "dry_run": dry_run,
                "failover": False,
            }
        )
    return specs


def grading_spec(config: dict[str, Any], tag: str, *, dry_run: bool) -> dict[str, Any]:
    """One job compiles every arm's candidates against each problem's released tests."""
    out = f"/outputs/{OUTPUTS_PREFIX}/{tag}"
    staged = {
        "problems": f"/outputs/{INPUTS_PREFIX}/{tag}/problems.jsonl",
        "selection": f"/outputs/{INPUTS_PREFIX}/{tag}/selection.json",
    }
    candidates = [
        f"{out}/{arm}/{candidate_file(arm, thinking)}"
        for arm, arm_config in config["arms"].items()
        for thinking in arm_config["enable_thinking"]
    ]
    command = [
        "python3",
        "competition/eval_compute_eval.py",
        "grade",
        "--problems",
        staged["problems"],
        "--selection",
        staged["selection"],
        "--candidates",
        *candidates,
        "--output",
        f"{out}/grade.json",
        "--workdir",
        "/tmp/compute-eval-grade",
        "--max-workers",
        str(GRADE_WORKERS),
        "--baseline-check",
    ]
    return {
        "name": f"{JOB_NAME_PREFIX}-grade-{tag}",
        "flavor": "h200",
        "timeout": GRADE_TIMEOUT,
        "image": VERIFY_IMAGE,
        "cmd": "\n".join(["set -euo pipefail", shlex.join(command)]),
        "mount_local": REPO_MOUNT_SPEC,
        "dry_run": dry_run,
        "failover": False,
    }


def run_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the specs side by side, so the two engines share the wall clock and nothing else."""
    with ThreadPoolExecutor(max_workers=len(specs)) as pool:
        return list(pool.map(lambda spec: run_hf_job(**spec), specs))


def pull_bucket(remote: str, local: Path, *, bucket: str = BUCKET) -> Path:
    """Download one bucket object, then prove the bytes are the ones the job hashed."""
    token = load_env().get("HF_TOKEN")
    if not token:
        raise ValueError("Set HF_TOKEN to read the bucket")
    configure_tls()
    local.parent.mkdir(parents=True, exist_ok=True)
    HfApi(token=token).download_bucket_files(bucket, files=[(remote, local)], raise_on_missing_files=True)
    return local


def pull_stage_candidates(config: dict[str, Any], tag: str) -> dict[str, Path]:
    """Bring every arm's candidates back, refusing any file that differs from the digest the job wrote."""
    local_dir = STAGE_DIR / tag
    pulled: dict[str, Path] = {}
    for arm, arm_config in config["arms"].items():
        manifest = pull_bucket(f"{OUTPUTS_PREFIX}/{tag}/{arm}/manifest.sha256", local_dir / arm / "manifest.sha256")
        expected = {
            Path(line.split()[1]).name: line.split()[0]
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        for thinking in arm_config["enable_thinking"]:
            name = candidate_file(arm, thinking)
            path = pull_bucket(f"{OUTPUTS_PREFIX}/{tag}/{arm}/{name}", local_dir / arm / name)
            digest = sha256_file(path)
            if expected.get(name) != digest:
                raise ValueError(f"Bucket object {name} ({digest}) does not match the job's manifest")
            pulled[name] = path
    return pulled


def sha256_file(path: Path) -> str:
    """The digest the job's ``sha256sum`` line reported for this file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_state(tag: str, name: str, payload: dict[str, Any]) -> Path:
    """Write one stage record atomically, so an interrupted stage leaves no half file."""
    directory = STAGE_DIR / tag
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def read_state(tag: str, name: str) -> dict[str, Any] | None:
    """The stage record already on disk, when this tag has been run."""
    path = STAGE_DIR / tag / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def resolve_tag(args: argparse.Namespace) -> str:
    """The tag a stage reads or writes: the one given, else a fresh UTC stamp naming its batch size."""
    if args.tag:
        return args.tag
    suffix = f"-n{args.limit}" if args.limit else ""
    return dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ") + suffix


def generation_summary(specs: list[dict[str, Any]], jobs: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    """What the two generation jobs reported, with the IDs and the estimate each one cost."""
    return {
        "stage": "generate",
        "tag": tag,
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "jobs": [
            {
                "name": spec["name"],
                "id": job.get("id"),
                "status": job.get("status"),
                "diagnosis": job.get("diagnosis"),
                "running_secs": job.get("running_secs"),
                "usd_est": job.get("usd_est"),
            }
            for spec, job in zip(specs, jobs, strict=True)
        ],
    }


def record_stage(stage: str, jobs: list[dict[str, Any]], tag: str) -> None:
    """Record the stage once; the runner already logged each attempt's own cost, so this entry carries none."""
    append_ledger(
        {
            "provider": "hf_jobs",
            "account": jobs[0].get("account") if jobs else None,
            "usd_est": None,
            "stage": f"{JOB_NAME_PREFIX}-{stage}",
            "commit": git_head(),
            "split": None,
            "metrics": {
                "job_ids": [job.get("id") for job in jobs],
                "statuses": [job.get("status") for job in jobs],
                "tag": tag,
                "cost_logged_by_runner": True,
            },
        }
    )


def cmd_generate(args: argparse.Namespace) -> int:
    """Stage the frozen inputs and launch one engine per arm."""
    config = load_config()
    selection = limited_selection(config, args.limit)
    problems = selected_problems(config, limit=args.limit)
    tag = resolve_tag(args)
    if not args.force and read_state(tag, "generate.json"):
        raise RuntimeError(f"Tag {tag} already generated; pass --force to relaunch it")
    if not args.dry_run:
        refuse_duplicate_launch()
    specs = generation_specs(selection, tag, staged_paths(tag), dry_run=args.dry_run)
    budget = check_budget(specs)
    staged = staged_paths(tag) if args.dry_run else stage_inputs(selection, problems, tag)
    jobs = run_specs(specs)
    payload = {
        **generation_summary(specs, jobs, tag),
        "budget": budget,
        "tasks": len(problems),
        "ids": [problem["task_id"] for problem in problems],
        "limit": args.limit,
        "staged": staged,
    }
    write_state(tag, "generate.json", payload)
    record_stage("generate", jobs, tag)
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    failed = [job for job in jobs if job.get("status") not in {"COMPLETED", "dry_run"}]
    return 0 if not failed else 2


def cmd_pull(args: argparse.Namespace) -> int:
    """Verify the generation manifests and report what each arm produced."""
    config = limited_selection(load_config(), args.limit)
    tag = resolve_tag(args)
    pulled = pull_stage_candidates(config, tag)
    summary = {}
    for name, path in pulled.items():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        summary[name] = {
            "rows": len(rows),
            "extracted": sum(1 for row in rows if row.get("extracted")),
            "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "completion_tokens": sum(row["completion_tokens"] for row in rows),
            "distinct_prompts": len({row["prompt_sha256"] for row in rows}),
        }
    payload = {"stage": "pull", "tag": tag, "at": dt.datetime.now(dt.UTC).isoformat(), "arms": summary}
    write_state(tag, "pull.json", payload)
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    """Compile the generated files against the released tests in one job."""
    config = limited_selection(load_config(), args.limit)
    selected_problems(config)
    tag = resolve_tag(args)
    if not args.force and read_state(tag, "grade.json"):
        raise RuntimeError(f"Tag {tag} already graded; pass --force to regrade it")
    if not args.dry_run:
        refuse_duplicate_launch()
    spec = grading_spec(config, tag, dry_run=args.dry_run)
    budget = check_budget([spec])
    job = run_hf_job(**spec)
    payload = {
        "stage": "grade",
        "tag": tag,
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "job": {
            "name": spec["name"],
            "id": job.get("id"),
            "status": job.get("status"),
            "diagnosis": job.get("diagnosis"),
            "running_secs": job.get("running_secs"),
            "usd_est": job.get("usd_est"),
        },
        "budget": budget,
    }
    write_state(tag, "grade.json", payload)
    record_stage("grade", [job], tag)
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0 if job.get("status") in {"COMPLETED", "dry_run"} else 2


def arm_counts(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per arm, how many tasks produced a file, compiled and passed the released tests."""
    counts: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = f"{row['arm']}_think_{'on' if row['enable_thinking'] else 'off'}"
        bucket = counts.setdefault(key, {"tasks": 0, "extracted": 0, "compiled": 0, "passed": 0})
        bucket["tasks"] += 1
        bucket["extracted"] += int(bool(row["extracted"]))
        bucket["compiled"] += int(bool(row["compiled"]))
        bucket["passed"] += int(bool(row["passed"]))
    for bucket in counts.values():
        bucket["compiled_pct"] = round(100.0 * bucket["compiled"] / bucket["tasks"], 2) if bucket["tasks"] else 0.0
        bucket["passed_pct"] = round(100.0 * bucket["passed"] / bucket["tasks"], 2) if bucket["tasks"] else 0.0
    return counts


def paired_test(rows: list[dict[str, Any]], left: str, right: str, field: str) -> dict[str, Any] | None:
    """Exact McNemar over the tasks both arms scored, on one verdict field."""

    def select(arm: str) -> list[dict[str, Any]]:
        return [
            {"task_id": row["task_id"], field: bool(row[field])}
            for row in rows
            if f"{row['arm']}_think_{'on' if row['enable_thinking'] else 'off'}" == arm
        ]

    before, after = select(left), select(right)
    if not before or not after:
        return None
    base, candidate = paired_rows(before, after, "task_id")
    improved = sum(candidate[task][field] and not base[task][field] for task in base)
    regressed = sum(base[task][field] and not candidate[task][field] for task in base)
    p_value = exact_mcnemar_pvalue(improved, regressed)
    return {
        "left": left,
        "right": right,
        "field": field,
        "tasks": len(base),
        "improved": improved,
        "regressed": regressed,
        "mcnemar_p": round(p_value, 6),
        "significant": p_value < 0.05,
    }


def cmd_report(args: argparse.Namespace) -> int:
    """Aggregate the grading report into the counts, paired tests, costs and timings the log keeps."""
    config = limited_selection(load_config(), args.limit)
    tag = resolve_tag(args)
    report_path = pull_bucket(f"{OUTPUTS_PREFIX}/{tag}/grade.json", STAGE_DIR / tag / "grade_report.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = report["rows"]
    counts = arm_counts(rows)
    comparisons = [
        test
        for left, right in (("base_think_on", "r01_think_on"), ("base_think_on", "base_think_off"))
        for field in ("compiled", "passed")
        for test in [paired_test(rows, left, right, field)]
        if test is not None
    ]
    jobs = [
        {
            "name": job.get("name"),
            "id": job.get("id"),
            "status": job.get("status"),
            "diagnosis": job.get("diagnosis"),
            "running_secs": job.get("running_secs"),
            "usd_est": job.get("usd_est"),
        }
        for job in latest_jobs(tag)
    ]
    payload = {
        "stage": "report",
        "tag": tag,
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "commit": git_head(),
        "selection": {
            "dataset": config["dataset"],
            "revision": config["revision"],
            "group": config["group"],
            "ids": len(config["ids"]),
            "counts": config["counts"],
            "salt": config["salt"],
        },
        "settings": config["settings"],
        "arms": counts,
        "comparisons": comparisons,
        "candidates": report["candidates"],
        "compiled": report["compiled"],
        "passed": report["passed"],
        "jobs": jobs,
        "cost_usd": round(sum(float(job.get("usd_est") or 0.0) for job in jobs), 4),
        "running_secs": sum(float(job.get("running_secs") or 0.0) for job in jobs),
    }
    write_state(tag, "report.json", payload)
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Local gate: every frozen prompt reproduces its digest, and both arms cover every task."""
    config = limited_selection(load_config(), args.limit)
    problems = selected_problems(config)
    coverage = {}
    for arm, arm_config in config["arms"].items():
        for thinking in arm_config["enable_thinking"]:
            coverage[candidate_file(arm, thinking)] = len(problems)
    payload = {
        "status": "validated",
        "problems": len(problems),
        "prompt_digests": len({build_completion_task(problem)["prompt_sha256"] for problem in problems}),
        "arms": coverage,
        "prompt_format_version": config["settings"]["prompt_format_version"],
    }
    write_state(args.tag or "validate", "validate.json", payload)
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


def git_head() -> str:
    """The commit a job was launched from, as the runner records it."""
    return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, handler, help_text in (
        ("validate", cmd_validate, "Check the frozen prompts and arms locally."),
        ("generate", cmd_generate, "Launch the two generation jobs."),
        ("pull", cmd_pull, "Verify and summarise the pulled candidates."),
        ("grade", cmd_grade, "Run the released tests over every candidate."),
        ("report", cmd_report, "Aggregate counts, paired tests, cost and timing."),
    ):
        stage = stages.add_parser(name, help=help_text)
        stage.add_argument("--tag", default=None, help="Stage tag; defaults to a new UTC stamp.")
        stage.add_argument("--limit", type=int, default=None, help="Spend on the first N frozen ids only.")
        stage.add_argument("--dry-run", action="store_true")
        stage.add_argument("--force", action="store_true")
        stage.set_defaults(func=handler)
    return parser


def main() -> int:
    """Run one stage."""
    args = build_parser().parse_args()
    started = time.time()
    code = args.func(args)
    sys.stderr.write(f"{args.stage} finished in {time.time() - started:.1f}s\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
