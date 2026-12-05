"""Resumable Wave 4 driver: R02-smpo training, White Circle calibration and the eval gate.

Five subcommands, each independently resumable and each supporting ``--dry-run``:

``wc-calibrate``
    Register the single White Circle checklist policy (only when the policy IDs file is
    missing), run the calibration fixtures, assert clean score >= 0.8 and false-positive
    rate <= 0.15, and persist ``runs/wave4/wc_calibration_gate.json``.

``harvest-and-pair``
    Combine sampled R01-sft rollouts with the CUDA-L1 seed pairs, retime every candidate
    independently under TF32 on 1x H200 (``batch_verify_h200.py`` via an HF Job), score the
    verified candidates with White Circle joining strictly by ``candidate_id``, build the
    Halo SMPO pair set with ~15% general anchors, and upload ``data_cache/smpo/train.jsonl``
    to the private dataset ``dear-basketball/ft-gemma-cuda-smpo``.

``merge-r01``
    Launch a cheap HF Job folding the R01-sft LoRA adapter into merged weights at
    ``/outputs/r01-sft-merged`` so R02-smpo starts from a clean base.

``train-smpo``
    Launch ``halo launch smpo`` on 2x H200 against the merged R01 weights and explicitly
    upload ``/outputs/r02-smpo`` to the private repo ``dear-basketball/gemma4-26b-cuda-lora-r02``.

``eval-gate``
    Cold-load ``eval_kernels.py`` on the dev split and ``eval_general.py`` on the 4-domain
    sentinels for R02-smpo vs R01-sft vs Base, require a paired kernel jump with at most a
    3pp general drop per domain, and on a general dip print the exact weight-delta merge
    commands (``merge_models.py --method linear``) for lambda in {0.25, 0.5, 0.75}.

Every remote job goes through ``competition/infra/hf_job_runner.py`` and is refused unless
the pre-job verification gate passes locally first (``py_compile`` + ``ruff check`` + a
runner ``--dry-run``) and the HF Jobs ledger leaves >= $110 reserved for the final 3-seed
evaluation.

Usage::

    python3 -m competition.pipeline.run_wave4 wc-calibrate --dry-run
    python3 -m competition.pipeline.run_wave4 harvest-and-pair --rollouts runs/wave4/r01_rollouts.jsonl
    python3 -m competition.pipeline.run_wave4 merge-r01
    python3 -m competition.pipeline.run_wave4 train-smpo
    python3 -m competition.pipeline.run_wave4 eval-gate
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from competition.infra.env_utils import load_env  # noqa: E402
from competition.pipeline.run_wave3a import (  # noqa: E402
    REPO_MOUNT_DST,
    launch_hf_job,
    pull_from_bucket,
    run_pre_hf_job_gate,
    stage_to_bucket,
)
from competition.pipeline.run_wave3b import SENTINEL_DOMAINS, split_sentinels  # noqa: E402
from competition.prompts import extract_python_code_block  # noqa: E402

RUNS_DIR = ROOT / "runs"
WAVE4_DIR = RUNS_DIR / "wave4"

JOB_RUNNER = ROOT / "competition" / "infra" / "hf_job_runner.py"
WHITECIRCLE = ROOT / "competition" / "scripts" / "whitecircle_setup.py"
BATCH_VERIFY = ROOT / "competition" / "scripts" / "batch_verify_h200.py"
PAIR_BUILDER = ROOT / "competition" / "scripts" / "smpo_pair_builder.py"
EVAL_KERNELS = ROOT / "competition" / "eval_kernels.py"
EVAL_GENERAL = ROOT / "competition" / "eval_general.py"
MERGE_PEFT = ROOT / "scripts" / "after_training" / "merge_peft_adapters.py"
MERGE_MODELS = ROOT / "scripts" / "after_training" / "merge_models.py"
SMPO_CONFIG = ROOT / "competition" / "configs" / "r02_smpo_gemma4_lora.yaml"

POLICY_IDS_PATH = RUNS_DIR / "whitecircle_policy_ids.json"
CALIBRATION_PATH = RUNS_DIR / "whitecircle_calibration.json"
WC_GATE_PATH = WAVE4_DIR / "wc_calibration_gate.json"

LEDGER_PATH = RUNS_DIR / "ledger.jsonl"
BUCKET_URI = "hf://buckets/prathameshk421/halo-runs"
SMPO_DATASET = "dear-basketball/ft-gemma-cuda-smpo"
R01_ADAPTER_REPO = "dear-basketball/gemma4-26b-cuda-lora-r01"
R02_REPO = "dear-basketball/gemma4-26b-cuda-lora-r02"
R01_MERGED_DIR = "/outputs/r01-sft-merged"
R02_OUTPUT_DIR = "/outputs/r02-smpo"
BASE_MODEL = "google/gemma-4-26B-A4B-it"

SEED_PAIRS_PATH = ROOT / "data_cache" / "smpo_seed_pairs.jsonl"
ANCHORS_PATH = ROOT / "data_cache" / "general_anchors" / "anchors_4domains.jsonl"
SMPO_TRAIN_PATH = ROOT / "data_cache" / "smpo" / "train.jsonl"
DEV_PROBLEMS_PATH = ROOT / "data_cache" / "op_graphs" / "dev.jsonl"
SENTINELS_PATH = ROOT / "data_cache" / "general_sentinels" / "sentinels_4domains.jsonl"

HF_JOBS_CEILING_USD = 300.0
FINAL_EVAL_RESERVE_USD = 110.0
FLAVOR_USD_PER_HOUR = {"h200": 5.0, "h200x2": 10.0, "h200x4": 20.0, "cpu-performance": 0.1}
CLEAN_MIN_SCORE = 0.8
FALSE_POSITIVE_MAX = 0.15
GENERAL_DROP_MAX_PP = 3.0
MERGE_LAMBDAS = (0.25, 0.5, 0.75)

logger = logging.getLogger("pipeline.wave4")


# ---------------------------------------------------------------------------
# process / budget helpers


def _run(cmd: list[str], *, dry_run: bool, check: bool = True) -> subprocess.CompletedProcess | None:
    """Run a local command, or only log it under ``--dry-run``."""
    printable = " ".join(shlex.quote(part) for part in cmd)
    if dry_run:
        logger.info("[dry-run] %s", printable)
        return None
    logger.info("$ %s", printable)
    proc = subprocess.run(cmd, cwd=ROOT, env=load_env(), capture_output=True, text=True, check=False)
    if proc.stdout.strip():
        for line in proc.stdout.strip().splitlines():
            logger.info("| %s", line)
    if proc.stderr.strip():
        for line in proc.stderr.strip().splitlines():
            logger.warning("| %s", line)
    if check and proc.returncode != 0:
        raise SystemExit(f"Command failed (exit {proc.returncode}): {printable}")
    return proc


def _timeout_hours(timeout: str) -> float:
    """Convert an HF Jobs timeout like ``"8h"`` to hours."""
    value = timeout.strip().lower()
    if value.endswith("h"):
        return float(value[:-1])
    if value.endswith("m"):
        return float(value[:-1]) / 60.0
    return float(value.removesuffix("s")) / 3600.0


def _hf_jobs_spend_usd() -> float:
    """Sum recorded HF Jobs spend from the run ledger."""
    if not LEDGER_PATH.exists():
        return 0.0
    spend = 0.0
    with LEDGER_PATH.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("provider") == "hf_jobs" and record.get("usd_est") is not None:
                spend += float(record["usd_est"])
    return spend


def _assert_budget(*, flavor: str, timeout: str, dry_run: bool, label: str) -> None:
    """Refuse any job that would breach the $110 final-eval reserve."""
    rate = FLAVOR_USD_PER_HOUR.get(flavor, 5.0)
    estimate = rate * _timeout_hours(timeout)
    spend = _hf_jobs_spend_usd()
    available = HF_JOBS_CEILING_USD - FINAL_EVAL_RESERVE_USD - spend
    logger.info(
        "Budget [%s]: ledger spend $%.2f, ceiling $%.2f, reserve $%.2f, headroom $%.2f, estimate $%.2f",
        label,
        spend,
        HF_JOBS_CEILING_USD,
        FINAL_EVAL_RESERVE_USD,
        available,
        estimate,
    )
    if estimate > available:
        raise SystemExit(
            f"Budget guard: '{label}' would cost ~${estimate:.2f} but only ${available:.2f} remains "
            f"while keeping the ${FINAL_EVAL_RESERVE_USD:.2f} final-eval reserve"
        )
    if dry_run:
        logger.info("[dry-run] budget guard passed for %s", label)


def _verification_gate(files: list[Path]) -> None:
    """Enforce the pre-HF-Job gate: py_compile + ruff on every mounted script."""
    for path in files:
        if not path.exists():
            raise SystemExit(f"Verification gate: required file missing: {path}")
    scripts = [str(p) for p in files if p.suffix == ".py"]
    _run(["ruff", "check", *scripts], dry_run=False)
    _run([sys.executable, "-m", "py_compile", *scripts], dry_run=False)


def _launch_job(*, name: str, flavor: str, timeout: str, cmd: str, dry_run: bool) -> dict[str, Any]:
    """Keep dependent jobs on the primary bucket holding their inputs and checkpoints.

    ``launch_hf_job`` also clamps its ceiling to run_wave3a's ``$180`` overnight cap, which is
    unrelated to this driver's ``$300`` total / ``$110`` final-eval reserve: a timeout worst case
    that still leaves the reserve intact (up to ``$190`` of spend) would be refused by that cap.
    The guard below is the policy that applies here, so the shared pre-HF-Job gate is run
    explicitly and the runner is invoked with ``run_gate=False``.
    """
    _assert_budget(flavor=flavor, timeout=timeout, dry_run=dry_run, label=name)
    preamble = (
        f"set -eu\n"
        f"cd {REPO_MOUNT_DST}\n"
        f"export PYTHONPATH={REPO_MOUNT_DST}\n"
        f"export HF_HOME=/outputs/hf\n"
        f"export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n"
    )
    full_cmd = preamble + cmd
    gate = run_pre_hf_job_gate(name=name, flavor=flavor, timeout=timeout, cmd=full_cmd, failover=False)
    if dry_run:
        logger.info("[dry-run] validated HF Job %s; not launching remote container", name)
        return gate
    _run([sys.executable, "-m", "pytest", "tests/cpu/competition"], dry_run=False)
    result, _ = launch_hf_job(
        name=name,
        flavor=flavor,
        timeout=timeout,
        dry_run=False,
        failover=False,
        run_gate=False,
        cmd=full_cmd,
    )
    return result


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        if not path.exists():
            raise SystemExit(f"Input JSONL missing: {path}")
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _skip_if_present(path: Path, *, force: bool, label: str) -> bool:
    """Resumability hook: report an already-produced artifact unless --force."""
    if path.exists() and not force:
        logger.info("Resuming: %s already exists at %s", label, path)
        return True
    return False


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# subcommands


def cmd_wc_calibrate(args: argparse.Namespace) -> int:
    """Run the White Circle registration + calibration gate."""
    if not POLICY_IDS_PATH.exists():
        logger.info("Policy IDs file missing; registering checklist policies")
        _run(
            [
                sys.executable,
                str(WHITECIRCLE),
                "register",
                "--policies",
                str(ROOT / "competition" / "configs" / "whitecircle_cuda_checklist.json"),
            ],
            dry_run=args.dry_run,
        )
    else:
        logger.info("Policy IDs file present (%s); skipping register", POLICY_IDS_PATH)
    _run(
        [
            sys.executable,
            str(WHITECIRCLE),
            "calibrate",
            "--strict",
            "--clean-min-score",
            str(CLEAN_MIN_SCORE),
            "--max-workers",
            str(args.max_workers),
            "--output",
            str(args.output or CALIBRATION_PATH),
        ],
        dry_run=args.dry_run,
    )
    if args.dry_run:
        logger.info("[dry-run] calibration assertions skipped")
        return 0
    report = _read_json(Path(args.output or CALIBRATION_PATH))
    clean_score = report.get("clean_min_observed_score")
    fpr = report.get("false_positive_rate")
    passed = (
        clean_score is not None and clean_score >= CLEAN_MIN_SCORE and fpr is not None and fpr <= FALSE_POSITIVE_MAX
    )
    _write_json(
        WC_GATE_PATH,
        {
            "clean_min_observed_score": clean_score,
            "false_positive_rate": fpr,
            "thresholds": {"clean_min_score": CLEAN_MIN_SCORE, "false_positive_max": FALSE_POSITIVE_MAX},
            "passed": passed,
            "source_report": str(args.output or CALIBRATION_PATH),
        },
    )
    if not passed:
        raise SystemExit(
            f"White Circle calibration gate FAILED: clean score {clean_score} (need >= {CLEAN_MIN_SCORE}), "
            f"false-positive rate {fpr} (need <= {FALSE_POSITIVE_MAX})"
        )
    logger.info("White Circle calibration gate PASSED -> %s", WC_GATE_PATH)
    return 0


def _harvest_candidates(rollouts: list[Path], seed_pairs: Path) -> list[dict[str, Any]]:
    """Expand seed pairs and keep the exact prompt and program alongside each timing input."""
    raw = _read_jsonl_rows(rollouts)
    for pair in _read_jsonl_rows([seed_pairs]):
        for arm in ("chosen", "rejected"):
            messages = pair[arm]
            if len(messages) != 1 or messages[0]["role"] != "assistant":
                raise ValueError(f"Expected one assistant completion in {arm}")
            cid = (
                pair["candidate_id"]
                if arm == "chosen"
                else pair.get("rejected_candidate_id", pair["candidate_id"] + ":rejected")
            )
            code = messages[0]["content"]
            raw.append(
                pair
                | {
                    "candidate_id": cid,
                    "candidate_code": extract_python_code_block(code).strip() if code.startswith("```") else code,
                }
            )

    by_id = {}
    references = {}
    for row in raw:
        cid = row["candidate_id"]
        tid = row["task_id"]
        ref = row.get("reference_code") or row.get("ref_code")
        task = {}
        if not ref:
            if not references:
                references = {r["task_id"]: r for r in _read_jsonl_rows([ROOT / "data_cache/op_graphs/train.jsonl"])}
            task = references[tid]
            ref = task["reference_code"]
        candidate = {
            "candidate_id": cid,
            "task_id": tid,
            "reference_code": ref,
            "candidate_code": row.get("candidate_code") or row.get("code"),
            "prompt": row["prompt"],
            "dialect": row.get("dialect", "cuda"),
            "hidden_test_spec": row.get("hidden_test_spec") or task.get("hidden_test_spec"),
            "seed": row.get("seed", 0),
        }
        if not all((cid, ref, candidate["candidate_code"], candidate["prompt"])):
            raise ValueError(f"Incomplete harvest candidate {cid!r}")
        if cid in by_id and by_id[cid] != candidate:
            raise ValueError(f"Conflicting harvest rows for {cid!r}")
        by_id[cid] = candidate
    if not by_id:
        raise ValueError("No candidates to retime")
    return list(by_id.values())


def cmd_harvest_and_pair(args: argparse.Namespace) -> int:
    """Rettime harvested rollouts on H200, score them, build and upload SMPO pairs."""
    staging = WAVE4_DIR / "harvest_input"
    staged_candidates = staging / "candidates.jsonl"
    staged_remote = "wave4/candidates.jsonl"
    verified_remote = "wave4/verified_candidates.jsonl"
    verified_local = WAVE4_DIR / "verified_candidates.jsonl"
    scored_local = WAVE4_DIR / "wc_scored_candidates.jsonl"

    if not _skip_if_present(verified_local, force=args.force, label="verified candidates"):
        rows = _harvest_candidates([Path(p) for p in args.rollouts], Path(args.seed_pairs))
        if args.dry_run:
            logger.info("[dry-run] would stage %d candidate rows to %s", len(rows), staged_remote)
        else:
            staged_candidates.parent.mkdir(parents=True, exist_ok=True)
            with staged_candidates.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
            stage_to_bucket(staged_candidates, staged_remote, dry_run=False, failover=False)
        verify_cmd = (
            f"python3 {BATCH_VERIFY.relative_to(ROOT)} --input /outputs/wave4/candidates.jsonl "
            f"--output /outputs/{verified_remote} --mode final_4dist --timing-mode hardened --resume"
            " --precompile-workers 8 --precompile-batch-size 32"
        )
        _launch_job(
            name="wave4-batch-verify-h200",
            flavor="h200",
            timeout=args.verify_timeout,
            cmd=verify_cmd,
            dry_run=args.dry_run,
        )
        if not args.dry_run:
            metrics_path = WAVE4_DIR / "retimed.jsonl"
            pull_from_bucket(verified_remote, metrics_path, dry_run=False)
            verdicts = {r["candidate_id"]: r for r in _read_jsonl_rows([metrics_path])}
            if verdicts.keys() != {row["candidate_id"] for row in rows}:
                raise ValueError("Retimed candidate IDs differ from the harvest input")
            pending = verified_local.with_suffix(".tmp")
            with pending.open("w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row | verdicts[row["candidate_id"]]) + "\n")
            pending.replace(verified_local)

    if not _skip_if_present(scored_local, force=args.force, label="White Circle scored candidates"):
        _run(
            [
                sys.executable,
                str(WHITECIRCLE),
                "score-candidates",
                "--input",
                str(verified_local),
                "--output",
                str(scored_local),
                "--clean-min-score",
                str(CLEAN_MIN_SCORE),
                "--max-workers",
                str(args.max_workers),
                *([] if args.force else ["--resume"]),
            ],
            dry_run=args.dry_run,
        )

    if not _skip_if_present(SMPO_TRAIN_PATH, force=args.force, label="SMPO pair set"):
        pair_cmd = [
            sys.executable,
            str(PAIR_BUILDER),
            "--candidates",
            str(scored_local),
            "--general-ratio",
            str(args.general_ratio),
            "--output",
            str(SMPO_TRAIN_PATH),
        ]
        anchors = Path(args.anchors) if args.anchors else ANCHORS_PATH
        if anchors.exists():
            pair_cmd += ["--anchors", str(anchors)]
        else:
            logger.warning("Anchor file %s missing; building pairs without general anchors", anchors)
        _run(pair_cmd, dry_run=args.dry_run)

    _run(
        ["hf", "upload", SMPO_DATASET, str(SMPO_TRAIN_PATH), "train.jsonl", "--repo-type", "dataset", "--private"],
        dry_run=args.dry_run,
    )
    logger.info("SMPO pair set uploaded to private dataset %s", SMPO_DATASET)
    return 0


def cmd_merge_r01(args: argparse.Namespace) -> int:
    """Merge the R01-sft LoRA adapter into clean weights on a cheap flavor."""
    merged_marker = f"{BUCKET_URI}/r01-sft-merged"
    if not args.force:
        logger.info("Merging R01 adapter %s -> %s (bucket path %s)", R01_ADAPTER_REPO, R01_MERGED_DIR, merged_marker)
    cmd = (
        f"hf download {R01_ADAPTER_REPO} --local-dir /tmp/r01-adapter && "
        f"python3 {MERGE_PEFT.relative_to(ROOT)} --adapter_dir /tmp/r01-adapter "
        f"--output_dir {R01_MERGED_DIR} --streaming"
    )
    _verification_gate([MERGE_PEFT, JOB_RUNNER])
    _launch_job(name="wave4-merge-r01", flavor=args.flavor, timeout=args.timeout, cmd=cmd, dry_run=args.dry_run)
    return 0


def cmd_train_smpo(args: argparse.Namespace) -> int:
    """Launch R02-smpo training on h200x2 and upload the adapter afterwards."""
    upload = f"hf upload {R02_REPO} {R02_OUTPUT_DIR} . --private"
    cmd = (
        f"halo launch smpo {SMPO_CONFIG.relative_to(ROOT)} --root {REPO_MOUNT_DST} --nproc 2 "
        f"-- --model_name_or_path={R01_MERGED_DIR} && {upload}"
    )
    _verification_gate([SMPO_CONFIG, JOB_RUNNER])
    if not WC_GATE_PATH.exists() or _read_json(WC_GATE_PATH).get("passed") is not True:
        if args.dry_run:
            logger.warning("[dry-run] %s missing; a real run would refuse until wc-calibrate passes", WC_GATE_PATH)
        else:
            raise SystemExit("wc-calibrate has not passed yet; run it before training R02-smpo")
    _launch_job(name="wave4-train-smpo-h200x2", flavor="h200x2", timeout=args.timeout, cmd=cmd, dry_run=args.dry_run)
    return 0


def cmd_eval_gate(args: argparse.Namespace) -> int:
    """Run the cold-load dev-kernel + general-sentinel gate across R02 vs R01 vs Base."""
    dev_remote = "wave4/dev.jsonl"
    remote_dir = f"wave4/{args.sentinel_split}"
    local_dir = WAVE4_DIR / args.sentinel_split
    sentinels_remote = f"wave4/sentinels_{args.sentinel_split}.jsonl"
    if not args.dry_run:
        if not DEV_PROBLEMS_PATH.exists():
            raise SystemExit(f"Dev problems file missing: {DEV_PROBLEMS_PATH}")
        if not SENTINELS_PATH.exists():
            raise SystemExit(f"Sentinels file missing: {SENTINELS_PATH}")
        stage_to_bucket(DEV_PROBLEMS_PATH, dev_remote, dry_run=False, failover=False)
        splits, hashes = split_sentinels(SENTINELS_PATH)
        stage_to_bucket(splits[args.sentinel_split], sentinels_remote, dry_run=False, failover=False)
    else:
        logger.info("[dry-run] would stage %s and %s to the bucket", DEV_PROBLEMS_PATH, SENTINELS_PATH)

    models = {"base": BASE_MODEL, "r01": R01_MERGED_DIR, "r02": R02_OUTPUT_DIR}
    steps = [f"mkdir -p /outputs/{remote_dir}"]
    for tag, model in {**models, "base_think_off": BASE_MODEL}.items():
        thinking = {"base": "true", "base_think_off": "false"}.get(tag, args.kernel_enable_thinking)
        steps.append(
            f"python3 {EVAL_KERNELS.relative_to(ROOT)} --model {model} "
            f"--problems /outputs/wave4/dev.jsonl --seed 42 --enable-thinking {thinking} --output /outputs/{remote_dir}/eval_kernels_{tag}.json"
        )
        if tag == "base_think_off":
            continue
        steps.append(
            f"python3 {EVAL_GENERAL.relative_to(ROOT)} --model {model} "
            f"--sentinels /outputs/{sentinels_remote} --max-per-domain {args.max_per_domain} --enable-thinking {args.general_enable_thinking} "
            f"--output /outputs/{remote_dir}/eval_general_{tag}.json"
        )
    cmd = " && ".join(steps)
    _verification_gate([EVAL_KERNELS, EVAL_GENERAL, JOB_RUNNER])
    _launch_job(name="wave4-eval-gate", flavor=args.flavor, timeout=args.timeout, cmd=cmd, dry_run=args.dry_run)

    kernel: dict[str, float] = {}
    general: dict[str, dict[str, float]] = {}
    for tag in (*models, "base_think_off"):
        remote = f"{remote_dir}/eval_kernels_{tag}.json"
        local = local_dir / f"eval_kernels_{tag}.json"
        if args.dry_run:
            logger.info("[dry-run] would fetch %s", remote)
            continue
        pull_from_bucket(remote, local, dry_run=False)
        metrics = _read_json(local)["metrics"]
        if metrics["invalid_episodes"] or not metrics["tasks"]:
            raise ValueError(f"Incomplete kernel evaluation for {tag}")
        kernel[tag] = metrics["Fast(>1x)%"]
        if tag == "base_think_off":
            continue
        remote = f"{remote_dir}/eval_general_{tag}.json"
        local = local_dir / f"eval_general_{tag}.json"
        pull_from_bucket(remote, local, dry_run=False)
        domains = _read_json(local)["domains"]
        general[tag] = {domain: domains[domain]["accuracy"] for domain in SENTINEL_DOMAINS}

    if args.dry_run:
        return 0

    kernel_jump = kernel["r02"] - kernel["r01"]
    drops_vs_base = {d: round((general["base"][d] - general["r02"][d]) * 100.0, 4) for d in SENTINEL_DOMAINS}
    drops_vs_r01 = {d: round((general["r01"][d] - general["r02"][d]) * 100.0, 4) for d in SENTINEL_DOMAINS}
    drops = {d: max(drops_vs_base[d], drops_vs_r01[d]) for d in SENTINEL_DOMAINS}
    breaches = {d: drop for d, drop in drops.items() if drop > GENERAL_DROP_MAX_PP}
    best_base = max(kernel["base"], kernel["base_think_off"])
    passed = bool(kernel_jump > 0 and kernel["r02"] > best_base and not breaches)

    _write_json(
        local_dir / "eval_gate.json",
        {
            "best_base": best_base,
            "sentinel_sha256": hashes,
            "sentinel_split": args.sentinel_split,
            "kernel_scores": kernel,
            "kernel_jump": kernel_jump,
            "general_scores": general,
            "general_drop_pp": drops,
            "general_drop_vs_base_pp": drops_vs_base,
            "general_drop_vs_r01_pp": drops_vs_r01,
            "passed": passed,
        },
    )

    if args.sentinel_split == "report":
        logger.info("Report scores written to %s", local_dir / "eval_gate.json")
        return 0

    if breaches and kernel_jump > 0:
        logger.error(
            "General regression > %.1fpp in %s while dev kernel score rose; merge options:",
            GENERAL_DROP_MAX_PP,
            breaches,
        )
        logger.error(
            "python3 %s --streaming --adapter_dir %s --output_dir /outputs/r02-full",
            MERGE_PEFT.relative_to(ROOT),
            R02_OUTPUT_DIR,
        )
        for lam in MERGE_LAMBDAS:
            logger.error(
                "python3 %s --method linear --models %s:%.2f %s:%.2f --output_dir /outputs/r02-smpo-merged-l%d",
                MERGE_MODELS.relative_to(ROOT),
                R01_MERGED_DIR,
                1.0 - lam,
                "/outputs/r02-full",
                lam,
                int(lam * 100),
            )
        return 1
    if not passed:
        raise SystemExit(f"Eval gate FAILED: kernel jump {kernel_jump}, general drops {drops}")
    logger.info(
        "Eval gate PASSED: kernel jump %.4f, max general drop %.2fpp", kernel_jump, max(drops.values(), default=0.0)
    )
    return 0


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    """Build the Wave 4 CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--dry-run", action="store_true", help="Plan every step without side effects")
        sp.add_argument("--force", action="store_true", help="Ignore existing artifacts and rerun")

    cal = sub.add_parser("wc-calibrate", help="White Circle register + calibration gate")
    cal.add_argument("--output", default="", help="Alternative calibration report JSON path")
    cal.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Concurrent White Circle requests during calibration (1 avoids API rate limits)",
    )
    add_common(cal)

    hp = sub.add_parser("harvest-and-pair", help="H200 retime + White Circle scoring + SMPO pair upload")
    hp.add_argument("--rollouts", nargs="*", default=[], help="Sampled R01-sft rollout JSONL files")
    hp.add_argument("--seed-pairs", default=str(SEED_PAIRS_PATH), help="CUDA-L1 seed pairs JSONL")
    hp.add_argument("--anchors", default="", help="General anchor JSONL (default: 4-domain anchors)")
    hp.add_argument("--general-ratio", type=float, default=0.15, help="General anchor pair ratio")
    hp.add_argument("--verify-timeout", default="3h", help="Batch verify job timeout")
    hp.add_argument(
        "--max-workers",
        type=int,
        default=1,
        help="Concurrent White Circle requests during candidate scoring (1 avoids API rate limits)",
    )
    add_common(hp)

    mg = sub.add_parser("merge-r01", help="Merge the R01-sft LoRA adapter into clean weights")
    mg.add_argument("--flavor", default="cpu-performance", choices=("cpu-performance", "h200"))
    mg.add_argument("--timeout", default="4h", help="Merge job timeout")
    add_common(mg)

    tr = sub.add_parser("train-smpo", help="Launch R02-smpo training on h200x2")
    tr.add_argument("--timeout", default="12h", help="Training job timeout")
    add_common(tr)

    ev = sub.add_parser("eval-gate", help="Cold-load dev-kernel + general sentinel gate")
    ev.add_argument("--flavor", default="h200", help="Eval job flavor")
    ev.add_argument("--timeout", default="8h", help="Eval job timeout")
    ev.add_argument("--kernel-enable-thinking", choices=("true", "false"), default="true")
    ev.add_argument("--general-enable-thinking", choices=("true", "false"), default="false")
    ev.add_argument("--sentinel-split", choices=("select", "report"), default="select")
    ev.add_argument("--max-per-domain", type=int, default=60, help="Maximum sentinels per domain in this split")
    add_common(ev)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if not args.dry_run:
        WAVE4_DIR.mkdir(parents=True, exist_ok=True)
    handlers = {
        "wc-calibrate": cmd_wc_calibrate,
        "harvest-and-pair": cmd_harvest_and_pair,
        "merge-r01": cmd_merge_r01,
        "train-smpo": cmd_train_smpo,
        "eval-gate": cmd_eval_gate,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
