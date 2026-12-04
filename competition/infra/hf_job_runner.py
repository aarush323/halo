"""Submit a detached Halo job and supervise its attempts through HF Jobs."""

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

from httpx import HTTPError
from huggingface_hub import HfApi, Volume
from huggingface_hub.errors import HfHubHTTPError

if __package__:
    from .env_utils import ROOT, RUNS, append_jsonl, append_ledger, load_env
else:
    from env_utils import ROOT, RUNS, append_jsonl, append_ledger, load_env

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
PRIMARY = "prathameshk421"
SECONDARY = "aarush323"
BUCKET = f"{PRIMARY}/halo-runs"
ACTIVE = frozenset({"SCHEDULED", "QUEUED", "PENDING", "SCHEDULING", "STARTING", "RUNNING"})
TERMINAL = frozenset({"COMPLETED", "ERROR", "FAILED", "CANCELED", "CANCELLED", "DELETED", "TIMEOUT", "OOM"})


def classify_error(message):
    if re.search(r"sigbus|bus error|shared memory.*insufficient", message, re.I):
        return "sigbus"
    if re.search(
        r"billing|payment required|credit balance|insufficient (?:funds|credits|balance)|quota|spending limit|out of credits|balance.*(?:too low|insufficient)",
        message,
        re.I,
    ):
        return "billing"
    if re.search(r"out.of.memory|\bOOM\b|OOMKilled", message, re.I):
        return "oom"
    if re.search(
        r"registry|imagepullbackoff|connection (?:reset|refused|aborted)|temporary failure|"
        r"(?:502|503|504) (?:bad gateway|service unavailable|gateway timeout)|network (?:error|unreachable)|"
        r"i/o timeout|connecterror|readtimeout|read timed out|connection timed out",
        message,
        re.I,
    ):
        return "transient"
    if re.search(r"time.?out|deadline", message, re.I):
        return "timeout"
    return "code_or_configuration"


def redact(message, settings):
    for key, value in settings.items():
        if key == "TOKENIZERS_PARALLELISM":
            continue
        if value and re.search(r"TOKEN|SECRET|PASSWORD|API_KEY|ACCESS_KEY", key, re.I):
            message = message.replace(value, "[redacted]")
    return re.sub(r"\bhf_[A-Za-z0-9]{8,}", "[redacted]", message)


def prepare_volumes(mount, token, *, dry_run, bucket=BUCKET):
    volumes = [Volume(type="bucket", source=bucket, mount_path="/outputs")]
    if not dry_run:
        api = HfApi(token=token)
        if not api.bucket_info(bucket).private:
            raise ValueError(f"Competition jobs require a private bucket: {bucket}")
    if not mount:
        return volumes
    parts = mount.split(":")
    if len(parts) not in (2, 3) or (len(parts) == 3 and parts[2] != "ro") or not parts[1].startswith("/"):
        raise ValueError("--mount-local expects local_directory:/absolute/destination:ro")
    folder = Path(parts[0]).resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("--mount-local source must be a directory")
    prefix = f"job-inputs/{uuid.uuid4().hex}"
    relative = (
        subprocess.check_output(
            ["git", "-C", str(folder), "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "."]
        )
        .decode()
        .split("\0")
    )
    files = []
    for name in filter(None, relative):
        source = folder / name
        if source.is_symlink() or not source.is_file() or not source.resolve().is_relative_to(folder):
            continue
        if any(p.startswith(".env") or p == ".git" for p in source.relative_to(folder).parts):
            continue
        files.append((source, f"{prefix}/{name}"))
    if not files:
        raise ValueError("Local mount contains no eligible files")
    if not dry_run:
        api.batch_bucket_files(bucket, add=files)
    volumes.append(Volume(type="bucket", source=bucket, path=prefix, mount_path=parts[1], read_only=True))
    return volumes


def _hf_read(action, job_id, account, token):
    args = ["hf", "jobs", action, job_id, "--namespace", account]
    if action == "inspect":
        args.append("--json")
    for attempt in range(4):
        try:
            proc = subprocess.run(
                args, env={**os.environ, "HF_TOKEN": token}, capture_output=True, text=True, timeout=60
            )
            if proc.returncode == 0:
                return proc.stdout
            error = proc.stderr or proc.stdout
        except subprocess.TimeoutExpired:
            error = f"hf jobs {action} timed out"
        if attempt < 3:
            time.sleep(2**attempt)
    raise RuntimeError(error)


def _wait(job_id, account, token):
    while True:
        inspection = json.loads(_hf_read("inspect", job_id, account, token))
        info = inspection[0] if isinstance(inspection, list) else inspection
        status = info["status"]
        stage = status["stage"].upper()
        if stage in TERMINAL:
            return stage, status.get("message") or "", (info.get("durations") or {}).get("running_secs")
        if stage not in ACTIVE:
            raise RuntimeError(f"Unexpected HF Jobs status {stage}")
        time.sleep(15)


def _retry_with_no_workers(command):
    flag = "--dataloader_num_workers=0"
    if re.search(r"--dataloader_num_workers(?:=|\s+)\d+", command):
        return re.sub(r"--dataloader_num_workers(?:=|\s+)\d+", flag, command)
    # Insert before shell redirection, a pipe or a cleanup step following training.
    match = re.search(r"(?:\btorchrun\b|\bhalo\s+launch\b|\bpython[\d.]*\s+[^\s]*train)[^\n;&|<>]*", command)
    if match:
        return command[: match.end()].rstrip() + " " + flag + " " + command[match.end() :]
    return command


def _estimate_usd(api, flavor, running_secs):
    if running_secs is None:
        return None
    try:
        rate = next(h for h in api.list_jobs_hardware() if h.name == flavor)
        seconds_per_unit = {"second": 1, "minute": 60, "hour": 3600}[rate.unit_label]
        return running_secs * rate.unit_cost_usd / seconds_per_unit
    except (HTTPError, HfHubHTTPError, StopIteration, KeyError, OSError):
        return None


def supervise(args):
    settings = load_env()
    primary_token = settings.get("HF_TOKEN")
    if not args.dry_run and not primary_token:
        raise ValueError("Set HF_TOKEN to submit a job")
    if redact(args.cmd, settings) != args.cmd:
        raise ValueError("Use environment variable references in the command for secrets")
    volumes = prepare_volumes(args.mount_local, primary_token, dry_run=args.dry_run)
    image = getattr(args, "image", IMAGE)
    if args.dry_run:
        return {
            "status": "dry_run",
            "name": args.name,
            "account": PRIMARY,
            "image": image,
            "flavor": args.flavor,
            "timeout": args.timeout,
            "failover": args.failover,
            "mounts": [v.mount_path for v in volumes],
        }
    account, token, command = PRIMARY, primary_token, args.cmd
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    retried = set()
    while True:
        metadata = {
            "account": account,
            "outputs": f"hf://buckets/{volumes[0].source}",
            "name": args.name,
            "commit": commit,
            "flavor": args.flavor,
            "image": image,
            "timeout": args.timeout,
            "at": dt.datetime.now(dt.UTC).isoformat(),
        }
        job_id = None
        usd_est = None
        api = HfApi(token=token)
        label = {"attempt": uuid.uuid4().hex}
        job = None
        try:
            job = api.run_job(
                image=image,
                command=["bash", "-lc", "cd /workspace && {\n" + command + "\n}"],
                namespace=account,
                secrets={"HF_TOKEN": primary_token},
                volumes=volumes,
                name=args.name,
                labels=label,
                flavor=args.flavor,
                timeout=args.timeout,
            )
        except Exception as exc:
            stage, message = "SUBMISSION_ERROR", redact(str(exc), settings)
            if classify_error(message) == "transient":
                # A transport error after POST can still leave a billable job. Recover its ID first.
                try:
                    job = next(iter(api.list_jobs(namespace=account, labels=label)), None)
                except Exception as inspect_exc:
                    return {
                        **metadata,
                        "status": "submission_status_unknown",
                        "label": label,
                        "diagnosis": redact(str(inspect_exc), settings),
                    }
        if job is not None:
            job_id = job.id
            metadata["id"] = job_id
            append_jsonl(RUNS / "jobs.jsonl", {**metadata, "status": "submitted"})
            try:
                stage, message, running_secs = _wait(job_id, account, token)
            except Exception as exc:
                # An unreachable status endpoint does not establish that the job stopped.
                result = {**metadata, "status": "inspect_error", "diagnosis": redact(str(exc), settings)}
                append_jsonl(RUNS / "jobs.jsonl", result)
                return result
            metadata["running_secs"] = running_secs
            usd_est = _estimate_usd(api, args.flavor, running_secs)
            if stage != "COMPLETED":
                try:
                    logs = _hf_read("logs", job_id, account, token)
                except Exception as exc:
                    logs = f"Could not retrieve logs: {exc}"
                message = redact(message + "\n" + logs, settings)
                path = RUNS / "logs" / f"{job_id}.log"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(message)
                metadata["log"] = str(path)
        diagnosis = None if stage == "COMPLETED" else classify_error(stage + "\n" + message)
        if stage in {"CANCELED", "CANCELLED", "DELETED"}:
            diagnosis = "canceled"
        result = {
            **metadata,
            "status": stage,
            "diagnosis": diagnosis,
            "usd_est": usd_est,
            "log_tail": redact(message[-3000:], settings),
        }
        append_jsonl(RUNS / "jobs.jsonl", result)
        append_ledger(
            {
                "provider": "hf_jobs",
                "account": account,
                "usd_est": usd_est,
                "stage": args.name,
                "commit": commit,
                "split": None,
                "metrics": {"job_id": job_id, "status": stage, "diagnosis": diagnosis},
            }
        )
        if diagnosis == "billing" and account == PRIMARY and args.failover and settings.get("HF_TOKEN_SECONDARY"):
            account, token = SECONDARY, settings["HF_TOKEN_SECONDARY"]
            # HF authorizes native volumes before injecting container secrets.
            try:
                HfApi(token=token).bucket_info(BUCKET)
            except HfHubHTTPError as exc:
                if exc.response is None or exc.response.status_code not in (401, 403, 404):
                    raise
                volumes = prepare_volumes(args.mount_local, token, dry_run=False, bucket=f"{account}/halo-runs")
        elif diagnosis in {"transient", "sigbus"} and diagnosis not in retried:
            retried.add(diagnosis)
            if diagnosis == "sigbus":
                retry_command = _retry_with_no_workers(command)
                if retry_command == command:
                    return result
                command = retry_command
        else:
            return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run = parser.add_subparsers(dest="action", required=True).add_parser("run")
    run.add_argument("--name", required=True)
    run.add_argument("--flavor", default="h200")
    run.add_argument("--timeout", default="1h")
    run.add_argument("--cmd", required=True)
    run.add_argument("--image", default=IMAGE, help="Container image; the Halo image unless a sibling tag is needed.")
    run.add_argument("--mount-local")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--failover", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    try:
        result = supervise(args)
    except Exception as exc:
        # Exceptions from third-party clients can contain headers or an entire request body.
        result = {"status": "runner_error", "diagnosis": redact(str(exc), load_env())}
    sys.stdout.write(json.dumps(result) + "\n")
    return 0 if result["status"] in {"COMPLETED", "dry_run"} else 1


if __name__ == "__main__":
    sys.exit(main())
