"""Plan, submit and collect the Gemma 4 v3 SFT run on the second HF account."""

import argparse
import datetime as dt
import hashlib
import json
import math
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

import yaml
from build_v3 import MAX_LENGTH, MODEL, REQUIRED_MODAL_REGRADE_REPORTS, REVISION, ROOT, TEMPLATE, read_jsonl
from huggingface_hub import BucketFile, HfApi

from competition.infra.env_utils import append_jsonl, load_env
from competition.infra.hf_job_runner import IMAGE, TERMINAL, prepare_volumes, redact
from competition.pipeline.run_wave3b import local_hf_home_lines

HERE = Path(__file__).resolve().parent
BASE_CONFIG = HERE / "rft-f132ff448e32.yaml"
DATA = HERE / "v3_train.jsonl"
LEDGER = ROOT / "runs/jobs.jsonl"
ACCOUNT = "aarush323"
BUCKET = f"{ACCOUNT}/halo-runs"
FLAVOR = "h200x2"
TIMEOUT = "45m"
NPROC = 2
REPO_DEST = "/workspace/repo_src"
MOUNT = f"{ROOT}:{REPO_DEST}:ro"
LORA_TARGETS = (
    r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj))"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_mount_files():
    # prepare_volumes has no list return value. Check the same local Git selection before uploading it.
    relative = (
        subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "."]
        )
        .decode()
        .split("\0")
    )
    files = {
        name
        for name in filter(None, relative)
        if not any(part.startswith(".env") or part == ".git" for part in Path(name).parts)
        and not (ROOT / name).is_symlink()
        and (ROOT / name).is_file()
        and (ROOT / name).resolve().is_relative_to(ROOT)
    }
    required = {
        "halo/__init__.py",
        "scripts/training/sft.py",
        TEMPLATE.relative_to(ROOT).as_posix(),
    }
    if missing := required - files:
        raise ValueError(f"Incomplete repo mount: {sorted(missing)}")
    return {
        prefix: sum(name.startswith(prefix) for name in files) for prefix in ("halo/", "scripts/", "jinja-templates/")
    } | {"total": len(files)}


def build_plan():
    stats = json.loads((HERE / "v3_stats.json").read_text())
    rows = list(read_jsonl(DATA))
    template_hash = sha256(TEMPLATE)
    data_hash = sha256(DATA)
    provenance = [json.loads(row["provenance"]) for row in rows]
    if (
        not rows
        or len(rows) != stats["rows"]
        or stats["model_revision"] != REVISION
        or stats["template_sha256"] != template_hash
        or stats["dataset_sha256"] != data_hash
        or stats.get("modal_regrade_reports", 0) < REQUIRED_MODAL_REGRADE_REPORTS
        or stats["dropped"].get("missing_modal_grade")
        or any(not row.get("correct_4dist") or not 0 < row["rendered_tokens"] <= MAX_LENGTH for row in provenance)
    ):
        raise ValueError("Rebuild the default v3 dataset with the pinned tokenizer and chat template")

    config = yaml.safe_load(BASE_CONFIG.read_text())
    if (config["model_name_or_path"], config["model_revision"]) != (MODEL, REVISION):
        raise ValueError("The starter YAML must use the pinned v3 model")
    for key in ("dataset", "chat_template", "output_dir", "save_steps"):
        del config[key]
    steps_per_epoch = math.ceil(len(rows) / NPROC)
    total_steps = 2 * steps_per_epoch
    config.update(
        lora_r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        lora_target_modules=LORA_TARGETS,
        max_steps=-1,
        num_train_epochs=2,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_steps=round(total_steps * 0.10),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_length=MAX_LENGTH,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
    )
    digest = hashlib.sha256((data_hash + template_hash + yaml.safe_dump(config)).encode()).hexdigest()[:12]
    remote = f"wave3b_rft/train-v3-{digest}"
    container = f"/outputs/{remote}"
    checkpoints = [f"checkpoint-{steps_per_epoch}", f"checkpoint-{total_steps}"]
    config.update(
        dataset=[f"{container}/v3_train.jsonl"],
        chat_template=f"{container}/template.jinja",
        output_dir=f"{container}/adapter",
    )
    rendered = HERE / f"rft-v3-{digest}.yaml"
    rendered.write_text(yaml.safe_dump(config, sort_keys=False))
    inputs = {DATA: "v3_train.jsonl", rendered: "train.yaml", TEMPLATE: "template.jinja"}
    hashes = {dest: sha256(path) for path, dest in inputs.items()}
    command = [
        "set -euo pipefail",
        *local_hf_home_lines(),
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "export PYTHONDONTWRITEBYTECODE=1",
        "head -n 3 /proc/meminfo",
        "nvidia-smi --query-gpu=name,memory.free,memory.total --format=csv",
        *(
            f"printf '%s\\n' {shlex.quote(sha + '  ' + container + '/' + dest)} | sha256sum -c -"
            for dest, sha in hashes.items()
        ),
        f"cd {REPO_DEST}",
        f"export PYTHONPATH={REPO_DEST}",
        f'test ! -e "{container}/adapter" && test ! -e "{container}/training.log" || '
        '{ echo "Output prefix already contains training artifacts" >&2; exit 1; }',
        f"halo launch sft {container}/train.yaml --root {REPO_DEST} --nproc {NPROC} 2>&1 | tee {container}/training.log",
    ]
    for checkpoint in checkpoints:
        for artifact in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json"):
            command.append(f'test -s "{container}/adapter/{checkpoint}/{artifact}"')
    summary = {
        "name": f"gemma-rft-v3-{digest}",
        "remote": remote,
        "rows": len(rows),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": config["warmup_steps"],
        "checkpoints": checkpoints,
        "total_rendered_tokens_per_epoch": sum(row["rendered_tokens"] for row in provenance),
        "inputs": {f"hf://buckets/{BUCKET}/{remote}/{dest}": sha for dest, sha in hashes.items()},
    }
    return summary, inputs, rendered, ["bash", "-lc", "\n".join(command)]


def collect(api, record, *, require_complete):
    remote = record["remote"]
    local = HERE / Path(remote).name
    files = {
        item.path.removeprefix(f"{remote}/"): item
        for item in api.list_bucket_tree(BUCKET, prefix=remote, recursive=True)
        if isinstance(item, BucketFile)
    }
    expected = {"training.log"}
    for checkpoint in record["checkpoints"]:
        expected.update(
            f"adapter/{checkpoint}/{artifact}"
            for artifact in ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")
        )
    selected = {
        path: item
        for path, item in files.items()
        if path == "training.log" or any(path.startswith(f"adapter/{cp}/") for cp in record["checkpoints"])
    }
    if selected:
        for path in selected:
            (local / path).parent.mkdir(parents=True, exist_ok=True)
        api.download_bucket_files(
            BUCKET, [(item, local / path) for path, item in selected.items()], raise_on_missing_files=True
        )
    if require_complete:
        if missing := sorted(expected - selected.keys()):
            raise ValueError(f"Missing training artifacts: {missing}")
        for epoch, checkpoint in enumerate(record["checkpoints"], start=1):
            state = json.loads((local / "adapter" / checkpoint / "trainer_state.json").read_text())
            if not math.isclose(state["epoch"], epoch) or state["global_step"] != int(checkpoint.split("-")[-1]):
                raise ValueError(f"Unexpected epoch or step for {checkpoint}")
    sys.stdout.write(f"Collected {len(selected)} files in {local}\n")


def wait_and_collect(api, record):
    while True:
        info = api.inspect_job(job_id=record["id"], namespace=ACCOUNT)
        stage = info.status.stage
        if stage in TERMINAL:
            break
        time.sleep(20)
    running_secs = info.durations.running_secs if info.durations else None
    append_jsonl(LEDGER, {**record, "status": stage, "running_secs": running_secs})
    sys.stdout.write(f"Job {record['id']} ended with {stage}\n")
    collect(api, record, require_complete=stage == "COMPLETED")
    return 0 if stage == "COMPLETED" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--dry-run", action="store_true", help="print the plan without uploading or submitting (default)"
    )
    action.add_argument("--submit", action="store_true", help="submit the paid job and collect its outputs")
    action.add_argument("--collect", metavar="JOB_ID", help="resume waiting and collect an already recorded job")
    args = parser.parse_args()
    settings = load_env()
    token = settings["HF_TOKEN_SECONDARY"]
    api = HfApi(token=token)
    try:
        if api.whoami()["name"] != ACCOUNT or not api.bucket_info(BUCKET).private:
            raise ValueError(f"Expected account {ACCOUNT} and private bucket {BUCKET}")
        if args.collect:
            records = [row for row in read_jsonl(LEDGER) if row.get("id") == args.collect and row.get("remote")]
            if not records or not records[0]["remote"].startswith("wave3b_rft/train-v3-"):
                raise ValueError(f"No v3 training job in the ledger: {args.collect}")
            return wait_and_collect(api, records[0])

        plan, inputs, config, command = build_plan()
        mount_files = verify_mount_files()
        if not args.submit:
            volumes = prepare_volumes(MOUNT, token, dry_run=True, bucket=BUCKET)
            sys.stdout.write(config.read_text())
            sys.stdout.write(
                json.dumps(
                    {
                        **plan,
                        "status": "dry_run",
                        "account": ACCOUNT,
                        "bucket": BUCKET,
                        "image": IMAGE,
                        "flavor": FLAVOR,
                        "timeout": TIMEOUT,
                        "mount": MOUNT,
                        "mount_files": mount_files,
                        "volumes": [vars(volume) for volume in volumes],
                        "secret_names": ["HF_TOKEN"],
                        "command": command,
                    },
                    indent=2,
                )
                + "\n"
            )
            sys.stdout.write("\n" + command[2] + "\n")
            return 0

        remote = plan["remote"]
        if LEDGER.is_file() and any(row.get("remote") == remote and row.get("id") for row in read_jsonl(LEDGER)):
            raise ValueError(f"A job for {remote} already exists in the ledger. Use --collect with its ID.")
        existing = api.list_bucket_tree(BUCKET, prefix=remote, recursive=True)
        if any(
            item.path.startswith(f"{remote}/adapter/") or item.path == f"{remote}/training.log" for item in existing
        ):
            raise ValueError(f"Training artifacts already exist under {remote}")
        volumes = prepare_volumes(MOUNT, token, dry_run=False, bucket=BUCKET)
        api.batch_bucket_files(BUCKET, add=[(path, f"{remote}/{dest}") for path, dest in inputs.items()])
        job = api.run_job(
            image=IMAGE,
            command=command,
            namespace=ACCOUNT,
            flavor=FLAVOR,
            timeout=TIMEOUT,
            name=plan["name"],
            labels={"attempt": uuid.uuid4().hex},
            volumes=volumes,
            secrets={"HF_TOKEN": token},
        )
        record = {
            **plan,
            "account": ACCOUNT,
            "outputs": f"hf://buckets/{BUCKET}",
            "flavor": FLAVOR,
            "image": IMAGE,
            "timeout": TIMEOUT,
            "at": dt.datetime.now(dt.UTC).isoformat(),
            "id": job.id,
        }
        sys.stdout.write(f"Submitted job {job.id} ({ACCOUNT})\n")
        sys.stdout.flush()
        append_jsonl(LEDGER, {**record, "status": "submitted"})
        return wait_and_collect(api, record)
    except Exception as exc:
        sys.stderr.write(redact(f"{type(exc).__name__}: {exc}", settings) + "\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
