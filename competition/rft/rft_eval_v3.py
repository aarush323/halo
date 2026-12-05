"""Paired dev48 eval of one v3 adapter checkpoint on the second HF account, scored against the saved base run.

Usage: rft_eval_v3.py <checkpoint-step> {plan|generate|verify|report}
"""

import datetime as dt
import json
import shlex
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE / "paired_eval"))

import recovery_eval as paired  # noqa: E402
from huggingface_hub import HfApi  # noqa: E402

from competition.infra.env_utils import append_jsonl, load_env  # noqa: E402
from competition.infra.hf_job_runner import TERMINAL, prepare_volumes, redact  # noqa: E402

ACCOUNT = "aarush323"
BUCKET = f"{ACCOUNT}/halo-runs"
RUN = "train-v3-e84413e59228"
STEP = sys.argv[1]
STAGE = sys.argv[2]
ADAPTER = f"wave3b_rft/{RUN}/adapter/checkpoint-{STEP}"
PREFIX = f"wave3b_rft/dev-v3-{RUN}-ck{STEP}"
INPUTS = "wave3b_rft/dev-v3-inputs"
CONTAINER = f"/outputs/{PREFIX}"
LOCAL = HERE / "dev_eval_v3" / f"ck{STEP}"
SOURCES = {
    ROOT / "data_cache/op_graphs/dev.jsonl": "dev.jsonl",
    ROOT / "data_cache/general_sentinels/sentinels_select.jsonl": "sentinels_select.jsonl",
    ROOT / "runs/wave3b/dev48-vllm-r01-01/eval_general_base.json": "eval_general_base.json",
}
settings = {**json.loads(paired.PLAN_PATH.read_text())["settings"], "adapter_bucket_path": ADAPTER, "arm": "rft-v3"}
inputs = {dest: f"/outputs/{INPUTS}/{dest}" for dest in SOURCES.values()}
candidates, report = f"{CONTAINER}/candidates.jsonl", f"{CONTAINER}/kernels.json"


def client():
    s = load_env()
    api = HfApi(token=s["HF_TOKEN_SECONDARY"])
    if api.whoami()["name"] != ACCOUNT or not api.bucket_info(BUCKET).private:
        raise ValueError(f"Expected account {ACCOUNT} and private bucket {BUCKET}")
    return api, s


def commands():
    checks = "".join(
        f"echo {shlex.quote(paired._file_sha256(src) + '  ' + inputs[dest])} | sha256sum -c -\n"
        for src, dest in SOURCES.items()
    )
    gen = paired.build_generation_cmd(
        prefix=PREFIX, settings=settings, problems=inputs["dev.jsonl"], candidates=candidates, timeout="32m"
    )
    general = shlex.join(
        [
            "python3",
            "competition/eval_vllm_generate.py",
            "--mode",
            "general",
            "--model",
            f"/outputs/{ADAPTER}",
            "--sentinels",
            inputs["sentinels_select.jsonl"],
            "--baseline-json",
            inputs["eval_general_base.json"],
            "--output",
            f"{CONTAINER}/general.json",
        ]
    )
    verify = paired.build_verification_cmd(settings=settings, candidates=candidates, report=report, timeout="20m")
    return {
        "generate": ("set -euo pipefail\n" + checks + gen + "\n" + general, "38m", settings["vllm_image"]),
        "verify": (verify, "22m", settings["verify_image"]),
    }


def run(stage):
    api, s = client()
    cmd, timeout, image = commands()[stage]
    if stage == "generate":
        api.batch_bucket_files(BUCKET, add=[(src, f"{INPUTS}/{dest}") for src, dest in SOURCES.items()])
    volumes = prepare_volumes(f"{ROOT}:/workspace/repo_src:ro", s["HF_TOKEN_SECONDARY"], dry_run=False, bucket=BUCKET)
    full = "cd /workspace/repo_src && export PYTHONPATH=/workspace/repo_src\n" + cmd
    name = f"rft3-dev-{stage}-ck{STEP}"
    job = api.run_job(
        image=image,
        command=["bash", "-lc", "cd /workspace && {\n" + full + "\n}"],
        namespace=ACCOUNT,
        secrets={"HF_TOKEN": s["HF_TOKEN_SECONDARY"]},
        volumes=volumes,
        name=name,
        labels={"attempt": uuid.uuid4().hex},
        flavor="h200",
        timeout=timeout,
    )
    row = {
        "account": ACCOUNT,
        "outputs": f"hf://buckets/{BUCKET}",
        "name": name,
        "flavor": "h200",
        "image": image,
        "timeout": timeout,
        "at": dt.datetime.now(dt.UTC).isoformat(),
        "id": job.id,
    }
    append_jsonl(ROOT / "runs/jobs.jsonl", {**row, "status": "submitted"})
    print(json.dumps(row), flush=True)
    while (info := api.inspect_job(job_id=job.id, namespace=ACCOUNT)).status.stage not in TERMINAL:
        time.sleep(20)
    secs = info.durations.running_secs if info.durations else None
    append_jsonl(
        ROOT / "runs/jobs.jsonl",
        {**row, "status": info.status.stage, "running_secs": secs, "usd_est": (secs or 0) / 3600 * 5},
    )
    tail = [redact(line, s) for line in api.fetch_job_logs(job_id=job.id, namespace=ACCOUNT)][-6:]
    print(json.dumps({"name": name, "status": info.status.stage, "running_secs": secs, "tail": tail}), flush=True)
    if info.status.stage != "COMPLETED":
        sys.exit(1)


def summarize():
    api, _ = client()
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name in ("kernels.json", "general.json", "candidates.jsonl"):
        api.download_bucket_files(BUCKET, [(f"{PREFIX}/{name}", LOCAL / name)], raise_on_missing_files=True)
    tasks = [r["task_id"] for r in paired.read_jsonl(paired.DEV_GRAPH_PATH)]
    rows = paired.validate_report(json.loads((LOCAL / "kernels.json").read_text()), batch=99, expected=tasks)
    verdict = paired.compare_to_base(rows)
    paired.write_json(LOCAL / "paired.json", verdict)
    print(json.dumps(verdict, indent=2))
    print(json.dumps(json.loads((LOCAL / "kernels.json").read_text())["metrics"], indent=2))
    print(json.dumps(json.loads((LOCAL / "general.json").read_text()).get("summary"), indent=2))


if STAGE == "plan":
    for stage, (cmd, timeout, image) in commands().items():
        print(f"== {stage} timeout={timeout} image={image}\n{cmd}\n")
elif STAGE in ("generate", "verify"):
    run(STAGE)
else:
    summarize()
