"""KernelBench-Verified (all 197 L1/L2 tasks): base vs the v3 adapter on the second HF account, official H200 grader.

Generation and grading reuse the dev48 command builders and settings; only the problem set and the arms differ.
Usage: rft_kb_eval_v3.py {plan|generate|verify|report} {base|v3}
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
SETTINGS = {**json.loads(paired.PLAN_PATH.read_text())["settings"], "arm": "rft-v3"}
ARM = sys.argv[2]
STAGE = sys.argv[1]
PREFIX = f"wave3b_rft/kb197-{RUN}-ck127-{ARM}"
CONTAINER = f"/outputs/{PREFIX}"
CANDIDATES, REPORT = f"{CONTAINER}/candidates.jsonl", f"{CONTAINER}/kernels.json"
PROBLEMS = "kernel_bench_verified"
ADAPTER = "/outputs/wave3b_rft/train-v3-e84413e59228/adapter/checkpoint-127"
LOCAL = HERE / "kb_eval_v3" / ARM


def commands():
    settings = {**SETTINGS, "adapter_bucket_path": ADAPTER.removeprefix("/outputs/")}
    if ARM == "v3":
        gen = paired.build_generation_cmd(
            prefix=PREFIX, settings=settings, problems=PROBLEMS, candidates=CANDIDATES, timeout="40m"
        )
        model = ADAPTER
    else:
        command = [
            "python3",
            "competition/eval_vllm_generate.py",
            "--mode",
            "kernels",
            "--model",
            "BASE_PATH_TOKEN",
            "--problems",
            PROBLEMS,
            "--output",
            CANDIDATES,
            "--seed",
            str(settings["seed"]),
            "--dialect",
            settings["dialect"],
            "--enable-thinking-list",
            "true",
            "--max-new-tokens",
            str(settings["max_new_tokens"]),
            "--max-model-len",
            str(settings["max_model_len"]),
            "--template",
            "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        ]
        gen = "\n".join(
            [
                "set -euo pipefail",
                "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                "export PYTHONPATH=/workspace/repo_src",
                *paired.local_hf_home_lines(),
                f'mkdir -p "{CONTAINER}"',
                "python3 - <<'PY'\nfrom pathlib import Path\nfrom huggingface_hub import snapshot_download\n"
                f"b = Path(snapshot_download({settings['model']!r}, revision={settings['base_revision']!r}))\n"
                f"assert b.name == {settings['base_revision']!r}, b.name\nPath('/tmp/base_path').write_text(str(b))\nPY",
                "export HF_HUB_OFFLINE=1",
                'BASE_PATH="$(cat /tmp/base_path)"',
                "timeout --signal=TERM --kill-after=60s 2400 \\",
                "  " + shlex.join(command).replace("BASE_PATH_TOKEN", '"$BASE_PATH"'),
                shlex.join(["sha256sum", CANDIDATES]) + f" > {CANDIDATES}.sha256",
            ]
        )
        model = settings["model"]
    verify = paired.build_verification_cmd(settings=settings, candidates=CANDIDATES, report=REPORT, timeout="50m")
    verify = verify.replace(shlex.join(["--model", ADAPTER]), shlex.join(["--model", model]))
    return {"generate": (gen, "45m", settings["vllm_image"]), "verify": (verify, "55m", settings["verify_image"])}


def client():
    s = load_env()
    api = HfApi(token=s["HF_TOKEN_SECONDARY"])
    if api.whoami()["name"] != ACCOUNT or not api.bucket_info(BUCKET).private:
        raise ValueError(f"Expected account {ACCOUNT} and private bucket {BUCKET}")
    return api, s


def run(stage):
    api, s = client()
    cmd, timeout, image = commands()[stage]
    name = f"rft3-kb197-{stage}-{ARM}"
    volumes = prepare_volumes(f"{ROOT}:/workspace/repo_src:ro", s["HF_TOKEN_SECONDARY"], dry_run=False, bucket=BUCKET)
    full = "cd /workspace/repo_src && export PYTHONPATH=/workspace/repo_src\n" + cmd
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


def report():
    api, _ = client()
    LOCAL.mkdir(parents=True, exist_ok=True)
    for name in ("kernels.json", "candidates.jsonl"):
        api.download_bucket_files(BUCKET, [(f"{PREFIX}/{name}", LOCAL / name)], raise_on_missing_files=True)
    data = json.loads((LOCAL / "kernels.json").read_text())
    print(json.dumps({"arm": ARM, "tasks": len(data["tasks"]), "metrics": data["metrics"]}, indent=2))


if STAGE == "plan":
    for stage, (cmd, timeout, image) in commands().items():
        print(f"== {ARM} {stage} timeout={timeout} image={image}\n{cmd}\n")
elif STAGE in ("generate", "verify"):
    run(STAGE)
else:
    report()
