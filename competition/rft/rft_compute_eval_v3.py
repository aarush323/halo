"""NVIDIA ComputeEval (all 24 frozen problems): base vs the v3 adapter, thinking on, on the second HF account.

Reuses competition/pipeline/run_compute_eval.py for selection, commands and paired tests; only the account,
bucket and arms differ. Usage: rft_compute_eval_v3.py {plan|generate|grade|report} [--step 127] [--seed N]
"""

import argparse
import datetime as dt
import json
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from huggingface_hub import HfApi  # noqa: E402

from competition.infra.env_utils import append_jsonl, load_env  # noqa: E402
from competition.infra.hf_job_runner import TERMINAL, prepare_volumes, redact  # noqa: E402
from competition.pipeline import run_compute_eval as ce  # noqa: E402

ACCOUNT = "aarush323"
BUCKET = f"{ACCOUNT}/halo-runs"
RUN = "train-v3-e84413e59228"
LOCAL = HERE / "compute_eval_v3"


def config_for(step, seed=None):
    config = ce.load_config()
    adapter = f"/outputs/wave3b_rft/{RUN}/adapter/checkpoint-{step}"
    if seed is not None:
        config = {**config, "settings": {**config["settings"], "seed": seed}}
    return {
        **config,
        "arms": {
            "base": {"model": ce.BASE_MODEL, "enable_thinking": [True]},
            "v3": {"model": adapter, "enable_thinking": [True]},
        },
    }


def client():
    s = load_env()
    api = HfApi(token=s["HF_TOKEN_SECONDARY"])
    if api.whoami()["name"] != ACCOUNT or not api.bucket_info(BUCKET).private:
        raise ValueError(f"Expected account {ACCOUNT} and private bucket {BUCKET}")
    return api, s


def submit(api, s, spec):
    volumes = prepare_volumes(f"{ROOT}:/workspace/repo_src:ro", s["HF_TOKEN_SECONDARY"], dry_run=False, bucket=BUCKET)
    full = "cd /workspace/repo_src && export PYTHONPATH=/workspace/repo_src\n" + spec["cmd"]
    job = api.run_job(
        image=spec["image"],
        command=["bash", "-lc", "cd /workspace && {\n" + full + "\n}"],
        namespace=ACCOUNT,
        secrets={"HF_TOKEN": s["HF_TOKEN_SECONDARY"]},
        volumes=volumes,
        name=spec["name"],
        labels={"attempt": uuid.uuid4().hex},
        flavor=spec["flavor"],
        timeout=spec["timeout"],
    )
    row = {
        "account": ACCOUNT,
        "outputs": f"hf://buckets/{BUCKET}",
        "name": spec["name"],
        "flavor": spec["flavor"],
        "image": spec["image"],
        "timeout": spec["timeout"],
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
    tail = [redact(line, s) for line in api.fetch_job_logs(job_id=job.id, namespace=ACCOUNT)][-5:]
    print(
        json.dumps({"name": spec["name"], "status": info.status.stage, "running_secs": secs, "tail": tail}), flush=True
    )
    return info.status.stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["plan", "generate", "grade", "report"])
    parser.add_argument("--step", default="127")
    parser.add_argument("--seed", type=int, help="Override the diagnostic's sampling seed; suffixes the tag.")
    args = parser.parse_args()
    config = config_for(args.step, args.seed)
    tag = f"v3-ck{args.step}-full24" + (f"-s{args.seed}" if args.seed is not None else "")
    staged = ce.staged_paths(tag)
    if args.stage == "plan":
        for spec in [
            *ce.generation_specs(config, tag, staged, dry_run=True),
            ce.grading_spec(config, tag, dry_run=True),
        ]:
            print(f"== {spec['name']} {spec['flavor']} {spec['timeout']} {spec['image']}\n{spec['cmd']}\n")
        return 0
    api, s = client()
    if args.stage == "generate":
        problems = ce.selected_problems(config)
        with tempfile.TemporaryDirectory() as scratch:
            p, sel = Path(scratch) / "problems.jsonl", Path(scratch) / "selection.json"
            p.write_text("".join(json.dumps(r) + "\n" for r in problems))
            sel.write_text(json.dumps(config, indent=2) + "\n")
            api.batch_bucket_files(
                BUCKET,
                add=[
                    (p, f"{ce.INPUTS_PREFIX}/{tag}/problems.jsonl"),
                    (sel, f"{ce.INPUTS_PREFIX}/{tag}/selection.json"),
                ],
            )
        specs = ce.generation_specs(config, tag, staged, dry_run=False)
        with ThreadPoolExecutor(len(specs)) as pool:
            stages = list(pool.map(lambda spec: submit(api, s, spec), specs))
        return 0 if all(st == "COMPLETED" for st in stages) else 1
    if args.stage == "grade":
        return 0 if submit(api, s, ce.grading_spec(config, tag, dry_run=False)) == "COMPLETED" else 1
    out = LOCAL / tag
    out.mkdir(parents=True, exist_ok=True)
    api.download_bucket_files(
        BUCKET, [(f"{ce.OUTPUTS_PREFIX}/{tag}/grade.json", out / "grade.json")], raise_on_missing_files=True
    )
    rows = json.loads((out / "grade.json").read_text())["rows"]
    settings = config["settings"]
    report = {
        "tag": tag,
        "problems": len(config["ids"]),
        "settings": {
            "seed": settings["seed"],
            "temperature": settings["temperature"],
            "top_p": settings["top_p"],
            "max_new_tokens": settings["max_new_tokens"],
            "dataset": config["dataset"],
            "revision": config["revision"],
        },
        "arms": ce.arm_counts(rows),
        "comparisons": [
            t for f in ("compiled", "passed") for t in [ce.paired_test(rows, "base_think_on", "v3_think_on", f)] if t
        ],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
