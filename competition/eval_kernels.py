"""Generate one kernel per task, release Gemma, then score all candidates on CUDA."""

import argparse
import gc
import hashlib
import io
import json
import math
import os
import random
import re
import statistics
import sys
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

if __package__:
    from .eval_general import _load_model_and_tokenizer, resolve_stop_token_ids, through_first_stop
    from .infra.env_utils import http_request_with_retry
    from .prompts.hopper_cuda_prompts import build_direct_cuda_prompt
    from .verifier import verify_and_time_candidate
else:
    from eval_general import _load_model_and_tokenizer, resolve_stop_token_ids, through_first_stop
    from infra.env_utils import http_request_with_retry
    from prompts.hopper_cuda_prompts import build_direct_cuda_prompt
    from verifier import verify_and_time_candidate

HERE = Path(__file__).resolve().parent
VENDOR = HERE / "vendor/kernel_bench_verified"
TEMPLATE = HERE.parent / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
BASE = "google/gemma-4-26B-A4B-it"


def _source(value, base):
    if isinstance(value, dict):
        value = value.get("source") or value.get("path")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A task source must contain code or a path to code")
    if "\n" not in value and len(value) < 240:
        path = base / value
        if path.is_file():
            return path.read_text()
        if value.endswith((".py", ".txt")):
            raise FileNotFoundError(path)
    return value


def _json_tasks(file):
    if file.suffix == ".jsonl":
        records = [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
    else:
        obj = json.loads(file.read_text())
        records = obj.get("tasks", [obj]) if isinstance(obj, dict) else obj
    for record in records:
        ref = _source(record.get("reference_code", record.get("reference_module")), file.parent)
        yield {
            "task_id": str(record["task_id"]),
            "prompt_source": _source(record.get("prompt_source", ref), file.parent),
            "reference_code": ref,
            "hidden_test_spec": (
                _source(record["hidden_test_spec"], file.parent) if record.get("hidden_test_spec") else None
            ),
        }


def _verified_sources():
    sha = (VENDOR / "UPSTREAM_COMMIT.txt").read_text().strip()
    url = f"https://codeload.github.com/facebookresearch/kernel_bench_verified/tar.gz/{sha}"
    sources = {}
    with (
        http_request_with_retry("GET", url) as response,
        tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive,
    ):
        for item in archive:
            parts = PurePosixPath(item.name).parts[1:]
            if (
                item.isfile()
                and len(parts) == 3
                and parts[0] == "KernelBench"
                and parts[1] in {"level1", "level2"}
                and re.fullmatch(r"\d+_.+\.py", parts[2])
            ):
                sources[(parts[1], parts[2])] = archive.extractfile(item).read().decode()
    return sources


def _verified(root):
    suite = root / "KernelBench" if (root / "KernelBench").is_dir() else root
    if (suite / "level1").is_dir() and (suite / "level2").is_dir():
        sources = {
            (level, f.name): f.read_text()
            for level in ("level1", "level2")
            for f in (suite / level).glob("[0-9]*_*.py")
        }
    else:
        sources = _verified_sources()
    tasks = {}
    for (level, name), ref in sources.items():
        pid = int(name.split("_", 1)[0])
        if level == "level2" and pid in {23, 80, 83}:
            continue
        key = (level, pid)
        if key in tasks:
            raise ValueError(f"Duplicate Verified problem {key}")
        stripped = VENDOR / "stripped_prompts" / (name[:-3] + "_prompt.py")
        prompt = stripped.read_text() if stripped.is_file() else ref
        hidden = VENDOR / "hidden_tests" / level / f"{pid}_hidden.py"
        tasks[key] = {
            "task_id": f"{level}/{pid}",
            "reference_code": ref,
            "prompt_source": prompt,
            "hidden_test_spec": hidden.read_text(),
        }
    expected = {
        (lvl, i) for lvl in ("level1", "level2") for i in range(1, 101) if lvl != "level2" or i not in {23, 80, 83}
    }
    if tasks.keys() != expected:
        raise ValueError("Expected the 197 L1/L2 KernelBench-Verified tasks")
    return [tasks[key] for key in sorted(tasks)]


def load_problems(location):
    """Read a Verified checkout, the pinned vendor directory, or an independent judge problem set."""
    root = Path(location)
    if str(location) in {"KernelBench-Verified", "kernel_bench_verified"} or root.resolve() == VENDOR:
        return _verified(VENDOR)
    if root.is_file():
        files = [root]
    elif root.is_dir():
        manifests = [p for p in (root / "manifest.jsonl", root / "manifest.json") if p.is_file()]
        if len(manifests) > 1:
            raise ValueError("Choose one manifest explicitly")
        if not manifests and (
            (root / "KernelBench/level1").is_dir()
            or ((root / "level1/1_Square_matrix_multiplication_.py").is_file() and (root / "level2").is_dir())
        ):
            return _verified(root)
        files = manifests or sorted(root.rglob("*.jsonl")) + sorted(root.rglob("*.json"))
        if not files:
            files = sorted(p for p in root.rglob("*.py") if p.name != "__init__.py" and not p.stem.endswith("_hidden"))
    else:
        raise FileNotFoundError(root)
    tasks = []
    for file in files:
        if file.suffix in {".json", ".jsonl"}:
            tasks.extend(_json_tasks(file))
        elif file.suffix == ".py":
            src = file.read_text()
            hidden = file.with_name(file.stem + "_hidden.py")
            tasks.append(
                {
                    "task_id": file.relative_to(root if root.is_dir() else file.parent).with_suffix("").as_posix(),
                    "prompt_source": src,
                    "reference_code": src,
                    "hidden_test_spec": hidden.read_text() if hidden.is_file() else None,
                }
            )
        else:
            raise ValueError(f"Unsupported problem file {file}")
    if not tasks or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("Problem set must contain tasks with unique IDs")
    return tasks


def _prompt(task, dialect):
    source = task["prompt_source"]
    if dialect == "cuda":
        ref = task["reference_code"].rstrip()
        if source != ref and f"```python\n{ref}\n```" in source:
            source = ref
        return build_direct_cuda_prompt(source)
    return (
        "Implement the reference as a Python torch.nn.Module named ModelNew using a @triton.jit "
        "kernel. Preserve its constructor, parameters, input and output semantics and precision. "
        "Return one complete Python code block.\n\n" + source
    )


def _extract(text):
    text = text.rsplit("<channel|>", 1)[-1]
    if "<|channel>thought" in text:
        return "", "unclosed_thought"
    text = text.strip()
    for stop in ("<turn|>", "<eos>", "<end_of_turn>", "<|tool_response>"):
        text = text.removesuffix(stop).rstrip()
    fences = text.count("```")
    if fences > 2:
        return "", "multiple_fences"
    if fences:
        block = re.search(r"^```(?:python|py)?[ \t]*\n(.*?)^[ \t]*```[ \t]*$", text, re.M | re.S | re.I)
        if block is None:
            return "", "unclosed_fence"
        text = block[1].strip()
    return text, "ok" if text else "empty"


def task_seeds(seed, tasks):
    """Derive one deterministic sampling seed per task, so a reordered or resumed batch draws the same tokens."""
    return [int.from_bytes(hashlib.sha256(f"{seed}:{t['task_id']}".encode()).digest()[:8], "big") for t in tasks]


def decode_completion(tokenizer, ids, stop_ids):
    """Decode one generated row the way the report records it: stop token kept, specials visible."""
    ids = through_first_stop(ids, stop_ids)
    return ids, tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _task_sampling(seed, tasks):
    """Sample each row from its own RNG after Transformers applies its sampling filters."""
    import torch  # noqa: PLC0415

    seeds = task_seeds(seed, tasks)

    def decode(model, input_ids, logits_processor, generation_config, **kwargs):
        generators = [torch.Generator(device=input_ids.device).manual_seed(s) for s in seeds]

        def gumbel_scores(input_ids, scores):
            # Argmax(logit - log(Exp(1))) draws from softmax(logits).
            noise = torch.empty_like(scores)
            for row, rng in zip(noise, generators, strict=True):
                row.exponential_(generator=rng)
            return scores - noise.log_()

        logits_processor.append(gumbel_scores)
        generation_config.do_sample = False
        return model._sample(
            input_ids, logits_processor=logits_processor, generation_config=generation_config, **kwargs
        )

    return decode


def _generate_stream(args, tasks):
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise RuntimeError("Gemma generation requires CUDA in the Halo image")
    model, tokenizer = _load_model_and_tokenizer(args.model, TEMPLATE)
    stops = resolve_stop_token_ids(tokenizer)
    try:
        with torch.inference_mode():
            for offset in range(0, len(tasks), args.batch_size):
                batch = tasks[offset : offset + args.batch_size]
                inputs = tokenizer.apply_chat_template(
                    [[{"role": "user", "content": _prompt(task, args.dialect)}] for task in batch],
                    tokenize=True,
                    padding=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                    enable_thinking=args.enable_thinking,
                ).to(model.get_input_embeddings().weight.device)
                start = time.perf_counter()
                output = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    eos_token_id=stops,
                    pad_token_id=tokenizer.pad_token_id,
                    custom_generate=_task_sampling(args.seed, batch),
                )
                generated = output[:, inputs["input_ids"].shape[1] :].tolist()
                elapsed = time.perf_counter() - start
                lengths = inputs["attention_mask"].sum(dim=1).tolist()
                del inputs, output
                for task, ids, length in zip(batch, generated, lengths, strict=True):
                    ids, raw = decode_completion(tokenizer, ids, stops)
                    code, status = _extract(raw)
                    yield (
                        task,
                        {
                            "candidate_code": code,
                            "raw_completion": raw,
                            "extract_status": status,
                            "prompt_tokens": length,
                            "generated_tokens": len(ids),
                            "last_token_id": ids[-1] if ids else None,
                            "hit_max_new_tokens": len(ids) == args.max_new_tokens and ids[-1] not in stops,
                            "gen_elapsed_s": elapsed,
                        },
                    )
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _fingerprint(args, task, template_hash):
    return {
        "model": args.model,
        "dialect": args.dialect,
        "enable_thinking": args.enable_thinking,
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "prompt_sha256": _sha(_prompt(task, args.dialect)),
        "reference_sha256": _sha(task["reference_code"]),
        "hidden_sha256": _sha(task["hidden_test_spec"] or ""),
        "template_sha256": template_hash,
        "timing_mode": args.timing_mode,
    }


def checkpoint_path(output):
    """Sibling JSONL that accumulates finished rows so an interrupt never burns completed evals."""
    return output.with_name(output.name + ".ckpt.jsonl")


def _load_checkpoint(path):
    """Read finished rows from the checkpoint, tolerating a torn final line from a killed run."""
    done = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and row.get("task_id"):
            done[str(row["task_id"])] = row
    return done


def _sync_checkpoint(path, done):
    """Rewrite the checkpoint with only its valid rows so appends never follow a torn line."""
    payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in done.values())
    if path.is_file() and path.read_text(encoding="utf-8") == payload:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        stream.write(payload)
    Path(stream.name).replace(path)


def _append_checkpoint(stream, row):
    """Durably record one finished problem before the next one starts."""
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def paired_bootstrap_ci(before, after, *, seed=0, draws=2000):
    """Bootstrap a mean paired difference. An inner sequence groups repeated seeds of one task."""
    if not before or len(before) != len(after) or draws < 2:
        raise ValueError("Bootstrap requires aligned nonempty samples and at least two draws")
    delta = []
    for a, b in zip(before, after, strict=True):
        difference = (
            statistics.fmean(y - x for x, y in zip(a, b, strict=True)) if isinstance(a, (list, tuple)) else b - a
        )
        delta.append(difference)
    rng = random.Random(seed)
    samples = sorted(statistics.fmean(rng.choices(delta, k=len(delta))) for _ in range(draws))
    return [samples[int((draws - 1) * q)] for q in (0.025, 0.975)]


def summarize(rows, seed):
    if not rows:
        raise ValueError("Cannot score an empty result set")
    n = len(rows)
    compiled = sum(r["compiled"] for r in rows)
    correct = [r for r in rows if r["correct"] and not r.get("EPISODE_INVALID")]
    timed = [r for r in correct if r.get("speedup", 0) > 0 and not r.get("error")]
    scores = {"tasks": n, "Compile%": 100 * compiled / n, "Correct_4dist%": 100 * len(correct) / n}
    for threshold in (1, 1.25, 1.5):
        scores[f"Fast(>{threshold}x)%"] = 100 * sum(r["speedup"] > threshold for r in timed) / n
    scores["invalid_episodes"] = sum(bool(r.get("EPISODE_INVALID")) for r in rows)
    scores["scored_timing_tasks"] = len(timed)
    speeds = [r["speedup"] for r in timed]
    scores["correct_only_geomean_speedup"] = statistics.geometric_mean(speeds) if speeds else None
    scores["correct_only_geomean_speedup_ci95"] = (
        [math.exp(v) for v in paired_bootstrap_ci([0] * len(timed), [math.log(s) for s in speeds], seed=seed)]
        if timed
        else None
    )
    ratios = [
        r["memory"]["reference"]["peak_bytes"] / r["memory"]["candidate"]["peak_bytes"]
        for r in timed
        if min(r["memory"][s]["peak_bytes"] for s in ("candidate", "reference")) > 0
    ]
    scores["memory_efficiency_geomean_reference_over_candidate"] = (
        statistics.geometric_mean(ratios) if ratios else None
    )
    scores["memory_efficiency_tasks"] = len(ratios)
    return scores


def _load_candidate_rows(path):
    """Read a Step A candidates JSONL: every row carries its code, its reference and the hidden tests."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"No candidate rows in {path}")
    if any(not isinstance(row, dict) or not row.get("task_id") for row in rows):
        raise ValueError(f"Every candidate row needs a task_id: {path}")
    if len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError(f"Candidate rows must carry unique task_id values: {path}")
    for row in rows:
        fingerprint = row.setdefault("fingerprint", {})
        if not isinstance(fingerprint, dict):
            raise ValueError(f"Invalid generation fingerprint for {row['task_id']}")
        row.setdefault("prompt_sha256", fingerprint.get("prompt_sha256"))
        if not row["prompt_sha256"] or not all(
            isinstance(row.get(k), str) for k in ("candidate_code", "reference_code")
        ):
            raise ValueError(f"Candidate {row['task_id']} needs candidate_code, reference_code and prompt_sha256")
        row.setdefault("hidden_test_spec", None)
    return rows


def _distinct_fingerprints(rows):
    """Carry Step A's generation provenance into the report, so a report names the text it scored."""
    seen = {}
    for row in rows:
        fingerprint = row.get("fingerprint")
        if isinstance(fingerprint, dict):
            seen.setdefault(json.dumps(fingerprint, sort_keys=True), fingerprint)
    return [seen[key] for key in sorted(seen)]


def verify_candidates(args):
    """Verify generated candidates with the standard evaluator's run seed and report fields."""
    if __package__:
        from .scripts import batch_verify_h200 as batch  # noqa: PLC0415
    else:
        from scripts import batch_verify_h200 as batch  # noqa: PLC0415

    rows = _load_candidate_rows(args.candidates_jsonl)[: args.max_tasks]
    generation_settings = {}
    for name in ("model", "enable_thinking", "batch_size", "max_new_tokens"):
        values = {row["fingerprint"][name] for row in rows if name in row["fingerprint"]}
        if len(values) > 1:
            raise ValueError(f"Candidate file mixes generation settings for {name}")
        if values:
            generation_settings[name] = values.pop()
    dialects = {row.setdefault("dialect", args.dialect) for row in rows}
    if not dialects <= {"cuda", "triton"}:
        raise ValueError(f"Unsupported candidate dialect in {dialects}")
    generation_settings["dialect"] = next(iter(dialects)) if len(dialects) == 1 else "mixed"
    evidence = {}
    diagnostics = (
        "task_id",
        "candidate_id",
        "candidate_code",
        "dialect",
        "sampling_seed",
        "raw_completion",
        "prompt_sha256",
        "prompt_tokens",
        "generated_tokens",
        "hit_max_new_tokens",
        "extract_status",
        "last_token_id",
        "gen_elapsed_s",
    )
    for row in rows:
        fingerprint = {
            **row["fingerprint"],
            "candidate_sha256": _sha(row["candidate_code"]),
            "reference_sha256": _sha(row["reference_code"]),
            "hidden_sha256": _sha(row["hidden_test_spec"] or ""),
            "prompt_sha256": row["prompt_sha256"],
            "seed": args.seed,
            "dialect": row["dialect"],
            "timing_mode": args.timing_mode,
            "mode": args.mode,
            "compile_timeout": args.compile_timeout,
            "execution_timeout": args.execution_timeout,
            "arch": args.arch,
        }
        evidence[row["task_id"]] = {
            **{k: row[k] for k in diagnostics if k in row},
            "seed": args.seed,
            "candidate_sha256": fingerprint["candidate_sha256"],
            "reference_sha256": fingerprint["reference_sha256"],
            "fingerprint": fingerprint,
        }
    checkpoint = checkpoint_path(args.output)
    done = _load_checkpoint(checkpoint) if args.resume else {}
    verified = {
        key: record | evidence[key]
        for key, record in done.items()
        if key in evidence
        and record.get("fingerprint") == evidence[key]["fingerprint"]
        and "compiled" in record
        and not record.get("EPISODE_INVALID")
    }
    pending = [row for row in rows if row["task_id"] not in verified]
    _sync_checkpoint(checkpoint, verified)
    started = time.perf_counter()
    if pending:
        env = None if args.skip_env_check else batch._verify_h200_env(args.output, args.arch)
        arch = str((env or {}).get("compute_capability") or args.arch)
        verifier = batch._load_verifier_module()
        with checkpoint.open("a", encoding="utf-8") as stream:
            for start in range(0, len(pending), args.precompile_batch_size):
                chunk = pending[start : start + args.precompile_batch_size]
                batch._precompile_batch(
                    verifier,
                    chunk,
                    default_dialect=args.dialect,
                    arch=arch,
                    cache_dir=args.cache_dir,
                    compile_timeout=args.compile_timeout,
                    precompile_workers=args.precompile_workers,
                )
                for row in chunk:
                    result = verifier.verify_and_time_candidate(
                        row["reference_code"],
                        row["candidate_code"],
                        seed=args.seed,
                        dialect=row["dialect"],
                        hidden_test_spec=row["hidden_test_spec"],
                        mode=args.mode,
                        timing_mode=args.timing_mode,
                        cache_dir=args.cache_dir,
                        compile_timeout=args.compile_timeout,
                        execution_timeout=args.execution_timeout,
                    )
                    record = evidence[row["task_id"]] | result
                    _append_checkpoint(stream, record)
                    verified[record["task_id"]] = record
                sys.stderr.write(f"verified {min(start + len(chunk), len(pending))}/{len(pending)} candidates\n")
    rows_out = [verified[row["task_id"]] for row in rows]
    report = {
        "settings": {
            **{
                k: str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items()
                if k not in {"resume", "candidates_jsonl"}
            },
            "output": str(args.output),
            "candidates": str(args.candidates_jsonl),
            **generation_settings,
            "stage": "verify-candidates",
            "verified_rows": len(rows_out),
            "elapsed_s": round(time.perf_counter() - started, 3),
            "generation": _distinct_fingerprints(rows),
        },
        "metrics": summarize(rows_out, args.seed),
        "tasks": rows_out,
    }
    return _finish_report(args.output, checkpoint, report)


def _finish_report(output, checkpoint, report):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(output)
    if report["metrics"]["invalid_episodes"]:
        sys.stderr.write("Infrastructure failures are recorded in the output. Rerun before reporting a score.\n")
        return 2
    checkpoint.unlink(missing_ok=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=BASE)
    parser.add_argument("--problems")
    parser.add_argument(
        "--verify-candidates",
        "--candidates-jsonl",
        dest="candidates_jsonl",
        type=Path,
        help="Step A candidates JSONL: verify these instead of generating, and write the same report.",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--samples", type=int, choices=[1], default=1)
    parser.add_argument("--turns", type=int, choices=[1], default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dialect", choices=["cuda", "triton"], default="cuda")
    parser.add_argument("--mode", choices=["final_4dist"], default="final_4dist")
    parser.add_argument("--timing-mode", choices=["hardened", "upstream"], default="hardened")
    parser.add_argument("--enable-thinking", choices=["false", "true"], default="false")
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--compile-timeout", type=int, default=45)
    parser.add_argument("--execution-timeout", type=int, default=15)
    parser.add_argument("--arch", default="9.0")
    parser.add_argument("--precompile-workers", type=int, default=8)
    parser.add_argument("--precompile-batch-size", type=int, default=32)
    parser.add_argument("--skip-env-check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.enable_thinking = args.enable_thinking == "true"
    if (args.problems is None) == (args.candidates_jsonl is None):
        parser.error("pass exactly one of --problems or --candidates-jsonl")
    if args.batch_size < 1 or args.max_new_tokens < 1 or (args.max_tasks is not None and args.max_tasks < 1):
        parser.error("batch-size, max-tasks and max-new-tokens must be positive")
    if args.precompile_workers < 0 or args.precompile_batch_size < 1:
        parser.error("precompile-workers must be >= 0 and precompile-batch-size must be >= 1")
    if args.candidates_jsonl is not None:
        return verify_candidates(args)
    available = load_problems(args.problems)
    tasks = available[: args.max_tasks]
    checkpoint = checkpoint_path(args.output)
    done = _load_checkpoint(checkpoint) if args.resume else {}
    template_hash = _sha(TEMPLATE.read_text())
    fingerprints = {t["task_id"]: _fingerprint(args, t, template_hash) for t in tasks}
    rows_by_id = {
        k: row
        for k, row in done.items()
        if k in fingerprints and row.get("fingerprint") == fingerprints[k] and not row.get("EPISODE_INVALID")
    }
    pending = [t for t in tasks if t["task_id"] not in rows_by_id]
    _sync_checkpoint(checkpoint, rows_by_id)
    with checkpoint.open("a", encoding="utf-8") as stream:
        if pending:
            for task, evidence in _generate_stream(args, pending):
                key = task["task_id"]
                fp = fingerprints[key]
                row = {
                    **evidence,
                    "task_id": key,
                    "fingerprint": fp,
                    "prompt_sha256": fp["prompt_sha256"],
                    "reference_sha256": fp["reference_sha256"],
                    "candidate_sha256": _sha(evidence["candidate_code"]),
                }
                _append_checkpoint(stream, row)
                rows_by_id[key] = row
        for task in tasks:
            row = rows_by_id[task["task_id"]]
            if "compiled" in row:
                continue
            row.update(
                verify_and_time_candidate(
                    task["reference_code"],
                    row["candidate_code"],
                    seed=args.seed,
                    dialect=args.dialect,
                    hidden_test_spec=task["hidden_test_spec"],
                    timing_mode=args.timing_mode,
                    cache_dir=args.cache_dir,
                    compile_timeout=args.compile_timeout,
                    execution_timeout=args.execution_timeout,
                )
            )
            _append_checkpoint(stream, row)
    rows = [rows_by_id[task["task_id"]] for task in tasks]
    report = {
        "settings": (
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "resume"}
            | {"output": str(args.output), "do_sample": True, "available_tasks": len(available)}
        ),
        "metrics": summarize(rows, args.seed),
        "tasks": rows,
    }
    return _finish_report(args.output, checkpoint, report)


if __name__ == "__main__":
    sys.exit(main())
