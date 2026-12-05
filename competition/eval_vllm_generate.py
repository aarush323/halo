"""Step A of the two-stage fast eval: one vLLM engine writes the text the Halo image verifies.

Step A runs in ``halo:vllm-0.32.0-1.3.0`` and only generates. ``--mode kernels`` emits a candidates JSONL
that Step B (``competition/eval_kernels.py --verify-candidates``) hardens through the usual 4-dist verifier;
``--mode general`` scores sentinels with ``eval_general``'s own graders and writes its exact report schema.
A PEFT adapter is folded into a local checkpoint before the engine loads, so base and adapter execute the
same vLLM kernels: no LoRA path, no adapter drift. Prompt rendering and extraction come from
``eval_kernels`` / ``eval_general``, so both stages agree on what was asked and what came back.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from .eval_general import (
        _load_sentinels,
        _parse_bool,
        build_report,
        decode_generation,
        is_peft_adapter,
        render_sentinel_prompt,
        resolve_stop_token_ids,
        score_sentinels,
    )
    from .eval_kernels import (
        BASE,
        TEMPLATE,
        _extract,
        _fingerprint,
        _prompt,
        decode_completion,
        load_problems,
        task_seeds,
    )
    from .prompts.kernelbench_prompt import build_kernelbench_messages, extract_first_code
else:
    from eval_general import (
        _load_sentinels,
        _parse_bool,
        build_report,
        decode_generation,
        is_peft_adapter,
        render_sentinel_prompt,
        resolve_stop_token_ids,
        score_sentinels,
    )
    from eval_kernels import (
        BASE,
        TEMPLATE,
        _extract,
        _fingerprint,
        _prompt,
        decode_completion,
        load_problems,
        task_seeds,
    )
    from prompts.kernelbench_prompt import build_kernelbench_messages, extract_first_code

MERGE_MARKER = "merge_manifest.json"
ADAPTER_PATTERN = "adapter_model*.safetensors"


def _stderr(message):
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# 100% fair base vs adapter: a pure-torch LoRA merge, no peft inside the vLLM image
# ---------------------------------------------------------------------------


def lora_scale(config):
    """Return PEFT's LoRA scale for one module: alpha / r, or alpha / sqrt(r) under rsLoRA."""
    rank = config.get("r")
    alpha = config.get("lora_alpha")
    if rank is None or alpha is None:
        raise ValueError("adapter_config.json needs r and lora_alpha to merge")
    rank = int(rank)
    if rank < 1:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    return float(alpha) / (math.sqrt(rank) if config.get("use_rslora") else rank)


def lora_delta(lora_a, lora_b, *, scale):
    """Return ``(B @ A) * scale`` in float32, exactly what PEFT adds to the base weight."""
    return (lora_b.float() @ lora_a.float()) * scale


def adapter_key(weight_name):
    """Map an adapter tensor name to ``(base weight, factor)``; None when it is not a linear LoRA factor."""
    for suffix, factor in ((".lora_A.weight", "a"), (".lora_B.weight", "b")):
        if weight_name.endswith(suffix):
            module = weight_name[: -len(suffix)].removeprefix("base_model.model.")
            return f"{module}.weight", factor
    return None


def lora_factors(state, config):
    """Group an adapter state dict into ``{base weight: (a, b, scale)}``, refusing what a merge cannot fold."""
    if config.get("fan_in_fan_out") or config.get("use_dora") or config.get("bias", "none") != "none":
        raise ValueError("Expected a bias-free linear LoRA adapter")
    if config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("Per-module LoRA rank and alpha patterns are unsupported")
    if not state:
        raise ValueError("Adapter contains no LoRA factors")
    factors = {}
    for name, tensor in state.items():
        parsed = adapter_key(name)
        if parsed is None:
            raise ValueError(f"Unsupported adapter tensor {name!r}: only linear lora_A/lora_B folds into a merge")
        base_key, factor = parsed
        entry = factors.setdefault(base_key, {})
        if factor in entry:
            raise ValueError(f"Adapter weight {base_key!r} carries two {factor} factors")
        entry[factor] = tensor
    for base_key, entry in factors.items():
        if "a" not in entry or "b" not in entry:
            raise ValueError(f"Adapter weight {base_key!r} is missing one of its LoRA factors")
    return {base_key: (entry["a"], entry["b"], lora_scale(config)) for base_key, entry in factors.items()}


def adapter_state(adapter_dir):
    """Read every ``adapter_model*.safetensors`` shard into one state dict."""
    import safetensors.torch  # noqa: PLC0415

    state = {}
    shards = sorted(Path(adapter_dir).glob(ADAPTER_PATTERN))
    if not shards:
        raise FileNotFoundError(f"No {ADAPTER_PATTERN} in the adapter directory {adapter_dir}")
    for shard in shards:
        tensors = safetensors.torch.load_file(str(shard))
        if state.keys() & tensors.keys():
            raise ValueError(f"Duplicate adapter tensor in shard {shard.name}")
        state.update(tensors)
    return state


def weight_shards(directory):
    """List a checkpoint's weight files, in index order when it is sharded."""
    index = Path(directory) / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
        return [Path(directory) / name for name in names]
    return sorted(Path(directory).glob("*.safetensors"))


def merge_adapter(adapter_dir, base_dir, output_dir, *, log=_stderr):
    """Fold a linear LoRA adapter into a copy of its base checkpoint, one weight shard at a time.

    A shard the adapter never touches is copied as is, and every delta has to land on a real base weight:
    a merge that silently drops one would make the adapter arm not the model under test.
    """
    import safetensors.torch  # noqa: PLC0415

    config = json.loads((Path(adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
    factors = lora_factors(adapter_state(adapter_dir), config)
    output = Path(output_dir)
    output.mkdir(parents=True)
    shards = weight_shards(base_dir)
    if not shards:
        raise FileNotFoundError(f"No safetensors checkpoint in {base_dir}")
    kept = {shard.name for shard in shards}
    applied = set()
    for shard in shards:
        state = safetensors.torch.load_file(str(shard))
        touched = [key for key in state if key in factors]
        if touched:
            for key in touched:
                lora_a, lora_b, scale = factors[key]
                weight = state[key]
                if (
                    lora_a.ndim != 2
                    or lora_b.ndim != 2
                    or weight.ndim != 2
                    or (lora_b.shape[0], lora_a.shape[1]) != tuple(weight.shape)
                    or lora_a.shape[0] != config["r"]
                    or lora_b.shape[1] != config["r"]
                ):
                    raise ValueError(f"LoRA factor shapes disagree with rank or base weight {key}")
                state[key] = (weight.float() + lora_delta(lora_a, lora_b, scale=scale)).to(weight.dtype)
                applied.add(key)
            safetensors.torch.save_file(state, str(output / shard.name), metadata={"format": "pt"})
            log(f"merged {len(touched)} tensors into {shard.name}")
        else:
            shutil.copy2(shard, output / shard.name)
        del state
    missing = sorted(set(factors) - applied)
    if missing:
        raise ValueError(f"{len(missing)} adapter weight(s) found no base tensor, first: {missing[0]!r}")
    for path in sorted(Path(base_dir).iterdir()):
        if path.is_file() and path.name not in kept:
            shutil.copy2(path, output / path.name)
    log(f"merged {len(applied)} tensors from {adapter_dir} into {output}")
    return len(applied)


def adapter_fingerprint(adapter_dir):
    """Hash the adapter config and weights, so a rerun reuses a merge made from the same bytes."""
    digest = hashlib.sha256()
    files = [Path(adapter_dir) / "adapter_config.json", *sorted(Path(adapter_dir).glob(ADAPTER_PATTERN))]
    for path in files:
        if path.is_file():
            digest.update(path.name.encode())
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def default_merged_dir(fingerprint):
    """Merge next to the Hub cache, which the job already put on the largest local disk."""
    home = os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")
    return Path(home) / f"merged-{fingerprint}"


def local_checkpoint(model):
    """Materialize a Hub repo locally; a local directory is already one."""
    path = Path(model)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(snapshot_download(model, token=os.environ.get("HF_TOKEN") or None))


def resolve_model(model, *, merged_dir=None, log=_stderr):
    """Return what vLLM should load: a PEFT adapter is merged onto local disk so both arms share one kernel set."""
    if not is_peft_adapter(model):
        return model
    adapter = local_checkpoint(model)
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base = local_checkpoint(config["base_model_name_or_path"])
    # Hub snapshot directories contain the resolved base revision. Include file identity for local bases.
    base_files = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(base.iterdir()) if p.is_file()]
    fingerprint = _sha(json.dumps([adapter_fingerprint(adapter), str(base.resolve()), base_files]))
    target = Path(merged_dir) if merged_dir else default_merged_dir(fingerprint)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.with_name(target.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            marker = target / MERGE_MARKER
            if (
                marker.is_file()
                and json.loads(marker.read_text()).get("fingerprint") == fingerprint
                and all((target / name).is_file() for name, _, _ in base_files)
            ):
                return str(target)
            raise ValueError(f"Merge destination already exists with incomplete or different weights: {target}")
        with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
            staged = Path(scratch) / "checkpoint"
            count = merge_adapter(adapter, base, staged, log=log)
            (staged / MERGE_MARKER).write_text(json.dumps({"fingerprint": fingerprint, "merged_tensors": count}))
            staged.rename(target)
    return str(target)


# ---------------------------------------------------------------------------
# Prompts, sampling and the engine
# ---------------------------------------------------------------------------


def load_tokenizer(model, template):
    """Load the tokenizer carrying the checkout's chat template, as the transformers passes do."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model, token=os.environ.get("HF_TOKEN") or None)
    tokenizer.chat_template = Path(template).read_text(encoding="utf-8")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def encode_prompt(tokenizer, rendered):
    """Encode rendered template text with no special tokens: the template already emits its own ``<bos>``."""
    return list(tokenizer(rendered, add_special_tokens=False)["input_ids"])


def kernel_messages(task, *, dialect, prompt_style):
    """The chat one kernel task sends: Halo's prompt, or the KernelBench-Verified harness's own."""
    if prompt_style == "kernelbench":
        return build_kernelbench_messages(task["reference_code"], task["task_id"])
    return [{"role": "user", "content": _prompt(task, dialect)}]


def extract_kernelbench(raw):
    """Read a completion as the upstream harness does: the visible answer's first fenced block."""
    text = raw.rsplit("<channel|>", 1)[-1]
    if "<|channel>thought" in text:
        return "", "unclosed_thought"
    code = extract_first_code(text)
    return (code, "ok") if code else ("", "empty")


def kernel_prompt_token_ids(tokenizer, task, *, dialect, enable_thinking, prompt_style="halo"):
    """Render one kernel prompt and encode it; the Halo style goes through ``eval_kernels._prompt`` like Step B."""
    rendered = tokenizer.apply_chat_template(
        kernel_messages(task, dialect=dialect, prompt_style=prompt_style),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return encode_prompt(tokenizer, rendered)


def kernel_sampling_kwargs(defaults, *, max_new_tokens, stop_token_ids, seed, overrides=None):
    """The transformers pass draws one seeded sample per task; vLLM needs those same knobs per request."""
    knobs = {"temperature": defaults.temperature, "top_k": defaults.top_k, "top_p": defaults.top_p}
    knobs.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return {
        **knobs,
        "max_tokens": max_new_tokens,
        "stop_token_ids": list(stop_token_ids),
        "skip_special_tokens": False,
        "include_stop_str_in_output": True,
        "seed": seed,
    }


def sentinel_sampling_kwargs(*, max_new_tokens, stop_token_ids):
    """Sentinels are greedy, exactly as ``eval_general`` generates them."""
    return {
        "temperature": 0.0,
        "top_k": -1,
        "top_p": 1.0,
        "max_tokens": max_new_tokens,
        "stop_token_ids": list(stop_token_ids),
        "skip_special_tokens": False,
        "include_stop_str_in_output": True,
    }


def build_engine(model, *, max_model_len, gpu_memory_utilization):
    """Start a text-only engine with a fresh CPU runtime for the worker."""
    # The adapter merge runs threaded CPU matmuls. Forking here can strand their locks in EngineCore.
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM  # noqa: PLC0415

    return LLM(
        model=model,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        enable_prefix_caching=True,
        language_model_only=True,
    )


def sampling_params(kwargs_list):
    """Build one SamplingParams per request: vLLM seeds and stops each request on its own."""
    from vllm import SamplingParams  # noqa: PLC0415

    return [SamplingParams(**kwargs) for kwargs in kwargs_list]


def generate(llm, prompt_ids, params):
    """Run one batch through the engine as pre-tokenized prompts, one request per prompt."""
    return llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], list(params), use_tqdm=False)


def completion_ids(request):
    """The tokens one request produced; n=1, so there is exactly one completion."""
    return list(request.outputs[0].token_ids)


def check_fit(args, prompt_lengths):
    """Refuse a batch the engine cannot serve instead of failing inside vLLM after the model load."""
    longest = max(prompt_lengths, default=0)
    if longest + args.max_new_tokens > args.max_model_len:
        raise ValueError(
            f"max-model-len {args.max_model_len} leaves no room for a {longest}-token prompt plus "
            f"{args.max_new_tokens} generated tokens"
        )


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def _atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        stream.write(text)
    Path(stream.name).replace(path)


def write_json(path, payload):
    """Write one JSON report atomically, so an interrupted job leaves no half file."""
    _atomic_write(Path(path), json.dumps(payload, indent=2, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    """Write Step A's rows atomically, one JSON object per line."""
    _atomic_write(Path(path), "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))


def parse_thinking_list(value):
    """Read ``--enable-thinking-list``: ``true,false`` renders both passes from a single engine load."""
    items = [item.strip().lower() for item in value.split(",") if item.strip()]
    if not items:
        raise ValueError("--enable-thinking-list needs at least one true/false entry")
    settings = []
    for item in items:
        if item not in {"true", "false"}:
            raise ValueError(f"--enable-thinking-list entries must be true or false, got {item!r}")
        settings.append(item == "true")
    if len(set(settings)) != len(settings):
        raise ValueError("--enable-thinking-list repeats a setting")
    return settings


def thinking_settings(args):
    """The passes one engine load renders: ``--enable-thinking-list`` or the single ``--enable-thinking``."""
    if args.enable_thinking_list is not None:
        return parse_thinking_list(args.enable_thinking_list)
    return [args.enable_thinking]


def thinking_output_paths(output, thinkings):
    """One candidates path per thinking setting: the first keeps ``--output``, later ones take a suffix."""
    output = Path(output)
    paths = [output]
    for thinking in thinkings[1:]:
        suffix = "_think_on" if thinking else "_think_off"
        paths.append(output.with_name(f"{output.stem}{suffix}{output.suffix}"))
    return paths


def kernel_candidate_row(
    *, task, args, tokenizer, completion, prompt_ids, thinking, template_hash, stop_ids, seed, batch_size
):
    """One Step A row: the extracted code, its provenance, and the diagnostics the ledger and Step B read."""
    ids, raw = decode_completion(tokenizer, completion, stop_ids)
    code, status = extract_kernelbench(raw) if args.prompt_style == "kernelbench" else _extract(raw)
    fingerprint = {
        **_fingerprint(
            SimpleNamespace(
                model=args.model,
                dialect=args.dialect,
                enable_thinking=thinking,
                seed=args.seed,
                max_new_tokens=args.max_new_tokens,
                batch_size=batch_size,
                timing_mode="hardened",
            ),
            task,
            template_hash,
        ),
        "engine": "vllm",
        "max_model_len": args.max_model_len,
        "sampling_seed": seed,
        "prompt_style": args.prompt_style,
    }
    if args.prompt_style == "kernelbench":
        fingerprint["prompt_sha256"] = _sha(
            json.dumps(kernel_messages(task, dialect=args.dialect, prompt_style=args.prompt_style))
        )
    return {
        "candidate_id": f"{task['task_id']}::{args.dialect}::{seed}",
        "task_id": task["task_id"],
        "dialect": args.dialect,
        "sampling_seed": seed,
        "seed": args.seed,
        "reference_code": task["reference_code"],
        "candidate_code": code,
        "hidden_test_spec": task["hidden_test_spec"],
        "raw_completion": raw,
        "prompt_sha256": fingerprint["prompt_sha256"],
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(ids),
        "hit_max_new_tokens": len(ids) == args.max_new_tokens and (not ids or ids[-1] not in stop_ids),
        "extract_status": status,
        "last_token_id": ids[-1] if ids else None,
        "fingerprint": fingerprint,
    }


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def run_kernels(args, *, log=_stderr):
    """Generate kernel candidates from one engine load, one candidates JSONL per thinking setting."""
    tasks = load_problems(args.problems)[: args.max_tasks]
    if not tasks:
        raise ValueError(f"No problems loaded from {args.problems}")
    thinkings = thinking_settings(args)
    outputs = thinking_output_paths(args.output, thinkings)
    model = resolve_model(args.model, merged_dir=args.merged_dir, log=log)
    tokenizer = load_tokenizer(model, args.template)
    stop_ids = resolve_stop_token_ids(tokenizer)
    template_hash = _sha(Path(args.template).read_text(encoding="utf-8"))
    # Sample 0 keeps the single-sample seeds; each further sample draws from its own derived stream.
    unique = tasks
    tasks, seeds, sample_ids = [], [], []
    for sample in range(args.num_samples):
        tasks += unique
        seeds += [s % (1 << 63) for s in task_seeds(args.seed if sample == 0 else f"{args.seed}:s{sample}", unique)]
        sample_ids += [sample] * len(unique)
    prompts = {
        thinking: [
            kernel_prompt_token_ids(
                tokenizer, task, dialect=args.dialect, enable_thinking=thinking, prompt_style=args.prompt_style
            )
            for task in tasks
        ]
        for thinking in thinkings
    }
    for prompt_ids in prompts.values():
        check_fit(args, [len(ids) for ids in prompt_ids])
    llm = build_engine(model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization)
    defaults = llm.get_default_sampling_params()
    written = []
    for thinking, path in zip(thinkings, outputs, strict=True):
        prompt_ids = prompts[thinking]
        params = sampling_params(
            [
                kernel_sampling_kwargs(
                    defaults,
                    max_new_tokens=args.max_new_tokens,
                    stop_token_ids=stop_ids,
                    seed=seed,
                    overrides={"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k},
                )
                for seed in seeds
            ]
        )
        started = time.perf_counter()
        log(f"generating {len(tasks)} candidates with thinking={thinking} into {path}")
        requests = generate(llm, prompt_ids, params)
        elapsed = time.perf_counter() - started
        rows = [
            kernel_candidate_row(
                task=task,
                args=args,
                tokenizer=tokenizer,
                completion=completion_ids(request),
                prompt_ids=ids,
                thinking=thinking,
                template_hash=template_hash,
                stop_ids=stop_ids,
                seed=seed,
                batch_size=len(tasks),
            )
            for task, request, ids, seed in zip(tasks, requests, prompt_ids, seeds, strict=True)
        ]
        for row, sample_id in zip(rows, sample_ids, strict=True):
            row["gen_elapsed_s"] = elapsed
            row["sample_id"] = sample_id
            row["sampling"] = {k: getattr(params[0], k) for k in ("temperature", "top_p", "top_k", "max_tokens")}
        write_jsonl(path, rows)
        statuses = sorted({row["extract_status"] for row in rows})
        written.append(
            {
                "output": str(path),
                "rows": len(rows),
                "enable_thinking": thinking,
                "extract_status": {
                    status: sum(row["extract_status"] == status for row in rows) for status in statuses
                },
                "hit_max_new_tokens": sum(bool(row["hit_max_new_tokens"]) for row in rows),
                "elapsed_s": round(elapsed, 3),
            }
        )
    summary = {"mode": "kernels", "model": args.model, "resolved_model": model, "written": written}
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


def run_general(args, *, log=_stderr):
    """Score sentinels greedily with ``eval_general``'s graders and write its exact report schema."""
    sentinels = _load_sentinels(args.sentinels, args.max_per_domain)
    if not sentinels:
        raise ValueError(f"No sentinel items loaded from {args.sentinels}")
    model = resolve_model(args.model, merged_dir=args.merged_dir, log=log)
    tokenizer = load_tokenizer(model, args.template)
    stop_ids = resolve_stop_token_ids(tokenizer)
    prompt_ids = [
        encode_prompt(tokenizer, render_sentinel_prompt(tokenizer, item, enable_thinking=args.enable_thinking))
        for item in sentinels
    ]
    check_fit(args, [len(ids) for ids in prompt_ids])
    started = time.perf_counter()
    llm = build_engine(model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory_utilization)
    log(f"scoring {len(sentinels)} sentinels with thinking={args.enable_thinking}")
    params = sampling_params(
        [sentinel_sampling_kwargs(max_new_tokens=args.max_new_tokens, stop_token_ids=stop_ids)] * len(prompt_ids)
    )
    raw_outputs = [
        decode_generation(tokenizer, completion_ids(request), stop_ids)
        for request in generate(llm, prompt_ids, params)
    ]
    per_item = score_sentinels(sentinels, raw_outputs)
    report = build_report(
        model=args.model,
        sentinels_path=args.sentinels,
        template_path=args.template,
        enable_thinking=args.enable_thinking,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        elapsed_seconds=time.perf_counter() - started,
        per_item=per_item,
        baseline_report=(
            json.loads(args.baseline_json.read_text(encoding="utf-8")) if args.baseline_json is not None else None
        ),
    )
    report["engine"] = "vllm"
    report["resolved_model"] = model
    write_json(args.output, report)
    compact = {k: v for k, v in report.items() if k != "per_item"}
    sys.stdout.write(json.dumps(compact, indent=2, sort_keys=True) + "\n")
    return 0


def build_parser(argv=None):
    """Build the Step A CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("kernels", "general"), required=True)
    parser.add_argument("--model", default=BASE, help="Hub id, local checkpoint, or PEFT adapter of either.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-thinking", type=_parse_bool, default=False)
    parser.add_argument(
        "--enable-thinking-list",
        help="Kernel passes to render from one engine load, e.g. 'true,false' (the first keeps --output).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=24576)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument(
        "--merged-dir", type=Path, help="Where an adapter is merged; defaults to $HF_HOME/merged-<fingerprint>."
    )
    parser.add_argument("--problems", type=Path, help="Kernel problems JSONL/JSON, as eval_kernels loads them.")
    parser.add_argument("--dialect", choices=("cuda", "triton"), default="cuda")
    parser.add_argument(
        "--prompt-style",
        choices=("halo", "kernelbench"),
        default="halo",
        help="kernelbench sends the KernelBench-Verified harness's prompt and reads its first code block.",
    )
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--num-samples", type=int, default=1, help="Independent seeded draws per task.")
    parser.add_argument("--temperature", type=float, help="Override the model's default sampling temperature.")
    parser.add_argument("--top-p", type=float, help="Override the model's default top-p.")
    parser.add_argument("--top-k", type=int, help="Override the model's default top-k.")
    parser.add_argument("--sentinels", type=Path, help="Sentinel JSONL for --mode general.")
    parser.add_argument("--max-per-domain", type=int)
    parser.add_argument("--baseline-json", type=Path, help="Base report to diff against (paired McNemar).")
    args = parser.parse_args(argv)
    if args.max_new_tokens is None:
        args.max_new_tokens = 512 if args.mode == "general" else 16384
    if args.mode == "kernels":
        if args.problems is None:
            parser.error("--mode kernels needs --problems")
    else:
        if args.sentinels is None:
            parser.error("--mode general needs --sentinels")
        if args.enable_thinking_list is not None:
            parser.error("--mode general is one greedy pass; use --enable-thinking")
    if args.num_samples < 1:
        parser.error("num-samples must be positive")
    if min(args.max_new_tokens, args.max_model_len) < 1 or (args.max_tasks is not None and args.max_tasks < 1):
        parser.error("max-new-tokens, max-model-len and max-tasks must be positive")
    if args.max_per_domain is not None and args.max_per_domain < 1:
        parser.error("max-per-domain must be positive")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("gpu-memory-utilization must be in (0, 1]")
    return args


def main(argv=None):
    """Run one ``(model, mode, thinking)`` Step A pass."""
    args = build_parser(argv)
    return run_kernels(args) if args.mode == "kernels" else run_general(args)


if __name__ == "__main__":
    sys.exit(main())
