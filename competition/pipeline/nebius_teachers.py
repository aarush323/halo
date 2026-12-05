"""Concurrent Nebius/OpenRouter teacher generation for the ft-gemma CUDA pipeline.

Never uses Mistral models as teachers. Teachers are served by Nebius
(`https://api.tokenfactory.nebius.com/v1/chat/completions`), OpenRouter
(`https://openrouter.ai/api/v1/chat/completions`) and SubQ
(`https://api.subq.ai/v1/chat/completions`). All outputs are checkpointed
incrementally to JSONL and are resume-safe: rerunning a subcommand skips work
already present in the output file. A shared budget ceiling (--max-usd) stops
new calls once estimated spend exceeds it.

CLI subcommands:
    dev-ab        Stage 0 dev ablation: CUDA vs Triton x enable_thinking off/low.
    bakeoff       60 stratified train tasks across the 5 Nebius teachers.
    generate      Bulk direct generation on cleaned train prompts.
    repair        Turn-2 repair of failed/slow verified candidates.
    contrastive   K3 synthesis from verified (slow K1, fast K2) sibling pairs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[2]

try:  # shared infra parser when present; stdlib fallback otherwise
    from competition.infra.env_utils import load_env
except Exception:  # pragma: no cover - exercised only outside the repo layout

    def load_env(path: str | os.PathLike[str] = ROOT / ".env") -> dict[str, str]:
        values: dict[str, str] = {}
        source = Path(path)
        if source.exists():
            for line in source.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                value = value.strip().strip("\"'")
                values[key.strip()] = value
        return values | dict(os.environ)


try:
    from competition.prompts import (
        build_contrastive_l1_prompt,
        build_direct_cuda_prompt,
        build_repair_feedback_prompt,
        extract_python_code_block,
        sanitize_sft_answer,
    )
except ImportError:  # pragma: no cover - bare-script invocation outside the repo root
    sys.path.insert(0, str(ROOT))
    from competition.prompts import (
        build_contrastive_l1_prompt,
        build_direct_cuda_prompt,
        build_repair_feedback_prompt,
        extract_python_code_block,
        sanitize_sft_answer,
    )

from competition.scripts.smpo_pair_builder import select_contrastive_pair  # noqa: E402

logger = logging.getLogger("pipeline.teachers")

NEBIUS_URL = "https://api.tokenfactory.nebius.com/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SUBQ_URL = "https://api.subq.ai/v1/chat/completions"

OPENROUTER_DEV_MODEL = "google/gemma-4-26b-a4b-it"

SUBQ_TEACHERS: tuple[str, ...] = ("subq-savant-latest",)

NEBIUS_TEACHERS: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V4-Pro-0813",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "zai-org/GLM-5.4",
    "zai-org/GLM-5.3",
    "openai/gpt-oss-120b",
)
ALL_TEACHERS: tuple[str, ...] = NEBIUS_TEACHERS + SUBQ_TEACHERS

# Cost estimates are only used for the --max-usd guard, not for billing.
NEBIUS_PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "deepseek-ai/DeepSeek-V4-Pro-0813": (1.32, 3.96),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20),
    "zai-org/GLM-5.4": (1.40, 4.40),
    "zai-org/GLM-5.3": (1.40, 4.40),
    "openai/gpt-oss-120b": (0.15, 0.60),
}
OPENROUTER_PRICE_USD_PER_MTOK = (0.15, 0.60)
SUBQ_PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "subq-savant-latest": (0.10, 0.50),
}

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
FAILOVER_STATUS = {401, 402, 429}
DEV_TASKS_PATH = ROOT / "data_cache" / "op_graphs" / "dev.jsonl"
STAGE0_DIR = ROOT / "data_cache" / "stage0"
TRAIN_TASKS_PATH = ROOT / "data_cache" / "op_graphs" / "train.jsonl"
TEACHERS_DIR = ROOT / "data_cache" / "teachers"

_CODE_KEYS = ("ref_code", "reference_code", "code", "model_py", "model_code", "source")


# ---------------------------------------------------------------------------
# cost guard


class BudgetExhausted(Exception):
    """The next request could exceed the estimated spending limit."""


class CostGuard:
    """Thread-safe cumulative USD estimate guard shared by all calls."""

    def __init__(self, max_usd: float | None) -> None:
        self.max_usd = max_usd
        self.total_usd = 0.0
        self.total_calls = 0
        self._lock = threading.Condition()
        self._reserved = Decimal(0)
        self._unconfirmed = 0.0

    def reserve(self, amount: float) -> None:
        """Wait for in-flight requests to settle, or refuse an unaffordable call."""
        with self._lock:
            while self.max_usd is not None:
                if self.total_usd + self._unconfirmed + amount > self.max_usd:
                    raise BudgetExhausted
                if self.total_usd + self._unconfirmed + float(self._reserved) + amount <= self.max_usd:
                    break
                self._lock.wait()
            self._reserved += Decimal(str(amount))

    def settle(self, reservation: float, cost: float | None) -> None:
        """Keep a conservative allowance for requests whose usage is unknown."""
        with self._lock:
            self._reserved -= Decimal(str(reservation))
            if cost is None:
                self._unconfirmed += reservation
            else:
                self.add(cost)
            self._lock.notify_all()

    def add(self, usd: float) -> bool:
        """Record spend; return False when the budget is now exhausted."""
        with self._lock:
            self.total_usd += usd
            self.total_calls += 1
            return not (self.max_usd is not None and self.total_usd >= self.max_usd)

    @property
    def over_budget(self) -> bool:
        return self.max_usd is not None and self.total_usd >= self.max_usd


# ---------------------------------------------------------------------------
# clients


class TeacherClient:
    """Minimal OpenAI-compatible chat client with retries and cost estimation."""

    service = "unknown"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        timeout: int = 600,
        attempts: int = 5,
        backoff: float = 2.0,
        prices: tuple[float, float],
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.attempts = attempts
        self.backoff = backoff
        self.prices = prices

    def chat(
        self, messages: list[dict[str, str]], *, budget: CostGuard | None = None, **params: Any
    ) -> dict[str, Any]:
        """Return text, usage and estimated cost for one completion, with retries."""
        payload: dict[str, Any] = {"model": self.model, "messages": messages, **params}
        reservation = 0.0
        if budget is not None:
            # Byte length bounds text tokens. Allow room for the teacher's chat template.
            prompt_bound = sum(len(m["content"].encode()) + 128 for m in messages) + 128
            reservation = (prompt_bound * self.prices[0] + params["max_tokens"] * self.prices[1]) / 1e6
        last_error: Exception | None = None
        for attempt in range(self.attempts):
            if budget is not None:
                budget.reserve(reservation)
            cost = None
            try:
                result = self._request(payload)
                cost = result["usd_est"]
                return result
            except _FailoverError:
                raise
            except (requests.ConnectionError, requests.Timeout, _ApiError) as exc:
                last_error = exc
                if isinstance(exc, _ApiError) and 400 <= exc.status < 500:
                    cost = 0.0
            finally:
                if budget is not None:
                    budget.settle(reservation, cost)
            time.sleep(min(self.backoff * 2**attempt, 60))
        raise RuntimeError(f"{self.service}/{self.model} failed after {self.attempts} attempts: {last_error}")

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _finish(self, data: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
        message = data.get("choices", [{}])[0].get("message", {})
        text = message.get("content") or ""
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        if not isinstance(reasoning, str):
            reasoning = ""
        usage = data.get("usage") or {}
        prompt_chars = sum(len(str(m.get("content", ""))) for m in payload.get("messages", []))
        in_tok = int(usage.get("prompt_tokens") or max(1, payload_chars_estimate(prompt_chars)))
        out_tok = int(usage.get("completion_tokens") or max(1, len(text) // 4))
        pin, pout = self.prices
        usd = in_tok / 1e6 * pin + out_tok / 1e6 * pout
        return {"text": text, "reasoning": reasoning, "usage": usage, "usd_est": usd}


def payload_chars_estimate(chars: int) -> int:
    return max(1, int(chars / 3.5))


class _ApiError(RuntimeError):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body[:400]}")
        self.status = status


class _FailoverError(RuntimeError):
    pass


class NebiusClient(TeacherClient):
    service = "nebius"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        pricing: dict | None = None,
        reasoning_effort: str | None = "low",
        **kwargs: Any,
    ) -> None:
        prices = NEBIUS_PRICES_USD_PER_MTOK.get(model, (0.50, 1.80))
        super().__init__(api_key, model, prices=prices, **kwargs)
        self.pricing = pricing
        self.reasoning_effort = reasoning_effort

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = (
            {**payload, "reasoning_effort": self.reasoning_effort}
            if self.reasoning_effort and "reasoning_effort" not in payload
            else payload
        )
        response = requests.post(NEBIUS_URL, json=body, headers=headers, timeout=self.timeout)
        if response.status_code != 200:
            if response.status_code in RETRYABLE_STATUS:
                raise _ApiError(response.status_code, response.text)
            raise _ApiError(response.status_code, response.text)
        result = self._finish(response.json(), body)
        if self.pricing is not None:
            usage = result["usage"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            prompt = Decimal(self.pricing["prompt"])
            cached_price = Decimal(self.pricing.get("input_cache_read") or self.pricing["prompt"])
            cost = (
                (usage["prompt_tokens"] - cached) * prompt
                + cached * cached_price
                + usage["completion_tokens"] * Decimal(self.pricing["completion"])
                + Decimal(self.pricing.get("request", "0"))
            )
            result.update(usd_est=float(cost), token_cost_usd=str(cost), pricing=self.pricing)
        return result


class OpenRouterClient(TeacherClient):
    """OpenRouter client that fails over to a secondary key on 402/429/401."""

    service = "openrouter"

    def __init__(self, api_key: str, secondary_key: str | None, model: str, **kwargs: Any) -> None:
        super().__init__(api_key, model, prices=OPENROUTER_PRICE_USD_PER_MTOK, **kwargs)
        self.secondary_key = secondary_key

    def chat(self, messages: list[dict[str, str]], **params: Any) -> dict[str, Any]:
        payload = {"model": self.model, "messages": messages, **params}
        try:
            return self._request(payload)
        except _FailoverError:
            if not self.secondary_key or self.secondary_key == self.api_key:
                raise
            logger.info("primary OpenRouter key rejected; switching to secondary")
            original, self.api_key = self.api_key, self.secondary_key
            try:
                return self._request(payload)
            finally:
                self.api_key = original

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = requests.post(OPENROUTER_URL, json=payload, headers=headers, timeout=self.timeout)
        if response.status_code in FAILOVER_STATUS and self.secondary_key:
            raise _FailoverError(response.text[:200])
        if response.status_code != 200:
            if response.status_code in RETRYABLE_STATUS:
                raise _ApiError(response.status_code, response.text)
            raise _ApiError(response.status_code, response.text)
        return self._finish(response.json(), payload)


class SubQClient(TeacherClient):
    """OpenAI-compatible SubQ client (api.subq.ai/v1)."""

    service = "subq"

    def __init__(
        self, api_key: str, model: str, *, base_url: str = SUBQ_URL, reasoning_effort: str | None = None, **kwargs: Any
    ) -> None:
        prices = SUBQ_PRICES_USD_PER_MTOK.get(model, (0.10, 0.50))
        super().__init__(api_key, model, prices=prices, **kwargs)
        self.base_url = base_url
        self.reasoning_effort = reasoning_effort

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = (
            {**payload, "reasoning_effort": self.reasoning_effort}
            if self.reasoning_effort and "reasoning_effort" not in payload
            else payload
        )
        response = requests.post(self.base_url, json=body, headers=headers, timeout=self.timeout)
        if response.status_code != 200:
            raise _ApiError(response.status_code, response.text)
        return self._finish(response.json(), body)


def make_openrouter_client(env: dict[str, str], model: str = OPENROUTER_DEV_MODEL) -> OpenRouterClient:
    api_key = env.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY missing: set it in .env or the environment")
    return OpenRouterClient(api_key, env.get("OPENROUTER_API_KEY_SECONDARY"), model)


def make_nebius_client(env: dict[str, str], model: str) -> NebiusClient:
    api_key = env.get("NEBIUS_API_KEY")
    if not api_key:
        raise SystemExit("NEBIUS_API_KEY missing: set it in .env or the environment")
    return NebiusClient(api_key, model)


def make_subq_client(env: dict[str, str], model: str) -> SubQClient:
    api_key = env.get("SUBQ_API_KEY")
    if not api_key:
        raise SystemExit("SUBQ_API_KEY missing: set it in .env or the environment")
    return SubQClient(api_key, model, base_url=env.get("SUBQ_BASE_URL", SUBQ_URL))


def make_teacher_client(env: dict[str, str], model: str) -> TeacherClient:
    """Return the client for a teacher model from any registered provider."""
    if model in SUBQ_TEACHERS:
        return make_subq_client(env, model)
    return make_nebius_client(env, model)


# ---------------------------------------------------------------------------
# JSONL helpers (resume-safe)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


_WRITE_LOCK = threading.Lock()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line)


def checkpoint_keys(path: Path, key: str) -> set[Any]:
    return {row.get(key) for row in read_jsonl(path)}


def extract_ref_code(task: dict[str, Any]) -> str:
    for field in _CODE_KEYS:
        if isinstance(task.get(field), str) and "class" in task[field]:
            return task[field]
    raise KeyError(f"task {task.get('task_id', task.get('id', '?'))!r} has no reference code field")


def task_id(task: dict[str, Any], index: int) -> str:
    for field in ("task_id", "id", "problem_id", "name"):
        if task.get(field):
            return str(task[field])
    return f"task-{index}"


def run_pool(jobs: list[tuple[Any, ...]], worker, *, threads: int) -> list[dict[str, Any]]:
    """Run (task, tag, prompt, params) jobs concurrently; return non-None results."""
    results: list[dict[str, Any]] = []
    unaffordable = 0
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = {pool.submit(worker, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                row = future.result()
            except BudgetExhausted:
                unaffordable += 1
                continue
            except Exception as exc:  # keep the batch alive on per-call failure
                logger.warning("job %s failed: %s", job[1] if len(job) > 1 else job, exc)
                continue
            if row:
                results.append(row)
    if unaffordable:
        logger.warning("Budget limit prevented %d completions", unaffordable)
    return results


def _generate_one(
    client: TeacherClient,
    prompt: str,
    *,
    tag: str,
    task_key: str,
    out_path: Path,
    guard: CostGuard,
    params: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if guard.over_budget:
        logger.info("budget ceiling reached; skipping %s", tag)
        return None
    result = client.chat([{"role": "user", "content": prompt}], **params)
    if not guard.add(result["usd_est"]):
        logger.warning("budget ceiling hit after %s (usd %.4f)", tag, guard.total_usd)
    row = {
        "tag": tag,
        "task_id": task_key,
        "model": client.model,
        "service": client.service,
        "params": params,
        "text": result["text"],
        "reasoning_content": result.get("reasoning") or "",
        "code": extract_python_code_block(result["text"]),
        "usage": result["usage"],
        "usd_est": result["usd_est"] if "token_cost_usd" in result else round(result["usd_est"], 6),
        "extra": extra or {},
    }
    if "token_cost_usd" in result:
        row.update(token_cost_usd=result["token_cost_usd"], pricing=result["pricing"])
    append_jsonl(out_path, row)
    return row


# ---------------------------------------------------------------------------
# subcommands


def cmd_dev_ab(args: argparse.Namespace) -> None:
    """CUDA vs Triton x enable_thinking off/low candidates on dev tasks."""
    tasks = read_jsonl(Path(args.tasks))
    if not tasks:
        raise SystemExit(f"no dev tasks found at {args.tasks}")
    client = make_openrouter_client(load_env())
    out_path = STAGE0_DIR / "dev_ab_candidates.jsonl"
    done = checkpoint_keys(out_path, "tag")
    jobs: list[tuple[Any, ...]] = []
    for index, task in enumerate(tasks):
        key = task_id(task, index)
        ref = extract_ref_code(task)
        prompts = {
            "cuda": build_direct_cuda_prompt(ref),
            "triton": build_direct_cuda_prompt(ref)
            + "\nOVERRIDE: implement the replaced operators as Triton kernels decorated with @triton.jit inside "
            "class ModelNew. Do not use load_inline; wrap kernel launches with @triton.jit kernels and their "
            "launchers. Keep everything else in the output contract identical.\n",
        }
        for impl, prompt in prompts.items():
            for thinking in (False, "low"):
                tag = f"{key}|{impl}|think_{thinking}"
                if tag in done:
                    continue
                params = {
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "reasoning": {"effort": thinking or "none"},
                    "provider": {"require_parameters": True},
                }
                jobs.append((task, tag, prompt, params))
    guard = CostGuard(args.max_usd)
    logger.info("dev-ab: %d candidates to generate", len(jobs))

    def worker(job):
        _task, tag, prompt, params = job
        key, impl, _think = tag.split("|")
        return _generate_one(
            client, prompt, tag=tag, task_key=key, out_path=out_path, guard=guard, params=params, extra={"impl": impl}
        )

    rows = run_pool(jobs, worker, threads=args.threads)
    logger.info("written=%d output=%s usd_est_total=%.4f", len(rows), out_path, guard.total_usd)


def _stratified_train_tasks(tasks: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    """Pick n train tasks spread deterministically across the ordered task list."""
    if len(tasks) <= n:
        return tasks
    rng = random.Random(seed)
    return rng.sample(tasks, n)


def cmd_bakeoff(args: argparse.Namespace) -> None:
    """60 stratified train tasks x 5 Nebius teachers, tagged for H200 verification."""
    tasks = read_jsonl(Path(args.tasks))
    if not tasks:
        raise SystemExit(f"no train tasks found at {args.tasks}")
    selected = _stratified_train_tasks(tasks, args.num_tasks, args.seed)
    env = load_env()
    out_path = STAGE0_DIR / "bakeoff_candidates.jsonl"
    done = checkpoint_keys(out_path, "tag")
    jobs: list[tuple[Any, ...]] = []
    for index, task in enumerate(selected):
        key = task_id(task, index)
        ref = extract_ref_code(task)
        prompt = build_direct_cuda_prompt(ref)
        for model in NEBIUS_TEACHERS:
            tag = f"{key}|{model}"
            if tag in done:
                continue
            params = {"temperature": args.temperature, "max_tokens": args.max_tokens}
            jobs.append((task, tag, prompt, params))
    guard = CostGuard(args.max_usd)
    token = env["NEBIUS_API_KEY"]
    catalog = requests.get(
        NEBIUS_URL.rsplit("/chat/", 1)[0] + "/models",
        params={"verbose": "true"},
        headers={"Authorization": f"Bearer {token}"},
        timeout=30,
    )
    catalog.raise_for_status()
    prices = {m["id"]: m["pricing"] for m in catalog.json()["data"] if m["id"] in NEBIUS_TEACHERS}
    clients = {m: NebiusClient(token, m, pricing=prices[m]) for m in NEBIUS_TEACHERS}
    logger.info("bakeoff: %d (task, teacher) calls to make", len(jobs))

    def worker(job):
        _task, tag, prompt, params = job
        key, model = tag.split("|", 1)
        return _generate_one(
            clients[model], prompt, tag=tag, task_key=key, out_path=out_path, guard=guard, params=params
        )

    rows = run_pool(jobs, worker, threads=args.threads)
    logger.info("written=%d output=%s usd_est_total=%.4f", len(rows), out_path, guard.total_usd)
    if len(rows) != len(jobs):
        raise RuntimeError(f"Bake-off generated {len(rows)} of {len(jobs)} outstanding candidates")


def _parse_teacher_spec(spec: str) -> dict[str, int]:
    """Parse 'model:count,model:count' into an ordered spec dict."""
    weights: dict[str, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            model, count = part.rsplit(":", 1)
            weights[model] = int(count)
        else:
            weights[part] = 1
    if not weights:
        raise SystemExit("empty teacher spec")
    return weights


def cmd_generate(args: argparse.Namespace) -> None:
    """Bulk direct generation on cleaned train prompts with per-teacher counts."""
    tasks = read_jsonl(Path(args.tasks))
    if not tasks:
        raise SystemExit(f"no train tasks found at {args.tasks}")
    weights = _parse_teacher_spec(args.teacher_weights)
    unknown = [m for m in weights if m not in ALL_TEACHERS]
    if unknown:
        raise SystemExit(f"unknown teachers: {unknown}; allowed: {list(ALL_TEACHERS)}")
    env = load_env()
    out_path = Path(args.out_dir) / "direct_candidates.jsonl"
    done = checkpoint_keys(out_path, "tag")
    jobs: list[tuple[Any, ...]] = []
    for model, count in weights.items():
        for repeat in range(count):
            for index, task in enumerate(tasks):
                key = task_id(task, index)
                tag = f"{key}|{model}|{repeat}"
                if tag in done:
                    continue
                prompt = build_direct_cuda_prompt(extract_ref_code(task))
                params = {"temperature": args.temperature, "max_tokens": args.max_tokens}
                jobs.append((task, tag, prompt, params))
    guard = CostGuard(args.max_usd)
    clients = {m: make_teacher_client(env, m) for m in weights}
    logger.info("generate: %d calls across teachers %s", len(jobs), list(weights))

    def worker(job):
        _task, tag, prompt, params = job
        key, model, repeat = tag.split("|")
        return _generate_one(
            clients[model],
            prompt,
            tag=tag,
            task_key=key,
            out_path=out_path,
            guard=guard,
            params=params,
            extra={"repeat": int(repeat)},
        )

    rows = run_pool(jobs, worker, threads=args.threads)
    logger.info("written=%d output=%s usd_est_total=%.4f", len(rows), out_path, guard.total_usd)


def needs_repair(row: dict[str, Any]) -> bool:
    """A non-infrastructure row that failed static, compile or 4-dist correctness, or ran slower than the reference."""
    if row.get("infra_invalid") or row.get("EPISODE_INVALID"):
        return False
    if not (row.get("compile_ok") and row.get("correct_4dist")):
        return True
    speedup = row.get("speedup_tf32_median")
    return isinstance(speedup, (int, float)) and speedup < 1.0


def cmd_repair(args: argparse.Namespace) -> None:
    """Turn-2 repair conversations for failed/slow verified candidates."""
    verified = read_jsonl(Path(args.verified))
    if not verified:
        raise SystemExit(f"no verified rows found at {args.verified}")
    failures = sorted(
        (row for row in verified if needs_repair(row)),
        key=lambda r: (bool(r.get("compile_ok") and r.get("correct_4dist")), not r.get("compile_ok")),
    )
    if not failures:
        raise SystemExit("no failed/slow candidates to repair")
    weights = _parse_teacher_spec(args.teacher_weights)
    env = load_env()
    out_path = Path(args.out_dir) / "repair_candidates.jsonl"
    completed = {r["candidate_id"]: r for r in read_jsonl(out_path)}
    done = set(completed)
    jobs: list[tuple[Any, ...]] = []
    per_task = Counter(str(r.get("task_id") or cid) for cid, r in completed.items())
    for row in failures:
        tid = str(row.get("task_id") or row.get("candidate_id"))
        if per_task[tid] >= args.max_per_task:
            continue
        cid = row.get("candidate_id") or f"{row.get('task_id', 'task')}-{row.get('tag', '')}"
        if cid in done:
            continue
        ref = row.get("ref_code") or row.get("reference_code")
        prev = row.get("code") or row.get("candidate_code")
        feedback = row.get("verifier_feedback") or row.get("feedback")
        if not (ref and prev and feedback):
            logger.warning("skip %s: missing ref/prev/feedback", cid)
            continue
        prompt = build_repair_feedback_prompt(ref, prev, feedback)
        assert len(prompt) < 4000
        jobs.append((row, cid, prompt))
        done.add(cid)
        per_task[tid] += 1
    guard = CostGuard(args.max_usd)
    clients = {m: make_teacher_client(env, m) for m in weights}
    models = list(weights)
    logger.info("repair: %d candidates to repair", len(jobs))

    def worker(job):
        row, cid, prompt = job
        model = models[zlib.crc32(cid.encode()) % len(models)]
        turn1 = row.get("turn1_prompt") or row.get("prompt") or row.get("user_prompt") or ""
        result = clients[model].chat(
            [{"role": "user", "content": prompt}],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            budget=guard,
        )
        fixed_code = extract_python_code_block(result["text"])
        record = {
            "candidate_id": cid,
            "task_id": row.get("task_id"),
            "teacher_service": "nebius",
            "teacher_model": model,
            "turn1_prompt": turn1,
            "turn1_code": row.get("code") or row.get("candidate_code"),
            "repair_prompt": prompt,
            "verifier_feedback": row.get("verifier_feedback") or row.get("feedback"),
            "turn2_code": fixed_code,
            "turn2_reasoning": result.get("reasoning") or "",
            "usd_est": round(result["usd_est"], 6),
        }
        append_jsonl(out_path, record)
        return record

    rows = run_pool(jobs, worker, threads=args.threads)
    logger.info("written=%d output=%s usd_est_total=%.4f", len(rows), out_path, guard.total_usd)


def cmd_contrastive(args: argparse.Namespace) -> None:
    """Synthesize K3 from verified (slow K1, fast K2) sibling pairs per task."""
    verified = read_jsonl(Path(args.verified))
    if not verified:
        raise SystemExit(f"no verified rows found at {args.verified}")
    correct = [
        row
        for row in verified
        if row.get("compile_ok")
        and row.get("correct_4dist")
        and isinstance(row.get("speedup_tf32_median"), (int, float))
        and row.get("code")
    ]
    by_task: dict[str, list[dict[str, Any]]] = {}
    for index, row in enumerate(correct):
        by_task.setdefault(str(row.get("task_id", f"task-{index}")), []).append(row)
    pairs: list[tuple[str, dict[str, Any], dict[str, Any], str]] = []
    for key, rows in by_task.items():
        pair = select_contrastive_pair(rows)
        if pair is not None:
            k1, k2 = pair
            pairs.append((key, k1, k2, k1.get("ref_code") or k1.get("reference_code") or ""))
    if not pairs:
        raise SystemExit("no tasks with >=2 verified correct kernels of differing speed")
    weights = _parse_teacher_spec(args.teacher_weights)
    env = load_env()
    out_path = Path(args.out_dir) / "contrastive_candidates.jsonl"
    done = checkpoint_keys(out_path, "candidate_id")
    jobs = [(key, k1, k2, ref) for key, k1, k2, ref in pairs if f"{key}-k3" not in done and ref]
    guard = CostGuard(args.max_usd)
    clients = {m: make_teacher_client(env, m) for m in weights}
    models = list(weights)
    logger.info("contrastive: %d (K1, K2) pairs to synthesize K3 for", len(jobs))

    def worker(job):
        key, k1, k2, ref = job
        prompt = build_contrastive_l1_prompt(
            ref,
            k1["code"],
            _compact_stats(k1),
            k2["code"],
            _compact_stats(k2),
        )
        model = models[zlib.crc32(key.encode()) % len(models)]
        result = clients[model].chat(
            [{"role": "user", "content": prompt}],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            budget=guard,
        )
        k3_raw = extract_python_code_block(result["text"])
        k3 = sanitize_sft_answer(k3_raw)
        record = {
            "candidate_id": f"{key}-k3",
            "task_id": key,
            "teacher_service": "nebius",
            "teacher_model": model,
            "k1_candidate_id": k1.get("candidate_id"),
            "k1_speedup_tf32_median": k1.get("speedup_tf32_median"),
            "k2_candidate_id": k2.get("candidate_id"),
            "k2_speedup_tf32_median": k2.get("speedup_tf32_median"),
            "ref_code": ref,
            "k3_code": k3,
            "k3_reasoning": result.get("reasoning") or "",
            "usd_est": round(result["usd_est"], 6),
        }
        append_jsonl(out_path, record)
        return record

    rows = run_pool(jobs, worker, threads=args.threads)
    logger.info("written=%d output=%s usd_est_total=%.4f", len(rows), out_path, guard.total_usd)


def _compact_stats(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "compiled": row.get("compile_ok"),
        "correct": row.get("correct_4dist"),
        "speedup": row.get("speedup_tf32_median"),
        "time_ms": row.get("time_ms"),
        "custom_fraction": row.get("custom_fraction"),
        "regs": row.get("num_regs"),
        "lmem": row.get("lmem"),
        "smem": row.get("smem"),
    }


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Nebius/OpenRouter teacher generation pipeline")
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, tasks: str | None = None) -> None:
        p.add_argument("--threads", type=int, default=8)
        p.add_argument("--max-usd", type=float, default=None)
        p.add_argument("--temperature", type=float, default=0.7)
        p.add_argument("--max-tokens", type=int, default=24576)
        p.add_argument("--seed", type=int, default=42)
        if tasks:
            p.add_argument("--tasks", default=str(tasks))
        p.add_argument(
            "--out-dir",
            default=str(TEACHERS_DIR),
            help="directory for checkpointed candidate JSONL (keep rounds separate)",
        )

    p = sub.add_parser("dev-ab", help="CUDA vs Triton x thinking ablation on dev tasks")
    common(p, str(DEV_TASKS_PATH))

    p = sub.add_parser("bakeoff", help="60 stratified train tasks across 5 Nebius teachers")
    common(p, str(TRAIN_TASKS_PATH))
    p.add_argument("--num-tasks", type=int, default=60)

    p = sub.add_parser("generate", help="bulk direct generation on train prompts")
    common(p, str(TRAIN_TASKS_PATH))
    p.add_argument("--teacher-weights", default=",".join(NEBIUS_TEACHERS))

    p = sub.add_parser("repair", help="turn-2 repair of failed/slow verified candidates")
    common(p)
    p.add_argument("--max-per-task", type=int, default=2)
    p.add_argument("--verified", default=str(TEACHERS_DIR / "verified_direct.jsonl"))
    p.add_argument(
        "--teacher-weights",
        default="deepseek-ai/DeepSeek-V4-Pro-0813:2,deepseek-ai/DeepSeek-V4.1-Flash-1017:2,zai-org/GLM-5.4:2",
    )

    p = sub.add_parser("contrastive", help="K3 synthesis from verified fast/slow sibling pairs")
    common(p)
    p.add_argument("--verified", default=str(TEACHERS_DIR / "verified_all.jsonl"))
    p.add_argument(
        "--teacher-weights", default="deepseek-ai/DeepSeek-V4-Pro-0813:2,zai-org/GLM-5.4:2,openai/gpt-oss-120b:1"
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    handlers = {
        "dev-ab": cmd_dev_ab,
        "bakeoff": cmd_bakeoff,
        "generate": cmd_generate,
        "repair": cmd_repair,
        "contrastive": cmd_contrastive,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
