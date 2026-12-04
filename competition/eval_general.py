"""Deterministic 4-domain general-capability sentinel evaluator for Gemma 4 checkpoints and LoRA adapters."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE_PATH = _REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
DEFAULT_SENTINELS_PATH = _REPO_ROOT / "data_cache" / "general_sentinels" / "sentinels_4domains.jsonl"
DEFAULT_OUTPUT_PATH = Path("/tmp/general_eval.json")
DOMAINS: tuple[str, ...] = ("if", "knowledge", "math", "tool")

_THOUGHT_BLOCK_RE = re.compile(r"<\|channel>thought.*?(?:<channel\|>|\Z)", re.DOTALL)
_GEMMA_TOOL_CALL_RE = re.compile(r"<\|tool_call>call:([A-Za-z_][A-Za-z0-9_.\-]*)\{(.*?)\}<tool_call\|>", re.DOTALL)
_NUMBER_TOKEN_RE = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?")


# ---------------------------------------------------------------------------
# Text & Gemma 4 output parsing helpers
# ---------------------------------------------------------------------------


def strip_gemma4_thinking_and_stops(raw_text: str) -> str:
    """Remove Gemma 4 thought channels and trailing turn/stop tokens from decoded output."""
    cleaned = _THOUGHT_BLOCK_RE.sub("", raw_text)
    for stop in ("<turn|>", "<eos>", "<|tool_response>", "<end_of_turn>"):
        cleaned = cleaned.partition(stop)[0]
    return cleaned.strip()


class _GemmaValueParser:
    """Recursive-descent parser for Gemma 4 `<|tool_call>call:fn{k:<|"|>v<|"|>}<tool_call|>` payloads."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.pos = 0
        self.length = len(text)

    def _skip_ws(self) -> None:
        while self.pos < self.length and self.text[self.pos].isspace():
            self.pos += 1

    def parse_object_body(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        self._skip_ws()
        while self.pos < self.length:
            if self.text[self.pos] == "}":
                break
            key = self._parse_key()
            self._skip_ws()
            if self.pos >= self.length or self.text[self.pos] != ":":
                raise ValueError(f"Expected ':' after key {key!r} at pos {self.pos}")
            self.pos += 1
            val = self.parse_value()
            result[key] = val
            self._skip_ws()
            if self.pos < self.length and self.text[self.pos] == ",":
                self.pos += 1
                self._skip_ws()
            elif self.pos < self.length and self.text[self.pos] != "}":
                raise ValueError(f"Expected ',' or end of object at pos {self.pos}")
        return result

    def _parse_key(self) -> str:
        self._skip_ws()
        if self.text.startswith('<|"|>', self.pos):
            return self._parse_gemma_string()
        if self.pos < self.length and self.text[self.pos] == '"':
            return self._parse_json_string()
        start = self.pos
        while self.pos < self.length and self.text[self.pos] not in ":,} \t\r\n":
            self.pos += 1
        key = self.text[start : self.pos].strip()
        if not key:
            raise ValueError(f"Empty key at pos {start}")
        return key

    def _parse_gemma_string(self) -> str:
        if not self.text.startswith('<|"|>', self.pos):
            raise ValueError(f"Expected <|'|> at pos {self.pos}")
        self.pos += 5
        end = self.text.find('<|"|>', self.pos)
        if end == -1:
            raise ValueError(f"Unterminated Gemma string starting at pos {self.pos}")
        val = self.text[self.pos : end]
        self.pos = end + 5
        return val

    def _parse_json_string(self) -> str:
        decoder = json.JSONDecoder()
        val, end = decoder.raw_decode(self.text, self.pos)
        if not isinstance(val, str):
            raise ValueError(f"Expected JSON string at pos {self.pos}")
        self.pos = end
        return val

    def parse_value(self) -> Any:
        self._skip_ws()
        if self.pos >= self.length:
            raise ValueError("Unexpected end of Gemma argument value")
        if self.text.startswith('<|"|>', self.pos):
            return self._parse_gemma_string()
        ch = self.text[self.pos]
        if ch == '"':
            return self._parse_json_string()
        if ch == "{":
            self.pos += 1
            obj = self.parse_object_body()
            self._skip_ws()
            if self.pos >= self.length or self.text[self.pos] != "}":
                raise ValueError(f"Expected '}}' closing object at pos {self.pos}")
            self.pos += 1
            return obj
        if ch == "[":
            self.pos += 1
            items: list[Any] = []
            self._skip_ws()
            while self.pos < self.length and self.text[self.pos] != "]":
                items.append(self.parse_value())
                self._skip_ws()
                if self.pos < self.length and self.text[self.pos] == ",":
                    self.pos += 1
                    self._skip_ws()
                elif self.pos < self.length and self.text[self.pos] != "]":
                    raise ValueError(f"Expected ',' or ']' at pos {self.pos}")
            if self.pos >= self.length or self.text[self.pos] != "]":
                raise ValueError(f"Unterminated array at pos {self.pos}")
            self.pos += 1
            return items
        # Primitive literal: true, false, null, or number
        start = self.pos
        while self.pos < self.length and self.text[self.pos] not in ",}] \t\r\n":
            self.pos += 1
        token = self.text[start : self.pos]
        if token == "true":
            return True
        if token == "false":
            return False
        if token == "null":
            return None
        try:
            return int(token)
        except ValueError:
            try:
                return float(token)
            except ValueError as exc:
                raise ValueError(f"Invalid primitive literal {token!r} at pos {start}") from exc


def parse_gemma4_tool_calls(raw_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Extract Gemma 4 `<|tool_call>call:name{...}<tool_call|>` blocks.

    Returns ``(parsed_calls, parse_ok)`` where ``parse_ok`` is ``False`` if any tool-call
    marker appeared in the output but failed to parse cleanly.
    """
    cleaned = _THOUGHT_BLOCK_RE.sub("", raw_text)
    matches = list(_GEMMA_TOOL_CALL_RE.finditer(cleaned))
    if any(cleaned.count(marker) != len(matches) for marker in ("<|tool_call>", "<tool_call|>")):
        return [], False
    calls: list[dict[str, Any]] = []
    for match in matches:
        name = match.group(1).strip()
        body = match.group(2).strip()
        if not body:
            args: dict[str, Any] = {}
        else:
            try:
                parser = _GemmaValueParser(body)
                args = parser.parse_object_body()
                parser._skip_ws()
                if parser.pos != parser.length:
                    return [], False
            except ValueError:
                return [], False
        calls.append({"name": name, "arguments": args})
    return calls, True


# ---------------------------------------------------------------------------
# Domain 1: Programmatic IFEval constraint verifier (24 pure-Python rules)
# ---------------------------------------------------------------------------


def _check_relation(actual: int, relation: str | None, target: int) -> bool:
    rel = (relation or "at least").strip().lower()
    if rel == "at least":
        return actual >= target
    if rel == "less than":
        return actual < target
    if rel in ("at most", "no more than"):
        return actual <= target
    if rel in ("equal", "exactly"):
        return actual == target
    return actual >= target


def _split_sentences(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    parts = [s.strip() for s in re.split(r"(?<=[.!?])(?:\s+|\n+)", stripped) if s.strip()]
    return parts


def _split_paragraphs(text: str) -> list[str]:
    if "***" in text:
        return [p.strip() for p in text.split("***") if p.strip()]
    return [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]


def verify_if_instruction(text: str, instruction_id: str, kwargs: dict[str, Any]) -> bool:
    """Evaluate one IFEval programmatic instruction constraint against ``text``."""
    stripped = text.strip()
    if not stripped:
        return False

    if instruction_id == "punctuation:no_comma":
        return "," not in stripped

    if instruction_id == "length_constraints:number_words":
        words = re.findall(r"\b\w+\b", stripped)
        return _check_relation(len(words), kwargs.get("relation"), int(kwargs["num_words"]))

    if instruction_id == "length_constraints:number_sentences":
        sents = _split_sentences(stripped)
        return _check_relation(len(sents), kwargs.get("relation"), int(kwargs["num_sentences"]))

    if instruction_id == "length_constraints:number_paragraphs":
        paras = _split_paragraphs(stripped)
        return len(paras) == int(kwargs["num_paragraphs"])

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = _split_paragraphs(stripped)
        num_p = int(kwargs["num_paragraphs"])
        nth = int(kwargs["nth_paragraph"])
        first_word = str(kwargs["first_word"]).strip().lower()
        if len(paras) != num_p or nth < 1 or nth > len(paras):
            return False
        tokens = re.findall(r"[A-Za-z0-9']+", paras[nth - 1])
        return bool(tokens) and tokens[0].lower() == first_word

    if instruction_id == "keywords:forbidden_words":
        lowered = stripped.lower()
        return all(
            not re.search(rf"\b{re.escape(str(w).lower())}\b", lowered)
            for w in kwargs.get("forbidden_words", [])
        )

    if instruction_id == "keywords:existence":
        lowered = stripped.lower()
        return all(
            bool(re.search(rf"\b{re.escape(str(w).lower())}\b", lowered))
            for w in kwargs.get("keywords", [])
        )

    if instruction_id == "keywords:frequency":
        kw = str(kwargs["keyword"]).lower()
        count = len(re.findall(rf"\b{re.escape(kw)}\b", stripped.lower()))
        return _check_relation(count, kwargs.get("relation"), int(kwargs["frequency"]))

    if instruction_id == "keywords:letter_frequency":
        letter = str(kwargs["letter"]).lower()
        count = stripped.lower().count(letter)
        return _check_relation(count, kwargs.get("let_relation") or kwargs.get("relation"), int(kwargs["let_frequency"]))

    if instruction_id == "detectable_format:number_highlighted_sections":
        highlights = re.findall(r"\*\*[^*\n]+\*\*|\*[^*\n]+\*", stripped)
        return len(highlights) >= int(kwargs["num_highlights"])

    if instruction_id == "detectable_format:title":
        return bool(re.search(r"<<[^\n<>]+>>", stripped))

    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*(?:\*|-)\s+\S", stripped, flags=re.MULTILINE)
        return len(bullets) == int(kwargs["num_bullets"])

    if instruction_id == "detectable_format:json_format":
        candidate = stripped
        fenced = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", candidate, flags=re.DOTALL | re.IGNORECASE)
        if fenced:
            candidate = fenced.group(1).strip()
        try:
            json.loads(candidate)
            return True
        except json.JSONDecodeError:
            return False

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kwargs.get("section_spliter") or "Section").strip()
        matches = re.findall(rf"\b{re.escape(splitter)}\s+\d+", stripped, flags=re.IGNORECASE)
        return len(matches) >= int(kwargs["num_sections"])

    if instruction_id == "detectable_format:constrained_response":
        options = ("My answer is yes.", "My answer is no.", "My answer is maybe.")
        return any(opt in stripped for opt in options)

    if instruction_id == "detectable_content:number_placeholders":
        placeholders = re.findall(r"\[[^\[\]\n]+\]", stripped)
        return len(placeholders) >= int(kwargs["num_placeholders"])

    if instruction_id == "detectable_content:postscript":
        marker = str(kwargs.get("postscript_marker") or "P.S.").strip()
        pattern = re.escape(marker).replace(r"\.", r"\.?\s*")
        return bool(re.search(pattern, stripped, flags=re.IGNORECASE))

    if instruction_id == "change_case:english_lowercase":
        return stripped == stripped.lower() and any(c.isalpha() for c in stripped)

    if instruction_id == "change_case:english_capital":
        return stripped == stripped.upper() and any(c.isalpha() for c in stripped)

    if instruction_id == "change_case:capital_word_frequency":
        cap_words = re.findall(r"\b[A-Z]{2,}\b", stripped)
        return _check_relation(
            len(cap_words), kwargs.get("capital_relation") or kwargs.get("relation"), int(kwargs["capital_frequency"])
        )

    if instruction_id == "startend:quotation":
        return len(stripped) >= 2 and stripped.startswith('"') and stripped.endswith('"')

    if instruction_id == "startend:end_checker":
        phrase = str(kwargs["end_phrase"]).strip().rstrip('"').strip().lower()
        tail = stripped.rstrip('"').strip().lower()
        return tail.endswith(phrase)

    if instruction_id == "combination:repeat_prompt":
        prompt_to_repeat = " ".join(str(kwargs["prompt_to_repeat"]).strip().lower().split())
        norm_resp = " ".join(stripped.lower().split())
        return norm_resp.startswith(prompt_to_repeat)

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in stripped.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    raise ValueError(f"Unsupported IFEval instruction_id: {instruction_id!r}")


def score_if_item(raw_output: str, reference: dict[str, Any]) -> dict[str, Any]:
    """Score one instruction-following sentinel item."""
    text = strip_gemma4_thinking_and_stops(raw_output)
    ids = reference["instruction_id_list"]
    kwargs_list = reference["kwargs"]
    checks = [verify_if_instruction(text, iid, kw) for iid, kw in zip(ids, kwargs_list, strict=True)]
    passed = all(checks) if checks else False
    return {
        "correct": passed,
        "score": 1.0 if passed else 0.0,
        "instruction_pass_rate": (sum(checks) / len(checks)) if checks else 0.0,
        "checks": dict(zip(ids, checks, strict=True)),
    }


# ---------------------------------------------------------------------------
# Domain 2: Knowledge MCQ parser
# ---------------------------------------------------------------------------


def extract_mcq_letter(text: str) -> str | None:
    """Deterministically extract A/B/C/D answer choice from model output."""
    stripped = text.strip()
    if not stripped:
        return None
    explicit = re.findall(
        r"(?:final\s+answer|correct\s+answer|answer)\s*(?:is|:|\-)\s*\**\(?\s*([A-D])\s*\)?\**\b",
        stripped,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()

    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if lines:
        last_match = re.match(r"^\**\(?([A-D])\)?[\.\):]?\**$", lines[-1], flags=re.IGNORECASE)
        if last_match:
            return last_match.group(1).upper()

    leading = re.match(r"^\**\(?([A-D])\)?(?:[\.\):]|\s|$)", stripped, flags=re.IGNORECASE)
    if leading:
        return leading.group(1).upper()
    return None


def score_knowledge_item(raw_output: str, reference: dict[str, Any]) -> dict[str, Any]:
    """Score one multiple-choice knowledge sentinel item."""
    text = strip_gemma4_thinking_and_stops(raw_output)
    pred = extract_mcq_letter(text)
    gold = str(reference["answer_letter"]).strip().upper()
    correct = pred == gold
    return {
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "predicted": pred,
        "expected": gold,
    }


# ---------------------------------------------------------------------------
# Domain 3: Math exact numerical match
# ---------------------------------------------------------------------------


def _parse_numeric_value(raw: str) -> Decimal | None:
    cleaned = raw.strip().replace("$", "").replace(",", "").replace("%", "").strip()
    cleaned = cleaned.rstrip(".")
    if not cleaned:
        return None
    if "/" in cleaned:
        try:
            frac = Fraction(cleaned)
            return Decimal(frac.numerator) / Decimal(frac.denominator)
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _extract_last_boxed(text: str) -> str | None:
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return text[start : pos - 1].strip() if depth == 0 else None


def extract_math_answer(text: str) -> str | None:
    """Deterministically extract the final numeric answer from GSM8K-style output."""
    stripped = text.strip()
    if not stripped:
        return None
    hash_matches = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?)", stripped)
    if hash_matches:
        return hash_matches[-1].strip()
    boxed = _extract_last_boxed(stripped)
    if boxed is not None:
        nums = _NUMBER_TOKEN_RE.findall(boxed)
        if nums:
            return nums[-1].strip()
    explicit = re.findall(
        r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([-+]?\$?\d[\d,]*(?:\.\d+)?(?:/\d+)?)",
        stripped,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].strip()
    tail_nums = _NUMBER_TOKEN_RE.findall(stripped)
    return tail_nums[-1].strip() if tail_nums else None


def score_math_item(raw_output: str, reference: dict[str, Any]) -> dict[str, Any]:
    """Score one math sentinel item by exact numerical equivalence."""
    text = strip_gemma4_thinking_and_stops(raw_output)
    pred_str = extract_math_answer(text)
    gold_str = str(reference["answer"]).strip()
    pred_num = _parse_numeric_value(pred_str) if pred_str is not None else None
    gold_num = _parse_numeric_value(gold_str)
    correct = (
        pred_num is not None
        and gold_num is not None
        and abs(pred_num - gold_num) <= Decimal("1e-6")
    )
    return {
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "predicted": pred_str,
        "expected": gold_str,
    }


# ---------------------------------------------------------------------------
# Domain 4: Native Gemma 4 Tool-Call + No-Tool Negative Scorer
# ---------------------------------------------------------------------------


def _values_equal(pred: Any, expected: Any) -> bool:
    if isinstance(pred, bool) or isinstance(expected, bool):
        return isinstance(pred, bool) and isinstance(expected, bool) and pred == expected
    if isinstance(pred, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(float(pred), float(expected), rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(pred, str) and isinstance(expected, str):
        return pred.strip() == expected.strip()
    if isinstance(pred, list) and isinstance(expected, list):
        return len(pred) == len(expected) and all(_values_equal(a, b) for a, b in zip(pred, expected, strict=True))
    if isinstance(pred, dict) and isinstance(expected, dict):
        if set(pred.keys()) != set(expected.keys()):
            return False
        return all(_values_equal(pred[k], expected[k]) for k in expected)
    # Tolerate numeric string vs number mismatch only if both parse to identical numeric value
    if isinstance(pred, str) and isinstance(expected, (int, float)):
        p_num = _parse_numeric_value(pred)
        return p_num is not None and abs(float(p_num) - float(expected)) <= 1e-6
    if isinstance(expected, str) and isinstance(pred, (int, float)):
        e_num = _parse_numeric_value(expected)
        return e_num is not None and abs(float(e_num) - float(pred)) <= 1e-6
    return pred == expected


def _call_schema_valid(call: dict[str, Any], tool_map: dict[str, dict[str, Any]]) -> bool:
    fn_def = tool_map.get(call["name"])
    if fn_def is None:
        return False
    params = fn_def.get("parameters") or {}
    required = params.get("required") or []
    args = call.get("arguments")
    if not isinstance(args, dict):
        return False
    return all(req in args for req in required)


def _calls_match(pred_calls: list[dict[str, Any]], expected_calls: list[dict[str, Any]]) -> tuple[bool, bool]:
    """Return ``(exact_name_and_args_match, names_match)`` with order-insensitive multiset matching."""
    pred_names = Counter(c["name"] for c in pred_calls)
    exp_names = Counter(c["name"] for c in expected_calls)
    names_match = pred_names == exp_names
    if len(pred_calls) != len(expected_calls) or not names_match:
        return False, names_match

    used: set[int] = set()
    for exp in expected_calls:
        found = False
        for idx, pred in enumerate(pred_calls):
            if idx in used or pred["name"] != exp["name"]:
                continue
            if _values_equal(pred["arguments"], exp["arguments"]):
                used.add(idx)
                found = True
                break
        if not found:
            return False, True
    return True, True


def score_tool_item(
    raw_output: str,
    reference: dict[str, Any],
    tools: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Score one tool-use or no-tool-negative sentinel item."""
    expect_call = bool(reference["expect_tool_call"])
    parsed_calls, parse_ok = parse_gemma4_tool_calls(raw_output)
    plain_text = strip_gemma4_thinking_and_stops(raw_output)
    tool_map = {t["function"]["name"]: t["function"] for t in (tools or []) if "function" in t}

    if not expect_call:
        false_positive = (not parse_ok) or len(parsed_calls) > 0
        non_empty_answer = len(plain_text) > 0
        correct = (not false_positive) and non_empty_answer
        return {
            "correct": correct,
            "score": 1.0 if correct else 0.0,
            "expect_tool_call": False,
            "false_positive": false_positive,
            "schema_valid": not false_positive,
            "name_match": not false_positive,
            "parsed_calls": parsed_calls,
        }

    schema_valid = parse_ok and bool(parsed_calls) and all(_call_schema_valid(c, tool_map) for c in parsed_calls)
    exact_match, name_match = _calls_match(parsed_calls, reference["expected_calls"]) if parse_ok else (False, False)
    correct = parse_ok and schema_valid and exact_match
    return {
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "expect_tool_call": True,
        "false_positive": False,
        "schema_valid": schema_valid,
        "name_match": name_match,
        "parsed_calls": parsed_calls,
        "expected_calls": reference["expected_calls"],
    }


# ---------------------------------------------------------------------------
# Aggregation & paired baseline comparison
# ---------------------------------------------------------------------------


def exact_mcnemar_pvalue(improved: int, regressed: int) -> float:
    n = improved + regressed
    if n == 0:
        return 1.0
    k = min(improved, regressed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def aggregate_results(per_item: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-domain accuracy, granular tool metrics, and macro overall mean."""
    by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in DOMAINS}
    for item in per_item:
        by_domain.setdefault(item["domain"], []).append(item)

    domain_summary: dict[str, Any] = {}
    domain_accs: list[float] = []
    for dom in DOMAINS:
        items = by_domain.get(dom, [])
        if not items:
            continue
        acc = sum(1 for x in items if x["correct"]) / len(items)
        domain_accs.append(acc)
        entry: dict[str, Any] = {
            "count": len(items),
            "correct": sum(1 for x in items if x["correct"]),
            "accuracy": round(acc, 6),
        }
        if dom == "if":
            entry["instruction_pass_rate"] = round(
                sum(x.get("instruction_pass_rate", 0.0) for x in items) / len(items), 6
            )
        elif dom == "tool":
            pos = [x for x in items if x.get("expect_tool_call")]
            neg = [x for x in items if not x.get("expect_tool_call")]
            entry["tool_positive_count"] = len(pos)
            entry["tool_positive_accuracy"] = (
                round(sum(1 for x in pos if x["correct"]) / len(pos), 6) if pos else None
            )
            entry["tool_name_accuracy"] = (
                round(sum(1 for x in pos if x.get("name_match")) / len(pos), 6) if pos else None
            )
            entry["tool_schema_valid_rate"] = (
                round(sum(1 for x in pos if x.get("schema_valid")) / len(pos), 6) if pos else None
            )
            entry["no_tool_count"] = len(neg)
            entry["no_tool_accuracy"] = (
                round(sum(1 for x in neg if x["correct"]) / len(neg), 6) if neg else None
            )
            entry["no_tool_false_positive_rate"] = (
                round(sum(1 for x in neg if x.get("false_positive")) / len(neg), 6) if neg else None
            )
        domain_summary[dom] = entry

    overall_mean = round(sum(domain_accs) / len(domain_accs), 6) if domain_accs else 0.0
    return {
        "domains": domain_summary,
        "overall_mean": overall_mean,
        "total_evaluated": len(per_item),
    }


def paired_rows(before, after, key):
    base = {row[key]: row for row in before}
    candidate = {row[key]: row for row in after}
    if len(base) != len(before) or len(candidate) != len(after) or base.keys() != candidate.keys():
        raise ValueError(f"Paired reports require identical unique {key} values")
    return base, candidate


def compute_paired_diff(
    candidate_report: dict[str, Any],
    baseline_report: dict[str, Any],
) -> dict[str, Any]:
    """Compute per-domain accuracy deltas and exact McNemar paired statistics against a baseline."""
    base_by_id, cand_by_id = paired_rows(baseline_report["per_item"], candidate_report["per_item"], "sentinel_id")
    shared_ids = sorted(base_by_id)

    per_domain_diff: dict[str, Any] = {}
    total_improved = 0
    total_regressed = 0
    total_unchanged = 0

    for dom in DOMAINS:
        dom_ids = [sid for sid in shared_ids if cand_by_id[sid]["domain"] == dom]
        if not dom_ids:
            continue
        improved = sum(1 for sid in dom_ids if cand_by_id[sid]["correct"] and not base_by_id[sid]["correct"])
        regressed = sum(1 for sid in dom_ids if not cand_by_id[sid]["correct"] and base_by_id[sid]["correct"])
        unchanged = len(dom_ids) - improved - regressed
        total_improved += improved
        total_regressed += regressed
        total_unchanged += unchanged
        base_acc = sum(1 for sid in dom_ids if base_by_id[sid]["correct"]) / len(dom_ids)
        cand_acc = sum(1 for sid in dom_ids if cand_by_id[sid]["correct"]) / len(dom_ids)
        per_domain_diff[dom] = {
            "paired_count": len(dom_ids),
            "baseline_accuracy": round(base_acc, 6),
            "candidate_accuracy": round(cand_acc, 6),
            "delta": round(cand_acc - base_acc, 6),
            "improved": improved,
            "regressed": regressed,
            "unchanged": unchanged,
            "mcnemar_p": round(exact_mcnemar_pvalue(improved, regressed), 6),
        }

    base_mean = baseline_report.get("overall_mean", 0.0)
    cand_mean = candidate_report.get("overall_mean", 0.0)
    return {
        "paired_items": len(shared_ids),
        "baseline_overall_mean": base_mean,
        "candidate_overall_mean": cand_mean,
        "overall_mean_delta": round(cand_mean - base_mean, 6),
        "improved": total_improved,
        "regressed": total_regressed,
        "unchanged": total_unchanged,
        "mcnemar_p": round(exact_mcnemar_pvalue(total_improved, total_regressed), 6),
        "domains": per_domain_diff,
    }


# ---------------------------------------------------------------------------
# GPU Model Loading & Deterministic Generation (Halo image)
# ---------------------------------------------------------------------------


def _load_sentinels(path: Path, max_per_domain: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            dom = row["domain"]
            if max_per_domain is not None and counts[dom] >= max_per_domain:
                continue
            counts[dom] += 1
            rows.append(row)
    return rows


def is_peft_adapter(model_or_adapter: str) -> bool:
    """A PEFT adapter is a local directory or a Hub repo carrying ``adapter_config.json``."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    path = Path(model_or_adapter)
    if path.exists():
        return (path / "adapter_config.json").is_file()
    return HfApi(token=os.environ.get("HF_TOKEN") or False).file_exists(model_or_adapter, "adapter_config.json")


def _load_model_and_tokenizer(model_or_adapter: str, template_path: Path) -> tuple[Any, Any]:
    import torch  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415

    token = os.environ.get("HF_TOKEN") or False
    is_adapter = is_peft_adapter(model_or_adapter)
    base_model_id = model_or_adapter
    if is_adapter:
        from peft import PeftConfig, PeftModel  # noqa: PLC0415

        base_model_id = PeftConfig.from_pretrained(model_or_adapter, token=token).base_model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(base_model_id, token=token)
    tokenizer.chat_template = template_path.read_text(encoding="utf-8")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    try:
        from halo.models.attention.backend_setup import patch_sdpa_for_wide_heads  # noqa: PLC0415
    except ImportError:
        pass
    else:
        patch_sdpa_for_wide_heads()

    config = AutoConfig.from_pretrained(base_model_id, token=token)
    if getattr(config, "vision_config", None) is not None:
        from transformers import AutoModelForImageTextToText  # noqa: PLC0415

        loader = AutoModelForImageTextToText
    else:
        loader = AutoModelForCausalLM
    model = loader.from_pretrained(
        base_model_id, config=config, dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto", token=token
    )
    finalize_loaded_model(model, base_model_id)
    if is_adapter:
        model = PeftModel.from_pretrained(model, model_or_adapter, token=token)

    model.eval()
    return model, tokenizer


def resolve_stop_token_ids(tokenizer: Any) -> list[int]:
    stop_ids: list[int] = []
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            stop_ids.extend(tokenizer.eos_token_id)
        else:
            stop_ids.append(int(tokenizer.eos_token_id))
    for tok in ("<turn|>", "<|tool_response>", "<eos>", "<end_of_turn>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in stop_ids:
            stop_ids.append(tid)
    return stop_ids


def through_first_stop(ids, stop_ids):
    """Keep the generated stop token and discard padding added for longer peers."""
    for index, token in enumerate(ids):
        if token in stop_ids:
            return ids[: index + 1]
    return ids


def decode_generation(tokenizer: Any, ids, stop_ids) -> str:
    """Decode one generated row, keeping specials so a thought channel or an unclosed fence stays visible."""
    return tokenizer.decode(through_first_stop(ids, stop_ids), skip_special_tokens=False)


def render_sentinel_prompt(tokenizer: Any, item: dict[str, Any], *, enable_thinking: bool) -> str:
    """Render one sentinel to text, with its tools when it has them and the checkout's chat template."""
    tools = item.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    render_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": enable_thinking,
    }
    if tools is not None:
        render_kwargs["tools"] = tools
    return tokenizer.apply_chat_template(item["messages"], **render_kwargs)


def score_sentinels(sentinels: list[dict[str, Any]], raw_outputs: list[str]) -> list[dict[str, Any]]:
    """Score raw generations against their sentinels, one row per item, with the domain's own grader."""
    per_item: list[dict[str, Any]] = []
    for item, raw_out in zip(sentinels, raw_outputs, strict=True):
        dom = item["domain"]
        ref = item["reference"]
        if dom == "if":
            scored = score_if_item(raw_out, ref)
        elif dom == "knowledge":
            scored = score_knowledge_item(raw_out, ref)
        elif dom == "math":
            scored = score_math_item(raw_out, ref)
        elif dom == "tool":
            tools = json.loads(item["tools"]) if isinstance(item.get("tools"), str) else item.get("tools")
            scored = score_tool_item(raw_out, ref, tools)
        else:
            raise ValueError(f"Unknown sentinel domain: {dom!r}")
        per_item.append(
            {
                "sentinel_id": item["sentinel_id"],
                "domain": dom,
                "source_dataset": item.get("source_dataset"),
                **scored,
                "raw_output": raw_out,
            }
        )
    return per_item


def build_report(
    *,
    model: str,
    sentinels_path: Path,
    template_path: Path,
    enable_thinking: bool,
    seed: int,
    max_new_tokens: int,
    elapsed_seconds: float,
    per_item: list[dict[str, Any]],
    baseline_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the report the eval gate reads, from scored items, so every engine writes one schema."""
    report: dict[str, Any] = {
        "model": model,
        "sentinels_path": str(sentinels_path),
        "chat_template": str(template_path),
        "enable_thinking": enable_thinking,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "elapsed_seconds": round(elapsed_seconds, 2),
        **aggregate_results(per_item),
        "per_item": per_item,
    }
    if baseline_report is not None:
        report["baseline_diff"] = compute_paired_diff(report, baseline_report)
    return report


def evaluate_model(
    *,
    model_or_adapter: str,
    sentinels_path: Path,
    template_path: Path,
    seed: int,
    enable_thinking: bool,
    max_per_domain: int | None,
    max_new_tokens: int,
    batch_size: int,
    baseline_json: Path | None,
) -> dict[str, Any]:
    """Run deterministic greedy evaluation over all 4 sentinel domains."""
    import torch  # noqa: PLC0415

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    t0 = time.time()
    sentinels = _load_sentinels(sentinels_path, max_per_domain=max_per_domain)
    if not sentinels:
        raise ValueError(f"No sentinel items loaded from {sentinels_path}")

    model, tokenizer = _load_model_and_tokenizer(model_or_adapter, template_path)
    stop_token_ids = resolve_stop_token_ids(tokenizer)

    prompts = [
        render_sentinel_prompt(tokenizer, item, enable_thinking=enable_thinking) for item in sentinels
    ]

    raw_outputs: list[str] = []
    input_device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            # Prompts already begin with template-emitted <bos>; do not double-add special tokens.
            encoded = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(input_device)
            prompt_len = encoded["input_ids"].shape[1]
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=stop_token_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            for row_idx in range(generated.shape[0]):
                raw_outputs.append(decode_generation(tokenizer, generated[row_idx, prompt_len:].tolist(), stop_token_ids))

    per_item = score_sentinels(sentinels, raw_outputs)
    return build_report(
        model=model_or_adapter,
        sentinels_path=sentinels_path,
        template_path=template_path,
        enable_thinking=enable_thinking,
        seed=seed,
        max_new_tokens=max_new_tokens,
        elapsed_seconds=time.time() - t0,
        per_item=per_item,
        baseline_report=json.loads(baseline_json.read_text(encoding="utf-8")) if baseline_json is not None else None,
    )


def _parse_bool(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in ("true", "1", "yes"):
        return True
    if lowered in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean ('true' or 'false'), got {value!r}.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Gemma 4 on 4-domain general-capability sentinels.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID, local checkpoint dir, or PEFT adapter dir.")
    parser.add_argument("--sentinels", type=Path, default=DEFAULT_SENTINELS_PATH)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--enable-thinking", type=_parse_bool, default=False)
    parser.add_argument("--max-per-domain", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--baseline-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    report = evaluate_model(
        model_or_adapter=args.model,
        sentinels_path=args.sentinels,
        template_path=args.template,
        seed=args.seed,
        enable_thinking=args.enable_thinking,
        max_per_domain=args.max_per_domain,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        baseline_json=args.baseline_json,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Emit concise summary without dumping per_item outputs.
    compact = {k: v for k, v in report.items() if k != "per_item"}
    sys.stdout.write(json.dumps(compact, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
