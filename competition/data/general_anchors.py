"""Curate permissive 4-domain general-capability SFT anchors and disjoint sentinels for Gemma 4."""

from __future__ import annotations

import os

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import HfApi
from jinja2 import BaseLoader, Environment

# Allow running both as `python3 competition/data/general_anchors.py` and as a package import.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.data.provenance import (  # noqa: E402
    compute_prompt_hash,
    validate_dataset_jsonl,
    validate_license,
    validate_provenance_record,
)

logger = logging.getLogger(__name__)

VERIFIER_VERSION = "wave1c-anchors-v1.0"
GEMMA4_TEMPLATE_PATH = _REPO_ROOT / "jinja-templates" / "gemma4" / "gemma4-reasoning-effort.jinja"
DEFAULT_ANCHORS_OUT = _REPO_ROOT / "data_cache" / "general_anchors" / "anchors_4domains.jsonl"
DEFAULT_SENTINELS_OUT = _REPO_ROOT / "data_cache" / "general_sentinels" / "sentinels_4domains.jsonl"
JACCARD_OVERLAP_THRESHOLD = 0.50

# 24 pure-Python deterministic IFEval instruction verifiers (excludes language:response_language).
SUPPORTED_IFEVAL_INSTRUCTIONS: frozenset[str] = frozenset(
    {
        "punctuation:no_comma",
        "length_constraints:number_words",
        "length_constraints:number_sentences",
        "length_constraints:number_paragraphs",
        "length_constraints:nth_paragraph_first_word",
        "keywords:forbidden_words",
        "keywords:existence",
        "keywords:frequency",
        "keywords:letter_frequency",
        "detectable_format:number_highlighted_sections",
        "detectable_format:title",
        "detectable_format:number_bullet_lists",
        "detectable_format:json_format",
        "detectable_format:multiple_sections",
        "detectable_format:constrained_response",
        "detectable_content:number_placeholders",
        "detectable_content:postscript",
        "change_case:english_lowercase",
        "change_case:english_capital",
        "change_case:capital_word_frequency",
        "startend:quotation",
        "startend:end_checker",
        "combination:repeat_prompt",
        "combination:two_responses",
    }
)

_IF_CONSTRAINT_REGEX = re.compile(
    r"\b("
    r"bullet(?:\s+point)?s?|numbered\s+list|markdown\s+table|json|yaml|csv|xml|"
    r"exactly\s+\d+|at\s+least\s+\d+|no\s+more\s+than\s+\d+|under\s+\d+\s+words|"
    r"in\s+\d+\s+(?:words|sentences|paragraphs|steps|points|items)|"
    r"without\s+using|do\s+not\s+use|format\s+(?:your|the)\s+(?:response|output|answer)|"
    r"concise\s+summary|step-by-step\s+guide|pros\s+and\s+cons|two\s+paragraphs|three\s+paragraphs"
    r")\b",
    re.IGNORECASE,
)

_GSM8K_CALC_ANNOTATION_RE = re.compile(r"<<[^>]*>>")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")

_PARAM_TYPE_MAP: dict[str, str] = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "double": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "set": "array",
    "dict": "object",
    "object": "object",
    "mapping": "object",
    "any": "string",
}

_SYNTHETIC_TOOL_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Retrieve current live weather conditions for a specified city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. Tokyo."},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit."},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "Fetch the real-time market price for a ticker symbol.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "Stock ticker symbol, e.g. NVDA."},
                },
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_flight_prices",
            "description": "Search live airline ticket prices between two airports on a given date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string", "description": "Origin IATA airport code."},
                    "destination": {"type": "string", "description": "Destination IATA airport code."},
                    "date": {"type": "string", "description": "Departure date in YYYY-MM-DD format."},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_order_status",
            "description": "Look up the live shipping status for a customer order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Unique customer order identifier."},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount between two currencies using live exchange rates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Numeric amount to convert."},
                    "from_currency": {"type": "string", "description": "Source ISO 4217 code."},
                    "to_currency": {"type": "string", "description": "Target ISO 4217 code."},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Schedule a new event on the user's calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Event title."},
                    "start_iso": {"type": "string", "description": "Start timestamp in ISO-8601 format."},
                    "duration_minutes": {"type": "integer", "description": "Event duration in minutes."},
                },
                "required": ["title", "start_iso"],
            },
        },
    },
)

# Diverse multi-turn no-tool negative templates (tools are declared, but direct knowledge/reasoning applies).
_NO_TOOL_DIALOGUES: tuple[tuple[tuple[str, str], ...], ...] = (
    (
        (
            "What causes the seasons on Earth?",
            "Earth's seasons are caused by the roughly 23.5-degree axial tilt of its rotational axis relative to its orbital plane around the Sun. As Earth orbits, different hemispheres lean toward or away from the Sun, changing both daylight length and the angle at which sunlight strikes the surface.",
        ),
        (
            "Does Earth's distance from the Sun cause summer in the Northern Hemisphere?",
            "No. In fact, Earth is slightly closer to the Sun (perihelion) in early January, which is winter in the Northern Hemisphere. Axial tilt—not orbital distance—dominates seasonal temperature differences.",
        ),
    ),
    (
        (
            "Explain the difference between a stack and a queue in data structures.",
            "A stack follows Last-In, First-Out (LIFO) ordering: the most recently pushed element is popped first. A queue follows First-In, First-Out (FIFO) ordering: the earliest enqueued element is dequeued first.",
        ),
        (
            "Give one real-world software use case for each.",
            "Stacks are used for function call frames and undo histories in editors. Queues are used for task scheduling, breadth-first search, and buffering messages between asynchronous producers and consumers.",
        ),
    ),
    (
        (
            "What is the difference between precision and recall in binary classification?",
            "Precision is the fraction of predicted positives that are actually positive (TP / (TP + FP)). Recall is the fraction of actual positives that the classifier correctly identifies (TP / (TP + FN)).",
        ),
        (
            "Which one matters more for spam detection versus medical screening?",
            "Spam detection usually prioritizes high precision so legitimate emails are not hidden in spam. Medical screening usually prioritizes high recall to avoid missing true positive cases that need follow-up testing.",
        ),
    ),
    (
        (
            "Why do ships made of steel float even though steel is denser than water?",
            "A steel ship floats because its hollow hull encloses a large volume of air, making the average density of the ship (total mass divided by total displaced volume) lower than the density of water. By Archimedes' principle, it displaces a weight of water equal to its own weight before submerging.",
        ),
        (
            "What happens if the hull fills completely with water?",
            "Once water replaces the trapped air, the ship's average density rises above that of water, the buoyant force can no longer support its weight, and the vessel sinks.",
        ),
    ),
    (
        (
            "Explain what an index does in a relational database.",
            "A database index is an auxiliary data structure—commonly a B-tree or hash table—that maps column values to row locations, allowing lookups and range queries without scanning the entire table.",
        ),
        (
            "What is the main trade-off of adding too many indexes?",
            "Every additional index consumes storage and slows down INSERT, UPDATE, and DELETE operations because the database must maintain each index whenever indexed columns change.",
        ),
    ),
    (
        (
            "What is the difference between HTTP GET and HTTP POST?",
            "HTTP GET requests retrieve a resource and should be safe and idempotent, carrying parameters in the URL query string. HTTP POST submits data in the request body to create a resource or trigger a state-changing operation and is generally not idempotent.",
        ),
        (
            "Why shouldn't sensitive passwords be sent in a GET query string?",
            "Query strings appear in browser history, server access logs, proxy logs, and Referer headers, exposing secrets even when TLS encrypts the connection in transit.",
        ),
    ),
    (
        (
            "Explain the concept of compound interest in plain terms.",
            "Compound interest means interest is calculated not only on the initial principal, but also on the accumulated interest from previous periods. Over long horizons, this produces exponential growth rather than linear growth.",
        ),
        (
            "How does compounding frequency affect the effective annual yield?",
            "More frequent compounding (for example monthly or daily instead of annually) increases the effective annual yield because earned interest starts generating its own interest sooner, approaching continuous compounding e^r - 1 as a limit.",
        ),
    ),
    (
        (
            "What is the role of mitochondria in eukaryotic cells?",
            "Mitochondria generate most of the cell's supply of adenosine triphosphate (ATP) through oxidative phosphorylation, converting chemical energy from nutrients into a usable form for cellular work.",
        ),
        (
            "Why do mitochondria have their own DNA?",
            "According to endosymbiotic theory, mitochondria evolved from free-living aerobic bacteria engulfed by an ancestral eukaryotic cell, retaining a small circular genome of their own.",
        ),
    ),
    (
        (
            "What is the difference between a compiler and an interpreter?",
            "A compiler translates an entire source program into machine code or bytecode ahead of execution, whereas an interpreter reads and executes instructions directly at runtime without producing a standalone native binary first.",
        ),
        (
            "How do JIT compilers combine both ideas?",
            "Just-in-time (JIT) compilers start by interpreting or running bytecode quickly, profile which code paths are hot at runtime, and compile those hot paths into optimized native machine code on the fly.",
        ),
    ),
    (
        (
            "Why is the sky blue during the day and red at sunset?",
            "Air molecules scatter shorter-wavelength blue light much more strongly than longer-wavelength red light (Rayleigh scattering). At midday, scattered blue light arrives from all directions; at sunset, sunlight travels through a much thicker slice of atmosphere, scattering away most blue light and leaving red and orange wavelengths.",
        ),
        (
            "Why do clouds usually look white instead of blue?",
            "Cloud water droplets are much larger than air molecules, so they scatter all visible wavelengths roughly equally (Mie scattering), blending them back into white light.",
        ),
    ),
    (
        (
            "What is the difference between symmetric and asymmetric encryption?",
            "Symmetric encryption uses the same secret key to both encrypt and decrypt data, making it very fast for bulk traffic. Asymmetric encryption uses a mathematically linked public/private key pair, solving key distribution without sharing a secret beforehand.",
        ),
        (
            "How does TLS use both together?",
            "TLS uses asymmetric cryptography during the handshake to authenticate the server and negotiate a shared session key, then switches to fast symmetric encryption (such as AES-GCM or ChaCha20-Poly1305) for the actual data stream.",
        ),
    ),
    (
        (
            "What does big-O notation describe in algorithm analysis?",
            "Big-O notation gives an asymptotic upper bound on how an algorithm's runtime or memory usage grows as the input size n becomes large, ignoring constant factors and lower-order terms.",
        ),
        (
            "Why can an O(n log n) algorithm still be slower than an O(n^2) algorithm on tiny inputs?",
            "Because big-O drops constant factors and lower-order overhead. For small n (such as 10 elements), a tight loop like insertion sort has much lower constant overhead and better cache locality than merge sort.",
        ),
    ),
    (
        (
            "What is the difference between mitosis and meiosis?",
            "Mitosis produces two genetically identical diploid daughter cells for growth and tissue repair. Meiosis involves two rounds of division to produce four genetically distinct haploid gametes for sexual reproduction.",
        ),
        (
            "Where does genetic recombination occur during meiosis?",
            "Crossing over (homologous recombination) occurs during prophase I of meiosis, when homologous chromosomes pair up and exchange segments of DNA.",
        ),
    ),
    (
        (
            "Explain what ACID properties mean for database transactions.",
            "ACID stands for Atomicity (all-or-nothing execution), Consistency (preserving schema invariants), Isolation (concurrent transactions do not corrupt each other), and Durability (committed changes survive crashes).",
        ),
        (
            "How do databases typically achieve durability?",
            "Most relational databases use write-ahead logging (WAL): changes are appended and fsynced to a sequential log on disk before reporting a commit as successful, enabling crash recovery.",
        ),
    ),
    (
        (
            "What is the difference between concurrency and parallelism?",
            "Concurrency is about structuring a program to manage multiple tasks whose lifetimes overlap (even on a single CPU core via interleaving). Parallelism is literally executing multiple computations at the exact same instant across multiple cores or processors.",
        ),
        (
            "Can a program be concurrent without being parallel?",
            "Yes. An asynchronous event loop handling thousands of network sockets on a single CPU core is concurrent because it interleaves I/O-bound tasks, even though only one instruction stream runs at any instant.",
        ),
    ),
    (
        (
            "What is the greenhouse effect?",
            "The greenhouse effect is the natural warming process in which atmospheric gases like water vapor, carbon dioxide, and methane allow incoming shortwave sunlight to reach Earth's surface while absorbing and re-emitting outgoing longwave infrared radiation.",
        ),
        (
            "What would Earth's average temperature be roughly without it?",
            "Without the natural greenhouse effect, Earth's average surface temperature would be around -18 degrees Celsius (0 degrees Fahrenheit) instead of roughly +15 degrees Celsius.",
        ),
    ),
    (
        (
            "Explain the difference between a process and a thread.",
            "A process is an independent execution unit with its own isolated virtual address space and OS resources. Threads live inside a process and share its heap and file descriptors while maintaining separate call stacks and registers.",
        ),
        (
            "Why is context switching between threads generally faster than between processes?",
            "Switching threads in the same process does not require changing page tables or flushing address-space TLB entries, reducing kernel overhead.",
        ),
    ),
    (
        (
            "What is normalization in machine learning feature preprocessing?",
            "Normalization rescales numeric features to a common scale—such as [0, 1] via min-max scaling or zero mean and unit variance via standardization—so features with large raw magnitudes do not dominate distance metrics or gradient updates.",
        ),
        (
            "Why should scaling parameters be fit only on the training split?",
            "Fitting mean/variance or min/max on the full dataset leaks distributional information from the validation or test set into training, inflating evaluation estimates.",
        ),
    ),
    (
        (
            "What is the difference between a law and a theory in science?",
            "A scientific law concisely describes a consistent observed relationship or pattern in nature (often mathematically), whereas a scientific theory provides a well-substantiated explanatory framework explaining why and how phenomena occur.",
        ),
        (
            "Does a theory eventually become a law once proven?",
            "No. Theories and laws serve different roles in science; a theory never graduates into a law because laws describe what happens while theories explain the underlying mechanism.",
        ),
    ),
    (
        (
            "What is the difference between TCP and UDP?",
            "TCP is connection-oriented and guarantees reliable, in-order, congestion-controlled byte delivery through handshakes and retransmissions. UDP is connectionless and sends independent datagrams with minimal overhead and no delivery or ordering guarantees.",
        ),
        (
            "Why do real-time voice and video calls often prefer UDP?",
            "In live media, waiting for TCP retransmissions of lost packets introduces stalling latency; it is better to drop a late frame and keep playing fresh audio or video smoothly.",
        ),
    ),
    (
        (
            "What is a hash collision and why is it unavoidable for fixed-size hashes?",
            "A hash collision happens when two distinct inputs produce the same hash digest. By the pigeonhole principle, mapping an unbounded set of possible inputs onto a finite set of fixed-length bit strings guarantees collisions exist.",
        ),
        (
            "How do hash tables handle collisions in practice?",
            "Common strategies are separate chaining (storing colliding entries in a linked list or bucket at that slot) and open addressing (probing other slots in the array via linear, quadratic, or double hashing).",
        ),
    ),
    (
        (
            "Explain the difference between volatile and non-volatile computer memory.",
            "Volatile memory (such as DRAM and SRAM) loses its stored data as soon as power is removed, whereas non-volatile memory (such as NAND flash SSDs and ROM) retains data without power.",
        ),
        (
            "Why do computers still use volatile RAM instead of running everything directly from SSDs?",
            "DRAM offers orders-of-magnitude lower access latency, higher bandwidth, and far greater write endurance than NAND flash, which would quickly wear out under CPU working-set writes.",
        ),
    ),
    (
        (
            "What is the difference between supervised and unsupervised learning?",
            "Supervised learning trains models on labeled input-output pairs to predict targets on unseen data. Unsupervised learning discovers latent structure—such as clusters, manifolds, or densities—directly from unlabeled inputs.",
        ),
        (
            "Where does self-supervised learning fit?",
            "Self-supervised learning creates supervision signals automatically from the unlabeled data itself—such as next-token prediction in language models—combining the scalability of unlabeled data with supervised optimization objectives.",
        ),
    ),
    (
        (
            "Why does ice float on liquid water?",
            "When water freezes, hydrogen bonds lock water molecules into an open hexagonal crystal lattice that holds them farther apart than in liquid water, making solid ice about 9% less dense than liquid water.",
        ),
        (
            "Why is this property ecologically important for lakes in winter?",
            "Because ice forms an insulating layer on top rather than sinking from the bottom up, liquid water persists underneath so aquatic organisms can survive winter.",
        ),
    ),
    (
        (
            "What is the difference between git merge and git rebase?",
            "git merge combines two branch histories by creating a new merge commit with two parents, preserving the exact branching topology. git rebase replays commits from one branch onto a new base commit, producing a linear history with new commit hashes.",
        ),
        (
            "Why is rebasing shared public branches discouraged?",
            "Because rebasing rewrites commit hashes, collaborators who based work on the old commits face divergent histories and messy conflict resolution.",
        ),
    ),
)

# Multi-turn follow-up phrasing variations to generate 75 unique multi-turn no-tool dialogues deterministically.
_NO_TOOL_SYSTEM_PROMPTS: tuple[str, ...] = (
    "You are a helpful assistant. Use the provided tools only when live external lookup or action is genuinely required; otherwise answer directly.",
    "You are a knowledgeable assistant with optional tools. Answer conceptual and general-knowledge questions directly without invoking tools.",
    "You are a concise, accurate assistant. Only call a tool when the user asks for real-time data or actions supported by your declared tools.",
)

_NO_TOOL_FOLLOWUP_WRAPPERS: tuple[tuple[str, str], ...] = (
    ("", ""),
    ("Quick conceptual question: ", "Follow-up: "),
    ("In plain terms, ", "And to build on that: "),
)


def _normalize_text_for_overlap(text: str) -> str:
    return " ".join(_WORD_TOKEN_RE.findall(text.lower()))


def _word_set(text: str) -> set[str]:
    return set(_WORD_TOKEN_RE.findall(text.lower()))


def _word_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _first_user_prompt(messages: list[dict[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") == "user" and isinstance(msg.get("content"), str):
            return msg["content"]
    return ""


def _build_jinja_renderer() -> Any:
    template_text = GEMMA4_TEMPLATE_PATH.read_text(encoding="utf-8")
    env = Environment(loader=BaseLoader())

    def _raise_exception(message: str) -> None:
        raise ValueError(message)

    env.globals["raise_exception"] = _raise_exception
    return env.from_string(template_text)


def _render_gemma4_template(
    compiled_template: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    enable_thinking: bool = False,
    add_generation_prompt: bool = False,
) -> str:
    # Gemma 4 template requires mapping arguments on tool_calls; parse OpenAI wire-form JSON strings first.
    template_messages: list[dict[str, Any]] = []
    for msg in messages:
        copied = dict(msg)
        if copied.get("tool_calls"):
            parsed_calls = []
            for tc in copied["tool_calls"]:
                fn = dict(tc["function"])
                args = fn.get("arguments")
                if isinstance(args, str):
                    fn["arguments"] = json.loads(args) if args.strip() else {}
                parsed_calls.append({**tc, "function": fn})
            copied["tool_calls"] = parsed_calls
        template_messages.append(copied)
    return compiled_template.render(
        messages=template_messages,
        tools=tools,
        bos_token="<bos>",
        enable_thinking=enable_thinking,
        add_generation_prompt=add_generation_prompt,
    )


def _normalize_param_type(raw_type: Any) -> str:
    if not isinstance(raw_type, str) or not raw_type.strip():
        return "string"
    cleaned = raw_type.strip().lower()
    if cleaned in _PARAM_TYPE_MAP:
        return _PARAM_TYPE_MAP[cleaned]
    # Handle annotations like "List[str]", "Optional[int]", "int, optional", "str, default='x'"
    head = re.split(r"[\[\(,\s]", cleaned, maxsplit=1)[0]
    if head in ("optional", "union") and "[" in cleaned:
        inner = cleaned.split("[", 1)[1].split("]", 1)[0].split(",", 1)[0].strip()
        return _normalize_param_type(inner)
    return _PARAM_TYPE_MAP.get(head, "string")


def _normalize_property_schema(prop: Any) -> dict[str, Any]:
    if not isinstance(prop, dict):
        return {"type": "string", "description": str(prop)}
    norm_type = _normalize_param_type(prop.get("type", "string"))
    out: dict[str, Any] = {"type": norm_type}
    desc = prop.get("description")
    if isinstance(desc, str) and desc.strip():
        out["description"] = desc.strip()
    if norm_type == "string" and isinstance(prop.get("enum"), list) and prop["enum"]:
        out["enum"] = [str(v) for v in prop["enum"]]
    elif norm_type == "array":
        items = prop.get("items")
        if isinstance(items, dict) and items:
            out["items"] = _normalize_property_schema(items)
        else:
            out["items"] = {"type": "string"}
    elif norm_type == "object":
        sub_props = prop.get("properties")
        if isinstance(sub_props, dict) and sub_props:
            out["properties"] = {str(k): _normalize_property_schema(v) for k, v in sub_props.items() if str(k).strip()}
            if isinstance(prop.get("required"), list):
                out["required"] = [str(r) for r in prop["required"] if str(r) in out["properties"]]
    return out


def _normalize_openai_tool(raw_tool: dict[str, Any]) -> dict[str, Any] | None:
    """Convert either OpenAI-style or xLAM/APIGen flat tool dicts to canonical OpenAI tool schema."""
    if not isinstance(raw_tool, dict):
        return None
    fn = (
        raw_tool.get("function")
        if raw_tool.get("type") == "function" and isinstance(raw_tool.get("function"), dict)
        else raw_tool
    )
    name = fn.get("name")
    if not isinstance(name, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_.\-]*$", name.strip()):
        return None
    name = name.strip()
    description = str(fn.get("description") or "").strip() or f"Invoke {name}."

    raw_params = fn.get("parameters")
    properties: dict[str, Any] = {}
    required: list[str] = []

    if isinstance(raw_params, dict):
        if "properties" in raw_params and isinstance(raw_params["properties"], dict):
            for k, v in raw_params["properties"].items():
                if isinstance(k, str) and k.strip():
                    properties[k.strip()] = _normalize_property_schema(v)
            if isinstance(raw_params.get("required"), list):
                required = [str(r) for r in raw_params["required"] if str(r) in properties]
        else:
            # APIGen / xLAM flat parameter dict: {param_name: {description, type, default}}
            for k, v in raw_params.items():
                if k in ("type", "required", "additionalProperties", "$schema") and not isinstance(v, dict):
                    continue
                if isinstance(k, str) and k.strip() and isinstance(v, dict):
                    properties[k.strip()] = _normalize_property_schema(v)
                    raw_t = str(v.get("type", "")).lower()
                    if "default" not in v and "optional" not in raw_t:
                        required.append(k.strip())

    params_obj: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        params_obj["required"] = required

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params_obj,
        },
    }


def _extract_json_objects_from_text(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    length = len(text)
    while idx < length:
        brace = text.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = brace + 1
    return objs


def _parse_glaive_function_call(raw_call: str) -> tuple[str, dict[str, Any]] | None:
    """Parse Glaive `<functioncall> {"name": ..., "arguments": '...'}` into `(name, args_dict)`."""
    body = raw_call.strip()
    if not body.startswith("{"):
        brace = body.find("{")
        if brace == -1:
            return None
        body = body[brace:]
    # Glaive frequently wraps the JSON arguments string in single quotes inside JSON: "arguments": '{...}'
    patched = re.sub(
        r'"arguments"\s*:\s*\'(.*?)\'\s*\}',
        lambda m: '"arguments": ' + json.dumps(m.group(1)) + "}",
        body,
        flags=re.DOTALL,
    )
    try:
        parsed = json.loads(patched)
    except json.JSONDecodeError:
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, dict):
        return None
    name = parsed.get("name")
    args = parsed.get("arguments", {})
    if not isinstance(name, str) or not name.strip():
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return None
    if not isinstance(args, dict):
        return None
    return name.strip(), args


def _parse_glaive_row(row: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool] | None:
    """Parse one `glaiveai/glaive-function-calling-v2` row into `(messages, tools, has_tool_call)`."""
    system_raw = row.get("system") or ""
    chat_raw = row.get("chat") or ""
    if "no access to functions" in system_raw.lower():
        return None
    raw_tools = _extract_json_objects_from_text(system_raw)
    if not raw_tools:
        return None
    tools: list[dict[str, Any]] = []
    tool_names: set[str] = set()
    for rt in raw_tools:
        norm = _normalize_openai_tool(rt)
        if norm is not None and norm["function"]["name"] not in tool_names:
            tools.append(norm)
            tool_names.add(norm["function"]["name"])
    if not tools:
        return None

    # Split chat by turn markers.
    parts = re.split(r"(?:^|\n)(USER:|ASSISTANT:|FUNCTION RESPONSE:)\s*", chat_raw.strip())
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a helpful assistant with access to functions. Use them only when needed.",
        }
    ]
    call_counter = 0
    last_call_id: str | None = None
    last_call_name: str | None = None
    has_tool_call = False

    idx = 1
    while idx + 1 < len(parts):
        marker = parts[idx].strip()
        text = parts[idx + 1].replace("<|endoftext|>", "").strip()
        idx += 2
        if not text:
            continue
        if marker == "USER:":
            messages.append({"role": "user", "content": text})
            last_call_id = None
            last_call_name = None
        elif marker == "ASSISTANT:":
            if "<functioncall>" in text:
                before, after = text.split("<functioncall>", 1)
                parsed_fc = _parse_glaive_function_call(after)
                if parsed_fc is None:
                    return None
                fname, fargs = parsed_fc
                if fname not in tool_names:
                    return None
                call_id = f"call_{call_counter}"
                call_counter += 1
                last_call_id = call_id
                last_call_name = fname
                has_tool_call = True
                messages.append(
                    {
                        "role": "assistant",
                        "content": before.strip(),
                        "tool_calls": [
                            {
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": fname,
                                    "arguments": json.dumps(fargs, ensure_ascii=False, sort_keys=True),
                                },
                            }
                        ],
                    }
                )
            else:
                messages.append({"role": "assistant", "content": text})
        elif marker == "FUNCTION RESPONSE:":
            if last_call_id is None or last_call_name is None:
                return None
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": last_call_id,
                    "name": last_call_name,
                    "content": text,
                }
            )
            last_call_id = None
            last_call_name = None

    if len(messages) < 3 or messages[1]["role"] != "user" or messages[-1]["role"] != "assistant":
        return None
    return messages, tools, has_tool_call


def _fetch_dataset_meta(api: HfApi, repo_id: str, expected_license: str) -> tuple[str, str]:
    """Fetch pinned HF commit SHA and verify repo license is in allowlist."""
    info = api.dataset_info(repo_id)
    if info.gated:
        raise RuntimeError(f"Dataset {repo_id!r} is gated ({info.gated}); only public ungated datasets are allowed.")
    card_lic = getattr(info.card_data, "license", None) if info.card_data else None
    raw_lic = card_lic[0] if isinstance(card_lic, list) and card_lic else (card_lic or expected_license)
    validated_lic = validate_license(raw_lic)
    if validated_lic != validate_license(expected_license):
        raise RuntimeError(
            f"Dataset {repo_id!r} license mismatch: expected {expected_license!r}, hub reports {raw_lic!r}."
        )
    return info.sha, validated_lic


def _make_anchor_row(
    *,
    domain: str,
    candidate_id: str,
    source_dataset: str,
    source_revision: str,
    source_license: str,
    split: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    teacher_service: str | None = None,
    teacher_model: str | None = None,
) -> dict[str, Any]:
    prompt_text = _first_user_prompt(messages)
    provenance = validate_provenance_record(
        {
            "candidate_id": candidate_id,
            "source_dataset": source_dataset,
            "source_revision": source_revision,
            "source_license": source_license,
            "graph_family_id": f"general_{domain}",
            "split": split,
            "teacher_service": teacher_service,
            "teacher_model": teacher_model,
            "prompt_hash": compute_prompt_hash(prompt_text),
            "verifier_version": VERIFIER_VERSION,
            "compile_ok": None,
            "correct_4dist": None,
            "speedup_tf32_median": None,
            "speedup_iqr": None,
            "mem_ratio": None,
            "wc_verdict": "anchor_verified",
            "retention_reason": f"general_anchor_{domain}",
        }
    )
    # Keep `tools` as JSON string (or None) so PyArrow/HF datasets never suffers struct-union corruption across tools.
    tools_serialized = json.dumps(tools, ensure_ascii=False) if tools is not None else None
    return {
        "messages": messages,
        "tools": tools_serialized,
        "domain": domain,
        "provenance": provenance,
    }


def _build_if_anchors(
    api: HfApi,
    target_count: int,
    rng: random.Random,
    sentinel_hashes: set[str],
    sentinel_word_sets: list[set[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    half = target_count // 2

    # Part A: nvidia/Nemotron-Instruction-Following-Chat-v1 (structured_outputs, CC-BY-4.0)
    nem_repo = "nvidia/Nemotron-Instruction-Following-Chat-v1"
    nem_sha, nem_lic = _fetch_dataset_meta(api, nem_repo, "CC-BY-4.0")
    nem_stream = load_dataset(nem_repo, split="structured_outputs", streaming=True)
    nem_candidates: list[list[dict[str, Any]]] = []
    for raw in nem_stream:
        row_lic = str(raw.get("license") or "").strip().lower()
        if row_lic != "cc-by-4.0":
            continue
        msgs = raw.get("messages") or []
        clean_msgs: list[dict[str, Any]] = []
        valid = True
        for m in msgs:
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if role == "system" and not content:
                continue
            if role not in ("system", "user", "assistant") or not content:
                valid = False
                break
            if "<think>" in content or "</think>" in content:
                valid = False
                break
            clean_msgs.append({"role": role, "content": content})
        if not valid or len(clean_msgs) < 2 or clean_msgs[-1]["role"] != "assistant":
            continue
        user_text = _first_user_prompt(clean_msgs)
        if not user_text or len(user_text) > 3500 or len(clean_msgs[-1]["content"]) > 4000:
            continue
        ph = compute_prompt_hash(user_text)
        if ph in seen_hashes or ph in sentinel_hashes:
            continue
        ws = _word_set(user_text)
        if any(_word_jaccard(ws, sws) >= JACCARD_OVERLAP_THRESHOLD for sws in sentinel_word_sets):
            continue
        seen_hashes.add(ph)
        nem_candidates.append(clean_msgs)
        if len(nem_candidates) >= half * 3:
            break

    rng.shuffle(nem_candidates)
    for idx, msgs in enumerate(nem_candidates[:half]):
        rows.append(
            _make_anchor_row(
                domain="if",
                candidate_id=f"anchor_if_nemotron_{idx:04d}",
                source_dataset=f"{nem_repo}:structured_outputs",
                source_revision=nem_sha,
                source_license=nem_lic,
                split="train",
                messages=msgs,
            )
        )

    # Part B: HuggingFaceH4/ultrachat_200k (train_sft, MIT) filtered for explicit constraint/formatting prompts
    uc_repo = "HuggingFaceH4/ultrachat_200k"
    uc_sha, uc_lic = _fetch_dataset_meta(api, uc_repo, "MIT")
    uc_stream = load_dataset(uc_repo, split="train_sft", streaming=True)
    need = target_count - len(rows)
    uc_candidates: list[list[dict[str, Any]]] = []
    for raw in uc_stream:
        msgs = raw.get("messages") or []
        if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
            continue
        user_text = (msgs[0].get("content") or "").strip()
        if not user_text or len(user_text) < 40 or len(user_text) > 2500:
            continue
        if not _IF_CONSTRAINT_REGEX.search(user_text):
            continue
        clean_msgs = []
        ok = True
        for m in msgs[:4]:  # keep 1-2 clean turns
            r = m.get("role")
            c = (m.get("content") or "").strip()
            if r not in ("user", "assistant") or not c or len(c) > 4000:
                ok = False
                break
            clean_msgs.append({"role": r, "content": c})
        if not ok or len(clean_msgs) < 2 or clean_msgs[-1]["role"] != "assistant":
            continue
        ph = compute_prompt_hash(user_text)
        if ph in seen_hashes or ph in sentinel_hashes:
            continue
        ws = _word_set(user_text)
        if any(_word_jaccard(ws, sws) >= JACCARD_OVERLAP_THRESHOLD for sws in sentinel_word_sets):
            continue
        seen_hashes.add(ph)
        uc_candidates.append(clean_msgs)
        if len(uc_candidates) >= need * 3:
            break

    rng.shuffle(uc_candidates)
    for idx, msgs in enumerate(uc_candidates[:need]):
        rows.append(
            _make_anchor_row(
                domain="if",
                candidate_id=f"anchor_if_ultrachat_{idx:04d}",
                source_dataset=f"{uc_repo}@train_sft",
                source_revision=uc_sha,
                source_license=uc_lic,
                split="train",
                messages=msgs,
            )
        )

    if len(rows) != target_count:
        raise RuntimeError(f"Expected {target_count} IF anchor rows, collected {len(rows)}.")
    return rows


def _build_knowledge_anchors(
    api: HfApi,
    target_count: int,
    rng: random.Random,
    sentinel_hashes: set[str],
    sentinel_word_sets: list[set[str]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    qasc_target = int(target_count * 0.6)

    # Part A: allenai/qasc (train, CC-BY-4.0) with grounded scientific reasoning facts
    qasc_repo = "allenai/qasc"
    qasc_sha, qasc_lic = _fetch_dataset_meta(api, qasc_repo, "CC-BY-4.0")
    qasc_ds = load_dataset(qasc_repo, split="train")
    qasc_indices = list(range(len(qasc_ds)))
    rng.shuffle(qasc_indices)
    for idx in qasc_indices:
        if len(rows) >= qasc_target:
            break
        raw = qasc_ds[idx]
        question = (raw.get("question") or "").strip()
        labels = raw["choices"]["label"]
        texts = raw["choices"]["text"]
        ans_key = (raw.get("answerKey") or "").strip()
        if not question or ans_key not in labels:
            continue
        ans_text = texts[labels.index(ans_key)].strip()
        fact1 = (raw.get("fact1") or "").strip().rstrip(".")
        fact2 = (raw.get("fact2") or "").strip().rstrip(".")
        combined = (raw.get("combinedfact") or "").strip().rstrip(".")
        if not ans_text or not combined:
            continue
        options_block = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
        user_content = f"Answer the following science question by selecting the best option.\n\nQuestion: {question}\n{options_block}"
        ph = compute_prompt_hash(user_content)
        if ph in seen_hashes or ph in sentinel_hashes:
            continue
        ws = _word_set(question)
        if any(_word_jaccard(ws, sws) >= JACCARD_OVERLAP_THRESHOLD for sws in sentinel_word_sets):
            continue
        seen_hashes.add(ph)
        explanation_parts = [p for p in (fact1, fact2) if p]
        reasoning = (
            ". ".join(explanation_parts) + f". Therefore, {combined.lower()}." if explanation_parts else f"{combined}."
        )
        assistant_content = f"{reasoning}\n\nAnswer: {ans_key} ({ans_text})"
        rows.append(
            _make_anchor_row(
                domain="knowledge",
                candidate_id=f"anchor_knowledge_qasc_{len(rows):04d}",
                source_dataset=f"{qasc_repo}@train",
                source_revision=qasc_sha,
                source_license=qasc_lic,
                split="train",
                messages=[
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
            )
        )

    # Part B: allenai/ai2_arc (ARC-Challenge@train, CC-BY-SA-4.0)
    arc_repo = "allenai/ai2_arc"
    arc_sha, arc_lic = _fetch_dataset_meta(api, arc_repo, "CC-BY-SA-4.0")
    arc_ds = load_dataset(arc_repo, "ARC-Challenge", split="train")
    arc_indices = list(range(len(arc_ds)))
    rng.shuffle(arc_indices)
    for idx in arc_indices:
        if len(rows) >= target_count:
            break
        raw = arc_ds[idx]
        question = (raw.get("question") or "").strip()
        labels = raw["choices"]["label"]
        texts = raw["choices"]["text"]
        ans_key = (raw.get("answerKey") or "").strip()
        if not question or ans_key not in labels:
            continue
        ans_text = texts[labels.index(ans_key)].strip()
        options_block = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts, strict=True))
        user_content = (
            f"Answer the following multiple-choice science question.\n\nQuestion: {question}\n{options_block}"
        )
        ph = compute_prompt_hash(user_content)
        if ph in seen_hashes or ph in sentinel_hashes:
            continue
        ws = _word_set(question)
        if any(_word_jaccard(ws, sws) >= JACCARD_OVERLAP_THRESHOLD for sws in sentinel_word_sets):
            continue
        seen_hashes.add(ph)
        assistant_content = f"The correct answer is {ans_key}: {ans_text}.\n\nAnswer: {ans_key}"
        rows.append(
            _make_anchor_row(
                domain="knowledge",
                candidate_id=f"anchor_knowledge_arc_{len(rows):04d}",
                source_dataset=f"{arc_repo}:ARC-Challenge@train",
                source_revision=arc_sha,
                source_license=arc_lic,
                split="train",
                messages=[
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ],
            )
        )

    if len(rows) != target_count:
        raise RuntimeError(f"Expected {target_count} knowledge anchor rows, collected {len(rows)}.")
    return rows


def _clean_gsm8k_answer(raw_answer: str) -> tuple[str, str] | None:
    if "####" not in raw_answer:
        return None
    steps_part, final_part = raw_answer.rsplit("####", 1)
    final_ans = final_part.strip()
    if not final_ans:
        return None
    cleaned_steps = _GSM8K_CALC_ANNOTATION_RE.sub("", steps_part).strip()
    formatted = f"{cleaned_steps}\n\n#### {final_ans}"
    return formatted, final_ans


def _build_math_anchors(
    api: HfApi,
    target_count: int,
    rng: random.Random,
    sentinel_hashes: set[str],
    sentinel_word_sets: list[set[str]],
) -> list[dict[str, Any]]:
    repo = "openai/gsm8k"
    sha, lic = _fetch_dataset_meta(api, repo, "MIT")
    ds = load_dataset(repo, "main", split="train")
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for idx in indices:
        if len(rows) >= target_count:
            break
        raw = ds[idx]
        question = (raw.get("question") or "").strip()
        cleaned = _clean_gsm8k_answer(raw.get("answer") or "")
        if not question or cleaned is None:
            continue
        formatted_ans, _ = cleaned
        user_content = (
            f"Solve the following math problem step by step and end with `#### <final answer>`.\n\n{question}"
        )
        ph = compute_prompt_hash(user_content)
        if ph in seen_hashes or ph in sentinel_hashes:
            continue
        ws = _word_set(question)
        if any(_word_jaccard(ws, sws) >= JACCARD_OVERLAP_THRESHOLD for sws in sentinel_word_sets):
            continue
        seen_hashes.add(ph)
        rows.append(
            _make_anchor_row(
                domain="math",
                candidate_id=f"anchor_math_gsm8k_{len(rows):04d}",
                source_dataset=f"{repo}:main@train",
                source_revision=sha,
                source_license=lic,
                split="train",
                messages=[
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": formatted_ans},
                ],
            )
        )

    if len(rows) != target_count:
        raise RuntimeError(f"Expected {target_count} math anchor rows, collected {len(rows)}.")
    return rows


def _build_synthetic_no_tool_rows(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Build synthetic multi-turn no-tool negative rows where declared tools must NOT be called."""
    combos: list[tuple[int, int]] = []
    for d_idx in range(len(_NO_TOOL_DIALOGUES)):
        for w_idx in range(len(_NO_TOOL_FOLLOWUP_WRAPPERS)):
            combos.append((d_idx, w_idx))
    rng.shuffle(combos)

    rows: list[dict[str, Any]] = []
    for idx in range(count):
        d_idx, w_idx = combos[idx % len(combos)]
        turns = _NO_TOOL_DIALOGUES[d_idx]
        p1, p2 = _NO_TOOL_FOLLOWUP_WRAPPERS[w_idx]
        sys_prompt = _NO_TOOL_SYSTEM_PROMPTS[idx % len(_NO_TOOL_SYSTEM_PROMPTS)]
        # Attach 2-3 real declared tools that are unrelated to the conceptual multi-turn dialogue.
        tools_subset = rng.sample(list(_SYNTHETIC_TOOL_CATALOG), k=rng.choice([2, 3]))
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        for t_idx, (u_text, a_text) in enumerate(turns):
            prefix = p1 if t_idx == 0 else p2
            content = f"{prefix}{u_text[0].lower() + u_text[1:]}" if prefix.endswith(", ") else f"{prefix}{u_text}"
            messages.append({"role": "user", "content": content})
            messages.append({"role": "assistant", "content": a_text})
        rows.append(
            _make_anchor_row(
                domain="tool",
                candidate_id=f"anchor_tool_notool_synth_{idx:04d}",
                source_dataset="halo-competition/synthetic-multiturn-no-tool",
                source_revision="v1.0.0",
                source_license="Apache-2.0",
                split="train",
                messages=messages,
                tools=tools_subset,
                teacher_service="deterministic_template",
                teacher_model=None,
            )
        )
    return rows


def _build_tool_anchors(
    api: HfApi,
    target_count: int,
    rng: random.Random,
    compiled_template: Any,
    sentinel_hashes: set[str],
    sentinel_word_sets: list[set[str]],
) -> list[dict[str, Any]]:
    # 70% multi-turn tool calls from glaive-function-calling-v2 (Apache-2.0),
    # 15% natural no-tool negatives from glaive-function-calling-v2 (Apache-2.0),
    # 15% synthetic multi-turn no-tool negatives (Apache-2.0).
    pos_target = int(target_count * 0.70)
    glaive_neg_target = int(target_count * 0.15)
    synth_neg_target = target_count - pos_target - glaive_neg_target

    repo = "glaiveai/glaive-function-calling-v2"
    sha, lic = _fetch_dataset_meta(api, repo, "Apache-2.0")
    stream = load_dataset(repo, split="train", streaming=True)

    pos_pool: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    neg_pool: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    seen_hashes: set[str] = set()

    for raw in stream:
        if len(pos_pool) >= pos_target * 3 and len(neg_pool) >= glaive_neg_target * 3:
            break
        parsed = _parse_glaive_row(raw)
        if parsed is None:
            continue
        messages, tools, has_tool_call = parsed
        user_text = _first_user_prompt(messages)
        if not user_text or len(user_text) > 2000:
            continue
        ph = compute_prompt_hash(user_text)
        if ph in seen_hashes or ph in sentinel_hashes:
            continue
        ws = _word_set(user_text)
        if any(_word_jaccard(ws, sws) >= JACCARD_OVERLAP_THRESHOLD for sws in sentinel_word_sets):
            continue
        # Verify the row renders cleanly through Gemma 4's pinned template before keeping.
        try:
            rendered = _render_gemma4_template(compiled_template, messages, tools, enable_thinking=False)
        except Exception:
            continue
        if has_tool_call and "<|tool_call>call:" not in rendered:
            continue
        if not has_tool_call and "<|tool_call>" in rendered:
            continue

        seen_hashes.add(ph)
        if has_tool_call and len(pos_pool) < pos_target * 3:
            pos_pool.append((messages, tools))
        elif not has_tool_call and len(neg_pool) < glaive_neg_target * 3:
            neg_pool.append((messages, tools))

    rng.shuffle(pos_pool)
    rng.shuffle(neg_pool)
    if len(pos_pool) < pos_target or len(neg_pool) < glaive_neg_target:
        raise RuntimeError(
            f"Insufficient Glaive tool rows: pos={len(pos_pool)}/{pos_target}, neg={len(neg_pool)}/{glaive_neg_target}."
        )

    rows: list[dict[str, Any]] = []
    for idx, (messages, tools) in enumerate(pos_pool[:pos_target]):
        rows.append(
            _make_anchor_row(
                domain="tool",
                candidate_id=f"anchor_tool_glaive_call_{idx:04d}",
                source_dataset=f"{repo}@train",
                source_revision=sha,
                source_license=lic,
                split="train",
                messages=messages,
                tools=tools,
            )
        )
    for idx, (messages, tools) in enumerate(neg_pool[:glaive_neg_target]):
        rows.append(
            _make_anchor_row(
                domain="tool",
                candidate_id=f"anchor_tool_glaive_notool_{idx:04d}",
                source_dataset=f"{repo}@train",
                source_revision=sha,
                source_license=lic,
                split="train",
                messages=messages,
                tools=tools,
            )
        )
    rows.extend(_build_synthetic_no_tool_rows(synth_neg_target, rng))
    return rows


def _build_sentinels(
    api: HfApi,
    per_domain: int,
    rng: random.Random,
    compiled_template: Any,
) -> list[dict[str, Any]]:
    sentinels: list[dict[str, Any]] = []

    # 1. IF Sentinels: google/IFEval (Apache-2.0) filtered to 24 deterministic pure-Python constraints
    if_repo = "google/IFEval"
    if_sha, if_lic = _fetch_dataset_meta(api, if_repo, "Apache-2.0")
    if_ds = load_dataset(if_repo, split="train")
    eligible_if = [
        raw
        for raw in if_ds
        if raw.get("instruction_id_list")
        and all(iid in SUPPORTED_IFEVAL_INSTRUCTIONS for iid in raw["instruction_id_list"])
    ]
    rng.shuffle(eligible_if)
    for idx, raw in enumerate(eligible_if[:per_domain]):
        prompt = raw["prompt"].strip()
        cleaned_kwargs = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in raw["kwargs"]]
        sentinels.append(
            {
                "sentinel_id": f"sentinel_if_{idx:04d}",
                "domain": "if",
                "source_dataset": f"{if_repo}@train",
                "source_revision": if_sha,
                "source_license": if_lic,
                "prompt_hash": compute_prompt_hash(prompt),
                "messages": [{"role": "user", "content": prompt}],
                "tools": None,
                "reference": {
                    "key": raw["key"],
                    "instruction_id_list": list(raw["instruction_id_list"]),
                    "kwargs": cleaned_kwargs,
                },
            }
        )

    # 2. Knowledge Sentinels: cais/mmlu:all@test (MIT), stratified across subjects
    mmlu_repo = "cais/mmlu"
    mmlu_sha, mmlu_lic = _fetch_dataset_meta(api, mmlu_repo, "MIT")
    mmlu_ds = load_dataset(mmlu_repo, "all", split="test")
    by_subject: dict[str, list[int]] = {}
    for idx, subj in enumerate(mmlu_ds["subject"]):
        by_subject.setdefault(subj, []).append(idx)
    subjects = sorted(by_subject.keys())
    rng.shuffle(subjects)
    chosen_mmlu_indices: list[int] = []
    round_idx = 0
    while len(chosen_mmlu_indices) < per_domain:
        for subj in subjects:
            pool = by_subject[subj]
            if round_idx < len(pool):
                chosen_mmlu_indices.append(pool[round_idx])
                if len(chosen_mmlu_indices) >= per_domain:
                    break
        round_idx += 1

    letters = ("A", "B", "C", "D")
    for idx, row_i in enumerate(chosen_mmlu_indices):
        raw = mmlu_ds[row_i]
        question = raw["question"].strip()
        choices = raw["choices"]
        ans_letter = letters[int(raw["answer"])]
        options_block = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(letters, choices, strict=True))
        user_prompt = (
            "Answer the following multiple-choice question. Respond with the single letter "
            "(A, B, C, or D) of the best answer on the final line as `Answer: <LETTER>`.\n\n"
            f"Question: {question}\n{options_block}"
        )
        sentinels.append(
            {
                "sentinel_id": f"sentinel_knowledge_{idx:04d}",
                "domain": "knowledge",
                "source_dataset": f"{mmlu_repo}:all@test",
                "source_revision": mmlu_sha,
                "source_license": mmlu_lic,
                "prompt_hash": compute_prompt_hash(question),
                "messages": [{"role": "user", "content": user_prompt}],
                "tools": None,
                "reference": {
                    "subject": raw["subject"],
                    "answer_letter": ans_letter,
                    "answer_text": choices[int(raw["answer"])],
                    "raw_question": question,
                },
            }
        )

    # 3. Math Sentinels: openai/gsm8k:main@test (MIT)
    math_repo = "openai/gsm8k"
    math_sha, math_lic = _fetch_dataset_meta(api, math_repo, "MIT")
    math_ds = load_dataset(math_repo, "main", split="test")
    math_indices = list(range(len(math_ds)))
    rng.shuffle(math_indices)
    math_added = 0
    for row_i in math_indices:
        if math_added >= per_domain:
            break
        raw = math_ds[row_i]
        question = raw["question"].strip()
        cleaned = _clean_gsm8k_answer(raw["answer"])
        if cleaned is None:
            continue
        _, final_ans = cleaned
        user_prompt = (
            "Solve the following math problem step by step and write your final numeric answer "
            "on the last line as `#### <number>`.\n\n"
            f"{question}"
        )
        sentinels.append(
            {
                "sentinel_id": f"sentinel_math_{math_added:04d}",
                "domain": "math",
                "source_dataset": f"{math_repo}:main@test",
                "source_revision": math_sha,
                "source_license": math_lic,
                "prompt_hash": compute_prompt_hash(question),
                "messages": [{"role": "user", "content": user_prompt}],
                "tools": None,
                "reference": {
                    "answer": final_ans,
                    "raw_question": question,
                },
            }
        )
        math_added += 1

    # 4. Tool Sentinels: 2/3 positive calls from argilla/apigen-function-calling (CC-BY-4.0)
    #    + 1/3 no-tool negatives from madeagents/xlam-irrelevance-7.5k (CC-BY-4.0)
    pos_tool_target = (per_domain * 2) // 3
    neg_tool_target = per_domain - pos_tool_target

    apigen_repo = "argilla/apigen-function-calling"
    apigen_sha, apigen_lic = _fetch_dataset_meta(api, apigen_repo, "CC-BY-4.0")
    apigen_stream = load_dataset(apigen_repo, split="train", streaming=True)
    apigen_pool: list[dict[str, Any]] = []
    for raw in apigen_stream:
        if len(apigen_pool) >= pos_tool_target * 4:
            break
        model_name = str(raw.get("model_name") or "").lower()
        if "mistral" in model_name:
            continue
        query = (raw.get("query") or "").strip()
        try:
            raw_tools = json.loads(raw["tools"])
            raw_answers = json.loads(raw["answers"])
        except (TypeError, json.JSONDecodeError):
            continue
        if not query or not isinstance(raw_tools, list) or not isinstance(raw_answers, list) or not raw_answers:
            continue
        tools = [t for rt in raw_tools if (t := _normalize_openai_tool(rt)) is not None]
        tool_names = {t["function"]["name"] for t in tools}
        if not tools:
            continue
        valid_calls = []
        ok = True
        for ans in raw_answers:
            if (
                isinstance(ans, dict)
                and isinstance(ans.get("name"), str)
                and ans["name"] in tool_names
                and isinstance(ans.get("arguments"), dict)
            ):
                valid_calls.append({"name": ans["name"], "arguments": ans["arguments"]})
            else:
                ok = False
                break
        if not ok or not valid_calls:
            continue
        msgs = [
            {
                "role": "system",
                "content": "You are a helpful assistant with access to functions. Call the appropriate function(s) if needed, or answer directly if none apply.",
            },
            {"role": "user", "content": query},
        ]
        try:
            _render_gemma4_template(compiled_template, msgs, tools, enable_thinking=False, add_generation_prompt=True)
        except Exception:
            continue
        apigen_pool.append({"query": query, "messages": msgs, "tools": tools, "expected_calls": valid_calls})

    rng.shuffle(apigen_pool)
    for idx, item in enumerate(apigen_pool[:pos_tool_target]):
        sentinels.append(
            {
                "sentinel_id": f"sentinel_tool_call_{idx:04d}",
                "domain": "tool",
                "source_dataset": f"{apigen_repo}@train",
                "source_revision": apigen_sha,
                "source_license": apigen_lic,
                "prompt_hash": compute_prompt_hash(item["query"]),
                "messages": item["messages"],
                "tools": item["tools"],
                "reference": {
                    "expect_tool_call": True,
                    "expected_calls": item["expected_calls"],
                    "raw_question": item["query"],
                },
            }
        )

    irrel_repo = "madeagents/xlam-irrelevance-7.5k"
    irrel_sha, irrel_lic = _fetch_dataset_meta(api, irrel_repo, "CC-BY-4.0")
    irrel_stream = load_dataset(irrel_repo, split="train", streaming=True)
    irrel_pool: list[dict[str, Any]] = []
    for raw in irrel_stream:
        if len(irrel_pool) >= neg_tool_target * 4:
            break
        query = (raw.get("query") or "").strip()
        try:
            raw_tools = json.loads(raw["tools"])
            raw_answers = json.loads(raw["answers"])
        except (TypeError, json.JSONDecodeError):
            continue
        if not query or not isinstance(raw_tools, list) or raw_answers != []:
            continue
        tools = [t for rt in raw_tools if (t := _normalize_openai_tool(rt)) is not None]
        if not tools:
            continue
        msgs = [
            {
                "role": "system",
                "content": "You are a helpful assistant with access to functions. Call a function only when it directly answers the user's request; if none of the provided functions apply, answer directly without calling any function.",
            },
            {"role": "user", "content": query},
        ]
        try:
            _render_gemma4_template(compiled_template, msgs, tools, enable_thinking=False, add_generation_prompt=True)
        except Exception:
            continue
        irrel_pool.append({"query": query, "messages": msgs, "tools": tools})

    rng.shuffle(irrel_pool)
    for idx, item in enumerate(irrel_pool[:neg_tool_target]):
        sentinels.append(
            {
                "sentinel_id": f"sentinel_tool_notool_{idx:04d}",
                "domain": "tool",
                "source_dataset": f"{irrel_repo}@train",
                "source_revision": irrel_sha,
                "source_license": irrel_lic,
                "prompt_hash": compute_prompt_hash(item["query"]),
                "messages": item["messages"],
                "tools": item["tools"],
                "reference": {
                    "expect_tool_call": False,
                    "expected_calls": [],
                    "raw_question": item["query"],
                },
            }
        )

    return sentinels


def verify_zero_overlap(
    anchors: list[dict[str, Any]],
    sentinels: list[dict[str, Any]],
    *,
    jaccard_threshold: float = JACCARD_OVERLAP_THRESHOLD,
) -> dict[str, Any]:
    """Verify exact-hash and word-Jaccard disjointness between anchor and sentinel prompts."""
    sentinel_hashes: set[str] = set()
    sentinel_norm_texts: set[str] = set()
    sentinel_word_sets: list[tuple[str, set[str]]] = []

    for s in sentinels:
        raw_q = s.get("reference", {}).get("raw_question") or _first_user_prompt(s["messages"])
        sentinel_hashes.add(compute_prompt_hash(raw_q))
        sentinel_hashes.add(compute_prompt_hash(_first_user_prompt(s["messages"])))
        sentinel_norm_texts.add(_normalize_text_for_overlap(raw_q))
        sentinel_word_sets.append((s["sentinel_id"], _word_set(raw_q)))

    exact_collisions = 0
    jaccard_collisions = 0
    max_jaccard = 0.0

    for a in anchors:
        prompt = _first_user_prompt(a["messages"])
        ph = compute_prompt_hash(prompt)
        norm_p = _normalize_text_for_overlap(prompt)
        if ph in sentinel_hashes or norm_p in sentinel_norm_texts:
            exact_collisions += 1
        aws = _word_set(prompt)
        for _sid, sws in sentinel_word_sets:
            j = _word_jaccard(aws, sws)
            if j > max_jaccard:
                max_jaccard = j
            if j >= jaccard_threshold:
                jaccard_collisions += 1
                break

    result = {
        "exact_hash_or_text_overlaps": exact_collisions,
        "jaccard_overlaps_ge_threshold": jaccard_collisions,
        "jaccard_threshold": jaccard_threshold,
        "max_observed_jaccard": round(max_jaccard, 4),
    }
    if exact_collisions > 0 or jaccard_collisions > 0:
        raise RuntimeError(f"Anchor/sentinel overlap detected: {result}")
    return result


def verify_gemma4_template_and_arrow(
    anchors_path: Path,
    sentinels_path: Path,
    compiled_template: Any,
) -> dict[str, int]:
    """Render every anchor and sentinel through Gemma 4's pinned template and verify Arrow loading."""
    # Verify HF `datasets` Arrow JSONL loading works without schema errors.
    ds = load_dataset("json", data_files=str(anchors_path), split="train")
    rendered_anchors = 0
    tool_call_rows = 0
    no_tool_rows_with_tools = 0

    for row in ds:
        tools = json.loads(row["tools"]) if row["tools"] is not None else None
        messages = row["messages"]
        for thinking in (False, True):
            text = _render_gemma4_template(compiled_template, messages, tools, enable_thinking=thinking)
            if "<|turn>model\n" not in text:
                raise RuntimeError(f"Rendered anchor missing model turn: {row['provenance']['candidate_id']}")
        text_off = _render_gemma4_template(compiled_template, messages, tools, enable_thinking=False)
        if tools is not None:
            if "<|tool_call>call:" in text_off:
                tool_call_rows += 1
            else:
                no_tool_rows_with_tools += 1
        rendered_anchors += 1

    rendered_sentinels = 0
    with sentinels_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            for thinking in (False, True):
                text = _render_gemma4_template(
                    compiled_template,
                    row["messages"],
                    row.get("tools"),
                    enable_thinking=thinking,
                    add_generation_prompt=True,
                )
                if "<|turn>model\n" not in text:
                    raise RuntimeError(f"Rendered sentinel missing model turn: {row['sentinel_id']}")
            rendered_sentinels += 1

    return {
        "rendered_anchors": rendered_anchors,
        "tool_call_anchor_rows": tool_call_rows,
        "no_tool_anchor_rows_with_tools": no_tool_rows_with_tools,
        "rendered_sentinels": rendered_sentinels,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False) + "\n"
            fh.write(line)
            hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def build_anchors_and_sentinels(
    *,
    anchors_per_domain: int = 500,
    sentinels_per_domain: int = 60,
    seed: int = 42,
    anchors_out: Path = DEFAULT_ANCHORS_OUT,
    sentinels_out: Path = DEFAULT_SENTINELS_OUT,
) -> dict[str, Any]:
    """Curate, verify, and write 4-domain SFT anchors and strictly disjoint sentinels."""
    rng = random.Random(seed)
    api = HfApi()
    compiled_template = _build_jinja_renderer()

    logger.info("Building %d sentinels per domain (seed=%d)...", sentinels_per_domain, seed)
    sentinels = _build_sentinels(api, sentinels_per_domain, rng, compiled_template)

    sentinel_hashes: set[str] = set()
    sentinel_word_sets: list[set[str]] = []
    for s in sentinels:
        raw_q = s.get("reference", {}).get("raw_question") or _first_user_prompt(s["messages"])
        sentinel_hashes.add(compute_prompt_hash(raw_q))
        sentinel_hashes.add(compute_prompt_hash(_first_user_prompt(s["messages"])))
        sentinel_word_sets.append(_word_set(raw_q))

    logger.info("Building %d anchors per domain (seed=%d)...", anchors_per_domain, seed)
    anchors: list[dict[str, Any]] = []
    anchors.extend(_build_if_anchors(api, anchors_per_domain, rng, sentinel_hashes, sentinel_word_sets))
    anchors.extend(_build_knowledge_anchors(api, anchors_per_domain, rng, sentinel_hashes, sentinel_word_sets))
    anchors.extend(_build_math_anchors(api, anchors_per_domain, rng, sentinel_hashes, sentinel_word_sets))
    anchors.extend(
        _build_tool_anchors(api, anchors_per_domain, rng, compiled_template, sentinel_hashes, sentinel_word_sets)
    )

    overlap_report = verify_zero_overlap(anchors, sentinels)
    anchors_sha256 = _write_jsonl(anchors_out, anchors)
    sentinels_sha256 = _write_jsonl(sentinels_out, sentinels)

    provenance_summary = validate_dataset_jsonl(anchors_out)
    template_summary = verify_gemma4_template_and_arrow(anchors_out, sentinels_out, compiled_template)

    sentinel_domains = Counter(s["domain"] for s in sentinels)
    sentinel_datasets = Counter(s["source_dataset"] for s in sentinels)
    sentinel_licenses = Counter(s["source_license"] for s in sentinels)

    manifest = {
        "seed": seed,
        "verifier_version": VERIFIER_VERSION,
        "anchors": {
            "path": str(anchors_out),
            "sha256": anchors_sha256,
            "total_rows": len(anchors),
            "per_domain": dict(sorted(Counter(a["domain"] for a in anchors).items())),
            "provenance_summary": provenance_summary,
        },
        "sentinels": {
            "path": str(sentinels_out),
            "sha256": sentinels_sha256,
            "total_rows": len(sentinels),
            "per_domain": dict(sorted(sentinel_domains.items())),
            "datasets": dict(sorted(sentinel_datasets.items())),
            "licenses": dict(sorted(sentinel_licenses.items())),
        },
        "overlap_check": overlap_report,
        "template_and_arrow_check": template_summary,
    }

    (anchors_out.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (sentinels_out.parent / "manifest.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "sentinels": manifest["sentinels"],
                "overlap_check": overlap_report,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 4-domain general SFT anchors and disjoint sentinels.")
    parser.add_argument("--anchors-per-domain", type=int, default=500)
    parser.add_argument("--sentinels-per-domain", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--anchors-out", type=Path, default=DEFAULT_ANCHORS_OUT)
    parser.add_argument("--sentinels-out", type=Path, default=DEFAULT_SENTINELS_OUT)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    manifest = build_anchors_and_sentinels(
        anchors_per_domain=args.anchors_per_domain,
        sentinels_per_domain=args.sentinels_per_domain,
        seed=args.seed,
        anchors_out=args.anchors_out,
        sentinels_out=args.sentinels_out,
    )
    sys.stdout.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
