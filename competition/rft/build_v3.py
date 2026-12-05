"""Build and audit the v3 SFT set from final_4dist grader reports."""

import argparse
import ast
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, GenerationConfig

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from competition.eval_kernels import _prompt, load_problems  # noqa: E402
from competition.eval_vllm_generate import kernel_prompt_token_ids  # noqa: E402
from competition.infra.env_utils import load_env  # noqa: E402
from halo.data.chat_render import tokenize_training_conversation  # noqa: E402
from halo.data.turn_markers import resolve_eos_token_ids  # noqa: E402

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
TEMPLATE = ROOT / "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
MAX_LENGTH = 20480
CLEAR_SPEEDUP = 1.10
SLOW_SPEEDUP = 0.50
GPU_BY_ARCH = {"7.5": "t4", "8.9": "l4", "9.0": "h200"}
MODAL_REPORT = "or26/modal_out.jsonl"
MODAL_REGRADE = "or26/modal_out_regrade.jsonl"
REQUIRED_MODAL_REGRADE_REPORTS = 5
OPEN, CLOSE, END = "<|channel>thought\n", "<channel|>", "<turn|>"
TURN_MARKERS = ("<|channel>", CLOSE, "<|turn>", END, "<eos>", "<|tool_call>", "<|tool_response>")


@dataclass(frozen=True)
class Grade:
    row: dict
    generator: str
    gpu: str
    report: str
    rejection: str | None = None

    def identity(self):
        return {
            "candidate_id": self.row["candidate_id"],
            "task_id": self.row["task_id"],
            "generator": self.generator,
            "grading_gpu": self.gpu,
            "grading_report": self.report,
            "speedup": self.row.get("speedup"),
        }


@dataclass(frozen=True)
class Candidate:
    grade: Grade
    messages: list
    length: int
    overlap: float
    cls: str
    family: str
    code: str

    @property
    def speed(self):
        return self.grade.row.get("speedup")

    @property
    def task_id(self):
        return self.grade.row["task_id"]

    def training_row(self):
        provenance = {
            **self.grade.identity(),
            "correct_4dist": True,
            "class": self.cls,
            "family": self.family,
            "generated_tokens": self.grade.row.get("generated_tokens"),
            "rendered_tokens": self.length,
            "thought_code_overlap": round(self.overlap, 3),
        }
        return {"messages": json.dumps(self.messages), "tools": [], "provenance": json.dumps(provenance)}


def read_jsonl(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def split_completion(raw):
    """Return the thought and answer for a single closed Gemma turn."""
    if not raw.startswith(OPEN) or not raw.endswith(END) or raw.count(CLOSE) != 1:
        return None
    thought, final = raw[len(OPEN) : -len(END)].split(CLOSE)
    if not thought.strip() or any(marker in part for part in (thought, final) for marker in TURN_MARKERS):
        return None
    return thought.rstrip("\n"), final


def normalized_code(code):
    """Ignore Python formatting while preserving block structure and embedded CUDA source."""
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return code.strip("\n")


def thought_code_overlap(thought, code):
    names = set(re.findall(r"__global__\s+void\s+(\w+)", code))
    names.update(
        re.findall(r"^\s*(?:torch::Tensor|at::Tensor|void|std::vector<torch::Tensor>)\s+(\w+)\s*\(", code, re.M)
    )
    return sum(name in thought for name in names) / len(names) if names else 1.0


def shingles(text, k=5):
    tokens = re.findall(r"\w+", text)
    return {" ".join(tokens[i : i + k]) for i in range(max(len(tokens) - k + 1, 1))}


def shard_candidates(paths):
    shards = defaultdict(set)
    for path in paths:
        shards[path.stem].add(frozenset(row["candidate_id"] for row in read_jsonl(path)))
    return shards


def matches_shard(rows, expected):
    ids = frozenset(row["candidate_id"] for row in rows)
    return len(ids) == len(rows) and ids in expected


def grade_records(path, *, errors=None, shard_manifest=None):
    """Yield grader rows with the architecture that produced their timings."""
    records = [json.loads(path.read_text())] if path.suffix == ".json" else read_jsonl(path)
    for index, record in enumerate(records):
        if record.get("error") and "name" in record and "report" not in record:
            if errors is None:
                raise ValueError(f"{path.name} contains a failed grader report")
            errors.append(
                {
                    "report": path.relative_to(HERE).as_posix(),
                    "shard": record["name"],
                    "error": record["error"].strip().splitlines()[-1],
                }
            )
            continue
        report = record.get("report", record)
        if "tasks" in report:
            settings = report["settings"]
            rows = report["tasks"]
        else:
            row = report.get("task", report)
            rows = [row]
            settings = row["fingerprint"]
        if settings["mode"] != "final_4dist" or settings["timing_mode"] != "hardened":
            raise ValueError(f"{path.name} must contain hardened final_4dist grades")
        gpu = GPU_BY_ARCH.get(str(settings["arch"]))
        if gpu is None:
            raise ValueError(f"{path.name} has an unknown grading architecture: {settings['arch']}")
        rejection = None
        if shard_manifest is not None:
            shard = record["name"].split("#", 1)[0]
            if not matches_shard(rows, shard_manifest(index).get(shard, ())):
                rejection = f"modal_shard_candidate_mismatch:{record['name']}"
                errors.append(
                    {
                        "report": path.relative_to(HERE).as_posix(),
                        "shard": record["name"],
                        "error": "Candidate IDs differ from the shard input",
                    }
                )
        for row in rows:
            yield row, gpu, path.relative_to(HERE).as_posix(), rejection


def grade_key(row):
    return row["candidate_id"], hashlib.sha256(row["candidate_code"].encode()).digest(), row.get("speedup")


def load_extra_grades():
    extra = HERE / "gemm_extra"
    reports = {
        "deepseek-fix": [
            HERE / "fix/grade.json.ckpt.jsonl",
            HERE / "fix/rest.grade.json",
            *sorted(extra.glob("fix_grade*.jsonl")),
        ],
        "gemma31b": [
            HERE / "colab/t31.grade.json",
            HERE / "colab/t31fix.grade.json",
            *sorted(extra.glob("g31_grade*.jsonl")),
        ],
    }
    evidence = defaultdict(list)
    for generator, paths in reports.items():
        for path in paths:
            if path.exists():
                for row, gpu, report, _ in grade_records(path):
                    if row["correct"]:
                        evidence[generator, grade_key(row)].append((gpu, report))
    for row in read_jsonl(extra / "graded.jsonl"):
        generator = row["source"]
        matches = evidence[generator, grade_key(row)]
        if len({gpu for gpu, _ in matches}) != 1:
            raise ValueError(f"Missing or ambiguous grading GPU for {row['candidate_id']}")
        gpu, report = matches[0]
        yield Grade(row, generator, gpu, report)


def modal_generator(candidate_id):
    return "gemma26b-openrouter" if "::or26-" in candidate_id else "gemma26b-vllm"


def load_graded(modal_errors):
    for path in sorted((HERE / "grade").glob("shard*.json")):
        for row, gpu, report, _ in grade_records(path):
            yield Grade(row, "gemma26b-vllm", gpu, report)
    original = shard_candidates((HERE / "or26").glob("wave*/s*.jsonl"))
    initial_regrade = shard_candidates((HERE / "v3/r2/regrade").glob("v3_r2*.jsonl"))
    second_regrade = shard_candidates((HERE / "v3/r2/regrade2").glob("v3_r2*.jsonl"))
    for row, gpu, report, rejection in grade_records(
        HERE / MODAL_REPORT, errors=modal_errors, shard_manifest=lambda _: original
    ):
        yield Grade(row, modal_generator(row["candidate_id"]), gpu, report, rejection)
    for row, gpu, report, rejection in grade_records(
        HERE / MODAL_REGRADE,
        errors=modal_errors,
        shard_manifest=lambda index: initial_regrade if index < len(initial_regrade) else second_regrade,
    ):
        if gpu != "l4" or modal_generator(row["candidate_id"]) != "gemma26b-vllm":
            raise ValueError(f"Unexpected generator or GPU for Modal regrade: {row['candidate_id']}")
        yield Grade(row, "gemma26b-vllm", gpu, report, rejection)
    yield from load_extra_grades()


def dedupe_modal_grades(grades, drop):
    """Keep one record per Modal candidate, preferring a valid correctness result."""
    by_candidate = {}
    for grade in grades:
        if grade.rejection is not None:
            drop(grade, grade.rejection)
            continue
        if grade.report not in (MODAL_REPORT, MODAL_REGRADE):
            yield grade
            continue
        candidate_id = grade.row["candidate_id"]
        prior = by_candidate.get(candidate_id)
        if prior is None:
            by_candidate[candidate_id] = grade
            continue
        if grade.row["task_id"] != prior.row["task_id"] or grade.row["candidate_code"] != prior.row["candidate_code"]:
            raise ValueError(f"Conflicting implementations with Modal candidate ID {candidate_id}")
        if (
            grade.row.get("correct")
            and not grade.row.get("EPISODE_INVALID")
            and (not prior.row.get("correct") or prior.row.get("EPISODE_INVALID"))
        ):
            drop(prior, "duplicate_modal_candidate")
            by_candidate[candidate_id] = grade
        else:
            drop(grade, "duplicate_modal_candidate")
    yield from by_candidate.values()


def load_tokenizer():
    options = {"token": load_env()["HF_TOKEN_SECONDARY"], "revision": REVISION}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **options)
    tokenizer.chat_template = TEMPLATE.read_text()
    config = AutoConfig.from_pretrained(MODEL, **options)
    generation = GenerationConfig.from_pretrained(MODEL, **options)
    return tokenizer, resolve_eos_token_ids(tokenizer, config, generation)


def training_token_ids(tokenizer, eos_ids, messages):
    return tokenize_training_conversation(
        tokenizer, messages, {"tools": []}, eos_ids, conversation_field="messages", tools_field="tools"
    )["input_ids"]


def filter_grades(grades, args, meta, tasks, held, tokenizer, eos_ids, drop):
    held_families = {row["graph_family_id"] for row in held}
    held_references = {row["reference_code"] for row in held}
    held_shingles = [shingles(code) for code in sorted(held_references)]

    @cache
    def eval_overlap(task_id):
        row = meta[task_id]
        reference = row["reference_code"]
        if row["graph_family_id"] in held_families or reference in held_references:
            return "eval_overlap"
        features = shingles(reference)
        near = max(len(features & other) / len(features | other) for other in held_shingles)
        return f"eval_near_duplicate:{near:.2f}" if near >= 0.8 else None

    prompts = {task_id: _prompt(task, "cuda") for task_id, task in tasks.items()}
    for grade in grades:
        row = grade.row
        task_id = row["task_id"]
        if not row.get("correct") or row.get("EPISODE_INVALID"):
            drop(grade, f"not_correct:{row.get('phase')}")
            continue
        if row.get("hit_max_new_tokens"):
            drop(grade, "hit_cap")
            continue
        if (row.get("generated_tokens") or 0) > args.max_tokens:
            drop(grade, f"too_long:{row['generated_tokens']}")
            continue
        parts = split_completion(row.get("raw_completion") or "")
        if parts is None:
            drop(grade, "not_one_clean_turn")
            continue
        thought, final = parts
        if final.count("```") != 2:
            drop(grade, f"fences:{final.count('```')}")
            continue
        if task_id not in meta:
            drop(grade, "not_train")
            continue
        overlap = thought_code_overlap(thought, row["candidate_code"])
        if overlap < args.min_overlap:
            drop(grade, f"thought_code_overlap:{overlap:.2f}")
            continue
        if reason := eval_overlap(task_id):
            drop(grade, reason)
            continue
        messages = [
            {"role": "user", "content": prompts[task_id]},
            {"role": "assistant", "content": final, "reasoning_content": thought},
        ]
        length = len(training_token_ids(tokenizer, eos_ids, messages))
        if length > MAX_LENGTH:
            drop(grade, f"rendered_too_long:{length}")
            continue
        yield Candidate(
            grade,
            messages,
            length,
            overlap,
            meta[task_id]["bottleneck_class"],
            meta[task_id]["graph_family_id"],
            normalized_code(row["candidate_code"]),
        )


def speed_band(candidate):
    speed = candidate.speed
    if speed is None or not math.isfinite(speed):
        return 1
    if speed >= CLEAR_SPEEDUP:
        return 3
    return 2 if speed >= SLOW_SPEEDUP else 0


def evidence_rank(candidate):
    """Comparable across GPUs and tasks. Raw L4/T4 speed is deliberately absent."""
    h200 = candidate.grade.gpu == "h200"
    band = speed_band(candidate)
    return -int(h200 and band == 3), -band, -int(h200)


def stable_rank(candidate):
    return candidate.length, candidate.grade.row["candidate_id"], candidate.grade.report


def rank_task(candidates):
    """Merge same-device rankings using only evidence bands across devices."""
    by_gpu = defaultdict(list)
    for candidate in candidates:
        by_gpu[candidate.grade.gpu].append(candidate)
    for group in by_gpu.values():
        group.sort(key=lambda row: (evidence_rank(row), -(row.speed or 0), stable_rank(row)))
    ranked = []
    while by_gpu:
        gpu = min(by_gpu, key=lambda gpu: (evidence_rank(by_gpu[gpu][0]), stable_rank(by_gpu[gpu][0])))
        ranked.append(by_gpu[gpu].pop(0))
        if not by_gpu[gpu]:
            del by_gpu[gpu]
    return ranked


def rank_family_task(candidate, class_frequency=0):
    h200_speed = candidate.speed if candidate.grade.gpu == "h200" else None
    return evidence_rank(candidate), -(h200_speed or 0), class_frequency, stable_rank(candidate)


def select_rows(candidates, args, drop):
    by_task = defaultdict(list)
    for row in candidates:
        by_task[row.task_id].append(row)
    by_family = defaultdict(list)
    alternatives = {}
    for group in by_task.values():
        ranked = rank_task(group)
        primary = ranked[0]
        by_family[primary.family].append(primary)
        seen = {primary.code}
        eligible = []
        for row in ranked[1:]:
            if speed_band(row) == 0:
                drop(row.grade, "slow_with_alternative")
            elif row.code in seen:
                drop(row.grade, "duplicate_code")
            elif speed_band(row) < 3:
                drop(row.grade, "second_lacks_speed_evidence")
            else:
                eligible.append(row)
                seen.add(row.code)
        alternatives[primary.task_id] = eligible

    class_availability = Counter(row.cls for group in by_family.values() for row in group)
    primaries = []
    for group in by_family.values():
        group.sort(key=lambda row: rank_family_task(row, class_availability[row.cls]))
        primaries.extend(group[: args.per_family])
        for row in group[args.per_family :]:
            for candidate in [row, *alternatives.pop(row.task_id)]:
                drop(candidate.grade, "family_cap")

    class_counts = Counter(row.cls for row in primaries)
    class_target = math.ceil(len(primaries) / len(class_counts)) if class_counts else 0
    rows = [(0, row) for row in primaries]
    for primary in sorted(primaries, key=rank_family_task):
        for index, candidate in enumerate(alternatives[primary.task_id], start=1):
            if index >= args.per_task:
                drop(candidate.grade, "per_task_cap")
            elif class_counts[primary.cls] >= class_target:
                drop(candidate.grade, "second_class_coverage")
            else:
                rows.append((index, candidate))
                class_counts[primary.cls] += 1

    reduction = sorted(
        (entry for entry in rows if entry[1].cls == "reduction_scan"),
        key=lambda entry: (entry[0], rank_family_task(entry[1])),
    )
    other = [row for _, row in rows if row.cls != "reduction_scan"]
    limit = math.floor(args.reduction_share * len(other) / (1 - args.reduction_share))
    for _, row in reduction[limit:]:
        drop(row.grade, "reduction_share_cap")
    return other + [row for _, row in reduction[:limit]]


def verify_prompt_samples(rows, tasks, tokenizer, eos_ids):
    """Check one row per grading GPU where possible against vLLM's thinking-on prefix."""
    by_gpu = {}
    for row in rows:
        by_gpu.setdefault(row.grade.gpu, row)
    samples = list(by_gpu.values())[:3]
    samples.extend(row for row in rows[:3] if all(row is not sample for sample in samples))
    checks = []
    for row in samples[:3]:
        messages = json.loads(row.training_row()["messages"])
        assistant = messages[1]
        if not assistant["reasoning_content"].strip() or assistant["content"].count("```") != 2:
            raise ValueError(f"Invalid SFT conversation: {row.task_id}")
        prompt = kernel_prompt_token_ids(tokenizer, tasks[row.task_id], dialect="cuda", enable_thinking=True)
        training = training_token_ids(tokenizer, eos_ids, messages)
        if training[: len(prompt)] != prompt or len(training) != row.length:
            raise ValueError(f"Training and thinking-on inference prompts differ: {row.task_id}")
        checks.append({**row.grade.identity(), "prompt_tokens": len(prompt), "rendered_tokens": len(training)})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--min-overlap", type=float, default=0.0)
    parser.add_argument("--per-task", type=int, choices=(1, 2), default=2)
    parser.add_argument("--per-family", type=int, default=4, help="max distinct tasks per graph family")
    parser.add_argument("--reduction-share", type=float, default=0.30)
    parser.add_argument("--exclude-deepseek-fix", action="store_true")
    args = parser.parse_args()
    if min(args.max_tokens, args.per_family) < 1 or not 0 <= args.reduction_share < 1:
        parser.error("max-tokens and per-family must be positive, and reduction-share must be in [0, 1)")

    modal_state = json.loads((HERE / "or26/modal_state.json").read_text())
    regrade = HERE / MODAL_REGRADE
    regrade_count = sum(1 for _ in read_jsonl(regrade)) if regrade.is_file() else 0
    if modal_state["wave"] < 7 or regrade_count < REQUIRED_MODAL_REGRADE_REPORTS:
        parser.error(
            f"Expected wave 7 and {REQUIRED_MODAL_REGRADE_REPORTS} regrade reports, "
            f"found wave {modal_state['wave']} and {regrade_count}"
        )

    data = ROOT / "data_cache/op_graphs"
    train = data / "train.jsonl"
    meta = {row["task_id"]: row for row in read_jsonl(train)}
    tasks = {row["task_id"]: row for row in load_problems(train)}
    held = [row for name in ("dev", "locked_ood") for row in read_jsonl(data / f"{name}.jsonl")]
    tokenizer, eos_ids = load_tokenizer()
    modal_errors = []
    grades = list(load_graded(modal_errors))
    dropped = []

    def drop(grade, reason):
        dropped.append({**grade.identity(), "why": reason})

    unique_grades = list(dedupe_modal_grades(grades, drop))
    modal_graded = {
        grade.row["candidate_id"] for grade in unique_grades if grade.report in (MODAL_REPORT, MODAL_REGRADE)
    }
    missing = set(modal_state["sent"]) - modal_graded
    for candidate_id in sorted(missing):
        dropped.append(
            {
                "candidate_id": candidate_id,
                "task_id": candidate_id.split("::", 1)[0],
                "generator": modal_generator(candidate_id),
                "grading_gpu": None,
                "why": "missing_modal_grade",
            }
        )

    enabled = []
    for grade in unique_grades:
        if args.exclude_deepseek_fix and grade.generator == "deepseek-fix":
            drop(grade, "excluded_deepseek_fix")
        else:
            enabled.append(grade)
    eligible = filter_grades(enabled, args, meta, tasks, held, tokenizer, eos_ids, drop)
    rows = select_rows(eligible, args, drop)
    if not rows or len(rows) + len(dropped) != len(grades) + len(missing):
        raise ValueError("Expected a nonempty build with every grade accounted for")

    checks = verify_prompt_samples(rows, tasks, tokenizer, eos_ids)
    suffix = "_no_deepseek_fix" if args.exclude_deepseek_fix else ""
    data_jsonl = "".join(json.dumps(row.training_row()) + "\n" for row in rows)
    stats = {
        "rows": len(rows),
        "tasks": len({row.task_id for row in rows}),
        "families": len({row.family for row in rows}),
        "input_grades": len(grades),
        "modal_wave": modal_state["wave"],
        "modal_regrade_reports": regrade_count,
        "modal_report_errors": modal_errors,
        "by_class": dict(Counter(row.cls for row in rows)),
        "by_generator": dict(Counter(row.grade.generator for row in rows)),
        "by_grading_gpu": dict(Counter(row.grade.gpu for row in rows)),
        "by_generator_and_gpu": dict(Counter(f"{row.grade.generator}/{row.grade.gpu}" for row in rows)),
        "dropped": dict(Counter(row["why"].split(":")[0] for row in dropped)),
        "max_rendered_tokens": max(row.length for row in rows),
        "total_rendered_tokens": sum(row.length for row in rows),
        "max_length": MAX_LENGTH,
        "selection": {**vars(args), "clear_speedup": CLEAR_SPEEDUP, "slow_speedup": SLOW_SPEEDUP},
        "model_revision": REVISION,
        "template_sha256": hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256(data_jsonl.encode()).hexdigest(),
        "prompt_checks": checks,
    }
    (HERE / f"v3_train{suffix}.jsonl").write_text(data_jsonl)
    (HERE / f"v3_dropped{suffix}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in dropped))
    (HERE / f"v3_stats{suffix}.json").write_text(json.dumps(stats, indent=2) + "\n")
    sys.stdout.write(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
