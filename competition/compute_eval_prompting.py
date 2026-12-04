"""NVIDIA ComputeEval's generation-only prompt contract, pinned to release 2026.2.1.

This transcribes ``compute_eval.generation.prompting`` (commit ``0970b85c``) for the zero-shot full-file
completion it asks a model for. A task built here reproduces upstream's prompt text byte for byte, so
``prompt_sha256`` names the exact text a model saw and a solution stays comparable with upstream runs.
The extraction is upstream's ``parse_generated_file``, which is what turns one completion into the file
the released tests compile.
"""

import hashlib
import re

PROMPT_FORMAT_VERSION = "compute-eval-full-file-v1"
SOLUTION_END = "<|END_SOLUTION|>"
DEFAULT_STOP_SEQUENCES = (SOLUTION_END, "\n## Example", "\n## Task")
ZERO_SHOT_SYSTEM_PROMPT = (
    "You are a senior CUDA engineer. Write the complete requested source file. "
    "Preserve interfaces and return only that file."
)
TARGET_PATH_KEY = "baseline_solution"
_SUPPORTED_SUFFIXES = (".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".py")
_CODE_BLOCK_RE = re.compile(r"```[^\n`]*\n(?P<body>.*?)(?:```|\Z)", re.DOTALL)
_PATH_RE = re.compile(
    r"^\s*(?://|#|;|/\*)\s*(?:file:\s*)?(?P<path>[A-Za-z0-9._/\-]+)\s*(?:\*/)?\s*$",
    re.IGNORECASE,
)
_EXTERNAL_PATH_RE = re.compile(r"(?:^|\n)---\s*file:\s*(?P<path>[A-Za-z0-9._/\-]+)\s*\Z")


def target_path(problem):
    """The one file a problem asks the model to complete, as upstream's ``target_file`` resolves it."""
    solution = problem.get(TARGET_PATH_KEY)
    files = solution.get("files") if isinstance(solution, dict) else None
    if not files or len(files) != 1:
        raise ValueError(f"Problem {problem.get('task_id')} needs one solution file")
    path = files[0]["path"]
    if not path.lower().endswith(_SUPPORTED_SUFFIXES):
        raise ValueError(f"Problem {problem.get('task_id')} has an unsupported solution file: {path}")
    return path


def build_completion_task(problem):
    """One zero-shot completion task: the system and user turns, their stops and the prompt digest."""
    path = target_path(problem)
    user_prompt = _build_user_prompt(problem, path)
    return {
        "task_id": problem["task_id"],
        "target_path": path,
        "system_prompt": ZERO_SHOT_SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "text_prompt": _to_text_prompt(ZERO_SHOT_SYSTEM_PROMPT, user_prompt),
        "prompt_sha256": hashlib.sha256(
            _to_text_prompt(ZERO_SHOT_SYSTEM_PROMPT, user_prompt).encode()
        ).hexdigest(),
        "prompt_format_version": PROMPT_FORMAT_VERSION,
        "demonstration_task_ids": [],
        "stop_sequences": list(DEFAULT_STOP_SEQUENCES),
    }


def build_messages(task):
    """The chat turns upstream sends for this task: a system turn, then the task itself."""
    return [
        {"role": "system", "content": task["system_prompt"]},
        {"role": "user", "content": task["user_prompt"]},
    ]


def parse_generated_file(completion, target_path_value):
    """Upstream's extraction: the fenced block naming the target path, else the only block that fits."""
    text = completion.replace("\r\n", "\n").replace("\r", "\n")
    blocks = list(_CODE_BLOCK_RE.finditer(text))
    for block in blocks:
        body = block.group("body")
        lines = body.lstrip("\n").split("\n")
        path = _path_from_line(lines[0].lstrip("\ufeff").strip()) if lines else None
        if path == target_path_value:
            return {"path": target_path_value, "content": "\n".join(lines[1:])}
        if path is not None:
            continue
        if len(blocks) == 1:
            external_path = _EXTERNAL_PATH_RE.search(text[: block.start()].rstrip())
            if external_path is None or external_path.group("path") == target_path_value:
                return {"path": target_path_value, "content": body}
    return None


def _build_user_prompt(problem, path):
    fence = _fence_for_path(path)
    path_comment = f"{_comment_prefix(path)} file: {path}"
    return (
        f"Write the entire target file in place of the marker. Begin the response immediately with one `{fence}` "
        f"fenced code block containing the full completed target file. Put the path comment `{path_comment}` on "
        f"the first line inside the fence. After the closing fence, output `{SOLUTION_END}` and stop. Return no "
        "explanation, tests, additional files, or benchmark records.\n"
        f"{''}\n"
        "## Task\n\n"
        f"{_format_problem(problem, path)}\n"
        "Completed solution:\n"
    )


def _format_problem(problem, path):
    context = "".join(_format_file(source) for source in problem.get("context_files") or ())
    marker = "# COMPUTE_EVAL_COMPLETION\n" if path.lower().endswith(".py") else "/* COMPUTE_EVAL_COMPLETION */\n"
    scaffold = {"path": path, "content": marker}
    return (
        f"Problem:\n{problem['prompt']}\n\n"
        f"Build command:\n{problem.get('build_command')}\n\n"
        f"Context files:\n{context or '(none)'}\n"
        f"Solution scaffold:\n{_format_file(scaffold)}"
    )


def _format_file(source):
    return (
        f"--- file: {source['path']}\n"
        f"```{_fence_for_path(source['path'])}\n"
        f"{_comment_prefix(source['path'])} file: {source['path']}\n"
        f"{source['content']}\n"
        "```\n"
    )


def _fence_for_path(path):
    suffix = path.lower()
    if suffix.endswith((".cu", ".cuh")):
        return "cuda"
    if suffix.endswith((".cc", ".cpp", ".cxx")):
        return "cpp"
    if suffix.endswith(".c"):
        return "c"
    if suffix.endswith((".h", ".hpp")):
        return "h"
    if suffix.endswith(".py"):
        return "python"
    return ""


def _comment_prefix(path):
    return "#" if path.lower().endswith(".py") else "//"


def _to_text_prompt(system_prompt, user_prompt):
    return f"{system_prompt.rstrip()}\n\n{user_prompt}" if system_prompt else user_prompt


def _path_from_line(line):
    match = _PATH_RE.match(line)
    return match.group("path") if match else None
