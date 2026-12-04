"""Check the ft-gemma configs and the Gemma 4 completion masks on CPU, inside the Halo image.

Both YAML configs parse through ``HaloArgumentParser``. Golden rows render through the run's tokenizer setup and row
processor, then pack through ``DataCollatorForCompletionOnlyLMWithPacking``. The checks: the kernel code trains, the
user, system and tool-reply tokens do not, no Gemma control string sits inside a message, and the training prefix
matches the eval generation prompt. Needs the tokenizer and configs from the Hub, no weights and no GPU.
"""
# ruff: noqa: E402

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from trl import SFTConfig

from competition.prompts import build_direct_cuda_prompt, build_repair_feedback_prompt
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.preference import SMPOConfig, SMPOScriptArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.data.chat_render import render_chat_template
from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking
from halo.data.conversation import resolve_json_value
from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
from halo.data.turn_markers import resolve_eos_token_ids
from halo.entrypoints.model_setup import apply_text_path_padding_side
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.tokenizer_setup import configure_run_tokenizer

logger = logging.getLogger(__name__)

SFT_CONFIG = ROOT / "competition/configs/r01_sft_gemma4_lora.yaml"
SMPO_CONFIG = ROOT / "competition/configs/r02_smpo_gemma4_lora.yaml"
# Literal control strings that must never sit inside a message's text: the tokenizer reads them as special tokens.
CONTROL_STRINGS = (
    "<|turn>",
    "<turn|>",
    "<|channel>",
    "<channel|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<|tool>",
    "<tool|>",
    "<|think|>",
    "<bos>",
    "<eos>",
)
# Openers of turns the model never writes, so they must never appear in trained text.
FOREIGN_OPENERS = ("<|turn>user", "<|turn>system", "response:")

REFERENCE = """import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.relu(x) * 2.0


def get_inputs():
    return [torch.randn(4096, 4096)]


def get_init_inputs():
    return []
"""

KERNEL_TEMPLATE = '''```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r"""
__global__ void {name}(const float* __restrict__ x, float* __restrict__ y, int n) {{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {{ y[i] = fmaxf(x[i], 0.0f) * 2.0f; }}
}}

torch::Tensor relu_scale(torch::Tensor x) {{
  auto y = torch::empty_like(x);
  int n = (int)x.numel();
  {name}<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      x.data_ptr<float>(), y.data_ptr<float>(), n);
  return y;
}}
"""

_ext = load_inline(
    name="{name}_ext",
    cpp_sources="torch::Tensor relu_scale(torch::Tensor x);",
    cuda_sources=cuda_source,
    functions=["relu_scale"],
    extra_cuda_cflags=["-O3", "--ptxas-options=-v"],
)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self._ext = _ext

    def forward(self, x):
        return self._ext.relu_scale(x.contiguous())
```'''

WINNING = KERNEL_TEMPLATE.format(name="relu_scale_winner_kernel")
BROKEN = KERNEL_TEMPLATE.format(name="relu_scale_broken_kernel").replace("blockIdx.x", "blockIdx")
FEEDBACK = "relu.cu(3): error: expression must have arithmetic type\nnvcc fatal: compilation failed"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert an amount between currencies",
            "parameters": {
                "type": "object",
                "properties": {"amount": {"type": "number", "description": "Amount"}},
                "required": ["amount"],
            },
        },
    }
]


def golden_rows() -> dict[str, dict]:
    """Rows shaped as ``build_sft_dataset.py`` writes them, with the text each check looks for."""
    direct_prompt = build_direct_cuda_prompt(REFERENCE)
    return {
        "direct_cuda": {
            "row": {
                "messages": [{"role": "user", "content": direct_prompt}, {"role": "assistant", "content": WINNING}]
            },
            "train": [WINNING],
            "mask": ["REFERENCE ARCHITECTURE", "OUTPUT CONTRACT"],
        },
        "single_turn_repair": {
            "row": {
                "messages": [
                    {"role": "user", "content": build_repair_feedback_prompt(REFERENCE, BROKEN, FEEDBACK)},
                    {"role": "assistant", "content": WINNING},
                ]
            },
            "train": [WINNING],
            "mask": ["VERIFIER SIGNAL", "relu_scale_broken_kernel"],
        },
        "multi_turn_repair": {
            "row": {
                "messages": [
                    {"role": "user", "content": direct_prompt},
                    {"role": "assistant", "content": BROKEN},
                    {"role": "user", "content": FEEDBACK},
                    {"role": "assistant", "content": WINNING},
                ]
            },
            "train": [WINNING],
            "mask": ["nvcc fatal: compilation failed"],
            "report_trained": ["relu_scale_broken_kernel"],
        },
        "native_tool_call": {
            "row": {
                "messages": [
                    {"role": "system", "content": "SYSTEM_SENTINEL use tools only when needed."},
                    {"role": "user", "content": "USER_SENTINEL convert 500 EUR to USD."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {"name": "convert_currency", "arguments": json.dumps({"amount": 500})},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_0", "name": "convert_currency", "content": "RATE_SENTINEL"},
                    {"role": "assistant", "content": "ANSWER_SENTINEL the amount is converted."},
                ],
                "tools": json.dumps(TOOLS),
            },
            "train": ["call:convert_currency", "ANSWER_SENTINEL the amount is converted."],
            "mask": ["SYSTEM_SENTINEL", "USER_SENTINEL", "RATE_SENTINEL"],
        },
        "reasoning_turn": {
            "row": {
                "messages": [
                    {"role": "user", "content": direct_prompt},
                    {
                        "role": "assistant",
                        "reasoning_content": "THOUGHT_SENTINEL fuse relu and scale.",
                        "content": WINNING,
                    },
                ]
            },
            "train": ["THOUGHT_SENTINEL fuse relu and scale.", WINNING],
            "mask": ["REFERENCE ARCHITECTURE"],
        },
    }


def parse_configs() -> tuple:
    """Parse both YAMLs as their training scripts do, minus the process group.

    The audit only tokenizes and renders, never trains, so it pins ``use_cpu``: transformers
    refuses to construct a ``bf16`` training config on a GPU-less host, and the cpu-basic gate
    image has no GPU.
    """
    configs = {}
    for path, types in (
        (SFT_CONFIG, (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments)),
        (SMPO_CONFIG, (SMPOScriptArguments, SMPOConfig, ModelArguments, ParallelismArguments)),
    ):
        parser = HaloArgumentParser(types)
        values = parser.load_values([str(path)])
        values["use_cpu"] = True
        configs[path.name] = parser.parse_dict(values)
        logger.info("parsed %s", path.name)
    return configs[SFT_CONFIG.name]


def build_tokenizer(args, model_args, sft_config):
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    tokenizer = configure_run_tokenizer(
        args, None, tokenizer, sft_config.max_length, embeddings_sharded=lambda model: False
    )
    apply_text_path_padding_side(tokenizer, False)
    hf_config = AutoConfig.from_pretrained(model_args.model_name_or_path)
    generation_config = GenerationConfig.from_pretrained(model_args.model_name_or_path)
    return tokenizer, resolve_eos_token_ids(tokenizer, hf_config, generation_config)


def _runs(tokenizer, ids: list[int], labels: list[int], trained: bool) -> list[str]:
    """Decoded runs of contiguous positions whose label is (or is not) trained."""
    runs, current = [], []
    for token, label in zip(ids, labels, strict=True):
        if (label != LABEL_IGNORE_INDEX) == trained:
            current.append(token)
        elif current:
            runs.append(tokenizer.decode(current, skip_special_tokens=False))
            current = []
    if current:
        runs.append(tokenizer.decode(current, skip_special_tokens=False))
    return runs


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("```")]


def _leaks(row: dict) -> list[str]:
    texts = []
    for message in resolve_json_value(row["messages"]):
        texts += [message.get("content") or "", message.get("reasoning_content") or ""]
        texts += [json.dumps(message["tool_calls"])] if message.get("tool_calls") else []
    return sorted({marker for text in texts for marker in CONTROL_STRINGS if marker in text})


def check_masks(args, sft_config, tokenizer, eos_token_ids, extra_rows: list[dict]) -> list[str]:
    """Render, pack and label every golden row; return the failures."""
    process = build_chat_row_processor(
        tokenizer=tokenizer, max_length=sft_config.max_length, eos_token_ids=eos_token_ids, **text_render_kwargs(args)
    )
    collator = DataCollatorForCompletionOnlyLMWithPacking(
        response_prompt_template=args.assistant_message_template,
        tokenizer=tokenizer,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        eos_token_ids=eos_token_ids,
    )
    cases = golden_rows()
    documents = {name: list(process(case["row"])["input_ids"]) for name, case in cases.items()}
    for name, ids in documents.items():
        if not ids or len(ids) > sft_config.max_length:
            raise ValueError(f"{name}: the row processor dropped the row ({len(ids)} tokens)")
    batch = collator([{"input_ids": sum(documents.values(), []), "seq_lengths": [len(d) for d in documents.values()]}])
    ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()

    failures, offset = [], 0
    for name, case in cases.items():
        width = len(documents[name])
        doc_ids, doc_labels = ids[offset : offset + width], labels[offset : offset + width]
        offset += width
        trained = "\x00".join(_runs(tokenizer, doc_ids, doc_labels, trained=True))
        masked = "\x00".join(_runs(tokenizer, doc_ids, doc_labels, trained=False))
        logger.info("[%s] %d tokens, %d trained", name, width, sum(x != LABEL_IGNORE_INDEX for x in doc_labels))
        logger.info("[%s] trained text:\n%s", name, trained.replace("\x00", "\n----- masked gap -----\n")[:2500])
        for text in case["train"]:
            missing = [line for line in _lines(text) if line not in trained]
            if missing:
                failures.append(f"(a) {name}: {len(missing)} supervised lines are masked, first {missing[0]!r}")
        for text in case["mask"]:
            if text in trained or text not in masked:
                failures.append(f"(b) {name}: {text!r} is trained or absent")
        failures += [f"(c) {name}: {opener!r} trains" for opener in FOREIGN_OPENERS if opener in trained]
        for text in case.get("report_trained", ()):
            if text in trained:
                logger.warning(
                    "[%s] %r trains: with train_on_last_assistant_only=%s every assistant turn trains, the failed "
                    "attempt included; keep repair rows single-turn as build_sft_dataset.py writes them",
                    name,
                    text,
                    args.train_on_last_assistant_only,
                )
    for index, row in enumerate([case["row"] for case in cases.values()] + extra_rows):
        leaks = _leaks(row)
        if leaks:
            failures.append(f"(c) row {index}: message text holds control strings {leaks}")
    return failures


def check_prompt_parity(args, tokenizer, eval_enable_thinking: bool) -> list[str]:
    """The training render's prefix up to the model turn must equal the eval generation prompt."""
    conversation = [{"role": "user", "content": "PARITY"}, {"role": "assistant", "content": "CODE"}]
    trained = render_chat_template(tokenizer, conversation)
    prefix = trained[: trained.index("CODE")]
    failures = []
    for thinking in (True, False):
        prompt = render_chat_template(
            tokenizer, conversation[:1], add_generation_prompt=True, enable_thinking=thinking
        )
        match = prompt == prefix
        logger.info("eval enable_thinking=%s generation prompt matches the training prefix: %s", thinking, match)
        logger.info("  training prefix %r\n  eval prompt     %r", prefix, prompt)
        if thinking == eval_enable_thinking and not match:
            failures.append(
                f"(parity) training renders {prefix!r} before the answer but eval with --enable-thinking "
                f"{str(thinking).lower()} prompts {prompt!r}; run eval with the matching --enable-thinking"
            )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, help="A JSONL of SFT rows to scan for control strings in message text")
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--eval-enable-thinking", choices=["false", "true"], default="false")
    cli = parser.parse_args()
    # Halo's imports configure the root logger first, so without force the INFO verdict line never prints.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", force=True)

    args, sft_config, model_args, _ = parse_configs()
    tokenizer, eos_token_ids = build_tokenizer(args, model_args, sft_config)
    extra_rows = []
    if cli.rows:
        with cli.rows.open() as stream:
            extra_rows = [json.loads(line) for _, line in zip(range(cli.max_rows), stream, strict=False)]
    failures = check_masks(args, sft_config, tokenizer, eos_token_ids, extra_rows)
    failures += check_prompt_parity(args, tokenizer, cli.eval_enable_thinking == "true")
    for failure in failures:
        logger.error(failure)
    verdict = "FAIL" if failures else "PASS"
    logger.info("%s: %d failures, %d sample rows scanned", verdict, len(failures), len(extra_rows))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
