"""The KernelBench-Verified upstream prompt and code extraction, vendored verbatim (MIT, Meta Platforms).

Source: facebookresearch/kernel_bench_verified at 3fdf6fec7372a4d0cb682635f00e7bdcbc55d50e,
``src/prompt_constructor.py`` (``prompt_generate_custom_cuda_from_prompt_template``, fp32) and
``src/utils.py`` (``extract_first_code``). Keep the text byte-identical so scores compare with the leaderboard.
"""

import ast
import re

SYSTEM_PROMPT = "You are a helpful assistant"
PROBLEM_STATEMENT = "You write custom CUDA kernels to replace the pytorch operators in the given architecture to get speedups. \n\n    You have complete freedom to choose the set of operators you want to replace. You may make the decision to replace some operators with custom CUDA kernels and leave others unchanged. You may replace multiple operators with custom implementations, consider operator fusion opportunities (combining multiple operators into a single kernel, for example, combining matmul+relu), or algorithmic changes (such as online softmax). You are only limited by your imagination.\n\n"
PROBLEM_INSTRUCTION = "\nOptimize the architecture named Model with custom CUDA operators! Name your optimized output architecture ModelNew. Output the new code in codeblocks. Please generate real code, NOT pseudocode, make sure the code compiles and is fully functional. Just output the new model code, no other text, and NO testing code! \n\n"
EXAMPLE_ARCH = "# Copyright (c) Meta Platforms, Inc. and affiliates.\n# All rights reserved.\n#\n# This source code is licensed under the license found in the\n# LICENSE file in the root directory of this source tree.\n\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n\nclass Model(nn.Module):\n    def __init__(self) -> None:\n        super().__init__()\n\n    def forward(self, a, b):\n        return a + b\n\n\ndef get_inputs():\n    # randomly generate input tensors based on the model architecture\n    a = torch.randn(1, 128).cuda()\n    b = torch.randn(1, 128).cuda()\n    return [a, b]\n\n\ndef get_init_inputs():\n    # randomly generate tensors required for initialization based on the model architecture\n    return []\n"
# Upstream strips test inputs from these prompts so a kernel cannot special-case them.
STRIP_TEST_CONFIG_TASKS = frozenset({"level1/90", "level1/100", "level3/35", "level3/47"})
EXAMPLE_NEW_ARCH = '# Copyright (c) Meta Platforms, Inc. and affiliates.\n# All rights reserved.\n#\n# This source code is licensed under the license found in the\n# LICENSE file in the root directory of this source tree.\n\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\nfrom torch.utils.cpp_extension import load_inline\n\n# Define the custom CUDA kernel for element-wise addition\nelementwise_add_source = """\n#include <torch/extension.h>\n#include <cuda_runtime.h>\n\n__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {\n    int idx = blockIdx.x * blockDim.x + threadIdx.x;\n    if (idx < size) {\n        out[idx] = a[idx] + b[idx];\n    }\n}\n\ntorch::Tensor elementwise_add_cuda(torch::Tensor a, torch::Tensor b) {\n    auto size = a.numel();\n    auto out = torch::zeros_like(a);\n\n    const int block_size = 256;\n    const int num_blocks = (size + block_size - 1) / block_size;\n\n    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);\n\n    return out;\n}\n"""\n\nelementwise_add_cpp_source = (\n    "torch::Tensor elementwise_add_cuda(torch::Tensor a, torch::Tensor b);"\n)\n\n# Compile the inline CUDA code for element-wise addition\nelementwise_add = load_inline(\n    name="elementwise_add",\n    cpp_sources=elementwise_add_cpp_source,\n    cuda_sources=elementwise_add_source,\n    functions=["elementwise_add_cuda"],\n    verbose=True,\n    extra_cflags=[""],\n    extra_ldflags=[""],\n)\n\n\nclass ModelNew(nn.Module):\n    def __init__(self) -> None:\n        super().__init__()\n        self.elementwise_add = elementwise_add\n\n    def forward(self, a, b):\n        return self.elementwise_add.elementwise_add_cuda(a, b)\n'


def strip_test_config(arch_src):
    """Keep the imports and the Model class, dropping ``get_inputs``, ``get_init_inputs`` and test constants."""
    lines = arch_src.split("\n")
    last_class_end = len(lines)
    in_class = False
    for i, line in enumerate(lines):
        if line.startswith("class "):
            in_class = True
        elif in_class and line.strip() and not line.startswith((" ", "\t", "import ", "from ")):
            last_class_end = i
            break
    return "\n".join(lines[:last_class_end]).rstrip()


def build_kernelbench_prompt(arch_src):
    """Return the upstream fp32 user prompt for one reference architecture file."""
    prompt = PROBLEM_STATEMENT
    prompt += f"""
        Here's an example to show you the syntax of inline embedding custom CUDA operators in torch: The example given architecture is: \n
        ``` \n
        {EXAMPLE_ARCH}
        ``` \n
        The example new arch with custom CUDA kernels looks like this:
        ```
        {EXAMPLE_NEW_ARCH}
        ``` \n
        """
    prompt += f"""
    You are given the following architecture: \n
    ```
    {arch_src}
    ```
    """
    return prompt + PROBLEM_INSTRUCTION


def build_kernelbench_messages(arch_src, task_id):
    """Return the chat messages the upstream harness sends: its default system line, then the prompt."""
    if task_id in STRIP_TEST_CONFIG_TASKS:
        arch_src = strip_test_config(arch_src)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_kernelbench_prompt(arch_src)},
    ]


def extract_first_code(output_string, code_language_types=("python", "cpp")):
    """Return the first fenced block of the visible answer as upstream reads it, or ``None`` on a miss."""
    think_close_idx = output_string.rfind("</think>")
    if think_close_idx != -1:
        output_string = output_string[think_close_idx + len("</think>") :]
    trimmed = output_string.strip()
    code_match = re.search(r"```(.*?)```", trimmed, re.DOTALL)
    if code_match:
        code = code_match.group(1).strip()
        for code_type in code_language_types:
            if code.startswith(code_type):
                code = code[len(code_type) :].strip()
        return code
    if "class ModelNew" in trimmed:
        lines = trimmed.splitlines()
        start_idx = next(
            (i for i, ln in enumerate(lines) if ln.lstrip().startswith(("import torch", "from torch", "import "))),
            None,
        )
        if start_idx is not None:
            cand_lines = lines[start_idx:]
            for end in range(len(cand_lines), 0, -1):
                attempt = "\n".join(cand_lines[:end])
                if "class ModelNew" not in attempt:
                    break
                try:
                    ast.parse(attempt)
                    return attempt
                except SyntaxError:
                    continue
    return None
