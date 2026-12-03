"""Prompt builders for Hopper SM90 CUDA operator synthesis.

Outputs follow the KernelBench ``ModelNew`` / ``load_inline`` contract.
Builders emit prompts; they never compile or execute kernels.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

KERNEL_BENCH_PROBLEM_STATEMENT = (
    "You write custom CUDA kernels to replace the pytorch operators in the given architecture to get speedups.\n\n"
    "You have complete freedom to choose the set of operators you want to replace. You may make the decision to "
    "replace some operators with custom CUDA kernels and leave others unchanged. You may replace multiple "
    "operators with custom implementations, consider operator fusion opportunities (combining multiple operators "
    "into a single kernel, for example, combining matmul+relu), or algorithmic changes (such as online softmax). "
    "You are only limited by your imagination.\n"
)

KERNEL_BENCH_INSTRUCTION = (
    "Optimize the architecture named Model with custom CUDA operators! Name your optimized output architecture "
    "ModelNew. Output the new code in codeblocks. Please generate real code, NOT pseudocode, make sure the code "
    "compiles and is fully functional. Just output the new model code, no other text, and NO testing code! "
)

OUTPUT_CONTRACT = """OUTPUT CONTRACT (exact KernelBench interface):
- Emit exactly one Python code block. No prose after it. No test code. No print calls.
- Define `class ModelNew(nn.Module)` at module level. Keep the `__init__` and `forward` signatures of `Model`
  identical, including argument names, order, defaults, and return shape, dtype, and device.
- `ModelNew` is constructed as `ModelNew(*get_init_inputs())`. Register weights and buffers with the same names,
  shapes, and dtypes as the reference. Do not change tensor layouts seen by callers.
- Compile CUDA C++ with `torch.utils.cpp_extension.load_inline`: pass `cpp_sources`, `cuda_sources`,
  `functions=[...]`, and `extra_cuda_cflags=[\"-O3\", \"--ptxas-options=-v\"]`. Pass no `-arch` flag: the judge's
  `TORCH_CUDA_ARCH_LIST` picks the target GPU. Call the exposed launcher from `forward` with
  `self.<module>.<function>(...)`.
- Zero PyTorch fallback delegation: no `super().forward(...)`, no call to `Model`, and no `torch.*` or `F.*`
  operator for any operator you replace. Tensor allocation (`torch.empty`, `torch.empty_like`), shape and dtype
  checks, and `.contiguous()` on inputs are allowed; arithmetic must run in your kernel.
- Dispatch on the input scalar type in the C++ launcher with `AT_DISPATCH_FLOATING_TYPES` or typed overloads.
  Preserve the reference dtype. Never downcast an FP32 op to FP16/BF16 for speed.
- Check pointers and launch geometry with `TORCH_CHECK`; keep every kernel launch on the current CUDA stream.
"""

LOAD_INLINE_SKELETON = """load_inline skeleton (adapt names and signature to the reference):
```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r'''
template <typename T>
__global__ void fused_kernel(const T* __restrict__ x, T* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i];  // replace with the fused computation
}

torch::Tensor fused_launcher(torch::Tensor x) {
  auto y = torch::empty_like(x);
  int n = (int)x.numel();
  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "fused_launcher", [&] {
    fused_kernel<scalar_t><<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
  });
  return y;
}
'''

cpp_source = "torch::Tensor fused_launcher(torch::Tensor x);"

_fused_ext = load_inline(
    name="model_new_fused",
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=["fused_launcher"],
    extra_cuda_cflags=["-O3", "--ptxas-options=-v"],
    verbose=False,
)

class ModelNew(nn.Module):
    def __init__(self, ...):  # identical to Model.__init__
        super().__init__()
        # register weights/buffers with identical names, shapes, dtypes
        self._ext = _fused_ext

    def forward(self, ...):  # identical to Model.forward
        return self._ext.fused_launcher(...)
```
"""

HOPPER_PLAYBOOK = """HOPPER SM90 / H200 PLAYBOOK (apply what fits; keep the math unchanged):
1. Fuse first. Collapse `Conv/Linear + Bias + Norm + Activation + Residual` into one launch where the data is
   local. Each intermediate written to HBM costs a round trip at about 4.8 TB/s peak on H200. Keep a tile in
   registers or shared memory, apply bias, mean/variance, activation, and residual, then store once. A single
   launch also removes per-op launch overhead. Split only when a global barrier is genuinely required.
2. Move 128 bits per thread. Use `float4` / `int4` loads and stores plus `__ldg()` for read-only inputs so the
   compiler emits `ld.global.nc.v4`. Guard the vector path: require 16-byte alignment
   (`reinterpret_cast<uintptr_t>(p) % 16 == 0`) and `i + 3 < n`, then handle the remaining elements with a scalar
   loop. Never assume power-of-two or divisible-by-four shapes. Consecutive lanes must touch consecutive 16-byte
   chunks; a strided loop destroys coalescing.
3. Reduce in registers. Use `__shfl_down_sync(0xffffffff, v, offset)` or `__shfl_xor_sync(0xffffffff, v, offset)`
   for intra-warp sums and max/min. Compute the membership mask with `__ballot_sync` before divergent branches;
   do not use `__activemask()` as a collective mask. Write one partial per warp, then a second warp reduction.
4. One-pass statistics. For LayerNorm/BatchNorm use Welford online mean and M2: `delta = x - mean; mean += delta/k;
   M2 += delta * (x - mean)`. Finish with `rsqrtf(M2 / k + eps)`. For softmax keep `m` and `l`: on each new tile
   `m_new = fmaxf(m, tile_max)`, `l = l * expf(m - m_new) + sum`, then normalize `expf(x - m_new) / l`. Subtract
   the max before `expf` so D2 (x3) cannot overflow and D4 (x-1) underflows to zero cleanly.
5. Pad shared memory. Declare `__shared__ float tile[TILE][TILE + 1]`. The extra column breaks the 32-way bank
   conflict on column reads. Keep 4x4 or 8x8 register tiles per thread for GEMM/convolution inner loops; unroll
   only fixed-trip loops with `#pragma unroll`.
6. Control resources. Annotate hot kernels with `__launch_bounds__(256, 2)` (or the measured occupancy target) and
   keep `#pragma unroll` on compile-time loops. Read `nvcc --ptxas-options=-v`: require `0 bytes spill stores,
   0 bytes spill loads` and `lmem == 0`. If registers exceed the occupancy target, shrink the tile, split phases
   into separate `__device__` functions, or shorten live ranges before changing the algorithm. Shared memory must
   fit the per-block budget; padding costs a few bytes per row and is worth it.
7. Size the grid to the GPU. For memory-bound element-wise and row ops, launch about
   `4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount` blocks and loop grid-stride:
   `for (i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x)` over `float4` chunks,
   then one scalar tail loop. Adjacent lanes still read adjacent 16-byte chunks, so the loads stay coalesced.
8. Tile GEMM and convolution in registers. Each block stages `As[BK][BM + 1]` and `Bs[BK][BN + 1]` in shared memory
   (double-buffer them with `cp.async` / `__pipeline_memcpy_async` so the next tile loads during the math), and each
   thread keeps a `TM x TN` (for example 8x8) FP32 accumulator in registers, with `#pragma unroll` on the BK loop.
   The reference matmul and conv already run TF32, so `nvcuda::wmma` with `wmma::precision::tf32` (m16n16k8) and
   FP32 accumulators is a fair match; never drop to FP16/BF16 for an FP32 task.
9. Fuse the epilogue on the accumulators. Apply bias, scale, activation, residual add, clamp, and a row or channel
   reduction to the registers that hold the GEMM/conv result, then store once. For a following norm or softmax,
   keep the row in registers or shared memory and run the Welford or online-softmax pass (item 4) in the same
   kernel. Never write an intermediate to HBM and read it back in a second launch when one block owns the data.
"""

NUMERICAL_CONTRACT = """NUMERICAL CONTRACT (hidden correctness uses four input distributions):
- D1: inputs as-is (factor 1.0); D2: float inputs scaled by 3.0; D3: scaled by 0.01; D4: negated (factor -1.0).
  All four must pass `torch.allclose` at the reference tolerance (FP32: 1e-3, FP16/BF16: 1e-2).
- Accumulate sums, dot products, mean, M2, and softmax denominators in FP32 even for FP16/BF16 inputs. Cast the
  final result back to the reference output dtype. Do not use atomics on FP16/BF16.
- Guard divisions and square roots: `fmaxf(var, 0.0f)`, `rsqrtf(var + eps)` with a small eps (for example 1e-5 for
  normalized FP32 inputs, 1e-12 when D3 makes the variance tiny), and clamp log/sqrt inputs above zero.
- Never replace `expf(x)` with `expf(x - m)` only partly: every element of a row must use the same `m`. Do not
  silently downcast FP32 weights or activations. FP32 math is not associative, so keep reductions deterministic.
"""

PRIVACY_CONTRACT = """ANSWER HYGIENE: The stored SFT target is the code block only. Do not echo this prompt, verifier feedback,
hidden test labels (D1-D4), `ptxas` statistics, speedup numbers, baseline numbers, or any analysis in the answer.
Put no benchmark value in comments or docstrings. Output the `ModelNew` code block and stop.
"""

_REPAIR_REF_BUDGET = 900
_REPAIR_PREV_BUDGET = 1400
_REPAIR_FEEDBACK_BUDGET = 1400
_REPAIR_LIMIT = 4000

_FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_THINK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
_REASONING_RE = re.compile(
    r"<(?:analysis|reasoning)\b[^>]*>.*?</(?:analysis|reasoning)\s*>", re.IGNORECASE | re.DOTALL
)
_CONTROL_RE = re.compile(
    r"</?(?:start_of_turn|end_of_turn|bos|eos|pad|think|analysis|reasoning)\b[^>]*>", re.IGNORECASE
)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_FINAL_CHANNEL_RE = re.compile(r"<\|channel\|>final<\|message\|>", re.IGNORECASE)

_PRIVILEGED_MARKERS = (
    "speedup",
    "ptxas",
    "register",
    "lmem",
    "smem",
    "geomean",
    "baseline",
    "verifier",
    "hidden",
    "tf32",
    "d1:",
    "d2:",
    "d3:",
    "d4:",
)

_STAT_FIELDS = (
    ("compiled", ("compiled", "compiles", "build_ok")),
    ("correct", ("correct", "correctness", "passed", "all_correct")),
    ("speedup", ("speedup", "speedup_vs_tf32", "speedup_vs_torch", "geomean_speedup")),
    ("time_ms", ("time_ms", "runtime_ms", "latency_ms", "mean_ms", "runtime")),
    ("regs", ("registers", "regs", "reg", "num_regs")),
    ("lmem", ("lmem", "local_mem", "spill", "spill_bytes")),
    ("smem", ("smem", "shared_mem", "shared_memory")),
    ("hidden", ("hidden", "configs_passed", "correct_configs")),
)


def _clip(text: str, limit: int) -> str:
    """Keep the head and tail of a long string so signatures survive clipping."""
    if len(text) <= limit:
        return text
    head = int(limit * 0.6)
    tail = limit - head
    marker = "\n# ... [clipped by prompt builder] ...\n"
    return text[:head] + marker + text[-tail:]


def _format_stats(stats: Mapping[str, object]) -> str:
    """Render a verifier stats mapping as one compact, ordered line."""
    parts: list[str] = []
    for label, keys in _STAT_FIELDS:
        for key in keys:
            if key in stats:
                value = stats[key]
                parts.append(f"{label}={value}")
                break
    if "ptxas" in stats:
        parts.append(f"ptxas={stats['ptxas']}")
    if not parts:
        return "no measured stats supplied"
    return "; ".join(parts)


def _feedback_labels(feedback: str) -> list[str]:
    """Name the verifier signals present in a feedback string."""
    text = feedback.lower()
    labels: list[str] = []
    if "nvcc" in text or "error:" in text or "fatal error" in text or "expected" in text:
        labels.append("compile")
    if "allclose" in text or "mismatch" in text or "correctness" in text or re.search(r"\bd[1-4]\b", text):
        labels.append("correctness")
    if "lmem" in text or "spill" in text or "ptxas" in text or "registers" in text or "smem" in text:
        labels.append("resources")
    if "speedup" in text or "tf32" in text or "geomean" in text:
        labels.append("speedup")
    if "illegal" in text or "runtimeerror" in text or "launch" in text:
        labels.append("runtime")
    return labels or ["unclassified"]


def _guidance_for(label: str) -> str:
    """Give one short repair rule for a verifier signal."""
    rules = {
        "compile": "Fix the exact nvcc diagnostic. Keep the ModelNew interface and load_inline flags unchanged.",
        "correctness": "Pass D1-D4 with torch.allclose. Accumulate in FP32 and guard eps; keep FP32 dtype in FP32.",
        "resources": "Get lmem/spill to zero. Shrink the tile or live ranges; use __launch_bounds__ and #pragma unroll.",
        "speedup": "Compare against TF32 PyTorch on H200. Fuse ops, widen loads to 128 bits, and raise occupancy.",
        "runtime": "Fix the launch geometry, pointer, or dtype fault at its cause. Do not add a PyTorch fallback.",
        "unclassified": "Read the verifier output literally, fix its cause, and keep the ModelNew interface intact.",
    }
    return rules[label]


def _feedback_framing(feedback: str, limit: int) -> str:
    """Frame raw verifier text with a compact diagnosis and a repair rule."""
    labels = _feedback_labels(feedback)
    rules = "\n".join(f"- [{label}] {_guidance_for(label)}" for label in labels)
    body = _clip(feedback.strip(), max(256, limit - len(rules) - 160))
    return f"VERIFIER SIGNAL: {', '.join(labels)}\n{rules}\nRAW FEEDBACK:\n{body}\n"


def build_direct_cuda_prompt(ref_code: str, include_hopper_playbook: bool = True) -> str:
    """Build a first-pass KernelBench prompt for one reference architecture."""
    parts = [KERNEL_BENCH_PROBLEM_STATEMENT]
    if include_hopper_playbook:
        parts.append(HOPPER_PLAYBOOK)
        parts.append("\n")
    parts.append("REFERENCE ARCHITECTURE (model.py):\n```python\n" + ref_code.strip() + "\n```\n\n")
    parts.append(OUTPUT_CONTRACT)
    parts.append("\n")
    parts.append(LOAD_INLINE_SKELETON)
    parts.append("\n")
    parts.append(NUMERICAL_CONTRACT)
    parts.append("\n")
    parts.append(PRIVACY_CONTRACT)
    parts.append("\n")
    parts.append(KERNEL_BENCH_INSTRUCTION)
    return "".join(parts)


def build_repair_feedback_prompt(ref_code: str, prev_code: str, verifier_feedback: str) -> str:
    """Build a compact (< 4000 chars) repair prompt from verifier feedback.

    The framing names the nvcc, ptxas, D1-D4, or speedup signal and caps its own section at
    1400 chars. Reference and previous code are head/tail clipped so the whole prompt fits.
    """
    framing = _feedback_framing(verifier_feedback, _REPAIR_FEEDBACK_BUDGET)
    header = (
        "Fix the submitted ModelNew. Keep its __init__/forward signatures, dtypes, and CUDA-only implementation.\n\n"
        "REFERENCE ARCHITECTURE:\n"
    )
    footer = (
        "\nPREVIOUS SUBMISSION:\n"
        "\nOUTPUT: one corrected Python code block with ModelNew. No prose, no tests. " + PRIVACY_CONTRACT
    )
    available = _REPAIR_LIMIT - len(header) - len(footer) - len(framing) - 128
    ref_budget = min(_REPAIR_REF_BUDGET, available // 3)
    prev_budget = min(_REPAIR_PREV_BUDGET, available - ref_budget)
    ref = _clip(ref_code.strip(), ref_budget)
    prev = _clip(prev_code.strip(), prev_budget)
    return header + "```python\n" + ref + "\n```\n" + framing + footer + "```python\n" + prev + "\n```\n"


def build_contrastive_l1_prompt(
    ref_code: str,
    k1_code: str,
    k1_stats: Mapping[str, object],
    k2_code: str,
    k2_stats: Mapping[str, object],
) -> str:
    """Build a CUDA-L1 style contrastive prompt that asks for a faster, verified K3."""
    k1 = _clip(k1_code.strip(), 2600)
    k2 = _clip(k2_code.strip(), 2600)
    return (
        KERNEL_BENCH_PROBLEM_STATEMENT
        + "You get two verified CUDA solutions for the same architecture. K1 is slower; K2 is faster.\n"
        + "Compare them, identify the mechanism behind K2's advantage (fusion, HBM traffic, coalescing, vector "
        + "width, register pressure, occupancy, warp reduction, or softmax reformulation), then synthesize K3.\n"
        + "K3 must keep K2's correctness on D1-D4 and be strictly faster than K2 on H200. Do not copy K2; use its "
        + "mechanism and remove its remaining bottleneck.\n"
        + "Find K2's remaining bottleneck in this order: an intermediate that still makes an HBM round trip (fuse "
        + "it into the epilogue), scalar loads (move to float4 with a scalar tail), a grid that does not fill the "
        + "SMs (size it to the SM count and loop grid-stride), and spills or bank conflicts (register micro-tiles, "
        + "[T][T + 1] shared tiles, __launch_bounds__).\n\n"
        + "REFERENCE ARCHITECTURE:\n```python\n"
        + ref_code.strip()
        + "\n```\n\n"
        + "K1 (SLOWER):\n"
        + _format_stats(k1_stats)
        + "\n```python\n"
        + k1
        + "\n```\n\n"
        + "K2 (FASTER):\n"
        + _format_stats(k2_stats)
        + "\n```python\n"
        + k2
        + "\n```\n\n"
        + HOPPER_PLAYBOOK
        + "\n"
        + OUTPUT_CONTRACT
        + "\n"
        + NUMERICAL_CONTRACT
        + "\n"
        + PRIVACY_CONTRACT
        + "\n"
        + KERNEL_BENCH_INSTRUCTION
    )


def sanitize_sft_answer(code: str) -> str:
    """Remove privileged context left in comments of an extracted answer."""
    kept: list[str] = []
    for line in code.splitlines():
        head, sep, comment = line.partition("#")
        if sep and any(marker in comment.lower() for marker in _PRIVILEGED_MARKERS):
            if head.strip():
                kept.append(head.rstrip())
            continue
        kept.append(line)
    return "\n".join(kept).strip() + "\n"


def extract_python_code_block(text: str) -> str:
    """Extract the ModelNew code block from a model reply with reasoning markers."""
    cleaned = _THINK_RE.sub("", text)
    cleaned = _REASONING_RE.sub("", cleaned)
    cleaned = _HTML_COMMENT_RE.sub("", cleaned)
    final_channel = _FINAL_CHANNEL_RE.search(cleaned)
    if final_channel:
        cleaned = cleaned[final_channel.end() :]
    cleaned = _CONTROL_RE.sub("", cleaned)
    cleaned = _SPECIAL_TOKEN_RE.sub("", cleaned)

    blocks = [body.strip("\n") for _, body in _FENCE_RE.findall(cleaned)]
    if not blocks:
        tail = cleaned.rsplit("```python", 1)[-1].rsplit("```py", 1)[-1]
        candidate = tail.split("```", 1)[0].strip("\n")
        return (candidate or cleaned.strip()) + "\n"

    for block in reversed(blocks):
        if "class ModelNew" in block:
            return block.strip() + "\n"
    for block in reversed(blocks):
        if "load_inline" in block or "class Model" in block:
            return block.strip() + "\n"
    return blocks[-1].strip() + "\n"
