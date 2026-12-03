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

JUDGE_RULES = """JUDGE RULES (a violation fails the task):
- `extra_cuda_cflags` may hold only -O0..-O3, -std=c++17, --use_fast_math, -lineinfo, --expt-relaxed-constexpr and
  --ptxas-options=-v. No extra_ldflags, extra_include_paths or build_directory.
- CUDA source: no cuBLAS/cuDNN, no `at::`/`torch::` compute call (matmul, sum, max, softmax, conv, norm), no new
  stream, graph or host sync. Use `fmaxf`/`fminf`. Include <ATen/cuda/CUDAContext.h> for the stream.
- FP32 task: no half or bfloat16 type, and never name a variable `half` (`half * x` reads as a cast).
- Python: no try/except, getattr, `.data` or dunder attribute. `__init__` only builds nn modules, parameters and
  buffers: no `.cuda()`, `.to()`, `math.*`, `torch.linspace`, `.reshape()` or other tensor operations there.
- `forward` returns a new tensor (never an input or a view of one), never writes an input in place, and launches
  your kernel on every call.
"""

LOAD_INLINE_SKELETON = """load_inline skeleton for element-wise and row work (adapt names and signature to the reference):
```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_source = r'''
#include <ATen/cuda/CUDAContext.h>

template <typename T>
__device__ __forceinline__ T op(T v) { return v; }  // the fused math for one element

template <typename T>
__global__ void fused_kernel(const T* __restrict__ x, T* __restrict__ y, long n) {
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
    y[i] = op(__ldg(x + i));
}

__global__ void fused_kernel_f4(const float4* __restrict__ x, float4* __restrict__ y, long n4) {
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n4; i += (long)gridDim.x * blockDim.x) {
    float4 v = __ldg(x + i);
    v.x = op(v.x); v.y = op(v.y); v.z = op(v.z); v.w = op(v.w);
    y[i] = v;
  }
}

torch::Tensor fused_launcher(torch::Tensor x_in) {
  auto x = x_in.contiguous();
  auto y = torch::empty_like(x);
  const long n = x.numel();
  const int threads = 256, blocks = 4 * at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (x.scalar_type() == at::kFloat && n % 4 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0) {
    fused_kernel_f4<<<blocks, threads, 0, stream>>>(reinterpret_cast<const float4*>(x.data_ptr<float>()),
                                                    reinterpret_cast<float4*>(y.data_ptr<float>()), n / 4);
  } else {
    AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "fused_launcher", [&] {
      fused_kernel<scalar_t><<<blocks, threads, 0, stream>>>(x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
    });
  }
  return y;
}
'''

_fused_ext = load_inline(
    name="model_new_fused",
    cpp_sources="torch::Tensor fused_launcher(torch::Tensor x_in);",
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

TILED_GEMM_SKELETON = """load_inline skeleton for matmul/linear/conv work (TF32 wmma tile + fused epilogue; a conv becomes an implicit GEMM
with K = C_in * kh * kw and the A tile gathered from the input):
```python
cuda_source = r'''
#include <ATen/cuda/CUDAContext.h>
#include <mma.h>
using namespace nvcuda;
constexpr int BM = 64, BN = 64, BK = 16, LDS = BK + 4, LDC = BN + 4;

__global__ void __launch_bounds__(128) gemm_epilogue_kernel(const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, float* __restrict__ y, int M, int N, int K) {
  __shared__ __align__(32) float As[BM][LDS];
  __shared__ __align__(32) float Bs[BN][LDS];
  __shared__ __align__(32) float Cs[BM][LDC];
  const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN, warp = threadIdx.x / 32;
  const int wm = (warp / 2) * 32, wn = (warp % 2) * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc[2][2];
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int t = threadIdx.x; t < BM * BK; t += blockDim.x) {  // zero-fill the edges
      int r = t / BK, c = t % BK, k = k0 + c;
      As[r][c] = (row0 + r < M && k < K) ? __ldg(x + (size_t)(row0 + r) * K + k) : 0.0f;
      Bs[r][c] = (col0 + r < N && k < K) ? __ldg(w + (size_t)(col0 + r) * K + k) : 0.0f;
    }
    __syncthreads();
    for (int kk = 0; kk < BK; kk += 8) {
      wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fa[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> fb[2];
      for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(fa[i], &As[wm + 16 * i][kk], LDS);
        wmma::load_matrix_sync(fb[i], &Bs[wn + 16 * i][kk], LDS);
        for (int e = 0; e < fa[i].num_elements; ++e) fa[i].x[e] = wmma::__float_to_tf32(fa[i].x[e]);
        for (int e = 0; e < fb[i].num_elements; ++e) fb[i].x[e] = wmma::__float_to_tf32(fb[i].x[e]);
      }
      for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j)
    wmma::store_matrix_sync(&Cs[wm + 16 * i][wn + 16 * j], acc[i][j], LDC, wmma::mem_row_major);
  __syncthreads();
  for (int t = threadIdx.x; t < BM * BN; t += blockDim.x) {  // fused epilogue: one HBM write
    int r = t / BN, c = t % BN, gr = row0 + r, gc = col0 + c;
    if (gr < M && gc < N) y[(size_t)gr * N + gc] = fmaxf(Cs[r][c] + b[gc], 0.0f);
  }
}

torch::Tensor gemm_epilogue(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kFloat, "float32 CUDA input");
  auto xc = x.contiguous(), wc = w.contiguous(), bc = b.contiguous();
  const int M = xc.size(0), K = xc.size(1), N = wc.size(0);
  auto y = torch::empty({M, N}, xc.options());
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
  gemm_epilogue_kernel<<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
      xc.data_ptr<float>(), wc.data_ptr<float>(), bc.data_ptr<float>(), y.data_ptr<float>(), M, N, K);
  return y;
}
'''
```
Build it with the same load_inline call (functions=["gemm_epilogue"], extra_cuda_cflags=["-O3", "--ptxas-options=-v"])
and call it from ModelNew.forward with the registered weight and bias.
"""

HOPPER_PLAYBOOK = """HOPPER SM90 / H200 PLAYBOOK (apply what fits; keep the math unchanged):
1. Pick what to replace. Memory-bound chains (element-wise, norm, softmax, reduction, pooling) are where a custom
   kernel wins: fuse the whole chain into one launch. A large FP32 matmul or conv in the reference already runs on
   TF32 tensor cores, and a scalar FP32 loop cannot match it. Beat it only with `nvcuda::wmma` TF32 tiles and a fused
   epilogue, never by dropping to FP16/BF16.
2. Fuse first. Each intermediate written to HBM costs a full write and read at about 4.8 TB/s. Keep the tile in
   registers or shared memory through bias, scale, activation, norm, residual, clamp and pooling, then store once.
   Both models run in eval(): BatchNorm uses running_mean/running_var (fold it into a per-channel scale and shift
   inside the kernel) and Dropout is the identity.
3. Move 128 bits per thread. Use `float4` loads and stores plus `__ldg()` on read-only inputs. Guard the vector path
   with 16-byte pointer alignment and `i + 3 < n`, then run a scalar tail. Never assume divisible or power-of-two
   shapes. Consecutive lanes touch consecutive 16-byte chunks. For a reduction over a strided dim, map lanes to the
   contiguous dim and loop over the reduced dim.
4. Size the grid to the GPU. Element-wise: about `4 * multiProcessorCount` blocks with a grid-stride loop. Rows: one
   warp per row up to 1024 floats, one block per row above that. Broadcast a per-channel bias with a 2D grid
   (`blockIdx.y = n * C + c`) so the channel index costs no division per element.
5. Reduce in registers. `__shfl_xor_sync(0xffffffff, v, o)` inside a warp, one partial per warp in shared memory,
   then one more warp pass. Welford: `d = x - mean; mean += d / k; m2 += d * (x - mean)`. Online softmax:
   `m_new = fmaxf(m, x); l = l * expf(m - m_new) + expf(x - m_new)`. Subtract the row max before every `expf`.
6. Pipeline tile loads. In a K loop, copy tile k+1 into a second shared buffer with `__pipeline_memcpy_async`
   (`#include <cuda_pipeline.h>`, 16-byte aligned chunks, plain loads for edges), `__pipeline_commit()`, then
   `__pipeline_wait_prior(1)` and `__syncthreads()` before the math on tile k. Two buffers are enough.
7. Tile at three levels: a block tile (BM x BN x BK) in shared memory, a 32 x 32 warp tile, and a 2x2 to 8x8 FP32
   accumulator per thread or wmma fragment. Pad shared rows by 4 floats or XOR-swizzle the column
   (`col ^ (row & 7)`) to remove bank conflicts. Read every dim at runtime; template only the tile sizes.
8. Control registers with `__launch_bounds__(threads, minBlocks)`, never with a flag: the judge
   rejects `--maxrregcount`, `-Xptxas` and `-G`. Require `0 bytes spill stores`; shrink the tile or split phases into
   `__device__` functions before you change the algorithm.
9. Skinny GEMM (fewer than 132 output tiles, long K): split K across blocks, write FP32 partials to a `torch::empty`
   scratch tensor and reduce them in a second kernel on the same stream. Group tiles along M (GROUP_M = 8) so a
   strip of A stays in the 50 MB L2.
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
    ("coverage", ("custom_fraction",)),
    ("compiled", ("compiled", "compiles", "build_ok")),
    ("correct", ("correct", "correctness", "passed", "all_correct")),
    ("speedup", ("speedup", "speedup_vs_tf32", "speedup_vs_torch", "geomean_speedup")),
    ("time_ms", ("time_ms", "runtime_ms", "latency_ms", "mean_ms", "runtime")),
    ("regs", ("registers", "regs", "reg", "num_regs")),
    ("lmem", ("lmem", "local_mem", "spill", "spill_bytes")),
    ("smem", ("smem", "shared_mem", "shared_memory")),
    ("hidden", ("hidden", "configs_passed", "correct_configs")),
)


_TENSOR_CORE_REF_RE = re.compile(
    r"nn\.(?:Linear|Bilinear|Conv\w*)\b|torch\.(?:matmul|mm|bmm|addmm|baddbmm|einsum)\b|F\.(?:linear|conv\w*)\b|\s@\s"
)


def uses_tensor_core_tiles(ref_code: str) -> bool:
    """Whether the reference holds a matmul, linear or conv that the TF32 wmma skeleton serves."""
    return bool(_TENSOR_CORE_REF_RE.search(ref_code))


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
    parts.extend([JUDGE_RULES, "\n"])
    parts.append(TILED_GEMM_SKELETON if uses_tensor_core_tiles(ref_code) else LOAD_INLINE_SKELETON)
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
        + JUDGE_RULES
        + "\n"
        + NUMERICAL_CONTRACT
        + "\n"
        + PRIVACY_CONTRACT
        + "\n"
        + KERNEL_BENCH_INSTRUCTION
    )


_PREPROCESSOR_RE = re.compile(r"^\s*#(?:include|define|undef|pragma|if|ifdef|ifndef|elif|else|endif)\b")


def sanitize_sft_answer(code: str) -> str:
    """Remove privileged context left in comments of an extracted answer."""
    kept: list[str] = []
    for line in code.splitlines():
        if _PREPROCESSOR_RE.match(line):
            kept.append(line)
            continue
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


def format_kernel_answer(code: str) -> str:
    """Wrap one ModelNew module in the single ```python fence that the eval extractor takes."""
    body = code.strip()
    if body.startswith("```"):
        body = extract_python_code_block(body).strip()
    return f"```python\n{body}\n```"
