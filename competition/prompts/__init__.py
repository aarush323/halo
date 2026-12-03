"""Prompt builders for Hopper CUDA kernel synthesis."""

from .hopper_cuda_prompts import (
    HOPPER_PLAYBOOK,
    JUDGE_RULES,
    KERNEL_BENCH_INSTRUCTION,
    LOAD_INLINE_SKELETON,
    NUMERICAL_CONTRACT,
    OUTPUT_CONTRACT,
    TILED_GEMM_SKELETON,
    build_contrastive_l1_prompt,
    build_direct_cuda_prompt,
    build_repair_feedback_prompt,
    extract_python_code_block,
    format_kernel_answer,
    sanitize_sft_answer,
    uses_tensor_core_tiles,
)

__all__ = [
    "HOPPER_PLAYBOOK",
    "JUDGE_RULES",
    "LOAD_INLINE_SKELETON",
    "KERNEL_BENCH_INSTRUCTION",
    "NUMERICAL_CONTRACT",
    "OUTPUT_CONTRACT",
    "TILED_GEMM_SKELETON",
    "build_contrastive_l1_prompt",
    "build_direct_cuda_prompt",
    "build_repair_feedback_prompt",
    "extract_python_code_block",
    "format_kernel_answer",
    "sanitize_sft_answer",
    "uses_tensor_core_tiles",
]
