"""Prompt builders for Hopper CUDA kernel synthesis."""

from .hopper_cuda_prompts import (
    HOPPER_PLAYBOOK,
    KERNEL_BENCH_INSTRUCTION,
    NUMERICAL_CONTRACT,
    OUTPUT_CONTRACT,
    build_contrastive_l1_prompt,
    build_direct_cuda_prompt,
    build_repair_feedback_prompt,
    extract_python_code_block,
    sanitize_sft_answer,
)

__all__ = [
    "HOPPER_PLAYBOOK",
    "KERNEL_BENCH_INSTRUCTION",
    "NUMERICAL_CONTRACT",
    "OUTPUT_CONTRACT",
    "build_contrastive_l1_prompt",
    "build_direct_cuda_prompt",
    "build_repair_feedback_prompt",
    "extract_python_code_block",
    "sanitize_sft_answer",
]
