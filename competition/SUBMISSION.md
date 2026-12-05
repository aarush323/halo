# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none (will be updated as partner platforms are used)
- Team lead: @aarush323
- Branch of the public fork that holds the final code: work

## What changed and why

We post-train `google/gemma-4-26B-A4B-it` with Halo LoRA SFT (rank 32, alpha 64) on 254 synthetic CUDA rows: 196 come from the base model's own answers that passed the grader, 45 from a `gemma-4-31b-it` teacher slice, and 13 are DeepSeek-V4.1-Flash repairs of failed attempts. Every row keeps the model's reasoning plus the visible code, and selection caps two rows per task and eight distinct tasks per op-graph family. Training ran for 254 steps on 2x H200 (the full dataset and recipe are filed in the manifest). The point is rejection-sampled self-distillation: the adapter learns from answers the model itself could get right, so the reasoning style it imitates is one it already produces.

## Result

On all 197 KernelBench-Verified L1/L2 tasks, compiled tasks rise from 45 to 93 and correct tasks from 11 to 22 (one sample per task, seed 42; the correct-count gain has p=0.052). Correct-and-faster counts rise from 5 to 9 (>1x) and from 2 to 4 (>1.5x), while the correct-only geomean speedup falls from 0.543 to 0.377 because more hard tasks are solved. On 24 NVIDIA ComputeEval problems, passed rises from 11 to 14 and compiled from 14 to 15, not significant at this size. The internal 48-task dev set moves 8 to 10 under the Halo prompt but 30 to 27 under the official KernelBench prompt, and 120 general sentinel items slip from 0.875 to 0.858. All conditions are in the manifest's `result.conditions`; the report in `competition/reports/` carries every table and its source file.

## How to reproduce

```bash
# base side (also run.command in submission.yaml)
python3 competition/pipeline/score_kb197.py --model google/gemma-4-26B-A4B-it --seed 42 --output /tmp/kb197-base-42
# fine-tuned side (eval_command in submission.yaml; the judges set MODEL and SEED)
MODEL=<checkpoint-repo> SEED=42 python3 competition/pipeline/score_kb197.py --model "$MODEL" --seed "$SEED" --output "/tmp/kb197-$SEED"
```

One H200, about 45 minutes per arm with the model download. The measured arms ran in the public `vllm-0.32.0-1.3.0` Halo image; on the plain `hopper-1.3.0` image the same command prints `engine=transformers` and scores the same protocol with no installs. The eval code is new relative to `base_commit`, so the base model is scored with this same command rather than at the base checkout.

## What it builds on

- [Halo](https://github.com/whitecircle/halo) competition branch `2ffbfc15`: framework and starting point.
- [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified) at `3fdf6fec` (MIT): the 197-task suite, hidden tests and the official prompt we compare under.
- [NVIDIA ComputeEval](https://github.com/NVIDIA/compute-eval) at `60301f09` (prompt contract `0970b85c`): the 24-problem slice and its grading.
- Gemma 4 weights: `google/gemma-4-26B-A4B-it` at `4d7ae498` and `google/gemma-4-31b-it` as the teacher.

## Limits

One sample per task and one measured seed; the correct-count gain is not conventionally significant at 197 tasks. The official-prompt dev48 arm regresses, the sentinel mean slips slightly, and the ComputeEval gain is small. Only Gemma-4 26B-A4B was tested, and the recipe has not been tried on other families. The manifest's `limitations` field repeats these in full.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aarush323, 2026-12-03
- Rules read and accepted by: @prathameshk421, 2026-12-03
