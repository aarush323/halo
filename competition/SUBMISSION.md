# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, openrouter (what ran where is in section 6 of the manifest)
- Team lead: @aarush323
- Branch of the public fork that holds the final code: work
- Adapter: `prathameshk421/gemma-4-26b-a4b-halo-v3-sft` · Dataset: `prathameshk421/halo-v3-gemma-cuda-sft` (both public by the final submission; the dataset repo also holds the agent trajectories archive)

## What changed and why

We post-train `google/gemma-4-26B-A4B-it` with Halo LoRA SFT (rank 32, alpha 64) on 254 synthetic CUDA rows: 196 come from the base model's own answers that passed the grader, 45 from a `gemma-4-31b-it` teacher slice, and 13 are DeepSeek-V4.1-Flash repairs of failed attempts. Every row keeps the model's reasoning plus the visible code, and selection caps two rows per task and eight distinct tasks per op-graph family. Training ran for 254 steps on 2x H200 (the full dataset and recipe are filed in the manifest). The point is rejection-sampled self-distillation: the adapter learns from answers the model itself could get right, so the reasoning style it imitates is one it already produces.

## Result

On all 197 KernelBench-Verified L1/L2 tasks, compiled tasks rise from 45 to 93 and correct tasks from 11 to 22 (one sample per task, seed 42; the correct-count gain has p=0.052). Correct-and-faster counts rise from 5 to 9 (>1x) and from 2 to 4 (>1.5x), while the correct-only geomean speedup falls from 0.543 to 0.377 because more hard tasks are solved. The internal 48-task dev set moves 8 to 10 under the Halo prompt but 30 to 27 under the official KernelBench prompt, and 120 general sentinel items slip from 0.875 to 0.858. All conditions are in the manifest's `result.conditions`; the report in `competition/reports/` carries every table and its source file.

On 24 NVIDIA ComputeEval problems (secondary eval, three seeds rerun with the judges' protocol, one sample per problem, temperature 0.2, top_p 0.95), the adapter shows no gain: passed 11, 11 and 12 for the base against 14, 11 and 7 for the adapter (mean 11.33 against 10.67), with higher variance for the adapter (sd 3.51 against 0.58) and more endings without an extractable file on seed 44 (11 of 24 problems against 7). None of the per-seed differences is significant (p 0.45, 1.0, 0.18). Every per-seed point, including compiled counts, is in the manifest's `result.points`, and the settings and paired tests are in `competition/artifacts/compute_eval/report.json`.

## How to reproduce

```bash
# base side (also run.command in submission.yaml)
python3 competition/pipeline/score_kb197.py --model google/gemma-4-26B-A4B-it --seed 42 --output /tmp/kb197-base-42
# fine-tuned side (eval_command in submission.yaml; the judges set MODEL and SEED)
MODEL=<checkpoint-repo> SEED=42 python3 competition/pipeline/score_kb197.py --model "$MODEL" --seed "$SEED" --output "/tmp/kb197-$SEED"
# secondary ComputeEval eval, same base/fine-tuned pattern, in the vLLM image:
#   python3 competition/score_compute_eval.py --model <repo> --seed <SEED> --output /tmp/compute-eval-<SEED>
```

One H200, about 45 minutes per KernelBench arm with the model download. `score_kb197.py` runs in the public Halo images with no installs: `vllm-0.32.0-1.3.0` (`engine=vllm`, the measured arms) and `hopper-1.3.0` (`engine=transformers`). The ComputeEval eval needs the vLLM image for serving and grading (`vllm-0.32.0-1.3.0`); the ComputeEval dataset is public and not gated, downloaded at the pinned revision with its sha256 checked at run time, so none of it is redistributed here. The eval code is new relative to `base_commit`, so the base model is scored with this same command rather than at the base checkout.

## What it builds on

- [Halo](https://github.com/whitecircle/halo) competition branch `2ffbfc15`: framework and starting point.
- [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified) at `3fdf6fec` (MIT): the 197-task suite, hidden tests and the official prompt we compare under.
- [NVIDIA ComputeEval](https://github.com/NVIDIA/compute-eval) at `60301f09` (prompt contract `0970b85c`, NVIDIA Evaluation Dataset License): the 24-problem slice and its grading, downloaded by the eval at run time and never redistributed.
- Gemma 4 weights: `google/gemma-4-26B-A4B-it` at `4d7ae498` and `google/gemma-4-31b-it` as the teacher.

## Limits

One sample per task and one measured seed (42) for KernelBench, and the judges' three-seed rerun is not measured here; the correct-count gain is not conventionally significant at 197 tasks. Single-seed gains on this model can be noisy: the ComputeEval secondary eval over three seeds shows no gain and more variance, with the adapter ending without an extractable file on 11 of 24 problems at seed 44 against 7, and the first seed's gain did not reproduce. The official-prompt dev48 arm regresses and the sentinel mean slips slightly. Only Gemma-4 26B-A4B was tested, and the recipe has not been tried on other families. The manifest's `limitations` field repeats these in full.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aarush323, 2026-12-03
- Rules read and accepted by: @prathameshk421, 2026-12-03
