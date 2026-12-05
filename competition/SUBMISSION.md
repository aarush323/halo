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

## What it is

A LoRA adapter for `google/gemma-4-26B-A4B-it` that writes CUDA kernels for PyTorch modules. You give the model a PyTorch reference module. It writes a `ModelNew` class with an inline CUDA kernel. On the 197 KernelBench-Verified L1/L2 tasks, the adapter's kernels compile on 93 tasks, against 45 for the base model.

The adapter is small, so it runs where the base model runs. We serve it with vLLM 0.32.0 on one H200.

## How we made it

We trained the model on its own correct answers. The pipeline samples a kernel for a synthetic PyTorch task, then grades it for compile, correctness and speed. It keeps only the kernels that pass. Each kept row holds the model's reasoning and its final code.

The training set has 254 rows. 196 rows are the base model's own verified answers. 45 rows come from a `gemma-4-31b-it` teacher, and 13 rows are DeepSeek-V4.1-Flash repairs of failed attempts. Selection keeps at most two rows per task and eight tasks per op-graph family. We trained with Halo LoRA SFT (rank 32, alpha 64) on 2x H200, for a 2-epoch run of 254 steps. The submitted adapter is `checkpoint-127`, the end of epoch 1. The recipe and the data builder are in the manifest.

## How we measured

We spent our eval budget on breadth. The headline runs the full 197-task KernelBench-Verified L1/L2 set, base and v3 compared task by task at seed 42. Compiled kernels rise from 45 to 93 and correct kernels from 11 to 22 (paired 95% CI +0.5 to +11.2 points, McNemar p = 0.052).

We ran the seed check on NVIDIA ComputeEval, where three seeds cost under $4. It shows how much sampling moves this model: v3 passes 7 to 14 of 24 problems across seeds, while the base stays at 11 to 12. It also shows the next thing to fix. v3 more often finishes its reasoning without writing code (11 of 24 problems at seed 44, against 7 for the base).

The eval command takes `--seed`, so the three-seed KB197 rerun is one command per seed.

## Other results

On the 197 tasks, correct kernels faster than PyTorch go from 5 to 9, and those faster than 1.5x from 2 to 4. The correct-only geomean speedup falls from 0.543 to 0.377, because v3 is correct on more Level 2 tasks.

The prompt matters. On our 48-task dev set, the adapter goes from 8 to 10 correct under the Halo prompt. Under the official KernelBench prompt on the same tasks, the base scores 30 and the adapter 27. On 120 general items, the mean goes from 0.875 to 0.858.

The manifest's `result.conditions` holds the exact settings. `result.points` holds every point we measured, and `competition/reports/` holds the full report and paper.

## How to reproduce

```bash
# base side (also run.command in submission.yaml)
python3 competition/pipeline/score_kb197.py --model google/gemma-4-26B-A4B-it --seed 42 --output /tmp/kb197-base-42
# fine-tuned side (eval_command in submission.yaml; the judges set MODEL and SEED)
MODEL=<checkpoint-repo> SEED=42 python3 competition/pipeline/score_kb197.py --model "$MODEL" --seed "$SEED" --output "/tmp/kb197-$SEED"
# secondary ComputeEval eval, same base/fine-tuned pattern, in the vLLM image:
#   python3 competition/score_compute_eval.py --model <repo> --seed <SEED> --output /tmp/compute-eval-<SEED>
```

One KernelBench arm takes about 45 minutes on one H200, with the model download. `score_kb197.py` runs in the public Halo images with no installs: `vllm-0.32.0-1.3.0` (`engine=vllm`, used for the measured arms) and `hopper-1.3.0` (`engine=transformers`). The ComputeEval eval needs the `vllm-0.32.0-1.3.0` image. It downloads the public ComputeEval dataset at a pinned revision and checks its sha256, so we redistribute none of it. The eval code is new relative to `base_commit`, so we score the base model with the same command, not at the base checkout.

## What it builds on

- [Halo](https://github.com/whitecircle/halo) competition branch `2ffbfc15`: framework and starting point.
- [KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified) at `3fdf6fec` (MIT): the 197-task suite, hidden tests and the official prompt.
- [NVIDIA ComputeEval](https://github.com/NVIDIA/compute-eval) at `60301f09` (prompt contract `0970b85c`, NVIDIA Evaluation Dataset License): the 24-problem slice and its grading, downloaded at run time and never redistributed.
- Gemma 4 weights: `google/gemma-4-26B-A4B-it` at `4d7ae498`, and `google/gemma-4-31b-it` as the teacher.

## Limits

The 197-task headline is one paired seed (42). We ran the seed sweep on NVIDIA ComputeEval, over 3 seeds, and found no gain there. The correct-count gain on 197 tasks does not reach p < 0.05. The adapter does not beat the base under the official KernelBench prompt, and the general mean drops slightly. We tested only Gemma-4 26B-A4B. The manifest's `limitations` field lists all of these.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aarush323, 2026-12-03
- Rules read and accepted by: @prathameshk421, 2026-12-03
