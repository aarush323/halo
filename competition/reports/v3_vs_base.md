# Round v3 of `google/gemma-4-26B-A4B-it` for CUDA kernel generation, compared with the base model

## Abstract

We fine-tuned `google/gemma-4-26B-A4B-it` with a LoRA adapter on 254 training rows. The rows come from 241 synthetic PyTorch tasks in 52 families. Of the 254 rows, 196 come from the base model itself. A teacher model supplies 45 rows and a repair model supplies 13.

We then compared the adapter with the base model on four benchmarks. The first is a 48-task internal development set under our prompt. The second is the same 48 tasks under the official KernelBench prompt. The third is 197 KernelBench-Verified level 1 and level 2 problems under our prompt. The fourth is 24 NVIDIA ComputeEval problems.

Under our own prompt the adapter improves the base model. On the 197 KernelBench-Verified problems the compile count rises from 45 to 93 tasks. The paired compile gain is significant, with p = 8.95e-08. Correct answers rise from 11 to 22, with p = 0.052.

Under the official KernelBench prompt the base model scores much higher, and v3 does not beat it. On the 48 internal tasks the base model reaches 30 correct answers. The adapter reaches 27. The exact McNemar test gives p = 0.549. The same 48 tasks under our prompt give the base model 8 correct answers and the adapter 10.

The result therefore depends on which evaluation setting we use. The two settings differ in the prompt and in the code extractor. We did not run either change alone, so we do not claim a cause.

On the 24 NVIDIA ComputeEval problems a three-seed check shows how much sampling moves this model: v3 passes 7 to 14 of 24 problems across seeds, while the base stays at 11 to 12, and v3 more often finishes its reasoning without writing code (11 of 24 at seed 44 against 7). The eval command takes `--seed`, so a three-seed KB197 rerun is one command per seed.

Most of the training rows were timed on a small GPU. Of the 254 rows, 212 were timed on an L4 or a T4. The evaluation GPU is an H200.

All numbers in this paper come from files in this repository. Each table and each claim names its file.

## 1 Introduction

The Halo Competition post-training track asks for a model that is measurably better at a useful task. Our task is CUDA kernel generation. Our model is `google/gemma-4-26B-A4B-it`. Our hardware is the H200. The manifest records these choices: [submission.yaml](competition/submission.yaml) and [SUBMISSION.md](competition/SUBMISSION.md).

We built a rejection-sampling pipeline. The pipeline samples kernels for synthetic PyTorch module tasks. It grades each kernel for correctness and speed. It keeps the correct ones and trains on them. Round v3 is one run of that pipeline. This paper reports what round v3 changed and what it did not change.

We wanted to know one thing. We wanted to know how the adapter compares with the base model under our own evaluation prompt and under the official KernelBench prompt. We answer that with four benchmarks.

Our main finding is that the answer depends on the prompt. Under our prompt the adapter improves the base model. Under the official prompt the base model scores much higher, and the adapter does not beat it. We report the full set of measurements, including the losses.

## 2 Related work

### 2.1 KernelBench

KernelBench is a benchmark of 250 GPU kernel problems in three levels. Level 1 holds 100 single-operator problems. Level 2 holds 100 fused operator chains. Level 3 holds 50 full model architectures. The paper is Ouyang et al. (2025), arXiv:2502.10517. We take the level sizes from the KernelBench-Verified paper, which cites it.

### 2.2 KernelBench-Verified

KernelBench-Verified is arXiv:2607.16241, submitted on 26 June 2026. The authors are Yunxiang Zhang, Ping Yu, Jianyu Wang, Max (Xiangjun) Fan, Julian Reed, Azalia Mirhoseini and Will Su. The paper makes three changes to the KernelBench protocol.

- It times the reference with TF32 enabled. The paper sets `torch.set_float32_matmul_precision('high')`.
- It checks correctness on four input distributions. D1 uses factor 1.0, D2 uses 3.0, D3 uses 0.01, and D4 uses -1.0.
- It measures peak GPU memory for the reference and for the candidate.

The paper draws 5 samples per problem and reports the best of 5. It runs on NVIDIA H200 GPUs. It uses an fp32 tolerance of 1e-3. It runs 3 warmup iterations and then 10 timed trials with CUDA events. It reports the mean across trials.

The paper excludes three level 2 problems, PIDs 23, 80 and 83, because their references return a constant zero. This leaves 97 active level 2 problems. Its headline result is that GPT-5.5 moves from a 1.43x geometric mean speedup under the standard protocol to 0.88x under the verified protocol.

We use the same four factors. Our verifier holds them at [verifier.py:31](competition/verifier.py:31). We use the same tolerance. We use a stricter timing loop, which section 4 describes.

### 2.3 The upstream prompt and extractor

We vendored the upstream prompt builder and code extractor. The vendor directory is [kernel_bench_verified](competition/vendor/kernel_bench_verified). It records the upstream commit `3fdf6fec7372a4d0cb682635f00e7bdcbc55d50e` in [UPSTREAM_COMMIT.txt](competition/vendor/kernel_bench_verified/UPSTREAM_COMMIT.txt). The directory holds 258 files. Its licence is MIT.

Our copy of the prompt code is [kernelbench_prompt.py](competition/prompts/kernelbench_prompt.py). It defines `SYSTEM_PROMPT`, `PROBLEM_STATEMENT`, `PROBLEM_INSTRUCTION`, `EXAMPLE_ARCH`, `EXAMPLE_NEW_ARCH`, `build_kernelbench_prompt`, `build_kernelbench_messages` and `extract_first_code`. The file is untracked in git.

### 2.4 NVIDIA ComputeEval

ComputeEval is an NVIDIA dataset of CUDA kernel problems. We use the dataset `nvidia/compute-eval` at revision `60301f090273ee64967105ebb2eb5bad0aed3595`. We pin the prompt format `compute-eval-full-file-v1`. These values are in [compute_eval_diagnostic.json](competition/configs/compute_eval_diagnostic.json).

Our prompt module transcribes the upstream module `compute_eval.generation.prompting` at commit `0970b85c`. See [compute_eval_prompting.py](competition/compute_eval_prompting.py). The extraction is upstream's `parse_generated_file`. The grade step compiles the released test files with `nvcc` and runs the released test command. See [eval_compute_eval.py](competition/eval_compute_eval.py). We did not find a paper for ComputeEval, so we cite the dataset and the pinned commit only.

## 3 Method

### 3.1 Task generation

We generate synthetic PyTorch module tasks from operation graphs. The generator writes three splits into [op_graphs](data_cache/op_graphs).

| Split | Tasks | Families | memory_bound | reduction_scan | layout_odd_tail | compute_gemm |
|---|---|---|---|---|---|---|
| train | 600 | 60 | 240 | 140 | 120 | 100 |
| dev | 48 | 48 | 12 | 12 | 12 | 12 |
| locked_ood | 100 | 100 | 25 | 25 | 25 | 25 |

Source: [train.jsonl](data_cache/op_graphs/train.jsonl), [dev.jsonl](data_cache/op_graphs/dev.jsonl), [locked_ood.jsonl](data_cache/op_graphs/locked_ood.jsonl). All rows are float32. The generator report records no errors: [generation_report.json](data_cache/op_graphs/generation_report.json).

We checked the overlap ourselves. The dev split shares 0 task IDs and 0 family IDs with the train split. The locked_ood split shares 0 task IDs with train and 0 with dev.

### 3.2 Candidate sources

The training rows do not all come from the base model. Table 1 names each source, its model and its role.

| Source label | Rows | Model | Role | Platform |
|---|---|---|---|---|
| gemma26b-vllm | 107 | `google/gemma-4-26B-A4B-it` | the base model, sampled on our own vLLM engine | Hugging Face Jobs, H200 |
| gemma26b-openrouter | 89 | `google/gemma-4-26b-a4b-it` | the base model, sampled through an API | OpenRouter |
| gemma31b | 45 | `google/gemma-4-31b-it` | a larger teacher model | OpenRouter |
| deepseek-fix | 13 | `deepseek-ai/DeepSeek-V4.1-Flash` | repairs of the base model's failed answers | Baseten |

Source for the counts: `by_generator` in [v3_stats.json](competition/rft/v3_stats.json). We confirmed each count against `v3_train.jsonl`.

The base model supplies 196 of the 254 rows. The teacher and the repair model supply the other 58.

The base model ID for the vLLM rows is the local snapshot `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The generator script [gen_or.py](competition/rft/gen_or.py) sets the OpenRouter model ID to `google/gemma-4-26b-a4b-it`. It samples with temperature 1.0, top_p 0.95, top_k 64 and 16384 max tokens, on bf16 providers only.

The teacher script is [teacher31b.py](competition/rft/teacher31b.py). Its default model is `google/gemma-4-31b-it`. The file [t31/candidates.jsonl](competition/artifacts/data/t31-candidates.jsonl) records that model on all 60 of its rows. The recorded upstream providers are NextBit 24, CoreWeave 20, KT 13, DeepInfra 2 and SambaNova 1. The other teacher candidates are in the run tree's `gemm_extra/` directory (19 MB, not committed; counts in [v3_stats.json](competition/rft/v3_stats.json)).

The repair script is [fixer.py](competition/rft/fixer.py). Its default model is `deepseek-ai/DeepSeek-V4.1-Flash`. The file [fix/candidates.jsonl](competition/artifacts/data/fix-candidates.jsonl) records that model on all 114 of its rows. The script sends the failed answer and the grader's real error, and asks for the smallest change that fixes the failure.

### 3.3 Grading

Each candidate was graded for correctness on the four input distributions and for speed. The grading ran on three GPU types. The build script is [build_v3.py](competition/rft/build_v3.py). It maps the grading architecture to a GPU name at [build_v3.py:32](competition/rft/build_v3.py:32).

| Grading GPU | Rows | Reports |
|---|---|---|
| l4 | 205 | `or26/modal_out.jsonl`, `or26/modal_out_regrade.jsonl`, `colab/t31.grade.json`, `colab/t31fix.grade.json`, `gemm_extra/g31_grade_*.jsonl` |
| h200 | 42 | `grade/shard0.json` to `grade/shard3.json`, `fix/grade.json.ckpt.jsonl` |
| t4 | 7 | `fix/rest.grade.json` |

Source: `by_grading_gpu` in [v3_stats.json](competition/rft/v3_stats.json), and the `grading_report` field of each row in `v3_train.jsonl`.

Three grading shards failed to load. The report file `or26/modal_out.jsonl` mixes generation settings for `batch_size` on shards `s004#0` and `s008#0`. Shard `s012#0` has candidate IDs that differ from the shard input. Source: `modal_report_errors` in [v3_stats.json](competition/rft/v3_stats.json).

### 3.4 Selection

Table 2 shows the composition of the v3 training set.

| Quantity | Value |
|---|---|
| Rows | 254 |
| Distinct tasks | 241 |
| Distinct families | 52 |
| Input grades read | 1547 |
| Rows dropped | 1293 |
| Maximum rendered tokens | 19724 |
| Total rendered tokens | 3807367 |
| Sequence limit | 20480 |

Source: [v3_stats.json](competition/rft/v3_stats.json).

| Class | Rows |
|---|---|
| reduction_scan | 76 |
| memory_bound | 72 |
| layout_odd_tail | 61 |
| compute_gemm | 45 |

Source: `by_class` in [v3_stats.json](competition/rft/v3_stats.json). All 254 rows carry `correct_4dist: true` in `v3_train.jsonl`.

Table 3 shows why rows were dropped.

| Reason | Rows |
|---|---|
| not_correct:compile | 815 |
| not_correct:execute | 269 |
| not_correct:static | 48 |
| modal_shard_candidate_mismatch | 30 |
| second_class_coverage | 29 |
| second_lacks_speed_evidence | 28 |
| per_task_cap | 28 |
| slow_with_alternative | 24 |
| family_cap | 17 |
| reduction_share_cap | 3 |
| too_long | 2 |
| Total | 1293 |

Source: [v3_dropped.jsonl](competition/artifacts/training/v3_dropped.jsonl). The count 1547 minus 1293 equals 254.

The selection limits are in `selection` in [v3_stats.json](competition/rft/v3_stats.json). The build keeps at most 2 rows per task. It keeps at most a 0.3 share for reduction_scan. It uses a clear speedup threshold of 1.1 and a slow threshold of 0.5. The minimum thought-code overlap is 0.0, so that check removed nothing.

The family limit needs care. The build keeps one primary row per task and groups those rows by family at [build_v3.py:403](competition/rft/build_v3.py:403). The limit of 8 therefore keeps at most 8 distinct tasks per family. A second row per task can still join, so a family can supply more than 8 rows. In the v3 set, seven families reach 8 distinct tasks. The family `ly_chunk3_dim2_sum_stack` supplies 12 rows from 8 tasks. Two more families supply 11 rows each from 8 tasks. Source: `v3_train.jsonl`.

The 16000-token limit applies before chat rendering. It filters on `generated_tokens` from the generation step at [build_v3.py:313](competition/rft/build_v3.py:313). The largest `generated_tokens` value in the set is 15943. A separate check on the rendered length uses the 20480 limit at [build_v3.py:339](competition/rft/build_v3.py:339). Source: `v3_train.jsonl`.

Every training target holds the reasoning and the visible code. Each assistant message has a `reasoning_content` field and a `content` field. The `reasoning_content` field holds between 6225 and 41345 characters. The `content` field holds between 1872 and 11247 characters and exactly 2 fence markers. Source: `v3_train.jsonl`.

### 3.5 The training prompt

The training prompt is our own Halo prompt. The builder is `build_direct_cuda_prompt` at [hopper_cuda_prompts.py:354](competition/prompts/hopper_cuda_prompts.py:354). It joins these parts in order:

1. `KERNEL_BENCH_PROBLEM_STATEMENT`
2. `HOPPER_PLAYBOOK`
3. The reference architecture in a Python fence
4. `OUTPUT_CONTRACT`
5. `JUDGE_RULES`
6. A skeleton, either `TILED_GEMM_SKELETON` or `LOAD_INLINE_SKELETON`
7. `NUMERICAL_CONTRACT`
8. `PRIVACY_CONTRACT`
9. `KERNEL_BENCH_INSTRUCTION`

The evaluation prompt uses the same builder. See `_prompt` at [eval_kernels.py:167](competition/eval_kernels.py:167).

We checked that the two prompts are the same text. We took the reference code out of a saved training row and rebuilt the prompt. The saved prompt and the rebuilt prompt both have 10523 characters, and no character differs. We ran this check ourselves on `v3_train.jsonl`.

### 3.6 Training configuration

Table 4 shows the training run.

| Setting | Value |
|---|---|
| Base model | `google/gemma-4-26B-A4B-it` |
| Model revision | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Adapter | LoRA |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0.05 |
| LoRA targets | attention and MLP projections of the text layers |
| Train on completions only | true |
| Max sequence length | 20480 |
| Packing | false |
| Batch size per device | 1 |
| Gradient accumulation steps | 1 |
| Learning rate | 2.0e-05 |
| Scheduler | cosine |
| Warmup steps | 25 |
| Weight decay | 0.01 |
| Seed | 42 |
| Epochs | 2 |
| Steps per epoch | 127 |
| Total steps | 254 |
| Save strategy | epoch, keep 2 |
| Report to | none |

Source: [rft-v3-e84413e59228.yaml](competition/configs/v3_sft_gemma4_lora.yaml) and [v3_launch_report.json](competition/artifacts/training/v3_launch_report.json).

Table 5 shows the training result.

| Quantity | Value |
|---|---|
| Status | COMPLETED |
| Steps | 254 |
| Epochs | 2.0 |
| Loss at step 1 | 0.306658 |
| Loss at step 127 | 0.229083 |
| Loss at step 254 | 0.230419 |
| Mean training loss | 0.2342 |
| Trainer runtime in seconds | 839.5 |
| Steps per second | 0.303 |
| Job running seconds | 1224 |
| Logged loss points | 254 |

Source: [v3_launch_report.json](competition/artifacts/training/v3_launch_report.json).

Table 6 shows the two saved adapters.

| Checkpoint | Step | Tensors | Bytes | SHA-256 |
|---|---|---|---|---|
| checkpoint-127 | 127 | 410 | 74403400 | `423c327a9c412d3f53734f659f299dc8f758d8030d587a61c3becafe0c04d93e` |
| checkpoint-254 | 254 | 410 | 74403400 | `46463a9a51c5d4c75a891163440a462b7c4aa538065261bcc7f1d6b3102d4afd` |

Source: [v3_launch_report.json](competition/artifacts/training/v3_launch_report.json).

The launch report also records the pre-flight checks. It counted 44 Halo config keys, 7 selection regression tests, 205 dense text modules for PEFT, 3 spot-checked prompt prefixes and 0 missing Modal grades. The shell syntax check passed.

The report also records a second build that excludes the deepseek-fix rows. That build has 244 rows, 229 tasks and 51 families. We trained on the 254-row build.

## 4 Evaluation setup

### 4.1 Hardware and generation

Every evaluation ran on an H200. Generation used the vLLM engine with thinking enabled, seed 42, one sample per task, and a limit of 16384 new tokens. The batch size was 48 on the internal dev set. These values are in the `settings` block of each report, and `engine` and `prompt_style` sit in its `generation` list. See [eval_kernels_base.json](competition/artifacts/dev48/base/eval_kernels_base.json).

The ComputeEval run used a limit of 24576 new tokens and a model length of 40960. Source: `settings` in [compute_eval_diagnostic.json](competition/configs/compute_eval_diagnostic.json).

The general sentinel run used thinking off, seed 42 and a limit of 512 new tokens. Source: [eval_general_base.json](competition/artifacts/dev48/base/eval_general_base.json).

### 4.2 Correctness

We check correctness on the four input distributions. A kernel is correct only if it passes on all four. The factors are `(1.0, 3.0, 0.01, -1.0)` at [verifier.py:31](competition/verifier.py:31). The run mode is `final_4dist` in every report.

### 4.3 Timing

Our timing mode is `hardened`. It runs 10 warmup iterations and then 30 timed blocks. The blocks alternate between the reference and the candidate, and the order is shuffled with `random.Random(job["seed"])`. The mode also allocates a 200000000-byte uint8 buffer to flush the cache. See [verifier.py:32](competition/verifier.py:32), [verifier.py:687](competition/verifier.py:687) and [verifier.py:694](competition/verifier.py:694).

The upstream schedule is 3 warmups and 10 blocks. Our `hardened` mode is stricter than that.

### 4.4 The TF32 baseline

Our verifier enables TF32 for the reference. It sets `matmul.allow_tf32`, `cudnn.allow_tf32` and `set_float32_matmul_precision("high")`, and then asserts all three. See [verifier.py:265](competition/verifier.py:265). Our speedups are therefore measured against a TF32 eager baseline on H200.

The upstream harness can also read a stored baseline timing file. Its function `fetch_baseline_time` raises `FileNotFoundError` when the path is absent. See [eval.py:1048](competition/vendor/kernel_bench_verified/src/eval.py:1048). The vendored tree has no `tests` directory and no baseline timing file. So the harness cannot read a stored baseline here, and every speedup in this paper comes from our own H200 timing.

### 4.5 The two code extractors

Our harness uses `_extract` at [eval_kernels.py:181](competition/eval_kernels.py:181). It rejects a completion when the text holds more than 2 fence markers. It also requires the closing fence to sit at the start of a line.

The upstream path uses `extract_first_code` at [kernelbench_prompt.py:66](competition/prompts/kernelbench_prompt.py:66). It takes the first fenced block anywhere in the text. When no fence exists, it parses the text as Python and looks for `class ModelNew`.

The generator can use either one. See `extract_kernelbench` at [eval_vllm_generate.py:300](competition/eval_vllm_generate.py:300). The `--prompt-style` flag chooses between `halo` and `kernelbench`.

We checked which extractor each run used. On the three Halo-prompt dev48 runs, the saved `extract_status` equals the status that `_extract` returns on all 48 tasks. On the two official-prompt dev48 runs, it equals the status that `extract_kernelbench` returns on all 48 tasks. So the two settings differ in the prompt and in the extractor.

### 4.6 A grader defect in the official-prompt run

**The old grader rejected an option that the official prompt's own example uses.** The upstream KernelBench prompt shows `extra_ldflags=[""]` and `extra_cflags=[""]`. Our sandbox check tested whether the `extra_ldflags` list itself was non-empty. A list holding only an empty string is still a non-empty list, so the check raised `ValueError: Custom build paths or linker flags are unsupported` on a no-op flag.

The fix is in `validate_build_options` at [verifier.py:303](competition/verifier.py:303). It drops empty flag strings from `extra_ldflags`, `extra_include_paths`, `extra_cflags` and `extra_cuda_cflags`. It still raises on a real linker flag, a real include path or a build directory. The diff is in the working tree and is not committed.

The defect rejected 2 base answers and 3 v3 answers in the official-prompt dev48 run. All 5 answers failed at the `compile` phase with that message. After the fix, all 5 compile and all 5 are correct.

We regraded the same saved answers. The saved `candidate_sha256` and `raw_completion` values are identical before and after. The regraded reports are [base/kernels-fixgrader.json](competition/artifacts/dev48/kbprompt/base/kernels-fixgrader.json) and [v3/kernels-fixgrader.json](competition/artifacts/dev48/kbprompt/v3/kernels-fixgrader.json). Section 5.2 uses the regraded files.

For disclosure, the pre-fix reports gave the base 83.333 percent compile and 58.333 percent correct. They gave v3 75.000 percent compile and 50.000 percent correct.

### 4.7 Statistics

We use the exact McNemar test. It is a two-sided exact binomial test on the discordant pairs. We compute `p = min(1, 2 * sum(C(n, i) for i in 0..min(b, c)) / 2**n)`, where b is the improved count and c is the regressed count.

We checked our implementation against the stored results. Our numbers for the internal dev set match [paired.json](competition/artifacts/dev48/ck127/paired.json) and [paired.json](competition/artifacts/dev48/ck254/paired.json) exactly. We then used the same code for the runs that store no paired test.

### 4.8 Rounding

We round percentages, speedups and p-values to three decimals for readability. The files hold the full values. We do not round any value in one direction only.

## 5 Results

### 5.1 Internal dev set, our prompt

Table 7 shows the internal 48-task dev set under our Halo prompt.

| Arm | Compile % | Correct % | Fast >1x % | Fast >1.25x % | Fast >1.5x % | Timed tasks |
|---|---|---|---|---|---|---|
| base, thinking on | 39.583 | 16.667 | 14.583 | 14.583 | 8.333 | 8 |
| base, thinking off | 22.917 | 12.500 | 8.333 | 8.333 | 6.250 | 6 |
| v3 epoch 1 | 54.167 | 20.833 | 20.833 | 20.833 | 16.667 | 10 |
| v3 epoch 2 | 45.833 | 22.917 | 18.750 | 12.500 | 10.417 | 11 |

Sources, in row order: [eval_kernels_base.json](competition/artifacts/dev48/base/eval_kernels_base.json), [eval_kernels_base_think_off.json](competition/artifacts/dev48/base/eval_kernels_base_think_off.json), [kernels.json](competition/artifacts/dev48/ck127/kernels.json), [kernels.json](competition/artifacts/dev48/ck254/kernels.json).

Every arm has 48 tasks and 0 invalid episodes. The v3 adapters are `train-v3-e84413e59228/adapter/checkpoint-127` and `checkpoint-254`.

Table 8 shows the paired tests against the saved base run. We computed the compile row ourselves. The other rows come from the stored paired files.

| Checkpoint | Metric | Base | Candidate | Improved | Regressed | Net | McNemar p |
|---|---|---|---|---|---|---|---|
| 127 | Compiled | 19 | 26 | 12 | 5 | 7 | 0.143 |
| 127 | Correct | 8 | 10 | 5 | 3 | 2 | 0.727 |
| 127 | Fast >1x | 7 | 10 | 6 | 3 | 3 | 0.508 |
| 254 | Compiled | 19 | 22 | 9 | 6 | 3 | 0.607 |
| 254 | Correct | 8 | 11 | 5 | 2 | 3 | 0.453 |
| 254 | Fast >1x | 7 | 9 | 5 | 3 | 2 | 0.727 |

Source: [paired.json](competition/artifacts/dev48/ck127/paired.json) and [paired.json](competition/artifacts/dev48/ck254/paired.json). Both files record `invalid_pairs: []` and `complete_valid_comparison: true`. No test is significant at 0.05.

### 5.2 Internal dev set, official KernelBench prompt

We ran the same 48 tasks with the official KernelBench prompt. The driver is [rft_kbprompt_dev_v3.py](competition/rft/rft_kbprompt_dev_v3.py). It passes `--prompt-style kernelbench` and uses `checkpoint-127`. The row fingerprints record `"prompt_style": "kernelbench"`.

Table 9 shows the result after the grader fix.

| Arm | Compile % | Correct % | Fast >1x % | Fast >1.25x % | Fast >1.5x % | Timed tasks |
|---|---|---|---|---|---|---|
| base | 87.500 | 62.500 | 50.000 | 22.917 | 16.667 | 30 |
| v3 epoch 1 | 81.250 | 56.250 | 43.750 | 20.833 | 12.500 | 27 |

Sources: [base/kernels-fixgrader.json](competition/artifacts/dev48/kbprompt/base/kernels-fixgrader.json) and [v3/kernels-fixgrader.json](competition/artifacts/dev48/kbprompt/v3/kernels-fixgrader.json). Both arms have 48 tasks and 0 invalid episodes. The base arm resolves to the local snapshot `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

Table 10 shows the paired tests. We computed these ourselves, because the run stores no paired file.

| Metric | Base | Candidate | Improved | Regressed | Net | McNemar p |
|---|---|---|---|---|---|---|
| Compiled | 42 | 39 | 3 | 6 | -3 | 0.508 |
| Correct | 30 | 27 | 4 | 7 | -3 | 0.549 |
| Fast >1x | 24 | 21 | 5 | 8 | -3 | 0.581 |
| Fast >1.25x | 11 | 10 | 4 | 5 | -1 | 1.000 |
| Fast >1.5x | 8 | 6 | 4 | 6 | -2 | 0.754 |

Source: the two report files above. No test is significant at 0.05.

### 5.3 KernelBench-Verified level 1 and level 2, our prompt

We ran the 197 active level 1 and level 2 problems. The driver is [rft_kb_eval_v3.py](competition/rft/rft_kb_eval_v3.py). It passes no `--prompt-style`, so this run uses our Halo prompt. It uses `checkpoint-127`.

The saved rows are `base-head96.jsonl`, `base-tail1.json`, `base-tail2.json` and the three v3 files. There is no `kernels.json` in that directory. The three files together hold 197 distinct task IDs: 100 level 1 and 97 level 2.

Table 11 shows the counts.

| Quantity | Base | v3 epoch 1 |
|---|---|---|
| Tasks | 197 | 197 |
| Compiled | 45 | 93 |
| Correct | 11 | 22 |
| Fast >1x | 5 | 9 |
| Fast >1.5x | 2 | 4 |
| Token cap hits | 27 | 26 |

Source: `counts` in [comparison.json](competition/artifacts/kb197/comparison.json).

Table 12 shows the same run in the official metric form.

| Metric | Base | v3 epoch 1 |
|---|---|---|
| Compile % | 22.843 | 47.208 |
| Correct % | 5.584 | 11.168 |
| Fast >1x % | 2.538 | 4.569 |
| Fast >1.25x % | 1.523 | 2.538 |
| Fast >1.5x % | 1.015 | 2.030 |
| Invalid episodes | 0 | 0 |
| Timed tasks | 11 | 22 |

Source: `official_metrics` in [comparison.json](competition/artifacts/kb197/comparison.json).

Table 13 shows the per-level counts.

| Level | Arm | Compiled | Correct | Fast >1x | Fast >1.5x | Cap hits |
|---|---|---|---|---|---|---|
| level 1 | base | 32 | 4 | 2 | 2 | 13 |
| level 1 | v3 | 54 | 4 | 1 | 1 | 15 |
| level 2 | base | 13 | 7 | 3 | 0 | 14 |
| level 2 | v3 | 39 | 18 | 8 | 3 | 11 |

Source: `by_level` in [comparison.json](competition/artifacts/kb197/comparison.json).

Table 14 shows the paired tests.

| Metric | Improved | Regressed | McNemar p | 95% CI of the difference in points |
|---|---|---|---|---|
| Compiled | 65 | 17 | 8.95e-08 | 16.244 to 32.487 |
| Correct | 19 | 8 | 0.052 | 0.508 to 11.168 |
| Fast >1x | 9 | 5 | 0.424 | -1.523 to 6.091 |
| Fast >1.5x | 4 | 2 | 0.688 | -1.523 to 3.553 |

Source: `paired` in [comparison.json](competition/artifacts/kb197/comparison.json). We recomputed all four p-values from the saved rows and got the same numbers. We also computed Fast >1.25x ourselves: base 3, v3 5, improved 5, regressed 3, p = 0.727.

### 5.4 NVIDIA ComputeEval

We ran 24 ComputeEval problems on three seeds, 42, 43 and 44. The driver is [rft_compute_eval_v3.py](competition/rft/rft_compute_eval_v3.py). Both arms use thinking, temperature 0.2, top_p 0.95, one sample per problem and one shared seed per request. The v3 arm uses `checkpoint-127`. The settings block in [report.json](competition/artifacts/compute_eval/report.json) records all of them.

Table 15 shows the per-seed counts and their mean and standard deviation.

| Seed | Arm | Extracted | Compiled | Passed |
|---|---|---|---|---|
| 42 | base | 17 | 14 | 11 |
| 42 | v3 | 20 | 15 | 14 |
| 43 | base | 15 | 13 | 11 |
| 43 | v3 | 16 | 14 | 11 |
| 44 | base | 17 | 14 | 12 |
| 44 | v3 | 13 | 9 | 7 |
| Mean | base | 16.33 ± 1.15 | 13.67 ± 0.58 | 11.33 ± 0.58 |
| Mean | v3 | 16.33 ± 3.51 | 12.67 ± 3.21 | 10.67 ± 3.51 |

Source: [report.json](competition/artifacts/compute_eval/report.json).

The seed check shows how much sampling moves this model: v3 passes 7 to 14 of 24 problems across seeds, while the base stays at 11 to 12. It also shows the next thing to fix: v3 more often finishes its reasoning without writing code, 11 of 24 problems at seed 44, against 7 for the base. The eval command takes `--seed`, so a three-seed KB197 rerun is one command per seed.

Table 16 shows the paired tests per seed.

| Seed | Field | Improved | Regressed | McNemar p | Significant |
|---|---|---|---|---|---|
| 42 | compiled | 4 | 3 | 1.000 | false |
| 42 | passed | 5 | 2 | 0.453 | false |
| 43 | compiled | 4 | 3 | 1.000 | false |
| 43 | passed | 3 | 3 | 1.000 | false |
| 44 | compiled | 2 | 7 | 0.180 | false |
| 44 | passed | 2 | 7 | 0.180 | false |

Source: [report.json](competition/artifacts/compute_eval/report.json). No per-seed test reaches significance at either field.

Table 17 shows the failure reasons per seed.

| Seed | Arm | pass | no_file | compile | test |
|---|---|---|---|---|---|
| 42 | base | 11 | 7 | 3 | 3 |
| 42 | v3 | 14 | 4 | 5 | 1 |
| 43 | base | 11 | 9 | 2 | 2 |
| 43 | v3 | 11 | 8 | 3 | 2 |
| 44 | base | 12 | 7 | 3 | 2 |
| 44 | v3 | 7 | 11 | 4 | 2 |

Sources: [grade.json](competition/artifacts/compute_eval/grade.json), [grade_seed43.json](competition/artifacts/compute_eval/grade_seed43.json), [grade_seed44.json](competition/artifacts/compute_eval/grade_seed44.json). Each file holds 48 candidate rows, 24 per arm; the three seeds together hold 144 rows, 79 compiled and 66 passed. The released reference solution passes on all 24 tasks. The grade step runs as uid 65534 with an environment allowlist in `/tmp/compute-eval-grade`. The build command is `nvcc -I include -o test.out solution.cu test/*.cu` and the test command is `./test.out`.

The 24 task IDs are in the config file. They are CUDA/104, 105, 110, 118, 119, 123, 137, 139 and 14. The rest are CUDA/147, 168, 173, 189, 190, 193, 195, 204, 212, 219, 224, 229, 28, 91 and 92. Source: [compute_eval_diagnostic.json](competition/configs/compute_eval_diagnostic.json).

### 5.5 General sentinels

We ran 120 general sentinel items to check for regressions. The run used thinking off, seed 42 and a limit of 512 new tokens.

Table 18 shows the result.

| Arm | Overall mean | if | knowledge | math | tool |
|---|---|---|---|---|---|
| base | 0.875 | 23 of 30 | 26 of 30 | 29 of 30 | 27 of 30 |
| v3 epoch 1 | 0.858 | 21 of 30 | 26 of 30 | 29 of 30 | 27 of 30 |
| v3 epoch 2 | 0.858 | 21 of 30 | 26 of 30 | 29 of 30 | 27 of 30 |

Sources: [eval_general_base.json](competition/artifacts/dev48/base/eval_general_base.json), [general.json](competition/artifacts/dev48/ck127/general.json), [general.json](competition/artifacts/dev48/ck254/general.json).

The paired block in both v3 files gives the same numbers. It records 120 paired items, a baseline mean of 0.875, a candidate mean of 0.858333 and a delta of -0.016667. It records 0 improved, 2 regressed and 118 unchanged, with p = 0.5. The whole loss sits in the `if` domain, where the delta is -0.066667. The other three domains have a delta of 0.0 and p = 1.0.

## 6 Analysis

### 6.1 Speed on tasks that both arms solved

A geometric mean over each arm's own solved set compares different tasks. Table 19 therefore uses only the tasks that both arms solved and timed.

| Run | Shared tasks | Base geomean | v3 geomean | Base median | v3 median | Base wins | v3 wins |
|---|---|---|---|---|---|---|---|
| dev48, Halo prompt, epoch 1 | 5 | 1.248 | 1.695 | 1.353 | 1.678 | 1 | 4 |
| dev48, Halo prompt, epoch 2 | 6 | 1.318 | 1.333 | 1.392 | 1.320 | 3 | 3 |
| dev48, official prompt, epoch 1 | 23 | 1.204 | 1.098 | 1.112 | 1.076 | 12 | 11 |
| KernelBench-Verified 197, Halo prompt | 3 | 0.149 | 0.262 | 0.166 | 0.269 | 1 | 2 |

Sources: the same report files as section 5. The win columns count tasks where one arm's saved speedup ratio is larger than the other's. No task ties.

On the 23 shared tasks under the official prompt, the two arms are close. The base model wins 12 tasks and the adapter wins 11. The base geometric mean is 1.204 and the adapter geometric mean is 1.098.

On the 5 shared tasks under our prompt, the adapter is faster. The base geometric mean is 1.248 and the adapter geometric mean is 1.695. The sample is small, so we do not read much into it.

The 3 shared tasks on the 197-problem run are level2/25, level2/36 and level2/39. Their speedups are 0.1658, 0.3363 and 0.0594 for the base. They are 1.0915, 0.2694 and 0.0614 for the adapter.

Table 20 shows peak memory on the same shared tasks. The ratio is the reference peak bytes over the candidate peak bytes.

| Run | Shared tasks | Base geomean | v3 geomean | Base wins | v3 wins | Ties |
|---|---|---|---|---|---|---|
| dev48, Halo prompt, epoch 1 | 5 | 21.745 | 21.768 | 0 | 1 | 4 |
| dev48, Halo prompt, epoch 2 | 6 | 13.023 | 13.034 | 0 | 1 | 5 |
| dev48, official prompt, epoch 1 | 23 | 2.965 | 3.126 | 2 | 3 | 18 |
| KernelBench-Verified 197, Halo prompt | 3 | 6.573 | 1.260 | 1 | 1 | 1 |

Sources: the `memory` field of the same report files. Most shared tasks tie, because both arms allocate the same tensors.

### 6.2 Prompt length

Table 21 shows the prompt length in tokens. We computed these from the saved rows.

| Run | Prompt style | Min | Median | Max |
|---|---|---|---|---|
| dev48, three thinking-on arms | Halo | 3157 | 3830 | 3927 |
| dev48, base with thinking off | Halo | 3154 | 3827 | 3924 |
| dev48, base and v3 | KernelBench | 1169 | 1228 | 1309 |
| KernelBench-Verified 197, base and v3 | Halo | 3214 | 3995 | 4469 |

Sources: the dev48 report files listed in section 5, and the six files in [artifacts/kb197](competition/artifacts/kb197). The three thinking-on arms are the base, v3 epoch 1 and v3 epoch 2. The thinking-off run uses the same chat template without the thought channel, so its counts differ by a few tokens.

The official prompt is about 3 times shorter than ours on the same 48 tasks. The training prompt spot checks in [v3_stats.json](competition/rft/v3_stats.json) give 3170, 3171 and 3888 tokens. These match the Halo range.

### 6.3 Output length and cap hits

Table 22 shows the generated tokens and the number of completions that hit the 16384-token cap. We computed these from the saved rows.

| Run | Prompt | Min | Median | Max | Cap hits |
|---|---|---|---|---|---|
| dev48 base | Halo | 8955 | 12729.5 | 16384 | 7 |
| dev48 base, thinking off | Halo | 1330 | 3405.5 | 16384 | 1 |
| dev48 v3 epoch 1 | Halo | 8082 | 12107.5 | 16384 | 4 |
| dev48 v3 epoch 2 | Halo | 8123 | 13288.0 | 16384 | 12 |
| dev48 base | KernelBench | 5611 | 9378.0 | 16384 | 1 |
| dev48 v3 epoch 1 | KernelBench | 4961 | 8704.5 | 14023 | 0 |
| KernelBench-Verified 197 base | Halo | 3298 | 13209 | 16384 | 27 |
| KernelBench-Verified 197 v3 | Halo | 4963 | 12681 | 16384 | 26 |

Sources: the same files as Table 21. We counted a cap hit from the `hit_max_new_tokens` field of each saved row.

The base model spends far fewer tokens under the official prompt. The median drops from 12729.5 to 9378.0 tokens on the same 48 tasks. The cap hits drop from 7 to 1.

### 6.4 Extraction replay

Table 23 compares the two extractors on the same saved raw completions. We ran both harness functions ourselves.

| Run | `_extract` | `extract_kernelbench` |
|---|---|---|
| dev48 base, Halo | 39 ok, 5 multiple_fences, 4 unclosed_fence | 48 ok |
| dev48 v3 epoch 1, Halo | 44 ok, 3 unclosed_fence, 1 multiple_fences | 46 ok, 2 empty |
| dev48 v3 epoch 2, Halo | 34 ok, 9 unclosed_fence, 4 multiple_fences, 1 unclosed_thought | 42 ok, 5 empty, 1 unclosed_thought |
| dev48 base, KernelBench | 47 ok, 1 unclosed_fence | 47 ok, 1 empty |
| dev48 v3 epoch 1, KernelBench | 48 ok | 48 ok |
| KernelBench-Verified 197 base, Halo | 167 ok, 14 unclosed_fence, 9 multiple_fences, 7 unclosed_thought | 186 ok, 7 unclosed_thought, 4 empty |
| KernelBench-Verified 197 v3, Halo | 166 ok, 13 unclosed_fence, 9 multiple_fences, 9 unclosed_thought | 183 ok, 9 unclosed_thought, 5 empty |

Sources: the saved `raw_completion` values in the dev48 report files, and in the six files in [artifacts/kb197](competition/artifacts/kb197). The functions are `_extract` at [eval_kernels.py:181](competition/eval_kernels.py:181) and `extract_kernelbench` at [eval_vllm_generate.py:300](competition/eval_vllm_generate.py:300).

This replay counts returned text only. It does not show that the recovered code compiles or passes. The graded results in section 5 come from the extractor that each run actually used, not from the replay.

Under our prompt, `_extract` refuses 9 of the 48 base completions. `extract_kernelbench` refuses none of them. Under the official prompt, `_extract` refuses 1 of 48.

At epoch 1 under our prompt, `_extract` refuses 4 of 48 instead of 9. So the adapter writes more answers in the shape that our own extractor accepts.

### 6.5 Training rows timed on H200

Table 24 shows the speedups in the training set, split by the GPU that timed them. We computed these from `v3_train.jsonl`.

| Grading GPU | Rows | Min | Median | Mean | Max | Geomean | Rows at or above 1.1 | Rows below 0.5 |
|---|---|---|---|---|---|---|---|---|
| h200 | 42 | 0.319 | 1.743 | 1.901 | 4.231 | 1.666 | 33 | 2 |
| l4 or t4 | 212 | 0.063 | 1.335 | 1.401 | 4.894 | 1.125 | 127 | 30 |
| all rows | 254 | 0.063 | 1.388 | 1.484 | 4.894 | 1.200 | 160 | 32 |

Only 42 of the 254 rows were timed on the H200. Those 42 rows come from two sources: 36 from gemma26b-vllm and 6 from deepseek-fix.

The class split of the H200 rows is uneven. It holds 23 reduction_scan rows, 10 layout_odd_tail rows and 9 memory_bound rows. It holds 0 compute_gemm rows. All 45 compute_gemm rows were graded on an L4.

This matters because the TF32 baseline change in KernelBench-Verified mostly affects matmul and convolution. The KernelBench-Verified paper reports that TF32 speeds up the reference by more than 1.5x on 24 percent of all problems, mostly matrix multiplication. Our training set has no H200-timed row in that class.

### 6.6 What the two settings show

The measurements support five statements.

1. Our prompt is the same text at training time and at evaluation time. We verified this byte for byte.
2. Under our prompt, the base model reaches 8 correct tasks out of 48. Under the official prompt it reaches 30.
3. Under our prompt, the adapter adds 2 net correct tasks at epoch 1, with p = 0.727. Under the official prompt, it loses 3 net correct tasks, with p = 0.549.
4. On the 197 KernelBench-Verified problems under our prompt, the adapter adds 48 compiled tasks and 11 correct tasks. The compile gain is significant, with p = 8.95e-08. The correct gain gives p = 0.052.
5. On the 23 tasks that both arms solved under the official prompt, the base model wins 12 and the adapter wins 11.

The two settings differ in two ways at once. They use different prompts, and they use different code extractors. We ran no setting that changes only the prompt or only the extractor. So we cannot say which of the two produces the difference, and we do not claim a cause.

### 6.7 The pre-registered decision rule

We wrote a decision rule before training. See [decision_before_training.json](competition/artifacts/training/decision_before_training.json). It requires four things before scaling:

1. A net gain of at least 5 correct tasks on the 48 dev tasks over the thinking-on base.
2. No decrease in the correct-and-fast count.
3. No domain drop greater than 1 of 30 sentinel items.
4. A fresh paired confirmation on held-out training families.

| Criterion | Required | v3 epoch 1 | v3 epoch 2 | Outcome |
|---|---|---|---|---|
| Net correct tasks on dev48 | at least 5 | 2 | 3 | fail |
| Correct-and-fast count | no decrease | 7 to 10 | 7 to 9 | pass |
| Largest domain drop | at most 1 of 30 | 2 of 30 | 2 of 30 | fail |
| Fresh held-out confirmation | required | not run | not run | fail |

The v3 result fails three of the four gates. The same file also says to report the 48-item dev estimate as exploratory. The dev split has 48 tasks in 48 families, so each family appears once.

### 6.8 Overlap checks

We ran two overlap checks, both inside the build script.

1. The build holds the internal `dev` and `locked_ood` splits. It takes them from `data_cache/op_graphs` at [build_v3.py:497](competition/rft/build_v3.py:497).
2. For each candidate it tests three things at [build_v3.py:288](competition/rft/build_v3.py:288). It tests the family ID, the exact reference code, and a 5-token shingle Jaccard score of 0.8 or more.

The dropped file records no row removed for `eval_overlap` or for `eval_near_duplicate`. So that filter found nothing. Source: [v3_dropped.jsonl](competition/artifacts/training/v3_dropped.jsonl).

We also checked the splits against each other. The dev split shares 0 task IDs and 0 family IDs with train. The locked_ood split shares 0 task IDs with train and 0 with dev.

The build's own filters see only the internal splits, so we also audited the finished train set against every eval set, with [audit_overlap.py](competition/rft/audit_overlap.py). It compares the user prompt and the full assistant text of each of the 254 rows with 783 eval documents: the 197 KernelBench-Verified tasks' prompts, references and hidden tests (591), the 24 ComputeEval problems' prompts, baselines and tests (72), and the 120 general sentinel prompts. It finds 0 exact duplicates and 0 pairs at or above 0.4 word 5-gram containment. The largest containment is 0.235, between one user prompt and a KernelBench reference module's skeleton. Source: [overlap_audit.json](competition/artifacts/data/overlap_audit.json).

The ComputeEval dataset is under the NVIDIA Evaluation Dataset License, which does not allow redistributing it in whole or in part, so none of its text is published. The eval downloads `nvidia/compute-eval` at the pinned revision at run time and refuses bytes that do not match the pinned SHA-256. We audited every published file for dataset text with [audit_license.py](competition/rft/audit_license.py): an exact-document digest check plus a rolling hash over every 40-token window, with a six-distinct-token filter so degenerate runs like a repeated loss value do not count. It scanned 130 files (the repository artifacts, the train set and the trajectories archive) against the 72 selected prompt, baseline and test documents and found no exact copies and no shared 40-token runs; the strongest 5-gram containment is 0.25, canonical GEMM code against a CUDA/92 baseline. The longest run shared between `v3_train.jsonl` and any ComputeEval document is 27 tokens of `{0.0f, ...}` zero-initializer boilerplate; at 28 tokens and beyond there are no shared runs. The published grade records keep scores and timings and drop the command strings and captured output that could echo test files ([sanitize_grade.py](competition/rft/sanitize_grade.py)). Source: [license_audit.json](competition/artifacts/data/license_audit.json).

## 7 Limitations and threats to validity

1. Every kernel run draws 1 sample. The KernelBench-Verified protocol draws 5 and reports the best of 5. Our paired tests therefore have less power than the protocol's.
2. The 48 dev tasks sit in 48 families. Our own pre-registration calls the dev estimate exploratory.
3. The locked_ood split was never used for evaluation. It holds 100 tasks in 100 families. The build script uses it only to exclude training rows.
4. Most training speedups come from other GPUs. 212 of 254 rows were timed on an L4 or a T4. Only 42 were timed on an H200, and none of those are compute_gemm rows.
5. Three grading shards failed to load. The build dropped 30 rows for a candidate mismatch.
6. Two verification jobs were canceled. `rft3-kb197-verify-base` and `rft3-kb197-verify-v3` ended with status CANCELED. We reran the work as four tail jobs.
7. No file records why we chose checkpoint-127. The official-prompt dev48 run, the 197-problem run and the ComputeEval run all use `checkpoint-127`. The dev48 results show epoch 1 and epoch 2 within noise of each other.
8. The ComputeEval set holds 24 problems: 1 easy, 15 medium and 8 hard. We ran three seeds (42, 43, 44), and the per-seed counts and paired tests are in Tables 15 to 17. The seed check shows how much sampling moves this model: v3 passes 7 to 14 of 24 across seeds, the base 11 to 12, and v3 more often finishes without writing code (11 of 24 at seed 44 against 7). The 197-task headline is one paired seed (42); the eval command takes `--seed`, so the three-seed rerun is one command per seed, and the seed sweep we ran is on ComputeEval.
9. The baseline timing file is not available. Our speedups use our own H200 timing against a TF32 eager reference. They are not comparable with the published KernelBench-Verified leaderboard numbers.
10. Our timing mode is stricter than upstream. We use 10 warmups and 30 shuffled blocks with a cache flush. Upstream uses 3 warmups and 10 blocks.
11. The general sentinel run used short answers. It ran with thinking off and a limit of 512 new tokens.
12. Some cost entries are missing. The ledger holds no `usd_est` for the 5 candidate generation jobs or for the training job. The Modal L4 and T4 grading cost is not in this ledger at all.
13. The two evaluation settings differ in the prompt and in the extractor. We ran no setting that changes only one of them.

## 8 Future work

The data supports four follow-up studies on v3 itself. We have not run them.

1. **Re-time the training rows on H200.** Re-grade all 254 rows on an H200 and rebuild the set from rows with H200 speed evidence. This removes the 212 rows that were timed on an L4 or a T4. It also fills the gap in the compute_gemm class.
2. **Evaluate on the locked_ood split.** The split holds 100 tasks in 100 families and no evaluation has read it. A paired run there gives the fresh held-out confirmation that our decision rule asks for.
3. **Separate the prompt from the extractor.** Run the 48 dev tasks with our prompt and the upstream extractor. Then run them with the official prompt and our extractor. This shows which of the two changes moves the result.
4. **Draw 5 samples per task.** The KernelBench-Verified protocol draws 5 samples and reports the best of 5. Our runs draw 1. The current timed task counts on the 197-problem set are 11 for the base and 22 for v3.

## 9 Reproducibility

### 9.1 Code and data

All paths are relative to the repository root.

| Item | Path |
|---|---|
| Training data | `v3_train.jsonl`, the public dataset named in `finetune.dataset` (11 MB, over the per-file commit limit) |
| Dropped rows | [v3_dropped.jsonl](competition/artifacts/training/v3_dropped.jsonl) |
| Build statistics | [v3_stats.json](competition/rft/v3_stats.json) |
| Build script | [build_v3.py](competition/rft/build_v3.py) |
| Training YAML | [v3_sft_gemma4_lora.yaml](competition/configs/v3_sft_gemma4_lora.yaml) |
| Training driver | [rft_train_v3.py](competition/rft/rft_train_v3.py) |
| Launch report | [v3_launch_report.json](competition/artifacts/training/v3_launch_report.json) |
| Candidate sources | [gen_or.py](competition/rft/gen_or.py), [teacher31b.py](competition/rft/teacher31b.py), [fixer.py](competition/rft/fixer.py) |
| dev48 driver | [rft_eval_v3.py](competition/rft/rft_eval_v3.py) |
| Official-prompt dev48 driver | [rft_kbprompt_dev_v3.py](competition/rft/rft_kbprompt_dev_v3.py) |
| KernelBench-Verified driver | [rft_kb_eval_v3.py](competition/rft/rft_kb_eval_v3.py) |
| ComputeEval driver | [rft_compute_eval_v3.py](competition/rft/rft_compute_eval_v3.py) |
| Verifier | [verifier.py](competition/verifier.py) |
| Halo prompt | [hopper_cuda_prompts.py](competition/prompts/hopper_cuda_prompts.py) |
| KernelBench prompt and extractor | [kernelbench_prompt.py](competition/prompts/kernelbench_prompt.py) |
| Generation harness | [eval_vllm_generate.py](competition/eval_vllm_generate.py) |
| Kernel eval harness | [eval_kernels.py](competition/eval_kernels.py) |
| ComputeEval harness | [eval_compute_eval.py](competition/eval_compute_eval.py) |
| ComputeEval prompt | [compute_eval_prompting.py](competition/compute_eval_prompting.py) |
| ComputeEval config | [compute_eval_diagnostic.json](competition/configs/compute_eval_diagnostic.json) |
| Job ledger | [jobs.jsonl](competition/artifacts/jobs.jsonl) |
| Vendored upstream code | [kernel_bench_verified](competition/vendor/kernel_bench_verified) |

Everything above is committed except the training set, the task splits and four source files that run larger than the 10 MB per-file limit.

- The training data (`v3_train.jsonl`, 11 MB) is over the 10 MB per-file limit. Its public copy is the Hugging Face dataset named in `finetune.dataset` of [submission.yaml](competition/submission.yaml), with the recorded SHA-256 in section 9.2.
- The task splits come from the internal `data_cache/op_graphs` tree (git-ignored at `.gitignore` line 118); the evaluation sets used for the reported numbers are the public KernelBench-Verified and ComputeEval sets.
- `or26/modal_out.jsonl` (50 MB, the oracle-grading dump) and `gemm_extra/` (19 MB, extra teacher candidates) are over the per-file limit and are not committed. Their audited counts are in [v3_stats.json](competition/rft/v3_stats.json).
- During the work all 28 v3 jobs wrote to private Hugging Face buckets. Twenty-seven jobs wrote to `hf://buckets/aarush323/halo-runs`. The `fix-grade` job wrote to `hf://buckets/prathameshk421/halo-runs`. The committed copies above are the evidence; source: `outputs` in [jobs.jsonl](competition/artifacts/jobs.jsonl).

### 9.2 Checksums

| Item | SHA-256 |
|---|---|
| Training dataset | `25f2d8b39f3470e5aed70c160fa985fec5c12c4a0df16da5c1fe780136466ec0` |
| Chat template | `f798c1d688e85e062db91c7111f19c0e0eaeff57d2310a4da7f0d5b64ef5a798` |
| Training YAML | `ed644461ab143be39974d63817d9fdeebf144935c92e46745ce05968fc3a231c` |
| Adapter at step 127 | `423c327a9c412d3f53734f659f299dc8f758d8030d587a61c3becafe0c04d93e` |
| Adapter at step 254 | `46463a9a51c5d4c75a891163440a462b7c4aa538065261bcc7f1d6b3102d4afd` |

Source: [v3_launch_report.json](competition/artifacts/training/v3_launch_report.json).

### 9.3 Commits and images

The v3 work was produced on branch `work`. The paths in section 9.1 are the committed copies. The base commit of the competition work is `2ffbfc15639dc288163214618e17a2e76d63c1fa`, from [submission.yaml](competition/submission.yaml).

Of the 35 v3 jobs, 34 ran on flavor `h200` and 1 on flavor `h200x2`. Eighteen jobs used image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Seventeen jobs used `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Source: [jobs.jsonl](competition/artifacts/jobs.jsonl).

### 9.4 Commands

The training job runs this command inside the image, built at [rft_train_v3.py:143](competition/rft/rft_train_v3.py:143):

```
halo launch sft /outputs/wave3b_rft/train-v3-e84413e59228/train.yaml --root /workspace/repo_src --nproc 2
```

The local equivalent is:

```
torchrun --nproc_per_node=2 scripts/training/sft.py competition/configs/v3_sft_gemma4_lora.yaml
```

The launch command that submitted the job is:

```
python -B competition/rft/rft_train_v3.py --submit
```

### 9.5 Cost

Table 25 shows the recorded cost of the v3 work. All jobs ran on H200 or H200x2.

| Group | Jobs | Running seconds | Recorded USD |
|---|---|---|---|
| Candidate generation | 5 | 3699 | not recorded |
| Training | 1 | 1224 | not recorded |
| dev48 generate and verify, both checkpoints | 4 | 2161 | 3.001389 |
| ComputeEval generate and grade, seed 42 | 3 | 1292 | 1.794444 |
| ComputeEval generate and grade, seeds 43 and 44 | 6 | 2715 | 3.770833 |
| ComputeEval environment smoke | 1 | 95 | 0.131944 |
| KernelBench-Verified 197, all 8 jobs | 8 | 9308 | 12.927778 |
| Official-prompt dev48 generate and verify | 4 | 1786 | 2.480556 |
| Official-prompt dev48, regrade with fixed grader | 2 | 1013 | 1.406944 |
| deepseek-fix grading | 1 | 1026 | 1.424994 |
| Total | 35 | 24319 | 26.938882 |

Source: [jobs.jsonl](competition/artifacts/jobs.jsonl). The 8-job KernelBench-Verified total also appears as `estimated_gpu_cost_usd` in [comparison.json](competition/artifacts/kb197/comparison.json). The `fix-grade` job ended with status ERROR.

Two running times in that table are reconstructed, not measured. The jobs `rft3-kb197-verify-base` and `rft3-kb197-verify-v3` were canceled. Their 1879 and 2010 seconds come from the ledger field `runtime_source`, which reads "estimated from HF start time and saved checkpoint immediately before cancellation".

We summed the recorded values ourselves. For the 22 v3 jobs that carry a `usd_est`, all on H200, the value equals the running seconds divided by 3600 and multiplied by 5.

The cost table excludes these items:

- The 5 candidate generation jobs and the training job have no `usd_est` in the ledger. The launch report gives the training job a cost of 3.4 USD at 10 USD per hour. It also gives an estimate range of 3.33 to 5.0 USD and a timeout cost of 7.5 USD. Source: [v3_launch_report.json](competition/artifacts/training/v3_launch_report.json).
- The Modal L4 grading cost is not in this ledger.
- The T4 grading cost is not in this ledger.
- The Baseten repair cost is not recorded in any file we read.
- The OpenRouter cost is recorded only in the candidate files. The file `or26/candidates.jsonl` records 4.9103 USD over 1060 rows. The file `t31/candidates.jsonl` records 0.2118 USD over 60 rows. The file `gemm_extra/g31_candidates.jsonl` records 0.6907 USD over 199 of its 200 rows. The sum is 5.8128 USD.

## 10 Third-party models and datasets

Team lead: @aarush323

| Item | Identifier | Version | Role |
|---|---|---|---|
| Base and student model | `google/gemma-4-26B-A4B-it` | revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | the model we fine-tune and the source of 196 training rows |
| Student model, API copy | `google/gemma-4-26b-a4b-it` | no revision recorded | the same model, sampled through OpenRouter for 89 training rows |
| Teacher model | `google/gemma-4-31b-it` | no revision recorded | source of 45 training rows |
| Repair model | `deepseek-ai/DeepSeek-V4.1-Flash` | no revision recorded | source of 13 training rows |
| ComputeEval dataset | `nvidia/compute-eval` | revision `60301f090273ee64967105ebb2eb5bad0aed3595`, release 2026.2.1 | 24-problem evaluation set |
| ComputeEval prompt contract | `compute_eval.generation.prompting` | commit `0970b85c` | prompt format and answer extraction |
| KernelBench-Verified harness code | vendored at [kernel_bench_verified](competition/vendor/kernel_bench_verified) | upstream commit `3fdf6fec7372a4d0cb682635f00e7bdcbc55d50e`, MIT licence, Copyright (c) Meta Platforms, Inc. and affiliates | prompt builder, extractor and hidden tests |
| KernelBench paper | arXiv:2502.10517 | 2025 | benchmark definition |
| KernelBench-Verified paper | arXiv:2607.16241 | submitted 26 June 2026 | protocol we follow |

The internal task generator is ours. It writes the splits in `data_cache/op_graphs` at generator version 1.0.0. Source: [generation_report.json](data_cache/op_graphs/generation_report.json).

## 11 Platforms used

| Platform | What ran there | Amount |
|---|---|---|
| Hugging Face Jobs | all vLLM generation, all verification, and the LoRA training | 28 jobs: 27 on H200 and 1 on H200x2, 21509 running seconds, 23.036105 USD recorded |
| Modal | the L4 grader, run as one wave over the new OpenRouter answers | 160 of the 254 training rows graded, in `or26/modal_out.jsonl` and `or26/modal_out_regrade.jsonl`. Of those, 89 are OpenRouter answers and 71 are vLLM answers |
| Google Colab | the L4 grading queues for the teacher answers | 45 of the 254 training rows graded, in `colab/t31.grade.json`, `colab/t31fix.grade.json` and `gemm_extra/g31_grade_*.jsonl` |
| OpenRouter | sampling of the base model and of the teacher model | 1060 base-model candidates in `or26/candidates.jsonl`, 60 teacher candidates in `t31/candidates.jsonl`, 200 teacher candidates in `gemm_extra/g31_candidates.jsonl`, 5.8128 USD recorded |
| Baseten | the repair model | 114 repair candidates in `fix/candidates.jsonl`, no cost recorded |
| Not recorded | the T4 grader | 7 of the 254 training rows graded, all repair answers, in `fix/rest.grade.json` |

Sources: [jobs.jsonl](competition/artifacts/jobs.jsonl), [v3_stats.json](competition/rft/v3_stats.json), the `grading_report` field of `v3_train.jsonl`, [modal_wave.py](competition/rft/modal_wave.py), [feed_colab.py](competition/rft/feed_colab.py), [gen_or.py](competition/rft/gen_or.py), [teacher31b.py](competition/rft/teacher31b.py) and [fixer.py](competition/rft/fixer.py).

## References

1. A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré and A. Mirhoseini. KernelBench: can LLMs write efficient GPU kernels? arXiv:2502.10517, 2025.
2. Y. Zhang, P. Yu, J. Wang, M. (X.) Fan, J. Reed, A. Mirhoseini and W. Su. KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch? arXiv:2607.16241, submitted 26 June 2026. https://arxiv.org/abs/2607.16241
3. Meta Platforms, Inc. KernelBench-Verified harness code, MIT licence. Vendored at [kernel_bench_verified](competition/vendor/kernel_bench_verified), upstream commit `3fdf6fec7372a4d0cb682635f00e7bdcbc55d50e`.
4. NVIDIA. ComputeEval dataset `nvidia/compute-eval`, revision `60301f090273ee64967105ebb2eb5bad0aed3595`, release 2026.2.1. The prompt contract is `compute_eval.generation.prompting` at commit `0970b85c`. We found no paper for this dataset.
5. White Circle. Halo training framework, image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The competition rules are in [AGENTS.md](AGENTS.md).
