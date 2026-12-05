# Gemma CUDA recovery handoff

The admission audit accepted **61 distinct CUDA prompts across 36 families** at 11:55 p.m. IST on Dec 4. The target is 60 CUDA prompts plus eight general replay rows. The latest count and exact task IDs are in [latest_readiness.json](training/latest_readiness.json). Review workers can still add verdicts. Run the audit again before using the count.

The checkout is on `work` at `13ad6d45`. The recovery files live under the gitignored `runs/` tree, so use this checkout in the next session. Existing tracked edits belong to other work. Five pooled H200 jobs completed with a combined recorded charge of $2.89. Their job records are in `runs/jobs.jsonl` and their input and output bundles are in [batched_verification/](batched_verification/). The local cleanup removed 7.91 MiB of stale Python bytecode. It preserved the data and run directories.

## Admission

From the repository root, run:

```bash
pilot=runs/wave3b/recovery_pilot
python3 "$pilot/training/ready.py"
```

The audit joins the exact original prompt, normalized kernel bytes, and worked-solution digest with the independent verdict, teacher or public-source attribution, and the two GPU grades. It uses the same checks as [freeze.py](training/freeze.py). A successful canonical grade covers four input distributions. It does not substitute for reading the code. The review found an operation-order error that a zero-initialized bias hid, an unsynchronized shared-memory reuse, and a grid cap that left outputs unwritten. See [source_holds.jsonl](training/source_holds.jsonl).

The public launcher repairs were tested twice as their source changed. The first job checked `self._ext` binding. The public even subset then needed the two required compiler flags as well. Keep the final grades tied to the exact source that produced them. The four-distribution verifier for `cudallm-sft-341` reports an empty nonfinite array because its output is integer. The existing audit requires `[0]` and holds it. Any general support for integer outputs needs explicit output-dtype evidence and a separate validation of that change.

Start with notes whose kernels already passed both shapes. The [deadline revisions](training/deadline_revisions/) preserve exact Nebius responses and per-note verdicts. The recent errors were in warp layout, input read counts, accumulation order, or a worked example. Read the repaired explanation against the source before recording a new keep. Public spans have specific provenance and must match the archived response verbatim. New explanation requests go through Nebius.

The public-note review admitted two more rows by taking exact contiguous excerpts from saved Nebius responses. The omitted sentences made false claims about scan width and NaN behavior. The parent response hash, exact span and reviewed kernel are recorded in [public_final_review/](training/public_final_review/). Remaining archive and shortlist follow-ups can add candidates once their explanations pass independent review. The audit already has enough rows to freeze the pilot in the next session.

The repaired-shortlist review also found two false-positive patterns in the note checker and separate factual errors in the drafts. The grid-stride mechanism is present in the repaired chunk kernel, but the note misstates when blocks repeat rows. The kthvalue note misstates when the NaN exit is reachable. The five-stage reduction note needs its launch count reconciled. Keep these drafts out until the prose clears independent review. See [the shortlist review](semantic4_notes/INDEPENDENT_REVIEW_FINDINGS.md).

## Freeze and train

Once the audit reports at least 60, use a fresh output name. This command selects 60 reviewed prompts with family coverage, reruns the full checks, and writes the mixture and its manifest.

```bash
python3 "$pilot/training/ready.py" --freeze "$pilot/training/recovery60.jsonl"
```

Resolve the final Halo configuration against the actual rendered lengths before training. The earlier label probe covered 12 mixed examples and passed. It does not certify the final 68-example mixture or the final configuration. Use the same config file for the CPU audit and the training launch.

```bash
python3 "$pilot/training/check_cpu.py" "$config" "$pilot/training/recovery60.jsonl"
python3 "$pilot/training/launch.py" dry-run \
  --config "$config" --rows "$pilot/training/recovery60.jsonl" --mask-report "$mask_report"
```

Use the exact report path and confirm it passed for all 68 documents. Verify actual training and serving weight revisions and live credits. Keep the $110 reserve. Start from `google/gemma-4-26B-A4B-it` and save the LoRA in private storage. The provisional recipes need a final sequence-length and optimizer-step check. No training run or recovery checkpoint exists from this thread.

## Evaluate and decide whether to scale

Generate and grade the first frozen five unseen development tasks with [the paired evaluation driver](paired_eval/recovery_eval.py). Reuse the saved base outputs as paired controls. The first five catch serving, extraction and compilation problems. Then use the frozen 48-task order, thinking enabled, seed 42, and the same scorer and timing mode. The baseline has 8 correct and 7 correct-and-fast. R01 scored 0 correct.

Consider scaling only after a gain of at least five net correct tasks, stable correct-and-fast count and stable general sentinels. Confirm the result on fresh held-out families. Preserve the locked final evaluation and obtain approval before any public release. The detailed comparison conditions are in [decision_before_training.json](paired_eval/decision_before_training.json).
