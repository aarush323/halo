"""CPU coverage for the handoff between the vLLM generator and the CUDA verifier."""

import hashlib
import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from competition import eval_kernels
from competition import eval_vllm_generate as generator
from competition.pipeline import run_wave3b as wave
from competition.scripts import batch_verify_h200


def test_merge_gemma_lora_across_shards(tmp_path, monkeypatch):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    monkeypatch.setenv("HF_HOME", str(tmp_path / "cache"))
    config = {"base_model_name_or_path": str(base), "r": 2, "lora_alpha": 6}
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    index, weights, factors = {}, {}, {}
    a = torch.tensor([[1, 2, 3], [2, -1, 1]], dtype=torch.bfloat16)
    b = torch.tensor([[1, 2], [-2, 1]], dtype=torch.bfloat16)
    for i, projection in enumerate(("q_proj", "k_proj", "v_proj", "o_proj")):
        module = f"model.language_model.layers.0.self_attn.{projection}"
        key = module + ".weight"
        shard = f"model-{i % 2}.safetensors"
        index[key] = shard
        weights.setdefault(shard, {})[key] = torch.full((2, 3), i, dtype=torch.bfloat16)
        for name, tensor in (("A", a), ("B", b)):
            factors.setdefault(name, {})[f"base_model.model.{module}.lora_{name}.weight"] = tensor.clone()
    index["untouched.weight"] = "model-2.safetensors"
    weights[index["untouched.weight"]] = {"untouched.weight": torch.ones(1)}
    for shard, state in weights.items():
        save_file(state, base / shard)
    for name, state in factors.items():
        save_file(state, adapter / f"adapter_model-{name}.safetensors")
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    for name in ("config.json", "tokenizer.json", "processor_config.json", "chat_template.jinja"):
        (base / name).write_text(f"fixture {name}")
    target = Path(generator.resolve_model(str(adapter)))
    assert target.parent == tmp_path / "cache"
    for name, state in weights.items():
        merged = load_file(target / name)
        for key, original in state.items():
            expected = (
                (original.float() + 3 * (b.float() @ a.float())).bfloat16() if key != "untouched.weight" else original
            )
            torch.testing.assert_close(merged[key], expected, rtol=0, atol=0)
    for path in base.iterdir():
        if path.suffix != ".safetensors" or path.name == index["untouched.weight"]:
            assert (target / path.name).read_bytes() == path.read_bytes()
    monkeypatch.setattr(generator, "merge_adapter", lambda *a, **kw: pytest.fail("unexpected second merge"))
    assert generator.resolve_model(str(adapter)) == str(target)


@pytest.mark.parametrize(
    ("mode", "option", "expected"), [("general", "--sentinels", 512), ("kernels", "--problems", 16384)]
)
def test_output_token_budget(mode, option, expected):
    argv = ["--mode", mode, option, "input", "--output", "out"]
    assert generator.build_parser(argv).max_new_tokens == expected
    assert generator.build_parser([*argv, "--max-new-tokens", "19"]).max_new_tokens == 19


def test_generate_token_ids_and_per_task_sampling(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "fork")
    problems, output = tmp_path / "dev.jsonl", tmp_path / "candidates.jsonl"
    tasks = [{"task_id": name, "reference_code": "import torch\n"} for name in ("first", "second")]
    generator.write_jsonl(problems, tasks)
    calls = []

    class Tokenizer:
        eos_token_id = 3
        unk_token_id = 0

        def convert_tokens_to_ids(self, token):
            return 0

        def apply_chat_template(self, messages, **kwargs):
            return "<bos>" + messages[0]["content"]

        def __call__(self, text, *, add_special_tokens):
            assert text.startswith("<bos>")
            return {"input_ids": [1, 1, 2] if add_special_tokens else [1, 2]}

        def decode(self, ids, **kwargs):
            return "print(1)"

    class Engine:
        def __init__(
            self, *, model, max_model_len, gpu_memory_utilization, enable_prefix_caching, language_model_only
        ):
            assert model == "resolved"
            assert max_model_len == 24576 and gpu_memory_utilization == 0.9 and enable_prefix_caching
            assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn" and language_model_only

        def get_default_sampling_params(self):
            return SimpleNamespace(top_k=64, top_p=0.95, temperature=1.0)

        def generate(self, prompts, params, *, use_tqdm):
            calls.append((prompts, params))
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[4, 3])]) for _ in prompts]

    monkeypatch.setattr(generator, "resolve_model", lambda model, **kw: "resolved")
    monkeypatch.setattr(generator, "load_tokenizer", lambda *a: Tokenizer())
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace))
    assert generator.main(["--mode", "kernels", "--problems", str(problems), "--output", str(output)]) == 0
    [(prompts, params)] = calls
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert prompts == [{"prompt_token_ids": [1, 2]}] * 2
    assert params[0] is not params[1] and params[0].seed != params[1].seed
    for row, param in zip(rows, params, strict=True):
        assert row["sampling_seed"] == param.seed < 2**63
        assert (param.top_k, param.top_p, param.temperature) == (64, 0.95, 1.0)
        assert row["seed"] == 42 and param.max_tokens == 16384 and param.stop_token_ids == [3]


@pytest.mark.parametrize(
    "changed",
    [
        "candidate_code",
        "reference_code",
        "hidden_test_spec",
        "seed",
        "dialect",
        "timing_mode",
        "prompt_sha256",
        None,
    ],
)
def test_verify_candidates_resume_fingerprint(tmp_path, monkeypatch, changed):
    candidates, output = tmp_path / "rows.jsonl", tmp_path / "reports" / "score.json"
    row = {
        "task_id": "test",
        "reference_code": "base",
        "candidate_code": "kernel",
        "hidden_test_spec": "hidden",
        "seed": 9876,
        "sampling_seed": 9876,
        "dialect": "cuda",
        "prompt_sha256": "prompt",
        "fingerprint": {},
        "generated_tokens": 15,
    }
    calls = []

    def verify(ref, code, **kw):
        calls.append((ref, code, kw))
        return {"compiled": False, "correct": False, "EPISODE_INVALID": False}

    monkeypatch.setattr(
        batch_verify_h200, "_load_verifier_module", lambda: SimpleNamespace(verify_and_time_candidate=verify)
    )
    argv = [
        "eval_kernels.py",
        "--verify-candidates",
        str(candidates),
        "--output",
        str(output),
        "--seed",
        "42",
        "--resume",
        "--skip-env-check",
        "--precompile-workers",
        "0",
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    generator.write_jsonl(candidates, [row])
    assert eval_kernels.main() == 0
    report = json.loads(output.read_text())
    [saved] = report["tasks"]
    assert calls[0][2]["seed"] == 42 and calls[0][2]["mode"] == "final_4dist"
    assert saved["generated_tokens"] == 15 and saved["candidate_sha256"] == hashlib.sha256(b"kernel").hexdigest()
    generator.write_jsonl(eval_kernels.checkpoint_path(output), [saved])
    if changed == "seed":
        argv[argv.index("--seed") + 1] = "43"
    elif changed == "timing_mode":
        argv.extend(["--timing-mode", "upstream"])
    elif changed:
        row[changed] = "triton" if changed == "dialect" else "new"
    generator.write_jsonl(candidates, [row])
    assert eval_kernels.main() == 0
    assert len(calls) == (1 if changed is None else 2)
    assert calls[-1][2]["seed"] == (43 if changed == "seed" else 42)


def test_eval_gate_dry_run_images_and_files(tmp_path, capsys, monkeypatch):
    budget = wave.check_hf_budget
    monkeypatch.setattr(wave, "check_hf_budget", lambda *a, **kw: budget(*a, ledger_path=tmp_path / "ledger", **kw))
    problems, sentinels = tmp_path / "dev.jsonl", tmp_path / "sentinels.jsonl"
    problems.write_text('{"task_id":"one"}\n')
    sentinels.write_text('{"domain":"math"}\n')
    assert (
        wave.main(
            [
                "eval-gate-vllm",
                "--dry-run",
                "--output-tag",
                "cpu-smoke",
                "--max-tasks",
                "4",
                "--max-per-domain",
                "1",
                "--timeout",
                "10m",
                "--sentinels",
                str(sentinels),
                "--dev-problems",
                str(problems),
            ]
        )
        == 0
    )
    jobs = json.loads(capsys.readouterr().out)["jobs"]
    assert [job["image"] for job in jobs] == [wave.VLLM_IMAGE] * 2 + [wave.VERIFY_IMAGE] * 2
    assert all(job["status"] == "dry_run" and job["flavor"] == "h200" and job["timeout"] == "10m" for job in jobs)
    for index, arm in enumerate(("base", "r01")):
        gen, verify = jobs[index]["cmd"], jobs[index + 2]["cmd"]
        assert "export HF_HOME=" in gen and "--max-tasks 4" in gen and "--max-new-tokens 16384" in gen
        assert "--max-per-domain 1" in gen and "--max-new-tokens" not in next(
            line for line in gen.splitlines() if "--mode general" in line
        )
        assert "--timing-mode hardened" in verify
        for (source, dest), command in zip(
            wave.VLLM_KERNEL_PASSES[arm],
            [line for line in verify.splitlines() if "--verify-candidates" in line],
            strict=True,
        ):
            tokens = shlex.split(command)
            assert tokens[tokens.index("--verify-candidates") + 1].endswith("/cpu-smoke/" + source)
            assert tokens[tokens.index("--output") + 1].endswith("/cpu-smoke/" + dest)


def test_failed_generation_never_starts_verification(monkeypatch):
    submissions = []

    def fail_r01(**spec):
        submissions.append(spec["name"])
        if "r01" in spec["name"]:
            raise RuntimeError("generation failed")
        return {"status": "COMPLETED"}

    monkeypatch.setattr(wave, "check_hf_budget", lambda *a, **kw: {})
    monkeypatch.setattr(wave, "stage_eval_inputs", lambda **kw: {})
    monkeypatch.setattr(wave, "run_hf_job", fail_r01)
    monkeypatch.setattr(wave, "load_env", dict)
    with pytest.raises(RuntimeError, match="generation failed"):
        wave.main(["eval-gate-vllm", "--output-tag", "cpu", "--timeout", "1m"])
    assert set(submissions) == {"wave3b-cpu-a-base", "wave3b-cpu-a-r01"}


def test_invalid_verdict_can_retry_with_same_generated_candidate(tmp_path, monkeypatch):
    path, output = tmp_path / "rows.jsonl", tmp_path / "report.json"
    row = {
        "task_id": "one",
        "reference_code": "base",
        "candidate_code": "kernel",
        "hidden_test_spec": None,
        "dialect": "cuda",
        "prompt_sha256": "prompt",
        "fingerprint": {},
    }
    generator.write_jsonl(path, [row])
    verdicts = iter([True, False])
    verifier = SimpleNamespace(
        verify_and_time_candidate=lambda *a, **kw: {
            "EPISODE_INVALID": next(verdicts),
            "compiled": False,
            "correct": False,
        }
    )
    monkeypatch.setattr(batch_verify_h200, "_load_verifier_module", lambda: verifier)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--verify-candidates",
            str(path),
            "--output",
            str(output),
            "--seed",
            "42",
            "--resume",
            "--skip-env-check",
            "--precompile-workers",
            "0",
        ],
    )
    assert eval_kernels.main() == 2
    assert eval_kernels.checkpoint_path(output).is_file()
    assert eval_kernels.main() == 0
    assert not eval_kernels.checkpoint_path(output).exists()
    assert json.loads(output.read_text())["metrics"]["invalid_episodes"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
