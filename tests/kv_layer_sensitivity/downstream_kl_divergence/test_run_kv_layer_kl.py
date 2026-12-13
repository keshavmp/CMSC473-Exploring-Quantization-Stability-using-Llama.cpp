# Check single-layer KV overrides, command construction, subprocess
# execution, and result handling for downstream KL sensitivity experiments.
# Run with python -m pytest tests/kv_layer_sensitivity/downstream_kl_divergence/test_run_kv_layer_kl.py.

import json
import os
import subprocess

import pytest

from src.kv_layer_sensitivity.downstream_kl_divergence import (
    run_kv_layer_kl as runner,
)


def test_baseline_clears_stale_overrides_and_mixed_run_sets_its_own(
    monkeypatch
):
    monkeypatch.setenv("LLAMA_KV_OVERRIDE_LAYER", "99")
    monkeypatch.setenv("LLAMA_KV_OVERRIDE_TENSOR", "v")
    monkeypatch.setenv("LLAMA_KV_OVERRIDE_TYPE", "q8_0")

    baseline = runner.build_environment()
    mixed = runner.build_environment(
        layer=0, tensor="k", precision="q4_0"
    )

    assert not any(
        key.startswith("LLAMA_KV_OVERRIDE_") for key in baseline
    )
    assert baseline["LLAMA_ATTN_ROT_DISABLE"] == "1"
    assert mixed["LLAMA_ATTN_ROT_DISABLE"] == "1"
    assert mixed["LLAMA_KV_OVERRIDE_LAYER"] == "0"
    assert mixed["LLAMA_KV_OVERRIDE_TENSOR"] == "k"
    assert mixed["LLAMA_KV_OVERRIDE_TYPE"] == "q4_0"
    assert os.environ["LLAMA_KV_OVERRIDE_LAYER"] == "99"


def test_common_command_preserves_experimental_settings():
    command = runner.common_command()

    assert command[0] == str(runner.LLAMA_PERPLEXITY)
    assert command[command.index("--model") + 1] == str(runner.MODEL)
    assert command[command.index("--ctx-size") + 1] == "512"
    assert command[command.index("--batch-size") + 1] == "512"
    assert command[command.index("--chunks") + 1] == "2"
    assert command[command.index("--n-gpu-layers") + 1] == "99"
    assert command[command.index("--flash-attn") + 1] == "on"

    # All cache tensors default to F16 unless explicitly overridden.
    assert command[command.index("--cache-type-k") + 1] == "f16"
    assert command[command.index("--cache-type-v") + 1] == "f16"


def test_run_perplexity_captures_subprocess_output(
    monkeypatch, tmp_path
):
    command = ["llama-perplexity", "--kl-divergence"]
    env = runner.build_environment()
    log_file = tmp_path / "perplexity.log"

    # Simulate subprocess output without launching llama-perplexity.
    def fake_run(args, *, stdout, stderr, env, check):
        assert args == command
        assert stderr == subprocess.STDOUT
        assert check is True
        assert env["LLAMA_ATTN_ROT_DISABLE"] == "1"

        stdout.write("Simulated KL evaluation output\n")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    text, elapsed = runner.run_perplexity(
        command, log_file, env
    )

    assert text == "Simulated KL evaluation output\n"
    assert log_file.read_text(encoding="utf-8") == text
    assert elapsed >= 0


def test_run_perplexity_propagates_subprocess_failure(
    monkeypatch, tmp_path
):
    command = ["llama-perplexity"]
    log_file = tmp_path / "failed.log"

    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    with pytest.raises(subprocess.CalledProcessError):
        runner.run_perplexity(
            command,
            log_file,
            runner.build_environment(),
        )


def test_evaluate_configuration_saves_metrics_and_metadata(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)

    reference = tmp_path / "reference.kld"
    reference.touch()

    metrics = {
        "mean_kl": 0.001,
        "median_kl": 0.0005,
        "p95_kl": 0.003,
    }

    # Mock inference and KL parsing to isolate result handling.
    def fake_run(command, log_file, env):
        assert "--kl-divergence" in command
        assert (
            command[command.index("--kl-divergence-base") + 1]
            == str(reference)
        )
        assert env["LLAMA_KV_OVERRIDE_LAYER"] == "11"
        assert env["LLAMA_KV_OVERRIDE_TENSOR"] == "k"
        assert env["LLAMA_KV_OVERRIDE_TYPE"] == "q4_0"

        return "Simulated KL output", 2.5

    def fake_parse(text):
        assert text == "Simulated KL output"
        return metrics

    monkeypatch.setattr(runner, "run_perplexity", fake_run)
    monkeypatch.setattr(runner, "parse_kl", fake_parse)

    result = runner.evaluate_configuration(
        "phase5a",
        "arc_easy",
        11,
        "k",
        "q4_0",
        reference,
    )

    output_file = (
        tmp_path
        / "phase5a"
        / "evaluations"
        / "arc_easy"
        / "layer_11_k_q4_0"
        / "kl.json"
    )

    assert output_file.is_file()
    assert json.loads(
        output_file.read_text(encoding="utf-8")
    ) == result

    assert result["phase"] == "phase5a"
    assert result["task"] == "arc_easy"
    assert result["layer"] == 11
    assert result["tensor"] == "k"
    assert result["quantization"] == "q4_0"
    assert result["weight_quantization"] == "Q2_K"
    assert result["baseline_k"] == "f16"
    assert result["baseline_v"] == "f16"
    assert result["context_size"] == 512
    assert result["chunks"] == 2
    assert result["gpu_layers"] == 99
    assert result["flash_attention"] is True
    assert result["attention_rotation_disabled"] is True
    assert result["direction"] == "F16 KV || mixed KV"
    assert result["units"] == "nats"
    assert result["elapsed_seconds"] == 2.5
    assert result["kl"] == metrics


def test_failed_evaluation_removes_stale_results(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)

    reference = tmp_path / "reference.kld"
    reference.touch()

    output_file = (
        tmp_path
        / "phase5a"
        / "evaluations"
        / "arc_easy"
        / "layer_00_v_q8_0"
        / "kl.json"
    )

    output_file.parent.mkdir(parents=True)
    output_file.write_text(
        '{"old_result": true}',
        encoding="utf-8",
    )

    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, ["llama-perplexity"]
        )

    monkeypatch.setattr(runner, "run_perplexity", fake_run)

    with pytest.raises(subprocess.CalledProcessError):
        runner.evaluate_configuration(
            "phase5a",
            "arc_easy",
            0,
            "v",
            "q8_0",
            reference,
        )

    # A failed rerun must not leave a previous successful result.
    assert not output_file.exists()