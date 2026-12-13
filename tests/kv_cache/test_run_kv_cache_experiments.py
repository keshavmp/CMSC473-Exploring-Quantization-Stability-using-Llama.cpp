# Check server configuration, metric parsing, performance calculations,
# and argument validation for workload-based KV-cache experiments.
# Run with python -m pytest tests/kv_cache/test_run_kv_cache_experiments.py.

import sys

import pytest

from src.kv_cache.run_kv_cache_experiments import (
    build_server_command,
    metric_delta,
    get_metric,
    build_performance,
    parse_args,
)


def test_server_command_passes_key_and_value_types_independently():
    command = build_server_command(
        "llama-server", "model.gguf",
        port=8081,
        context_size=4096,
        gpu_layers=0,
        k_type="q4_0",
        v_type="f16",
    )

    assert command[command.index("--cache-type-k") + 1] == "q4_0"
    assert command[command.index("--cache-type-v") + 1] == "f16"
    assert command[command.index("--n-gpu-layers") + 1] == "0"


def test_metric_delta_ignores_reset_or_missing_counters():
    before = "tokens_total 10"

    assert metric_delta(before, "tokens_total 13", "tokens_total") == 3.0
    assert metric_delta(before, "tokens_total 3", "tokens_total") is None
    assert metric_delta(before, "", "tokens_total") is None


@pytest.mark.parametrize(
    "metrics, expected",
    [
        ("tokens_total 12.5", 12.5),
        ("tokens_total 0", 0.0),
        ("tokens_total invalid", None),
        ("other_tokens_total 10", None),
        ("", None),
    ],
)
def test_get_metric_handles_valid_missing_and_malformed_values(
    metrics, expected
):
    assert get_metric(metrics, "tokens_total") == expected


def test_build_performance_calculates_evaluation_metrics():
    before = (
        "llamacpp:prompt_tokens_total 100\n"
        "llamacpp:prompt_seconds_total 2\n"
        "llamacpp:tokens_predicted_total 20\n"
        "llamacpp:tokens_predicted_seconds_total 1\n"
    )

    after = (
        "llamacpp:prompt_tokens_total 600\n"
        "llamacpp:prompt_seconds_total 4\n"
        "llamacpp:tokens_predicted_total 70\n"
        "llamacpp:tokens_predicted_seconds_total 3\n"
        "llamacpp:n_tokens_max 1024\n"
    )

    performance = build_performance(before, after, 8.0)

    # Only tokens and processing time accumulated during evaluation count.
    assert performance["prompt_tokens"] == 500
    assert performance["prompt_seconds"] == 2
    assert performance["prompt_tokens_per_second"] == pytest.approx(250)
    assert performance["generation_tokens"] == 50
    assert performance["generation_seconds_raw_unvalidated"] == 2
    assert performance["max_observed_sequence_length"] == 1024
    assert performance["evaluation_wall_seconds"] == 8.0

    # Generation throughput is intentionally disabled until timing is validated.
    assert performance["generation_tokens_per_second"] is None


@pytest.mark.parametrize(
    "after",
    [
        (
            "llamacpp:prompt_tokens_total 200\n"
            "llamacpp:prompt_seconds_total 2\n"
        ),
        "llamacpp:prompt_tokens_total 200\n",
        "llamacpp:prompt_seconds_total 4\n",
        (
            "llamacpp:prompt_tokens_total 200\n"
            "llamacpp:prompt_seconds_total 1\n"
        ),
    ],
)
def test_build_performance_handles_unavailable_throughput(after):
    before = (
        "llamacpp:prompt_tokens_total 100\n"
        "llamacpp:prompt_seconds_total 2\n"
    )

    performance = build_performance(before, after, 5.0)

    assert performance["prompt_tokens_per_second"] is None


@pytest.mark.parametrize("limit", ["0", "-1"])
def test_parse_args_rejects_nonpositive_sample_limits(monkeypatch, limit):
    monkeypatch.setattr(sys, "argv", ["runner", "--limit", limit])

    with pytest.raises(SystemExit) as error:
        parse_args()

    assert error.value.code == 2