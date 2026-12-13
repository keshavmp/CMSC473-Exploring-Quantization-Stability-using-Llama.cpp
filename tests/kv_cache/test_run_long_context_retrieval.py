# Check metric parsing, server configuration, evaluation summaries,
# and argument validation for long-context retrieval experiments.
# Run with python -m pytest tests/kv_cache/test_run_long_context_retrieval.py.

import sys

import pytest

from src.kv_cache.run_long_context_retrieval import (
    calculate_metric_deltas,
    parse_metrics,
    build_server_command,
    summarize_evaluation,
    parse_args,
)


def test_metric_deltas_include_only_shared_nonreset_counters():
    before = "tokens 4\nreset 3\nremoved 1\nunchanged 2\n"
    after = (
        "# HELP tokens\n"
        "tokens 10\n"
        "reset 0\n"
        "new 8\n"
        "unchanged 2\n"
        "bad invalid\n"
    )

    assert calculate_metric_deltas(before, after) == {
        "tokens": 6.0,
        "unchanged": 0.0,
    }


def test_parse_metrics_ignores_invalid_lines():
    metrics = (
        "# HELP tokens Total tokens\n"
        "# TYPE tokens counter\n"
        "tokens 100\n"
        "seconds 2.5\n"
        "zero 0\n"
        "invalid abc\n"
        "missing_value\n"
        "\n"
    )

    assert parse_metrics(metrics) == {
        "tokens": 100.0,
        "seconds": 2.5,
        "zero": 0.0,
    }


@pytest.mark.parametrize("metrics", [None, ""])
def test_parse_metrics_handles_missing_snapshots(metrics):
    assert parse_metrics(metrics) == {}


def test_server_command_preserves_context_and_cache_configuration():
    command = build_server_command(
        "llama-server",
        "model.gguf",
        port=8081,
        context_size=8704,
        gpu_layers=99,
        k_type="q4_0",
        v_type="f16",
    )

    assert command[0] == "llama-server"
    assert command[command.index("-m") + 1] == "model.gguf"
    assert command[command.index("--port") + 1] == "8081"
    assert command[command.index("--ctx-size") + 1] == "8704"
    assert command[command.index("--n-gpu-layers") + 1] == "99"
    assert command[command.index("--cache-type-k") + 1] == "q4_0"
    assert command[command.index("--cache-type-v") + 1] == "f16"
    assert "--metrics" in command

    # One server slot prevents splitting the available context capacity.
    assert command[command.index("--parallel") + 1] == "1"


def test_summarize_evaluation_separates_samples_without_mutating_results():
    evaluation = {
        "results": {
            "niah_single_1": {"8192,none": 0.8},
        },
        "samples": {
            "niah_single_1": [{"doc_id": 0}, {"doc_id": 1}],
        },
    }

    summary, samples = summarize_evaluation(
        "tokens 100",
        "tokens 300",
        evaluation,
    )

    assert summary["metrics_before"] == {"tokens": 100.0}
    assert summary["metrics_after"] == {"tokens": 300.0}
    assert summary["metric_deltas"] == {"tokens": 200.0}
    assert summary["evaluation"]["results"] == evaluation["results"]

    # Sample records are saved separately from summary statistics.
    assert "samples" not in summary["evaluation"]
    assert samples == evaluation["samples"]

    # The original evaluation dictionary must remain unchanged.
    assert "samples" in evaluation


def test_summarize_evaluation_handles_missing_results():
    summary, samples = summarize_evaluation(None, None, None)

    assert summary["metrics_before"] == {}
    assert summary["metrics_after"] == {}
    assert summary["metric_deltas"] == {}
    assert summary["evaluation"] is None
    assert samples is None


@pytest.mark.parametrize(
    "arguments",
    [
        ["--limit", "0"],
        ["--limit", "-1"],
        ["--gpu-layers", "-1"],
        ["--context", "2048"],
        ["--k-type", "invalid"],
    ],
)
def test_parse_args_rejects_invalid_configuration(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["runner", *arguments])

    with pytest.raises(SystemExit) as error:
        parse_args()

    assert error.value.code == 2