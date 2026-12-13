# Check retrieval score extraction, result filtering, and validation
# of the long-context experimental configuration matrix.
# Run with python -m pytest tests/kv_cache/test_report_kv_cache_long_context.py.

import json

import pandas as pd
import pytest

from src.kv_cache.report_kv_cache_long_context import (
    get_quality,
    load_result,
    validate_table,
)


@pytest.mark.parametrize(
    "length, expected",
    [(4096, 0.0), (8192, 0.8), (16384, None), (32768, None)],
)
def test_get_quality_selects_measured_context(length, expected):
    data = {
        "evaluation": {
            "results": {
                "niah_single_1": {
                    "4096,none": 0.0,
                    "8192,none": 0.8,
                    "16384,none": -1,
                }
            }
        }
    }

    assert get_quality(data, length) == expected


@pytest.fixture
def valid_table():
    # Three symmetric cache precisions across three context lengths.
    rows = [
        {
            "run": f"{precision}_{context}",
            "k_type": precision,
            "v_type": precision,
            "context_length": context,
        }
        for precision in ["f16", "q8_0", "q4_0"]
        for context in [4096, 8192, 16384]
    ]

    return pd.DataFrame(rows)


def test_validate_table_accepts_complete_configuration_matrix(valid_table):
    assert validate_table(valid_table) is None


def test_validate_table_rejects_duplicate_configurations(valid_table):
    duplicate = valid_table.iloc[[0]].copy()
    duplicate["run"] = "duplicate_run"

    table = pd.concat([valid_table, duplicate], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate long-context"):
        validate_table(table)


def test_validate_table_rejects_missing_configurations(valid_table):
    table = valid_table.iloc[:-1]

    with pytest.raises(ValueError, match="Missing long-context"):
        validate_table(table)


def test_validate_table_rejects_unexpected_configurations(valid_table):
    unexpected = pd.DataFrame([
        {
            "run": "unsupported_context",
            "k_type": "f16",
            "v_type": "f16",
            "context_length": 32768,
        }
    ])

    table = pd.concat([valid_table, unexpected], ignore_index=True)

    with pytest.raises(ValueError, match="Unexpected long-context"):
        validate_table(table)


@pytest.fixture
def valid_result():
    return {
        "task": "niah_single_1",
        "error": None,
        "server_exit_code": 0,
        "target_input_length": 4096,
        "server_context_capacity": 4608,
        "k_type": "Q8_0",
        "v_type": "Q8_0",
        "sample_limit": 50,
        "backend": "cpu",
        "baseline_server_rss_mb": 100,
        "peak_server_rss_mb": 300,
        "server_rss_increase_mb": 200,
        "evaluation_seconds": 20,
        "elapsed_seconds": 25,
        "evaluation": {
            "results": {
                "niah_single_1": {
                    "4096,none": 0.8,
                }
            }
        },
        "metric_deltas": {
            "llamacpp:prompt_tokens_seconds": 250,
            "llamacpp:predicted_tokens_seconds": 20,
        },
    }


def test_load_result_extracts_valid_experiment_metrics(
    tmp_path, valid_result
):
    path = tmp_path / "valid_run.json"
    path.write_text(json.dumps(valid_result), encoding="utf-8")

    result = load_result(path)

    assert result is not None
    assert result["run"] == "valid_run"
    assert result["k_type"] == "q8_0"
    assert result["v_type"] == "q8_0"
    assert result["cache_config"] == "K=Q8_0 / V=Q8_0"

    # Benchmark input length and allocated server capacity differ.
    assert result["context_length"] == 4096
    assert result["server_context_capacity"] == 4608

    assert result["quality"] == pytest.approx(0.8)
    assert result["sample_limit"] == 50
    assert result["backend"] == "cpu"
    assert result["baseline_server_rss_mb"] == 100
    assert result["peak_server_rss_mb"] == 300
    assert result["server_rss_increase_mb"] == 200
    assert result["evaluation_seconds"] == 20
    assert result["elapsed_seconds"] == 25
    assert result["prompt_tokens_per_second"] == 250
    assert result["generation_tokens_per_second"] == 20


@pytest.mark.parametrize(
    "changes",
    [
        {"task": "arc_easy"},
        {"error": "Evaluation failed"},
        {"server_exit_code": 1},
        {"target_input_length": None},
        {"target_input_length": 2048},
        {"v_type": "f16"},
        {"k_type": "q2_k", "v_type": "q2_k"},
        {"sample_limit": 15},
        {"evaluation": {"results": {}}},
    ],
)
def test_load_result_excludes_invalid_experiments(
    tmp_path, valid_result, changes
):
    valid_result.update(changes)

    path = tmp_path / "invalid_run.json"
    path.write_text(json.dumps(valid_result), encoding="utf-8")

    assert load_result(path) is None


def test_load_result_handles_malformed_json(tmp_path):
    path = tmp_path / "malformed.json"
    path.write_text("invalid JSON", encoding="utf-8")

    assert load_result(path) is None