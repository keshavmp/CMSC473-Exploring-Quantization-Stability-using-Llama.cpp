# Test context formatting, baseline-relative plotting, and missing metric handling.
# Run with python -m pytest tests/kv_cache/test_plot_k_sweep.py.

import pandas as pd

from src.kv_cache import plot_k_sweep as plots


def test_plot_context_sorts_unique_contexts():
    table = pd.DataFrame({
        "context_length": [8192, 4096, 8192, 16384],
    })

    assert plots.plot_context(table) == (
        "contexts: 4,096, 8,192, 16,384"
    )


def test_save_metric_plot(tmp_path):
    table = pd.DataFrame({
        "k_type": ["f16", "q4_0", "q4_0"],
        "v_type": ["f16", "f16", "f16"],
        "context_length": [4096, 4096, 8192],
        "accuracy_delta_from_baseline": [0.0, -0.02, -0.04],
    })

    output = tmp_path / "accuracy_delta.png"

    plots.save_metric_plot(
        table,
        "accuracy_delta_from_baseline",
        "Accuracy difference",
        "Accuracy vs. baseline",
        output,
        zero_line=True,
    )

    assert output.is_file()
    assert output.stat().st_size > 0


def test_save_metric_plot_skips_missing_values(tmp_path):
    table = pd.DataFrame({
        "quality": [float("nan"), float("nan")],
    })

    output = tmp_path / "quality.png"

    plots.save_metric_plot(
        table,
        "quality",
        "Accuracy",
        "Retrieval accuracy",
        output,
    )

    assert not output.exists()