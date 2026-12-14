# Test retrieval accuracy plots, accuracy-memory plots, and missing measurements.
# Run with python -m pytest tests/kv_cache/test_plot_long_context.py.

import pandas as pd

from src.kv_cache import plot_long_context as plots


def test_save_metric_plot(tmp_path):
    table = pd.DataFrame({
        "cache_config": [
            "f16/f16",
            "q4_0/q4_0",
            "q4_0/q4_0",
        ],
        "context_length": [4096, 4096, 8192],
        "quality": [1.0, 0.98, 0.96],
    })

    output = tmp_path / "quality.png"

    plots.save_metric_plot(
        table,
        "quality",
        "Retrieval accuracy",
        "Accuracy vs. context length",
        output,
        quality_axis=True,
    )

    assert output.is_file()
    assert output.stat().st_size > 0


def test_save_quality_memory_plot(tmp_path):
    table = pd.DataFrame({
        "cache_config": ["f16/f16", "q4_0/q4_0"],
        "context_length": [4096, 4096],
        "quality": [1.0, 0.98],
        "server_rss_increase_mb": [2000.0, 800.0],
    })

    output = tmp_path / "quality_memory.png"

    plots.save_quality_memory_plot(table, output)

    assert output.is_file()
    assert output.stat().st_size > 0


def test_quality_memory_plot_skips_missing_pairs(tmp_path):
    table = pd.DataFrame({
        "quality": [1.0, float("nan")],
        "server_rss_increase_mb": [float("nan"), 800.0],
    })

    output = tmp_path / "quality_memory.png"

    plots.save_quality_memory_plot(table, output)

    assert not output.exists()