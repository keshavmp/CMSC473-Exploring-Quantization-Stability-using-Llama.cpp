# Test workload plot labels, quality plotting, and missing performance metrics.
# Run with python -m pytest tests/kv_cache/test_plot_kv_workloads.py.

import pandas as pd

from src.kv_cache import plot_kv_workloads as plots


def test_plot_context():
    table = pd.DataFrame({
        "backend": ["metal", "metal"],
        "sample_limit": [100, 100],
    })

    assert plots.plot_context(table) == "METAL | 100 samples"

    table.loc[1, "backend"] = "cpu"
    table.loc[1, "sample_limit"] = 50

    assert plots.plot_context(table) == (
        "Mixed backends | Mixed sample counts"
    )


def test_save_task_quality_plot(tmp_path):
    table = pd.DataFrame({
        "run": ["f16_f16", "q4_0_f16"],
        "backend": ["metal", "metal"],
        "sample_limit": [100, 100],
        "arc_easy_quality": [0.52, 0.0],
    })

    output = tmp_path / "quality.png"

    plots.save_task_quality_plot(
        table,
        "arc_easy",
        output,
    )

    assert output.is_file()
    assert output.stat().st_size > 0


def test_save_metric_plot_skips_missing_values(tmp_path):
    table = pd.DataFrame({
        "run": ["f16_f16", "q4_0_f16"],
        "prompt_tokens_per_second": [
            float("nan"),
            float("nan"),
        ],
    })

    output = tmp_path / "throughput.png"

    plots.save_metric_plot(
        table,
        "prompt_tokens_per_second",
        "Tokens/second",
        "Prompt throughput",
        output,
    )

    assert not output.exists()