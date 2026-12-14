# Test NMSE versus KL scatter plots, layer profiles, and correlation heatmaps.
# Run with python -m pytest tests/kv_layer_sensitivity/test_plot_nmse_kl_comparison.py.

import pandas as pd
import pytest

from src.kv_layer_sensitivity import plot_nmse_kl_comparison as plots


@pytest.fixture
def comparison_data():
    return pd.DataFrame([
        {
            "task": task,
            "tensor": tensor,
            "quantization": precision,
            "layer": layer,
            "mean_nmse_percent": 0.1 * (layer + 1),
            "mean_kl": 0.01 * (layer + 1),
            "normalized_nmse_percent": layer - 7.5,
            "normalized_kl_percent": layer - 7.5,
        }
        for task in plots.TASKS
        for tensor in plots.TENSORS
        for precision in plots.PRECISIONS
        for layer in range(16)
    ])


@pytest.fixture
def correlation_data():
    return pd.DataFrame([
        {
            "task": task,
            "tensor": tensor,
            "quantization": precision,
            "spearman_correlation": 0.5,
        }
        for task in plots.TASKS
        for tensor in plots.TENSORS
        for precision in plots.PRECISIONS
    ])


def test_plot_scatter(
    tmp_path, monkeypatch, comparison_data, correlation_data
):
    monkeypatch.setattr(plots, "OUTPUT_DIR", tmp_path)

    plots.plot_scatter(comparison_data, correlation_data)

    output = tmp_path / "nmse_kl_scatter.png"

    assert output.is_file()
    assert output.stat().st_size > 0


def test_plot_layer_profiles(
    tmp_path, monkeypatch, comparison_data
):
    monkeypatch.setattr(plots, "OUTPUT_DIR", tmp_path)

    plots.plot_layer_profiles(comparison_data)

    output = tmp_path / "nmse_kl_layer_profiles.png"

    assert output.is_file()
    assert output.stat().st_size > 0


def test_plot_correlation_heatmap(
    tmp_path, monkeypatch, correlation_data
):
    monkeypatch.setattr(plots, "OUTPUT_DIR", tmp_path)

    correlation_data.loc[0, "spearman_correlation"] = float("nan")

    plots.plot_correlation_heatmap(correlation_data)

    output = tmp_path / "nmse_kl_correlation_heatmap.png"

    assert output.is_file()
    assert output.stat().st_size > 0