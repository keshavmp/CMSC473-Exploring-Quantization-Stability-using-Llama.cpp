# Test layer profile extraction, heatmaps, correlation, and ranking overlap plots.
# Run with python -m pytest tests/analysis/test_plot_weight_kv_comparison.py.

import numpy as np
import pandas as pd

from src.analysis import plot_weight_kv_comparison as plots


def test_get_profile_filters_and_sorts_layers():
    df = pd.DataFrame({
        "comparison": ["local_error"] * 4,
        "precision": ["Q4", "Q4", "Q4", "Q8"],
        "tensor": ["K"] * 4,
        "domain": ["aggregate"] * 4,
        "layer": [2, 0, 1, 0],
        "weight_normalized": [30, 10, 20, 99],
    })

    result = plots.get_profile(
        df, "local_error", "Q4", "K",
        "aggregate", "weight_normalized"
    )

    np.testing.assert_array_equal(result, [10, 20, 30])


def test_plot_heatmap_saves_file(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "RESULTS_DIR", tmp_path)

    matrix = np.zeros((16, 2))

    plots.plot_heatmap(
        matrix,
        ["Weight", "K-cache"],
        "Test sensitivity",
        "heatmap.png",
    )

    output = tmp_path / "heatmap.png"

    assert output.is_file()
    assert output.stat().st_size > 0


def test_correlation_and_overlap_plots(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "RESULTS_DIR", tmp_path)

    df = pd.DataFrame({
        "comparison": ["local_error", "kl"],
        "precision": ["Q4", "Q4"],
        "tensor": ["K", "V"],
        "domain": ["aggregate", "chat"],
        "spearman": [0.5, -0.3],
        "top_3_overlap_percent": [66.67, 33.33],
        "top_5_overlap_percent": [60, 40],
        "bottom_3_overlap": [2, 1],
    })

    plots.plot_correlations(df)
    plots.plot_overlap(df)

    for filename in [
        "03_spearman_correlations.png",
        "04_layer_overlap.png",
    ]:
        output = tmp_path / filename

        assert output.is_file()
        assert output.stat().st_size > 0