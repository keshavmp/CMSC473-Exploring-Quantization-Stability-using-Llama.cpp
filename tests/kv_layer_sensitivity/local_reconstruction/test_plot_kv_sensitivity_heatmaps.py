# Test NMSE normalization, layer validation, and sensitivity heatmap generation.
# Run with python -m pytest tests/kv_layer_sensitivity/local_reconstruction/test_plot_kv_sensitivity_heatmaps.py.

import numpy as np
import pandas as pd
import pytest

from src.kv_layer_sensitivity.local_reconstruction import (
    plot_kv_sensitivity_heatmaps as plots,
)


def test_normalize_columns():
    matrix = np.array([
        [1.0, 2.0],
        [3.0, 6.0],
    ])

    result = plots.normalize_columns(matrix)

    expected = np.array([
        [-50.0, -50.0],
        [50.0, 50.0],
    ])

    np.testing.assert_allclose(result, expected)


def test_get_layer_values_rejects_missing_layers():
    df = pd.DataFrame({
        "tensor": ["K"] * 15,
        "quantization": ["q4_0"] * 15,
        "layer": list(range(15)),
        "mean_nmse_percent": [0.1] * 15,
    })

    with pytest.raises(ValueError, match="Missing layer values"):
        plots.get_layer_values(df, "K", "q4_0")


def test_plot_heatmaps(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "RESULTS_DIR", tmp_path)

    matrix = np.array([
        [1.0, 2.0],
        [3.0, 6.0],
    ])

    plots.plot_heatmap(
        matrix,
        ["Layer 0", "Layer 1"],
        ["K", "V"],
        "Raw sensitivity",
        "Layer",
        "raw.png",
    )

    plots.plot_heatmap(
        plots.normalize_columns(matrix),
        ["Layer 0", "Layer 1"],
        ["K", "V"],
        "Normalized sensitivity",
        "Layer",
        "normalized.png",
        normalized=True,
    )

    for filename in ["raw.png", "normalized.png"]:
        output = tmp_path / filename

        assert output.is_file()
        assert output.stat().st_size > 0