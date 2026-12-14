# Test raw and normalized KL profiles and workload and phase-level heatmaps.
# Run with python -m pytest tests/kv_layer_sensitivity/downstream_kl_divergence/test_plot_kv_layer_kl.py.

import pandas as pd
import pytest

from src.kv_layer_sensitivity.downstream_kl_divergence import (
    plot_kv_layer_kl as plots,
)


@pytest.fixture
def kl_data():
    return pd.DataFrame([
        {
            "phase": phase,
            "task": task,
            "tensor": tensor,
            "quantization": precision,
            "layer": layer,
            "mean_kl": 0.01 * (layer + 1),
            "normalized_kl_percent": layer - 7.5,
        }
        for phase, task in [
            ("phase5a", "arc_easy"),
            ("phase5b", "chat"),
        ]
        for tensor, precision in plots.CONFIGURATIONS
        for layer in range(16)
    ])


def test_plot_layer_profiles(tmp_path, monkeypatch, kl_data):
    monkeypatch.setattr(plots, "OUTPUT_DIR", tmp_path)

    plots.plot_layer_profiles(
        kl_data, "phase5a", normalized=False
    )

    plots.plot_layer_profiles(
        kl_data, "phase5a", normalized=True
    )

    for tensor, precision in plots.CONFIGURATIONS:
        for mode in ["raw", "normalized"]:
            output = (
                tmp_path
                / f"phase5a_{tensor}_{precision}_{mode}.png"
            )

            assert output.is_file()
            assert output.stat().st_size > 0


def test_plot_normalized_heatmaps(
    tmp_path, monkeypatch, kl_data
):
    monkeypatch.setattr(plots, "OUTPUT_DIR", tmp_path)

    plots.plot_normalized_heatmaps(kl_data)

    for phase, task in [
        ("phase5a", "arc_easy"),
        ("phase5b", "chat"),
    ]:
        output = (
            tmp_path
            / f"{phase}_{task}_normalized_heatmap.png"
        )

        assert output.is_file()
        assert output.stat().st_size > 0


def test_plot_average_heatmaps(
    tmp_path, monkeypatch, kl_data
):
    monkeypatch.setattr(plots, "OUTPUT_DIR", tmp_path)

    plots.plot_average_heatmaps(kl_data)

    for phase in ["phase5a", "phase5b"]:
        output = (
            tmp_path
            / f"{phase}_average_normalized_heatmap.png"
        )

        assert output.is_file()
        assert output.stat().st_size > 0