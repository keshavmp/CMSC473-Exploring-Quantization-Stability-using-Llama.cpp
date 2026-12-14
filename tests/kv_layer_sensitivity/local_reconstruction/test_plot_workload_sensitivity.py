# Test workload sensitivity plotting, layer validation, and missing input files.
# Run with python -m pytest tests/kv_layer_sensitivity/local_reconstruction/test_plot_workload_sensitivity.py.

import pandas as pd
import pytest

from src.kv_layer_sensitivity.local_reconstruction import (
    plot_workload_sensitivity as plots,
)


@pytest.fixture
def workload_data():
    return pd.DataFrame([
        {
            "workload": task,
            "tensor": "K",
            "quantization": "q4_0",
            "layer": layer,
            "mean_nmse_percent": 0.1 * (layer + 1),
        }
        for task in plots.TASKS
        for layer in range(16)
    ])


def test_plot_layer_sensitivity(
    tmp_path, monkeypatch, workload_data
):
    monkeypatch.setattr(plots, "RESULTS_DIR", tmp_path)

    plots.plot_layer_sensitivity(
        workload_data, "K", "q4_0"
    )

    output = tmp_path / "k_q4_0_workload_nmse.png"

    assert output.is_file()
    assert output.stat().st_size > 0


def test_plot_layer_sensitivity_rejects_missing_layer(
    tmp_path, monkeypatch, workload_data
):
    monkeypatch.setattr(plots, "RESULTS_DIR", tmp_path)

    incomplete = workload_data.iloc[1:]

    try:
        with pytest.raises(ValueError, match="Expected 16 layers"):
            plots.plot_layer_sensitivity(
                incomplete, "K", "q4_0"
            )

        assert not (tmp_path / "k_q4_0_workload_nmse.png").exists()
    finally:
        plots.plt.close("all")


def test_main_missing_input(tmp_path, monkeypatch):
    monkeypatch.setattr(
        plots,
        "INPUT_CSV",
        tmp_path / "workload_summary.csv",
    )

    with pytest.raises(FileNotFoundError):
        plots.main()