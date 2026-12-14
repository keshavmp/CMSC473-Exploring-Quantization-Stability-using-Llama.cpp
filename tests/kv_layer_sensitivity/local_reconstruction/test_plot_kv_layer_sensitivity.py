# Test individual-sample NMSE plot generation and missing input files.
# Run with python -m pytest tests/kv_layer_sensitivity/local_reconstruction/test_plot_kv_layer_sensitivity.py.

import sys

import pandas as pd
import pytest

from src.kv_layer_sensitivity.local_reconstruction import (
    plot_kv_layer_sensitivity as plots,
)


def test_main_generates_four_plots(tmp_path, monkeypatch):
    df = pd.DataFrame([
        {
            "tensor": tensor,
            "quantization": precision,
            "layer": layer,
            "normalized_mse_percent": 0.1 * (layer + 1),
        }
        for tensor in ["K", "V"]
        for precision in ["q4_0", "q8_0"]
        for layer in range(16)
    ])

    df.to_csv(
        tmp_path / "layer_reconstruction_errors.csv",
        index=False,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["plot_kv_layer_sensitivity", "--results-dir", str(tmp_path)],
    )

    plots.main()

    for tensor in ["k", "v"]:
        for precision in ["q4_0", "q8_0"]:
            output = (
                tmp_path
                / f"{tensor}_{precision}_layer_nmse.png"
            )

            assert output.is_file()
            assert output.stat().st_size > 0


def test_main_missing_input(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["plot_kv_layer_sensitivity", "--results-dir", str(tmp_path)],
    )

    with pytest.raises(FileNotFoundError):
        plots.main()