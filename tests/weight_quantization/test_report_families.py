# Check family summary tables and average KL calculations.
# Run with python -m pytest tests/weight_quantization/test_report_families.py.

import json

import pandas as pd
import pytest

from src.weight_quantization import report_families as report


def test_family_rows_maps_levels_and_averages_kl():
    table = pd.DataFrame({
        "size_mib": [100.0, 30.0, 999.0],
        "gsm8k": [20.0, 10.0, 5.0],
        "ifeval": [40.0, 30.0, 1.0],
        "hellaswag": [45.0, 40.0, 1.0],
        "kl_chat_mean": [0.0, 0.2, 9.0],
        "kl_math_mean": [0.0, 0.4, 9.0],
        "kl_chat_p95": [0.0, 5.0, 9.0],
    }, index=["BF16-pure-sweep", "pure-q4-sweep", "BF16-pure-sweep-limit3"])
    rows = report.family_rows("qwen", table)
    assert rows["level"].tolist() == ["BF16", "Q4"]
    assert rows.loc[1, "kl_mean"] == pytest.approx(0.3)
    assert rows.loc[1, "gsm8k"] == 10.0


def test_report_family_writes_standard_outputs(tmp_path):
    run = tmp_path / "BF16-pure-sweep"
    run.mkdir()
    (run / "metrics.json").write_text(json.dumps({"gsm8k": {"exact_match,flexible-extract": 0.2}}))
    table = report.report_family(tmp_path)
    assert table.loc["BF16-pure-sweep", "gsm8k"] == 20.0
    for name in ("summary.csv", "stability.csv"):
        assert (tmp_path / name).is_file()
    assert report.report_family(tmp_path / "empty") is None
