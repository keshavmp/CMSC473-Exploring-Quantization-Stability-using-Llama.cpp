# Check how retrieval scores are grouped by needle position.
# Run with python -m pytest tests/weight_quantization/test_analyze_long_context.py.
import pandas as pd
import pytest

from src.weight_quantization.analyze_long_context import summarize_needle_depth


def test_depth_summary_excludes_short_inputs_and_counts_the_last_position():
    samples = pd.DataFrame({
        "length": [4096, 8192, 16384], "depth": [1.0, 0.8, 1.0],
        "level": ["Q4", "Q4", "Q4"], "score": [1, 0, 1],
    })

    row, = summarize_needle_depth(samples).to_dict("records")

    assert row == {"level": "Q4", "quarter": 3, "mean": 0.5, "count": 2,
                   "se": pytest.approx((0.25 / 2) ** 0.5)}
