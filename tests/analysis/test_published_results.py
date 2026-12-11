# Check that each group uses its own average reconstruction error.
# Run with python -m pytest tests/analysis/test_published_results.py.
import pandas as pd
import pytest

from src.analysis.published_results import column_normalize


def test_normalization_uses_each_precision_mean():
    frame = pd.DataFrame({"precision": ["Q4", "Q4", "Q8", "Q8"], "error": [1, 3, 0.1, 0.3]})

    result = column_normalize(frame, "precision", "error")

    assert result.column_mean_error_pct.tolist() == pytest.approx([2, 2, 0.2, 0.2])
    assert result.deviation_from_column_mean_pct.tolist() == pytest.approx([-50, 50, -50, 50])
    assert list(frame) == ["precision", "error"]
