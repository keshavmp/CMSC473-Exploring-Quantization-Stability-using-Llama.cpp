# Check sample filtering and undefined correlations in the calibration report.
# Run with python -m pytest tests/importance_matrix/chat_evaluation/test_correlations.py.
import pandas as pd
import pytest

from src.importance_matrix.chat_evaluation.correlations import correlations


def test_correlations_exclude_infinite_pairs_and_handle_constant_features():
    frame = pd.DataFrame({
        "domain": ["chat"] * 4,
        "energy": [1, 2, 3, float("inf")],
        "constant": [5] * 4,
        "error": [3, 2, 1, 100],
    })
    result = correlations(frame, ["energy", "constant"], ["error"], ["domain"], "test")
    result = result.set_index("feature")

    assert result.loc["energy", "n"] == 3
    assert result.loc["energy", "spearman_rho"] == pytest.approx(-1)
    assert pd.isna(result.loc["constant", "pearson_r"])
