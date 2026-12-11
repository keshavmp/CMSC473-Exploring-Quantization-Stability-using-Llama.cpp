# Check layer alignment and profile normalization for weight and cache comparisons.
# Run with python -m pytest tests/analysis/test_weight_kv_comparison.py.
import pandas as pd
import pytest

from src.analysis.weight_kv_comparison import get_layer_values, normalize


def test_layer_profile_rejects_missing_measurements():
    frame = pd.DataFrame({"layer": range(1, 16), "error": range(1, 16)})
    with pytest.raises(ValueError, match="Missing layer"):
        get_layer_values(frame, "layer", "error")


def test_normalize_centers_profile_on_its_mean():
    assert normalize(pd.Series([1, 3])).tolist() == pytest.approx([-50, 50])
    with pytest.raises(ValueError, match="zero-mean"):
        normalize(pd.Series([0, 0]))
