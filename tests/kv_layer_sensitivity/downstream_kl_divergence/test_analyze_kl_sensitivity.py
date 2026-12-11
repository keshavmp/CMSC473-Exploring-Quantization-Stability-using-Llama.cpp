# Check rank agreement and top-layer overlap for downstream KL profiles.
# Run with python -m pytest tests/kv_layer_sensitivity/downstream_kl_divergence/test_analyze_kl_sensitivity.py.
import pandas as pd
import pytest

from src.kv_layer_sensitivity.downstream_kl_divergence.analyze_kl_sensitivity import compare_profiles


def test_reversed_profiles_report_the_shared_middle_layers():
    result = compare_profiles(pd.Series([1, 2, 3, 4]), pd.Series([4, 3, 2, 1]))

    assert result["spearman"] == pytest.approx(-1)
    assert result["top_k_overlap"] == 2
    assert result["shared_layers"] == "1,2"
