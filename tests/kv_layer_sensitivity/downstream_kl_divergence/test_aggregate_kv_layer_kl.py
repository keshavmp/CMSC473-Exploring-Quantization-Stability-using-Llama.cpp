# Check KL normalization and ranks within a cache configuration.
# Run with python -m pytest tests/kv_layer_sensitivity/downstream_kl_divergence/test_aggregate_kv_layer_kl.py.
import pandas as pd
import pytest

from src.kv_layer_sensitivity.downstream_kl_divergence.aggregate_kv_layer_kl import normalize_results


def test_normalization_uses_group_means_and_leaves_zero_means_undefined():
    frame = pd.DataFrame(
        [("5a", "arc", "k", "q4_0", 1.), ("5a", "arc", "k", "q4_0", 3.),
         ("5b", "arc", "k", "q4_0", 0.)],
        columns=["phase", "task", "tensor", "quantization", "mean_kl"],
    )

    normalized = normalize_results(frame)

    assert normalized.normalized_kl_percent.iloc[:2].tolist() == pytest.approx([-50, 50])
    assert pd.isna(normalized.normalized_kl_percent.iloc[2])
    assert normalized.sensitivity_rank.tolist() == [2, 1, 1]
