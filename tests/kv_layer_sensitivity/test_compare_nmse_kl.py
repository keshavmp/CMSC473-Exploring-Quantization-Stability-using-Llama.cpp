# Check how reconstruction error ranks are compared with KL ranks.
# Run with python -m pytest tests/kv_layer_sensitivity/test_compare_nmse_kl.py.
import pandas as pd
import pytest

from src.kv_layer_sensitivity.compare_nmse_kl import calculate_rankings


def test_rankings_use_average_ties_and_independent_groups():
    frame = pd.DataFrame(
        [("arc", "k", "q4_0", 1., 3.), ("arc", "k", "q4_0", 1., 2.),
         ("arc", "v", "q4_0", 5., 9.)],
        columns=["task", "tensor", "quantization", "mean_nmse_percent", "mean_kl"],
    )

    ranks = calculate_rankings(frame)

    assert ranks.nmse_rank.tolist() == pytest.approx([1.5, 1.5, 1])
    assert ranks.kl_rank.tolist() == pytest.approx([1, 2, 1])
    assert ranks.rank_difference.tolist() == pytest.approx([0.5, -0.5, 0])
