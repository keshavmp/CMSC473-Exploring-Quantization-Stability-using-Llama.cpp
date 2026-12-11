# Check that each cache run is compared with an F16 run at the same context.
# Run with python -m pytest tests/kv_cache/test_report_k_sweep.py.
import pandas as pd
import pytest

from src.kv_cache.report_k_sweep import add_baseline_comparisons


def test_comparison_uses_only_the_matching_context_baseline():
    rows = pd.DataFrame(
        [("f16", "f16", 4096, 1.0, 100), ("f16", "f16", 8192, 0.8, 300),
         ("q4_0", "f16", 8192, 0.7, 150), ("q4_0", "f16", 16384, 0.6, 200)],
        columns=["k_type", "v_type", "context_length", "quality", "server_rss_increase_mb"],
    )

    compared = add_baseline_comparisons(rows)

    assert compared.loc[2, "accuracy_delta_from_baseline"] == pytest.approx(-0.1)
    assert compared.loc[2, "rss_savings_percent_from_baseline"] == pytest.approx(50)
    assert pd.isna(compared.loc[3, "baseline_quality"])
