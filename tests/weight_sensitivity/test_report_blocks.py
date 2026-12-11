# Check that each weight block is compared with the control from its domain.
# Run with python -m pytest tests/weight_sensitivity/test_report_blocks.py.
import pandas as pd
import pytest

from src.weight_sensitivity.report_blocks import load_blocks


def test_block_sensitivity_uses_matching_domain_and_combines_uncertainty(tmp_path):
    path = tmp_path / "blocks.csv"
    pd.DataFrame(
        [("pure-q8", "chat", "all", 0.1, 0.03), ("pure-q8", "math", "all", 0.5, 0.02),
         ("blk01-q4_k", "chat", 1, 0.3, 0.04), ("blk01-q4_k", "math", 1, 0.4, 0.02)],
        columns=["run", "domain", "block", "kl_mean", "kl_uncertainty"],
    ).to_csv(path, index=False)

    rows = load_blocks(path)

    assert rows.sensitivity.tolist() == pytest.approx([0.2, -0.1])
    assert rows.sens_uncertainty.iloc[0] == pytest.approx(0.05)
    assert rows.clear.tolist() == [True, False]
