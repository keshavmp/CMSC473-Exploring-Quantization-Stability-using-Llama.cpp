import numpy as np
import pandas as pd
import pytest

from src.importance_matrix.sensitivity_comparison import recovery_vs_sensitivity as rec


# --- pooled_recovery --------------------------------------------------------------------------------------

def test_pooled_recovery_sums_errors_before_taking_the_ratio():
    rows = pd.DataFrame(dict(control_error=[100.0, 1.0], weighted_error=[50.0, 1.0]))  # recoveries 50% and 0%
    assert rec.pooled_recovery(rows) == pytest.approx(100 * (1 - 51 / 101))  # not the 25% mean of the two ratios


def test_pooled_recovery_is_zero_when_nothing_changed():
    rows = pd.DataFrame(dict(control_error=[3.0, 4.0], weighted_error=[3.0, 4.0]))
    assert rec.pooled_recovery(rows) == 0.0


def test_pooled_recovery_is_negative_when_the_imatrix_makes_things_worse():
    assert rec.pooled_recovery(pd.DataFrame(dict(control_error=[10.0], weighted_error=[12.5]))) == pytest.approx(-25.0)


def test_pooled_recovery_is_missing_without_a_control_error():
    assert np.isnan(rec.pooled_recovery(pd.DataFrame(dict(control_error=[0.0], weighted_error=[0.0]))))


# --- group_table ------------------------------------------------------------------------------------------

def recovery_rows():
    """Four tensors at one precision; imatrix calibration 'chat' is matched to domain 'chat', and so on.

    Matched rows remove 50, 20, 40 and 10 percent of a control error of 10; unmatched rows remove nothing.
    """
    removed = {(1, "ffn_down"): 0.5, (1, "attn_q"): 0.2, (2, "ffn_down"): 0.4, (2, "attn_q"): 0.1}
    rows = []
    for (layer, tensor_type), fraction in removed.items():
        for variant in ("chat", "math"):
            for domain in ("chat", "math"):
                matched = variant == domain
                rows.append(dict(level=4, variant=variant, domain=domain, layer=layer, tensor_type=tensor_type,
                                 stored_type="Q6_K" if (layer, tensor_type) == (1, "ffn_down") else "Q4_K",
                                 control_error=10.0, weighted_error=10.0 * (1 - fraction) if matched else 10.0))
    return pd.DataFrame(rows)


def groups(scope):
    table = rec.group_table(recovery_rows())
    return table[table["scope"] == scope].set_index("group")


def test_group_table_separates_the_sensitive_tensor_from_its_comparison_groups():
    assert groups("matched calibration")["recovery_pct"].to_dict() == {
        "blk.1.ffn_down": 50.0, "other tensors in block 1": 20.0,
        "ffn_down in other blocks": 40.0, "all other tensors": 10.0}


def test_group_table_all_calibrations_include_the_unmatched_ones():
    assert groups("all calibrations")["recovery_pct"].to_dict() == {
        "blk.1.ffn_down": 25.0, "other tensors in block 1": 10.0,
        "ffn_down in other blocks": 20.0, "all other tensors": 5.0}


def test_group_table_reports_stored_types_and_tensor_counts():
    table = groups("matched calibration")
    assert table.loc["blk.1.ffn_down", "stored_types"] == "Q6_K" and table.loc["all other tensors", "stored_types"] == "Q4_K"
    assert (table["tensors"] == 1).all()


def test_group_table_labels_the_precision():
    assert set(rec.group_table(recovery_rows())["precision"]) == {"Q4"}


# --- correlations -----------------------------------------------------------------------------------------

def tables_for_correlation(recovery_increases_with_kl=True):
    """Six blocks and four tensor types whose recovery and KL sensitivity both grow with their index."""
    rows, block_kl, tensor_kl = [], [], []
    types = ["attn_q", "attn_k", "ffn_gate", "ffn_down"]
    for layer in range(6):
        for index, tensor_type in enumerate(types):
            rank = layer + index
            rows.append(dict(level=4, variant="chat", domain="chat", layer=layer, tensor_type=tensor_type,
                             control_error=10.0, weighted_error=10.0 - (rank if recovery_increases_with_kl else -rank) * 0.1))
    block_kl = pd.DataFrame([dict(level=4, changed=b, domain="chat", sensitivity=float(b)) for b in range(6)])
    tensor_kl = pd.DataFrame([dict(level=4, changed=t, domain="chat", sensitivity=float(i)) for i, t in enumerate(types)])
    return pd.DataFrame(rows), {"block": block_kl, "tensor": tensor_kl}


def test_correlations_are_positive_when_recovery_tracks_sensitivity():
    table, kl = tables_for_correlation()
    result = rec.correlations(table, kl).set_index("comparison")
    assert result.loc["blocks", "rho"] == pytest.approx(1.0) and result.loc["blocks", "n"] == 6
    assert result.loc["tensor types", "rho"] == pytest.approx(1.0) and result.loc["tensor types", "n"] == 4


def test_correlations_are_negative_when_recovery_falls_with_sensitivity():
    table, kl = tables_for_correlation(recovery_increases_with_kl=False)
    assert rec.correlations(table, kl).set_index("comparison").loc["blocks", "rho"] == pytest.approx(-1.0)


def test_correlations_repeat_the_block_comparison_without_block_one():
    table, kl = tables_for_correlation()
    result = rec.correlations(table, kl).set_index("comparison")
    assert result.loc["blocks without block 1", "n"] == 5


def test_correlations_skip_precisions_without_data():
    table, kl = tables_for_correlation()
    assert set(rec.correlations(table, kl)["precision"]) == {"Q4"}  # Q2 and Q6 have no rows


# --- save_plot --------------------------------------------------------------------------------------------

def test_the_recovery_by_block_figure_is_written(tmp_path):
    table, kl = tables_for_correlation()
    path = tmp_path / "recovery_by_block.png"
    rec.save_plot(table, kl["block"], path)
    assert path.stat().st_size > 1000


def test_the_figure_skips_precisions_without_data(tmp_path):
    table, kl = tables_for_correlation()  # only Q4 rows
    path = tmp_path / "recovery_by_block.png"
    rec.save_plot(table, kl["block"], path)  # must not fail for the missing Q2 and Q6 panels
    assert path.exists()