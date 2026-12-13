import numpy as np
import pandas as pd
import pytest

from src.weight_sensitivity import report_blocks as report

DOMAINS = ["chat", "math", "code"]


def sensitivity_table(pairs, items, value):
    """A load_sweep-style table: one row per (pair, item, domain) with sensitivity = value(pair, item, domain)."""
    rows = [dict(pair=pair, changed=item, domain=domain, sensitivity=value(pair, item, domain), clear=True)
            for pair in pairs for item in items for domain in DOMAINS]
    table = pd.DataFrame(rows)
    table["normalized"] = report.normalize_rows(table)
    return table


# --- normalize_rows ---------------------------------------------------------------------------------------

def test_normalized_rows_have_mean_one():
    table = sensitivity_table(["a->b"], range(4), lambda p, i, d: float(i + 1))
    assert table.groupby(["pair", "domain"])["normalized"].mean().tolist() == pytest.approx([1.0] * 3)


def test_normalize_counts_negative_values_as_zero():
    table = pd.DataFrame(dict(pair="a->b", domain="chat", sensitivity=[-5.0, 1.0, 3.0]))
    assert report.normalize_rows(table).tolist() == pytest.approx([0.0, 0.75, 2.25])  # clipped values 0, 1, 3 have mean 4/3


def test_normalize_keeps_combinations_independent():
    table = sensitivity_table(["a->b", "c->d"], range(2), lambda p, i, d: (1 if p == "a->b" else 1000) * (i + 1))
    rows = table[table["domain"] == "chat"].groupby("pair")["normalized"].apply(list)
    assert rows["a->b"] == pytest.approx(rows["c->d"])  # a 1000x larger scale gives the same normalized row


# --- load_sweep -------------------------------------------------------------------------------------------

def write_sweep(tmp_path, rows):
    path = tmp_path / "block_sensitivity.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def sweep_row(**overrides):
    values = dict(run="r", background="q8_0", target="q4_k", sweep="block", changed=3, domain="chat",
                  kl_mean=0.0105, kl_uncertainty=0.0003, tokens=1020)
    values.update(overrides)
    return values


CONTROLS = pd.DataFrame([dict(background="q8_0", domain="chat", kl_mean=0.0005, kl_uncertainty=0.0004)])


def test_sensitivity_is_the_kl_added_over_the_control(tmp_path):
    table = report.load_sweep(write_sweep(tmp_path, [sweep_row()]), CONTROLS, "block")
    assert table["sensitivity"].iloc[0] == pytest.approx(0.0100)


def test_uncertainties_combine_in_quadrature(tmp_path):
    table = report.load_sweep(write_sweep(tmp_path, [sweep_row()]), CONTROLS, "block")
    assert table["sens_uncertainty"].iloc[0] == pytest.approx(0.0005)  # sqrt(0.0003^2 + 0.0004^2)


def test_clear_means_more_than_two_uncertainties_above_the_control(tmp_path):
    rows = [sweep_row(changed=1, kl_mean=0.0105), sweep_row(changed=2, kl_mean=0.0014)]  # 20 vs 1.8 uncertainties
    table = report.load_sweep(write_sweep(tmp_path, rows), CONTROLS, "block")
    assert table.sort_values("changed")["clear"].tolist() == [False, True][::-1]


def test_block_numbers_become_integers_and_tensor_names_stay_text(tmp_path):
    blocks = report.load_sweep(write_sweep(tmp_path, [sweep_row(changed=3)]), CONTROLS, "block")
    tensors = report.load_sweep(write_sweep(tmp_path, [sweep_row(changed="attn_q", sweep="tensor")]), CONTROLS, "tensor")
    assert blocks["changed"].iloc[0] == 3 and tensors["changed"].iloc[0] == "attn_q"


def test_a_missing_control_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no pure control for bf16"):
        report.load_sweep(write_sweep(tmp_path, [sweep_row(background="bf16")]), CONTROLS, "block")


# --- ordering and ranking ---------------------------------------------------------------------------------

def test_pairs_run_from_the_highest_background_to_the_lowest():
    table = pd.DataFrame(dict(pair=["q3_k->q2_k", "q8_0->q6_k", "bf16->q4_k", "bf16->q2_k", "q6_k->q4_k", "q8_0->q2_k"]))
    assert report.ordered_pairs(table) == ["bf16->q2_k", "bf16->q4_k", "q8_0->q2_k", "q8_0->q6_k", "q6_k->q4_k", "q3_k->q2_k"]


def test_unknown_pairs_sort_last():
    table = pd.DataFrame(dict(pair=["zz->q2_k", "bf16->q2_k"]))
    assert report.ordered_pairs(table) == ["bf16->q2_k", "zz->q2_k"]


def test_ranking_orders_items_from_most_to_least_sensitive():
    table = sensitivity_table(["a->b"], [0, 1, 2], lambda p, i, d: [0.1, 0.5, 0.3][i])
    ranking = report.build_ranking(table, "a->b")
    assert ranking.index.tolist() == [1, 2, 0]
    assert ranking["mean"].tolist() == pytest.approx([0.5, 0.3, 0.1])
    assert list(ranking.columns) == sorted(DOMAINS) + ["mean"]


def test_domain_correlation_needs_enough_items():
    few = sensitivity_table(["a->b"], range(report.MIN_ITEMS - 1), lambda p, i, d: i)
    assert report.build_correlation(report.build_ranking(few, "a->b")).empty


def test_domains_with_the_same_ranking_correlate_perfectly():
    table = sensitivity_table(["a->b"], range(report.MIN_ITEMS), lambda p, i, d: (i + 1) * (2 if d == "math" else 1))
    correlation = report.build_correlation(report.build_ranking(table, "a->b"))
    assert np.allclose(correlation.to_numpy(), 1.0)


def test_domains_with_opposite_rankings_anticorrelate():
    table = sensitivity_table(["a->b"], range(report.MIN_ITEMS), lambda p, i, d: i if d == "chat" else -i)
    correlation = report.build_correlation(report.build_ranking(table, "a->b"))
    assert correlation.loc["chat", "math"] == pytest.approx(-1.0)


def test_spread_is_the_most_to_least_sensitive_ratio():
    assert report.spread(pd.DataFrame(dict(mean=[0.6, 0.3, 0.2]))) == pytest.approx(3.0)


def test_spread_is_undefined_when_the_least_sensitive_item_is_not_above_zero():
    assert report.spread(pd.DataFrame(dict(mean=[0.6, 0.0]))) is None
    assert report.spread(pd.DataFrame(dict(mean=[0.6, -0.1]))) is None


# --- heatmap table ----------------------------------------------------------------------------------------

def test_heatmap_has_a_row_per_pair_plus_the_mean_row():
    table = sensitivity_table(["q8_0->q4_k", "bf16->q2_k"], [2, 0, 1], lambda p, i, d: i + 1)
    cells, clear, peak = report.build_heatmap(table, "block")
    assert cells.index.tolist() == ["bf16->q2_k", "q8_0->q4_k", report.MEAN_ROW]
    assert cells.columns.tolist() == [0, 1, 2]
    assert clear.shape == (2, 3) and peak.index.tolist() == ["bf16->q2_k", "q8_0->q4_k"]


def test_heatmap_mean_row_averages_the_pairs():
    table = sensitivity_table(["bf16->q2_k", "q8_0->q4_k"], range(3), lambda p, i, d: i + 1)
    cells, _, _ = report.build_heatmap(table, "block")
    assert cells.loc[report.MEAN_ROW].tolist() == pytest.approx(cells.iloc[:-1].mean().tolist())


def test_heatmap_tensor_columns_follow_the_attention_then_ffn_order():
    items = ["ffn_down", "attn_k", "ffn_up", "attn_q"]
    table = sensitivity_table(["bf16->q2_k"], items, lambda p, i, d: 1.0)
    cells, _, _ = report.build_heatmap(table, "tensor")
    assert cells.columns.tolist() == ["attn_q", "attn_k", "ffn_up", "ffn_down"]


def test_heatmap_peak_is_the_largest_raw_sensitivity_in_nats():
    table = sensitivity_table(["bf16->q2_k"], range(3), lambda p, i, d: [0.1, 0.9, 0.2][i])
    _, _, peak = report.build_heatmap(table, "block")
    assert peak["bf16->q2_k"] == pytest.approx(0.9)


def test_heatmap_marks_items_clear_only_when_most_domains_are_clear():
    table = sensitivity_table(["bf16->q2_k"], [0, 1], lambda p, i, d: 1.0)
    table.loc[(table["changed"] == 0) & (table["domain"] != "chat"), "clear"] = False  # 1 of 3 domains clear
    _, clear, _ = report.build_heatmap(table, "block")
    assert clear.loc["bf16->q2_k"].tolist() == [False, True]


def test_rankings_that_agree_have_correlation_one():
    table = sensitivity_table(["bf16->q2_k", "q8_0->q4_k"], range(6), lambda p, i, d: (i + 1) * (10 if p.startswith("q8") else 1))
    cells, _, _ = report.build_heatmap(table, "block")
    assert report.row_agreement(cells) == pytest.approx((1.0, 1.0))


def test_opposite_rankings_have_negative_agreement():
    table = sensitivity_table(["bf16->q2_k", "q8_0->q4_k"], range(6), lambda p, i, d: i + 1 if p.startswith("bf16") else 6 - i)
    cells, _, _ = report.build_heatmap(table, "block")
    assert report.row_agreement(cells)[1] == pytest.approx(-1.0)


def test_row_agreement_is_undefined_with_too_few_items_or_pairs():
    few = sensitivity_table(["bf16->q2_k", "q8_0->q4_k"], range(report.MIN_ITEMS - 1), lambda p, i, d: i + 1)
    assert report.row_agreement(report.build_heatmap(few, "block")[0]) is None
    single = sensitivity_table(["bf16->q2_k"], range(6), lambda p, i, d: i + 1)
    assert report.row_agreement(report.build_heatmap(single, "block")[0]) is None


def test_the_heatmap_figure_is_written(tmp_path):
    table = sensitivity_table(["bf16->q2_k", "q8_0->q4_k"], range(6), lambda p, i, d: i + 1)
    cells, clear, peak = report.build_heatmap(table, "block")
    path = tmp_path / "heatmap.png"
    report.save_heatmap(cells, clear, peak, path, "block")
    assert path.stat().st_size > 1000