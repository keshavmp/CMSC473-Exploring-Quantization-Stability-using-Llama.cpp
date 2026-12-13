import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.importance_matrix.sensitivity_comparison import compare_imatrix as imx


def options(**overrides):
    """The parsed command line load_errors expects; columns are named explicitly so nothing is guessed."""
    values = dict(only=None, tensor_col="tensor", model_col="precision", domain_col="domain",
                  value_col="weighted_error", layer_col=None, type_col=None, stored_col=None,
                  nominal_only=False, divide_col=None)
    values.update(overrides)
    return SimpleNamespace(**values)


def error_row(block=1, tensor_type="ffn_down", precision="Q4", domain="chat", value=2.0, **extra):
    return dict(tensor=f"blk.{block}.{tensor_type}.weight", precision=precision, domain=domain,
                weighted_error=value, **extra)


def write_errors(tmp_path, rows):
    path = tmp_path / "errors.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# --- find_column ------------------------------------------------------------------------------------------

def test_find_column_picks_the_only_match():
    table = pd.DataFrame(columns=["tensor_name", "precision", "calibration_domain", "weighted_error"])
    assert imx.find_column(table, "tensor", None) == "tensor_name"
    assert imx.find_column(table, "value", None) == "weighted_error"


def test_find_column_refuses_to_guess_between_candidates():
    table = pd.DataFrame(columns=["model", "precision"])
    with pytest.raises(SystemExit, match="could not pick the model column"):
        imx.find_column(table, "model", None)


def test_find_column_uses_the_name_it_is_given():
    assert imx.find_column(pd.DataFrame(columns=["model", "precision"]), "model", "precision") == "precision"


def test_find_column_rejects_an_unknown_name():
    with pytest.raises(SystemExit, match="no column 'nope'"):
        imx.find_column(pd.DataFrame(columns=["a"]), "model", "nope")


# --- load_errors ------------------------------------------------------------------------------------------

def test_load_errors_reads_block_type_precision_domain_and_error(tmp_path):
    table = imx.load_errors(write_errors(tmp_path, [error_row(block=1, tensor_type="ffn_down", precision="Q4", domain="chat")]), options())
    row = table.iloc[0]
    assert (row["block"], row["type"], row["level"], row["domain"], row["error"]) == (1, "ffn_down", 4, "chat", 2.0)


def test_load_errors_keeps_only_the_precisions_both_analyses_share(tmp_path):
    rows = [error_row(precision="Q4"), error_row(precision="Q8"), error_row(precision="Q3_K_M")]
    assert imx.load_errors(write_errors(tmp_path, rows), options())["level"].tolist() == [4]


def test_load_errors_drops_rows_without_a_known_domain(tmp_path):
    rows = [error_row(domain="chat"), error_row(domain="wikipedia")]
    assert imx.load_errors(write_errors(tmp_path, rows), options())["domain"].tolist() == ["chat"]


def test_load_errors_averages_repeated_rows(tmp_path):
    rows = [error_row(value=1.0, variant="chat"), error_row(value=3.0, variant="math")]  # one row per calibration
    assert imx.load_errors(write_errors(tmp_path, rows), options())["error"].tolist() == [2.0]


def test_load_errors_accepts_separate_layer_and_type_columns(tmp_path):
    rows = [dict(layer=1, tensor_type="ffn_down", precision="Q6", domain="math", weighted_error=5.0)]
    table = imx.load_errors(write_errors(tmp_path, rows), options(tensor_col=None, layer_col="layer", type_col="tensor_type"))
    assert (table["block"].iloc[0], table["type"].iloc[0], table["level"].iloc[0]) == (1, "ffn_down", 6)


def test_load_errors_filters_by_model_name(tmp_path):
    rows = [error_row(value=1.0, model="Llama"), error_row(value=9.0, model="Qwen")]
    table = imx.load_errors(write_errors(tmp_path, rows), options(only=["model=Llama"]))
    assert table["error"].tolist() == [1.0]


def test_load_errors_rejects_a_filter_on_an_unknown_column(tmp_path):
    with pytest.raises(SystemExit, match="--only: no column 'nope'"):
        imx.load_errors(write_errors(tmp_path, [error_row()]), options(only=["nope=x"]))


def test_load_errors_can_drop_tensors_stored_at_another_type(tmp_path):
    rows = [error_row(block=1, tensor_type="ffn_down", stored_type="Q6_K"),  # Q4 recipe keeping Q6_K here
            error_row(block=2, tensor_type="ffn_down", stored_type="Q4_K")]
    kept = imx.load_errors(write_errors(tmp_path, rows), options(stored_col="stored_type", nominal_only=True))
    assert kept["block"].tolist() == [2]
    both = imx.load_errors(write_errors(tmp_path, rows), options(stored_col="stored_type"))
    assert both["block"].tolist() == [1, 2]


def test_load_errors_can_divide_by_the_reference_energy(tmp_path):
    table = imx.load_errors(write_errors(tmp_path, [error_row(value=6.0, reference_energy=3.0)]), options(divide_col="reference_energy"))
    assert table["error"].tolist() == [2.0]


def test_load_errors_explains_an_unusable_table(tmp_path):
    with pytest.raises(SystemExit, match="no usable rows"):
        imx.load_errors(write_errors(tmp_path, [dict(tensor="output.weight", precision="Q4", domain="chat", weighted_error=1.0)]), options())


# --- spearman ---------------------------------------------------------------------------------------------

def test_spearman_is_one_for_the_same_ranking_and_minus_one_for_the_opposite():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    assert imx.spearman(x, x * 10)[0] == pytest.approx(1.0)
    assert imx.spearman(x, -x)[0] == pytest.approx(-1.0)


def test_spearman_depends_on_ranks_not_values():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert imx.spearman(x, pd.Series([1.0, 10.0, 100.0, 1000.0, 1e9]))[0] == pytest.approx(1.0)


def test_spearman_p_value_is_small_for_a_perfect_match_and_large_for_noise():
    x = pd.Series(np.arange(8.0))
    assert imx.spearman(x, x)[1] < 0.01
    scrambled = pd.Series([3.0, 0.0, 6.0, 1.0, 7.0, 2.0, 5.0, 4.0])
    assert imx.spearman(x, scrambled)[1] > 0.3


# --- compare ----------------------------------------------------------------------------------------------

def paired_tables(n_blocks=6, level=4, predicted_order=lambda b: b):
    """Imatrix errors and KL sensitivities for blocks 0..n-1, in all three domains."""
    rows = [(b, d) for b in range(n_blocks) for d in imx.DOMAINS]
    predicted = pd.DataFrame([dict(block=b, level=level, domain=d, error=float(predicted_order(b))) for b, d in rows])
    measured = pd.DataFrame([dict(changed=b, level=level, domain=d, sensitivity=float(b)) for b, d in rows])
    return predicted, measured


def test_compare_gives_one_row_per_domain_plus_the_domain_average():
    predicted, measured = paired_tables()
    rows = imx.compare("blocks", predicted, measured, "block", skip_block1=False)
    assert [r["domain"] for r in rows] == ["chat", "math", "code", "mean of domains"]
    assert all(r["rho"] == 1.0 and r["n"] == 6 and r["precision"] == "Q4" for r in rows)


def test_compare_reports_a_negative_correlation_for_opposite_rankings():
    predicted, measured = paired_tables(predicted_order=lambda b: -b)
    assert imx.compare("blocks", predicted, measured, "block", skip_block1=False)[0]["rho"] == -1.0


def test_compare_can_leave_block_one_out():
    predicted, measured = paired_tables()
    row = imx.compare("blocks", predicted, measured, "block", skip_block1=True)[0]
    assert row["n"] == 5 and row["comparison"] == "blocks without block 1"


def test_compare_skips_precisions_with_too_few_points():
    predicted, measured = paired_tables(n_blocks=3)
    assert imx.compare("blocks", predicted, measured, "block", skip_block1=False) == []


# --- flag_rows --------------------------------------------------------------------------------------------

def flag_table():
    """Blocks 0 to 3 with ffn_down and attn_q; blk.1.ffn_down has by far the largest error."""
    rows = [dict(block=b, type=t, level=6, domain="chat", stored="Q6_K",
                 error=100.0 if (b, t) == (1, "ffn_down") else 1.0 + b / 10)
            for b in range(4) for t in ("ffn_down", "attn_q")]
    return pd.DataFrame(rows)


def test_flag_rows_rank_the_tensor_among_all_tensors_and_among_ffn_down():
    row = imx.flag_rows(flag_table()).iloc[0]
    assert (row["rank_among_all_tensors"], row["tensors"], row["rank_among_ffn_down"]) == (1, 8, 1)


def test_flag_rows_compare_with_the_median_of_the_other_ffn_down_tensors():
    row = imx.flag_rows(flag_table()).iloc[0]
    assert row["times_median_other_ffn_down"] == pytest.approx(100.0 / 1.2, abs=0.01)  # others: 1.0, 1.2, 1.3 (rounded to 2 places)


def test_flag_rows_report_the_stored_type():
    assert imx.flag_rows(flag_table()).iloc[0]["stored_type"] == "Q6_K"


def test_flag_rows_are_empty_when_the_tensor_is_missing():
    table = flag_table()
    assert imx.flag_rows(table[~((table["block"] == 1) & (table["type"] == "ffn_down"))]).empty


# --- load_kl ----------------------------------------------------------------------------------------------

def write_sweep_csv(folder, name, rows):
    pd.DataFrame(rows).to_csv(folder / name, index=False)


def sweep_row(background="bf16", target="q4_k", changed=3, domain="chat", kl_mean=0.011):
    return dict(run="r", background=background, target=target, sweep="block", changed=changed, domain=domain,
                kl_mean=kl_mean, kl_uncertainty=0.001, tokens=1020)


def test_load_kl_subtracts_the_bf16_control_per_domain(tmp_path):
    write_sweep_csv(tmp_path, "pure_baselines.csv", [sweep_row(domain="chat", kl_mean=0.001), sweep_row(domain="math", kl_mean=0.002)])
    write_sweep_csv(tmp_path, "block_sensitivity.csv", [sweep_row(domain="chat", kl_mean=0.011), sweep_row(domain="math", kl_mean=0.012)])
    table = imx.load_kl(tmp_path)["block"].set_index("domain")
    assert table["sensitivity"].to_dict() == pytest.approx({"chat": 0.010, "math": 0.010})
    assert table["level"].tolist() == [4, 4]


def test_load_kl_keeps_only_the_bf16_background_and_shared_precisions(tmp_path):
    write_sweep_csv(tmp_path, "pure_baselines.csv", [sweep_row()])
    write_sweep_csv(tmp_path, "block_sensitivity.csv", [sweep_row(), sweep_row(background="q8_0"), sweep_row(target="q3_k")])
    assert len(imx.load_kl(tmp_path)["block"]) == 1


def test_load_kl_leaves_out_sweeps_that_were_not_run(tmp_path):
    write_sweep_csv(tmp_path, "pure_baselines.csv", [sweep_row()])
    write_sweep_csv(tmp_path, "block_sensitivity.csv", [sweep_row()])
    assert set(imx.load_kl(tmp_path)) == {"block"}


# --- save_plot --------------------------------------------------------------------------------------------

def test_the_scatter_figure_is_written(tmp_path):
    predicted, measured = paired_tables()  # Q4 only; the Q2 and Q6 panels stay empty
    path = tmp_path / "imatrix_vs_kl_blocks.png"
    imx.save_plot(predicted, measured, path)
    assert path.stat().st_size > 1000


def test_the_scatter_figure_handles_a_narrow_error_range(tmp_path):
    predicted, measured = paired_tables()
    predicted["error"] = 3.2e-4 + predicted["block"] * 1e-5  # less than one factor of two, as at Q6
    path = tmp_path / "narrow.png"
    imx.save_plot(predicted, measured, path)
    assert path.exists()