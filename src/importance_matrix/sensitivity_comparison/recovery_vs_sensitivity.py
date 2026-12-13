"""Does the imatrix help most where the model is most sensitive?

Uses per-tensor table (results/imatrix_recovery_tables/local_tensor_detail.csv from
src/compare_imatrix_recovery.py): each row compares a model quantized with an imatrix calibration (variant) against
the same recipe without one (control), measured on one activation domain. Recovery = how much of the control's
activation-weighted weight error the imatrix removes (100 * (1 - sum of errors / sum of control errors), sums taken
before the ratio, as in her tables). Control and imatrix models share one tensor layout, so recovery is valid at every
precision even though the recipes mix types. KL sensitivity comes from src/sensitivity.py (BF16 background).
    group table   pooled recovery on blk.1.ffn_down (the tensor the KL sweeps single out), on the other tensors of
                  block 1, on ffn_down in the other blocks, and on everything else; for all calibrations and for the
                  matched one (calibration = measurement domain)
    correlations  Spearman between local recovery and KL sensitivity across the 16 blocks (with and without block 1)
                  and across the 7 tensor types, at Q2, Q4 and Q6
    figure        recovery_by_block.png: per block, bars = percent of the no-imatrix error the imatrix removes, dots =
                  measured KL added when only that block is quantized (right axis, log): does the imatrix reduce
                  error where the model is sensitive?

    python -m src.recovery_vs_sensitivity                          # Llama, results/Block_Sensitivity_Differences
    python -m src.recovery_vs_sensitivity --errors path/to/local_tensor_detail.csv --only Llama
    python -m src.recovery_vs_sensitivity --output-dir report      # write the CSVs elsewhere

Writes recovery_by_group.csv, recovery_vs_kl.csv and recovery_by_block.png next to the sensitivity CSVs. The local error is a diagonal
activation-weighted proxy, so a weak match with KL is a limit of that proxy. Recovery at Q8 is a negative control.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from src.importance_matrix.sensitivity_comparison.compare_imatrix import DOMAINS, LEVELS, load_kl, spearman
    from src.config import Config
except ModuleNotFoundError:  # running directly: python src/recovery_vs_sensitivity.py
    from src.importance_matrix.sensitivity_comparison.compare_imatrix import DOMAINS, LEVELS, load_kl, spearman
    from config import Config

EXPERIMENT = "Block_Sensitivity_Differences"  # results folder written by src/sensitivity.py
DEFAULT_ERRORS = Path("results/imatrix_recovery_tables/local_tensor_detail.csv")


def pooled_recovery(rows: pd.DataFrame) -> float:
    """Percent of the control error removed, summing errors before the ratio."""
    control = rows["control_error"].sum()
    return float(100 * (1 - rows["weighted_error"].sum() / control)) if control > 0 else np.nan


def group_table(table: pd.DataFrame) -> pd.DataFrame:
    """Pooled recovery on the KL-sensitive tensor and on its comparison groups, per precision."""
    top = (table["layer"] == 1) & (table["tensor_type"] == "ffn_down")
    groups = {"blk.1.ffn_down": top,
              "other tensors in block 1": (table["layer"] == 1) & ~top,
              "ffn_down in other blocks": (table["tensor_type"] == "ffn_down") & (table["layer"] != 1),
              "all other tensors": (table["layer"] != 1) & (table["tensor_type"] != "ffn_down")}
    rows = []
    for level, at_level in table.groupby("level"):
        for scope, part in (("all calibrations", at_level), ("matched calibration", at_level[at_level["variant"] == at_level["domain"]])):
            for name, mask in groups.items():
                group = part[mask.reindex(part.index)]
                rows.append(dict(precision=f"Q{level}", scope=scope, group=name, tensors=group[["layer", "tensor_type"]].drop_duplicates().shape[0],
                                 stored_types="/".join(sorted(group["stored_type"].unique())), recovery_pct=round(pooled_recovery(group), 1)))
    return pd.DataFrame(rows)


def correlations(table: pd.DataFrame, kl: dict) -> pd.DataFrame:
    """Spearman between local recovery and KL sensitivity across blocks and across tensor types."""
    rows = []
    for level in LEVELS:
        at_level = table[table["level"] == level]
        for kind, key, measured in (("blocks", "layer", kl["block"]), ("tensor types", "tensor_type", kl["tensor"])):
            recovery = pd.Series({name: pooled_recovery(rows) for name, rows in at_level.groupby(key)})
            sensitivity = measured[measured["level"] == level].groupby("changed")["sensitivity"].mean()
            both = pd.concat([recovery, sensitivity], axis=1, keys=["recovery", "kl"]).dropna()
            for skip in ([False, True] if kind == "blocks" else [False]):
                part = both.drop(1, errors="ignore") if skip else both
                if len(part) < 4:
                    continue
                rho, p = spearman(part["recovery"], part["kl"])
                rows.append(dict(comparison=kind + (" without block 1" if skip else ""), precision=f"Q{level}", n=len(part),
                                 rho=round(rho, 2), p=round(p, 4)))
    return pd.DataFrame(rows)


def save_plot(table: pd.DataFrame, measured: pd.DataFrame, path: Path) -> None:
    """One panel per precision: bars = imatrix recovery of each block, dots = measured KL of that block (right axis).

    Block 1, the most KL-sensitive block, is drawn in red. The question the figure answers is whether the bars are
    taller where the dots are higher, i.e. whether the imatrix removes more error where the model is sensitive.
    """
    levels = [level for level in LEVELS if level in set(table["level"])]
    fig, axes = plt.subplots(1, len(levels), figsize=(5.8 * len(levels), 4.8), squeeze=False)
    for ax, level in zip(axes[0], levels):
        recovery = pd.Series({block: pooled_recovery(rows) for block, rows in table[table["level"] == level].groupby("layer")})
        ax.bar(recovery.index, recovery.values, color=["tab:red" if b == 1 else "tab:blue" for b in recovery.index], alpha=0.75)
        ax.set_xticks(list(recovery.index))
        ax.set_xlabel("block (blk.N)")
        ax.set_ylabel("error removed by the imatrix (%)")
        ax.set_title(f"Q{level}")
        sensitivity = measured[measured["level"] == level].groupby("changed")["sensitivity"].mean()
        right = ax.twinx()  # measured KL on a log axis, so block 1 and the rest fit on one scale
        right.set_yscale("log")
        right.plot(sensitivity.index, sensitivity.values, "ko", markerfacecolor="none", markersize=7)
        right.set_ylabel("measured KL added (nats, log scale)")
    fig.suptitle("Does the imatrix remove more error where the model is sensitive?  bars: error removed, circles: measured KL; block 1 in red")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERRORS, help=f"per-tensor recovery CSV (default: {DEFAULT_ERRORS})")
    parser.add_argument("--only", default="Llama", metavar="NAME", help="keep models whose name contains NAME (default: Llama)")
    parser.add_argument("--experiment", default=EXPERIMENT, metavar="NAME",
                        help=f"results folder with the sensitivity CSVs (default: {EXPERIMENT})")
    parser.add_argument("--output-dir", type=Path, help="where to write the results (default: the experiment folder)")
    args = parser.parse_args()

    try:
        folder = Config().with_overrides(experiment=args.experiment).results_dir
    except ValueError as error:
        parser.error(str(error))
    for needed in ("pure_baselines.csv", "block_sensitivity.csv", "tensor_sensitivity.csv"):
        if not (folder / needed).exists():
            parser.error(f"no {needed} in {folder}; run python -m src.sensitivity first")
    output_dir = args.output_dir if args.output_dir is not None else folder
    output_dir.mkdir(parents=True, exist_ok=True)

    table = pd.read_csv(args.errors)
    table = table[table["model"].astype(str).str.contains(args.only, case=False, regex=False)].copy()
    table["level"] = table["precision"].astype(str).str.extract(r"[Qq](\d)")[0].astype(int)
    if table.empty:
        parser.error(f"no rows for model '{args.only}' in {args.errors}")
    print(f"Model(s): {sorted(table['model'].unique())}; blocks 0 to {int(table['layer'].max())}; "
          f"precisions {sorted(table['precision'].unique())}")

    groups = group_table(table)
    print("\nPooled recovery (% of the no-imatrix error removed) on the sensitive tensor and comparison groups:")
    print(groups.pivot_table(index=["precision", "scope"], columns="group", values="recovery_pct").round(1).to_string())
    print("\nStored types of blk.1.ffn_down by precision (the recipes mix types):")
    print(groups[groups["group"] == "blk.1.ffn_down"].drop_duplicates("precision")[["precision", "stored_types"]].to_string(index=False))

    kl = load_kl(folder)
    result = correlations(table, kl)
    print("\nSpearman between local recovery and KL added over BF16 (positive = the imatrix helps more where the model is sensitive):")
    print(result.to_string(index=False))
    groups.to_csv(output_dir / "recovery_by_group.csv", index=False)
    result.to_csv(output_dir / "recovery_vs_kl.csv", index=False)
    save_plot(table, kl["block"], output_dir / "recovery_by_block.png")
    print(f"\nSaved: {output_dir / 'recovery_by_group.csv'}\nSaved: {output_dir / 'recovery_vs_kl.csv'}\n"
          f"Saved: {output_dir / 'recovery_by_block.png'}")


if __name__ == "__main__":
    main()