"""Compare local KV-cache reconstruction error with downstream KL divergence.

Investigate whether layers with high reconstruction NMSE also
produce high output distribution divergence during inference.

Compare sensitivity rankings using Spearman correlation, top-three
layer overlap, and absolute rank differences.

Both experiments use the same source workloads but different
evaluation protocols: NMSE is measured across individual prompts,
while KL is measured across scored positions in concatenated text.

Usage:
    python -m src.kv_layer_sensitivity.compare_nmse_kl

Output:
    nmse_kl_comparison.csv
    nmse_kl_correlations.csv

No additional inference or quantization is performed.
"""

from pathlib import Path

import pandas as pd
import numpy as np
from scipy.stats import spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT / "results" / "kv_layer_sensitivity" / "task31_kv_layer_sensitivity"
)

# Aggregated local reconstruction measurements.
NMSE_FILE = RESULTS_DIR / "aggregated" / "workload_summary.csv"

# Use downstream KL results from the same source workloads.
KL_FILE = (
    RESULTS_DIR / "kl" / "aggregated" / "phase5a_kl_results.csv"
)

OUTPUT_DIR = RESULTS_DIR / "nmse_kl_comparison"

TASKS = [
    "arc_easy",
    "mathqa",
    "mmlu_college_computer_science",
]

TENSORS = ["k", "v"]
PRECISIONS = ["q4_0", "q8_0"]

# Each comparison group contains all 16 transformer layers
# at a fixed workload, tensor type, and precision.
GROUP_COLS = ["task", "tensor", "quantization"]

# Include layer indices when matching individual observations.
MERGE_COLS = ["task", "layer", "tensor", "quantization"]

TOP_K = 3


# ============================================================
# 1. LOAD, ALIGN, AND VALIDATE EXPERIMENTAL RESULTS
# ============================================================

def load_and_merge():
    """Load and align local reconstruction and downstream KL results."""

    nmse = pd.read_csv(NMSE_FILE)
    kl = pd.read_csv(KL_FILE)

    # Standardize workload identifiers and tensor naming conventions.
    nmse = nmse.rename(columns={"workload": "task"})

    for df in [nmse, kl]:
        df["tensor"] = df["tensor"].str.lower()
        df["quantization"] = df["quantization"].str.lower()

    # NMSE is expressed as a percentage of the reference tensor's
    # mean squared magnitude.
    nmse = nmse[
        MERGE_COLS + ["mean_nmse_percent", "sample_count"]
    ]

    # Mean KL is measured in nats. Normalized KL represents
    # percentage deviation from the corresponding group mean.
    # Sample and token counts are metadata, not comparison weights.
    kl = kl[
        MERGE_COLS + [
            "mean_kl",
            "normalized_kl_percent",
            "scored_tokens",
        ]
    ]

    # An outer merge exposes unmatched observations rather than
    # silently discarding them. One-to-one validation rejects duplicates.
    merged = nmse.merge(
        kl,
        on=MERGE_COLS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise ValueError(
            "Some NMSE and KL observations could not be matched."
        )

    merged = merged.drop(columns="_merge")

    # Expect 192 observations: 3 workloads x 2 tensors
    # x 2 precisions x 16 layers.
    expected_rows = len(TASKS) * len(TENSORS) * len(PRECISIONS) * 16

    if len(merged) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, found {len(merged)}"
        )

    expected_groups = {
        (task, tensor, precision)
        for task in TASKS
        for tensor in TENSORS
        for precision in PRECISIONS
    }

    actual_groups = set(
        merged[GROUP_COLS].itertuples(index=False, name=None)
    )

    if actual_groups != expected_groups:
        raise ValueError("Unexpected workload or precision groups.")

    # Require a complete 16-layer profile for every comparison group.
    for _, group in merged.groupby(GROUP_COLS):
        if set(group["layer"]) != set(range(16)):
            raise ValueError("Missing or unexpected transformer layers.")

    if not np.isfinite(
        merged[["mean_nmse_percent", "mean_kl"]].to_numpy()
    ).all():
        raise ValueError("Non-finite NMSE or KL values detected.")

    return merged.sort_values(MERGE_COLS).reset_index(drop=True)


# ============================================================
# 2. NORMALIZATION AND LAYER SENSITIVITY RANKINGS
# ============================================================

def calculate_rankings(df):
    """Normalize NMSE and calculate independent NMSE and KL rankings."""

    df = df.copy()

    # Calculate the mean NMSE across all layers within each group.
    group_mean = df.groupby(GROUP_COLS)[
        "mean_nmse_percent"
    ].transform("mean")

    if (group_mean <= 0).any():
        raise ValueError("Invalid NMSE group mean.")

    # Apply the same relative normalization used for KL:
    # 100 * (layer sensitivity / group mean - 1).
    #
    # Positive values indicate above-average sensitivity;
    # negative values indicate below-average sensitivity.
    # This provides a common relative scale for different metrics.
    df["normalized_nmse_percent"] = (
        (df["mean_nmse_percent"] / group_mean) - 1
    ) * 100

    # Rank 1 represents the most sensitive layer.
    # Tied measurements receive average ranks.
    df["nmse_rank"] = df.groupby(GROUP_COLS)[
        "mean_nmse_percent"
    ].rank(ascending=False, method="average")

    df["kl_rank"] = df.groupby(GROUP_COLS)[
        "mean_kl"
    ].rank(ascending=False, method="average")

    # Negative differences indicate greater relative NMSE sensitivity;
    # positive differences indicate greater relative KL sensitivity.
    df["rank_difference"] = df["nmse_rank"] - df["kl_rank"]

    # Absolute differences prevent opposing rank differences
    # from canceling when averaged.
    df["absolute_rank_difference"] = (
        df["rank_difference"].abs()
    )

    return df


# ============================================================
# 3. RANK CORRELATION AND TOP-THREE LAYER OVERLAP
# ============================================================

def calculate_correlations(df):
    """Calculate rank agreement for each of the 12 comparison groups."""

    results = []

    for (task, tensor, precision), group in df.groupby(GROUP_COLS):

        # Spearman measures monotonic agreement rather than
        # agreement in absolute metric magnitudes.
        # Positive normalization preserves the original rankings.
        #
        # Interpret p-values cautiously because there are only
        # 16 transformer layers, which may not be independent.
        correlation, p_value = spearmanr(
            group["mean_nmse_percent"],
            group["mean_kl"],
        )

        # Select the most sensitive layers under each metric.
        # Break ties by ascending layer index for fixed-size sets.
        nmse_top = set(
            group.sort_values(
                ["mean_nmse_percent", "layer"],
                ascending=[False, True],
            ).head(TOP_K)["layer"]
        )

        kl_top = set(
            group.sort_values(
                ["mean_kl", "layer"],
                ascending=[False, True],
            ).head(TOP_K)["layer"]
        )

        overlap = nmse_top & kl_top

        results.append({
            "task": task,
            "tensor": tensor,
            "quantization": precision,
            "num_layers": len(group),
            "spearman_correlation": correlation,
            "p_value": p_value,
            "nmse_top3": ",".join(map(str, sorted(nmse_top))),
            "kl_top3": ",".join(map(str, sorted(kl_top))),
            "shared_top3": ",".join(map(str, sorted(overlap))),
            "top3_overlap_count": len(overlap),
            "top3_overlap_percent": len(overlap) / TOP_K * 100,
            "mean_absolute_rank_difference": (
                group["absolute_rank_difference"].mean()
            ),
        })

    return pd.DataFrame(results)


# ============================================================
# 4. MAIN
# ============================================================

def main():
    """Run the NMSE versus KL comparison and export both summary CSVs."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_merge()

    df = calculate_rankings(df)

    correlations = calculate_correlations(df)

    # Export all 192 matched layer observations.
    df.to_csv(
        OUTPUT_DIR / "nmse_kl_comparison.csv",
        index=False,
    )

    # Export one statistical summary for each comparison group.
    correlations.to_csv(
        OUTPUT_DIR / "nmse_kl_correlations.csv",
        index=False,
    )

    print(f"\nMatched observations: {len(df)}")
    print(f"Comparison groups: {len(correlations)}")

    print("\nCorrelation results:\n")

    # Round terminal output only; preserve original CSV precision.
    print(
        correlations[[
            "task",
            "tensor",
            "quantization",
            "spearman_correlation",
            "top3_overlap_count",
            "mean_absolute_rank_difference",
        ]].round(3).to_string(index=False)
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()