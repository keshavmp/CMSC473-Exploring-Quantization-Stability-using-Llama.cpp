"""
Compare local KV-cache reconstruction error with downstream
output distribution divergence for Task 31.

This script connects two experimental approaches:

Phase 3:
    Measure local reconstruction error (NMSE) introduced by
    quantizing individual K and V cache tensors.

Phase 5A:
    Measure downstream output divergence (KL divergence)
    introduced by quantizing individual K and V cache tensors
    during model inference.

The comparison investigates:

1. Whether layers with high local reconstruction error also
   produce high downstream output divergence.
2. Whether the most sensitive layers agree between the two
   experimental approaches.
3. How layer sensitivity rankings differ between NMSE and KL.
4. Whether local reconstruction error is a useful indicator
   of downstream quantization sensitivity.

Phase 5A is used instead of Phase 5B because Phase 5A uses
the same source workloads as the Phase 3 experiments.

However, the two phases use different evaluation protocols.
Phase 3 measures reconstruction error across individual
prompts, whereas Phase 5A evaluates output divergence across
scored token positions in concatenated workload text.

No additional inference or quantization is performed.
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


# ============================================================
# CONFIGURATION
# ============================================================

# This script remains directly inside src/kv_layer_sensitivity,
# rather than inside either experimental subdirectory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Root directory containing all Task 31 experimental results.
RESULTS_DIR = (
    PROJECT_ROOT / "results" / "task31_kv_layer_sensitivity"
)

# Phase 3 aggregated local reconstruction results.
#
# Each row contains the mean NMSE across the workload's
# individual prompt experiments for one layer, tensor,
# and quantization precision.
NMSE_FILE = RESULTS_DIR / "aggregated" / "workload_summary.csv"

# Phase 5A aggregated downstream KL divergence results.
#
# Phase 5A uses the same source workloads as Phase 3,
# allowing the two sensitivity profiles to be aligned.
KL_FILE = (
    RESULTS_DIR / "kl" / "aggregated" / "phase5a_kl_results.csv"
)

# Store cross-phase comparisons separately from the
# original NMSE and KL experimental results.
OUTPUT_DIR = RESULTS_DIR / "nmse_kl_comparison"

# Workloads shared by Phase 3 and Phase 5A.
TASKS = [
    "arc_easy",
    "mathqa",
    "mmlu_college_computer_science",
]

# Compare both cache tensors at both tested precisions.
TENSORS = ["k", "v"]
PRECISIONS = ["q4_0", "q8_0"]

# A comparison group contains all 16 transformer layers
# for a fixed workload, tensor, and quantization precision.
#
# These columns are used when calculating group means,
# layer rankings, and correlations.
GROUP_COLS = ["task", "tensor", "quantization"]

# The layer number is additionally required when matching
# individual NMSE and KL observations.
MERGE_COLS = ["task", "layer", "tensor", "quantization"]

# Compare the three most sensitive layers identified
# by each experimental approach.
TOP_K = 3


# ============================================================
# 1. LOAD, ALIGN, AND VALIDATE EXPERIMENTAL RESULTS
# ============================================================

def load_and_merge():
    """Load and align Phase 3 and Phase 5A results."""

    # Load the aggregated results from both experiments.
    nmse = pd.read_csv(NMSE_FILE)
    kl = pd.read_csv(KL_FILE)

    # Phase 3 identifies datasets using the "workload" column,
    # while Phase 5A uses the "task" column.
    #
    # Standardize the column name before merging.
    nmse = nmse.rename(columns={"workload": "task"})

    # Standardize tensor and precision identifiers.
    #
    # For example, Phase 3 uses uppercase K and V,
    # while Phase 5A uses lowercase k and v.
    for df in [nmse, kl]:
        df["tensor"] = df["tensor"].str.lower()
        df["quantization"] = df["quantization"].str.lower()

    # Retain only the Phase 3 columns needed for the
    # cross-experiment comparison.
    #
    # mean_nmse_percent is the mean reconstruction NMSE
    # expressed as a percentage of the reference tensor's
    # mean squared magnitude.
    #
    # sample_count records how many individual prompt
    # experiments contributed to the aggregated result.
    nmse = nmse[
        MERGE_COLS + ["mean_nmse_percent", "sample_count"]
    ]

    # Retain the corresponding Phase 5A measurements.
    #
    # mean_kl:
    #     Absolute output distribution divergence in nats.
    #
    # normalized_kl_percent:
    #     Percentage deviation from the mean KL of the
    #     corresponding workload/tensor/precision group.
    #
    # scored_tokens:
    #     Number of token positions contributing to the
    #     downstream KL evaluation.
    #
    # Sample counts and scored token counts are retained
    # as experimental metadata, not as comparison weights.
    kl = kl[
        MERGE_COLS + [
            "mean_kl",
            "normalized_kl_percent",
            "scored_tokens",
        ]
    ]

    # Match observations using workload, layer, tensor,
    # and quantization precision.
    #
    # An outer merge retains unmatched observations from
    # either experiment, allowing missing configurations
    # to be detected instead of silently discarded.
    #
    # validate="one_to_one" rejects duplicate merge keys.
    #
    # indicator=True adds a temporary column identifying
    # whether each row originated from both experiments
    # or only one of them.
    merged = nmse.merge(
        kl,
        on=MERGE_COLS,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )

    # Require every Phase 3 observation to have exactly
    # one corresponding Phase 5A observation.
    if not merged["_merge"].eq("both").all():
        raise ValueError(
            "Some NMSE and KL observations could not be matched."
        )

    # Remove the temporary merge validation column.
    merged = merged.drop(columns="_merge")

    # Expected number of matched observations:
    #
    # 3 workloads x 2 tensors x 2 precisions x 16 layers
    # = 192 matched NMSE/KL observations.
    expected_rows = len(TASKS) * len(TENSORS) * len(PRECISIONS) * 16

    if len(merged) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, found {len(merged)}"
        )

    # Construct the complete set of expected comparison groups.
    #
    # Each group represents one workload, one cache tensor,
    # and one quantization precision.
    #
    # There should be 12 groups in total.
    expected_groups = {
        (task, tensor, precision)
        for task in TASKS
        for tensor in TENSORS
        for precision in PRECISIONS
    }

    # Extract the comparison groups actually present
    # in the merged experimental results.
    actual_groups = set(
        merged[GROUP_COLS].itertuples(index=False, name=None)
    )

    # Reject missing or unexpected experimental groups.
    if actual_groups != expected_groups:
        raise ValueError("Unexpected workload or precision groups.")

    # Verify that every comparison group contains all
    # 16 transformer layers, numbered from 0 through 15.
    for _, group in merged.groupby(GROUP_COLS):
        if set(group["layer"]) != set(range(16)):
            raise ValueError("Missing or unexpected transformer layers.")

    # Reject NaN and infinite values in the two primary
    # metrics used for ranking and correlation.
    if not np.isfinite(
        merged[["mean_nmse_percent", "mean_kl"]].to_numpy()
    ).all():
        raise ValueError("Non-finite NMSE or KL values detected.")

    # Sort the matched observations into a consistent order
    # and replace the original DataFrame index.
    return merged.sort_values(MERGE_COLS).reset_index(drop=True)


# ============================================================
# 2. NORMALIZATION AND LAYER SENSITIVITY RANKINGS
# ============================================================

def calculate_rankings(df):
    """Normalize NMSE and rank layers within each group."""

    # Work on a copy so that the original merged DataFrame
    # is not modified in place.
    df = df.copy()

    # Calculate the mean reconstruction NMSE across all
    # 16 layers within each workload/tensor/precision group.
    #
    # transform("mean") returns a Series aligned with the
    # original DataFrame, assigning the same group mean
    # to every layer belonging to that group.
    group_mean = df.groupby(GROUP_COLS)[
        "mean_nmse_percent"
    ].transform("mean")

    # A positive group mean is required for meaningful
    # relative normalization and to avoid division by zero.
    if (group_mean <= 0).any():
        raise ValueError("Invalid NMSE group mean.")

    # Normalize NMSE using the same relative deviation
    # formula previously applied to KL divergence:
    #
    # normalized sensitivity (%) =
    #     100 * (layer sensitivity / group mean - 1)
    #
    # Positive values indicate above-average sensitivity.
    # Negative values indicate below-average sensitivity.
    # Zero indicates sensitivity equal to the group mean.
    #
    # For example, +50 means the layer's reconstruction
    # NMSE is 50% greater than the corresponding group mean.
    #
    # This allows NMSE and KL profiles to be plotted on a
    # common relative scale despite their different units
    # and absolute magnitudes.
    df["normalized_nmse_percent"] = (
        (df["mean_nmse_percent"] / group_mean) - 1
    ) * 100

    # Rank layers by local reconstruction sensitivity.
    #
    # Descending order assigns rank 1 to the layer with
    # the highest reconstruction NMSE.
    #
    # Tied values receive the average of their ranks.
    df["nmse_rank"] = df.groupby(GROUP_COLS)[
        "mean_nmse_percent"
    ].rank(ascending=False, method="average")

    # Independently rank layers by downstream output
    # divergence using the mean KL measurements.
    #
    # Rank 1 identifies the layer that introduces the
    # greatest output divergence within its group.
    df["kl_rank"] = df.groupby(GROUP_COLS)[
        "mean_kl"
    ].rank(ascending=False, method="average")

    # Calculate the signed difference between the two ranks.
    #
    # Negative difference:
    #     NMSE assigns the layer a more sensitive rank than KL.
    #
    # Positive difference:
    #     KL assigns the layer a more sensitive rank than NMSE.
    #
    # Zero:
    #     Both approaches assign the same rank.
    #
    # For example, an NMSE rank of 2 and a KL rank of 10
    # produces a rank difference of -8.
    df["rank_difference"] = df["nmse_rank"] - df["kl_rank"]

    # Calculate the magnitude of the ranking disagreement,
    # regardless of which metric ranks the layer higher.
    #
    # Absolute differences prevent positive and negative
    # rank differences from canceling when averaged.
    df["absolute_rank_difference"] = (
        df["rank_difference"].abs()
    )

    return df


# ============================================================
# 3. RANK CORRELATION AND TOP-THREE LAYER OVERLAP
# ============================================================

def calculate_correlations(df):
    """Calculate Spearman correlation and top-3 overlap."""

    results = []

    # Analyze each of the 12 comparison groups independently.
    #
    # Holding workload, tensor, and precision constant
    # isolates differences in layer sensitivity between
    # the two experimental approaches.
    for (task, tensor, precision), group in df.groupby(GROUP_COLS):

        # Calculate Spearman rank correlation between the
        # local NMSE and downstream KL measurements.
        #
        # Spearman measures monotonic agreement between
        # the sensitivity rankings rather than agreement
        # between the absolute numerical magnitudes.
        #
        # Correlation near +1:
        #     Layers sensitive under NMSE also tend to be
        #     sensitive under KL.
        #
        # Correlation near -1:
        #     Layers sensitive under NMSE tend to be less
        #     sensitive under KL, and vice versa.
        #
        # Correlation near 0:
        #     Little monotonic agreement between the profiles.
        #
        # Raw metrics are sufficient because positive
        # relative normalization preserves layer ordering.
        #
        # scipy also returns a p-value for testing the
        # null hypothesis of zero rank correlation.
        #
        # With only 16 transformer layers and possible
        # dependence between layers, the p-value should
        # be interpreted cautiously.
        correlation, p_value = spearmanr(
            group["mean_nmse_percent"],
            group["mean_kl"],
        )

        # Identify the three layers with the highest
        # local reconstruction NMSE.
        #
        # Sort primarily by sensitivity in descending order
        # and secondarily by layer number in ascending order.
        #
        # Break ties by layer number for fixed-size top-k sets.
        nmse_top = set(
            group.sort_values(
                ["mean_nmse_percent", "layer"],
                ascending=[False, True],
            ).head(TOP_K)["layer"]
        )

        # Apply the same selection procedure to identify
        # the three layers with the highest downstream KL.
        kl_top = set(
            group.sort_values(
                ["mean_kl", "layer"],
                ascending=[False, True],
            ).head(TOP_K)["layer"]
        )

        # Intersect the two sets to identify layers considered
        # highly sensitive by both experimental approaches.
        #
        # The overlap count can range from zero to three.
        overlap = nmse_top & kl_top

        # Store one statistical summary per comparison group.
        #
        # Spearman correlation measures agreement across
        # all 16 transformer layers.
        #
        # Top-three overlap focuses specifically on the
        # layers identified as most sensitive.
        #
        # Mean absolute rank difference measures how far
        # apart the two rankings are on average.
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

    # Return one row for each of the 12 comparison groups.
    return pd.DataFrame(results)


# ============================================================
# 4. RAW NMSE VS KL SCATTER PLOTS
# ============================================================

def plot_scatter(df, correlations):
    """Compare raw NMSE and KL values for each group."""

    # Create a 3 x 4 grid containing all 12 comparison groups.
    #
    # Rows represent workloads.
    # Columns represent tensor/precision combinations.
    fig, axes = plt.subplots(3, 4, figsize=(19, 13))

    # Construct the four tensor/precision combinations:
    #
    # K Q4_0, K Q8_0, V Q4_0, V Q8_0.
    combinations = [
        (tensor, precision)
        for tensor in TENSORS
        for precision in PRECISIONS
    ]

    # Generate one scatter plot for every combination
    # of workload, tensor, and quantization precision.
    for row, task in enumerate(TASKS):
        for col, (tensor, precision) in enumerate(combinations):

            # Select the subplot corresponding to this group.
            ax = axes[row, col]

            # Retrieve the 16 matched layer observations
            # for the current experimental group.
            group = df[
                (df["task"] == task)
                & (df["tensor"] == tensor)
                & (df["quantization"] == precision)
            ]

            # Retrieve the previously calculated Spearman
            # correlation for this comparison group.
            #
            # The correlation is displayed in the subplot
            # title to supplement the visual comparison.
            rho = correlations[
                (correlations["task"] == task)
                & (correlations["tensor"] == tensor)
                & (correlations["quantization"] == precision)
            ]["spearman_correlation"].iloc[0]

            # Each scatter point represents one transformer layer.
            #
            # Horizontal position:
            #     Local reconstruction NMSE (%).
            #
            # Vertical position:
            #     Downstream mean KL divergence (nats).
            #
            # An increasing pattern would suggest that
            # greater local reconstruction error is associated
            # with greater downstream output divergence.
            ax.scatter(
                group["mean_nmse_percent"],
                group["mean_kl"],
                s=45,
                alpha=0.8,
            )

            # Annotate every point with its transformer layer
            # number to identify unusually sensitive layers
            # and disagreements between NMSE and KL.
            for _, point in group.iterrows():
                ax.annotate(
                    str(int(point["layer"])),
                    (
                        point["mean_nmse_percent"],
                        point["mean_kl"],
                    ),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=8,
                )

            # Display the workload, cache configuration,
            # and Spearman correlation in the subplot title.
            ax.set_title(
                f"{task}\n"
                f"{tensor.upper()} {precision.upper()} | "
                f"rho = {rho:.2f}",
                fontsize=10,
            )

            # Preserve the original units of both metrics.
            #
            # Axis limits are determined independently for
            # each subplot, so visual distances should not
            # be compared directly across different panels.
            ax.set_xlabel("NMSE (%)")
            ax.set_ylabel("Mean KL (nats)")
            ax.grid(alpha=0.25)

    # Add an overall title describing the cross-phase comparison.
    fig.suptitle(
        "Reconstruction Error vs. Output Divergence",
        fontsize=16,
    )

    # Save the complete grid as a single visualization.
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "nmse_kl_scatter.png",
        dpi=200,
        bbox_inches="tight",
    )

    # Release figure resources.
    plt.close(fig)


# ============================================================
# 5. NORMALIZED NMSE AND KL LAYER PROFILES
# ============================================================

def plot_layer_profiles(df):
    """Compare normalized sensitivity across transformer layers."""

    # Use the same 3 x 4 subplot arrangement as the
    # raw NMSE versus KL scatter plots.
    fig, axes = plt.subplots(3, 4, figsize=(19, 13))

    combinations = [
        (tensor, precision)
        for tensor in TENSORS
        for precision in PRECISIONS
    ]

    for row, task in enumerate(TASKS):
        for col, (tensor, precision) in enumerate(combinations):

            ax = axes[row, col]

            # Retrieve the matched layer observations and
            # sort them into transformer depth order.
            group = df[
                (df["task"] == task)
                & (df["tensor"] == tensor)
                & (df["quantization"] == precision)
            ].sort_values("layer")

            # Plot the normalized local reconstruction
            # sensitivity profile.
            #
            # Each point represents the percentage deviation
            # of a layer's NMSE from its corresponding
            # workload/tensor/precision group mean.
            ax.plot(
                group["layer"],
                group["normalized_nmse_percent"],
                marker="o",
                label="NMSE",
            )

            # Overlay the normalized downstream KL profile.
            #
            # Both metrics are now expressed as relative
            # deviations from their own group means.
            #
            # This allows their sensitivity patterns to be
            # compared on the same vertical axis without
            # directly comparing NMSE percentages to KL nats.
            #
            # Similar peaks and troughs indicate agreement
            # in relative layer sensitivity.
            #
            # Different peaks and troughs indicate that local
            # reconstruction sensitivity and downstream
            # output sensitivity may identify different layers.
            ax.plot(
                group["layer"],
                group["normalized_kl_percent"],
                marker="s",
                label="KL",
            )

            # Zero represents the corresponding group mean
            # for each metric, not zero reconstruction error
            # or zero output divergence.
            ax.axhline(0, color="gray", linestyle="--", alpha=0.5)

            ax.set_title(
                f"{task}\n{tensor.upper()} {precision.upper()}",
                fontsize=10,
            )

            # Display transformer layer number horizontally
            # and relative sensitivity vertically.
            #
            # Show every second layer as an axis tick to
            # reduce clutter while retaining all 16 data points.
            ax.set_xlabel("Transformer layer")
            ax.set_ylabel("Deviation from group mean (%)")
            ax.set_xticks(range(0, 16, 2))
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8)

    fig.suptitle(
        "Normalized NMSE vs. KL Layer Sensitivity",
        fontsize=16,
    )

    # Save the combined layer profile comparison figure.
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "nmse_kl_layer_profiles.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 6. NMSE VS KL SPEARMAN CORRELATION HEATMAP
# ============================================================

def plot_correlation_heatmap(correlations):
    """Visualize Spearman correlations across all 12 groups."""

    # Define the column order explicitly so that it matches
    # the other cross-phase comparison visualizations.
    columns = [
        ("k", "q4_0"),
        ("k", "q8_0"),
        ("v", "q4_0"),
        ("v", "q8_0"),
    ]

    # Initialize a 3 x 4 matrix.
    #
    # Rows represent the three workloads.
    # Columns represent the four tensor/precision combinations.
    #
    # Each cell will contain the Spearman correlation between
    # the NMSE and KL layer sensitivity profiles.
    #
    # Initialize with NaN to represent unassigned values.
    matrix = np.full((len(TASKS), len(columns)), np.nan)

    # Populate the matrix using the previously calculated
    # correlation results.
    for i, task in enumerate(TASKS):
        for j, (tensor, precision) in enumerate(columns):

            # Retrieve the correlation corresponding to
            # the current workload and cache configuration.
            value = correlations[
                (correlations["task"] == task)
                & (correlations["tensor"] == tensor)
                & (correlations["quantization"] == precision)
            ]["spearman_correlation"].iloc[0]

            matrix[i, j] = value

    fig, ax = plt.subplots(figsize=(9, 5))

    # Use a diverging color palette with fixed limits
    # covering the complete Spearman correlation range.
    #
    # Red indicates positive rank agreement.
    # Blue indicates negative rank agreement.
    # Neutral colors indicate correlations near zero.
    #
    # Fixed limits ensure that all cells are interpreted
    # using the same correlation scale.
    image = ax.imshow(
        matrix,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    # Label the horizontal axis with cache configurations.
    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels([
        f"{tensor.upper()} {precision.upper()}"
        for tensor, precision in columns
    ])

    # Label the vertical axis with workload identifiers.
    ax.set_yticks(range(len(TASKS)))
    ax.set_yticklabels(TASKS)

    # Annotate each heatmap cell with its correlation value.
    #
    # Undefined correlations are displayed as "N/A".
    # Strongly colored cells use white text for readability.
    for i in range(len(TASKS)):
        for j in range(len(columns)):

            value = matrix[i, j]

            ax.text(
                j,
                i,
                f"{value:.2f}" if np.isfinite(value) else "N/A",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.6 else "black",
                fontsize=12,
            )

    # Add a colorbar identifying the correlation scale.
    fig.colorbar(image, ax=ax, label="Spearman correlation")

    ax.set_title("NMSE vs. KL Rank Correlation")

    # Save the correlation summary visualization.
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "nmse_kl_correlation_heatmap.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 7. MAIN
# ============================================================

def main():
    """
    Execute the complete Phase 3 versus Phase 5A comparison.

    Expected outputs:

    CSV files:
        nmse_kl_comparison.csv
        nmse_kl_correlations.csv

    Visualizations:
        nmse_kl_scatter.png
        nmse_kl_layer_profiles.png
        nmse_kl_correlation_heatmap.png
    """

    # Create the cross-phase comparison output directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load, validate, and align the Phase 3 and Phase 5A
    # experimental observations.
    #
    # The merged DataFrame should contain 192 rows.
    df = load_and_merge()

    # Calculate relative NMSE sensitivity, independent
    # NMSE and KL layer rankings, and ranking differences.
    df = calculate_rankings(df)

    # Calculate Spearman correlations, top-three overlap,
    # and mean absolute rank differences.
    #
    # The resulting DataFrame should contain 12 rows,
    # one for each workload/tensor/precision group.
    correlations = calculate_correlations(df)

    # Save the complete layer-level comparison table.
    #
    # This includes the original metrics, normalized
    # metrics, experimental metadata, and layer rankings.
    df.to_csv(
        OUTPUT_DIR / "nmse_kl_comparison.csv",
        index=False,
    )

    # Save the group-level statistical comparison table.
    correlations.to_csv(
        OUTPUT_DIR / "nmse_kl_correlations.csv",
        index=False,
    )

    # Generate the three complementary visualizations:
    #
    # Scatter plots:
    #     Compare absolute NMSE and KL magnitudes.
    #
    # Layer profiles:
    #     Compare relative sensitivity across transformer depth.
    #
    # Correlation heatmap:
    #     Summarize rank agreement across all comparison groups.
    plot_scatter(df, correlations)
    plot_layer_profiles(df)
    plot_correlation_heatmap(correlations)

    # Report the number of matched layer observations
    # and statistical comparison groups.
    print(f"\nMatched observations: {len(df)}")
    print(f"Comparison groups: {len(correlations)}")

    print("\nCorrelation results:\n")

    # Display a concise summary of the primary statistical
    # results in the terminal.
    #
    # Rounding is applied only to the displayed values.
    # The previously saved CSV retains the original values.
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


# Execute the complete comparison pipeline only when
# this script is run directly.
if __name__ == "__main__":
    main()