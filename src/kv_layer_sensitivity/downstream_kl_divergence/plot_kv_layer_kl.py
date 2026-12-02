"""
Visualize downstream KV-cache quantization sensitivity for Task 31.

This script uses the aggregated KL divergence results from
Phase 5A and Phase 5B to generate:

1. Raw KL divergence profiles across transformer layers.
2. Normalized KL sensitivity profiles across transformer layers.
3. Workload-specific normalized sensitivity heatmaps.
4. Average normalized sensitivity heatmaps across workloads.

Raw KL measures the absolute change in model output distributions
caused by quantizing one K or V cache tensor at a particular layer.

Normalized KL measures relative layer sensitivity compared with
the mean KL of the corresponding workload, tensor, and precision.

No inference experiments or additional quantization are performed
by this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ============================================================
# CONFIGURATION
# ============================================================

# Resolve the repository root from the nested
# downstream_kl_divergence directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Directory containing the aggregated KL divergence results
# produced by aggregate_kv_layer_kl.py.
RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "task31_kv_layer_sensitivity"
    / "kl"
    / "aggregated"
)

# Store the generated visualizations separately from the
# aggregated CSV files.
OUTPUT_DIR = RESULTS_DIR / "plots"

# Map internal workload identifiers to human-readable labels
# for plot titles and legends.
#
# Phase 5A uses ARC Easy, MathQA, and MMLU CS.
# Phase 5B uses UltraChat, GSM8K, and MBPP.
TASK_LABELS = {
    "arc_easy": "ARC Easy",
    "mathqa": "MathQA",
    "mmlu_college_computer_science": "MMLU CS",
    "chat": "UltraChat",
    "math": "GSM8K",
    "code": "MBPP",
}

# Define the four tensor and quantization precision combinations.
#
# Each experimental configuration quantizes only the selected
# K or V cache tensor at one transformer layer while leaving
# the remaining KV-cache tensors at F16.
#
# This ordering is also used to maintain consistent heatmap
# column positions across all visualizations.
CONFIGURATIONS = [
    ("k", "q4_0"),
    ("k", "q8_0"),
    ("v", "q4_0"),
    ("v", "q8_0"),
]


# ============================================================
# 1. RAW AND NORMALIZED LAYER SENSITIVITY PROFILES
# ============================================================

def plot_layer_profiles(df, phase, normalized=False):
    """
    Generate layer-wise KL sensitivity line plots for one phase.

    Each plot corresponds to one tensor/precision combination
    and contains one line per workload.

    When normalized=False, plot absolute mean KL divergence
    in nats.

    When normalized=True, plot percentage deviation from the
    corresponding workload/configuration mean.

    Four plots are generated per function call.
    """

    # Select the appropriate metric depending on whether
    # absolute divergence or relative sensitivity is requested.
    metric = (
        "normalized_kl_percent"
        if normalized
        else "mean_kl"
    )

    # Raw KL is measured in nats, whereas normalized KL
    # is expressed as a percentage deviation.
    ylabel = (
        "Relative KL sensitivity (%)"
        if normalized
        else "Mean KL divergence (nats)"
    )

    # Include the visualization mode in titles and filenames
    # so that raw and normalized plots remain distinguishable.
    mode = "normalized" if normalized else "raw"

    # Restrict the analysis to the selected experimental phase.
    # Phase 5A and Phase 5B contain different workloads and
    # are visualized independently.
    phase_df = df[df["phase"] == phase]

    # Generate a separate figure for each tensor/precision
    # combination to isolate its layer sensitivity profile.
    for tensor, precision in CONFIGURATIONS:
        subset = phase_df[
            (phase_df["tensor"] == tensor)
            & (phase_df["quantization"] == precision)
        ]

        fig, ax = plt.subplots(figsize=(10, 5))

        # Group the selected results by workload.
        #
        # Each workload contributes one line containing
        # sensitivity measurements for all 16 transformer layers.
        for task, group in subset.groupby("task"):

            # Sort by layer number so that points are connected
            # in transformer depth order, from layer 0 to 15.
            group = group.sort_values("layer")

            # Plot the selected sensitivity metric against
            # transformer layer number.
            #
            # Markers identify the individual layer experiments,
            # while connecting lines make sensitivity patterns
            # across transformer depth easier to observe.
            ax.plot(
                group["layer"],
                group[metric],
                marker="o",
                label=TASK_LABELS[task],
            )

        # For normalized plots, zero represents the mean
        # sensitivity of the corresponding normalization group.
        #
        # Positive values indicate above-average sensitivity.
        # Negative values indicate below-average sensitivity.
        #
        # Negative normalized values do not imply negative
        # raw KL divergence.
        if normalized:
            ax.axhline(
                0,
                color="gray",
                linestyle="--",
                linewidth=1,
            )

        # Identify the experimental phase, cache tensor,
        # quantization precision, and visualization mode.
        ax.set_title(
            f"{phase.upper()}: "
            f"{tensor.upper()} {precision.upper()} "
            f"Layer Sensitivity ({mode})"
        )

        # Display every transformer layer explicitly on
        # the horizontal axis.
        ax.set_xlabel("Transformer Layer")
        ax.set_ylabel(ylabel)
        ax.set_xticks(range(16))

        # Add gridlines and a legend to make comparisons
        # between workload sensitivity profiles easier.
        ax.grid(alpha=0.3)
        ax.legend()

        fig.tight_layout()

        # Save each figure using a filename that uniquely
        # identifies the phase, tensor, precision, and mode.
        fig.savefig(
            OUTPUT_DIR
            / f"{phase}_{tensor}_{precision}_{mode}.png",
            dpi=200,
        )

        # Release figure resources before generating
        # the next tensor/precision visualization.
        plt.close(fig)


# ============================================================
# 2. WORKLOAD-SPECIFIC NORMALIZED SENSITIVITY HEATMAPS
# ============================================================

def plot_normalized_heatmaps(df):
    """
    Generate one normalized sensitivity heatmap per workload.

    Each heatmap contains:

    - 16 rows representing transformer layers.
    - Four columns representing K Q4_0, K Q8_0,
      V Q4_0, and V Q8_0.

    The cells contain percentage deviations from the
    corresponding workload/tensor/precision mean.

    Six heatmaps are generated across Phase 5A and Phase 5B.
    """

    # Process the two experimental phases independently.
    for phase in ["phase5a", "phase5b"]:
        phase_df = df[df["phase"] == phase]

        # Construct a separate heatmap for each workload.
        for task, group in phase_df.groupby("task"):

            # Convert the long-format experimental results
            # into a 16 x 4 matrix.
            #
            # Rows represent transformer layers.
            # Columns represent tensor/precision combinations.
            # Cells contain normalized KL sensitivity values.
            #
            # No additional normalization is performed here.
            # The normalized values were calculated previously
            # by aggregate_kv_layer_kl.py.
            matrix = group.pivot(
                index="layer",
                columns=["tensor", "quantization"],
                values="normalized_kl_percent",
            )

            # Reorder the hierarchical columns so that all
            # heatmaps use the same tensor/precision ordering.
            matrix = matrix.reindex(
                columns=pd.MultiIndex.from_tuples(
                    CONFIGURATIONS
                )
            )

            # Replace the hierarchical column identifiers
            # with shorter, human-readable labels.
            matrix.columns = [
                "K Q4_0",
                "K Q8_0",
                "V Q4_0",
                "V Q8_0",
            ]

            fig, ax = plt.subplots(figsize=(8, 10))

            # Use a diverging color palette centered at zero.
            #
            # Red represents positive normalized sensitivity:
            # layers with above-average output divergence.
            #
            # Blue represents negative normalized sensitivity:
            # layers with below-average output divergence.
            #
            # Values near zero indicate sensitivity close to
            # the corresponding normalization group mean.
            #
            # Each cell is annotated with its numerical value,
            # rounded to one decimal place for readability.
            #
            # Color limits are determined independently for
            # each heatmap because no fixed vmin/vmax is supplied.
            sns.heatmap(
                matrix,
                annot=True,
                fmt=".1f",
                cmap="RdBu_r",
                center=0,
                linewidths=0.5,
                cbar_kws={
                    "label": "Relative KL sensitivity (%)"
                },
                ax=ax,
            )

            # Identify the workload represented by the heatmap.
            ax.set_title(
                f"{TASK_LABELS[task]}: "
                "Normalized KV Sensitivity"
            )

            ax.set_xlabel("KV Configuration")
            ax.set_ylabel("Transformer Layer")

            fig.tight_layout()

            # Save the workload-specific heatmap with both
            # the phase and workload identifier in its filename.
            fig.savefig(
                OUTPUT_DIR
                / f"{phase}_{task}_normalized_heatmap.png",
                dpi=200,
            )

            plt.close(fig)


# ============================================================
# 3. AVERAGE NORMALIZED SENSITIVITY HEATMAPS
# ============================================================

def plot_average_heatmaps(df):
    """
    Generate an aggregate normalized sensitivity heatmap
    for each experimental phase.

    For every layer and tensor/precision combination,
    average the normalized KL sensitivity values across
    the three workloads belonging to that phase.

    Averaging normalized values rather than raw KL values
    gives each workload equal weight and prevents workloads
    with larger absolute KL magnitudes from dominating
    the aggregate sensitivity profile.

    Two heatmaps are generated: one for Phase 5A and
    one for Phase 5B.
    """

    for phase in ["phase5a", "phase5b"]:

        # Select all three workloads belonging to the
        # current experimental phase.
        phase_df = df[df["phase"] == phase]

        # Construct a 16 x 4 matrix by averaging normalized
        # sensitivity across workloads for each layer and
        # tensor/precision combination.
        #
        # Unlike pivot() in the workload-specific heatmaps,
        # pivot_table() performs aggregation because multiple
        # workloads contribute to each matrix cell.
        #
        # For example, the layer 3 / K Q4_0 cell in Phase 5A
        # is the arithmetic mean of the normalized values
        # for layer 3 / K Q4_0 from:
        #
        # - ARC Easy
        # - MathQA
        # - MMLU CS
        #
        # This produces an aggregate relative sensitivity
        # profile rather than an aggregate raw KL profile.
        matrix = phase_df.pivot_table(
            index="layer",
            columns=["tensor", "quantization"],
            values="normalized_kl_percent",
            aggfunc="mean",
        )

        # Maintain the same column ordering used by
        # the workload-specific heatmaps.
        matrix = matrix.reindex(
            columns=pd.MultiIndex.from_tuples(
                CONFIGURATIONS
            )
        )

        matrix.columns = [
            "K Q4_0",
            "K Q8_0",
            "V Q4_0",
            "V Q8_0",
        ]

        fig, ax = plt.subplots(figsize=(8, 10))

        # Visualize the average normalized sensitivity
        # using the same diverging color palette.
        #
        # Positive values indicate layers that are, on
        # average, more sensitive relative to their
        # workload/configuration means.
        #
        # Negative values indicate layers that are, on
        # average, less sensitive relative to those means.
        #
        # An above-average aggregate value does not
        # necessarily mean that the layer is above average
        # for every individual workload.
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".1f",
            cmap="RdBu_r",
            center=0,
            linewidths=0.5,
            cbar_kws={
                "label": "Relative KL sensitivity (%)"
            },
            ax=ax,
        )

        ax.set_title(
            f"{phase.upper()}: "
            "Average Normalized KV Sensitivity"
        )

        ax.set_xlabel("KV Configuration")
        ax.set_ylabel("Transformer Layer")

        fig.tight_layout()

        # Save one aggregate normalized heatmap per phase.
        fig.savefig(
            OUTPUT_DIR
            / f"{phase}_average_normalized_heatmap.png",
            dpi=200,
        )

        plt.close(fig)


# ============================================================
# 4. MAIN
# ============================================================

def main():
    """
    Load the aggregated KL results and generate all
    downstream KV-cache sensitivity visualizations.

    Expected output:

    - Eight raw layer sensitivity profiles.
    - Eight normalized layer sensitivity profiles.
    - Six workload-specific normalized heatmaps.
    - Two average normalized heatmaps.

    Total: 24 PNG visualizations.
    """

    # Create the output directory if it does not already exist.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the combined aggregated CSV containing all
    # 384 experimental configurations:
    #
    # Phase 5A: 192 configurations.
    # Phase 5B: 192 configurations.
    #
    # Each phase contains:
    # 3 workloads x 2 tensors x 2 precisions x 16 layers.
    df = pd.read_csv(
        RESULTS_DIR / "all_kl_results.csv"
    )

    # Generate both raw and normalized layer profiles
    # for each experimental phase.
    #
    # Each function call produces four plots, giving
    # eight plots per phase and 16 plots in total.
    for phase in ["phase5a", "phase5b"]:
        plot_layer_profiles(df, phase, normalized=False)
        plot_layer_profiles(df, phase, normalized=True)

    # Generate six individual workload heatmaps.
    plot_normalized_heatmaps(df)

    # Generate two aggregate heatmaps, one per phase.
    plot_average_heatmaps(df)

    # Report the output location and the number of PNG
    # files currently present in the output directory.
    #
    # This count includes any PNG files remaining from
    # previous executions, not just newly generated plots.
    print(f"Plots saved to: {OUTPUT_DIR}")
    print(
        f"Total PNG files: "
        f"{len(list(OUTPUT_DIR.glob('*.png')))}"
    )


# Execute the plotting pipeline only when the script is
# run directly rather than imported by another module.
if __name__ == "__main__":
    main()