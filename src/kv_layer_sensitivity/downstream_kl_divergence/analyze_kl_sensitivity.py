"""
Statistical analysis of KV-cache output sensitivity for Task 31.

This script analyzes the KL divergence results from Phase 5A
and Phase 5B to investigate:

1. Cross-workload consistency.
2. Cross-precision consistency.
3. K versus V sensitivity consistency.
4. Layer sensitivity rankings.
5. Early, middle, and late layer sensitivity.
6. Relative magnitude of K versus V output divergence.

Unlike the Phase 3 NMSE analysis, this script measures
sensitivity in terms of changes to model output distributions.

No inference experiments are performed by this script.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

# Resolve the repository root from the new nested script directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Read the aggregated CSVs rather than the individual inference logs.
RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "task31_kv_layer_sensitivity"
    / "kl"
    / "aggregated"
)

# Keep derived statistical outputs separate from the input CSVs.
OUTPUT_DIR = RESULTS_DIR / "statistical_analysis"

# Keep the two experimental phases separate because they
# contain different datasets.
PHASES = {
    "phase5a": {
        "arc_easy": "ARC Easy",
        "mathqa": "MathQA",
        "mmlu_college_computer_science": "MMLU CS",
    },
    "phase5b": {
        "chat": "UltraChat",
        "math": "GSM8K",
        "code": "MBPP",
    },
}

# Each configuration changes one cache tensor at one layer.
TENSORS = ["k", "v"]
QUANT_TYPES = ["q4_0", "q8_0"]

N_LAYERS = 16
TOP_K = 3

# Raw KL is measured in nats; normalized KL is percentage deviation
# from the mean of the corresponding workload/tensor/precision group.
RAW_METRIC = "mean_kl"
NORMALIZED_METRIC = "normalized_kl_percent"

# Use the same depth boundaries as the Phase 3 NMSE analysis
# to maintain consistency between the two experiments.
DEPTH_GROUPS = {
    "Early": list(range(0, 5)),
    "Middle": list(range(5, 11)),
    "Late": list(range(11, 16)),
}


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_phase_results(phase):
    """
    Load the aggregated KL results for one experimental phase.

    Validate that every workload, tensor, and quantization
    combination contains exactly one result for each of the
    model's 16 transformer layers.
    """

    # Load only the requested phase to avoid mixing different datasets.
    input_csv = RESULTS_DIR / f"{phase}_kl_results.csv"

    df = pd.read_csv(input_csv)

    # Standardize configuration labels before filtering and validation.
    df["tensor"] = df["tensor"].str.lower()
    df["quantization"] = df["quantization"].str.lower()

    expected_tasks = set(PHASES[phase])

    if set(df["task"]) != expected_tasks:
        raise ValueError(
            f"Unexpected tasks in {phase}: "
            f"{set(df['task'])}"
        )

    # Three workloads x two tensors x two precisions x 16 layers
    # gives 192 experimental configurations per phase.
    expected_rows = (
        len(expected_tasks)
        * len(TENSORS)
        * len(QUANT_TYPES)
        * N_LAYERS
    )

    if len(df) != expected_rows:
        raise ValueError(
            f"{phase}: expected {expected_rows} rows, "
            f"found {len(df)}"
        )

    # Check each expected experimental configuration.
    for task in expected_tasks:
        for tensor in TENSORS:
            for quant in QUANT_TYPES:

                subset = df[
                    (df["task"] == task)
                    & (df["tensor"] == tensor)
                    & (df["quantization"] == quant)
                ]

                # Check both row count and layer identities to catch
                # duplicate configurations or missing layers.
                if (
                    len(subset) != N_LAYERS
                    or set(subset["layer"]) != set(range(N_LAYERS))
                ):
                    raise ValueError(
                        f"Invalid layer coverage: "
                        f"{phase}, {task}, {tensor}, {quant}"
                    )

    # Reject missing or non-finite metric values.
    if not np.isfinite(
        df[[RAW_METRIC, NORMALIZED_METRIC]].to_numpy()
    ).all():
        raise ValueError(
            f"Invalid KL metric values in {phase}"
        )

    return df


# ============================================================
# SHARED STATISTICAL UTILITIES
# ============================================================

def get_layer_values(df, tensor, quantization, task=None,
                     metric=NORMALIZED_METRIC):
    """
    Return a sensitivity profile indexed by transformer layer.

    When a task is specified, return that workload's profile.

    When task is None, average the profiles across workloads.
    Normalized KL is used by default so that each workload
    contributes equally to the aggregate sensitivity profile.

    Raw KL can be requested when comparing absolute output
    divergence rather than relative sensitivity.
    """

    # Select the tensor and precision before optionally
    # selecting a specific workload.
    subset = df[
        (df["tensor"] == tensor)
        & (df["quantization"] == quantization)
    ]

    if task is not None:
        subset = subset[subset["task"] == task]

    # Align profiles by layer number.
    #
    # For an individual workload, each layer has one value.
    # For an aggregate profile, average the three workload
    # values corresponding to each layer.
    #
    # Using normalized values prevents workloads with larger
    # raw KL magnitudes from dominating the aggregate profile.
    values = (
        subset.groupby("layer")[metric]
        .mean()
        .reindex(range(N_LAYERS))
    )

    # Reindexing introduces NaN values if any layers are missing.
    # Reject these and any other non-finite values.
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(
            f"Invalid layer values: "
            f"{tensor}, {quantization}, {task}, {metric}"
        )

    return values


def spearman(a, b):
    """
    Calculate Spearman rank correlation between two profiles.

    Average ranks are assigned to tied values.

    Returns NaN when either profile is constant because rank
    correlation is undefined in that situation.
    """

    # Spearman correlation is Pearson correlation applied to ranks.
    # It measures agreement in layer ordering rather than
    # agreement in absolute KL magnitude.
    #
    # A value near +1 indicates similar sensitivity rankings.
    # A value near -1 indicates opposing sensitivity rankings.
    # A value near 0 indicates little monotonic rank agreement.
    return a.rank(method="average").corr(
        b.rank(method="average")
    )


def top_layers(values):
    """
    Return the TOP_K most sensitive transformer layers.

    Since profiles are indexed in ascending layer order,
    ties at the cutoff are resolved by lower layer number.
    """

    # Extract the layer indices associated with the three
    # largest sensitivity values.
    #
    # Convert them to a set to simplify overlap calculations.
    return set(
        values.nlargest(TOP_K, keep="first").index
    )


def compare_profiles(a, b):
    """
    Compare two layer sensitivity profiles using:

    - Spearman rank correlation.
    - Number of shared top-K sensitive layers.
    - Percentage of top-K overlap.
    - Identity of the shared sensitive layers.
    """

    # Intersect the two sets of most sensitive layers.
    # With TOP_K = 3, the overlap can range from 0 to 3.
    overlap = top_layers(a) & top_layers(b)

    # Spearman measures agreement across all 16 layers,
    # while top-K overlap focuses on the most sensitive layers.
    return {
        "spearman": spearman(a, b),
        "top_k_overlap": len(overlap),
        "top_k_overlap_percent": (
            100 * len(overlap) / TOP_K
        ),
        "shared_layers": ",".join(
            str(layer) for layer in sorted(overlap)
        ),
    }


# ============================================================
# 1. CROSS-WORKLOAD CONSISTENCY
# ============================================================

def analyze_workload_consistency(df, phase):
    """
    Determine whether layer sensitivity rankings remain
    consistent across different workloads.

    Hold the cache tensor and quantization precision fixed
    while comparing every pair of workloads within a phase.
    """

    results = []

    tasks = list(PHASES[phase])

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            # Three workloads yield three unique unordered pairs.
            #
            # For Phase 5A, these are:
            # ARC Easy vs MathQA
            # ARC Easy vs MMLU CS
            # MathQA vs MMLU CS
            #
            # Phase 5B follows the same procedure using its datasets.
            for task_a, task_b in combinations(tasks, 2):

                # Retrieve the normalized sensitivity profiles
                # while holding tensor and precision constant.
                a = get_layer_values(
                    df, tensor, quant, task_a
                )

                b = get_layer_values(
                    df, tensor, quant, task_b
                )

                # Store one comparison per workload pair,
                # including rank correlation and top-three overlap.
                results.append({
                    "phase": phase,
                    "tensor": tensor,
                    "quantization": quant,
                    "workload_a": task_a,
                    "workload_b": task_b,
                    **compare_profiles(a, b),
                })

    # Two tensors x two precisions x three workload pairs
    # produces 12 comparisons per phase.
    return pd.DataFrame(results)


# ============================================================
# 2. CROSS-PRECISION CONSISTENCY
# ============================================================

def analyze_precision_consistency(df, phase):
    """
    Determine whether layers that are sensitive to Q4_0
    quantization are also sensitive to Q8_0 quantization.

    Compare the two precisions independently for each
    workload and for the aggregate normalized profile.
    """

    results = []

    tasks = list(PHASES[phase])

    for tensor in TENSORS:

        # None requests the aggregate normalized profile
        # across all three workloads.
        for task in tasks + [None]:

            # Hold the tensor and workload fixed while
            # comparing the two quantization precisions.
            a = get_layer_values(
                df, tensor, "q4_0", task
            )

            b = get_layer_values(
                df, tensor, "q8_0", task
            )

            # A strong positive correlation suggests that
            # relative layer sensitivity is consistent
            # across the two tested precisions.
            #
            # This does not imply that Q4_0 and Q8_0 introduce
            # the same magnitude of output divergence.
            results.append({
                "phase": phase,
                "tensor": tensor,
                "workload": task or "all_workloads",
                **compare_profiles(a, b),
            })

    # Two tensors x four workload selections
    # produces eight comparisons per phase.
    return pd.DataFrame(results)


# ============================================================
# 3. K VS V RANK CONSISTENCY
# ============================================================

def analyze_tensor_consistency(df, phase):
    """
    Determine whether layers sensitive to K-cache quantization
    are also sensitive to V-cache quantization.

    This compares relative sensitivity rankings, not absolute
    KL magnitude. A separate analysis compares raw KL values.
    """

    results = []

    tasks = list(PHASES[phase])

    for quant in QUANT_TYPES:

        # Compare K and V for each individual workload
        # and for the aggregate normalized profile.
        for task in tasks + [None]:

            # Hold quantization precision and workload fixed
            # while changing the quantized cache tensor.
            a = get_layer_values(
                df, "k", quant, task
            )

            b = get_layer_values(
                df, "v", quant, task
            )

            # A low correlation suggests that sensitive
            # layers may differ between K and V caches.
            #
            # This motivates investigating K and V separately
            # when considering layer-wise quantization.
            results.append({
                "phase": phase,
                "quantization": quant,
                "workload": task or "all_workloads",
                **compare_profiles(a, b),
            })

    # Two precisions x four workload selections
    # produces eight comparisons per phase.
    return pd.DataFrame(results)


# ============================================================
# 4. AGGREGATE LAYER RANKINGS
# ============================================================

def analyze_layer_rankings(df, phase):
    """
    Rank all 16 layers using their average normalized KL
    sensitivity across the three workloads in each phase.

    Positive normalized values indicate above-average
    sensitivity. Negative values indicate below-average
    sensitivity.

    Negative normalized KL does not mean negative raw KL.
    """

    results = []

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            # Omitting the task argument retrieves the
            # average normalized profile across workloads.
            values = get_layer_values(
                df, tensor, quant
            )

            # Sort layers from most sensitive to least sensitive.
            #
            # Stable sorting preserves the original layer order
            # when multiple layers have identical values.
            ranked = values.sort_values(
                ascending=False,
                kind="stable",
            )

            # Assign rank 1 to the most sensitive layer.
            # Layers with identical sensitivity receive
            # the average of their corresponding ranks.
            ranks = values.rank(
                ascending=False,
                method="average",
            )

            # Record both the rank and normalized sensitivity
            # of every layer, not just the top three.
            for layer, value in ranked.items():

                results.append({
                    "phase": phase,
                    "tensor": tensor,
                    "quantization": quant,
                    "rank": ranks.loc[layer],
                    "layer": layer,
                    "normalized_kl_percent": value,
                })

    # Two tensors x two precisions x 16 layers
    # produces 64 ranking entries per phase.
    return pd.DataFrame(results)


# ============================================================
# 5. EARLY VS MIDDLE VS LATE LAYERS
# ============================================================

def analyze_layer_depth(df, phase):
    """
    Compare average KL sensitivity across three depth groups:

    Early:  layers 0-4
    Middle: layers 5-10
    Late:   layers 11-15

    Report both raw and normalized KL to distinguish absolute
    output divergence from relative layer sensitivity.

    Group means account for the unequal number of layers in
    the three depth groups.
    """

    results = []

    tasks = list(PHASES[phase])

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            # Analyze depth sensitivity independently for
            # each workload and across all workloads.
            for task in tasks + [None]:

                # Raw KL measures the absolute magnitude
                # of output distribution divergence.
                raw = get_layer_values(
                    df, tensor, quant, task,
                    metric=RAW_METRIC,
                )

                # Normalized KL measures relative sensitivity
                # compared with the workload/configuration mean.
                normalized = get_layer_values(
                    df, tensor, quant, task,
                    metric=NORMALIZED_METRIC,
                )

                # Select the layers belonging to each depth group.
                #
                # Use the mean instead of the sum because the
                # middle group contains six layers, whereas the
                # early and late groups contain five each.
                for group, layers in DEPTH_GROUPS.items():

                    results.append({
                        "phase": phase,
                        "tensor": tensor,
                        "quantization": quant,
                        "workload": task or "all_workloads",
                        "depth_group": group,
                        "layer_count": len(layers),
                        "mean_kl": raw.loc[layers].mean(),
                        "normalized_kl_percent": (
                            normalized.loc[layers].mean()
                        ),
                    })

    # Two tensors x two precisions x four workload selections
    # x three depth groups produces 48 entries per phase.
    return pd.DataFrame(results)


# ============================================================
# 6. K VS V ABSOLUTE SENSITIVITY
# ============================================================

def analyze_tensor_magnitude(df, phase):
    """
    Compare the absolute KL divergence introduced by K-cache
    and V-cache quantization at the same precision.

    The K/V ratio is calculated using the mean KL across all
    16 layers:

        K/V ratio = mean K KL / mean V KL

    A ratio greater than 1 indicates greater average output
    divergence from K-cache quantization.

    Ratios are undefined when the denominator is nonpositive.
    Very small V KL values can also make ratios unstable.
    """

    results = []

    tasks = list(PHASES[phase])

    for quant in QUANT_TYPES:

        # Compare absolute KL magnitudes within each workload.
        # Unlike the previous rank analyses, this does not
        # construct an aggregate profile across workloads.
        for task in tasks:

            # Use raw KL because separately normalized K and V
            # profiles would remove the magnitude difference
            # that this analysis is intended to measure.
            k_values = get_layer_values(
                df, "k", quant, task,
                metric=RAW_METRIC,
            )

            v_values = get_layer_values(
                df, "v", quant, task,
                metric=RAW_METRIC,
            )

            # Calculate the mean output divergence across
            # all 16 individual layer quantization experiments.
            mean_k = k_values.mean()
            mean_v = v_values.mean()

            # Guard against a zero or negative denominator.
            # Small positive denominators can still produce
            # large and potentially unstable ratios.
            #
            # This is the ratio of the two layer means,
            # not the mean of 16 individual layer ratios.
            ratio = (
                mean_k / mean_v
                if mean_v > 0 and mean_k >= 0
                else np.nan
            )

            # Record both the overall magnitude comparison
            # and the number of individual layers where
            # K quantization introduces more KL than V.
            results.append({
                "phase": phase,
                "quantization": quant,
                "workload": task,
                "mean_k_kl": mean_k,
                "mean_v_kl": mean_v,
                "k_to_v_kl_ratio": ratio,
                "layers_where_k_exceeds_v": (
                    int((k_values > v_values).sum())
                ),
            })

    # Two precisions x three workloads
    # produces six magnitude comparisons per phase.
    return pd.DataFrame(results)


# ============================================================
# 7. WORKLOAD CORRELATION HEATMAPS
# ============================================================

def plot_workload_correlations(df, phase, output_dir):
    """
    Generate one workload correlation heatmap for each
    tensor and quantization precision combination.

    Each cell represents the Spearman correlation between
    the layer sensitivity profiles of two workloads.
    """

    tasks = PHASES[phase]
    labels = list(tasks.values())

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            # Construct a matrix with 16 rows (layers)
            # and three columns (workloads).
            #
            # Each column contains the normalized sensitivity
            # profile for one workload.
            profiles = pd.DataFrame({
                label: get_layer_values(
                    df, tensor, quant, task
                )
                for task, label in tasks.items()
            })

            # Rank each workload column independently and
            # calculate Pearson correlation between the ranks.
            #
            # The resulting 3 x 3 matrix contains pairwise
            # Spearman correlations between workloads.
            matrix = profiles.rank().corr()

            fig, ax = plt.subplots(figsize=(6, 5))

            # Use a fixed correlation scale from -1 to +1
            # so that colors remain comparable across heatmaps.
            im = ax.imshow(
                matrix,
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
            )

            # Label both axes using the human-readable
            # workload names.
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)

            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels)

            # Annotate each cell with its correlation value.
            for i in range(len(labels)):
                for j in range(len(labels)):

                    value = matrix.iloc[i, j]

                    # Use white text for strongly colored cells
                    # and black text for lighter cells.
                    ax.text(
                        j,
                        i,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if abs(value) > 0.6
                            else "black"
                        ),
                    )

            ax.set_title(
                f"{phase.upper()} — "
                f"{tensor.upper()} {quant.upper()}\n"
                "Cross-Workload KL Rank Correlation"
            )

            # Add a colorbar describing the correlation scale.
            fig.colorbar(
                im,
                ax=ax,
                label="Spearman Correlation",
            )

            fig.tight_layout()

            # Save a separate figure for each tensor/precision
            # combination, producing four heatmaps per phase.
            output_path = (
                output_dir
                / f"{tensor}_{quant}_correlation.png"
            )

            fig.savefig(
                output_path,
                dpi=300,
                bbox_inches="tight",
            )

            # Release figure resources before creating
            # the next heatmap.
            plt.close(fig)


# ============================================================
# 8. LAYER DEPTH VISUALIZATION
# ============================================================

def plot_layer_depth(results, phase, output_dir):
    """
    Visualize aggregate normalized KL sensitivity for early,
    middle, and late transformer layers.

    A positive bar indicates above-average sensitivity,
    while a negative bar indicates below-average sensitivity.
    """

    # Plot only aggregate workload profiles rather than
    # individual workload-specific depth comparisons.
    subset = results[
        results["workload"] == "all_workloads"
    ]

    # Construct the four tensor/precision combinations:
    # K Q4_0, K Q8_0, V Q4_0, and V Q8_0.
    combinations_list = [
        (tensor, quant)
        for tensor in TENSORS
        for quant in QUANT_TYPES
    ]

    labels = [
        f"{tensor.upper()} {quant.upper()}"
        for tensor, quant in combinations_list
    ]

    # Assign one horizontal position to each configuration.
    # Three offset bars will be drawn around each position.
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    # Create one set of bars for each depth group.
    for i, depth_group in enumerate(DEPTH_GROUPS):

        values = []

        # Retrieve the aggregate normalized sensitivity
        # for the current depth group under each configuration.
        for tensor, quant in combinations_list:

            value = subset[
                (subset["tensor"] == tensor)
                & (subset["quantization"] == quant)
                & (subset["depth_group"] == depth_group)
            ]["normalized_kl_percent"].iloc[0]

            values.append(value)

        # Offset the early, middle, and late bars so they
        # appear side by side within each configuration.
        #
        # Early:  x - width
        # Middle: x
        # Late:   x + width
        ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=depth_group,
        )

    # Zero represents the mean sensitivity of the
    # normalization group, not zero raw KL divergence.
    ax.axhline(
        0,
        color="gray",
        linestyle="--",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel("Deviation from group mean (%)")

    ax.set_title(
        f"{phase.upper()} — KL Sensitivity by Layer Depth"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    # Save one grouped depth comparison chart per phase.
    fig.savefig(
        output_dir / "layer_depth_comparison.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 9. MAIN
# ============================================================

def main():
    """
    Execute all statistical analyses independently for
    Phase 5A and Phase 5B.

    Save CSV summaries and visualization files without
    modifying the original experimental results.
    """

    # Run the same statistical analysis pipeline separately
    # for both experimental phases.
    for phase in PHASES:

        # Load and validate all 192 configurations
        # associated with the current phase.
        df = load_phase_results(phase)

        # Keep Phase 5A and Phase 5B statistical outputs
        # in separate directories.
        output_dir = OUTPUT_DIR / phase

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Execute all six statistical analyses and collect
        # their resulting DataFrames before writing outputs.
        analyses = {
            "workload_consistency": (
                analyze_workload_consistency(df, phase)
            ),
            "precision_consistency": (
                analyze_precision_consistency(df, phase)
            ),
            "tensor_consistency": (
                analyze_tensor_consistency(df, phase)
            ),
            "layer_rankings": (
                analyze_layer_rankings(df, phase)
            ),
            "layer_depth_comparison": (
                analyze_layer_depth(df, phase)
            ),
            "tensor_magnitude_comparison": (
                analyze_tensor_magnitude(df, phase)
            ),
        }

        print(f"\n{'=' * 60}")
        print(f"{phase.upper()} STATISTICAL ANALYSIS")
        print("=" * 60)

        # Save each statistical analysis as a separate CSV.
        for name, results in analyses.items():

            output_path = output_dir / f"{name}.csv"

            # Write the complete DataFrame before applying
            # any terminal display filters.
            results.to_csv(
                output_path,
                index=False,
            )

            print(f"\n{name.upper()}\n")

            # Limit terminal output for larger result tables.
            if name == "layer_rankings":

                # Display only layers whose assigned rank
                # is at most TOP_K.
                #
                # The complete 16-layer rankings remain
                # available in the saved CSV.
                display = results[
                    results["rank"] <= TOP_K
                ]

            elif name == "layer_depth_comparison":

                # Display only the aggregate workload
                # depth comparisons in the terminal.
                display = results[
                    results["workload"] == "all_workloads"
                ]

            else:
                display = results

            # Round values for readability in the terminal.
            # This does not modify the previously saved CSV.
            print(
                display.round(6).to_string(index=False)
            )

            print(f"\nSaved: {output_path}")

        # Generate four cross-workload correlation heatmaps
        # for the current experimental phase.
        plot_workload_correlations(
            df, phase, output_dir
        )

        # Generate the grouped early/middle/late layer
        # sensitivity comparison using the computed results.
        plot_layer_depth(
            analyses["layer_depth_comparison"],
            phase,
            output_dir,
        )

    print("\nKL statistical analysis complete.")


# Execute the analysis only when this script is run directly,
# rather than when its functions are imported by another script.
if __name__ == "__main__":
    main()