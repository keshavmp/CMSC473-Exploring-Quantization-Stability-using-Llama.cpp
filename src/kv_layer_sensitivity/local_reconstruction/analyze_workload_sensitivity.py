"""Analyze workload-based per-layer KV-cache reconstruction sensitivity.

Use aggregated mean NMSE percentages to investigate:

    1. Cross-workload consistency.
    2. Cross-precision consistency (Q4_0 vs Q8_0).
    3. Key versus value cache sensitivity patterns.
    4. Layer sensitivity rankings.
    5. Early, middle, and late layer sensitivity.

Spearman rank correlation and top-three layer overlap measure
agreement between sensitivity profiles.

Usage:
    python -m src.kv_layer_sensitivity.local_reconstruction.analyze_workload_sensitivity

Output:
    workload_consistency.csv
    precision_consistency.csv
    tensor_consistency.csv
    layer_rankings.csv
    layer_depth_comparison.csv

These analyses characterize local numerical reconstruction error
relative to F16, not downstream model quality or benchmark accuracy.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
    / "aggregated"
)

# Contains 192 configurations, each summarizing 50 workload prompts.
INPUT_CSV = RESULTS_DIR / "workload_summary.csv"

TASKS = [
    "arc_easy",
    "mathqa",
    "mmlu_college_computer_science",
]

# Human-readable labels corresponding to the workload identifiers.
TASK_LABELS = [
    "ARC Easy",
    "MathQA",
    "MMLU CS",
]

TENSORS = ["K", "V"]
QUANT_TYPES = ["q4_0", "q8_0"]

# Llama-3.2-1B contains 16 transformer layers.
N_LAYERS = 16

# Number of most sensitive layers used in overlap comparisons.
TOP_K = 3

# Mean sample-level NMSE percentage for each workload configuration.
METRIC = "mean_nmse_percent"


# ============================================================
# SHARED STATISTICAL HELPERS
# ============================================================

def get_layer_values(df, tensor, quantization, task=None):
    """Return a sensitivity profile indexed by transformer layer.

    If task is None, average the mean NMSE values across all
    workloads, giving each workload equal weight.
    """

    subset = df[
        (df["tensor"] == tensor)
        & (df["quantization"] == quantization)
    ]

    if task is not None:
        subset = subset[subset["workload"] == task]

    # Preserve architectural layer order; missing layers become NaN.
    values = (
        subset.groupby("layer")[METRIC]
        .mean()
        .reindex(range(N_LAYERS))
    )

    # Reject incomplete or non-finite sensitivity profiles.
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(
            f"Invalid layer values: "
            f"{tensor}, {quantization}, {task}"
        )

    return values


def spearman(a, b):
    """Measure agreement in relative layer sensitivity rankings.

    Values range from -1 (opposite ordering) to +1 (identical
    ordering), with zero indicating no rank correlation.
    """

    # Pearson correlation of ranks gives Spearman correlation.
    # Tied measurements receive average ranks.
    return a.rank().corr(b.rank())


def top_layers(values):
    """Return the indices of the TOP_K layers with highest NMSE."""

    return set(values.nlargest(TOP_K).index)


def compare_profiles(a, b):
    """Compare global rank agreement and top-three layer overlap."""

    overlap = top_layers(a) & top_layers(b)

    return {
        "spearman": spearman(a, b),
        "top_k_overlap": len(overlap),

        # With TOP_K = 3, overlap ranges from 0% to 100%
        # in increments of approximately 33.33%.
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

def analyze_workload_consistency(df):
    """Compare workload pairs at fixed tensor type and precision.

    Produce 12 comparisons across three unique workload pairs,
    two tensor types, and two quantization formats.
    """

    results = []

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            for task_a, task_b in combinations(TASKS, 2):

                a = get_layer_values(
                    df, tensor, quant, task_a
                )

                b = get_layer_values(
                    df, tensor, quant, task_b
                )

                results.append({
                    "tensor": tensor,
                    "quantization": quant,
                    "workload_a": task_a,
                    "workload_b": task_b,
                    **compare_profiles(a, b),
                })

    return pd.DataFrame(results)


# ============================================================
# 2. CROSS-PRECISION CONSISTENCY
# ============================================================

def analyze_precision_consistency(df):
    """Compare Q4_0 and Q8_0 sensitivity rankings.

    Hold tensor type and workload constant. Include individual
    workloads and their aggregate profile, producing 8 comparisons.
    """

    results = []

    for tensor in TENSORS:

        # None selects the profile averaged across all workloads.
        for task in TASKS + [None]:

            a = get_layer_values(
                df, tensor, "q4_0", task
            )

            b = get_layer_values(
                df, tensor, "q8_0", task
            )

            # Rank-based comparisons account for differences
            # in absolute reconstruction error between precisions.
            results.append({
                "tensor": tensor,
                "workload": task or "all_workloads",
                **compare_profiles(a, b),
            })

    return pd.DataFrame(results)


# ============================================================
# 3. KEY VS VALUE CACHE CONSISTENCY
# ============================================================

def analyze_tensor_consistency(df):
    """Compare K and V sensitivity patterns at fixed precision.

    Produce 8 comparisons across individual workloads and their
    aggregate profiles. Measure rank agreement, not absolute
    differences in reconstruction error.
    """

    results = []

    for quant in QUANT_TYPES:

        for task in TASKS + [None]:

            a = get_layer_values(
                df, "K", quant, task
            )

            b = get_layer_values(
                df, "V", quant, task
            )

            results.append({
                "quantization": quant,
                "workload": task or "all_workloads",
                **compare_profiles(a, b),
            })

    return pd.DataFrame(results)


# ============================================================
# 4. LAYER RANKINGS
# ============================================================

def analyze_layer_rankings(df):
    """Rank layers by mean NMSE averaged across workloads.

    Generate 64 ranking entries across the four tensor/precision
    configurations. Rank 1 represents the highest sensitivity.
    """

    results = []

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            values = get_layer_values(
                df, tensor, quant
            )

            ranked = values.sort_values(
                ascending=False
            )

            for rank, (layer, value) in enumerate(
                ranked.items(), start=1
            ):

                results.append({
                    "tensor": tensor,
                    "quantization": quant,
                    "rank": rank,
                    "layer": layer,
                    "mean_nmse_percent": value,

                    # Percentage deviation from the mean NMSE
                    # across all 16 layers in this profile.
                    # Positive values indicate above-average
                    # sensitivity; negative values indicate below.
                    "relative_sensitivity_percent": (
                        100 * (value / values.mean() - 1)
                    ),
                })

    return pd.DataFrame(results)


# ============================================================
# 5. LAYER DEPTH COMPARISON
# ============================================================

def analyze_layer_depth(df):
    """Compare reconstruction sensitivity across transformer depth.

    Divide the architecture into early, middle, and late layers.
    Evaluate individual workloads and their aggregate profiles,
    producing 48 depth-group measurements.
    """

    groups = {
        "Early": list(range(0, 5)),
        "Middle": list(range(5, 11)),
        "Late": list(range(11, 16)),
    }

    results = []

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            for task in TASKS + [None]:

                values = get_layer_values(
                    df, tensor, quant, task
                )

                for group, layers in groups.items():

                    results.append({
                        "tensor": tensor,
                        "quantization": quant,
                        "workload": task or "all_workloads",
                        "depth_group": group,
                        "layer_count": len(layers),

                        # Use the mean rather than the sum to
                        # account for unequal depth-group sizes.
                        "mean_nmse_percent": (
                            values.loc[layers].mean()
                        ),
                    })

    return pd.DataFrame(results)


# ============================================================
# 6. MAIN
# ============================================================

def main():
    """Perform all five statistical analyses and export their CSVs."""

    df = pd.read_csv(INPUT_CSV)

    analyses = {
        "workload_consistency": (
            analyze_workload_consistency(df)
        ),
        "precision_consistency": (
            analyze_precision_consistency(df)
        ),
        "tensor_consistency": (
            analyze_tensor_consistency(df)
        ),
        "layer_rankings": (
            analyze_layer_rankings(df)
        ),
        "layer_depth_comparison": (
            analyze_layer_depth(df)
        ),
    }

    for name, results in analyses.items():

        output_path = RESULTS_DIR / f"{name}.csv"

        results.to_csv(output_path, index=False)

        print(f"\n{'=' * 60}")
        print(name.upper())
        print("=" * 60)

        # Display only the top three layers in the terminal.
        # The CSV retains all 16 rankings per configuration.
        if name == "layer_rankings":
            print(
                results[
                    results["rank"] <= TOP_K
                ].to_string(index=False)
            )

        # Display aggregate depth results while retaining
        # individual workload measurements in the CSV.
        elif name == "layer_depth_comparison":
            print(
                results[
                    results["workload"] == "all_workloads"
                ].to_string(index=False)
            )

        else:
            print(results.to_string(index=False))

        print(f"\nSaved: {output_path}")

    print("\nStatistical analysis complete.")


if __name__ == "__main__":
    main()