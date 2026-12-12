"""Analyze downstream per-layer KV-cache quantization sensitivity.

Analyze KL divergence results from two experimental workload groups:

    Phase 5A — Local reconstruction sensitivity comparison.
    Phase 5B — Weight quantization sensitivity comparison.

Perform six statistical analyses:

    1. Cross-workload consistency.
    2. Cross-precision consistency.
    3. K versus V rank consistency.
    4. Aggregate layer sensitivity rankings.
    5. Early, middle, and late layer sensitivity.
    6. K versus V absolute divergence magnitude.

Unlike local reconstruction analysis using NMSE, this script
measures sensitivity through changes in model output distributions.

Usage:
    python -m src.kv_layer_sensitivity.downstream_kl_divergence.analyze_kl_sensitivity

Output:
    Six statistical analysis CSV files per experimental phase,
    saved under the statistical_analysis directory.

This script performs post-processing only, without model inference.
"""

from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

# Resolve the repository root from the nested script directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Read aggregated CSVs rather than individual inference logs.
RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
    / "kl"
    / "aggregated"
)

OUTPUT_DIR = RESULTS_DIR / "statistical_analysis"

# Analyze the two workload groups independently.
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

# Each configuration quantizes one cache tensor at one layer.
TENSORS = ["k", "v"]
QUANT_TYPES = ["q4_0", "q8_0"]

N_LAYERS = 16
TOP_K = 3

# Raw KL is measured in nats; normalized KL is percentage deviation
# from the corresponding workload/tensor/precision group mean.
RAW_METRIC = "mean_kl"
NORMALIZED_METRIC = "normalized_kl_percent"

# Match the depth boundaries used in local reconstruction analysis.
DEPTH_GROUPS = {
    "Early": list(range(0, 5)),
    "Middle": list(range(5, 11)),
    "Late": list(range(11, 16)),
}


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_phase_results(phase):
    """Load and validate aggregated KL results for one experimental phase.

    Require exactly one result per workload, tensor, precision,
    and transformer layer configuration, with finite metric values.
    """

    input_csv = RESULTS_DIR / f"{phase}_kl_results.csv"

    df = pd.read_csv(input_csv)

    # Standardize configuration labels before validation.
    df["tensor"] = df["tensor"].str.lower()
    df["quantization"] = df["quantization"].str.lower()

    expected_tasks = set(PHASES[phase])

    if set(df["task"]) != expected_tasks:
        raise ValueError(
            f"Unexpected tasks in {phase}: "
            f"{set(df['task'])}"
        )

    # Three workloads x two tensors x two precisions x 16 layers
    # gives 192 configurations per phase.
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

    for task in expected_tasks:
        for tensor in TENSORS:
            for quant in QUANT_TYPES:

                subset = df[
                    (df["task"] == task)
                    & (df["tensor"] == tensor)
                    & (df["quantization"] == quant)
                ]

                # Check both row count and layer identities to detect
                # missing layers and duplicate configurations.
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
    """Return a sensitivity profile indexed by transformer layer.

    If task is None, average profiles across workloads.
    Normalized KL is the default to prevent workloads with larger
    raw KL magnitudes from dominating the aggregate profile.

    Request raw KL when comparing absolute output divergence.
    """

    subset = df[
        (df["tensor"] == tensor)
        & (df["quantization"] == quantization)
    ]

    if task is not None:
        subset = subset[subset["task"] == task]

    # Align all profiles by layer number before comparison.
    values = (
        subset.groupby("layer")[metric]
        .mean()
        .reindex(range(N_LAYERS))
    )

    # Reindexing introduces NaN values if layers are missing.
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(
            f"Invalid layer values: "
            f"{tensor}, {quantization}, {task}, {metric}"
        )

    return values


def spearman(a, b):
    """Calculate Spearman rank correlation between two profiles.

    Average ranks are assigned to ties. Correlation is undefined
    and returns NaN when either profile is constant.
    """

    # Pearson correlation applied to ranks measures agreement in
    # layer ordering rather than absolute KL magnitude.
    # +1 indicates agreement, -1 indicates opposing rankings,
    # and values near 0 indicate little monotonic agreement.
    return a.rank(method="average").corr(
        b.rank(method="average")
    )


def top_layers(values):
    """Return the TOP_K most sensitive transformer layers.

    For profiles indexed in ascending layer order, ties at the
    cutoff are resolved by lower layer number.
    """

    return set(
        values.nlargest(TOP_K, keep="first").index
    )


def compare_profiles(a, b):
    """Compare profiles using Spearman correlation and top-K overlap.

    Return rank correlation, overlap count, overlap percentage,
    and the identities of shared sensitive layers.
    """

    overlap = top_layers(a) & top_layers(b)

    # Spearman considers all layers; top-K overlap focuses on
    # the most sensitive layers.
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
    """Compare layer sensitivity rankings across workload pairs.

    Hold cache tensor and quantization precision fixed while
    comparing every unique workload pair within a phase.
    """

    results = []

    tasks = list(PHASES[phase])

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            # Three workloads produce three unique unordered pairs.
            for task_a, task_b in combinations(tasks, 2):

                a = get_layer_values(
                    df, tensor, quant, task_a
                )

                b = get_layer_values(
                    df, tensor, quant, task_b
                )

                results.append({
                    "phase": phase,
                    "tensor": tensor,
                    "quantization": quant,
                    "workload_a": task_a,
                    "workload_b": task_b,
                    **compare_profiles(a, b),
                })

    # Two tensors x two precisions x three pairs = 12 comparisons.
    return pd.DataFrame(results)


# ============================================================
# 2. CROSS-PRECISION CONSISTENCY
# ============================================================

def analyze_precision_consistency(df, phase):
    """Compare Q4_0 and Q8_0 layer sensitivity rankings.

    Evaluate each workload and the aggregate normalized profile
    independently while holding the cache tensor fixed.
    """

    results = []

    tasks = list(PHASES[phase])

    for tensor in TENSORS:

        # None selects the aggregate profile across workloads.
        for task in tasks + [None]:

            a = get_layer_values(
                df, tensor, "q4_0", task
            )

            b = get_layer_values(
                df, tensor, "q8_0", task
            )

            # Rank agreement does not imply that both precisions
            # introduce the same magnitude of output divergence.
            results.append({
                "phase": phase,
                "tensor": tensor,
                "workload": task or "all_workloads",
                **compare_profiles(a, b),
            })

    # Two tensors x four workload selections = eight comparisons.
    return pd.DataFrame(results)


# ============================================================
# 3. K VS V RANK CONSISTENCY
# ============================================================

def analyze_tensor_consistency(df, phase):
    """Compare K-cache and V-cache layer sensitivity rankings.

    Hold precision and workload fixed. This measures relative
    sensitivity agreement, not absolute KL magnitude.
    """

    results = []

    tasks = list(PHASES[phase])

    for quant in QUANT_TYPES:

        for task in tasks + [None]:

            a = get_layer_values(
                df, "k", quant, task
            )

            b = get_layer_values(
                df, "v", quant, task
            )

            # Low rank agreement suggests that sensitive layers
            # may differ between key and value caches.
            results.append({
                "phase": phase,
                "quantization": quant,
                "workload": task or "all_workloads",
                **compare_profiles(a, b),
            })

    # Two precisions x four workload selections = eight comparisons.
    return pd.DataFrame(results)


# ============================================================
# 4. AGGREGATE LAYER RANKINGS
# ============================================================

def analyze_layer_rankings(df, phase):
    """Rank all 16 layers by average normalized KL across workloads.

    Positive values indicate above-average relative sensitivity.
    Negative values indicate below-average relative sensitivity,
    not negative raw KL divergence.
    """

    results = []

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            values = get_layer_values(
                df, tensor, quant
            )

            # Stable sorting preserves layer order for tied values.
            ranked = values.sort_values(
                ascending=False,
                kind="stable",
            )

            # Rank 1 identifies the most sensitive layer.
            # Tied sensitivity values receive average ranks.
            ranks = values.rank(
                ascending=False,
                method="average",
            )

            for layer, value in ranked.items():

                results.append({
                    "phase": phase,
                    "tensor": tensor,
                    "quantization": quant,
                    "rank": ranks.loc[layer],
                    "layer": layer,
                    "normalized_kl_percent": value,
                })

    # Two tensors x two precisions x 16 layers = 64 ranking entries.
    return pd.DataFrame(results)


# ============================================================
# 5. EARLY VS MIDDLE VS LATE LAYERS
# ============================================================

def analyze_layer_depth(df, phase):
    """Compare average sensitivity across transformer depth groups.

    Early:  layers 0-4
    Middle: layers 5-10
    Late:   layers 11-15

    Report raw and normalized KL to distinguish absolute output
    divergence from relative layer sensitivity.
    """

    results = []

    tasks = list(PHASES[phase])

    for tensor in TENSORS:
        for quant in QUANT_TYPES:

            for task in tasks + [None]:

                raw = get_layer_values(
                    df, tensor, quant, task,
                    metric=RAW_METRIC,
                )

                normalized = get_layer_values(
                    df, tensor, quant, task,
                    metric=NORMALIZED_METRIC,
                )

                # Use means rather than sums because the middle
                # group contains six layers, while the early and
                # late groups contain five each.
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
    # x three depth groups = 48 entries per phase.
    return pd.DataFrame(results)


# ============================================================
# 6. K VS V ABSOLUTE SENSITIVITY
# ============================================================

def analyze_tensor_magnitude(df, phase):
    """Compare absolute K-cache and V-cache KL divergence.

    Calculate the ratio of mean K KL to mean V KL across all
    16 layers for each workload and precision.

    A ratio greater than 1 indicates greater average output
    divergence from K-cache quantization.

    Ratios are undefined for nonpositive denominators or
    negative numerators. Very small denominators can make
    ratios unstable.
    """

    results = []

    tasks = list(PHASES[phase])

    for quant in QUANT_TYPES:

        for task in tasks:

            # Use raw KL because separately normalized profiles
            # remove the magnitude difference being measured.
            k_values = get_layer_values(
                df, "k", quant, task,
                metric=RAW_METRIC,
            )

            v_values = get_layer_values(
                df, "v", quant, task,
                metric=RAW_METRIC,
            )

            mean_k = k_values.mean()
            mean_v = v_values.mean()

            # Calculate the ratio of layer means, not the mean
            # of individual layer ratios.
            ratio = (
                mean_k / mean_v
                if mean_v > 0 and mean_k >= 0
                else np.nan
            )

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

    # Two precisions x three workloads = six comparisons per phase.
    return pd.DataFrame(results)


# ============================================================
# 7. MAIN
# ============================================================

def main():
    """Execute all six analyses independently for both workload groups.

    Save CSV summaries without modifying the original experimental
    results, and print selected results for inspection.
    """

    for phase in PHASES:

        df = load_phase_results(phase)

        # Keep statistical outputs for each workload group separate.
        output_dir = OUTPUT_DIR / phase

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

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

        for name, results in analyses.items():

            output_path = output_dir / f"{name}.csv"

            # Save complete results before applying display filters.
            results.to_csv(
                output_path,
                index=False,
            )

            print(f"\n{name.upper()}\n")

            if name == "layer_rankings":

                # Display only layers with rank at most TOP_K.
                # Complete rankings remain available in the CSV.
                display = results[
                    results["rank"] <= TOP_K
                ]

            elif name == "layer_depth_comparison":

                # Display only aggregate workload depth comparisons.
                display = results[
                    results["workload"] == "all_workloads"
                ]

            else:
                display = results

            # Round terminal output without modifying saved values.
            print(
                display.round(6).to_string(index=False)
            )

            print(f"\nSaved: {output_path}")

    print("\nKL statistical analysis complete.")


if __name__ == "__main__":
    main()