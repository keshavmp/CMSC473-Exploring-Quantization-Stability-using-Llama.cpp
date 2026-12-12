"""Aggregate per-layer KV-cache reconstruction sensitivity results.

Combine sample-level reconstruction error measurements across
three benchmark workloads:

    - ARC Easy
    - MathQA
    - MMLU College Computer Science

Each workload contains 50 samples, with 64 measurements per sample
(16 layers x 2 tensor types x 2 quantization formats).

Validate and aggregate all 9,600 individual measurements into
192 workload-level sensitivity configurations.

Usage:
    python -m src.kv_layer_sensitivity.local_reconstruction.aggregate_kv_layer_sensitivity

Output:
    all_sample_results.csv:
        All 9,600 individual reconstruction error measurements.

    workload_summary.csv:
        192 aggregated workload-level sensitivity configurations.

These results support visualization, statistical sensitivity analysis,
and comparisons against downstream KL divergence.
"""

from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Resolve the project root from the nested script directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
)

WORKLOADS_DIR = RESULTS_DIR / "workloads"
OUTPUT_DIR = RESULTS_DIR / "aggregated"

TASKS = [
    "arc_easy",
    "mathqa",
    "mmlu_college_computer_science",
]

# Llama-3.2-1B contains 16 transformer layers.
# Each benchmark workload contributes 50 prompts.
N_LAYERS = 16
EXPECTED_SAMPLES = 50

# Uppercase tensor labels match the sample-level analysis output.
TENSOR_TYPES = ["K", "V"]
QUANT_TYPES = ["q8_0", "q4_0"]

# Enumerate all 64 expected layer/tensor/quantization configurations
# so missing or duplicate measurements can be detected.
EXPECTED_CONFIGS = set(
    product(
        range(N_LAYERS),
        TENSOR_TYPES,
        QUANT_TYPES,
    )
)

METRIC_COLUMNS = [
    "mse",
    "normalized_mse_percent",
    "max_absolute_error",
]


# ============================================================
# 2. VALIDATE INDIVIDUAL SAMPLE
# ============================================================

def validate_sample(df, csv_path):
    """Validate reconstruction error measurements for one sample.

    Require all necessary columns, exactly 64 unique experimental
    configurations, and finite, nonnegative reconstruction errors.

    Raise ValueError if validation fails. Include the source CSV
    path in error messages to identify invalid samples.
    """

    required_columns = {
        "layer",
        "tensor",
        "quantization",
        *METRIC_COLUMNS,
    }

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Missing required columns in {csv_path}"
        )

    if len(df) != len(EXPECTED_CONFIGS):
        raise ValueError(
            f"Expected 64 rows in {csv_path}, found {len(df)}"
        )

    actual_configs = set(
        df[
            ["layer", "tensor", "quantization"]
        ].itertuples(index=False, name=None)
    )

    # Combined with the row-count check, set equality detects
    # missing, unexpected, and duplicate configurations.
    if actual_configs != EXPECTED_CONFIGS:
        raise ValueError(
            f"Unexpected or duplicate configurations in {csv_path}"
        )

    metrics = df[METRIC_COLUMNS].to_numpy(dtype=float)

    # Reject invalid numerical results, including undefined NMSE
    # caused by division by zero during reconstruction analysis.
    if not np.isfinite(metrics).all():
        raise ValueError(
            f"Non-finite metric values in {csv_path}"
        )

    # MSE, NMSE, and maximum absolute error must be nonnegative.
    if (metrics < 0).any():
        raise ValueError(
            f"Negative error values in {csv_path}"
        )


# ============================================================
# 3. LOAD WORKLOAD RESULTS
# ============================================================

def load_workload(task_name):
    """Load and validate all 50 samples for one benchmark workload.

    Return a combined DataFrame containing 3,200 measurements
    (50 samples x 64 configurations), preserving the originating
    workload and sample identifiers.
    """

    task_dir = WORKLOADS_DIR / task_name

    # Expected structure:
    # workloads/<task>/sample_000/layer_reconstruction_errors.csv
    #
    # Sort zero-padded sample directories for deterministic ordering.
    csv_paths = sorted(
        task_dir.glob(
            "sample_*/layer_reconstruction_errors.csv"
        )
    )

    # Prevent incomplete workloads or preliminary smoke tests
    # from being included in the full experimental aggregation.
    if len(csv_paths) != EXPECTED_SAMPLES:
        raise ValueError(
            f"{task_name}: expected {EXPECTED_SAMPLES} "
            f"samples, found {len(csv_paths)}"
        )

    frames = []

    for csv_path in csv_paths:

        df = pd.read_csv(csv_path)

        validate_sample(df, csv_path)

        # Preserve traceability to the original workload and sample.
        df.insert(0, "workload", task_name)
        df.insert(1, "sample", csv_path.parent.name)

        frames.append(df)

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    print(
        f"{task_name}: "
        f"{len(csv_paths)} samples, "
        f"{len(combined)} measurements"
    )

    return combined


# ============================================================
# 4. AGGREGATE RESULTS
# ============================================================

def aggregate_results(combined):
    """Calculate workload-level reconstruction error statistics.

    Group measurements by workload, transformer layer, cache tensor
    type, and quantization format.

    Each group contains 50 sample-level measurements, producing
    192 aggregated configurations across the three workloads.

    Mean NMSE percentage is the primary local reconstruction
    sensitivity metric. Additional statistics describe variability
    and absolute reconstruction error.
    """

    summary = (

        # Hold workload, layer, tensor type, and precision fixed
        # while aggregating measurements across individual prompts.
        combined.groupby(
            [
                "workload",
                "layer",
                "tensor",
                "quantization",
            ]
        )

        .agg(

            # Every configuration should contain 50 observations.
            sample_count=(
                "normalized_mse_percent", "count"
            ),

            # Average sample-level NMSE percentages, giving each
            # prompt equal weight regardless of token count or
            # original tensor energy.
            #
            # This is not pooled NMSE across all tensor values.
            mean_nmse_percent=(
                "normalized_mse_percent", "mean"
            ),

            # Sample standard deviation uses an N - 1 denominator.
            std_nmse_percent=(
                "normalized_mse_percent", "std"
            ),

            median_nmse_percent=(
                "normalized_mse_percent", "median"
            ),

            min_nmse_percent=(
                "normalized_mse_percent", "min"
            ),

            max_nmse_percent=(
                "normalized_mse_percent", "max"
            ),

            # Retain unnormalized MSE to describe absolute
            # squared numerical distortion.
            mean_mse=(
                "mse", "mean"
            ),

            # Average the 50 sample-level maximum errors.
            # This is not the maximum error across the workload.
            mean_max_absolute_error=(
                "max_absolute_error", "mean"
            ),
        )

        .reset_index()
    )

    # Verify consistent sample counts across all aggregated groups.
    if not (
        summary["sample_count"] == EXPECTED_SAMPLES
    ).all():
        raise ValueError(
            "Unexpected sample count in aggregated results"
        )

    return summary


# ============================================================
# 5. MAIN
# ============================================================

def main():
    """Load, validate, aggregate, and export reconstruction results.

    Save both the complete sample-level dataset and the aggregated
    workload-level statistics for subsequent sensitivity analysis.
    """

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    frames = []

    for task in TASKS:
        frames.append(load_workload(task))

    # Combine 150 samples across three workloads, producing
    # 9,600 individual reconstruction error measurements.
    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    # Reduce the sample-level results to 192 configurations.
    summary = aggregate_results(combined)

    combined_path = (
        OUTPUT_DIR / "all_sample_results.csv"
    )

    summary_path = (
        OUTPUT_DIR / "workload_summary.csv"
    )

    combined.to_csv(
        combined_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    # Report final experimental coverage and output locations.
    print("\n" + "=" * 60)
    print("AGGREGATION COMPLETE")
    print("=" * 60)

    print(f"Workloads: {len(TASKS)}")
    print(f"Total samples: {len(TASKS) * EXPECTED_SAMPLES}")
    print(f"Total measurements: {len(combined)}")
    print(f"Aggregated configurations: {len(summary)}")

    print(f"\nCombined results: {combined_path}")
    print(f"Aggregated results: {summary_path}")


# ============================================================
# 6. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()