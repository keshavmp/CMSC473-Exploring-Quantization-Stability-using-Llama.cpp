"""Aggregate downstream per-layer KV-cache KL divergence results.

Collect results from two experimental workload groups:

    Phase 5A — Local reconstruction sensitivity comparison:
        - ARC Easy
        - MathQA
        - MMLU College Computer Science

    Phase 5B — Weight quantization sensitivity comparison:
        - Chat (UltraChat)
        - Math (GSM8K)
        - Code (MBPP)

Each workload contains 16 transformer layers, two cache tensor
types (K and V), and two quantization formats (Q4_0 and Q8_0).
This produces 64 configurations per workload, 192 per phase,
and 384 across both phases.

Validate experimental results, extract KL statistics, calculate
relative layer sensitivity, and rank layers within each
workload/tensor/precision group.

Unlike local reconstruction sensitivity aggregation, this script
does not average measurements across individual prompts. Each KL
result already summarizes scored token positions in llama-perplexity.

Usage:
    python -m src.kv_layer_sensitivity.downstream_kl_divergence.aggregate_kv_layer_kl

Output:
    all_kl_results.csv
    phase5a_kl_results.csv
    phase5b_kl_results.csv

This script performs post-processing only, without model inference
or additional quantization experiments.
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. EXPERIMENTAL CONFIGURATION
# ============================================================

# Resolve the project root from the nested script directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
    / "kl"
)

OUTPUT_DIR = RESULTS_DIR / "aggregated"

# Phase 5A reuses prompts from the local reconstruction experiments.
# Phase 5B shares workload domains with the weight sensitivity experiments.
TASKS = {
    "phase5a": [
        "arc_easy",
        "mathqa",
        "mmlu_college_computer_science",
    ],
    "phase5b": [
        "chat",
        "math",
        "code",
    ],
}

# Each workload contains 16 x 2 x 2 = 64 configurations.
# F16 serves as the reference rather than an evaluated precision.
NUM_LAYERS = 16
TENSORS = ["k", "v"]
PRECISIONS = ["q4_0", "q8_0"]

# Experimental settings that must remain consistent across all
# mixed-precision evaluations. Layer, tensor, and quantization
# format are validated separately.
EXPECTED_SETTINGS = {
    "weight_quantization": "Q2_K",

    # Use an entirely F16 KV cache as the reference.
    "baseline_k": "f16",
    "baseline_v": "f16",

    "context_size": 512,
    "chunks": 2,

    "gpu_layers": 99,
    "flash_attention": True,
    "attention_rotation_disabled": True,

    # Preserve consistent KL divergence units and direction.
    "units": "nats",
    "direction": "F16 KV || mixed KV",
}


# ============================================================
# 2. LOAD AND VALIDATE EXPERIMENTAL RESULTS
# ============================================================

def aggregate_results():
    """Load and validate all 384 mixed-precision KL results.

    Check configuration completeness, experimental metadata,
    and finite KL statistics.

    Return a DataFrame with one row per
    phase/workload/layer/tensor/precision configuration.
    """

    rows = []

    for phase, tasks in TASKS.items():
        for task in tasks:

            # Enumerate expected configurations rather than discovering
            # available files, so missing results cannot be silently omitted.
            for layer, tensor, precision in product(
                range(NUM_LAYERS),
                TENSORS,
                PRECISIONS,
            ):

                # Match the directory structure used by run_kv_layer_kl.py.
                path = (
                    RESULTS_DIR
                    / phase
                    / "evaluations"
                    / task
                    / f"layer_{layer:02d}_{tensor}_{precision}"
                    / "kl.json"
                )

                if not path.exists():
                    raise FileNotFoundError(path)

                data = json.loads(
                    path.read_text(encoding="utf-8")
                )

                # Combine shared settings with configuration-specific
                # identifiers to detect inconsistent or misplaced results.
                expected = {
                    **EXPECTED_SETTINGS,
                    "phase": phase,
                    "task": task,
                    "layer": layer,
                    "tensor": tensor,
                    "quantization": precision,
                }

                for key, value in expected.items():
                    if data.get(key) != value:
                        raise ValueError(
                            f"{path}: unexpected {key}: "
                            f"{data.get(key)} != {value}"
                        )

                # KL statistics previously parsed from llama-perplexity.
                metrics = data["kl"]

                # Reject NaN and infinite values in required statistics.
                # Uncertainty is the uncertainty associated with the
                # mean KL estimate reported by llama-perplexity.
                for key in [
                    "mean", "median", "p95", "uncertainty"
                ]:
                    if not np.isfinite(metrics[key]):
                        raise ValueError(
                            f"Invalid {key} in {path}"
                        )

                rows.append({
                    "phase": phase,
                    "task": task,
                    "layer": layer,
                    "tensor": tensor,
                    "quantization": precision,

                    # Mean KL is the primary downstream sensitivity metric.
                    "mean_kl": metrics["mean"],
                    "median_kl": metrics["median"],
                    "p95_kl": metrics["p95"],
                    "uncertainty": metrics["uncertainty"],

                    # Runtime includes the full llama-perplexity evaluation,
                    # not just model inference computation.
                    "elapsed_seconds": data["elapsed_seconds"],
                    "context_size": data["context_size"],
                    "chunks": data["chunks"],

                    # Derive the expected number of scored token positions.
                    # The first half of each chunk is excluded from scoring,
                    # and the final position has no subsequent token.
                    #
                    # For two 512-token chunks:
                    #   2 * (512 - 1 - 256) = 510 scored positions.
                    #
                    # This count is derived from the recorded settings,
                    # not measured directly from the evaluation log.
                    "scored_tokens": (
                        data["chunks"]
                        * (
                            data["context_size"]
                            - 1
                            - data["context_size"] // 2
                        )
                    ),
                })

    df = pd.DataFrame(rows)

    # 2 phases x 3 workloads x 16 layers x 2 tensors x 2 precisions.
    expected_count = 384

    if len(df) != expected_count:
        raise ValueError(
            f"Expected {expected_count} rows, got {len(df)}"
        )

    return df


# ============================================================
# 3. NORMALIZE AND RANK LAYER SENSITIVITY
# ============================================================

def normalize_results(df):
    """Calculate relative sensitivity and layer rankings.

    Each phase/workload/tensor/precision group contains 16 layers.
    Express each layer's mean KL as a percentage deviation from
    its group mean and rank layers from most to least sensitive.

    Preserve the original raw KL measurements alongside the
    derived metrics without modifying the input DataFrame.
    """

    # Exclude layer index so comparisons are made across layers
    # while holding the remaining experimental variables fixed.
    group_columns = [
        "phase",
        "task",
        "tensor",
        "quantization",
    ]

    df = df.copy()

    # Broadcast each configuration group's mean to its 16 layer rows.
    df["group_mean_kl"] = (
        df.groupby(group_columns)["mean_kl"]
        .transform("mean")
    )

    # Nonpositive group means cannot provide a meaningful
    # denominator for percentage-based normalization.
    denominator = df["group_mean_kl"].where(
        df["group_mean_kl"] > 0
    )

    # Relative sensitivity is the percentage deviation from group mean:
    #
    #   100 * (layer_mean_kl - group_mean_kl) / group_mean_kl
    #
    # Positive values indicate above-average layer sensitivity;
    # negative values indicate below-average sensitivity.
    #
    # This supports comparison across configurations with different
    # raw KL magnitudes. It does not measure changes in model accuracy
    # or percentage changes in output probabilities.
    df["normalized_kl_percent"] = (
        (df["mean_kl"] - df["group_mean_kl"])
        / denominator
        * 100
    )

    # Rank 1 identifies the most sensitive layer.
    # Tied values receive average ranks, which is useful when
    # small Q8_0 KL measurements have identical reported values.
    df["sensitivity_rank"] = (
        df.groupby(group_columns)["mean_kl"]
        .rank(method="average", ascending=False)
    )

    return df


# ============================================================
# 4. EXPORT AGGREGATED DATASETS AND SANITY CHECKS
# ============================================================

def main():
    """Aggregate, normalize, and export downstream KL results.

    Save the complete dataset and separate phase-specific CSVs.
    Print diagnostic summaries for experimental coverage,
    KL magnitude, and normalization behavior.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = aggregate_results()
    df = normalize_results(df)

    df.to_csv(
        OUTPUT_DIR / "all_kl_results.csv",
        index=False,
    )

    # Each phase-specific dataset contains 192 configurations.
    # Phase 5A supports comparison with local reconstruction sensitivity.
    # Phase 5B supports comparison with weight quantization sensitivity.
    for phase in TASKS:

        phase_df = df[df["phase"] == phase]

        phase_df.to_csv(
            OUTPUT_DIR / f"{phase}_kl_results.csv",
            index=False,
        )

    # --------------------------------------------------------
    # Diagnostic 1: Experimental coverage
    # --------------------------------------------------------

    print(f"Total KL results: {len(df)}")

    # Each phase/workload combination should contain 64 results.
    print("\nResults per dataset:")
    print(df.groupby(["phase", "task"]).size())

    # --------------------------------------------------------
    # Diagnostic 2: Overall KL divergence magnitudes
    # --------------------------------------------------------

    # Each workload contains the same number of layers, giving
    # equal weight to layers and workloads within each phase.
    print("\nMean KL by tensor and precision:")
    print(
        df.groupby(
            ["phase", "tensor", "quantization"]
        )["mean_kl"].mean()
    )

    # --------------------------------------------------------
    # Diagnostic 3: Relative sensitivity normalization
    # --------------------------------------------------------

    # For groups with positive mean KL, normalized sensitivity
    # values should average to approximately zero.
    print("\nNormalization sanity check:")
    print(
        df.groupby(
            ["phase", "task", "tensor", "quantization"]
        )["normalized_kl_percent"]
        .mean()
        .round(6)
    )

    # --------------------------------------------------------
    # Diagnostic 4: Undefined normalized measurements
    # --------------------------------------------------------

    # NaN values can occur when group mean KL is nonpositive.
    # Ideally, no undefined normalized values should remain.
    print(
        "\nUndefined normalized values:",
        df["normalized_kl_percent"].isna().sum(),
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


# ============================================================
# 5. PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()