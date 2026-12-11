# Compare weight and KV-cache sensitivity using saved layer measurements.
# Run python -m src.analysis.weight_kv_comparison

import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"

# P1 input files
WEIGHT_LOCAL = RESULTS_DIR / "weight_quantization/published/block_summary.csv"
WEIGHT_TENSOR = RESULTS_DIR / "weight_quantization/published/tensor_type_summary.csv"
WEIGHT_KL = (
    RESULTS_DIR
    / "weight_sensitivity/Block_Sensitivity_Differences/block_sensitivity_summary.csv"
)

# P3 input files
KV_LOCAL = (
    RESULTS_DIR
    / "kv_layer_sensitivity/task31_kv_layer_sensitivity/aggregated/workload_summary.csv"
)
KV_KL = (
    RESULTS_DIR
    / "kv_layer_sensitivity/task31_kv_layer_sensitivity/kl/aggregated/phase5b_kl_results.csv"
)

OUTPUT_DIR = RESULTS_DIR / "analysis/task35_weight_kv_comparison"

NUM_LAYERS = 16
LAYERS = list(range(NUM_LAYERS))

PRECISION_MAP = {
    "Q4": "q4_0",
    "Q8": "q8_0",
}

DOMAINS = ["chat", "math", "code"]


def get_layer_values(df, layer_column, metric):
    """Extract and validate a complete 16-layer sensitivity profile."""

    values = (
        df.groupby(layer_column)[metric]
        .mean()
        .reindex(LAYERS)
    )

    if values.isna().any():
        raise ValueError("Missing layer sensitivity measurements.")

    return values


def normalize(values):
    """Calculate percentage deviation from the profile mean."""

    mean = values.mean()

    if mean == 0:
        raise ValueError("Cannot normalize a zero-mean profile.")

    return 100 * (values / mean - 1)


def compare_profiles(weight_values, kv_values, comparison, precision,
                     tensor, domain):
    """Compare weight and KV sensitivity rankings."""

    weight_rank = weight_values.rank(ascending=False)
    kv_rank = kv_values.rank(ascending=False)

    # Spearman correlation is Pearson correlation of ranks.
    spearman = weight_rank.corr(kv_rank)

    statistics = {
        "comparison": comparison,
        "precision": precision,
        "tensor": tensor,
        "domain": domain,
        "spearman": spearman,
        "mean_absolute_rank_difference": (
            weight_rank - kv_rank
        ).abs().mean(),
    }

    # Identify overlap among the most sensitive layers.
    for k in [3, 5]:
        weight_top = set(weight_values.nlargest(k).index)
        kv_top = set(kv_values.nlargest(k).index)

        shared = weight_top & kv_top

        statistics[f"top_{k}_overlap"] = len(shared)
        statistics[f"top_{k}_overlap_percent"] = (
            100 * len(shared) / k
        )
        statistics[f"top_{k}_shared_layers"] = ",".join(
            map(str, sorted(shared))
        )

    # Identify layers that are relatively insensitive to both.
    weight_bottom = set(weight_values.nsmallest(3).index)
    kv_bottom = set(kv_values.nsmallest(3).index)

    shared_bottom = weight_bottom & kv_bottom

    statistics["bottom_3_overlap"] = len(shared_bottom)
    statistics["bottom_3_shared_layers"] = ",".join(
        map(str, sorted(shared_bottom))
    )

    # Retain individual layer measurements for plotting.
    layer_results = pd.DataFrame({
        "layer": LAYERS,
        "weight_sensitivity": weight_values.values,
        "kv_sensitivity": kv_values.values,
        "weight_normalized": normalize(weight_values).values,
        "kv_normalized": normalize(kv_values).values,
        "weight_rank": weight_rank.values,
        "kv_rank": kv_rank.values,
        "rank_difference": (weight_rank - kv_rank).values,
        "absolute_rank_difference": (
            weight_rank - kv_rank
        ).abs().values,
    })

    layer_results["comparison"] = comparison
    layer_results["precision"] = precision
    layer_results["tensor"] = tensor
    layer_results["domain"] = domain

    return statistics, layer_results


def compare_local_error():
    """Compare P1 weight error against P3 Phase 3 KV NMSE."""

    weight_df = pd.read_csv(WEIGHT_LOCAL)
    kv_df = pd.read_csv(KV_LOCAL)

    statistics = []
    layer_results = []

    for weight_precision, kv_precision in PRECISION_MAP.items():

        weight_subset = weight_df[
            weight_df["precision"] == weight_precision
        ]

        weight_values = get_layer_values(
            weight_subset,
            "layer",
            "relative_error_pct",
        )

        for tensor in ["K", "V"]:

            kv_subset = kv_df[
                (kv_df["quantization"] == kv_precision)
                & (kv_df["tensor"] == tensor)
            ]

            # Average normalized profiles across workloads,
            # giving each workload equal influence.
            workload_profiles = []

            for _, workload_df in kv_subset.groupby("workload"):
                values = get_layer_values(
                    workload_df,
                    "layer",
                    "mean_nmse_percent",
                )

                workload_profiles.append(values / values.mean())

            kv_values = pd.concat(
                workload_profiles, axis=1
            ).mean(axis=1)

            stats, layers = compare_profiles(
                weight_values,
                kv_values,
                comparison="local_error",
                precision=weight_precision,
                tensor=tensor,
                domain="aggregate",
            )

            statistics.append(stats)
            layer_results.append(layers)

    return statistics, layer_results


def compare_kl():
    """Compare P1 individual-block KL against P3 Phase 5B KL."""

    weight_df = pd.read_csv(WEIGHT_KL)
    kv_df = pd.read_csv(KV_KL)

    statistics = []
    layer_results = []

    # Q4 is the shared nominal precision in both KL experiments.
    for domain in DOMAINS:

        weight_subset = weight_df[
            (weight_df["level"] == "q4_k")
            & (weight_df["domain"] == domain)
        ]

        weight_values = get_layer_values(
            weight_subset,
            "block",
            "sensitivity",
        )

        for tensor in ["K", "V"]:

            kv_subset = kv_df[
                (kv_df["quantization"] == "q4_0")
                & (kv_df["tensor"] == tensor.lower())
                & (kv_df["task"] == domain)
            ]

            kv_values = get_layer_values(
                kv_subset,
                "layer",
                "mean_kl",
            )

            stats, layers = compare_profiles(
                weight_values,
                kv_values,
                comparison="kl",
                precision="Q4",
                tensor=tensor,
                domain=domain,
            )

            statistics.append(stats)
            layer_results.append(layers)

    return statistics, layer_results


def compare_tensor_sensitivity():
    """Compare K/V projection weight error with K/V cache error."""

    weight_df = pd.read_csv(WEIGHT_TENSOR)
    kv_df = pd.read_csv(KV_LOCAL)

    results = []

    for weight_precision, kv_precision in PRECISION_MAP.items():

        weight_subset = weight_df[
            weight_df["precision"] == weight_precision
        ]

        kv_subset = kv_df[
            kv_df["quantization"] == kv_precision
        ]

        weight_k = weight_subset[
            weight_subset["tensor_type"] == "attn_k"
        ]["relative_error_pct"].iloc[0]

        weight_v = weight_subset[
            weight_subset["tensor_type"] == "attn_v"
        ]["relative_error_pct"].iloc[0]

        kv_k = kv_subset[
            kv_subset["tensor"] == "K"
        ]["mean_nmse_percent"].mean()

        kv_v = kv_subset[
            kv_subset["tensor"] == "V"
        ]["mean_nmse_percent"].mean()

        results.append({
            "precision": weight_precision,
            "weight_k_error_percent": weight_k,
            "weight_v_error_percent": weight_v,
            "weight_v_to_k_ratio": weight_v / weight_k,
            "kv_k_nmse_percent": kv_k,
            "kv_v_nmse_percent": kv_v,
            "kv_v_to_k_ratio": kv_v / kv_k,
            "weight_more_sensitive": (
                "K" if weight_k > weight_v else "V"
            ),
            "kv_more_sensitive": (
                "K" if kv_k > kv_v else "V"
            ),
            "ordering_agreement": (
                (weight_k > weight_v) == (kv_k > kv_v)
            ),
        })

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "tensor_sensitivity_comparison.csv",
        index=False,
    )

    print("\nK vs. V tensor sensitivity comparison:\n")
    print(results_df.to_string(index=False))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    local_stats, local_layers = compare_local_error()
    kl_stats, kl_layers = compare_kl()

    statistics = pd.DataFrame(local_stats + kl_stats)

    layer_results = pd.concat(
        local_layers + kl_layers,
        ignore_index=True,
    )

    statistics.to_csv(
        OUTPUT_DIR / "comparison_statistics.csv",
        index=False,
    )

    layer_results.to_csv(
        OUTPUT_DIR / "layer_comparisons.csv",
        index=False,
    )

    print("\nWeight vs. KV sensitivity comparisons:\n")

    print(statistics[
        [
            "comparison",
            "precision",
            "tensor",
            "domain",
            "spearman",
            "top_3_overlap",
            "top_5_overlap",
            "mean_absolute_rank_difference",
        ]
    ].to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_DIR}")
    compare_tensor_sensitivity()


if __name__ == "__main__":
    main()
