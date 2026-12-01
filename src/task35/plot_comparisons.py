import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results/task35_weight_kv_comparison"

STATISTICS_FILE = RESULTS_DIR / "comparison_statistics.csv"
LAYERS_FILE = RESULTS_DIR / "layer_comparisons.csv"


def save_plot(fig, filename):
    """Save and close a figure."""
    fig.savefig(
        RESULTS_DIR / filename,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)
    print(f"Saved {filename}")


def get_profile(df, comparison, precision, tensor, domain, metric):
    """Extract a sensitivity profile ordered by layer."""

    subset = df[
        (df["comparison"] == comparison)
        & (df["precision"] == precision)
        & (df["tensor"] == tensor)
        & (df["domain"] == domain)
    ].sort_values("layer")

    return subset[metric].to_numpy()


def plot_heatmap(matrix, labels, title, filename):
    """Plot normalized layer sensitivity with a zero-centered scale."""

    matrix = np.asarray(matrix)

    fig, ax = plt.subplots(
        figsize=(len(labels) * 1.5 + 2, 9)
    )

    norm = TwoSlopeNorm(
        vmin=min(matrix.min(), -1),
        vcenter=0,
        vmax=max(matrix.max(), 1),
    )

    im = ax.imshow(
        matrix,
        cmap="RdBu_r",
        norm=norm,
        aspect="auto",
    )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(range(16))
    ax.set_ylabel("Transformer layer")
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]

            ax.text(
                j, i,
                f"{value:+.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if abs(norm(value) - 0.5) > 0.3
                    else "black"
                ),
            )

    fig.colorbar(
        im,
        ax=ax,
        label="Deviation from profile mean (%)",
    )

    fig.tight_layout()
    save_plot(fig, filename)


def plot_local_error(df):
    """Compare weight and KV reconstruction sensitivity."""

    profiles = []
    labels = []

    for precision in ["Q4", "Q8"]:

        profiles.append(get_profile(
            df, "local_error", precision,
            "K", "aggregate", "weight_normalized"
        ))
        labels.append(f"Weight\n{precision}")

        for tensor in ["K", "V"]:
            profiles.append(get_profile(
                df, "local_error", precision,
                tensor, "aggregate", "kv_normalized"
            ))
            labels.append(f"{tensor}-cache\n{precision}")

    plot_heatmap(
        np.column_stack(profiles),
        labels,
        "Weight vs. KV Local Reconstruction Sensitivity",
        "01_local_error_comparison.png",
    )


def plot_kl(df):
    """Compare downstream KL sensitivity across domains."""

    profiles = []
    labels = []

    for domain in ["chat", "math", "code"]:

        profiles.append(get_profile(
            df, "kl", "Q4",
            "K", domain, "weight_normalized"
        ))
        labels.append(f"Weight\n{domain}")

        for tensor in ["K", "V"]:
            profiles.append(get_profile(
                df, "kl", "Q4",
                tensor, domain, "kv_normalized"
            ))
            labels.append(f"{tensor}-cache\n{domain}")

    plot_heatmap(
        np.column_stack(profiles),
        labels,
        "Weight vs. KV Downstream KL Sensitivity (Q4)",
        "02_kl_comparison.png",
    )


def get_comparison_label(row):
    """Construct readable comparison labels."""

    if row["comparison"] == "local_error":
        return f"Local {row['precision']} {row['tensor']}"

    return f"KL {row['domain']} {row['tensor']}"


def plot_correlations(df):
    """Visualize Spearman rank correlations."""

    labels = df.apply(get_comparison_label, axis=1)
    values = df["spearman"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [
        "steelblue" if tensor == "K" else "seagreen"
        for tensor in df["tensor"]
    ]

    bars = ax.barh(labels, values, color=colors)

    ax.bar_label(bars, fmt="%.3f", padding=4)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman rank correlation")
    ax.set_title("Weight vs. KV Layer Sensitivity Correlation")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    save_plot(fig, "03_spearman_correlations.png")


def plot_overlap(df):
    """Visualize shared sensitive and insensitive layers."""

    labels = df.apply(get_comparison_label, axis=1)
    x = np.arange(len(df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))

    for offset, column, label in [
        (-width, "top_3_overlap_percent", "Top 3"),
        (0, "top_5_overlap_percent", "Top 5"),
        (width, "bottom_3_overlap", "Bottom 3"),
    ]:
        values = df[column]

        if column == "bottom_3_overlap":
            values = 100 * values / 3

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=label,
        )

        ax.bar_label(bars, fmt="%.0f", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylim(0, 115)
    ax.set_ylabel("Shared layers (%)")
    ax.set_title("Weight vs. KV Sensitivity Ranking Overlap")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    save_plot(fig, "04_layer_overlap.png")


def main():
    statistics = pd.read_csv(STATISTICS_FILE)
    layers = pd.read_csv(LAYERS_FILE)

    plot_local_error(layers)
    plot_kl(layers)
    plot_correlations(statistics)
    plot_overlap(statistics)

    print("\nTask 35 plots complete.")


if __name__ == "__main__":
    main()