"""Generate plots for long-context key-cache quantization sensitivity.

Compare F16, Q8_0, and Q4_0 key-cache precision while holding the
value cache at F16. Visualize retrieval accuracy, observed server
memory usage, throughput, and context-matched baseline comparisons.

Usage:
    python -m src.kv_cache.plot_k_sweep
    python -m src.kv_cache.plot_k_sweep --input <csv_path>
    python -m src.kv_cache.plot_k_sweep --output-dir <path>

Uses existing summary results without rerunning experiments.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import Config
from src.kv_cache.report_k_sweep import (
    CONFIG_LABELS,
    MARKERS,
    sort_runs,
)


def plot_context(table: pd.DataFrame) -> str:
    """Format the tested context lengths for chart titles."""

    contexts = sorted(
        table["context_length"].dropna().unique()
    )

    return "contexts: " + ", ".join(
        f"{int(value):,}" for value in contexts
    )


def save_metric_plot(
    table: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
    *,
    zero_line: bool = False,
    quality_axis: bool = False,
) -> None:
    """Plot a metric against context length for each cache configuration.

    zero_line adds a reference for baseline-relative metrics.
    quality_axis constrains the vertical axis to the accuracy range.
    """

    plot_table = table.dropna(
        subset=[metric]
    ).copy()

    if plot_table.empty:
        print(
            f"Skipping {output_path.name}: "
            f"no values for {metric}"
        )
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    for (k_type, v_type), group in plot_table.groupby(
        ["k_type", "v_type"], sort=False
    ):
        group = group.sort_values("context_length")
        config = (k_type, v_type)

        ax.plot(
            group["context_length"],
            group[metric],
            marker=MARKERS.get(config, "o"),
            markersize=7,
            linewidth=2,
            label=CONFIG_LABELS.get(
                config,
                f"K={k_type} / V={v_type}",
            ),
        )

    ax.set_xlabel("Target input length (tokens)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.set_xticks(
        sorted(plot_table["context_length"].unique())
    )

    ax.ticklabel_format(axis="x", style="plain")
    ax.grid(True, alpha=0.3)
    ax.legend(title="K-cache configuration")

    if quality_axis:
        ax.set_ylim(0, 1.05)

    # Zero indicates no change relative to the F16/F16 baseline.
    if zero_line:
        ax.axhline(
            0,
            linewidth=1,
            linestyle="--",
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    print(f"Saved: {output_path}")


def save_quality_memory_plot(
    table: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot retrieval accuracy against observed server RSS increase."""

    plot_table = table.dropna(
        subset=["quality", "server_rss_increase_mb"]
    ).copy()

    if plot_table.empty:
        print(
            "Skipping accuracy-vs-memory plot: "
            "no paired values"
        )
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    for (k_type, v_type), group in plot_table.groupby(
        ["k_type", "v_type"], sort=False
    ):
        config = (k_type, v_type)

        ax.scatter(
            group["server_rss_increase_mb"],
            group["quality"],
            s=75,
            marker=MARKERS.get(config, "o"),
            label=CONFIG_LABELS.get(
                config,
                f"K={k_type} / V={v_type}",
            ),
        )

        # Annotate each observation with its target context length.
        for _, row in group.iterrows():
            ax.annotate(
                f'{int(row["context_length"]):,}',
                (
                    row["server_rss_increase_mb"],
                    row["quality"],
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

    ax.set_xlabel(
        "Observed llama-server RSS increase (MB)"
    )

    ax.set_ylabel("NIAH retrieval accuracy")

    ax.set_title(
        "Retrieval accuracy vs. observed server RSS increase"
    )

    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(title="K/V-cache configuration")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    print(f"Saved: {output_path}")


def main() -> None:
    """Load the key-cache sensitivity summary and generate eight plots."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate long-context key-cache "
            "quantization sensitivity plots."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        help="Path to the key-cache sensitivity summary CSV",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for generated plots",
    )

    args = parser.parse_args()

    cfg = Config(results_group="kv_cache")

    input_path = (
        args.input
        or Path(cfg.results_dir)
        / "task27_k_sweep"
        / "long_context"
        / "task27_long_context_summary.csv"
    )

    plots_dir = (
        args.output_dir
        or input_path.parent / "plots"
    )

    if not input_path.is_file():
        parser.error(
            f"Summary CSV not found: {input_path}"
        )

    table = pd.read_csv(input_path)

    if table.empty:
        parser.error(
            f"No experiment results in {input_path}"
        )

    table = sort_runs(table)

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    contexts = plot_context(table)

    # Retrieval accuracy.
    save_metric_plot(
        table,
        "quality",
        "NIAH retrieval accuracy",
        f"Retrieval accuracy vs. context length ({contexts})",
        plots_dir / "accuracy_vs_context.png",
        quality_axis=True,
    )

    # Accuracy difference from the context-matched F16 baseline.
    save_metric_plot(
        table,
        "accuracy_delta_from_baseline",
        "Accuracy difference from F16/F16 (absolute points)",
        (
            "Accuracy difference from baseline "
            f"vs. context length ({contexts})"
        ),
        plots_dir / "accuracy_delta_vs_context.png",
        zero_line=True,
    )

    # Observed process RSS increase, not theoretical KV-cache size.
    save_metric_plot(
        table,
        "server_rss_increase_mb",
        "Observed llama-server RSS increase (MB)",
        (
            "Server RSS increase "
            f"vs. context length ({contexts})"
        ),
        plots_dir / "rss_increase_vs_context.png",
    )

    # Percentage RSS savings relative to the context-matched baseline.
    save_metric_plot(
        table,
        "rss_savings_percent_from_baseline",
        "Observed server RSS savings vs. F16/F16 (%)",
        (
            "RSS savings vs. baseline "
            f"by context length ({contexts})"
        ),
        plots_dir / "rss_savings_vs_context.png",
        zero_line=True,
    )

    # Prompt processing throughput.
    save_metric_plot(
        table,
        "prompt_tokens_per_second",
        "Prompt processing throughput (tokens/second)",
        (
            "Prompt throughput "
            f"vs. context length ({contexts})"
        ),
        plots_dir / "prompt_throughput_vs_context.png",
    )

    # Generation throughput.
    save_metric_plot(
        table,
        "generation_tokens_per_second",
        "Generation throughput (tokens/second)",
        (
            "Generation throughput "
            f"vs. context length ({contexts})"
        ),
        plots_dir / "generation_throughput_vs_context.png",
    )

    # Evaluation time.
    save_metric_plot(
        table,
        "evaluation_seconds",
        "Evaluation time (seconds)",
        (
            "Evaluation time "
            f"vs. context length ({contexts})"
        ),
        plots_dir / "evaluation_time_vs_context.png",
    )

    # Accuracy-memory trade-off.
    save_quality_memory_plot(
        table,
        plots_dir / "accuracy_vs_rss_increase.png",
    )

    print(
        f"Key-cache sensitivity plots saved in: {plots_dir}"
    )


if __name__ == "__main__":
    main()