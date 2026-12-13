"""Generate plots for long-context KV-cache quantization experiments.

Visualize retrieval accuracy, server memory usage, evaluation time,
and inference throughput using the existing experiment summary CSV.

Usage:
    python -m src.kv_cache.plot_long_context
    python -m src.kv_cache.plot_long_context --input <csv_path>
    python -m src.kv_cache.plot_long_context --output-dir <path>

No model inference or benchmark execution is required.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import Config
from src.kv_cache.report_kv_cache_long_context import (
    sort_runs_by_cache_type,
    validate_table,
)


def plot_context(table: pd.DataFrame) -> str:
    """List the context lengths covered by the experiments."""

    contexts = sorted(
        table["context_length"].dropna().unique()
    )

    return "contexts: " + ", ".join(
        f"{int(value):,}"
        for value in contexts
    )


def save_metric_plot(
    table: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
    *,
    quality_axis: bool = False,
) -> None:
    """Plot a metric against context length for each cache precision."""

    plot_table = table.dropna(
        subset=[metric]
    ).copy()

    if plot_table.empty:
        print(
            f"Skipping {output_path.name}: "
            f"no values for {metric}"
        )
        return

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5)
    )

    markers = {
        "f16/f16": "o",
        "q8_0/q8_0": "s",
        "q4_0/q4_0": "^",
    }

    for cache_config, group in plot_table.groupby(
        "cache_config",
        sort=False,
    ):
        group = group.sort_values("context_length")

        marker_key = (
            cache_config.lower()
            .replace("k=", "")
            .replace("v=", "")
            .replace(" ", "")
        )

        ax.plot(
            group["context_length"],
            group[metric],
            marker=markers.get(marker_key, "o"),
            markersize=7,
            linewidth=2,
            label=cache_config,
        )

    ax.set_xlabel("Target input length (tokens)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.set_xticks(
        sorted(
            plot_table["context_length"].unique()
        )
    )

    ax.ticklabel_format(
        axis="x",
        style="plain",
    )

    ax.grid(True, alpha=0.3)

    ax.legend(
        title="KV-cache precision"
    )

    if quality_axis:
        ax.set_ylim(0, 1.05)

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def save_quality_memory_plot(
    table: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot retrieval accuracy against server RSS increase."""

    plot_table = table.dropna(
        subset=[
            "quality",
            "server_rss_increase_mb",
        ]
    ).copy()

    if plot_table.empty:
        print(
            "Skipping quality-vs-memory plot: "
            "no paired values"
        )
        return

    fig, ax = plt.subplots(
        figsize=(8.5, 5.5)
    )

    for cache_config, group in plot_table.groupby(
        "cache_config",
        sort=False,
    ):
        ax.scatter(
            group["server_rss_increase_mb"],
            group["quality"],
            s=75,
            label=cache_config,
        )

        # Label each observation with its target context length.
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
        "llama-server RSS increase (MB)"
    )

    ax.set_ylabel(
        "NIAH retrieval accuracy"
    )

    ax.set_title(
        "Retrieval accuracy vs. "
        "server memory increase"
    )

    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    ax.legend(
        title="KV-cache precision"
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def main() -> None:
    """Load validated experiment results and generate all eight plots."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate long-context KV-cache "
            "quantization plots."
        )
    )

    parser.add_argument(
        "--input",
        type=Path,
        help="Path to the long-context summary CSV",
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
        / "task15_long_context_results"
        / "statistics"
        / "task15_long_context_summary.csv"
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

    # Reuse the reporting script's ordering and validation logic.
    table = sort_runs_by_cache_type(table)

    try:
        validate_table(table)
    except ValueError as error:
        parser.error(str(error))

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Retrieval accuracy.
    save_metric_plot(
        table,
        "quality",
        "NIAH retrieval accuracy",
        (
            "Retrieval accuracy vs. context length "
            f"({plot_context(table)})"
        ),
        plots_dir / "quality_vs_context.png",
        quality_axis=True,
    )

    # Baseline server RSS.
    save_metric_plot(
        table,
        "baseline_server_rss_mb",
        "Baseline llama-server RSS (MB)",
        (
            "Baseline server memory vs. context length "
            f"({plot_context(table)})"
        ),
        plots_dir / "baseline_rss_vs_context.png",
    )

    # Server RSS increase.
    save_metric_plot(
        table,
        "server_rss_increase_mb",
        "llama-server RSS increase (MB)",
        (
            "Server memory increase vs. context length "
            f"({plot_context(table)})"
        ),
        plots_dir / "rss_increase_vs_context.png",
    )

    # Evaluation time.
    save_metric_plot(
        table,
        "evaluation_seconds",
        "Evaluation time (seconds)",
        (
            "Evaluation time vs. context length "
            f"({plot_context(table)})"
        ),
        plots_dir / "evaluation_time_vs_context.png",
    )

    # Total elapsed time.
    save_metric_plot(
        table,
        "elapsed_seconds",
        "Total elapsed time (seconds)",
        (
            "Total elapsed time vs. context length "
            f"({plot_context(table)})"
        ),
        plots_dir / "elapsed_time_vs_context.png",
    )

    # Prompt processing throughput.
    save_metric_plot(
        table,
        "prompt_tokens_per_second",
        "Prompt processing throughput (tokens/second)",
        (
            "Prompt throughput vs. context length "
            f"({plot_context(table)})"
        ),
        plots_dir / "prompt_throughput_vs_context.png",
    )

    # Generation throughput.
    save_metric_plot(
        table,
        "generation_tokens_per_second",
        "Generation throughput (tokens/second)",
        (
            "Generation throughput vs. context length "
            f"({plot_context(table)})"
        ),
        plots_dir / "generation_throughput_vs_context.png",
    )

    # Accuracy-memory trade-off.
    save_quality_memory_plot(
        table,
        plots_dir / "quality_vs_rss_increase.png",
    )

    print(
        f"Long-context plots saved in: {plots_dir}"
    )


if __name__ == "__main__":
    main()