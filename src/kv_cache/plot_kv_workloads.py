"""Generate plots for workload-based KV-cache quantization experiments.

Visualize benchmark quality, prompt processing throughput, and peak
server RSS increase using existing experiment summary CSV files.

Usage:
    python -m src.kv_cache.plot_kv_workloads
    python -m src.kv_cache.plot_kv_workloads --input <csv_path>
    python -m src.kv_cache.plot_kv_workloads --input <csv_path> --output-dir <path>

By default, discover workload summary CSVs under the configured
KV-cache results directory and generate plots for each separately.

No model inference or benchmark execution is required.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import Config
from src.kv_cache.report_kv_cache_workload import (
    sort_runs_by_cache_type,
)


def plot_context(table: pd.DataFrame) -> str:
    """Describe the backend and sample count for plot titles."""

    backends = table["backend"].dropna().unique()
    samples = table["sample_limit"].dropna().unique()

    backend_label = (
        str(backends[0]).upper()
        if len(backends) == 1
        else "Mixed backends"
    )

    sample_label = (
        f"{int(samples[0])} samples"
        if len(samples) == 1
        else "Mixed sample counts"
    )

    return f"{backend_label} | {sample_label}"


def save_task_quality_plot(
    table: pd.DataFrame,
    task: str,
    path: Path,
) -> None:
    """Plot quality scores for one benchmark across cache configurations."""

    column = f"{task}_quality"

    if column not in table.columns:
        return

    plot_data = table[["run", column]].dropna()

    if plot_data.empty:
        print(
            f"Skipping quality plot for {task}: "
            "no values available."
        )
        return

    ax = plot_data.plot(
        x="run",
        y=column,
        kind="bar",
        figsize=(max(8, len(plot_data) * 0.7), 5),
        legend=False,
    )

    ax.set_ylabel("Quality score (0–1)")
    ax.set_xlabel("Run")
    ax.set_title(
        f"Quality: {task} ({plot_context(table)})"
    )

    # Use a fixed quality axis to avoid exaggerating small differences.
    ax.set_ylim(0, 1)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(ax.figure)

    print(f"Saved: {path}")


def save_metric_plot(
    table: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    path: Path,
) -> None:
    """Create a bar chart for a performance or memory metric."""

    if metric not in table.columns:
        return

    plot_data = table[["run", metric]].dropna()

    if plot_data.empty:
        print(f"Skipping {title}: no values available.")
        return

    ax = plot_data.plot(
        x="run",
        y=metric,
        kind="bar",
        figsize=(max(10, len(plot_data) * 0.6), 5),
        legend=False,
    )

    ax.set_ylabel(ylabel)
    ax.set_xlabel("Run")
    ax.set_title(title)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(ax.figure)

    print(f"Saved: {path}")


def generate_plots(
    table: pd.DataFrame,
    plots_dir: Path,
) -> None:
    """Generate quality, throughput, and memory plots for each benchmark."""

    quality_columns = [
        column
        for column in table.columns
        if column.endswith("_quality")
    ]

    for column in quality_columns:
        task = column.removesuffix("_quality")

        # Only include runs that evaluated this benchmark.
        task_table = table[table[column].notna()].copy()
        task_table = sort_runs_by_cache_type(task_table)

        if task_table.empty:
            continue

        task_dir = plots_dir / task
        task_dir.mkdir(parents=True, exist_ok=True)

        save_task_quality_plot(
            task_table,
            task,
            task_dir / "quality.png",
        )

        save_metric_plot(
            task_table,
            "prompt_tokens_per_second",
            "Prompt tokens/second",
            f"Prompt throughput: {task} ({plot_context(task_table)})",
            task_dir / "prompt_throughput.png",
        )

        save_metric_plot(
            task_table,
            "peak_rss_delta_mb",
            "Peak RSS increase (MB)",
            f"Peak memory increase: {task} ({plot_context(task_table)})",
            task_dir / "peak_rss_delta.png",
        )


def main() -> None:
    """Load existing workload summaries and regenerate their plots."""

    parser = argparse.ArgumentParser(
        description="Generate workload-based KV-cache quantization plots."
    )

    parser.add_argument(
        "--input",
        type=Path,
        help="Path to a specific workload summary CSV",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for a specific workload summary",
    )

    args = parser.parse_args()

    cfg = Config(results_group="kv_cache")

    results_dir = (
        Path(cfg.results_dir)
        / "task21_kv_workloads"
    )

    if args.input is not None:
        input_files = [args.input]
    else:
        input_files = sorted(
            results_dir.rglob("kv_cache_workload_summary.csv")
        )

    if not input_files:
        parser.error(
            f"No workload summary CSV files found in {results_dir}"
        )

    # Avoid overwriting plots from different experimental groups.
    if args.output_dir is not None and len(input_files) > 1:
        parser.error(
            "--output-dir requires a single workload summary. "
            "Use --input to select one."
        )

    for input_path in input_files:
        if not input_path.is_file():
            parser.error(
                f"Summary CSV not found: {input_path}"
            )

        table = pd.read_csv(input_path)

        if table.empty:
            print(f"Skipping empty summary: {input_path}")
            continue

        plots_dir = (
            args.output_dir
            or input_path.parent / "plots"
        )

        print(f"\nReading: {input_path}")

        generate_plots(table, plots_dir)

        print(f"Workload plots saved in: {plots_dir}")


if __name__ == "__main__":
    main()