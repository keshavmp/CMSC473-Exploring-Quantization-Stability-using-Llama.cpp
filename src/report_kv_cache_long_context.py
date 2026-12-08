
"""Generate the Task 15 long-context retrieval summary table and graphs.

Task 15 evaluates the needle-in-a-haystack (NIAH) benchmark across
three context lengths and three symmetric KV-cache configurations:

    F16/F16
    Q8_0/Q8_0
    Q4_0/Q4_0

Only completed 50-sample runs are included.
Mixed-precision configurations belong to Task 27.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

try:
    from src.config import Config
except ModuleNotFoundError:
    from config import Config


CACHE_ORDER = {
    "f16": 0,
    "q8_0": 1,
    "q4_0": 2,
}

TASK15_CONTEXTS = [4096, 8192, 16384]
TASK15_CACHE_TYPES = ["f16", "q8_0", "q4_0"]
TASK15_SAMPLE_LIMIT = 50

EXPECTED_CONFIGS = {
    (cache_type, cache_type, context)
    for cache_type in TASK15_CACHE_TYPES
    for context in TASK15_CONTEXTS
}


def find_result_files(results_dir: Path) -> list[Path]:
    """Find experiment JSON files, excluding per-question samples."""
    return sorted(
        path
        for path in results_dir.rglob("*.json")
        if not path.name.endswith("_samples.json")
    )


def as_number(value) -> float | None:
    """Convert a JSON value to a finite float."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def get_quality(data: dict, context_length: int) -> float | None:
    """Get the NIAH score for the target input length."""

    results = (
        data.get("evaluation", {})
        .get("results", {})
        .get("niah_single_1", {})
    )

    if not isinstance(results, dict):
        return None

    score = as_number(
        results.get(f"{context_length},none")
    )

    # A negative score indicates an unevaluated context length.
    if score is None or score < 0:
        return None

    return score


def load_result(path: Path) -> dict | None:
    """Load and normalize one valid Task 15 JSON result."""

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        print(f"Skipping {path.name}: {error}")
        return None

    # Only include the NIAH benchmark.
    if data.get("task") != "niah_single_1":
        return None

    # Exclude failed experiments.
    if data.get("error") is not None:
        print(f"Skipping {path.name}: run contains an error")
        return None

    if data.get("server_exit_code") not in (None, 0):
        print(
            f"Skipping {path.name}: "
            "server exit code was not zero"
        )
        return None

    context_length = as_number(
        data.get("target_input_length")
    )

    if context_length is None:
        print(
            f"Skipping {path.name}: "
            "missing target_input_length"
        )
        return None

    context_length = int(context_length)

    k_type = str(
        data.get("k_type", "unknown")
    ).lower()

    v_type = str(
        data.get("v_type", "unknown")
    ).lower()

    sample_limit = as_number(data.get("sample_limit"))

    # Restrict Task 15 to symmetric configurations.
    # Mixed-precision configurations belong to Task 27.
    if k_type != v_type:
        return None

    if k_type not in TASK15_CACHE_TYPES:
        return None

    if context_length not in TASK15_CONTEXTS:
        return None

    # Exclude smoke tests and smaller experimental runs.
    if sample_limit != TASK15_SAMPLE_LIMIT:
        return None

    quality = get_quality(data, context_length)

    if quality is None:
        print(
            f"Skipping {path.name}: "
            "missing valid retrieval accuracy"
        )
        return None

    metric_deltas = data.get("metric_deltas") or {}

    return {
        "run": path.stem,
        "k_type": k_type,
        "v_type": v_type,

        "cache_config": (
            f"K={k_type.upper()} / V={v_type.upper()}"
        ),

        "context_length": context_length,
        "quality": quality,
        "sample_limit": sample_limit,
        "backend": data.get("backend"),

        "server_context_capacity": as_number(
            data.get("server_context_capacity")
        ),

        "baseline_server_rss_mb": as_number(
            data.get("baseline_server_rss_mb")
        ),

        "peak_server_rss_mb": as_number(
            data.get("peak_server_rss_mb")
        ),

        "server_rss_increase_mb": as_number(
            data.get("server_rss_increase_mb")
        ),

        "evaluation_seconds": as_number(
            data.get("evaluation_seconds")
        ),

        "elapsed_seconds": as_number(
            data.get("elapsed_seconds")
        ),

        "prompt_tokens_per_second": as_number(
            metric_deltas.get(
                "llamacpp:prompt_tokens_seconds"
            )
        ),

        "generation_tokens_per_second": as_number(
            metric_deltas.get(
                "llamacpp:predicted_tokens_seconds"
            )
        ),
    }


def build_table(files: list[Path]) -> pd.DataFrame:
    """Build a DataFrame from valid Task 15 results."""

    rows = []

    for path in files:
        row = load_result(path)

        if row is not None:
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    return sort_runs_by_cache_type(
        pd.DataFrame(rows)
    )


def sort_runs_by_cache_type(
    table: pd.DataFrame,
) -> pd.DataFrame:
    """Sort by context length and cache precision."""

    table = table.copy()

    table["_k_order"] = (
        table["k_type"]
        .map(CACHE_ORDER)
        .fillna(99)
    )

    table["_v_order"] = (
        table["v_type"]
        .map(CACHE_ORDER)
        .fillna(99)
    )

    return (
        table.sort_values(
            [
                "context_length",
                "_k_order",
                "_v_order",
                "run",
            ],
            kind="stable",
        )
        .drop(columns=["_k_order", "_v_order"])
        .reset_index(drop=True)
    )


def validate_table(table: pd.DataFrame) -> None:
    """Verify that all nine Task 15 configurations are present."""

    config_columns = [
        "k_type",
        "v_type",
        "context_length",
    ]

    duplicates = table[
        table.duplicated(
            subset=config_columns,
            keep=False,
        )
    ]

    if not duplicates.empty:
        duplicate_details = duplicates[
            ["run"] + config_columns
        ].to_string(index=False)

        raise ValueError(
            "Duplicate Task 15 configurations found:\n"
            + duplicate_details
        )

    actual_configs = set(
        table[config_columns].itertuples(
            index=False,
            name=None,
        )
    )

    missing_configs = EXPECTED_CONFIGS - actual_configs
    unexpected_configs = actual_configs - EXPECTED_CONFIGS

    if missing_configs:
        raise ValueError(
            f"Missing Task 15 configurations: "
            f"{sorted(missing_configs)}"
        )

    if unexpected_configs:
        raise ValueError(
            f"Unexpected Task 15 configurations: "
            f"{sorted(unexpected_configs)}"
        )

    if len(table) != 9:
        raise ValueError(
            f"Expected 9 Task 15 runs, found {len(table)}"
        )


def save_csv(
    table: pd.DataFrame,
    path: Path,
) -> None:
    """Write the summary table to a CSV file."""

    table.to_csv(path, index=False)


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
    """Plot a metric against context length."""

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
        "Task 15: Retrieval accuracy vs. "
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
    """Run the complete Task 15 reporting pipeline."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate Task 15 long-context "
            "retrieval graphs."
        )
    )

    parser.add_argument(
        "names",
        nargs="*",
        help=(
            "Result filenames without .json; "
            "default is all valid symmetric Task 15 runs"
        ),
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        help="Directory containing experiment JSON files",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Directory for the CSV and charts "
            "(default: results directory)"
        ),
    )

    args = parser.parse_args()

    cfg = Config()

    results_dir = (
        args.results_dir
        or Path(cfg.results_dir)
        / "task15_long_context_results"
        / "statistics"
    )

    output_dir = args.output_dir or results_dir

    files = find_result_files(results_dir)

    # Optionally select specific experiment filenames.
    if args.names:
        by_name = {
            path.stem: path
            for path in files
        }

        missing = [
            name
            for name in args.names
            if name not in by_name
        ]

        if missing:
            parser.error(
                f"no result files for: "
                f"{', '.join(missing)}"
            )

        files = [
            by_name[name]
            for name in args.names
        ]

    table = build_table(files)

    if table.empty:
        parser.error(
            f"no valid Task 15 results in {results_dir}"
        )

    # Ensure the complete nine-run matrix is present.
    try:
        validate_table(table)
    except ValueError as error:
        parser.error(str(error))

    print(
        "\nValidated all 9 symmetric Task 15 runs."
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    display_columns = [
        "run",
        "k_type",
        "v_type",
        "context_length",
        "quality",
        "baseline_server_rss_mb",
        "server_rss_increase_mb",
        "evaluation_seconds",
        "elapsed_seconds",
        "prompt_tokens_per_second",
        "generation_tokens_per_second",
    ]

    display_columns = [
        column
        for column in display_columns
        if column in table.columns
    ]

    print(
        "\n"
        + table[display_columns].to_string(
            index=False,
            na_rep="-",
        )
        + "\n"
    )

    csv_file = (
        output_dir
        / "task15_long_context_summary.csv"
    )

    save_csv(table, csv_file)

    plots_dir = output_dir / "plots"

    plots_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Graph 1: Retrieval accuracy.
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

    # Graph 2: Baseline server RSS.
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

    # Graph 3: Server RSS increase.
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

    # Graph 4: Evaluation time.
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

    # Graph 5: Total elapsed time.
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

    # Graph 6: Prompt processing throughput.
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

    # Graph 7: Generation throughput.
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

    # Graph 8: Accuracy-memory trade-off.
    save_quality_memory_plot(
        table,
        plots_dir / "quality_vs_rss_increase.png",
    )

    print(f"Saved: {csv_file}")

    print(
        f"Task 15 charts saved in: {plots_dir}"
    )


if __name__ == "__main__":
    main()
