"""Summarize long-context key-cache quantization sensitivity.

This experiment isolates the effect of K-cache quantization on
needle-in-a-haystack (NIAH) retrieval accuracy, memory usage, and
inference throughput while holding the V cache at F16.

The report includes three configurations:

    F16/F16  - Half-precision baseline
    Q8_0/F16 - K-only Q8 quantization
    Q4_0/F16 - K-only Q4 quantization

All baseline comparisons are matched by context length. For example,
a Q4_0/F16 run at 8192 tokens is compared with the F16/F16 baseline
at 8192 tokens.

Usage:
    python -m src.kv_cache.report_k_sweep
    python -m src.kv_cache.report_k_sweep --help
    python -m src.kv_cache.report_k_sweep --results-dir <path>

Output:
    task27_long_context_summary.csv

The CSV contains retrieval accuracy, server RSS measurements,
baseline-relative accuracy and memory changes, throughput, and
evaluation timing.
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

# Support the shared configuration import across execution environments.
try:
    from src.config import Config
except ModuleNotFoundError:
    from config import Config


# Sort configurations from highest to lowest cache precision.
CACHE_ORDER = {
    "f16": 0,
    "q8_0": 1,
    "q4_0": 2,
}


# Only include the completed K-cache sweep configurations.
# V is held at F16 to isolate the effect of K-cache quantization.
# Configurations that quantize V are excluded from this report.
TASK27_CONFIGS = {
    ("f16", "f16"),   # Baseline
    ("q8_0", "f16"),  # K-only Q8
    ("q4_0", "f16"),  # K-only Q4
}


# Human-readable labels for the three K-sweep series.
CONFIG_LABELS = {
    ("f16", "f16"): "K=F16 (baseline; V=F16)",
    ("q8_0", "f16"): "K=Q8_0 (V=F16)",
    ("q4_0", "f16"): "K=Q4_0 (V=F16)",
}


# Distinct plot markers for each cache configuration.
MARKERS = {
    ("f16", "f16"): "o",
    ("q8_0", "f16"): "s",
    ("q4_0", "f16"): "^",
}


def find_result_files(results_dir: Path) -> list[Path]:
    """Find experiment summary JSON files recursively.

    Per-question sample files are excluded because the report
    uses aggregate experiment statistics.
    """
    if not results_dir.exists():
        # Let main() handle the missing-results error.
        return []

    return sorted(
        path
        for path in results_dir.rglob("*.json")
        if not path.name.endswith("_samples.json")
    )


def as_number(value) -> float | None:
    """Convert a value to a finite float.

    Return None for missing, non-numeric, NaN, or infinite values.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def get_quality(data: dict, context_length: int) -> float | None:
    """Extract the NIAH retrieval score for the target context length.

    Benchmark results are stored under context-specific metric keys,
    such as "8192,none". Missing or unevaluated scores return None.
    """
    results = (
        data.get("evaluation", {})
        .get("results", {})
        .get("niah_single_1", {})
    )

    if not isinstance(results, dict):
        return None

    score = as_number(results.get(f"{context_length},none"))

    # A negative score indicates an unevaluated context length.
    if score is None or score < 0:
        return None

    return score


def load_result(path: Path) -> dict | None:
    """Load and normalize one K-cache sweep experiment result.

    Failed, invalid, and unrelated runs are skipped. Accepted results
    are flattened into a dictionary containing experiment metadata,
    retrieval accuracy, memory usage, and performance metrics.
    """
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except (OSError, json.JSONDecodeError) as error:
        print(f"Skipping {path.name}: {error}")
        return None

    # Only include the NIAH retrieval benchmark.
    if data.get("task") != "niah_single_1":
        return None

    # Exclude experiments that recorded an error or a nonzero
    # server exit code.
    if data.get("error") is not None:
        print(f"Skipping {path.name}: run contains an error")
        return None

    if data.get("server_exit_code") not in (None, 0):
        print(f"Skipping {path.name}: server exit code was not zero")
        return None

    # Target input length determines how runs are grouped and compared.
    # It may differ from the server's allocated context capacity.
    context_length = as_number(data.get("target_input_length"))

    if context_length is None:
        print(f"Skipping {path.name}: missing target_input_length")
        return None

    context_length = int(context_length)

    # Normalize cache precision identifiers before filtering.
    k_type = str(data.get("k_type", "unknown")).lower()
    v_type = str(data.get("v_type", "unknown")).lower()

    # Restrict the report to the K-cache sweep configurations.
    if (k_type, v_type) not in TASK27_CONFIGS:
        return None

    # Missing throughput measurements are represented as None.
    metric_deltas = data.get("metric_deltas") or {}

    return {
        "run": path.stem,

        "k_type": k_type,
        "v_type": v_type,

        "cache_config": CONFIG_LABELS[(k_type, v_type)],

        "context_length": context_length,

        "quality": get_quality(data, context_length),

        # Preserve the configured evaluation sample limit.
        "sample_limit": as_number(data.get("sample_limit")),

        "backend": data.get("backend"),
        "server_context_capacity": as_number(
            data.get("server_context_capacity")
        ),

        # RSS measures overall server process memory usage,
        # rather than KV-cache allocation alone.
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

        # Prompt processing (prefill) throughput in tokens per second.
        "prompt_tokens_per_second": as_number(
            metric_deltas.get("llamacpp:prompt_tokens_seconds")
        ),

        # Token generation (decoding) throughput in tokens per second.
        "generation_tokens_per_second": as_number(
            metric_deltas.get("llamacpp:predicted_tokens_seconds")
        ),
    }


def sort_runs(table: pd.DataFrame) -> pd.DataFrame:
    """Sort runs by context length and cache precision.

    Return a sorted copy without the temporary ordering columns.
    """
    table = table.copy()

    # Unknown cache types receive 99 so they appear last.
    table["_k_order"] = table["k_type"].map(CACHE_ORDER).fillna(99)
    table["_v_order"] = table["v_type"].map(CACHE_ORDER).fillna(99)

    return (
        table.sort_values(
            ["context_length", "_k_order", "_v_order", "run"],
            kind="stable",
        )
        .drop(columns=["_k_order", "_v_order"])
        .reset_index(drop=True)
    )


def build_table(files: list[Path]) -> pd.DataFrame:
    """Build a DataFrame with one row per accepted K-cache sweep run.

    Invalid files are skipped by load_result().
    """
    rows = []

    for path in files:
        row = load_result(path)

        if row is not None:
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    return sort_runs(pd.DataFrame(rows))


def add_baseline_comparisons(table: pd.DataFrame) -> pd.DataFrame:
    """Add baseline-relative retrieval accuracy and server RSS metrics.

    Each run is compared with the F16/F16 baseline at the same
    context length. If multiple baseline runs exist, their available
    quality and memory measurements are averaged.

    Derived metrics:
        accuracy_delta_from_baseline:
            Run accuracy minus baseline accuracy.

        rss_savings_percent_from_baseline:
            Percentage reduction in observed RSS increase relative
            to the baseline.

    Runs without a matching baseline retain missing comparison values.
    """
    table = table.copy()

    # Group F16/F16 baseline runs by context length to ensure
    # comparisons use the same target input length.
    baseline = (
        table[
            (table["k_type"] == "f16")
            & (table["v_type"] == "f16")
        ]
        .groupby("context_length", as_index=True)[
            ["quality", "server_rss_increase_mb"]
        ]
        .mean()
        .rename(
            columns={
                "quality": "baseline_quality",
                "server_rss_increase_mb": (
                    "baseline_server_rss_increase_mb"
                ),
            }
        )
    )

    # Attach the matching baseline measurements to each run.
    table = table.join(baseline, on="context_length")

    # Negative values indicate reduced retrieval accuracy relative
    # to the baseline; positive values indicate improved accuracy.
    table["accuracy_delta_from_baseline"] = (
        table["quality"] - table["baseline_quality"]
    )

    baseline_rss = table["baseline_server_rss_increase_mb"]

    # RSS savings = (baseline RSS increase - run RSS increase)
    #               / baseline RSS increase * 100
    #
    # Positive values indicate reduced observed memory increase.
    # Nonpositive baseline RSS increases are excluded from division.
    table["rss_savings_percent_from_baseline"] = (
        (baseline_rss - table["server_rss_increase_mb"])
        / baseline_rss.where(baseline_rss > 0)
        * 100
    )

    return table


def save_csv(table: pd.DataFrame, path: Path) -> None:
    """Save the summary DataFrame as a CSV without the row index."""
    table.to_csv(path, index=False)


def main() -> None:
    """Load K-cache sweep results, calculate baseline comparisons,
    print a summary, and export the complete CSV.
    """
    parser = argparse.ArgumentParser(
        description="Generate Task 27 K-cache sweep report."
    )

    # Optionally select specific runs by filename without .json.
    parser.add_argument(
        "names",
        nargs="*",
        help=(
            "result filenames without .json; "
            "default is all valid Task 27 runs"
        ),
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        help="directory containing NIAH experiment JSON files",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="report output directory (default: configured Task 27 folder)",
    )

    args = parser.parse_args()

    cfg = Config(results_group="kv_cache")

    # Reuse the statistics directory from the long-context
    # KV-cache quantization experiments.
    results_dir = (
        args.results_dir
        or Path(cfg.results_dir)
        / "task15_long_context_results"
        / "statistics"
    )

    # Keep the K-cache sensitivity report separate from the
    # symmetric long-context quantization report.
    output_dir = (
        args.output_dir
        or Path(cfg.results_dir)
        / "task27_k_sweep"
        / "long_context"
    )

    files = find_result_files(results_dir)

    # Restrict the report to explicitly requested runs when provided.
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
                f"no result files for: {', '.join(missing)}"
            )

        files = [
            by_name[name]
            for name in args.names
        ]

    table = build_table(files)

    # At least one accepted NIAH result is required.
    if table.empty:
        parser.error(
            f"no valid Task 27 NIAH K-sweep results found in {results_dir}; "
            "expected F16/F16, Q8_0/F16, and Q4_0/F16 configurations"
        )

    table = add_baseline_comparisons(table)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Display the most relevant comparison metrics in the terminal.
    # The complete set of metrics is retained in the exported CSV.
    display_columns = [
        "run",
        "k_type",
        "v_type",
        "context_length",
        "quality",
        "baseline_quality",
        "accuracy_delta_from_baseline",
        "server_rss_increase_mb",
        "baseline_server_rss_increase_mb",
        "rss_savings_percent_from_baseline",
        "evaluation_seconds",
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

    csv_file = output_dir / "task27_long_context_summary.csv"
    save_csv(table, csv_file)

    print(f"Saved: {csv_file}")


if __name__ == "__main__":
    main()