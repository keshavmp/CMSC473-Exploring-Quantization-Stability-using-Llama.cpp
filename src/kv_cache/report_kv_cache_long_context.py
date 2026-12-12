"""Summarize long-context KV-cache quantization experiments.

Evaluate retrieval accuracy, memory usage, and inference throughput
on the needle-in-a-haystack (NIAH) benchmark across three context
lengths (4096, 8192, and 16384 tokens) and three symmetric KV-cache
configurations:

    F16/F16   - Half-precision baseline
    Q8_0/Q8_0 - 8-bit quantization
    Q4_0/Q4_0 - 4-bit quantization

Only successful runs with a sample limit of 50 are included.
Mixed-precision configurations are analyzed separately in the
key vs. value cache quantization sensitivity experiment.

Usage:
    python -m src.kv_cache.report_kv_cache_long_context
    python -m src.kv_cache.report_kv_cache_long_context --help
    python -m src.kv_cache.report_kv_cache_long_context --results-dir <path>

Output:
    task15_long_context_summary.csv
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

try:
    from src.config import Config
except ModuleNotFoundError:
    from config import Config


# Display the F16 baseline before the quantized configurations.
CACHE_ORDER = {
    "f16": 0,
    "q8_0": 1,
    "q4_0": 2,
}

# Experimental parameters for long-context retrieval.
TASK15_CONTEXTS = [4096, 8192, 16384]
TASK15_CACHE_TYPES = ["f16", "q8_0", "q4_0"]
TASK15_SAMPLE_LIMIT = 50

# Three symmetric cache configurations across three context lengths
# produce nine unique experimental configurations.
EXPECTED_CONFIGS = {
    (cache_type, cache_type, context)
    for cache_type in TASK15_CACHE_TYPES
    for context in TASK15_CONTEXTS
}


def find_result_files(results_dir: Path) -> list[Path]:
    """Find experiment JSON files, excluding per-question samples.

    Sorting ensures consistent file discovery across executions.
    """
    return sorted(
        path
        for path in results_dir.rglob("*.json")
        if not path.name.endswith("_samples.json")
    )


def as_number(value) -> float | None:
    """Convert a JSON value to a finite float, or None if invalid."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def get_quality(data: dict, context_length: int) -> float | None:
    """Get the NIAH retrieval score for the target input length.

    Benchmark scores are stored under context-specific metric keys.
    Missing or unevaluated scores are returned as None.
    """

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
    """Load and normalize one valid long-context experiment result.

    Exclude failed runs, unsupported configurations, and incomplete
    results. Flatten accepted results into a dictionary containing
    experiment metadata, retrieval accuracy, memory, and throughput.
    """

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

    # Target input length is the benchmark prompt length, which
    # may differ from the server's allocated context capacity.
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

    # Restrict long-context retrieval to symmetric configurations.
    # Mixed-precision configurations are analyzed in the separate
    # key vs. value cache quantization sensitivity experiment.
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

    # Throughput measurements are extracted from llama.cpp metrics.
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

        # Prompt processing (prefill) throughput.
        "prompt_tokens_per_second": as_number(
            metric_deltas.get(
                "llamacpp:prompt_tokens_seconds"
            )
        ),

        # Token generation (decoding) throughput.
        "generation_tokens_per_second": as_number(
            metric_deltas.get(
                "llamacpp:predicted_tokens_seconds"
            )
        ),
    }


def build_table(files: list[Path]) -> pd.DataFrame:
    """Build a DataFrame with one row per valid long-context run."""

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
    """Sort by context length and cache precision without modifying
    the original DataFrame.
    """

    table = table.copy()

    # Temporary sorting columns enforce precision order rather than
    # alphabetical order. Unknown cache types are placed last.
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
    """Verify that all nine long-context configurations are present.

    Raise ValueError if configurations are duplicated, missing,
    or unexpected.
    """

    config_columns = [
        "k_type",
        "v_type",
        "context_length",
    ]

    # Reject duplicate configurations rather than arbitrarily
    # selecting one of multiple experimental runs.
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
            "Duplicate long-context configurations found:\n"
            + duplicate_details
        )

    actual_configs = set(
        table[config_columns].itertuples(
            index=False,
            name=None,
        )
    )

    # Compare observed configurations against the experiment matrix.
    missing_configs = EXPECTED_CONFIGS - actual_configs
    unexpected_configs = actual_configs - EXPECTED_CONFIGS

    if missing_configs:
        raise ValueError(
            f"Missing long-context configurations: "
            f"{sorted(missing_configs)}"
        )

    if unexpected_configs:
        raise ValueError(
            f"Unexpected long-context configurations: "
            f"{sorted(unexpected_configs)}"
        )

    if len(table) != 9:
        raise ValueError(
            f"Expected 9 long-context runs, found {len(table)}"
        )


def save_csv(
    table: pd.DataFrame,
    path: Path,
) -> None:
    """Write the summary table to a CSV file without the row index."""

    table.to_csv(path, index=False)


def main() -> None:
    """Discover, validate, and export long-context experiment results."""

    parser = argparse.ArgumentParser(
        description=(
            "Generate the long-context "
            "retrieval summary."
        )
    )

    parser.add_argument(
        "names",
        nargs="*",
        help=(
            "Result filenames without .json; "
            "default is all valid symmetric long-context runs"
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
            "Directory for the CSV "
            "(default: results directory)"
        ),
    )

    args = parser.parse_args()

    cfg = Config(results_group="kv_cache")

    # Use the configured experiment directory unless overridden
    # through the command-line arguments.
    results_dir = (
        args.results_dir
        or Path(cfg.results_dir)
        / "task15_long_context_results"
        / "statistics"
    )

    output_dir = args.output_dir or results_dir

    files = find_result_files(results_dir)

    # Optionally select specific experiment filenames.
    # Selected runs must still satisfy the nine-run validation.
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
            f"no valid long-context results in {results_dir}"
        )

    # Ensure the complete nine-run matrix is present.
    try:
        validate_table(table)
    except ValueError as error:
        parser.error(str(error))

    print(
        "\nValidated all 9 symmetric long-context runs."
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Display selected metrics in the terminal while retaining
    # all experiment metrics in the exported CSV.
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

    print(f"Saved: {csv_file}")


if __name__ == "__main__":
    main()
