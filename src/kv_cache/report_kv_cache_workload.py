"""Compare KV-cache experiment runs in results/.

Each experiment JSON becomes one row in the CSV. Quality is summarized
by task, while performance and memory metrics are included as columns.

Examples:
    python -m src.kv_cache.report_kv_cache_workload
    python -m src.kv_cache.report_kv_cache_workload f16_f16_arc_easy_4096
    python -m src.kv_cache.report_kv_cache_workload --results-dir results
"""

import argparse
import json
from pathlib import Path

# "Agg" renders straight to image files, so this works on headless machines.
# It has to be set before pyplot is imported.

import pandas as pd

# Works both as `python -m src.report_...` and as a plain script.
try:
    from src.config import Config
except ModuleNotFoundError:
    from config import Config


# Preferred quality metric per task, in priority order. Metric key names
# differ across tasks and lm-eval versions (e.g. "acc_norm,none" vs
# "acc_norm"), so several candidates are listed. If none are present,
# score_for() falls back to another numeric metric.
PRIMARY_METRICS = {
    "arc_easy": (
        "acc_norm,none",
        "acc_norm",
        "acc,none",
        "acc",
    ),
    "gsm8k": (
        "exact_match,strict-match",
        "exact_match,flexible-extract",
        "exact_match",
    ),
    "ifeval": (
        "inst_level_strict_acc,none",
        "prompt_level_strict_acc,none",
        "prompt_level_loose_acc,none",
        "inst_level_loose_acc,none",
    ),
    "mmlu_college_computer_science": (
        "acc,none",
        "acc_norm,none",
        "acc",
        "acc_norm",
    ),
    "mathqa": (
        "acc_norm,none",
        "acc_norm",
        "acc,none",
        "acc",
    ),
}


def find_result_files(results_dir: Path) -> list[Path]:
    """Find experiment JSON files, excluding per-question sample files.

    The harness writes a large "_samples.json" next to each summary; only the
    summaries are useful here. Sorting keeps row order stable between runs.
    """
    return sorted(
        path
        for path in results_dir.rglob("*.json")
        if not path.name.endswith("_samples.json")
    )


def score_for(task: str, task_results: dict) -> tuple[str | None, float | None]:
    """Return the selected metric and its score, or (None, None).

    Each task reports several metrics, but the table needs a single
    comparable number per task. The metric name is returned too, so the CSV
    records which one was actually used.
    """
    if not isinstance(task_results, dict):
        return None, None

    for metric in PRIMARY_METRICS.get(task, ()):
        value = task_results.get(metric)
        # bool is a subclass of int, so exclude it explicitly.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return metric, float(value)

    # Fallback: first numeric metric that is not a standard error.
    for metric, value in task_results.items():
        if "stderr" in metric.lower():
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return metric, float(value)

    return None, None


def load_result(path: Path) -> dict | None:
    """Load one experiment result, skipping invalid or unrelated JSON files.

    A crashed run can leave truncated JSON, and the results folder may hold
    files from other experiments. Filtering here keeps those out of the table
    without stopping the whole report.
    """
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Skipping {path.name}: {exc}")
        return None

    # Experiment files from the KV runner have a nested quality section.
    # Other JSON files are ignored quietly.
    if not isinstance(result, dict) or not isinstance(result.get("quality"), dict):
        return None

    return result


def build_table(files: list[Path]) -> pd.DataFrame:
    """Build one row per run, with scores and performance/memory metrics.

    This flattens the nested experiment JSON into the rectangular table that
    the CSV, console output, and plots all rely on.
    """
    rows = []
    # Every task seen across runs, in first-seen order. Runs may cover
    # different tasks, so this is used to build the full column set.
    all_tasks = []

    for path in files:
        result = load_result(path)
        if result is None:
            continue

        quality = result["quality"]
        # Default to {} so a run missing these sections still gets a row.
        performance = result.get("performance", {})
        memory = result.get("memory", {})

        # Use the declared task list when available; otherwise infer it
        # from the quality dictionary.
        tasks = result.get("tasks") or list(quality.keys())

        row = {
            "run": path.stem,
            # File name only, so the table doesn't depend on local paths.
            "model": Path(result.get("model", "")).name,
            "weight_quant": result.get("weight_quant"),
            "k_type": result.get("k_type"),
            "v_type": result.get("v_type"),
            "context_limit": result.get("context_limit"),
            "backend": result.get("backend"),
            "sample_limit": result.get("sample_limit"),
            "prompt_tokens_per_second": performance.get(
                "prompt_tokens_per_second"
            ),
            "generation_tokens_per_second": performance.get(
                "generation_tokens_per_second"
            ),
            "evaluation_wall_seconds": performance.get(
                "evaluation_wall_seconds"
            ),
            "prompt_tokens": performance.get("prompt_tokens"),
            "generation_tokens": performance.get("generation_tokens"),
            "max_observed_sequence_length": performance.get(
                "max_observed_sequence_length"
            ),
            "baseline_rss_mb": memory.get("baseline_rss_mb"),
            "peak_rss_mb": memory.get("peak_rss_mb"),
            "peak_rss_delta_mb": memory.get("peak_rss_delta_mb"),
        }

        for task in tasks:
            if task not in all_tasks:
                all_tasks.append(task)

            metric, score = score_for(task, quality.get(task, {}))
            # Keep raw scores on a 0-1 scale for consistency across tasks.
            row[f"{task}_quality"] = score
            row[f"{task}_metric"] = metric

        rows.append(row)

    if not rows:
        return pd.DataFrame()

    # Quality columns are arranged by task; all other columns are retained.
    # Task columns that first appear in later runs are appended at the end.
    columns = list(rows[0].keys())
    for task in all_tasks:
        for suffix in ("quality", "metric"):
            column = f"{task}_{suffix}"
            if any(column in row for row in rows) and column not in columns:
                columns.append(column)

    # reindex leaves NaN where a run didn't cover a task.
    return pd.DataFrame(rows).reindex(columns=columns)


def save_csv(table: pd.DataFrame, path: Path) -> None:
    """Write the table as CSV: no index, missing values left blank."""
    table.to_csv(path, index=False, na_rep="")








def sort_runs_by_cache_type(table: pd.DataFrame) -> pd.DataFrame:
    """Order F16 runs before Q8 runs, and Q8 before Q4 runs.

    Sorting from high to low precision makes the bar charts read as a
    progression instead of alphabetical run names. Returns a copy.
    """
    order = {"f16": 0, "q8_0": 1, "q4_0": 2}

    sorted_table = table.copy()
    # Unrecognized cache types get 99 so they sort last.
    sorted_table["_k_order"] = (
        sorted_table["k_type"].map(order).fillna(99)
    )
    sorted_table["_v_order"] = (
        sorted_table["v_type"].map(order).fillna(99)
    )

    sorted_table = sorted_table.sort_values(
        ["_k_order", "_v_order", "run"],
        kind="stable",
    )

    return sorted_table.drop(columns=["_k_order", "_v_order"])


def main() -> None:
    """Load the results, print a summary, then write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names",
        nargs="*",
        help="result filenames without .json; default is all valid runs",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        help="directory containing experiment JSON files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory for the CSV (default: results directory)",
    )
    args = parser.parse_args()

    # Fall back to the configured results directory if none is given.
    cfg = Config(results_group="kv_cache", experiment="task21_kv_workloads")
    results_dir = args.results_dir or cfg.results_dir
    output_dir = args.output_dir or results_dir

    files = find_result_files(results_dir)

    # Optionally narrow to specific runs, failing early on unknown names.
    if args.names:
        by_name = {path.stem: path for path in files}
        missing = [name for name in args.names if name not in by_name]
        if missing:
            parser.error(f"no result files for: {', '.join(missing)}")
        files = [by_name[name] for name in args.names]

    table = build_table(files)
    if table.empty:
        parser.error(f"no valid KV experiment results in {results_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Print the main results table. The console view is a trimmed version of
    # the CSV: identity columns, every task's quality, throughput, and memory.
    display_columns = [
        column for column in table.columns
        if column.endswith("_quality")
    ]
    display_columns = [
        "run", "k_type", "v_type", "context_limit",
        *display_columns,
        "prompt_tokens_per_second",
        "generation_tokens_per_second",
        "peak_rss_delta_mb",
    ]
    display_columns = [
        column for column in display_columns if column in table.columns
    ]

    print("\n" + table[display_columns].to_string(index=False, na_rep="-") + "\n")

    csv_file = output_dir / "kv_cache_workload_summary.csv"
    save_csv(table, csv_file)

    print(f"Saved: {csv_file}")


if __name__ == "__main__":
    main()
