"""Compare benchmark runs within one or more experiments.

Each run's metrics.json becomes one row. Each task found in those files
becomes one column.

    python -m src.report --experiment Pure_Sweep
    python -m src.report --group weight_quantization --experiment Pure_Sweep pure-q4-sweep
"""

import argparse
import json
from pathlib import Path


import pandas as pd

try:
    from src.config import Config, RESULT_GROUPS
except ModuleNotFoundError:  # running directly: python src/report.py
    from config import Config, RESULT_GROUPS

# Preferred metric per task; tasks not listed use the first numeric,
# non-stderr metric found in their results.
PRIMARY_METRICS = {
    "gsm8k": "exact_match,flexible-extract",
    "ifeval": "prompt_level_strict_acc,none",
    "hellaswag": "acc,none",
    "mmlu_college_computer_science": "acc,none",
}


def find_result_files(results_dir: Path) -> list[Path]:
    """Find task metrics only; accept legacy flat results during migration."""
    nested = sorted(results_dir.glob("*/metrics.json"))
    names = {path.parent.name for path in nested}
    legacy = [path for path in results_dir.glob("*.json")
              if not path.name.endswith("_samples.json") and path.stem not in names]
    return sorted(nested + legacy, key=run_name)


def run_name(path: Path) -> str:
    return path.parent.name if path.name == "metrics.json" else path.stem


def score_for(task: str, task_results: dict) -> float | None:
    """Pick the primary metric for this task, skipping stderr and "N/A" values."""
    primary = PRIMARY_METRICS.get(task)
    if primary is not None and isinstance(task_results.get(primary), (int, float)):
        return task_results[primary]

    for key, value in task_results.items():
        if "stderr" in key or not isinstance(value, (int, float)):
            continue
        return value
    return None


def model_size_mib(path: Path) -> float | None:
    """Prefer recorded run size; older runs use the local GGUF when available."""
    nested = path.name == "metrics.json"
    config_file = path.parent / "config.json" if nested else path.with_name("missing-config")
    settings = json.loads(config_file.read_text(encoding="utf-8")) if config_file.exists() else {}
    size = settings.get("model_size_bytes")
    if size is None:
        root = path.parent.parent.parent if nested else path.parent.parent
        results_root = next((parent for parent in path.parents if parent.name == "results"), None)
        if results_root is not None:
            root = results_root.parent
        model = Path(settings.get("model_file") or root / "models" / f"{run_name(path)}.gguf")
        if not model.is_absolute():
            model = root / model
        if not model.is_file():
            return None
        size = model.stat().st_size
    return round(size / 1024**2, 2)


def task_columns(table: pd.DataFrame) -> list[str]:
    return [col for col in table if col != "size_mib" and not col.startswith("kl_")]


def build_table(files: list[Path]) -> pd.DataFrame:
    """Task scores are percentages; domain KL statistics stay in nats."""
    runs: dict[str, dict[str, float | None]] = {}
    tasks: list[str] = []

    for path in files:
        results = json.loads(path.read_text(encoding="utf-8"))
        name = run_name(path)
        results = results.get("quality", results)  # standalone KV-cache experiments
        runs[name] = {}
        size = model_size_mib(path)
        if size is not None:
            runs[name]["size_mib"] = size
            if "size_mib" not in tasks:
                tasks.append("size_mib")
        for task, task_results in results.items():
            if task not in tasks:
                tasks.append(task)
            score = score_for(task, task_results)
            runs[name][task] = None if score is None else round(100 * score, 1)

        kl_file = path.parent / "kl.json" if path.name == "metrics.json" else None
        if kl_file is not None and kl_file.exists():
            domains = json.loads(kl_file.read_text(encoding="utf-8"))["domains"]
            for domain, metrics in domains.items():
                for metric in ("mean", "uncertainty", "median", "p95"):
                    column = f"kl_{domain}_{metric}"
                    if column not in tasks:
                        tasks.append(column)
                    runs[name][column] = metrics[metric]

    return pd.DataFrame.from_dict(runs, orient="index").reindex(columns=tasks)


def save_csv(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, na_rep="")








def load_samples(path: Path | None) -> dict:
    if path is None:
        return {}
    samples = path.parent / "samples.json" if path.name == "metrics.json" else path.with_name(f"{path.stem}_samples.json")
    return json.loads(samples.read_text(encoding="utf-8")) if samples.exists() else {}


def sample_scores(rows: list[dict], task: str) -> dict:
    """One binary correctness value per identical question, prompt, and target."""
    if task not in PRIMARY_METRICS:
        return {}
    metric, filter_name = PRIMARY_METRICS[task].split(",")
    scores = {}
    for row in rows:
        hashes = tuple(row.get(key) for key in ("doc_hash", "prompt_hash", "target_hash"))
        if row.get("filter", "none") != filter_name or not all(hashes):
            continue
        value = row.get(metric)
        if isinstance(value, (bool, int, float)) and value in (0, 1):
            scores[hashes] = bool(value)
    return scores


def build_stability_table(files: list[Path], baseline: Path | None) -> pd.DataFrame:
    """Compare binary correctness only on samples shared with the baseline."""
    columns = ["run", "task", "compared", "correct_to_incorrect", "incorrect_to_correct", "unchanged"]
    reference = load_samples(baseline)
    records = []
    for path in files:
        if path == baseline:
            continue
        for task, rows in load_samples(path).items():
            base = sample_scores(reference.get(task, []), task)
            run = sample_scores(rows, task)
            shared = base.keys() & run.keys()
            if not shared:
                continue
            lost = sum(base[key] and not run[key] for key in shared)
            gained = sum(not base[key] and run[key] for key in shared)
            records.append([run_name(path), task, len(shared), lost, gained, len(shared) - lost - gained])
    return pd.DataFrame(records, columns=columns)


def select_baseline(files: list[Path], name: str | None, source_name: str) -> Path | None:
    """Resolve a reference within this experiment, before filtering report rows."""
    by_name = {run_name(path): path for path in files}
    if name is not None:
        if name not in by_name:
            raise ValueError(f"no baseline results for: {name}")
        return by_name[name]
    for candidate in ("BF16-pure-sweep", source_name):
        if candidate in by_name:
            return by_name[candidate]
    limited = [path for path in files if run_name(path).startswith("BF16-pure-sweep-limit")]
    return limited[0] if len(limited) == 1 else None


def experiment_scope(config: Config, name: str | None) -> Config:
    scope = config.with_overrides(experiment=name)
    if name is None or config.results_group is not None or scope.results_dir.is_dir():
        return scope
    matches = [scope.with_overrides(results_group=group) for group in RESULT_GROUPS
               if (scope.project_root / "results" / group / name).is_dir()]
    if len(matches) > 1:
        raise ValueError(f"Experiment {name!r} is in multiple groups. Select one with --group.")
    return matches[0] if matches else scope


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "names",
        nargs="*",
        help="run names to include from the selected experiments (default: every run)",
    )
    parser.add_argument("--experiment", action="append", default=[], metavar="NAME",
                        help="experiment to report; repeat to compare experiments")
    parser.add_argument("--group", choices=RESULT_GROUPS, help="filter experiments by study folder")
    parser.add_argument("--output-dir", type=Path,
                        help="report destination (required when comparing multiple experiments)")
    parser.add_argument("--baseline",
                        help="reference run in each experiment (default: detect BF16)")
    args = parser.parse_args()

    cfg = Config()
    if args.group is not None:
        cfg = cfg.with_overrides(results_group=args.group)
    experiments = list(dict.fromkeys(args.experiment)) or [None]
    multiple = len(experiments) > 1
    if multiple and args.output_dir is None:
        parser.error("--output-dir is required when comparing multiple experiments")
    try:
        scopes = [experiment_scope(cfg, name) for name in experiments]
        if experiments == [None] and args.group is None and not find_result_files(cfg.results_dir):
            scopes = [experiment_scope(cfg, "Pure_Sweep")]
    except ValueError as error:
        parser.error(str(error))

    tables, stabilities = [], []
    for scope in scopes:
        files = find_result_files(scope.results_dir)
        if not files:
            parser.error(f"no result files in {scope.results_dir}")
        try:
            baseline = select_baseline(files, args.baseline, cfg.source_model.stem)
        except ValueError as error:
            parser.error(f"{scope.results_dir}: {error}")
        if args.names:
            by_name = {run_name(path): path for path in files}
            missing = [name for name in args.names if name not in by_name]
            if missing:
                parser.error(f"{scope.results_dir}: no results for: {', '.join(missing)}")
            files = [by_name[name] for name in args.names]
        table = build_table(files)
        stability = build_stability_table(files, baseline)
        if multiple:
            table.index = [f"{scope.experiment}/{name}" for name in table.index]
            stability["run"] = scope.experiment + "/" + stability["run"]
        tables.append(table)
        stabilities.append(stability)
        reference = run_name(baseline) if baseline is not None else "BF16 (not found)"
        print(f"Baseline in {scope.results_dir}: {reference}")
    table = pd.concat(tables)
    stability = pd.concat(stabilities, ignore_index=True)
    output_dir = args.output_dir if args.output_dir is not None else scopes[0].results_dir

    print("\n" + table.to_string(na_rep="-") + "\n")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_file = output_dir / "summary.csv"
    save_csv(table, csv_file)

    stability_file = output_dir / "stability.csv"
    stability.to_csv(stability_file, index=False)
    if stability.empty:
        print("No matching baseline samples; stability.csv contains headers only.")
    else:
        print(f"\nCorrectness changes versus each experiment's baseline:\n{stability.to_string(index=False)}\n")
    print(f"Saved: {stability_file}")
    print(f"Saved: {csv_file}")


if __name__ == "__main__":
    main()
