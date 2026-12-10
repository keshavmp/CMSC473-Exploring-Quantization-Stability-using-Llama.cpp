"""Report each family sweep under rohan/results/ and compare families.

    python -m src.weight_quantization.report_families

Exports summary.csv, stability.csv, and the cross-family comparison in rohan/results/.
"""
from pathlib import Path


import pandas as pd

from src.weight_quantization.run_family_sweep import BASE, FAMILIES
from src.config import PROJECT_ROOT
from src.report import (build_stability_table, build_table, find_result_files,
                        save_csv,
                        select_baseline)


ORIGINAL_LLAMA = PROJECT_ROOT / "results" / "Pure_Sweep" / "summary.csv"
ORIGINAL_LABEL = "llama (original GPU run, n=1000/541/2000)"
LEVELS = ["Q2", "Q3", "Q4", "Q5", "Q6", "Q8", "BF16"]
TASKS = {"gsm8k": "GSM8K (%)", "ifeval": "IFEval (%)", "hellaswag": "HellaSwag (%)"}

# Reference palette: the first three categorical slots pass all-pairs CVD checks.
COLORS = {"qwen": "#2a78d6", "gemma": "#eb6834", "llama": "#1baf7a"}
MUTED = "#8a8985"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"


def report_family(results_dir: Path) -> pd.DataFrame | None:
    """Write the standard src/report.py outputs for one experiment folder."""
    files = find_result_files(results_dir)
    if not files:
        return None
    baseline = select_baseline(files, None, "BF16-pure-sweep")
    table = build_table(files)
    save_csv(table, results_dir / "summary.csv")
    build_stability_table(files, baseline).to_csv(results_dir / "stability.csv", index=False)
    print(f"\n{results_dir.name}\n{table.to_string(na_rep='-')}")
    return table


def level(run: str) -> str | None:
    """BF16-pure-sweep -> BF16, pure-q4-sweep -> Q4; anything else is skipped."""
    if run == "BF16-pure-sweep":
        return "BF16"
    if run.startswith("pure-") and run.endswith("-sweep"):
        return run[len("pure-"):-len("-sweep")].upper()
    return None


def family_rows(family: str, table: pd.DataFrame) -> pd.DataFrame:
    """One row per quantization level: task scores, size, and mean KL over domains."""
    rows = []
    kl_means = [col for col in table if col.startswith("kl_") and col.endswith("_mean")]
    for run, values in table.iterrows():
        quant = level(str(run))
        if quant is None:
            continue
        row = {"family": family, "level": quant, "size_mib": values.get("size_mib")}
        row.update({task: values.get(task) for task in TASKS})
        row["kl_mean"] = values[kl_means].mean() if kl_means else None
        rows.append(row)
    return pd.DataFrame(rows)




def main() -> None:
    frames = []
    for family, spec in FAMILIES.items():
        table = report_family(BASE.project_root / "results" / spec["experiment"])
        if table is None:
            print(f"No results yet: {spec['experiment']}")
            continue
        frames.append(family_rows(family, table))
    if not frames:
        raise SystemExit("No family results found under rohan/results/")
    if ORIGINAL_LLAMA.is_file():
        frames.append(family_rows(ORIGINAL_LABEL, pd.read_csv(ORIGINAL_LLAMA, index_col=0)))

    comparison = pd.concat(frames, ignore_index=True)
    output = BASE.project_root / "results"
    comparison.to_csv(output / "family_comparison.csv", index=False)
    print(f"\n{comparison.to_string(index=False)}")
    print(f"\nSaved: {output / 'family_comparison.csv'}")


if __name__ == "__main__":
    main()
