"""Figures and tables for the cross-family findings write-up.

    python -m src.weight_quantization.report_families      # per-family summaries first
    python -m src.weight_quantization.analyze_family_results     # then this

Reads the sweeps under results/weight_quantization/ and the CPU KV workload
summary. Writes the comparison to results/weight_quantization/family_sweep_analysis/.
Missing runs (e.g. an unfinished sweep) are left blank and simply re-run later.
"""
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path


import pandas as pd

from src.weight_quantization.run_family_sweep import BASE, FAMILIES, family_configs
from src.config import LLAMA_BUILD_DIR, PROJECT_ROOT


RESULTS = BASE.results_dir
OUTPUT = RESULTS / "family_sweep_analysis"
ORIGINAL_LLAMA = PROJECT_ROOT / "results" / "weight_quantization" / "Pure_Sweep" / "summary.csv"
KV_SUMMARY = PROJECT_ROOT / "results/kv_cache/task21_kv_workloads/cpu/kv_cache_workload_summary.csv"
LEVELS = ["Q2", "Q3", "Q4", "Q5", "Q6", "Q8", "BF16"]
SAMPLES = {"gsm8k": 100, "ifeval": 50, "hellaswag": 200}
ORIGINAL_SAMPLES = {"gsm8k": 1000, "ifeval": 541, "hellaswag": 2000}
TASK_LABELS = {"gsm8k_first": "GSM8K, first answer (%)", "ifeval": "IFEval, strict prompt (%)",
               "hellaswag": "HellaSwag (%)"}

# Reference palette: the first three categorical slots pass all-pairs CVD checks.
COLORS = {"qwen": "#2a78d6", "gemma": "#eb6834", "llama": "#1baf7a"}
ORIGINAL = "llama original"
MUTED = "#8a8985"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"

# lm-eval's gsm8k flexible-extract filter and exact_match normalization.
NUMBER = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
# Start of a self-invented follow-up question after the model's own answer.
NEW_QUESTION = re.compile(r"\[Question\]|\n\s*Question\b|\n\s*Q:|\bQ: ")


def normalize(text: str) -> str:
    text = re.sub(r"(?s).*#### ", "", text)
    for pattern in (",", r"\$", r"\.$"):
        text = re.sub(pattern, "", text)
    return text.strip().lower()


def last_number(text: str) -> str:
    matches = NUMBER.findall(text)
    if not matches:
        return "[invalid]"
    return matches[-1][0] or matches[-1][1]


def gsm8k_rescore(samples_file: Path) -> dict | None:
    """Official flexible-extract accuracy, and accuracy on the first answer only."""
    if not samples_file.is_file():
        return None
    rows = [row for row in json.loads(samples_file.read_text(encoding="utf-8"))["gsm8k"]
            if row["filter"] == "flexible-extract"]
    official = first = continued = 0
    for row in rows:
        response, target = row["resps"][0][0], normalize(row["target"])
        official += normalize(last_number(response)) == target
        first += normalize(last_number(NEW_QUESTION.split(response)[0])) == target
        continued += bool(NEW_QUESTION.search(response))
    # Guard: the re-implementation must agree with the harness score.
    if official != sum(row["exact_match"] for row in rows):
        raise RuntimeError(f"GSM8K re-implementation disagrees with lm-eval: {samples_file}")
    return {"gsm8k_first": 100 * first / len(rows),
            "gsm8k_continued": 100 * continued / len(rows)}


def level(run: str) -> str | None:
    if run == "BF16-pure-sweep":
        return "BF16"
    if run.startswith("pure-") and run.endswith("-sweep"):
        return run[len("pure-"):-len("-sweep")].upper()
    return None


def tensor_mix(path: Path) -> str:
    """Share of weights per tensor type, e.g. 'Q4_0 76%, Q2_K 24%'."""
    try:
        sys.path.insert(0, str(LLAMA_BUILD_DIR.parents[1] / "gguf-py"))
        from gguf import GGUFReader
    except ImportError:
        return ""
    counts = Counter()
    for tensor in GGUFReader(path).tensors:
        if tensor.tensor_type.name != "F32":  # norms and biases, <1% of weights
            counts[tensor.tensor_type.name] += int(tensor.n_elements)
    total = sum(counts.values())
    return ", ".join(f"{name} {count / total:.0%}" for name, count in counts.most_common())


def summary_rows(family: str, table: pd.DataFrame, experiment_dir: Path | None,
                 samples: dict) -> list[dict]:
    """One row per quantization level with bits per weight, scores, SE, and KL."""
    base_size = table.loc["BF16-pure-sweep", "size_mib"]
    kl_means = [col for col in table if col.startswith("kl_") and col.endswith("_mean")]
    models = {config.name: config.model_file for config in family_configs(family)} \
        if family in FAMILIES else {}
    rows = []
    for run, values in table.iterrows():
        quant = level(str(run))
        if quant is None:
            continue
        row = {"family": family, "level": quant, "size_mib": values["size_mib"],
               "bits_per_weight": 16 * values["size_mib"] / base_size,
               "gsm8k": values["gsm8k"], "ifeval": values["ifeval"],
               "hellaswag": values["hellaswag"],
               "kl_mean": values[kl_means].mean() if kl_means else math.nan}
        rescored = gsm8k_rescore(experiment_dir / str(run) / "samples.json") \
            if experiment_dir is not None else None
        # Without saved samples (original GPU sweep), the official score is the only one.
        row.update(rescored or {"gsm8k_first": row["gsm8k"], "gsm8k_continued": math.nan})
        for task in ("gsm8k_first", "ifeval", "hellaswag"):
            p, n = row[task] / 100, samples[task.split("_")[0]]
            row[f"{task}_se"] = 100 * math.sqrt(p * (1 - p) / n)
        model = models.get(str(run))
        row["tensor_types"] = tensor_mix(model) if model is not None and model.is_file() else ""
        rows.append(row)
    return rows


def load_summary() -> pd.DataFrame:
    rows = []
    for family, spec in FAMILIES.items():
        experiment = RESULTS / spec["experiment"]
        summary = experiment / "summary.csv"
        if summary.is_file():
            rows += summary_rows(family, pd.read_csv(summary, index_col=0), experiment, SAMPLES)
    if ORIGINAL_LLAMA.is_file():
        rows += summary_rows(ORIGINAL, pd.read_csv(ORIGINAL_LLAMA, index_col=0), None,
                             ORIGINAL_SAMPLES)
    table = pd.DataFrame(rows)
    table["level"] = pd.Categorical(table["level"], LEVELS, ordered=True)
    return table.sort_values(["family", "level"]).reset_index(drop=True)


# --- Figures ---------------------------------------------------------------


def line_style(family: str) -> dict:
    if family == ORIGINAL:
        return dict(color=MUTED, linestyle="--", linewidth=2, marker="o", markersize=5, zorder=2)
    return dict(color=COLORS[family], linewidth=2, marker="o", markersize=6, zorder=3)


def legend_below(fig, ax, ncol: int) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, frameon=False,
               fontsize=9, labelcolor=INK_SECONDARY)










# --- KV-cache comparison -----------------------------------------------------
def kv_table() -> pd.DataFrame:
    """Quality spread and memory per KV-cache setting in the CPU workload runs."""
    data = pd.read_csv(KV_SUMMARY)
    data["kv"] = "K " + data["k_type"] + " / V " + data["v_type"]
    quality = [col for col in data if col.endswith("_quality")]
    data["task"] = data[quality].idxmax(axis=1, skipna=True).str.replace("_quality", "")
    data["quality"] = 100 * data[quality].max(axis=1)
    return data[["task", "kv", "sample_limit", "quality", "peak_rss_delta_mb",
                 "prompt_tokens_per_second"]]




def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = load_summary()
    columns = ["family", "level", "size_mib", "bits_per_weight", "tensor_types",
               "gsm8k", "gsm8k_first", "gsm8k_first_se", "gsm8k_continued",
               "ifeval", "ifeval_se", "hellaswag", "hellaswag_se", "kl_mean"]
    table[columns].round(4).to_csv(OUTPUT / "summary_table.csv", index=False)
    if KV_SUMMARY.is_file():
        kv = kv_table()
        kv.round(2).to_csv(OUTPUT / "kv_cache_table.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table[columns].round(3).to_string(index=False))
    print(f"\nSaved tables to {OUTPUT}")


if __name__ == "__main__":
    main()
