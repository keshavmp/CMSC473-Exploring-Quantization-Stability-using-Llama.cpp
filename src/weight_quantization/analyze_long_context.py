"""Tables for the Llama context-length x weight-quantization runs.

    python -m src.weight_quantization.analyze_long_context

Reads every finished run in results/weight_quantization/Llama_Long_Context/, the pure sweep
(GSM8K at padding 0) and task15's summary (KV-cache comparison), and writes to
results/weight_quantization/Llama_Long_Context/findings/.
Unfinished runs are simply missing, so this can be re-run after every night.
"""
import json
import math
from pathlib import Path


import pandas as pd

from src.weight_quantization.analyze_family_results import INK
from src.weight_quantization.run_long_context import BASE, EXPERIMENT, PARTS

RUNS = BASE.results_dir
RESULTS = RUNS.parent
TASK15_SUMMARY = (BASE.project_root / "results" / "kv_cache" / "task15_long_context_results"
                  / "statistics" / "task15_long_context_summary.csv")
OUTPUT = RUNS / "findings"
PURE_SWEEP = RESULTS / "Llama_Pure_Sweep"
GSM8K_LEVELS = ["BF16", "Q8", "Q6", "Q4", "Q3"]
GSM8K_PADDINGS = [0, 4096, 16384]

LEVELS = ["Q2", "Q3", "Q4", "Q5", "Q6", "Q8", "BF16", "Q2_K-mixed"]
# Sequential ramp: quant levels are ordered, so lighter = fewer bits.
COLORS = {"Q2": "#c6dbef", "Q3": "#9ecae1", "Q4": "#4292c6", "Q5": "#2171b5",
          "Q6": "#08519c", "Q8": "#08306b", "BF16": INK, "Q2_K-mixed": "#eb6834"}
TASK_LABELS = {"niah_multikey_2": "niah_multikey_2 (find 1 key among similar keys)",
               "ruler_vt": "ruler_vt (follow a chain of variable assignments)",
               "niah_single_1": "niah_single_1 (find 1 needle)"}
# Night 1 ran with llama-server's default 8 GB RAM prompt cache, which kept
# every past prompt's KV state and inflated peak memory by ~2 GB.
CACHE_ON_RUNS = {run.name for run in PARTS["night1"]}


def sample_scores(run_dir: Path, length: int) -> dict[str, float]:
    samples = json.loads((run_dir / "samples.json").read_text())
    return {str(s["doc_id"]): float(s[str(length)]) for s in samples}


def standard_error(scores) -> float:
    scores = list(scores)
    n = len(scores)
    if n < 2:
        return float("nan")
    mean = sum(scores) / n
    return math.sqrt(sum((x - mean) ** 2 for x in scores) / (n - 1) / n)


def load_runs(folder: Path) -> pd.DataFrame:
    rows = []
    for stats_file in sorted(folder.glob("*/stats.json")):
        stats = json.loads(stats_file.read_text())
        row = {k: v for k, v in stats.items() if not isinstance(v, (dict, list))}
        if row.get("kind") == "ruler":
            scores = sample_scores(stats_file.parent, row["length"])
            row["accuracy_se"] = standard_error(scores.values())
        row["cache_ram_on"] = stats.get("cache_ram_mib", 0) != 0 or (
            folder == RUNS and row["run"] in CACHE_ON_RUNS)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_gaps(table: pd.DataFrame) -> pd.DataFrame:
    """Level minus BF16 on the same questions, with a paired standard error."""
    rows = []
    ruler = table[table.kind == "ruler"]
    for _, row in ruler[ruler.level != "BF16"].iterrows():
        base = ruler[(ruler.level == "BF16") & (ruler.task == row.task) & (ruler.length == row.length)]
        if base.empty:
            continue
        quant = sample_scores(RUNS / row.run, row.length)
        ref = sample_scores(RUNS / base.iloc[0].run, row.length)
        diffs = [quant[d] - ref[d] for d in quant if d in ref]
        rows.append({"task": row.task, "level": row.level, "length": row.length,
                     "gap": sum(diffs) / len(diffs), "gap_se": standard_error(diffs),
                     "questions": len(diffs)})
    return pd.DataFrame(rows)










def clean_memory(table: pd.DataFrame) -> pd.DataFrame:
    """Peak server memory per (level, length), only from runs without the RAM
    prompt cache. Memory barely depends on the task, so the max over tasks is used."""
    ruler = table[(table.kind == "ruler") & ~table.cache_ram_on]
    memory = ruler.groupby(["level", "length"], as_index=False)[["peak_rss_mb", "baseline_rss_mb"]].max()
    memory["peak_gb"] = memory.peak_rss_mb / 1024
    return memory




def kl_table(table: pd.DataFrame) -> pd.DataFrame:
    """KL from BF16 per window. Window W scores positions W/2..W of each chunk,
    over the same 32K tokens of essays, so a larger window means later positions."""
    rows = []
    for _, row in table[table.kind == "kl"].iterrows():
        essays = json.loads((RUNS / row.run / "kl.json").read_text())["domains"]["essays"]
        rows.append({"level": row.level, "window": row.length,
                     "scored_positions": f"{row.length // 2}-{row.length}",
                     "kl_mean": essays["mean"], "kl_median": essays["median"],
                     "kl_p95": essays["p95"], "kl_uncertainty": essays["uncertainty"],
                     "scored_tokens": essays["tokens"], "peak_rss_mb": row.peak_rss_mb,
                     "wall_seconds": row.wall_seconds})
    kl = pd.DataFrame(rows)
    if kl.empty:
        return kl
    first = kl[kl.window == kl.window.min()].set_index("level").kl_mean
    kl["change_from_smallest_window"] = [m / first[lv] - 1 if first.get(lv) else float("nan")
                                         for lv, m in zip(kl.level, kl.kl_mean)]
    return kl.sort_values(["level", "window"])




def needle_depths(table: pd.DataFrame) -> pd.DataFrame:
    """Per-question needle depth for niah_multikey_2: where the answer sits in
    the haystack, as a fraction of the text before the question."""
    rows = []
    runs = table[(table.kind == "ruler") & (table.task == "niah_multikey_2")]
    for _, row in runs.iterrows():
        samples = json.loads((RUNS / row.run / "samples.json").read_text())
        for s in samples:
            text, answer = s["doc"]["input"], s["doc"]["outputs"][0]
            end = text.rfind("What is the special magic number")
            position = text.find(answer)
            if position < 0 or end <= 0:
                continue
            rows.append({"level": row.level, "length": row.length, "doc_id": str(s["doc_id"]),
                         "depth": position / end, "score": float(s[str(row.length)])})
    return pd.DataFrame(rows)


def summarize_needle_depth(depths: pd.DataFrame) -> pd.DataFrame:
    """Accuracy by depth quarter, pooled over lengths of 8K and above (4K is near 100%)."""
    part = depths[depths.length >= 8192].copy()
    part["quarter"] = (part.depth * 4).clip(upper=3.999).astype(int)
    summary = part.groupby(["level", "quarter"]).score.agg(["mean", "count"]).reset_index()
    summary["se"] = [math.sqrt(m * (1 - m) / n) if n > 1 else float("nan")
                     for m, n in zip(summary["mean"], summary["count"])]
    return summary


def task15_table() -> pd.DataFrame:
    if not TASK15_SUMMARY.is_file():
        return pd.DataFrame()
    t15 = pd.read_csv(TASK15_SUMMARY)
    return pd.DataFrame({
        "study": "task15 (KV cache varied, weights mixed Q2_K, Apple GPU, 50 Q)",
        "weights": "Q2_K-mixed", "kv_cache": t15.k_type, "length": t15.context_length,
        "accuracy": t15.quality, "questions": t15.sample_limit,
        "seconds_per_question": t15.evaluation_seconds / t15.sample_limit,
        "peak_rss_mb": t15.peak_server_rss_mb})


def weight_vs_kv(table: pd.DataFrame) -> pd.DataFrame:
    ours = table[(table.kind == "ruler") & (table.task == "niah_single_1")]
    mine = pd.DataFrame({
        "study": "this study (weights varied, f16 KV cache, Intel CPU, 20 Q)",
        "weights": ours.level, "kv_cache": "f16", "length": ours.length,
        "accuracy": ours.accuracy, "questions": ours.questions,
        "seconds_per_question": ours.seconds_per_question, "peak_rss_mb": ours.peak_rss_mb})
    return pd.concat([mine, task15_table()], ignore_index=True)




def accuracy_cost(table: pd.DataFrame) -> pd.DataFrame:
    """Mean of niah_multikey_2 and ruler_vt per (level, length), with time and
    clean peak memory. 'frontier' marks points no other point beats on both
    accuracy and that cost."""
    hard = table[(table.kind == "ruler") & table.task.isin(["niah_multikey_2", "ruler_vt"])]
    both = hard.groupby(["level", "length"]).filter(lambda g: g.task.nunique() == 2)
    points = both.groupby(["level", "length"], as_index=False).agg(
        accuracy=("accuracy", "mean"), seconds_per_question=("seconds_per_question", "mean"))
    memory = clean_memory(table)[["level", "length", "peak_gb"]]
    points = points.merge(memory, on=["level", "length"], how="left")
    for cost in ("seconds_per_question", "peak_gb"):
        flags = []
        for _, p in points.iterrows():
            if pd.isna(p[cost]):
                flags.append(False)
                continue
            beaten = points[(points[cost] <= p[cost]) & (points.accuracy >= p.accuracy)
                            & ((points[cost] < p[cost]) | (points.accuracy > p.accuracy))]
            flags.append(beaten.empty)
        points[f"frontier_{cost}"] = flags
    return points




def gsm8k_scores(level: str, padding: int) -> dict[int, float] | None:
    """Per-question exact match. Padding 0 is the pure sweep's flexible-extract score."""
    if padding == 0:
        name = "BF16-pure-sweep" if level == "BF16" else f"pure-{level.lower()}-sweep"
        path = PURE_SWEEP / name / "samples.json"
        if not path.is_file():
            return None
        rows = [r for r in json.loads(path.read_text())["gsm8k"] if r["filter"] == "flexible-extract"]
        return {int(r["doc_id"]): float(r["exact_match"]) for r in rows}
    path = RUNS / f"gsm8k-{level.lower()}-pad{padding // 1024}k" / "samples.json"
    if not path.is_file():
        return None
    return {int(r["doc_id"]): float(r["exact_match"]) for r in json.loads(path.read_text())}


def gsm8k_table() -> pd.DataFrame:
    """Accuracy at each padding, on the first 50 and first 100 questions, with
    the paired change from padding 0 on the same questions."""
    rows = []
    for level in GSM8K_LEVELS:
        base = gsm8k_scores(level, 0)
        for padding in GSM8K_PADDINGS:
            scores = gsm8k_scores(level, padding)
            if scores is None or base is None:
                continue
            for first in (50, 100):
                ids = [i for i in range(first) if i in scores and i in base]
                if len(ids) < first:
                    continue
                diffs = [scores[i] - base[i] for i in ids]
                rows.append({"level": level, "padding": padding, "questions": first,
                             "accuracy": sum(scores[i] for i in ids) / first,
                             "accuracy_se": standard_error(scores[i] for i in ids),
                             "change_from_pad0": sum(diffs) / first,
                             "change_se": standard_error(diffs)})
    return pd.DataFrame(rows)




def accuracy_table(table: pd.DataFrame) -> pd.DataFrame:
    ruler = table[table.kind == "ruler"].copy()
    ruler["cell"] = [f"{a * 100:.0f} ± {s * 100:.0f}" for a, s in zip(ruler.accuracy, ruler.accuracy_se)]
    wide = ruler.pivot_table(index=["task", "level"], columns="length", values="cell", aggfunc="first")
    wide.columns = [f"{c // 1024}K" for c in wide.columns]
    order = {level: i for i, level in enumerate(["BF16", "Q8", "Q6", "Q5", "Q4", "Q3", "Q2", "Q2_K-mixed"])}
    return wide.reset_index().sort_values(["task", "level"], key=lambda s: s.map(order) if s.name == "level" else s)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = load_runs(RUNS)
    if table.empty:
        raise SystemExit(f"No finished runs in {RUNS}")
    columns = ["run", "kind", "task", "level", "length", "accuracy", "accuracy_se", "kl_mean",
               "seconds_per_question", "mean_time_to_first_token_s", "prompt_tokens_per_second",
               "generation_tokens_per_second", "mean_prompt_tokens", "cache_hit_rate",
               "baseline_rss_mb", "peak_rss_mb", "kv_cache_mib", "model_file_mib",
               "cache_ram_on", "wall_seconds"]
    table.reindex(columns=columns).sort_values(["kind", "task", "length", "level"]).to_csv(
        OUTPUT / "summary_long_context.csv", index=False)
    accuracy_table(table).to_csv(OUTPUT / "ruler_accuracy_table.csv", index=False)
    gaps = paired_gaps(table)
    gaps.sort_values(["task", "level", "length"]).to_csv(OUTPUT / "quant_gap_vs_bf16.csv", index=False)
    gsm = gsm8k_table()
    if not gsm.empty:
        gsm.to_csv(OUTPUT / "gsm8k_padding.csv", index=False)
    kl = kl_table(table)
    if not kl.empty:
        kl.to_csv(OUTPUT / "kl_vs_window.csv", index=False)
    depths = needle_depths(table)
    if not depths.empty:
        depths.to_csv(OUTPUT / "needle_depth_samples.csv", index=False)
        summarize_needle_depth(depths).to_csv(
            OUTPUT / "needle_depth.csv", index=False)
    niah = weight_vs_kv(table)
    if not niah.empty:
        niah.sort_values(["study", "weights", "kv_cache", "length"]).to_csv(
            OUTPUT / "weight_vs_kv_niah.csv", index=False)
    points = accuracy_cost(table)
    points.to_csv(OUTPUT / "accuracy_vs_cost.csv", index=False)
    print(f"{len(table)} runs -> {OUTPUT}")


if __name__ == "__main__":
    main()
