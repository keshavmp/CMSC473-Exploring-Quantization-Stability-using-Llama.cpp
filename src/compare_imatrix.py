"""Do the imatrix-based error estimates predict which blocks and tensor types hurt the model most?

Compares activation-weighted quantization error (a tensor-level table from src/important_imatrix_plots.py)
with the measured sensitivity from src/sensitivity.py (KL added over the BF16 source, BF16 background so that the
precision levels line up). Matching is by precision (Q2, Q4, Q6) and domain (chat, math, code).
    blocks        16 points: block error = mean of its seven tensor errors (her block definition) vs block-sweep KL
    tensor types   7 points: tensor-type error = sum over the 16 blocks vs tensor-sweep KL
    block 1        7 points: the tensors inside block 1 vs the drill-sweep KL (needs drill_sensitivity.csv)
Each comparison is a Spearman rank correlation (1 = same ranking) with a permutation p-value; the block comparison
is also repeated without block 1, because one extreme point can drive a correlation over 16 blocks. It also reports
where blk.1.ffn_down ranks among all tensors by imatrix error: is the tensor the KL results single out flagged?

    python -m src.compare_imatrix --errors "results/important plots/by precision/tensors/weighted_errors.csv"
    python -m src.compare_imatrix --errors errors.csv --value-col relative_error   # compare another error column
    python -m src.compare_imatrix --errors errors.csv --model-col model --domain-col task   # if detection fails
    python -m src.compare_imatrix --errors local_tensor_detail.csv --layer-col layer --type-col tensor_type --model-col precision --domain-col domain --value-col control_error   

The error table needs one row per tensor, model (precision) and domain: a tensor name such as blk.1.ffn_down.weight (or --layer-col and --type-col instead),
a model name containing q2, q4 or q6, a domain name containing chat, math or code, and the error value. Columns are
found by name; pass --tensor-col, --model-col, --domain-col or --value-col if one is ambiguous.
Compare against the error of the plain (no imatrix) quantization, since the sensitivity sweeps used none.
The sweeps also used --pure (one type everywhere). If the table comes from a recipe that mixes types (Q4_K_M keeps Q6_K
on many ffn_down tensors), pass --stored-col stored_type --nominal-only to compare only tensors stored at their own type.
If the table holds more than one model, select Llama 3.2 1B with --only model=NAME (the script lists the models it sees).
Writes imatrix_vs_kl.csv, imatrix_flags.csv and imatrix_vs_kl_blocks.png next to the sensitivity CSVs.
With 16 blocks a correlation needs roughly 0.5 to be significant, and with 7 points roughly 0.8. The three domains
share the same blocks, so treat them as one pattern seen three times, not as nine independent tests.
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter, ScalarFormatter

try:
    from src.config import Config
except ModuleNotFoundError:  # running directly: python src/compare_imatrix.py
    from config import Config

EXPERIMENT = "Block_Sensitivity_Differences"  # results folder written by src/sensitivity.py
LEVELS = [2, 4, 6]    # precisions that both analyses have (Q2_K, Q4_K, Q6_K)
DOMAINS = ["chat", "math", "code"]
PERMUTATIONS = 5000   # random shuffles for the p-value
TENSOR_TYPES = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
TENSOR_RE = re.compile(rf"blk\.(\d+)\.({'|'.join(TENSOR_TYPES)})")
COLUMN_WORDS = {"tensor": ["tensor", "name", "layer"], "model": ["model", "quant", "precision"],
                "domain": ["domain", "task", "dataset"], "value": ["weighted"]}


def find_column(table: pd.DataFrame, kind: str, given: str | None) -> str:
    """The column for tensor / model / domain / value, from the flag or guessed from the name."""
    if given:
        if given not in table.columns:
            raise SystemExit(f"no column '{given}'; columns are: {', '.join(table.columns)}")
        return given
    matches = [c for c in table.columns if any(w in c.lower() for w in COLUMN_WORDS[kind])]
    if len(matches) != 1:
        raise SystemExit(f"could not pick the {kind} column (candidates: {matches or 'none'}); "
                         f"columns are: {', '.join(table.columns)}. Pass --{kind}-col NAME.")
    return matches[0]


def load_errors(path: Path, args: argparse.Namespace) -> pd.DataFrame:
    """One row per tensor, precision level and domain with its imatrix error."""
    raw = pd.read_csv(path)
    for condition in args.only or []:  # keep rows whose COLUMN contains VALUE, e.g. --only model=1B
        column, _, wanted = condition.partition("=")
        if column not in raw.columns:
            raise SystemExit(f"--only: no column '{column}'; columns are: {', '.join(raw.columns)}")
        raw = raw[raw[column].astype(str).str.contains(wanted, case=False, regex=False)]
    if "model" in raw.columns:
        print(f"Models in the error table: {sorted(raw['model'].astype(str).unique())}")
    model, domain, value = (find_column(raw, kind, given) for kind, given in
                            (("model", args.model_col), ("domain", args.domain_col), ("value", args.value_col)))
    if args.layer_col and args.type_col:  # separate block and tensor-type columns instead of one tensor name
        parts = pd.DataFrame({0: pd.to_numeric(raw[args.layer_col], errors="coerce"),
                              1: raw[args.type_col].astype(str).str.extract(f"({'|'.join(TENSOR_TYPES)})")[0]})
    else:
        parts = raw[find_column(raw, "tensor", args.tensor_col)].astype(str).str.extract(TENSOR_RE)
    level = raw[model].astype(str).str.lower().str.extract(r"q([2-8])")[0]
    names = raw[domain].astype(str).str.lower().str.extract(f"({'|'.join(DOMAINS)})")[0]
    table = pd.DataFrame({"block": parts[0], "type": parts[1], "level": level, "domain": names,
                          "stored": raw[args.stored_col].astype(str) if args.stored_col else "",
                          "error": pd.to_numeric(raw[value], errors="coerce")
                          / (pd.to_numeric(raw[args.divide_col], errors="coerce") if args.divide_col else 1)}).dropna()
    if table.empty:
        raise SystemExit(f"no usable rows: need tensor names like blk.1.ffn_down, models containing q2/q4/q6 and "
                         f"chat/math/code domains. First rows: {raw.head(3).to_dict('records')}")
    table[["block", "level"]] = table[["block", "level"]].astype(int)
    table = table[table["level"].isin(LEVELS)]
    distinct = table[["block", "type"]].drop_duplicates()
    print(f"Blocks in the error table: {int(table['block'].min())} to {int(table['block'].max())}; "
          f"{len(distinct)} distinct tensors (a 16-block model has 112)")
    if args.stored_col:
        mixed = table[[not st.upper().startswith(f"Q{lv}") for st, lv in zip(table["stored"], table["level"])]]
        print(f"{len(mixed)} of {len(table)} rows are stored at a type other than the nominal one "
              f"({mixed.groupby(['level', 'stored']).size().to_dict()})")
        if args.nominal_only:  # the sensitivity sweeps used --pure, so compare only tensors stored at the nominal type
            table = table.drop(mixed.index)
    return table.groupby(["block", "type", "level", "domain", "stored"], as_index=False)["error"].mean()


def load_kl(folder: Path) -> dict[str, pd.DataFrame]:
    """KL added over the BF16 source for the BF16-background combinations, by sweep."""
    control = pd.read_csv(folder / "pure_baselines.csv")
    control = control[control["background"] == "bf16"].set_index("domain")["kl_mean"]
    out = {}
    for sweep in ("block", "tensor", "drill"):
        path = folder / f"{sweep}_sensitivity.csv"
        if not path.exists():
            continue
        table = pd.read_csv(path)
        table = table[table["background"] == "bf16"].copy()
        table["level"] = table["target"].str.extract(r"q(\d)")[0].astype(int)
        table["sensitivity"] = table["kl_mean"] - table["domain"].map(control)
        out[sweep] = table[table["level"].isin(LEVELS)]
    return out


def spearman(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Spearman correlation and a two-sided permutation p-value."""
    rx, ry = x.rank().to_numpy(), y.rank().to_numpy()
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(0)
    larger = sum(abs(np.corrcoef(rx, rng.permutation(ry))[0, 1]) >= abs(rho) - 1e-12 for _ in range(PERMUTATIONS))
    return rho, (larger + 1) / (PERMUTATIONS + 1)


def compare(kind: str, predicted: pd.DataFrame, measured: pd.DataFrame, key: str, skip_block1: bool) -> list[dict]:
    """Spearman between the imatrix error and the KL for each precision and domain, plus the domain average."""
    rows = []
    for level in LEVELS:
        for domain in DOMAINS + ["mean of domains"]:
            names = DOMAINS if domain.startswith("mean") else [domain]
            pick = lambda t: t[(t["level"] == level) & (t["domain"].isin(names))]
            a = pick(predicted).groupby(key)["error"].mean()
            b = pick(measured).groupby("changed")["sensitivity"].mean()
            both = pd.concat([a, b], axis=1, keys=["error", "kl"]).dropna()
            if skip_block1:
                both = both.drop(1, errors="ignore")
            if len(both) < 4:
                continue
            rho, p = spearman(both["error"], both["kl"])
            rows.append(dict(comparison=kind + (" without block 1" if skip_block1 else ""), precision=f"Q{level}",
                             domain=domain, n=len(both), rho=round(rho, 2), p=round(p, 4)))
    return rows


def flag_rows(errors: pd.DataFrame) -> pd.DataFrame:
    """Where does blk.1.ffn_down rank among all tensors by imatrix error (1 = highest)?"""
    rows = []
    for (level, domain), group in errors.groupby(["level", "domain"]):
        target = group[(group["block"] == 1) & (group["type"] == "ffn_down")]
        if target.empty:
            continue
        value = float(target["error"].iloc[0])
        down = group[group["type"] == "ffn_down"]
        others = down[down["block"] != 1]["error"]
        rows.append(dict(precision=f"Q{level}", domain=domain, stored_type=target["stored"].iloc[0], error=value,
                         rank_among_all_tensors=int((group["error"] > value).sum() + 1), tensors=len(group),
                         rank_among_ffn_down=int((down["error"] > value).sum() + 1),
                         times_median_other_ffn_down=round(value / others.median(), 2) if len(others) else np.nan))
    return pd.DataFrame(rows)


def save_plot(blocks: pd.DataFrame, kl: pd.DataFrame, path: Path) -> None:
    """Block imatrix error against block KL (mean of the domains), one panel per precision, block 1 in red."""
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(5.2 * len(LEVELS), 4.4), squeeze=False)
    for ax, level in zip(axes[0], LEVELS):
        x = blocks[blocks["level"] == level].groupby("block")["error"].mean()
        y = kl[kl["level"] == level].groupby("changed")["sensitivity"].mean()
        both = pd.concat([x, y], axis=1, keys=["error", "kl"]).dropna()
        for block, row in both.iterrows():
            ax.scatter(row["error"], row["kl"], color="tab:red" if block == 1 else "tab:blue")
            ax.annotate(str(block), (row["error"], row["kl"]), textcoords="offset points", xytext=(4, 3), fontsize=8)
        # The imatrix error of the blocks spans well under one power of ten, so a log x-axis fills with overlapping
        # labels. Use a linear x-axis with about four ticks and one shared scale factor (the "x 10^-4" at the corner).
        x_format = ScalarFormatter(useMathText=True)
        x_format.set_powerlimits((0, 0))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(x_format)
        # KL spans a few powers of ten, so keep y logarithmic, with plain-number labels at 1, 2 and 5 per decade.
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"Q{level}, mean of domains (block 1 in red)")
        ax.set_xlabel("imatrix activation-weighted error of the block")
        ax.set_ylabel("KL added over BF16 (nats)")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--errors", type=Path, required=True, help="tensor-level imatrix error CSV")
    parser.add_argument("--experiment", default=EXPERIMENT, metavar="NAME",
                        help=f"results folder with the sensitivity CSVs (default: {EXPERIMENT})")
    parser.add_argument("--output-dir", type=Path, help="where to write the results (default: the experiment folder)")
    parser.add_argument("--only", action="append", metavar="COLUMN=VALUE",
                        help="keep only rows whose COLUMN contains VALUE (repeatable), e.g. --only model=1B")
    parser.add_argument("--divide-col", metavar="COLUMN",
                        help="divide the error by this column, e.g. reference_energy for an activation-scale-free error")
    parser.add_argument("--stored-col", help="column with the type each tensor is stored at, e.g. stored_type")
    parser.add_argument("--nominal-only", action="store_true",
                        help="with --stored-col: drop tensors not stored at their precision's own type (recipes that mix types)")
    for kind in ("tensor", "model", "domain", "value", "layer", "type"):
        parser.add_argument(f"--{kind}-col", help=f"name of the {kind} column in the error CSV")
    args = parser.parse_args()

    try:
        folder = Config().with_overrides(experiment=args.experiment).results_dir
    except ValueError as error:
        parser.error(str(error))
    for needed in ("pure_baselines.csv", "block_sensitivity.csv", "tensor_sensitivity.csv"):
        if not (folder / needed).exists():
            parser.error(f"no {needed} in {folder}; run python -m src.sensitivity first")
    output_dir = args.output_dir if args.output_dir is not None else folder
    output_dir.mkdir(parents=True, exist_ok=True)

    errors = load_errors(args.errors, args)
    kl = load_kl(folder)
    blocks = errors.groupby(["block", "level", "domain"], as_index=False)["error"].mean()  # her block definition
    types = errors.groupby(["type", "level", "domain"], as_index=False)["error"].sum()    # a type changed in every block
    results = []
    results += compare("blocks", blocks, kl["block"], "block", skip_block1=False)
    results += compare("blocks", blocks, kl["block"], "block", skip_block1=True)
    results += compare("tensor types", types, kl["tensor"], "type", skip_block1=False)
    if "drill" in kl:
        one = errors[errors["block"] == 1]
        drill = kl["drill"].assign(changed=lambda t: t["changed"].str[6:])
        results += compare("tensors in block 1", one, drill, "type", skip_block1=False)
    table = pd.DataFrame(results)
    flags = flag_rows(errors)

    print("Spearman correlation between imatrix error and KL added over BF16:")
    print(table.to_string(index=False))
    print("\nWhere blk.1.ffn_down ranks by imatrix error (1 = highest; the KL results rank it first in block 1):")
    print(flags.to_string(index=False))
    for level in LEVELS:
        if f"Q{level}" not in set(flags["precision"]):
            print(f"Q{level}: blk.1.ffn_down has no row (dropped by --nominal-only, i.e. stored at another type there).")
    table.to_csv(output_dir / "imatrix_vs_kl.csv", index=False)
    flags.to_csv(output_dir / "imatrix_flags.csv", index=False)
    save_plot(blocks, kl["block"], output_dir / "imatrix_vs_kl_blocks.png")
    print(f"\nSaved: {output_dir / 'imatrix_vs_kl.csv'}\nSaved: {output_dir / 'imatrix_flags.csv'}\n"
          f"Saved: {output_dir / 'imatrix_vs_kl_blocks.png'}")


if __name__ == "__main__":
    main()