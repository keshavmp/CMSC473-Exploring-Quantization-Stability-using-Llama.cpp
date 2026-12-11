# Run python -m src.importance_matrix.weight_reconstruction --help
"""Calculation and export of activation-weighted reconstruction error."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys


import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TASKS = ("code", "math", "chat")
TYPES = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
LABELS = ("Attention Q", "Attention K", "Attention V", "Attention output", "FFN gate", "FFN up", "FFN down")


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def relative_energy(frame):
    result = frame.copy()
    if result.duplicated(["task", "tensor"]).any():
        raise ValueError("Repeated reference tensor/domain rows")
    counts = result.groupby("tensor")["task"].nunique()
    if not counts.eq(len(TASKS)).all():
        raise ValueError("Every tensor must have all three calibration domains")
    denominator = result.groupby("tensor")["energy"].transform("mean")
    result["relative_energy"] = result["energy"].div(denominator.where(denominator > 0))
    return result


def input_second_moment(sums, counts):
    sums = np.asarray(sums, dtype=np.float64).reshape(-1)
    counts = np.asarray(counts, dtype=np.float64).reshape(-1)
    if len(counts) != 1 or not np.isfinite(counts[0]) or counts[0] <= 0:
        raise ValueError("This analysis requires a dense tensor with one positive input count")
    moments = sums / counts[0]
    if not np.isfinite(moments).all() or (moments < 0).any():
        raise ValueError("Input second moments must be finite and nonnegative")
    return moments


def weighted_error(second_moments, column_squared_error):
    second_moments = np.asarray(second_moments, dtype=np.float64)
    column_squared_error = np.asarray(column_squared_error, dtype=np.float64)
    if second_moments.shape != column_squared_error.shape or second_moments.ndim != 1:
        raise ValueError("Weight input columns and imatrix dimensions must match")
    # Weight each input column's error by its measured activation energy.
    return float(np.dot(second_moments, column_squared_error))


def column_squared_error(original, quantized, dequantize, rows_per_batch=256):
    if not np.array_equal(original.shape, quantized.shape) or len(original.shape) != 2:
        raise ValueError(f"Weight shapes do not match for {original.name}")
    n_inputs, n_outputs = map(int, original.shape)
    result = np.zeros(n_inputs, dtype=np.float64)
    # Dequantize in batches to bound the temporary memory needed.
    for start in range(0, n_outputs, rows_per_batch):
        end = min(start + rows_per_batch, n_outputs)
        source = dequantize(original.data[start:end], original.tensor_type).reshape(end - start, n_inputs)
        quant = dequantize(quantized.data[start:end], quantized.tensor_type).reshape(end - start, n_inputs)
        difference = np.subtract(quant, source, dtype=np.float64)
        if not np.isfinite(difference).all():
            raise ValueError(f"Nonfinite weights in {original.name}")
        result += np.einsum("ij,ij->j", difference, difference, dtype=np.float64)
    return result


def tensor_key(name):
    match = re.fullmatch(r"blk\.(\d+)\.([a-z_]+)\.weight", name)
    if not match or match[2] not in TYPES:
        raise ValueError(f"Unexpected tensor: {name}")
    return int(match[1]), TYPES.index(match[2])


def load_inputs(args, gguf):
    inventory = json.loads((args.input / "inventory.json").read_text(encoding="utf-8"))
    references = [item for item in inventory["matrices"] if item["model"] == args.reference.stem]
    if len(references) != 3 or {item["task"] for item in references} != set(TASKS):
        raise ValueError("Exactly one provenanced BF16 matrix per code/math/chat domain is required")
    source_hash = sha256(args.reference)
    vectors, provenance = {}, {}
    stats = pd.read_csv(args.input / "tensor_statistics.csv")
    stats = stats[stats["matrix"].isin({item["matrix"] for item in references})].copy()
    stats["tensor_type"] = stats["tensor"].map(lambda name: TYPES[tensor_key(name)[1]])
    controls = []
    for item in references:
        collection = item["collection"]
        if collection["model_sha256"] != source_hash or sha256(item["path"]) != item["sha256"]:
            raise ValueError("Source model or imatrix no longer matches recorded hashes")
        controls.append({key: collection[key] for key in (
            "context", "chunks", "batch_size", "parse_special", "tool_sha256", "tool_version")})
        reader = gguf.GGUFReader(item["path"])
        tensors = {tensor.name: tensor for tensor in reader.tensors}
        task_vectors = {}
        task_stats = stats[stats["task"] == item["task"]]
        for row in task_stats.itertuples():
            moments = input_second_moment(tensors[row.tensor + ".in_sum2"].data,
                                          tensors[row.tensor + ".counts"].data)
            if not np.isclose(moments.sum(), row.energy, rtol=1e-5, atol=0.001):
                raise ValueError(f"Raw imatrix energy disagrees with CSV: {item['task']} / {row.tensor}")
            task_vectors[row.tensor] = moments
        vectors[item["task"]] = task_vectors
        provenance[item["task"]] = {"path": item["path"], "sha256": item["sha256"],
            "chunks": reader.fields["imatrix.chunk_count"].contents(),
            "chunk_size": reader.fields["imatrix.chunk_size"].contents(),
            "calibration_sha256": collection["calibration_sha256"]}
    if any(control != controls[0] for control in controls[1:]):
        raise ValueError("Reference collection settings differ between domains")
    if any(set(vectors[task]) != set(vectors[TASKS[0]]) for task in TASKS):
        raise ValueError("Reference domains have different tensor coverage")
    models = sorted(args.models_dir.glob("pure-q*.gguf"), key=lambda path: int(re.search(r"q(\d+)", path.stem)[1]))
    if not models:
        raise ValueError("No pure quantized model files found")
    provenance = {"reference": {"path": str(args.reference.resolve()), "sha256": source_hash},
                  "imatrices": provenance, "controls": controls[0],
                  "models": [{"name": model.stem, "path": str(model.resolve()), "sha256": sha256(model)} for model in models],
                  "gguf_reader_sha256": sha256(Path(gguf.__file__).parent / "gguf_reader.py"),
                  "dequantizer_sha256": sha256(Path(gguf.__file__).parent / "quants.py"),
                  "formula_version": 1}
    return stats, vectors, models, provenance


def write_relative_energy(frame, folder):
    frame = relative_energy(frame)
    frame.to_csv(folder / "relative_activation_energy.csv", index=False)


def write_concentration(frame, folder):
    frame[["task", "layer", "tensor", "tensor_type", "entropy_pct", "kurtosis"]].to_csv(
        folder / "importance_concentration.csv", index=False)


def calculate_errors(args, gguf, vectors, models, provenance):
    output = args.output / "activation_weighted_errors.csv"
    manifest = args.output / "weight_error_provenance.json"
    # Reuse the error table only when its inputs and saved hash match.
    if output.exists() and manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved.get("inputs") == provenance and saved.get("csv_sha256") == sha256(output):
            print("Reuse verified activation-weighted errors", flush=True)
            return pd.read_csv(output)
    source_reader = gguf.GGUFReader(args.reference)
    sources = {tensor.name: tensor for tensor in source_reader.tensors}
    readers = {path.stem: gguf.GGUFReader(path) for path in models}
    quantized = {model: {tensor.name: tensor for tensor in reader.tensors} for model, reader in readers.items()}
    names = sorted(vectors[TASKS[0]], key=tensor_key)
    rows = []
    for number, name in enumerate(names, 1):
        original = sources[name]
        for model, tensors in quantized.items():
            quant = tensors[name]
            error = column_squared_error(original, quant, gguf.dequantize, args.row_batch)
            for task in TASKS:
                rows.append({"task": task, "model": model, "precision": model.removeprefix("pure-").upper(),
                             "tensor": name, "layer": tensor_key(name)[0], "tensor_type": TYPES[tensor_key(name)[1]],
                             "n_inputs": int(original.shape[0]), "n_outputs": int(original.shape[1]),
                             "weight_type": quant.tensor_type.name,
                             "weighted_error": weighted_error(vectors[task][name], error)})
        if number % 7 == 0:
            print(f"Weighted errors: {number}/{len(names)} tensors ({name})", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    manifest.write_text(json.dumps({"inputs": provenance, "csv_sha256": sha256(output)}, indent=2), encoding="utf-8")
    return frame


def block_averages(stats, errors):
    """Equal tensor weights within each block; retain domain and precision."""
    for frame, keys in ((stats, ["task", "layer"]),
                        (errors, ["task", "model", "precision", "layer"])):
        coverage = frame.groupby(keys)["tensor_type"].agg(list)
        if not coverage.map(lambda types: len(types) == len(TYPES) and set(types) == set(TYPES)).all():
            raise ValueError("Block averages require exactly one of each of the seven measured tensor types")
    blocks = stats.groupby(["task", "layer"], as_index=False).agg(
        mean_energy=("energy", "mean"), mean_entropy_pct=("entropy_pct", "mean"),
        mean_kurtosis=("kurtosis", "mean"), n_tensors=("tensor_type", "size"))
    counts = blocks.groupby("layer")["task"].agg(set)
    if not counts.map(lambda tasks: tasks == set(TASKS)).all():
        raise ValueError("Every block must have code, math and chat statistics")
    denominator = blocks.groupby("layer")["mean_energy"].transform("mean")
    blocks["relative_energy"] = blocks["mean_energy"].div(denominator.where(denominator > 0))
    block_errors = errors.groupby(["task", "model", "precision", "layer"], as_index=False).agg(
        mean_weighted_error=("weighted_error", "mean"), n_tensors=("tensor_type", "size"))
    return blocks, block_errors


def write_block_tables(stats, errors, folder):
    folder = folder / "by block"
    folder.mkdir(parents=True, exist_ok=True)
    blocks, block_errors = block_averages(stats, errors)
    blocks.to_csv(folder / "block_statistics.csv", index=False)
    block_errors.to_csv(folder / "block_weighted_errors.csv", index=False)

    (folder / "README.txt").write_text(
        "Block-level analysis tables. Tensor-level inputs are in the parent folder.\n\n"
        "Every block average gives equal weight to its seven measured tensor types: " + ", ".join(TYPES) + ".\n"
        "Code, math and chat are kept separate for direct comparison.\n"
        "Figure 1 averages raw tensor energies within a block, then divides by that same block's mean across datasets.\n"
        "It is not an average of the previously normalized per-tensor ratios.\n"
        "Figure 2 averages each tensor's entropy and kurtosis statistics. These are NOT entropy or kurtosis\n"
        "computed from a pooled block activation distribution. Kurtosis concerns dimension-wise mean activations.\n"
        "Figure 3 averages the seven already-calculated tensor weighted errors; it is not a sum or a per-weight mean.\n"
        "This remains an approximate local error measure, not a direct measure of final performance.\n"
        "Shared input activations can appear in multiple tensor types. Block aggregates are not residual-output energy.\n"
        "Only the measured projection tensors are included; embeddings, norms and uncollected output tensors are excluded.\n"
        "CSVs include n_tensors so the seven-tensor averaging denominator can be checked.\n",
        encoding="utf-8")


def write_analysis(stats, errors, provenance, folder):
    relative = relative_energy(stats)
    disagreement = relative.groupby("tensor")["relative_energy"].agg(["min", "max"])
    disagreement["spread"] = disagreement["max"] - disagreement["min"]
    lines = ["Where datasets disagree -> how importance is distributed -> where quantization damages important dimensions", "",
        "All calculations use the BF16 source model's code, math and chat imatrices. Layers are retained.",
        "Figure 1: energy divided by the arithmetic mean across the three domains for the SAME exact tensor.",
        "Figure 2: normalized entropy is computed from the energy distribution across input dimensions.",
        "The existing CLI excess kurtosis is computed from mean input activations across dimensions; it is not",
        "kurtosis of per-token activations or of the imatrix importance values. Large values indicate outlying dimension means.",
        "Figure 3: weighted_error = sum_j E[x_j^2] * sum_i (Wq[i,j] - W[i,j])^2.",
        "Weights W are the original BF16 weights converted to float32; Wq are dequantized stored quantized weights.",
        "Raw imatrix input squared sums are divided by their input counts, not by chunk count.",
        "This is an approximate local error measure, not a direct measure of final performance.",
        "It uses a diagonal input second-moment approximation and omits cross-dimension terms and downstream effects.",
        "Absolute error sums depend on tensor size and output scale, so high scores identify candidates for testing, not proven precision needs.",
        "Energy itself does not establish sensitivity. Compare weighted error across precisions for the same tensor.",
        "Full-file domains have unequal calibration lengths; per-token normalization removes count scaling but not sampling uncertainty.",
        "Only tensors measured by the imatrices are included; embeddings, norms and uncollected output tensors are excluded.", "",
        "Calibration coverage:"]
    for task in TASKS:
        item = provenance["imatrices"][task]
        lines.append(f"  {task}: {item['chunks']} chunks of {item['chunk_size']} tokens.")
    lines += ["", "Largest relative energy disagreements (maximum minus minimum dataset ratio):"]
    for name, row in disagreement.nlargest(8, "spread").iterrows():
        ratios = relative[relative["tensor"] == name].set_index("task")["relative_energy"]
        lines.append(f"  {name}: " + ", ".join(f"{task}={ratios[task]:.3f}" for task in TASKS))
    lines += ["", "Largest activation-weighted errors at the lowest available precision:"]
    lowest = min(errors["precision"].unique(), key=lambda value: int(value[1:]))
    for task in TASKS:
        top = errors[(errors["task"] == task) & (errors["precision"] == lowest)].nlargest(5, "weighted_error")
        lines.append(f"  {task} / {lowest}:")
        lines.extend(f"    {row.tensor}: {row.weighted_error:.6g}" for row in top.itertuples())
    lines += ["", "CSV files contain the analysis values.",
              "No independent calibration repeats were run, so these comparisons do not establish statistical significance."]
    (folder / "README.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "importance_matrix" / "imatrix_full_pure_sweep")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "importance_matrix" / "important plots")
    parser.add_argument("--reference", type=Path, default=ROOT / "models" / "Llama-3.2-1B-Instruct-BF16.gguf")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--gguf-python", type=Path, default=Path(r"C:\llama.cpp\gguf-py"))
    parser.add_argument("--row-batch", type=int, default=256)
    parser.add_argument("--precision-only", action="store_true", help="Regenerate only task-averaged precision comparisons")
    args = parser.parse_args()
    if args.row_batch < 1:
        parser.error("--row-batch must be positive")
    if args.gguf_python.is_dir():
        sys.path.insert(0, str(args.gguf_python))
    gguf = importlib.import_module("gguf")
    args.output.mkdir(parents=True, exist_ok=True)
    stats, vectors, models, provenance = load_inputs(args, gguf)
    if args.precision_only:
        try:
            from src.importance_matrix.precision_statistics import write_precision_comparisons
        except ModuleNotFoundError:
            from precision_statistics import write_precision_comparisons
        calculate_errors(args, gguf, vectors, models, provenance)
        write_precision_comparisons(args.input, args.output, args.reference, vectors, gguf, provenance)
        return
    write_relative_energy(stats, args.output)
    write_concentration(stats, args.output)
    errors = calculate_errors(args, gguf, vectors, models, provenance)
    write_block_tables(stats, errors, args.output)
    try:
        from src.importance_matrix.precision_statistics import write_precision_comparisons
    except ModuleNotFoundError:
        from precision_statistics import write_precision_comparisons
    write_precision_comparisons(args.input, args.output, args.reference, vectors, gguf, provenance)
    write_analysis(stats, errors, provenance, args.output)
    print(f"Saved analysis tables and methods to {args.output}", flush=True)


if __name__ == "__main__":
    main()
