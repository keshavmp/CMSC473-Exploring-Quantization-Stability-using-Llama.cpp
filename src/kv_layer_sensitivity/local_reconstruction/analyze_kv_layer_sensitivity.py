"""Analyze per-layer KV-cache reconstruction sensitivity.

Compare original F16 KV-cache tensors extracted by capture_kv.cpp
against reconstructed F32 tensors produced by quantize_kv.cpp.

Calculate three reconstruction error metrics:

    1. Mean Squared Error (MSE)
    2. Normalized Mean Squared Error (NMSE)
    3. Maximum Absolute Error

Each input prompt produces 64 measurements:
    16 transformer layers x 2 tensor types x 2 quantization formats.

Usage:
    python -m src.kv_layer_sensitivity.local_reconstruction.analyze_kv_layer_sensitivity --help
    python -m src.kv_layer_sensitivity.local_reconstruction.analyze_kv_layer_sensitivity --results-dir <path>

Output:
    layer_reconstruction_errors.csv

Used by both the pilot and full workload experiments.

These measurements quantify local numerical distortion introduced
by KV-cache quantization, rather than its downstream impact on
model predictions.
"""

from pathlib import Path
import numpy as np

import argparse


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

# Analyze pilot tensors by default unless --results-dir is supplied.
DEFAULT_RESULTS_DIR = Path(
    "results/kv_layer_sensitivity/task31_kv_layer_sensitivity/pilot"
)

RESULTS_DIR = DEFAULT_RESULTS_DIR

# Retained from the initial single-layer diagnostic.
LAYER = 0

# Llama-3.2-1B uses 8 KV heads with 64 values per head,
# giving 512 scalar values per token for each K or V tensor.
VALUES_PER_TOKEN = 512


# ============================================================
# 2. LOAD ORIGINAL F16 CACHE TENSOR
# ============================================================

def load_kv_tensor(layer: int, tensor_type: str) -> np.ndarray:
    """Load an original F16 cache tensor for the selected layer and type.

    Args:
        layer: Transformer layer index (0-15).
        tensor_type: Cache tensor type ("k" or "v").

    Returns:
        F32 array with shape (populated tokens, values per token).
    """

    path = RESULTS_DIR / f"layer{layer}_{tensor_type}_f16.bin"

    values = np.fromfile(path, dtype=np.float16)

    # Require a nonempty tensor containing complete token rows.
    if values.size == 0 or values.size % VALUES_PER_TOKEN != 0:
        raise ValueError(f"Unexpected tensor size: {values.size}")

    # Reconstruct the token-wise shape and convert to F32 without
    # losing precision from the original F16 representation.
    return values.reshape(-1, VALUES_PER_TOKEN).astype(np.float32)


# ============================================================
# 3. DIAGNOSTIC TENSOR STATISTICS
# ============================================================

def analyze_tensor(name: str, values: np.ndarray) -> None:
    """Print tensor dimensions, numerical validity, and statistics.

    Retained from the pilot experiment as a diagnostic utility.
    Not called by the current reconstruction analysis pipeline.
    """

    print(f"\n{name} tensor")

    print(f"  Shape: {values.shape}")
    print(f"  Nonzero values: {np.count_nonzero(values)}")

    print(f"  All finite: {np.isfinite(values).all()}")

    print(f"  Mean: {values.mean():.6f}")
    print(f"  Standard deviation: {values.std():.6f}")
    print(f"  Minimum: {values.min():.6f}")
    print(f"  Maximum: {values.max():.6f}")


# ============================================================
# 4. LOAD RECONSTRUCTED CACHE TENSOR
# ============================================================

def load_reconstructed_tensor(layer, tensor_type, quant_type):
    """Load reconstructed values produced by quantize_kv.cpp.

    Args:
        layer: Transformer layer index.
        tensor_type: Cache tensor type ("k" or "v").
        quant_type: Quantization format ("q8_0" or "q4_0").

    Returns:
        Flattened F32 array containing reconstructed tensor values.
    """

    path = RESULTS_DIR / (
        f"layer{layer}_{tensor_type}_{quant_type}_reconstructed_f32.bin"
    )

    # Read dequantized F32 values rather than compressed quantization blocks.
    return np.fromfile(path, dtype=np.float32)


# ============================================================
# 5. CALCULATE RECONSTRUCTION ERROR METRICS
# ============================================================

def calculate_reconstruction_error(original, reconstructed):
    """Calculate numerical distortion introduced by quantization.

    Both tensors must contain the same scalar values in corresponding
    positions before and after quantization.

    Returns:
        mse: Mean squared reconstruction error.
        normalized_mse: MSE relative to original mean squared magnitude.
        max_absolute_error: Largest absolute element-wise error.
    """

    # Flatten tensors and use F64 arithmetic to reduce rounding
    # error during subtraction, squaring, and averaging.
    # This does not recover information lost during quantization.
    original = original.ravel().astype(np.float64)
    reconstructed = reconstructed.ravel().astype(np.float64)

    if original.shape != reconstructed.shape:
        raise ValueError("Original and reconstructed shapes do not match")

    error = original - reconstructed

    # MSE measures average squared numerical distortion:
    # MSE = mean((original - reconstructed)^2)
    mse = np.mean(error ** 2)

    # NMSE normalizes MSE by the original tensor's mean squared magnitude:
    # NMSE = MSE / mean(original^2)
    #
    # This accounts for differences in numerical scale across layers,
    # workloads, and cache tensor types. Assumes nonzero original energy.
    normalized_mse = mse / np.mean(original ** 2)

    # Maximum absolute error captures the largest individual distortion.
    max_absolute_error = np.max(np.abs(error))

    return mse, normalized_mse, max_absolute_error


# ============================================================
# 6. MAIN RECONSTRUCTION ANALYSIS
# ============================================================

def main():
    """Analyze all 64 layer/tensor/precision configurations for one prompt.

    Load original and reconstructed tensors, calculate reconstruction
    errors, display results, and export the sample-level CSV.
    """

    # Update the active directory used by the tensor-loading functions.
    global RESULTS_DIR

    parser = argparse.ArgumentParser(
        description="Analyze layer-wise KV reconstruction errors"
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing original and reconstructed KV tensors"
    )

    args = parser.parse_args()
    RESULTS_DIR = args.results_dir

    # Llama-3.2-1B contains 16 transformer layers.
    n_layers = 16

    results = []

    # ========================================================
    # ANALYZE ALL RECONSTRUCTION CONFIGURATIONS
    # ========================================================

    # Evaluate 16 layers x 2 tensors x 2 quantization formats.
    for layer in range(n_layers):
        for tensor_type in ["k", "v"]:

            # Reuse the same F16 reference for both quantization formats.
            original = load_kv_tensor(layer, tensor_type)

            for quant_type in ["q8_0", "q4_0"]:

                reconstructed = load_reconstructed_tensor(
                    layer, tensor_type, quant_type
                )

                mse, nmse, max_error = calculate_reconstruction_error(
                    original, reconstructed
                )

                # Convert NMSE from a dimensionless ratio to a percentage.
                # Uppercase tensor labels match the aggregation pipeline.
                results.append({
                    "layer": layer,
                    "tensor": tensor_type.upper(),
                    "quantization": quant_type,
                    "mse": mse,
                    "normalized_mse_percent": nmse * 100,
                    "max_absolute_error": max_error,
                })

    # ========================================================
    # DISPLAY RECONSTRUCTION ERROR RESULTS
    # ========================================================

    print(
        f"{'Layer':<8} {'Tensor':<8} {'Format':<10} "
        f"{'MSE':<16} {'Normalized MSE (%)':<22}"
    )

    # Display MSE and NMSE in the terminal.
    # Maximum absolute error is also retained in the CSV.
    for result in results:
        print(
            f"{result['layer']:<8} "
            f"{result['tensor']:<8} "
            f"{result['quantization']:<10} "
            f"{result['mse']:<16.8f} "
            f"{result['normalized_mse_percent']:<22.6f}"
        )

    # ========================================================
    # EXPORT RESULTS TO CSV
    # ========================================================

    import csv

    output_path = RESULTS_DIR / "layer_reconstruction_errors.csv"

    # Save all 64 measurements alongside the source tensors.
    # These sample-level CSVs are subsequently combined by
    # aggregate_kv_layer_sensitivity.py.
    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved results to {output_path}")


if __name__ == "__main__":
    main()