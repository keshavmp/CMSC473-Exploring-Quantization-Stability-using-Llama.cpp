# Run python -m src.kv_layer_sensitivity.local_reconstruction.analyze_kv_layer_sensitivity --help
"""
Task 31: Layer-wise KV-cache sensitivity — Local reconstruction

Compare the original F16 KV-cache tensors extracted by capture_kv.cpp
against the reconstructed F32 tensors produced by quantize_kv.cpp.

For each transformer layer, cache tensor type, and quantization format,
calculate the following reconstruction error metrics:

    1. Mean Squared Error (MSE)
    2. Normalized Mean Squared Error (NMSE)
    3. Maximum Absolute Error

The results are saved to a CSV file containing 64 measurements per
input prompt (16 layers × 2 tensor types × 2 quantization formats).

These measurements quantify local numerical distortion introduced
by KV-cache quantization, rather than its downstream impact on
model predictions.

Used by both the pilot and full workload experiments.
"""

from pathlib import Path
import numpy as np

import argparse

# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

# Default directory containing the original and reconstructed
# tensors when running the pilot experiment.
DEFAULT_RESULTS_DIR = Path(
    "results/kv_layer_sensitivity/task31_kv_layer_sensitivity/pilot"
)

# The active results directory can be overridden through the
# --results-dir command-line argument during workload experiments.
RESULTS_DIR = DEFAULT_RESULTS_DIR

# Layer index retained from the initial single-layer diagnostic.
# The full experiment iterates over all 16 transformer layers.
LAYER = 0

# Number of cached scalar values per token for each K or V tensor.
#
# Llama-3.2-1B uses:
#     8 KV heads × 64 values per head = 512 values per token.
#
# This dimension is used to reconstruct the token-wise tensor
# shape from the raw binary files.
VALUES_PER_TOKEN = 512


# ============================================================
# 2. LOAD ORIGINAL F16 CACHE TENSOR
# ============================================================

def load_kv_tensor(layer: int, tensor_type: str) -> np.ndarray:
    """
    Load the original F16 cache tensor for a specific transformer
    layer and tensor type.

    Parameters:
        layer: Transformer layer index (0–15).
        tensor_type: Cache tensor type ("k" or "v").

    Returns:
        A two-dimensional F32 NumPy array with shape
        (number of populated tokens, values per token).
    """

    # Construct the filename corresponding to the original tensor
    # saved by capture_kv.cpp.
    path = RESULTS_DIR / f"layer{layer}_{tensor_type}_f16.bin"

    # Read the raw binary values using their original F16 data type.
    values = np.fromfile(path, dtype=np.float16)

    # Ensure that the tensor is nonempty and contains a complete
    # set of cached values for every populated token.
    if values.size == 0 or values.size % VALUES_PER_TOKEN != 0:
        raise ValueError(f"Unexpected tensor size: {values.size}")

    # Reshape the flattened binary data into a token-wise matrix.
    #
    # NumPy infers the number of tokens from the total number
    # of values and the fixed dimension of 512 values per token.
    #
    # Convert to F32 for numerical analysis without losing any
    # precision from the original F16 representation.
    return values.reshape(-1, VALUES_PER_TOKEN).astype(np.float32)


# ============================================================
# 3. DIAGNOSTIC TENSOR STATISTICS
# ============================================================

def analyze_tensor(name: str, values: np.ndarray) -> None:
    """
    Print descriptive statistics for an individual cache tensor.

    This helper was useful during the initial pilot experiment
    for inspecting captured tensors and checking whether their
    values appeared numerically valid.

    It is retained as a diagnostic utility but is not called
    by the current main reconstruction analysis pipeline.
    """

    print(f"\n{name} tensor")

    # Report tensor dimensions and the number of nonzero values.
    print(f"  Shape: {values.shape}")
    print(f"  Nonzero values: {np.count_nonzero(values)}")

    # Check whether the tensor contains NaN or infinite values.
    print(f"  All finite: {np.isfinite(values).all()}")

    # Summarize the distribution and numerical range of the
    # original cache values.
    print(f"  Mean: {values.mean():.6f}")
    print(f"  Standard deviation: {values.std():.6f}")
    print(f"  Minimum: {values.min():.6f}")
    print(f"  Maximum: {values.max():.6f}")


# ============================================================
# 4. LOAD RECONSTRUCTED CACHE TENSOR
# ============================================================

def load_reconstructed_tensor(layer, tensor_type, quant_type):
    """
    Load the reconstructed F32 values produced after quantization
    and dequantization by quantize_kv.cpp.

    Parameters:
        layer: Transformer layer index.
        tensor_type: Cache tensor type ("k" or "v").
        quant_type: Quantization format ("q8_0" or "q4_0").

    Returns:
        A flattened F32 NumPy array containing the reconstructed
        numerical values.
    """

    # Identify the reconstructed tensor associated with the
    # specified layer, cache tensor type, and quantization format.
    path = RESULTS_DIR / (
        f"layer{layer}_{tensor_type}_{quant_type}_reconstructed_f32.bin"
    )

    # Read the dequantized F32 values, not the compressed
    # Q8_0 or Q4_0 integer blocks.
    return np.fromfile(path, dtype=np.float32)


# ============================================================
# 5. CALCULATE RECONSTRUCTION ERROR METRICS
# ============================================================

def calculate_reconstruction_error(original, reconstructed):
    """
    Calculate the numerical distortion introduced by quantization
    and reconstruction of an individual KV-cache tensor.

    Both tensors must contain the same number of scalar values
    in the same order.

    Returns:
        mse: Mean squared reconstruction error.
        normalized_mse: MSE relative to the original tensor's
                        mean squared magnitude.
        max_absolute_error: Largest absolute element-wise error.
    """

    # Flatten both tensors into one-dimensional arrays so that
    # corresponding scalar values can be compared directly.
    #
    # Convert to F64 before performing subtraction, squaring,
    # and averaging to reduce numerical rounding error during
    # metric calculation.
    #
    # This does not restore information lost during quantization.
    original = original.ravel().astype(np.float64)
    reconstructed = reconstructed.ravel().astype(np.float64)

    # Ensure that the original and reconstructed tensors contain
    # the same number of values after flattening.
    if original.shape != reconstructed.shape:
        raise ValueError("Original and reconstructed shapes do not match")

    # Calculate the signed element-wise reconstruction error.
    error = original - reconstructed

    # Mean Squared Error (MSE):
    #
    #     MSE = mean((original - reconstructed)^2)
    #
    # Measures the average squared numerical distortion introduced
    # by quantization across all scalar values in the tensor.
    mse = np.mean(error ** 2)

    # Normalized Mean Squared Error (NMSE):
    #
    #     NMSE = MSE / mean(original^2)
    #
    # Normalize the reconstruction error by the mean squared
    # magnitude of the original tensor.
    #
    # This accounts for differences in numerical scale between
    # transformer layers, workloads, and K/V tensor types,
    # making their relative reconstruction errors more comparable.
    #
    # The calculation assumes that the original tensor has
    # nonzero energy.
    normalized_mse = mse / np.mean(original ** 2)

    # Maximum Absolute Error:
    #
    #     Max Error = max(abs(original - reconstructed))
    #
    # Measures the largest individual reconstruction error,
    # complementing the average error captured by MSE and NMSE.
    max_absolute_error = np.max(np.abs(error))

    return mse, normalized_mse, max_absolute_error


# ============================================================
# 6. CONFIGURE ANALYSIS
# ============================================================

def main():

    # Allow the command-line argument to update the results
    # directory used by the tensor-loading functions.
    global RESULTS_DIR

    parser = argparse.ArgumentParser(
        description="Analyze layer-wise KV reconstruction errors"
    )

    # Accept the directory containing the original F16 tensors
    # and their corresponding reconstructed F32 tensors.
    #
    # During the full workload experiments, the experiment runner
    # supplies the directory associated with each input prompt.
    #
    # When no argument is provided, analyze the pilot tensors.
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing original and reconstructed KV tensors"
    )

    # Parse command-line arguments and update the active directory.
    args = parser.parse_args()
    RESULTS_DIR = args.results_dir

    # Llama-3.2-1B contains 16 transformer layers.
    n_layers = 16

    # Store reconstruction error measurements for every
    # layer, tensor type, and quantization format.
    results = []

    # ============================================================
    # 7. ANALYZE ALL RECONSTRUCTION CONFIGURATIONS
    # ============================================================

    # Evaluate every combination of:
    #     16 transformer layers
    #     2 cache tensor types (K and V)
    #     2 quantization formats (Q8_0 and Q4_0)
    #
    # This produces 64 reconstruction error measurements
    # for each input prompt.
    for layer in range(n_layers):
        for tensor_type in ["k", "v"]:

            # Load the original F16 reference tensor once for
            # the current layer and cache tensor type.
            #
            # Reuse the same reference for both quantization
            # formats to ensure a consistent comparison.
            original = load_kv_tensor(layer, tensor_type)

            for quant_type in ["q8_0", "q4_0"]:

                # Load the corresponding reconstructed F32 tensor.
                reconstructed = load_reconstructed_tensor(
                    layer, tensor_type, quant_type
                )

                # Calculate local numerical distortion between
                # the original and reconstructed tensor values.
                mse, nmse, max_error = calculate_reconstruction_error(
                    original, reconstructed
                )

                # Record the configuration and its error metrics.
                #
                # Convert the dimensionless NMSE ratio into a
                # percentage for easier interpretation.
                #
                # Uppercase tensor labels provide consistent
                # identifiers for subsequent aggregation and plotting.
                results.append({
                    "layer": layer,
                    "tensor": tensor_type.upper(),
                    "quantization": quant_type,
                    "mse": mse,
                    "normalized_mse_percent": nmse * 100,
                    "max_absolute_error": max_error,
                })

    # ============================================================
    # 8. DISPLAY RECONSTRUCTION ERROR RESULTS
    # ============================================================

    # Print a formatted table header for inspecting the results
    # directly in the terminal.
    print(
        f"{'Layer':<8} {'Tensor':<8} {'Format':<10} "
        f"{'MSE':<16} {'Normalized MSE (%)':<22}"
    )

    # Display the MSE and NMSE percentage for every configuration.
    #
    # Fixed decimal precision improves terminal readability.
    # The maximum absolute error is retained in the results
    # dictionary and exported to the CSV file.
    for result in results:
        print(
            f"{result['layer']:<8} "
            f"{result['tensor']:<8} "
            f"{result['quantization']:<10} "
            f"{result['mse']:<16.8f} "
            f"{result['normalized_mse_percent']:<22.6f}"
        )

    # ============================================================
    # 9. EXPORT RESULTS TO CSV
    # ============================================================

    import csv

    # Save the reconstruction error measurements in the same
    # directory as the original and reconstructed tensor files.
    output_path = RESULTS_DIR / "layer_reconstruction_errors.csv"

    # Write all 64 measurements to a structured CSV file.
    #
    # Derive the column names from the first results dictionary
    # so that every recorded metric is included in the output.
    #
    # During the workload experiments, these individual sample
    # CSV files are subsequently combined and summarized by
    # aggregate_kv_layer_sensitivity.py.
    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # Report the location of the generated results file.
    print(f"\nSaved results to {output_path}")


# ============================================================
# 10. PROGRAM ENTRY POINT
# ============================================================

# Execute the complete reconstruction analysis when this file
# is run directly, rather than when it is imported as a module.
if __name__ == "__main__":
    main()