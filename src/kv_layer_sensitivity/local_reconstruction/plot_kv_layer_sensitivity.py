"""Visualize per-layer KV-cache reconstruction sensitivity for one prompt.

Generate four layer-wise NMSE plots for K and V cache tensors
quantized to Q8_0 and Q4_0 relative to their original F16 values.

By default, visualize the pilot experiment. Individual workload
samples can also be visualized by specifying their results directory.

Usage:
    python -m src.kv_layer_sensitivity.local_reconstruction.plot_kv_layer_sensitivity

    python -m src.kv_layer_sensitivity.local_reconstruction.plot_kv_layer_sensitivity \
        --results-dir <sample_directory>

Input:
    layer_reconstruction_errors.csv

Output:
    Four PNG plots saved alongside the input CSV.

Workload-level aggregated results are visualized separately by
plot_workload_sensitivity.py.
"""

from pathlib import Path
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "kv_layer_sensitivity"
    / "task31_kv_layer_sensitivity"
    / "pilot"
)


def main():
    """Generate four layer-wise NMSE plots for the selected sample."""

    parser = argparse.ArgumentParser(
        description="Plot per-layer KV-cache reconstruction errors."
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory containing layer_reconstruction_errors.csv",
    )

    args = parser.parse_args()
    results_dir = args.results_dir

    csv_path = results_dir / "layer_reconstruction_errors.csv"

    df = pd.read_csv(csv_path)

    # F16 serves as the reference tensor rather than a plotted configuration.
    for tensor in ["K", "V"]:
        for quantization in ["q8_0", "q4_0"]:

            # Select the configuration and preserve transformer layer order.
            subset = df[
                (df["tensor"] == tensor)
                & (df["quantization"] == quantization)
            ].sort_values("layer")

            fig, ax = plt.subplots(figsize=(9, 5))

            ax.plot(
                subset["layer"],
                subset["normalized_mse_percent"],
                marker="o",
                linewidth=2,
            )

            ax.set_title(
                f"{tensor} Cache: {quantization.upper()} "
                "Reconstruction Error by Layer"
            )

            ax.set_xlabel("Transformer Layer")
            ax.set_ylabel("Normalized MSE (%)")

            ax.set_xticks(range(16))
            ax.grid(True, alpha=0.3)

            fig.tight_layout()

            output = (
                results_dir
                / f"{tensor.lower()}_{quantization}_layer_nmse.png"
            )

            fig.savefig(output, dpi=200)
            plt.close(fig)

            print(f"Saved {output}")


if __name__ == "__main__":
    main()