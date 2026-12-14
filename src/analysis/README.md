# Weight vs. KV-Cache Quantization Sensitivity

This directory compares weight quantization sensitivity against
KV-cache quantization sensitivity across the 16 transformer
layers of Llama-3.2-1B-Instruct.

## Setup

Follow the setup instructions in the root README. Run all commands
from the repository root with the Python virtual environment activated.

This analysis requires previously generated weight quantization
and per-layer KV-cache sensitivity results.

## Directory Structure

| Script | Description |
|---|---|
| `weight_kv_comparison.py` | Compares weight and KV-cache sensitivity profiles |
| `plot_weight_kv_comparison.py` | Visualizes sensitivity profiles, correlations, and ranking overlap |

## 1. Sensitivity Comparisons

The analysis performs three comparisons:

### Local Reconstruction Error

Compares layer-wise weight quantization error against KV-cache
reconstruction NMSE at nominal Q4 and Q8 precision.

KV-cache sensitivity profiles are normalized within each workload
before averaging across workloads.

### Downstream KL Divergence

Compares weight block sensitivity against individual K and V
cache layer sensitivity across three workload domains:

- Chat (UltraChat)
- Math (GSM8K)
- Code (MBPP)

Weight Q4_K quantization is compared against KV-cache Q4_0
quantization.

### K vs. V Tensor Sensitivity

Compares the relative sensitivity of key and value projection
weights against key and value cache tensors at nominal Q4
and Q8 precision.

## 2. Required Inputs

The following CSV files must exist before running the analysis:

Weight quantization results:

- `results/weight_quantization/published/block_summary.csv`
- `results/weight_quantization/published/tensor_type_summary.csv`
- `results/weight_sensitivity/Block_Sensitivity_Differences/block_sensitivity_summary.csv`

KV-cache sensitivity results:

- `results/kv_layer_sensitivity/task31_kv_layer_sensitivity/aggregated/workload_summary.csv`
- `results/kv_layer_sensitivity/task31_kv_layer_sensitivity/kl/aggregated/phase5b_kl_results.csv`

## 3. Running the Analysis

```bash
python -m src.analysis.weight_kv_comparison
```

The analysis compares sensitivity profiles using:

- Percentage deviation from the profile mean
- Spearman rank correlation
- Mean absolute rank difference
- Top-three and top-five sensitive layer overlap
- Bottom-three sensitive layer overlap
- V-to-K sensitivity ratios

Generated CSV files:

- `comparison_statistics.csv`
- `layer_comparisons.csv`
- `tensor_sensitivity_comparison.csv`

## 4. Plotting

Generate figures using the saved comparison results:

```bash
python -m src.analysis.plot_weight_kv_comparison
```

Generated figures:

- `01_local_error_comparison.png`
- `02_kl_comparison.png`
- `03_spearman_correlations.png`
- `04_layer_overlap.png`

All comparison CSVs and figures are saved under:

`results/analysis/task35_weight_kv_comparison/`

## Additional Notes

- Weight and KV-cache quantization formats are matched by nominal
  precision rather than identical quantization formats.
- Weight and KV-cache experiments use different experimental
  configurations and measurement scales.
- Normalized profiles and rank-based metrics compare relative
  sensitivity patterns rather than directly equating absolute errors.
- Neither script performs additional inference or quantization.