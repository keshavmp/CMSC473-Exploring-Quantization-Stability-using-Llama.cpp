# Per-Layer KV-Cache Quantization Sensitivity

This directory investigates individual transformer layer sensitivity
to KV-cache quantization using local reconstruction error (NMSE)
and downstream KL divergence.

## Setup

Follow the setup instructions in the root README. Run all Python
commands from the repository root with the virtual environment activated.

Both experiments use Llama-3.2-1B-Instruct with Q2_K weight quantization
and evaluate K and V cache tensors at Q4_0 and Q8_0 precision
relative to F16.

The llama.cpp repository must be located alongside this repository.

Both llama.cpp patches are based on commit:

`4ceb1719101f32637b841206c172f3f058ffc182`

The experiments require separate modified llama.cpp builds:

- `llama_cpp_kv_accessor.patch`: Exposes KV-cache storage for
  tensor extraction.
- `llama_cpp_phase4.patch`: Enables single-layer KV-cache
  precision overrides.

## 1. Local Reconstruction Sensitivity

Measures numerical distortion introduced by quantizing and
reconstructing individual F16 cache tensors offline.

### Scripts

Located in `local_reconstruction/`.

| File | Description |
|---|---|
| `capture_kv.cpp` | Extracts populated F16 K/V cache tensors |
| `quantize_kv.cpp` | Quantizes and reconstructs tensors offline |
| `run_kv_layer_sensitivity.py` | Runs workload experiments |
| `analyze_kv_layer_sensitivity.py` | Calculates reconstruction errors |
| `aggregate_kv_layer_sensitivity.py` | Aggregates sample-level results |
| `analyze_workload_sensitivity.py` | Analyzes sensitivity consistency and rankings |
| `plot_kv_layer_sensitivity.py` | Generates individual sample plots |
| `plot_workload_sensitivity.py` | Generates workload sensitivity profiles |
| `plot_kv_sensitivity_heatmaps.py` | Generates raw and normalized NMSE heatmaps |

### Experimental Configuration

- Workloads: ARC-Easy, MathQA, MMLU College Computer Science
- Samples: 50 per workload
- Transformer layers: 16
- Cache tensors: K and V
- Quantization formats: Q4_0 and Q8_0
- Context capacity: 4096 tokens
- Backend: Metal offloading requested

This produces 9,600 individual reconstruction error measurements.

### Running the Experiments

Apply the KV accessor patch and compile `capture_kv.cpp`
and `quantize_kv.cpp` against the modified llama.cpp build.

The compiled `capture_kv` and `quantize_kv` executables must
be located in `local_reconstruction/`.

```bash
for task in arc_easy mathqa mmlu_college_computer_science; do
    python -m src.kv_layer_sensitivity.local_reconstruction.run_kv_layer_sensitivity \
        --task "$task" --limit 50
done
```

### Aggregation, Analysis, and Plotting

```bash
python -m src.kv_layer_sensitivity.local_reconstruction.aggregate_kv_layer_sensitivity

python -m src.kv_layer_sensitivity.local_reconstruction.analyze_workload_sensitivity

python -m src.kv_layer_sensitivity.local_reconstruction.plot_workload_sensitivity

python -m src.kv_layer_sensitivity.local_reconstruction.plot_kv_sensitivity_heatmaps
```

The aggregation script produces `all_sample_results.csv`
and `workload_summary.csv`.

Results directory:
`results/kv_layer_sensitivity/task31_kv_layer_sensitivity/`

## 2. Downstream KL Divergence

Measures changes in model output distributions when one K or V
cache tensor in one transformer layer is quantized while all
remaining cache tensors stay at F16.

### Scripts

Located in `downstream_kl_divergence/`.

| File | Description |
|---|---|
| `prepare_kv_kl_texts.py` | Prepares Phase 5A workload texts |
| `run_kv_layer_kl.py` | Runs baseline and mixed-precision evaluations |
| `aggregate_kv_layer_kl.py` | Validates and aggregates KL results |
| `analyze_kl_sensitivity.py` | Analyzes downstream sensitivity patterns |
| `plot_kv_layer_kl.py` | Generates KL profiles and heatmaps |
| `test_mixed_kv.cpp` | Validates single-layer precision overrides |

### Experimental Configuration

- Phase 5A: ARC-Easy, MathQA, MMLU College Computer Science
- Phase 5B: UltraChat, GSM8K, MBPP
- Transformer layers: 16
- Cache tensors: K and V
- Quantization formats: Q4_0 and Q8_0
- Baseline KV precision: F16
- Context size: 512 tokens
- Chunks: 2
- Scored token positions: 510 per workload
- Backend: Metal offloading requested

This produces 384 mixed-precision configurations across both phases.

### Running the Experiments

Apply `llama_cpp_phase4.patch` and build the modified llama.cpp
implementation.

The runner expects the modified executable at:

`../llama.cpp/build-task31-phase4/bin/llama-perplexity`

Prepare Phase 5A inputs using the saved local reconstruction prompts:

```bash
python -m src.kv_layer_sensitivity.downstream_kl_divergence.prepare_kv_kl_texts
```

Phase 5B uses the shared workload preparation utilities in `src/kl.py`.

Run both experimental phases:

```bash
python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl \
    --phase phase5a --sweep

python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl \
    --phase phase5b --sweep
```

### Aggregation, Analysis, and Plotting

```bash
python -m src.kv_layer_sensitivity.downstream_kl_divergence.aggregate_kv_layer_kl

python -m src.kv_layer_sensitivity.downstream_kl_divergence.analyze_kl_sensitivity

python -m src.kv_layer_sensitivity.downstream_kl_divergence.plot_kv_layer_kl
```

The aggregation script produces:

- `all_kl_results.csv`
- `phase5a_kl_results.csv`
- `phase5b_kl_results.csv`

Results directory:
`results/kv_layer_sensitivity/task31_kv_layer_sensitivity/kl/`

## 3. NMSE and KL Sensitivity Comparison

Compares local reconstruction sensitivity against downstream
KL divergence using the shared Phase 5A workloads.

| Script | Description |
|---|---|
| `compare_nmse_kl.py` | Compares sensitivity measurements and rankings |
| `plot_nmse_kl_comparison.py` | Generates scatter plots, profiles, and correlation heatmaps |

Run after aggregating both experiments:

```bash
python -m src.kv_layer_sensitivity.compare_nmse_kl
python -m src.kv_layer_sensitivity.plot_nmse_kl_comparison
```

The comparison uses Spearman rank correlation, top-three layer
overlap, and absolute rank differences.

Results directory:
`results/kv_layer_sensitivity/task31_kv_layer_sensitivity/nmse_kl_comparison/`

## Additional Notes

- NMSE measures local numerical distortion rather than downstream
  model quality.
- KL divergence measures output distribution changes rather than
  benchmark accuracy.
- NMSE and KL use different evaluation protocols despite sharing
  source workloads in Phase 5A.
- Aggregation scripts validate experimental completeness.
- Analysis and plotting scripts use existing results and do not
  require additional inference.
- Use `--help` with the experiment runners to view supported arguments.