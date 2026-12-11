# How much can we shrink a language model?

Smaller models can use less memory. We wanted to find out what happens to
their answers when we store their numbers with less precision. That's called
**quantization**.

For our CMSC 473 project, we used `llama.cpp` to test two things:

- **Weights** are the numbers the model learned during training.
- The **key-value (KV) cache** stores information about earlier tokens so the
  model can reuse it while generating an answer.

## Demo and findings

Three versions of the same model answer a math question: the original model,
a compressed version, and a version compressed using math examples as a guide.

[![Watch the demo on YouTube](https://img.youtube.com/vi/ws1peoJMpq0/hqdefault.jpg)](https://youtu.be/ws1peoJMpq0)

[Watch the demo on YouTube](https://youtu.be/ws1peoJMpq0)

### [Read the findings](docs/findings.md)

See the condensed report, figures, and links to the saved measurements.

## Setup

### Set up Python

Clone the repository and create a virtual environment with Python 3.12.

```bash
git clone https://github.com/keshavmp/CMSC473-Exploring-Quantization-Stability-using-Llama.cpp.git
cd CMSC473-Exploring-Quantization-Stability-using-Llama.cpp
python -m venv .venv
```

Activate it in Windows PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, run the following command.

```bash
source .venv/bin/activate
```

For the saved-results check alone, install pandas with
`python -m pip install pandas`. For experiments and tests, install the
project dependencies.

```bash
python -m pip install -r requirements.txt
```

On an Intel Mac, install [requirements/mac-intel.txt](requirements/mac-intel.txt)
with `python -m pip install -r requirements/mac-intel.txt`.

### Set up llama.cpp and a model

Install or build `llama.cpp` and point [src/config.py](src/config.py) to
the executables your experiment uses. Put model files in `models/`.
These experiments use **GGUF**, the file format llama.cpp reads.

## Find an experiment

See the [results index](results/README.md) for the saved runs and summaries.

| I want to study | How to run it | Saved results |
| --- | --- | --- |
| Model weights | `python -m src.weight_quantization.run_family_sweep --help` or `python -m src.weight_quantization.run_evaluation --help` | [Weight sweep](results/weight_quantization/Pure_Sweep/) and [weight-block sensitivity](results/weight_sensitivity/Block_Sensitivity_Differences/) |
| Calibration with example prompts | `python -m src.importance_matrix.run_imatrix_sweep --help` or `python -m src.importance_matrix.chat_evaluation --help` | [Recovery tables](results/imatrix%20recovery/README.md) and [calibration analysis](results/importance_matrix/imatrix_analysis/) |
| Long inputs | `python -m src.weight_quantization.run_long_context --help` or `python -m src.kv_cache.run_long_context_retrieval --help` | [Long-input weight findings](results/weight_quantization/Llama_Long_Context/findings/LONG_CONTEXT_FINDINGS.md) and [cache retrieval](results/kv_cache/task15_long_context_results/statistics/task15_long_context_summary.csv) |
| The KV cache | `python -m src.kv_cache.run_kv_cache_experiments --help` or [advanced setup](#advanced-setup) | [Workload results](results/kv_cache/task21_kv_workloads/), [key-cache sweep](results/kv_cache/task27_k_sweep/), and [layer sensitivity](results/kv_layer_sensitivity/task31_kv_layer_sensitivity/) |

## Check the results and run tests

To check the saved tables, run this from the repository root with pandas
installed.

```bash
python -m src.analysis.published_results
```

The check verifies 232 rows across six tables and needs no model or server.
To run the Python tests, use the command below.

```bash
python -m pytest tests -q
```

The [Python tests](tests/) follow the same folders as [the source](src/).
Run one group with `python -m pytest tests/kv_cache -q`. The tests use small
fixtures and mocked requests and need no model weights or running server.
The saved-table check above validates existing results. The [layer
experiments](#advanced-setup) need the patched llama.cpp build and GGUF weights.

## Advanced setup

Scripts that read model tensors use the GGUF reader from your llama.cpp
checkout. Install it with `python -m pip install /path/to/llama.cpp/gguf-py`.
To verify the compact calibration tables, install SciPy and run
`python -m src.analysis.report_imatrix_recovery --verify-tables`.

<details>
<summary>Layer-wise KV experiments and llama.cpp build commands</summary>

These experiments change the precision of one layer's key or value cache
and measure two things. Local reconstruction measures how much the cache
values change after quantization. **KL divergence** measures how much the
model's next-token probabilities change.

### Build the llama.cpp tools

Use separate llama.cpp checkouts at commit
`4ceb1719101f32637b841206c172f3f058ffc182`. In each checkout, run
`git apply --check /absolute/path/to/patch` and then `git apply /absolute/path/to/patch`
with the appropriate patch. The reconstruction runner checks for a sibling
`../llama.cpp` directory. Set `LLAMA_CPP_ROOT` in that runner if your
checkout is elsewhere.

| Experiment | Patch | Build targets |
| --- | --- | --- |
| Local reconstruction | [KV accessor](src/kv_layer_sensitivity/local_reconstruction/llama_cpp_kv_accessor.patch) | `capture_kv`, `quantize_kv` |
| Downstream KL | [Single-layer precision](src/kv_layer_sensitivity/downstream_kl_divergence/llama_cpp_phase4.patch) | `test_mixed_kv`, `llama-perplexity` |

The accessor patch lets the capture tool read the K and V tensors. The
single-layer patch also accepts `LLAMA_KV_OVERRIDE_LAYER`,
`LLAMA_KV_OVERRIDE_TENSOR`, and `LLAMA_KV_OVERRIDE_TYPE`. The KL runner
clears inherited overrides for the baseline and disables attention rotation
for all compared runs.

For each project C++ program, add a target like this to the end of the
patched llama.cpp checkout's `CMakeLists.txt`. Substitute the name and
absolute source path for `quantize_kv` and `test_mixed_kv` as needed.

```cmake
add_executable(capture_kv "/absolute/path/to/capture_kv.cpp")
target_include_directories(capture_kv PRIVATE src ggml/src)
target_link_libraries(capture_kv PRIVATE llama ggml ggml-base ggml-cpu)
target_compile_features(capture_kv PRIVATE cxx_std_17)
```

From the accessor checkout, run:

```bash
cmake -S . -B build-task31 -DBUILD_SHARED_LIBS=OFF
cmake --build build-task31 --config Release --target capture_kv quantize_kv
```

From the single-layer checkout, run:

```bash
cmake -S . -B build-task31-phase4 -DBUILD_SHARED_LIBS=OFF
cmake --build build-task31-phase4 --config Release --target llama-perplexity test_mixed_kv
```

Place `capture_kv` and `quantize_kv` beside their C++ sources. If your
build uses the `.exe` extension, update `CAPTURE` and `QUANTIZE` in
[the reconstruction runner](src/kv_layer_sensitivity/local_reconstruction/run_kv_layer_sensitivity.py).
The KL runner expects `../llama.cpp/build-task31-phase4/bin/llama-perplexity`.
Update `LLAMA_PERPLEXITY` in [the KL runner](src/kv_layer_sensitivity/downstream_kl_divergence/run_kv_layer_kl.py)
if your build uses a different location.

Run `test_mixed_kv` from the project root with the Q2_K model in `models/`.
This native smoke test checks the cache tensor types and verifies that the
model produces finite logits.

### Run the layer experiments

From the repository root, place
`Llama-3.2-1B-Instruct-Q2_K.gguf` in `models/`. Run local reconstruction:

```bash
python -m src.kv_layer_sensitivity.local_reconstruction.run_kv_layer_sensitivity --task arc_easy --limit 50
```

Repeat with `mathqa` and `mmlu_college_computer_science`. Then prepare the
benchmark prompts and run the two KL sweeps. Phase 5A uses the benchmark
prompts. Phase 5B uses held-out chat, code, and math text.

```bash
python -m src.kv_layer_sensitivity.downstream_kl_divergence.prepare_kv_kl_texts
python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl --phase phase5a --sweep
python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl --phase phase5b --sweep
```

### Analyze the saved measurements

These commands read the [saved measurements](results/kv_layer_sensitivity/task31_kv_layer_sensitivity/)
and build the comparison tables. They need no model weights.

```bash
python -m src.kv_layer_sensitivity.local_reconstruction.aggregate_kv_layer_sensitivity
python -m src.kv_layer_sensitivity.local_reconstruction.analyze_workload_sensitivity
python -m src.kv_layer_sensitivity.downstream_kl_divergence.aggregate_kv_layer_kl
python -m src.kv_layer_sensitivity.downstream_kl_divergence.analyze_kl_sensitivity
python -m src.kv_layer_sensitivity.compare_nmse_kl
python -m src.analysis.weight_kv_comparison
```

</details>

## Repository file tree

Use the tree to find experiment code. See the [results index](results/README.md)
for the saved measurements and the [findings](docs/findings.md) for the summary.

```text
.
├── docs/  # Project findings.
├── media/  # Demo and figures.
├── models/  # Local GGUF model files.
├── requirements/  # Python dependencies for specific setups.
├── results/  # Saved measurements and tables.
│   ├── analysis/
│   ├── imatrix recovery/
│   ├── importance_matrix/
│   ├── kv_cache/
│   ├── kv_layer_sensitivity/
│   ├── weight_quantization/
│   └── weight_sensitivity/
├── src/  # Experiment runners and analysis code.
│   ├── analysis/  # Compare results and verify published tables.
│   │   ├── compare_imatrix_recovery.py  # Compare calibration recovery across Llama, Gemma, and Qwen.
│   │   ├── published_results.py  # Check hashes, row counts, and error calculations in the published weight tables.
│   │   ├── report_imatrix_recovery.py  # Audit the matched calibration runs and export recovery tables.
│   │   └── weight_kv_comparison.py  # Compare weight and cache sensitivity across model layers.
│   ├── config.py  # Define experiment settings, model paths, and results paths.
│   ├── evaluate.py  # Select lm-eval tasks and sample limits, then save scores and per-question outputs.
│   ├── experiment.py  # Coordinate model evaluation, KL measurements, and cleanup.
│   ├── gguf.py  # Send generation requests to llama-server and handle retries and parallel workers.
│   ├── importance_matrix/  # Collect calibration data and measure its effect on quantization.
│   │   ├── chat_evaluation/  # Run and analyze the chat-format calibration study.
│   │   │   ├── __init__.py  # Mark the chat evaluation package and describe its entry point.
│   │   │   ├── __main__.py  # Route chat evaluation subcommands to their modules.
│   │   │   ├── backend.py  # Generate chat answers through llama-server.
│   │   │   ├── correlations.py  # Compare calibration statistics with measured model changes.
│   │   │   ├── evaluate.py  # Select lm-eval tasks and sample limits, then save scores and per-question outputs.
│   │   │   ├── generate.py  # Build importance matrices from calibration text.
│   │   │   ├── metrics.py  # Select and validate the benchmark scores.
│   │   │   ├── quantize_runs.py  # Create quantized variants for the chat study.
│   │   │   ├── reports.py  # Summarize benchmark scores and how much accuracy was retained.
│   │   │   ├── research.py  # Analyze imatrix data and build mixed-precision plans.
│   │   │   └── server.py  # Find, start, and stop the llama-server for chat runs.
│   │   ├── imatrix.py  # Prepare calibration text and collect importance matrices.
│   │   ├── imatrix_analysis.py  # Collect or export importance-matrix statistics.
│   │   ├── imatrix_comparison.py  # Run a matched imatrix comparison and record model provenance.
│   │   ├── imatrix_report.py  # Compare imatrix statistics by model, layer, and calibration source.
│   │   ├── imatrix_sweep.py  # Compare no calibration with chat, math, and code calibration at matched precisions.
│   │   ├── precision_statistics.py  # Average tensor and block statistics across calibration texts.
│   │   ├── run_imatrix_sweep.py  # Launch the full imatrix recovery sweep.
│   │   └── weight_reconstruction.py  # Measure weight error using activation statistics.
│   ├── kl.py  # Use llama-perplexity to measure how predictions shift from the BF16 reference.
│   ├── kv_cache/  # Whole-cache experiments and reporting.
│   │   ├── report_k_sweep.py  # Compare key-cache precision with the F16 baseline at the same input length.
│   │   ├── report_kv_cache_long_context.py  # Summarize long-input retrieval scores, speed, and memory.
│   │   ├── report_kv_cache_workload.py  # Summarize cache benchmark runs by workload.
│   │   ├── run_kv_cache_experiments.py  # Run benchmarks with different key and value cache formats.
│   │   └── run_long_context_retrieval.py  # Evaluate retrieval at different input lengths and cache formats.
│   ├── kv_layer_sensitivity/  # Experiments that change one cache layer at a time.
│   │   ├── compare_nmse_kl.py  # Compare cache reconstruction error with changes in predictions.
│   │   ├── downstream_kl_divergence/  # Measure changes in next-token predictions.
│   │   │   ├── aggregate_kv_layer_kl.py  # Combine single-layer KL measurements into summary tables.
│   │   │   ├── analyze_kl_sensitivity.py  # Rank layers by how much cache compression changes predictions.
│   │   │   ├── llama_cpp_base_commit.txt  # Record the llama.cpp revision for the single-layer patch.
│   │   │   ├── llama_cpp_phase4.patch  # Add single-layer key or value precision overrides to llama.cpp.
│   │   │   ├── prepare_kv_kl_texts.py  # Combine saved benchmark prompts for the KL measurements.
│   │   │   ├── run_kv_layer_kl.py  # Measure the prediction changes caused by single-layer overrides.
│   │   │   └── test_mixed_kv.cpp  # Check that the patched cache uses the requested tensor types.
│   │   └── local_reconstruction/  # Capture cache values and measure reconstruction error.
│   │       ├── aggregate_kv_layer_sensitivity.py  # Pool the per-sample cache reconstruction results.
│   │       ├── analyze_kv_layer_sensitivity.py  # Measure error between original and reconstructed cache values.
│   │       ├── analyze_workload_sensitivity.py  # Compare cache reconstruction error across workloads and layers.
│   │       ├── capture_kv.cpp  # Save the original F16 keys and values from a model run.
│   │       ├── llama_cpp_base_commit.txt  # Record the llama.cpp revision for the cache accessor patch.
│   │       ├── llama_cpp_kv_accessor.patch  # Expose the value cache alongside the key cache in llama.cpp.
│   │       ├── quantize_kv.cpp  # Compress saved F16 cache values to Q4 or Q8 and reconstruct them as F32.
│   │       └── run_kv_layer_sensitivity.py  # Capture, reconstruct, and measure cache error for benchmark prompts.
│   ├── quantize.py  # Create a quantized GGUF from the source model.
│   ├── report.py  # Build benchmark and stability tables from saved runs.
│   ├── server.py  # Find model files and manage the llama-server process.
│   ├── weight_quantization/  # Run and analyze weight precision sweeps.
│   │   ├── analyze_family_results.py  # Compare scores, model size, and prediction changes across Llama, Gemma, and Qwen.
│   │   ├── analyze_long_context.py  # Summarize accuracy, cost, and retrieval position across contexts and weight precisions.
│   │   ├── quantize_family.py  # Create quantized weights for each model family.
│   │   ├── report_families.py  # Export per-family benchmark reports.
│   │   ├── run_evaluation.py  # Run the original Llama weight precision sweep.
│   │   ├── run_family_sweep.py  # Run the weight precision sweep across model families.
│   │   └── run_long_context.py  # Measure how input length affects weight quantization.
│   └── weight_sensitivity/  # Measure the effect of compressing individual weight blocks.
│       ├── report_blocks.py  # Rank weight blocks by the extra prediction change over the Q8 control.
│       └── sensitivity.py  # Lower weight precision one block at a time and measure the effect.
└── tests/  # Unit tests grouped by source folder.
    ├── analysis/
    ├── importance_matrix/
    ├── kv_cache/
    ├── kv_layer_sensitivity/
    ├── weight_quantization/
    └── weight_sensitivity/
```
