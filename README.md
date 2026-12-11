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

Browse all saved runs in the [results index](results/README.md).

### Model weights

- **Model families** · [Llama](results/weight_quantization/Llama_Pure_Sweep/), [Gemma](results/weight_quantization/Gemma_Pure_Sweep/), [Qwen](results/weight_quantization/Qwen_Pure_Sweep/) · `python -m src.weight_quantization.run_family_sweep --help`
- [Long-input weight runs](results/weight_quantization/Llama_Long_Context/) · `python -m src.weight_quantization.run_long_context --help`
- [Original Llama sweep](results/weight_quantization/Pure_Sweep/) · `python -m src.weight_quantization.run_evaluation --help`

### Weight sensitivity

- [Weight-block results](results/weight_sensitivity/Block_Sensitivity_Differences/) · `python -m src.weight_sensitivity.sensitivity --help`

### Importance matrix (imatrix)

- [Calibration recovery across precisions](results/imatrix%20recovery/imatrix_recovery_tables/) · `python -m src.importance_matrix.run_imatrix_sweep --help`
- [Q4 chat comparison](results/importance_matrix/imatrix-q4-comparison/) · `python -m src.importance_matrix.chat_evaluation evaluate --help`
- [Calibration statistics](results/importance_matrix/imatrix_analysis/) · `python -m src.importance_matrix.chat_evaluation analyze --help`

### KV cache

- [Workload runs](results/kv_cache/task21_kv_workloads/) · `python -m src.kv_cache.run_kv_cache_experiments --help`
- [Long-input retrieval](results/kv_cache/task15_long_context_results/) · `python -m src.kv_cache.run_long_context_retrieval --help`
- [Key-cache sweep summary](results/kv_cache/task27_k_sweep/long_context/) · `python -m src.kv_cache.report_k_sweep --help`
- [Per-layer sensitivity](results/kv_layer_sensitivity/task31_kv_layer_sensitivity/) · [Layer experiment setup](#advanced-setup)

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

See [Find an experiment](#find-an-experiment) for commands and saved results.

```text
.
├── docs/  # Project findings
├── media/  # Demo and figures
├── models/  # Local GGUF models
├── requirements/  # Dependencies for specific setups
├── results/  # Saved runs and tables, grouped by experiment
├── src/
│   ├── analysis/  # Verify published tables and compare studies
│   ├── importance_matrix/  # Collect calibration data, run sweeps, and measure weight error
│   │   └── chat_evaluation/  # Quantize and evaluate models on chat benchmarks
│   ├── kv_cache/  # Whole-cache workload, retrieval, and key-cache studies
│   ├── kv_layer_sensitivity/  # Compare cache reconstruction error with prediction changes
│   │   ├── downstream_kl_divergence/  # Patch llama.cpp and measure prediction changes
│   │   └── local_reconstruction/  # Capture, compress, and compare cache tensors
│   ├── weight_quantization/  # Model-family and long-input weight sweeps
│   ├── weight_sensitivity/  # Compress and rank individual weight blocks
│   ├── config.py  # Shared model, tool, and experiment settings
│   ├── evaluate.py  # Select benchmark tasks and save their scores
│   ├── experiment.py  # Coordinate evaluation and cleanup
│   ├── gguf.py  # Send generation requests to llama-server
│   ├── kl.py  # Compare next-token probabilities with the reference model
│   ├── quantize.py  # Create quantized GGUF files
│   ├── report.py  # Build score and stability tables
│   └── server.py  # Manage local llama-server processes
└── tests/  # Unit tests organized like src/
```
