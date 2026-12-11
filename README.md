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

| I want to study | How to run it | Saved results |
| --- | --- | --- |
| Model weights | `python -m src.weight_quantization.run_family_sweep --help` or `python -m src.weight_quantization.run_evaluation --help` | [Weight sweep](results/Pure_Sweep/) and [weight-block sensitivity](results/Block_Sensitivity_Differences/) |
| Calibration with example prompts | `python -m src.importance_matrix.run_imatrix_sweep --help` or `python -m src.importance_matrix.chat_evaluation --help` | [Recovery tables](results/imatrix_recovery_tables/) and [calibration analysis](results/imatrix_analysis/) |
| Long inputs | `python -m src.weight_quantization.run_long_context --help` or `python -m src.kv_cache.run_long_context_retrieval --help` | [Long-input weight findings](results/Llama_Long_Context/findings/LONG_CONTEXT_FINDINGS.md) and [cache retrieval](results/task15_long_context_results/statistics/task15_long_context_summary.csv) |
| The KV cache | `python -m src.kv_cache.run_kv_cache_experiments --help` or [advanced setup](#advanced-setup) | [Workload results](results/task21_kv_workloads/), [key-cache sweep](results/task27_k_sweep/), and [layer sensitivity](results/task31_kv_layer_sensitivity/) |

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

The [Python tests](tests/) cover settings, model requests, metrics, and
report generation. They use small fixtures and mocked requests and need no
model weights or running server. Fresh benchmark runs need GGUF files and
llama.cpp. The [findings](docs/findings.md) link to the saved studies and
their run settings.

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

These commands read the [saved measurements](results/task31_kv_layer_sensitivity/)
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

Each file has a short job description. Expand the results branch for the full list of saved measurements.

```text
.
├── .gitattributes  # Keep line endings consistent for published table checks.
├── .gitignore  # Exclude local model files, caches, and temporary outputs.
├── docs/  # Condensed report.
│   └── findings.md  # Project findings, figures, and result links.
├── media/  # Video demo and figures from the final presentation.
│   ├── 473demo.mp4  # Show how three model versions answer the same math prompt.
│   ├── imatrix-vs-block-sensitivity.png  # Compare imatrix-based error with measured block sensitivity.
│   ├── kv-cache-retrieval.png  # Plot retrieval scores across cache formats and input lengths.
│   ├── weight-accuracy-by-task.png  # Plot benchmark scores by weight preset.
│   └── weight-vs-kv-sensitivity.png  # Compare weight, key-cache, and value-cache sensitivity.
├── models/  # Local GGUF models go here.
│   └── .gitkeep  # Keep the local models directory in Git.
├── README.md  # Introduce the project and show how to use it.
├── requirements/  # Python dependencies for specific setups.
│   ├── imatrix-chat.txt  # List Python dependencies for the chat calibration study.
│   └── mac-intel.txt  # List Python dependencies for Intel Macs.
├── requirements.txt  # List shared Python dependencies.
├── results/  # Saved measurements and tables. Expand the full results tree below.
├── src/  # Experiment runners and analysis code.
│   ├── analysis/  # Compare results and verify published tables.
│   │   ├── compare_imatrix_recovery.py  # Compare calibration recovery across Llama, Gemma, and Qwen.
│   │   ├── published_results.py  # Verify or export the published summary tables.
│   │   ├── report_imatrix_recovery.py  # Audit the matched calibration runs and export recovery tables.
│   │   └── weight_kv_comparison.py  # Compare weight and cache sensitivity across model layers.
│   ├── config.py  # Define experiment settings, model paths, and results paths.
│   ├── evaluate.py  # Run lm-eval tasks against a local llama-server.
│   ├── experiment.py  # Coordinate model evaluation, KL measurements, and cleanup.
│   ├── gguf.py  # Connect the evaluation harness to llama-server.
│   ├── importance_matrix/  # Collect calibration data and measure its effect on quantization.
│   │   ├── chat_evaluation/  # Run and analyze the chat-format calibration study.
│   │   │   ├── __init__.py  # Mark the chat evaluation package and describe its entry point.
│   │   │   ├── __main__.py  # Route chat evaluation subcommands to their modules.
│   │   │   ├── analyze_imatrix_results.py  # Compare saved Metal runs using paired answers.
│   │   │   ├── backend.py  # Generate chat answers through llama-server.
│   │   │   ├── correlations.py  # Compare calibration statistics with measured model changes.
│   │   │   ├── evaluate.py  # Evaluate chat-formatted benchmarks and save scores.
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
│   │   ├── imatrix_sweep.py  # Plan and run calibration comparisons across precisions.
│   │   ├── legacy_chat_evaluation/  # Earlier chat evaluation protocol.
│   │   │   ├── backend.py  # Connect the earlier chat evaluator to llama-server.
│   │   │   └── evaluate.py  # Run the earlier chat-format benchmark protocol.
│   │   ├── precision_statistics.py  # Average tensor and block statistics across calibration texts.
│   │   ├── run_imatrix_comparison.py  # Launch the matched mixed-Q4 imatrix experiment.
│   │   ├── run_imatrix_sweep.py  # Launch the full imatrix recovery sweep.
│   │   ├── task_preflight.py  # Check the requests that lm-eval builds before starting a run.
│   │   └── weight_reconstruction.py  # Measure weight error using activation statistics.
│   ├── kl.py  # Measure changes in next-token probabilities against a reference.
│   ├── kv_cache/  # Whole-cache experiments and reporting.
│   │   ├── report_k_sweep.py  # Summarize the key-cache precision sweep.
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
│   │       ├── quantize_kv.cpp  # Quantize and reconstruct the saved cache values.
│   │       └── run_kv_layer_sensitivity.py  # Capture, reconstruct, and measure cache error for benchmark prompts.
│   ├── quantize.py  # Create a quantized GGUF from the source model.
│   ├── report.py  # Build benchmark and stability tables from saved runs.
│   ├── server.py  # Find model files and manage the llama-server process.
│   ├── weight_quantization/  # Run and analyze weight precision sweeps.
│   │   ├── analyze_family_results.py  # Compare the saved Llama, Gemma, and Qwen results.
│   │   ├── analyze_long_context.py  # Summarize long-input weight quantization experiments.
│   │   ├── quantize_family.py  # Create quantized weights for each model family.
│   │   ├── report_families.py  # Export per-family benchmark reports.
│   │   ├── run_evaluation.py  # Run the original Llama weight precision sweep.
│   │   ├── run_family_sweep.py  # Run the weight precision sweep across model families.
│   │   └── run_long_context.py  # Measure how input length affects weight quantization.
│   └── weight_sensitivity/  # Measure the effect of compressing individual weight blocks.
│       ├── report_blocks.py  # Rank model blocks using saved KL measurements.
│       └── sensitivity.py  # Lower weight precision one block at a time and measure the effect.
└── tests/  # Python unit tests.
    ├── conftest.py  # Set up imports for pytest.
    ├── test_chat_evaluation_inventory.py  # Check how the chat study discovers model files.
    ├── test_chat_evaluation_metrics.py  # Check score selection and benchmark reports.
    ├── test_compare_imatrix_recovery.py  # Check pooled recovery and comparison logic.
    ├── test_config.py  # Check experiment settings and paths.
    ├── test_evaluate.py  # Check task selection and saved evaluation metadata.
    ├── test_experiment.py  # Check orchestration and server cleanup.
    ├── test_experiment_groups.py  # Check how related runs and reports are grouped.
    ├── test_family_sweep.py  # Check model families, sweep plans, and reports.
    ├── test_gguf.py  # Check llama-server requests and response handling.
    ├── test_imatrix.py  # Check calibration formatting and tool arguments.
    ├── test_imatrix_analysis.py  # Check statistics parsing and recorded run settings.
    ├── test_imatrix_comparison.py  # Check matched calibration settings and quantization commands.
    ├── test_imatrix_report.py  # Check how calibration statistics are summarized.
    ├── test_imatrix_sweep.py  # Check sweep plans and score recovery calculations.
    ├── test_kl.py  # Check KL parsing and reference reuse.
    ├── test_legacy_chat_backend.py  # Check the earlier chat backend with mocked responses.
    ├── test_long_context.py  # Check long-input plans, padding, and timing summaries.
    ├── test_precision_statistics.py  # Check how tensor statistics are averaged.
    ├── test_pure_sweep.py  # Check the original Llama sweep and model preflight.
    ├── test_quantize.py  # Check quantization arguments and missing-file errors.
    ├── test_report.py  # Check metric selection and report generation.
    ├── test_report_imatrix_recovery.py  # Check paired comparisons and calibration transfer calculations.
    ├── test_server.py  # Check model lookup and server start and stop behavior.
    └── test_weight_reconstruction.py  # Check activation-weighted error calculations.
```

<details>
<summary>Expand results/ (1,541 files)</summary>

```text
.
└── results/
    ├── Block_Sensitivity_Differences/  # KL measurements from changing one weight block at a time.
    │   ├── blk00-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk00-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk00-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk01-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk01-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk01-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk02-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk02-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk02-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk03-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk03-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk03-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk04-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk04-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk04-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk05-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk05-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk05-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk06-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk06-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk06-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk07-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk07-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk07-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk08-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk08-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk08-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk09-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk09-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk09-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk10-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk10-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk10-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk11-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk11-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk11-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk12-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk12-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk12-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk13-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk13-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk13-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk14-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk14-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk14-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk15-q2_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk15-q4_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── blk15-q6_k/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── block_sensitivity.csv  # Block sensitivity table.
    │   ├── block_sensitivity_summary.csv  # Block sensitivity summary table.
    │   ├── pure-q2/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── pure-q3/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── pure-q4/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── pure-q5/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   ├── pure-q6/
    │   │   └── kl.json  # KL divergence measurements for this run.
    │   └── pure-q8/
    │       └── kl.json  # KL divergence measurements for this run.
    ├── family_comparison.csv  # Benchmark comparison across model families.
    ├── family_sweep_analysis/  # Cross-family findings and supporting tables.
    │   ├── FINDINGS.md  # Findings notes.
    │   ├── kv_cache_table.csv  # KV cache table table.
    │   └── summary_table.csv  # Summary table table.
    ├── Gemma_Pure_Sweep/  # Full Gemma weight sweep.
    │   ├── BF16-pure-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q2-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q3-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q4-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q5-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q6-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q8-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── stability.csv  # Per-question agreement with the reference run.
    │   └── summary.csv  # Combined scores and measurements for this experiment.
    ├── Gemma_Pure_Sweep-limit3/  # Three-question Gemma pilot.
    │   ├── BF16-pure-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q2-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q3-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q4-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q5-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q6-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   └── pure-q8-sweep-limit3/
    │       ├── config.json  # Settings used for this run.
    │       ├── metadata.json  # Model and benchmark details recorded for this run.
    │       └── metrics.json  # Benchmark scores for this run.
    ├── imatrix recovery/  # Supporting files for the calibration recovery study.
    │   ├── data/
    │   │   └── README.md  # Guide to the data in this directory.
    │   ├── llama legacy/
    │   │   ├── publication_files.txt  # List of result files selected for publication.
    │   │   └── README.txt  # README text.
    │   └── README.txt  # README text.
    ├── imatrix-bf16-thread-test/  # Thread-count test for the BF16 model.
    │   └── bf16/
    │       └── config.json  # Settings used for this run.
    ├── imatrix-debug/  # Chat evaluation diagnostic runs.
    │   └── uniform-q4/
    │       └── config.json  # Settings used for this run.
    ├── imatrix-debug-3/  # Three-question chat evaluation diagnostics.
    │   ├── BENCHMARK_REPORT.md  # Benchmark report notes.
    │   ├── benchmark_scores.csv  # Benchmark scores for each model.
    │   ├── stability.csv  # Per-question agreement with the reference run.
    │   ├── summary.csv  # Combined scores and measurements for this experiment.
    │   └── uniform-q4/
    │       ├── config.json  # Settings used for this run.
    │       ├── metadata.json  # Model and benchmark details recorded for this run.
    │       └── metrics.json  # Benchmark scores for this run.
    ├── imatrix-generative-pilot-20/  # Twenty-question generative evaluation pilot.
    │   ├── bf16/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-chat-mixed/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-chat-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-code-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-math-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-uniform-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── mixed-chat/
    │   │   └── config.json  # Settings used for this run.
    │   ├── uniform-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── uniform-q4-chat/
    │   │   └── config.json  # Settings used for this run.
    │   ├── uniform-q4-math/
    │   │   └── config.json  # Settings used for this run.
    │   └── uniform-q6/
    │       └── config.json  # Settings used for this run.
    ├── imatrix-pilot-20/  # Twenty-question calibration pilot.
    │   ├── bf16/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-chat-mixed/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-chat-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-code-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-math-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── legacy-uniform-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── mixed-chat/
    │   │   └── config.json  # Settings used for this run.
    │   ├── mixed-code/
    │   │   └── config.json  # Settings used for this run.
    │   ├── mixed-math/
    │   │   └── config.json  # Settings used for this run.
    │   ├── uniform-q4/
    │   │   └── config.json  # Settings used for this run.
    │   ├── uniform-q4-chat/
    │   │   └── config.json  # Settings used for this run.
    │   ├── uniform-q4-code/
    │   │   └── config.json  # Settings used for this run.
    │   ├── uniform-q4-math/
    │   │   └── config.json  # Settings used for this run.
    │   └── uniform-q6/
    │       └── config.json  # Settings used for this run.
    ├── imatrix-q4-comparison/  # Matched mixed-Q4 calibration results.
    │   ├── accuracy_retention.csv  # Benchmark gains and accuracy retained versus BF16.
    │   ├── benchmark_scores.csv  # Benchmark scores for each model.
    │   ├── chat-q4/
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   ├── performance.json  # Timing and throughput measurements for this run.
    │   │   └── protocol.json  # Evaluation protocol and run settings.
    │   ├── code-q4/
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   ├── performance.json  # Timing and throughput measurements for this run.
    │   │   └── protocol.json  # Evaluation protocol and run settings.
    │   ├── math-q4/
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   ├── performance.json  # Timing and throughput measurements for this run.
    │   │   └── protocol.json  # Evaluation protocol and run settings.
    │   ├── REPORT.md  # Summary of the benchmark runs in this directory.
    │   └── uniform-q4/
    │       ├── metrics.json  # Benchmark scores for this run.
    │       ├── performance.json  # Timing and throughput measurements for this run.
    │       └── protocol.json  # Evaluation protocol and run settings.
    ├── imatrix-samples-test/  # Evaluation sample output checks.
    │   ├── accuracy_retention.csv  # Benchmark gains and accuracy retained versus BF16.
    │   ├── benchmark_scores.csv  # Benchmark scores for each model.
    │   ├── REPORT.md  # Summary of the benchmark runs in this directory.
    │   └── uniform-q4/
    │       ├── metrics.json  # Benchmark scores for this run.
    │       ├── performance.json  # Timing and throughput measurements for this run.
    │       └── protocol.json  # Evaluation protocol and run settings.
    ├── imatrix_analysis/  # Importance-matrix statistics and analysis.
    │   ├── benchmark_scores.csv  # Benchmark scores for each model.
    │   ├── domain_correlations.csv  # Domain correlations table.
    │   ├── experiment_plan.csv  # Experiment plan table.
    │   ├── layer_scores.csv  # Layer scores table.
    │   ├── layer_statistics.csv  # Statistics grouped by model layer.
    │   ├── MODEL_COMPARISON.md  # Model comparison notes.
    │   ├── overrides/
    │   │   ├── mixed-chat.txt  # Tensor precision overrides for this calibration variant.
    │   │   ├── mixed-code.txt  # Tensor precision overrides for this calibration variant.
    │   │   ├── mixed-math.txt  # Tensor precision overrides for this calibration variant.
    │   │   ├── p1-all-high.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-00.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-01.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-02.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-03.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-04.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-05.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-06.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-07.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-08.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-09.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-10.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-11.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-12.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-13.txt  # Tensor precision overrides for this sensitivity run.
    │   │   ├── p1-layer-14.txt  # Tensor precision overrides for this sensitivity run.
    │   │   └── p1-layer-15.txt  # Tensor precision overrides for this sensitivity run.
    │   ├── precision_plan.csv  # Precision plan table.
    │   ├── predicted_layer_ranking.csv  # Predicted layer ranking table.
    │   ├── quality_size_comparison.csv  # Quality size comparison table.
    │   ├── RECOMMENDATION.md  # Recommendation notes.
    │   ├── REPORT.md  # Summary of the benchmark runs in this directory.
    │   ├── shared_tensor_features.csv  # Shared tensor features table.
    │   ├── tensor_statistics.csv  # Statistics for individual model tensors.
    │   └── tensor_types.txt  # Tensor type overrides for quantization.
    ├── imatrix_correlations/  # Correlations between calibration statistics and outcomes.
    │   ├── CORRELATION_REPORT.md  # Correlation report notes.
    │   ├── domain_tensor_correlations.csv  # Domain tensor correlations table.
    │   └── feature_outcome_correlations.csv  # Feature outcome correlations table.
    ├── imatrix_quantization/  # Calibration-guided quantization records.
    │   ├── quantization_runs.csv  # Quantization runs table.
    │   └── REPORT.md  # Summary of the benchmark runs in this directory.
    ├── imatrix_recovery_tables/  # Matched recovery tables across model families.
    │   ├── .gitattributes  # Line-ending rules for the saved result files.
    │   ├── benchmark_by_task.csv  # Benchmark by task table.
    │   ├── block_by_calibration.csv  # Block by calibration table.
    │   ├── block_recovery.csv  # Block recovery table.
    │   ├── layer_type_by_calibration.csv  # Layer type by calibration table.
    │   ├── layer_type_recovery.csv  # Layer type recovery table.
    │   ├── local_tensor_detail.csv  # Local tensor detail table.
    │   ├── manifest.json  # Source files and settings used to produce the results.
    │   ├── output_by_domain.csv  # Output by domain table.
    │   ├── output_recovery.csv  # Output recovery table.
    │   ├── precision_by_calibration.csv  # Precision by calibration table.
    │   ├── precision_recovery.csv  # Precision recovery table.
    │   └── README.md  # Guide to the data in this directory.
    ├── imatrix_statistics/  # Exported importance-matrix statistics.
    │   ├── domain_correlations.csv  # Domain correlations table.
    │   ├── layer_scores.csv  # Layer scores table.
    │   ├── layer_statistics.csv  # Statistics grouped by model layer.
    │   ├── precision_plan.csv  # Precision plan table.
    │   ├── predicted_layer_ranking.csv  # Predicted layer ranking table.
    │   ├── RECOMMENDATION.md  # Recommendation notes.
    │   ├── REPORT.md  # Summary of the benchmark runs in this directory.
    │   ├── shared_tensor_features.csv  # Shared tensor features table.
    │   ├── tensor_statistics.csv  # Statistics for individual model tensors.
    │   └── tensor_types.txt  # Tensor type overrides for quantization.
    ├── Llama_Long_Context/  # Long-input Llama weight results.
    │   ├── findings/
    │   │   ├── accuracy_vs_cost.csv  # Accuracy vs cost table.
    │   │   ├── gsm8k_padding.csv  # GSM8K padding table.
    │   │   ├── kl_vs_window.csv  # KL vs window table.
    │   │   ├── LONG_CONTEXT_FINDINGS.md  # Long context findings notes.
    │   │   ├── needle_depth.csv  # Needle depth table.
    │   │   ├── needle_depth_samples.csv  # Needle depth samples table.
    │   │   ├── quant_gap_vs_bf16.csv  # Quant gap vs BF16 table.
    │   │   ├── ruler_accuracy_table.csv  # Ruler accuracy table table.
    │   │   ├── summary_long_context.csv  # Summary long context table.
    │   │   └── weight_vs_kv_niah.csv  # Weight vs KV niah table.
    │   ├── gsm8k-bf16-pad16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-bf16-pad4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-q3-pad16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-q3-pad4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-q4-pad16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-q4-pad4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-q6-pad16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-q6-pad4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-q8-pad16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── gsm8k-q8-pad4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-bf16-w4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q2-w16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q2-w4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q2-w8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q3-w16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q3-w4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q3-w8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q4-w16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q4-w4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q4-w8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q5-w16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q5-w4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q5-w8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q6-w16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q6-w4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q6-w8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q8-w16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q8-w4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q8-w8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_multikey_2-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_multikey_2-32k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_multikey_2-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_multikey_2-8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_single_1-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-ruler_vt-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-ruler_vt-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-ruler_vt-8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q2-niah_multikey_2-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q2-niah_single_1-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q2-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q2-ruler_vt-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q2_k-mixed-niah_single_1-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q2_k-mixed-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q3-niah_multikey_2-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q3-niah_multikey_2-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q3-niah_multikey_2-8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q3-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q3-ruler_vt-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q3-ruler_vt-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q3-ruler_vt-8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_multikey_2-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_multikey_2-32k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_multikey_2-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_multikey_2-8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_single_1-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-ruler_vt-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-ruler_vt-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-ruler_vt-8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q5-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q6-niah_multikey_2-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q6-niah_multikey_2-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q6-niah_multikey_2-8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q6-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q6-ruler_vt-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q6-ruler_vt-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q6-ruler_vt-8k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   └── ruler-q8-niah_single_1-4k/
    │       ├── config.json  # Settings used for this run.
    │       ├── metrics.json  # Benchmark scores for this run.
    │       └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    ├── Llama_Long_Context-pilot/  # Pilot runs for the long-input weight study.
    │   ├── gsm8k-q4-pad16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── kl-q4-w4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_multikey_2-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_multikey_2-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_single_1-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-ruler_vt-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-bf16-ruler_vt-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_multikey_2-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_multikey_2-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_single_1-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-niah_single_1-4k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   ├── ruler-q4-ruler_vt-16k/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metrics.json  # Benchmark scores for this run.
    │   │   └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    │   └── ruler-q4-ruler_vt-4k/
    │       ├── config.json  # Settings used for this run.
    │       ├── metrics.json  # Benchmark scores for this run.
    │       └── stats.json  # Saved score, timing, memory, and other measurements for this run.
    ├── Llama_Pure_Sweep/  # Full Llama family sweep.
    │   ├── BF16-pure-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q2-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q3-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q4-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q5-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q6-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q8-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── stability.csv  # Per-question agreement with the reference run.
    │   └── summary.csv  # Combined scores and measurements for this experiment.
    ├── Llama_Pure_Sweep-limit3/  # Three-question Llama family pilot.
    │   ├── BF16-pure-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q2-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q3-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q4-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q5-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q6-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   └── pure-q8-sweep-limit3/
    │       ├── config.json  # Settings used for this run.
    │       ├── metadata.json  # Model and benchmark details recorded for this run.
    │       └── metrics.json  # Benchmark scores for this run.
    ├── published/  # Compact verified result tables.
    │   ├── block_dataset_summary.csv  # Block dataset summary table.
    │   ├── block_summary.csv  # Block summary table.
    │   ├── dataset_summary.csv  # Dataset summary table.
    │   ├── experiment_manifest.json  # Run settings, model identities, and file hashes.
    │   ├── imatrix_recovery/
    │   │   ├── benchmark_gains.csv  # Benchmark gains against matched controls.
    │   │   ├── block_local_recovery.csv  # Block local recovery table.
    │   │   ├── calibration_domain_transfer.csv  # Calibration domain transfer table.
    │   │   ├── calibration_task_transfer.csv  # Calibration task transfer table.
    │   │   ├── experiment_manifest.json  # Run settings, model identities, and file hashes.
    │   │   ├── kl_by_domain.csv  # KL by domain table.
    │   │   ├── local_errors_by_domain.csv  # Local errors by domain table.
    │   │   ├── model_metrics.csv  # Model metrics table.
    │   │   ├── README.md  # Guide to the data in this directory.
    │   │   └── tensor_type_local_recovery.csv  # Tensor type local recovery table.
    │   ├── precision_summary.csv  # Precision summary table.
    │   ├── README.md  # Guide to the data in this directory.
    │   ├── tensor_type_dataset_summary.csv  # Tensor type dataset summary table.
    │   └── tensor_type_summary.csv  # Error statistics by weight projection and precision.
    ├── Pure_Sweep/  # Original Llama weight sweep.
    │   ├── BF16-pure-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q2-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q3-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q4-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q5-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q6-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q8-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   └── summary.csv  # Combined scores and measurements for this experiment.
    ├── Qwen_Pure_Sweep/  # Full Qwen weight sweep.
    │   ├── BF16-pure-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q2-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q3-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q4-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q5-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q6-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q8-sweep/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── kl.json  # KL divergence measurements for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── stability.csv  # Per-question agreement with the reference run.
    │   └── summary.csv  # Combined scores and measurements for this experiment.
    ├── Qwen_Pure_Sweep-limit3/  # Three-question Qwen pilot.
    │   ├── BF16-pure-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q2-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q3-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q4-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q5-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   ├── pure-q6-sweep-limit3/
    │   │   ├── config.json  # Settings used for this run.
    │   │   ├── metadata.json  # Model and benchmark details recorded for this run.
    │   │   └── metrics.json  # Benchmark scores for this run.
    │   └── pure-q8-sweep-limit3/
    │       ├── config.json  # Settings used for this run.
    │       ├── metadata.json  # Model and benchmark details recorded for this run.
    │       └── metrics.json  # Benchmark scores for this run.
    ├── task15_long_context_results/  # Long-input KV-cache retrieval runs.
    │   ├── samples/
    │   │   ├── task15_niah_single_1_k-f16_v-f16_ctx-16384_gpu-99_20261027_225921.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-f16_v-f16_ctx-4096_gpu-99_20261025_230957.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-f16_v-f16_ctx-8192_gpu-99_20261026_004255.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-f16_v-q4_0_ctx-4096_gpu-99_20261108_191749.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q4_0_v-f16_ctx-16384_gpu-99_20261108_174010.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q4_0_v-f16_ctx-4096_gpu-99_20261108_020644.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q4_0_v-f16_ctx-8192_gpu-99_20261108_181947.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q4_0_v-q4_0_ctx-16384_gpu-99_20261028_181135.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q4_0_v-q4_0_ctx-4096_gpu-99_20261025_232850.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q4_0_v-q4_0_ctx-8192_gpu-99_20261026_012535.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q8_0_v-f16_ctx-16384_gpu-99_20261108_155855.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q8_0_v-f16_ctx-4096_gpu-99_20261105_151212.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q8_0_v-f16_ctx-8192_gpu-99_20261108_133341.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q8_0_v-q8_0_ctx-16384_gpu-99_20261027_235348.json  # Individual answers from this long-input retrieval run.
    │   │   ├── task15_niah_single_1_k-q8_0_v-q8_0_ctx-4096_gpu-99_20261025_231906.json  # Individual answers from this long-input retrieval run.
    │   │   └── task15_niah_single_1_k-q8_0_v-q8_0_ctx-8192_gpu-99_20261026_010347.json  # Individual answers from this long-input retrieval run.
    │   └── statistics/
    │       ├── task15_long_context_summary.csv  # Task15 long context summary table.
    │       ├── task15_niah_single_1_k-f16_v-f16_ctx-16384_gpu-99_20261027_225921.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-f16_v-f16_ctx-4096_gpu-99_20261025_230957.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-f16_v-f16_ctx-8192_gpu-99_20261026_004255.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-f16_v-q4_0_ctx-4096_gpu-99_20261108_191749.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q4_0_v-f16_ctx-16384_gpu-99_20261108_174010.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q4_0_v-f16_ctx-4096_gpu-99_20261108_020644.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q4_0_v-f16_ctx-8192_gpu-99_20261108_181947.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q4_0_v-q4_0_ctx-16384_gpu-99_20261028_181135.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q4_0_v-q4_0_ctx-4096_gpu-99_20261025_232850.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q4_0_v-q4_0_ctx-8192_gpu-99_20261026_012535.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q8_0_v-f16_ctx-16384_gpu-99_20261108_155855.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q8_0_v-f16_ctx-4096_gpu-99_20261105_151212.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q8_0_v-f16_ctx-8192_gpu-99_20261108_133341.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q8_0_v-q8_0_ctx-16384_gpu-99_20261027_235348.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       ├── task15_niah_single_1_k-q8_0_v-q8_0_ctx-4096_gpu-99_20261025_231906.json  # Retrieval, timing, and memory measurements for this cache configuration.
    │       └── task15_niah_single_1_k-q8_0_v-q8_0_ctx-8192_gpu-99_20261026_010347.json  # Retrieval, timing, and memory measurements for this cache configuration.
    ├── task21_kv_workloads/  # Whole-cache benchmark results by workload and backend.
    │   ├──  cpu/
    │   │   ├── arc_easy/
    │   │   │   ├── f16_f16_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q4_0_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q8_0_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_f16_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q4_0_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q8_0_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_f16_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_q4_0_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   └── q8_0_q8_0_arc_easy_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   ├── gsm8k/
    │   │   │   ├── f16_f16_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q4_0_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q8_0_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_f16_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q4_0_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q8_0_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_f16_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_q4_0_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   └── q8_0_q8_0_gsm8k_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   ├── ifeval/
    │   │   │   ├── f16_f16_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q4_0_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q8_0_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_f16_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q4_0_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q8_0_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_f16_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_q4_0_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   └── q8_0_q8_0_ifeval_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   ├── kv_cache_workload_summary.csv  # KV cache workload summary table.
    │   │   ├── mathqa/
    │   │   │   ├── f16_f16_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q4_0_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q8_0_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_f16_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q4_0_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q8_0_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_f16_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_q4_0_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   └── q8_0_q8_0_mathqa_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   └── mmlu_college_computer/
    │   │       ├── f16_f16_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── f16_q4_0_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── f16_q8_0_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q4_0_f16_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q4_0_q4_0_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q4_0_q8_0_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q8_0_f16_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q8_0_q4_0_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       └── q8_0_q8_0_mmlu_college_computer_science_4096.json  # Score, timing, and memory for this workload and cache configuration.
    │   ├── metal/
    │   │   ├── arc_easy/
    │   │   │   ├── f16_f16_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q4_0_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q8_0_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_f16_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q4_0_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q8_0_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_f16_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_q4_0_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   └── q8_0_q8_0_arc_easy_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   ├── gsm8k/
    │   │   │   ├── f16_f16_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q4_0_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q8_0_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_f16_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q4_0_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q8_0_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_f16_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_q4_0_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   └── q8_0_q8_0_gsm8k_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   ├── ifeval/
    │   │   │   ├── f16_f16_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q4_0_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q8_0_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_f16_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q4_0_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q8_0_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_f16_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_q4_0_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   └── q8_0_q8_0_ifeval_4096_n15.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   ├── kv_cache_workload_summary.csv  # KV cache workload summary table.
    │   │   ├── mathqa/
    │   │   │   ├── f16_f16_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q4_0_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── f16_q8_0_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_f16_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q4_0_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q4_0_q8_0_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_f16_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   ├── q8_0_q4_0_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   │   └── q8_0_q8_0_mathqa_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │   └── mmlu_college_computer_science/
    │   │       ├── f16_f16_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── f16_q4_0_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── f16_q8_0_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q4_0_f16_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q4_0_q4_0_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q4_0_q8_0_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q8_0_f16_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       ├── q8_0_q4_0_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   │       └── q8_0_q8_0_mmlu_college_computer_science_4096_n50.json  # Score, timing, and memory for this workload and cache configuration.
    │   └── n100/
    │       ├── cpu/
    │       │   ├── arc_easy/
    │       │   │   ├── f16_f16_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── f16_q4_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── f16_q8_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q4_0_f16_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q4_0_q4_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q4_0_q8_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q8_0_f16_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q8_0_q4_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   └── q8_0_q8_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   ├── kv_cache_workload_summary.csv  # KV cache workload summary table.
    │       │   ├── mathqa/
    │       │   │   ├── f16_f16_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── f16_q4_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── f16_q8_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q4_0_f16_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q4_0_q4_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q4_0_q8_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q8_0_f16_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   ├── q8_0_q4_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   │   └── q8_0_q8_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │   └── mmlu_college_computer_science/
    │       │       ├── f16_f16_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │       ├── f16_q4_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │       ├── f16_q8_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │       ├── q4_0_f16_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │       ├── q4_0_q4_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │       ├── q4_0_q8_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │       ├── q8_0_f16_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │       ├── q8_0_q4_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       │       └── q8_0_q8_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │       └── metal/
    │           ├── arc_easy/
    │           │   ├── f16_f16_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── f16_q4_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── f16_q8_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q4_0_f16_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q4_0_q4_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q4_0_q8_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q8_0_f16_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q8_0_q4_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   └── q8_0_q8_0_arc_easy_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           ├── kv_cache_workload_summary.csv  # KV cache workload summary table.
    │           ├── mathqa/
    │           │   ├── f16_f16_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── f16_q4_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── f16_q8_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q4_0_f16_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q4_0_q4_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q4_0_q8_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q8_0_f16_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   ├── q8_0_q4_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           │   └── q8_0_q8_0_mathqa_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │           └── mmlu_college_computer_science/
    │               ├── f16_f16_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │               ├── f16_q4_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │               ├── f16_q8_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │               ├── q4_0_f16_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │               ├── q4_0_q4_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │               ├── q4_0_q8_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │               ├── q8_0_f16_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │               ├── q8_0_q4_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    │               └── q8_0_q8_0_mmlu_college_computer_science_4096_n100.json  # Score, timing, and memory for this workload and cache configuration.
    ├── task27_k_sweep/  # Long-input sweep of key-cache precision.
    │   └── long_context/
    │       └── task27_long_context_summary.csv  # Task27 long context summary table.
    ├── task31_kv_layer_sensitivity/  # Single-layer reconstruction and KL measurements.
    │   ├── aggregated/
    │   │   ├── all_sample_results.csv  # Combined cache reconstruction results across samples.
    │   │   ├── layer_depth_comparison.csv  # Layer depth comparison table.
    │   │   ├── layer_rankings.csv  # Ranked layers by measured sensitivity.
    │   │   ├── precision_consistency.csv  # Precision consistency table.
    │   │   ├── tensor_consistency.csv  # Tensor consistency table.
    │   │   ├── workload_consistency.csv  # Workload consistency table.
    │   │   └── workload_summary.csv  # Workload summary table.
    │   ├── kl/
    │   │   ├── aggregated/
    │   │   │   ├── all_kl_results.csv  # Combined KL results across phases and layers.
    │   │   │   ├── phase5a_kl_results.csv  # Phase5a KL results table.
    │   │   │   ├── phase5b_kl_results.csv  # Phase5b KL results table.
    │   │   │   └── statistical_analysis/
    │   │   │       ├── phase5a/
    │   │   │       │   ├── layer_depth_comparison.csv  # Layer depth comparison table.
    │   │   │       │   ├── layer_rankings.csv  # Ranked layers by measured sensitivity.
    │   │   │       │   ├── precision_consistency.csv  # Precision consistency table.
    │   │   │       │   ├── tensor_consistency.csv  # Tensor consistency table.
    │   │   │       │   ├── tensor_magnitude_comparison.csv  # Tensor magnitude comparison table.
    │   │   │       │   └── workload_consistency.csv  # Workload consistency table.
    │   │   │       └── phase5b/
    │   │   │           ├── layer_depth_comparison.csv  # Layer depth comparison table.
    │   │   │           ├── layer_rankings.csv  # Ranked layers by measured sensitivity.
    │   │   │           ├── precision_consistency.csv  # Precision consistency table.
    │   │   │           ├── tensor_consistency.csv  # Tensor consistency table.
    │   │   │           ├── tensor_magnitude_comparison.csv  # Tensor magnitude comparison table.
    │   │   │           └── workload_consistency.csv  # Workload consistency table.
    │   │   ├── phase5a/
    │   │   │   ├── evaluations/
    │   │   │   │   ├── arc_easy/
    │   │   │   │   │   ├── layer_00_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_00_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_00_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_00_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_01_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_01_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_01_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_01_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_02_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_02_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_02_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_02_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_03_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_03_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_03_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_03_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_04_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_04_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_04_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_04_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_05_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_05_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_05_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_05_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_06_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_06_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_06_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_06_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_07_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_07_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_07_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_07_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_08_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_08_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_08_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_08_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_09_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_09_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_09_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_09_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_10_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_10_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_10_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_10_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_11_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_11_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_11_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_11_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_12_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_12_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_12_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_12_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_13_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_13_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_13_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_13_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_14_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_14_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_14_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_14_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_15_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_15_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_15_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   └── layer_15_v_q8_0/
    │   │   │   │   │       └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   ├── mathqa/
    │   │   │   │   │   ├── layer_00_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_00_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_00_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_00_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_01_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_01_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_01_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_01_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_02_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_02_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_02_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_02_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_03_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_03_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_03_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_03_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_04_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_04_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_04_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_04_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_05_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_05_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_05_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_05_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_06_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_06_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_06_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_06_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_07_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_07_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_07_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_07_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_08_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_08_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_08_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_08_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_09_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_09_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_09_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_09_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_10_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_10_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_10_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_10_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_11_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_11_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_11_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_11_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_12_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_12_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_12_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_12_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_13_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_13_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_13_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_13_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_14_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_14_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_14_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_14_v_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_15_k_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_15_k_q8_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   ├── layer_15_v_q4_0/
    │   │   │   │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   │   └── layer_15_v_q8_0/
    │   │   │   │   │       └── kl.json  # KL divergence measurements for this run.
    │   │   │   │   └── mmlu_college_computer_science/
    │   │   │   │       ├── layer_00_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_00_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_00_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_00_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_01_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_01_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_01_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_01_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_02_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_02_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_02_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_02_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_03_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_03_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_03_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_03_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_04_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_04_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_04_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_04_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_05_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_05_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_05_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_05_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_06_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_06_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_06_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_06_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_07_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_07_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_07_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_07_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_08_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_08_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_08_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_08_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_09_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_09_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_09_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_09_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_10_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_10_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_10_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_10_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_11_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_11_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_11_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_11_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_12_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_12_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_12_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_12_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_13_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_13_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_13_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_13_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_14_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_14_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_14_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_14_v_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_15_k_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_15_k_q8_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       ├── layer_15_v_q4_0/
    │   │   │   │       │   └── kl.json  # KL divergence measurements for this run.
    │   │   │   │       └── layer_15_v_q8_0/
    │   │   │   │           └── kl.json  # KL divergence measurements for this run.
    │   │   │   └── texts/
    │   │   │       ├── arc_easy.txt  # Input text for the KL experiment.
    │   │   │       ├── mathqa.txt  # Input text for the KL experiment.
    │   │   │       └── mmlu_college_computer_science.txt  # Input text for the KL experiment.
    │   │   └── phase5b/
    │   │       ├── evaluations/
    │   │       │   ├── chat/
    │   │       │   │   ├── layer_00_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_00_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_00_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_00_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_01_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_01_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_01_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_01_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_02_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_02_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_02_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_02_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_03_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_03_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_03_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_03_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_04_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_04_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_04_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_04_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_05_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_05_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_05_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_05_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_06_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_06_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_06_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_06_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_07_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_07_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_07_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_07_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_08_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_08_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_08_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_08_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_09_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_09_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_09_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_09_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_10_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_10_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_10_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_10_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_11_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_11_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_11_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_11_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_12_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_12_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_12_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_12_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_13_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_13_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_13_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_13_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_14_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_14_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_14_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_14_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_15_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_15_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_15_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   └── layer_15_v_q8_0/
    │   │       │   │       └── kl.json  # KL divergence measurements for this run.
    │   │       │   ├── code/
    │   │       │   │   ├── layer_00_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_00_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_00_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_00_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_01_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_01_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_01_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_01_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_02_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_02_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_02_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_02_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_03_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_03_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_03_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_03_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_04_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_04_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_04_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_04_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_05_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_05_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_05_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_05_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_06_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_06_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_06_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_06_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_07_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_07_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_07_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_07_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_08_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_08_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_08_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_08_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_09_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_09_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_09_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_09_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_10_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_10_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_10_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_10_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_11_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_11_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_11_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_11_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_12_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_12_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_12_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_12_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_13_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_13_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_13_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_13_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_14_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_14_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_14_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_14_v_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_15_k_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_15_k_q8_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   ├── layer_15_v_q4_0/
    │   │       │   │   │   └── kl.json  # KL divergence measurements for this run.
    │   │       │   │   └── layer_15_v_q8_0/
    │   │       │   │       └── kl.json  # KL divergence measurements for this run.
    │   │       │   └── math/
    │   │       │       ├── layer_00_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_00_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_00_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_00_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_01_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_01_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_01_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_01_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_02_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_02_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_02_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_02_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_03_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_03_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_03_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_03_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_04_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_04_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_04_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_04_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_05_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_05_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_05_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_05_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_06_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_06_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_06_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_06_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_07_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_07_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_07_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_07_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_08_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_08_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_08_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_08_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_09_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_09_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_09_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_09_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_10_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_10_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_10_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_10_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_11_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_11_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_11_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_11_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_12_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_12_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_12_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_12_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_13_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_13_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_13_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_13_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_14_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_14_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_14_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_14_v_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_15_k_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_15_k_q8_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       ├── layer_15_v_q4_0/
    │   │       │       │   └── kl.json  # KL divergence measurements for this run.
    │   │       │       └── layer_15_v_q8_0/
    │   │       │           └── kl.json  # KL divergence measurements for this run.
    │   │       └── texts/
    │   │           ├── chat.txt  # Input text for the KL experiment.
    │   │           ├── code.txt  # Input text for the KL experiment.
    │   │           └── math.txt  # Input text for the KL experiment.
    │   ├── nmse_kl_comparison/
    │   │   ├── nmse_kl_comparison.csv  # NMSE KL comparison table.
    │   │   └── nmse_kl_correlations.csv  # NMSE KL correlations table.
    │   ├── pilot/
    │   │   └── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │   ├── smoke_test/
    │   │   └── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │   └── workloads/
    │       ├── arc_easy/
    │       │   ├── sample_000/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_001/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_002/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_003/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_004/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_005/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_006/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_007/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_008/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_009/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_010/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_011/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_012/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_013/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_014/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_015/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_016/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_017/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_018/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_019/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_020/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_021/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_022/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_023/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_024/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_025/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_026/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_027/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_028/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_029/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_030/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_031/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_032/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_033/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_034/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_035/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_036/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_037/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_038/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_039/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_040/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_041/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_042/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_043/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_044/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_045/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_046/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_047/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_048/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   └── sample_049/
    │       │       ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │       └── prompt.txt  # Input prompt for this benchmark sample.
    │       ├── mathqa/
    │       │   ├── sample_000/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_001/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_002/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_003/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_004/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_005/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_006/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_007/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_008/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_009/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_010/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_011/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_012/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_013/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_014/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_015/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_016/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_017/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_018/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_019/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_020/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_021/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_022/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_023/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_024/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_025/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_026/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_027/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_028/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_029/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_030/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_031/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_032/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_033/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_034/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_035/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_036/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_037/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_038/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_039/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_040/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_041/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_042/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_043/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_044/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_045/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_046/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_047/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   ├── sample_048/
    │       │   │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │   │   └── prompt.txt  # Input prompt for this benchmark sample.
    │       │   └── sample_049/
    │       │       ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │       │       └── prompt.txt  # Input prompt for this benchmark sample.
    │       └── mmlu_college_computer_science/
    │           ├── sample_000/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_001/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_002/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_003/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_004/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_005/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_006/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_007/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_008/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_009/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_010/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_011/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_012/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_013/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_014/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_015/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_016/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_017/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_018/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_019/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_020/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_021/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_022/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_023/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_024/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_025/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_026/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_027/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_028/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_029/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_030/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_031/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_032/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_033/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_034/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_035/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_036/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_037/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_038/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_039/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_040/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_041/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_042/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_043/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_044/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_045/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_046/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_047/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           ├── sample_048/
    │           │   ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │           │   └── prompt.txt  # Input prompt for this benchmark sample.
    │           └── sample_049/
    │               ├── layer_reconstruction_errors.csv  # Reconstruction error by layer, cache component, and precision.
    │               └── prompt.txt  # Input prompt for this benchmark sample.
    └── task35_weight_kv_comparison/  # Weight and KV-cache layer comparison tables.
        ├── comparison_statistics.csv  # Rank correlations and top-layer overlap for weights and caches.
        ├── layer_comparisons.csv  # Layer comparisons table.
        └── tensor_sensitivity_comparison.csv  # Tensor sensitivity comparison table.
```

</details>
