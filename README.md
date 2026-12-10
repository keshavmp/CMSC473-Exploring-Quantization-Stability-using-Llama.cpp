# Quantization Stability with llama.cpp

Run the CMSC473 experiments and rebuild numerical tables from saved measurements.
Use the report for interpretation. Run the commands from the repository root.

## Workflows

| Study | Runner or analysis | Saved measurements |
| --- | --- | --- |
| Original Llama pure sweep | `python run_evaluation.py` | [Pure sweep](results/Pure_Sweep/) |
| Llama, Gemma, and Qwen family sweep | [Family setup and commands](rohan/README.md) | [Family results](rohan/results/) |
| Long-input weight study | `python -m src.weight_quantization.run_long_context --part night1 --list` | [Long-input results](rohan/results/Llama_Long_Context/) |
| One-block weight sensitivity | `python -m src.weight_sensitivity.sensitivity` | [Block intervention results](results/Block_Sensitivity_Differences/) |
| Matched imatrix recovery | [Mixed-Q4](docs/imatrix_comparison.md) and [full sweep](docs/imatrix_full_sweep.md) | [Recovery tables](results/imatrix_recovery_tables/) |
| Whole-cache workloads | `python -m src.kv_cache.run_kv_cache_experiments --help` | [Workload results](results/task21_kv_workloads/) |
| KV-cache retrieval and K-only sweep | `python -m src.kv_cache.run_long_context_retrieval --help` | [Task 15](results/task15_long_context_results/) and [Task 27](results/task27_k_sweep/) |
| Layer-wise KV sensitivity | See the commands below | [Task 31 raw measurements](results/task31_kv_layer_sensitivity/) |
| Weight versus KV sensitivity | `python -m src.analysis.weight_kv_comparison` | [Task 35 tables](results/task35_weight_kv_comparison/) |
| Chat-format imatrix evaluation | [Separate harness protocol](imatrix_project/README.md) | [Imatrix analysis](results/imatrix_analysis/) |

## Setup

Create a Python virtual environment and install `requirements.txt`.
Install llama.cpp and set the binary paths in [`src/config.py`](src/config.py).
The importance-matrix tools use llama.cpp's `gguf-py` reader. The runners
expect the model files in `models/`. Use `python src/quantize.py` with
the source, destination, and recipe set for the desired weight variant.
For the Intel Mac and family sweeps, use the separate requirements and model
preparation commands in the family guide.

## Layer-wise KV measurements and tables

The layer experiments use `models/Llama-3.2-1B-Instruct-Q2_K.gguf`. Apply
the [KV accessor patch](src/kv_layer_sensitivity/local_reconstruction/llama_cpp_kv_accessor.patch)
or the [single-layer precision patch](src/kv_layer_sensitivity/downstream_kl_divergence/llama_cpp_phase4.patch)
to separate llama.cpp checkouts at commit `4ceb1719101f32637b841206c172f3f058ffc182`.
For local reconstruction, build `capture_kv` and `quantize_kv` beside their
C++ sources. For downstream KL, the default patched executable is
`../llama.cpp/build-task31-phase4/bin/llama-perplexity`.

```bash
python -m src.kv_layer_sensitivity.local_reconstruction.run_kv_layer_sensitivity --task arc_easy --limit 50
python -m src.kv_layer_sensitivity.downstream_kl_divergence.prepare_kv_kl_texts
python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl --phase phase5a --sweep
python -m src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl --phase phase5b --sweep
```

Repeat local reconstruction for MathQA and MMLU College Computer Science.
Use these commands on the saved measurements. They write numeric results
without loading model weights.

```bash
python -m src.kv_layer_sensitivity.local_reconstruction.aggregate_kv_layer_sensitivity
python -m src.kv_layer_sensitivity.local_reconstruction.analyze_workload_sensitivity
python -m src.kv_layer_sensitivity.downstream_kl_divergence.aggregate_kv_layer_kl
python -m src.kv_layer_sensitivity.downstream_kl_divergence.analyze_kl_sensitivity
python -m src.kv_layer_sensitivity.compare_nmse_kl
python -m src.analysis.weight_kv_comparison
```

## Verify the checkout

```bash
python run_imatrix_sweep.py --full --plan
python -m src.analysis.published_results
python -m src.analysis.report_imatrix_recovery --verify-tables
python -m pytest tests imatrix_project/tests -q
```

Complete sweep reports need the original local metrics and samples where
Git excludes them. The verification commands use the supplied compact CSVs.

The shared GGUF backend on this branch currently rejects likelihood requests.
This affects fresh HellaSwag evaluations in the original sweep. The saved
HellaSwag metrics remain available for analysis.

## Repository layout

Saved runs and individual tests are grouped by directory.

```text
.
|-- README.md                                # Setup and experiment commands
|-- requirements.txt                         # Python dependencies
|-- .gitignore                               # Local and generated file exclusions
|-- .gitattributes                           # Line endings for provenance checks
|-- run_evaluation.py                        # Original Llama weight sweep
|-- run_imatrix_comparison.py                # Matched mixed-Q4 comparison
|-- run_imatrix_sweep.py                     # Full imatrix recovery sweep
|-- src/
|   |-- weight_quantization/
|   |   |-- run_family_sweep.py              # Evaluate Llama, Gemma, and Qwen
|   |   |-- quantize_family.py               # Generate pure GGUF variants
|   |   |-- report_families.py               # Export family sweep CSVs
|   |   |-- analyze_family_results.py        # Compare saved family measurements
|   |   |-- run_long_context.py              # Run RULER, padded GSM8K, and essay KL
|   |   `-- analyze_long_context.py          # Export long-input weight analysis tables
|   |-- weight_sensitivity/
|   |   |-- sensitivity.py                   # Lower one weight block and measure KL
|   |   `-- report_blocks.py                 # Rank blocks from saved measurements
|   |-- importance_matrix/
|   |   |-- imatrix.py                       # Prepare calibration and collect imatrices
|   |   |-- imatrix_analysis.py              # Export importance-matrix statistics
|   |   |-- imatrix_comparison.py            # Run the matched mixed-Q4 experiment
|   |   |-- imatrix_sweep.py                 # Run the precision-by-calibration sweep
|   |   |-- imatrix_report.py                # Tabulate precision and domain changes
|   |   |-- precision_statistics.py          # Compute reference energy and precision summaries
|   |   |-- task_preflight.py                # Check harness request types before evaluation
|   |   `-- weight_reconstruction.py         # Measure activation-weighted weight error
|   |-- kv_cache/
|   |   |-- run_kv_cache_experiments.py      # Run whole-cache benchmark workloads
|   |   |-- run_long_context_retrieval.py    # Run long-context cache retrieval
|   |   |-- report_kv_cache_workload.py      # Export workload measurements
|   |   |-- report_kv_cache_long_context.py  # Export retrieval measurements
|   |   `-- report_k_sweep.py                # Export the Task 27 key-cache sweep
|   |-- kv_layer_sensitivity/
|   |   |-- local_reconstruction/            # Capture, reconstruct, and measure K/V tensors
|   |   |-- downstream_kl_divergence/        # Run and aggregate single-layer KV overrides
|   |   `-- compare_nmse_kl.py               # Compare local reconstruction error with output KL
|   |-- analysis/
|   |   |-- compare_imatrix_recovery.py      # Pool cross-family recovery tables
|   |   |-- report_imatrix_recovery.py       # Audit and export matched Llama results
|   |   |-- published_results.py             # Verify or export compact CSVs
|   |   `-- weight_kv_comparison.py          # Compare weight and cache sensitivity
|   |-- config.py                            # Experiment settings and paths
|   |-- evaluate.py                          # Run lm-eval tasks
|   |-- experiment.py                        # Coordinate evaluation and KL runs
|   |-- gguf.py                              # llama-server evaluation backend
|   |-- kl.py                                # Measure output KL
|   |-- quantize.py                          # Shared GGUF quantization
|   |-- report.py                            # Export benchmark and stability CSVs
|   `-- server.py                            # Locate models and manage llama-server
|-- imatrix_project/                         # Chat-format imatrix workflow
|-- imatrix_chat_evaluation_fix/             # Standalone chat backend fix
|-- docs/                                    # Experiment protocols and data guides
|-- rohan/
|   |-- README.md                            # Family and long-input run instructions
|   |-- requirements-mac-intel.txt           # Intel Mac dependencies
|   |-- results/                             # Saved family sweeps and long-input runs
|   `-- tests/                               # Pytest setup for the original workflow
|-- results/                                 # Saved measurements and numerical tables
|-- models/                                  # Local model checkpoints
`-- tests/                                   # Runner, backend, and analysis unit tests
```
