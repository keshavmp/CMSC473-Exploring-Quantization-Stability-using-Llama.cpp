# KV-Cache Quantization Experiments

This directory contains experiments investigating the effects of
KV-cache quantization on retrieval accuracy, workload accuracy,
memory consumption, and inference throughput.

## Setup

Follow the setup instructions in the root README. Run all commands
from the repository root with the Python virtual environment activated.

All experiments use Llama-3.2-1B-Instruct with Q2_K weight quantization.
Model and llama-server paths are resolved through `src/config.py`.

Supported KV-cache precisions: F16, Q8_0, and Q4_0.

## Directory Structure

| Script | Description |
|---|---|
| `run_long_context_retrieval.py` | Runs long-context retrieval experiments |
| `run_kv_cache_experiments.py` | Runs workload-based experiments |
| `report_kv_cache_long_context.py` | Aggregates long-context results |
| `report_kv_cache_workload.py` | Aggregates workload results |
| `report_k_sweep.py` | Aggregates K-cache sweep results |
| `plot_long_context.py` | Generates long-context plots |
| `plot_kv_workloads.py` | Generates workload plots |
| `plot_k_sweep.py` | Generates K-cache sweep plots |

## 1. Long-Context Retrieval (Task 15)

Evaluates symmetric KV-cache quantization using the RULER
`niah_single_1` benchmark.

- Context lengths: 4096, 8192, and 16384 tokens
- Configurations: F16/F16, Q8_0/Q8_0, Q4_0/Q4_0
- Sample limit: 50
- Backend: Metal

```bash
for context in 4096 8192 16384; do
    for precision in f16 q8_0 q4_0; do
        python -m src.kv_cache.run_long_context_retrieval \
            --k-type "$precision" --v-type "$precision" \
            --context "$context" --limit 50 --gpu-layers 99
    done
done
```

Generate the summary CSV and plots:

```bash
python -m src.kv_cache.report_kv_cache_long_context
python -m src.kv_cache.plot_long_context
```

Results directory: `results/kv_cache/task15_long_context_results/`

## 2. Workload-Based Quantization (Task 21)

Evaluates all nine combinations of K and V cache precision
across different benchmark workloads.

- Workloads: ARC-Easy, MathQA, MMLU College Computer Science
- Context capacity: 4096 tokens
- Sample limit: 100
- Backends: CPU and Metal

```bash
for backend in cpu metal; do
    for task in arc_easy mathqa mmlu_college_computer_science; do
        for k in f16 q8_0 q4_0; do
            for v in f16 q8_0 q4_0; do
                python -m src.kv_cache.run_kv_cache_experiments \
                    --k-type "$k" --v-type "$v" \
                    --context 4096 --task "$task" \
                    --limit 100 --backend "$backend"
            done
        done
    done
done
```

Generate summary CSVs separately for each backend and workload:

```bash
for backend in cpu metal; do
    for task in arc_easy mathqa mmlu_college_computer_science; do
        python -m src.kv_cache.report_kv_cache_workload \
            --results-dir "results/kv_cache/task21_kv_workloads/$backend/$task"
    done
done

python -m src.kv_cache.plot_kv_workloads
```

Results directory: `results/kv_cache/task21_kv_workloads/`

The runner also supports GSM8K and IFEval.

## 3. Independent K-Cache Sweep (Task 27)

Isolates the effects of K-cache quantization on long-context
retrieval while holding the V cache at F16.

- Context lengths: 4096, 8192, and 16384 tokens
- Configurations: F16/F16, Q8_0/F16, Q4_0/F16
- Sample limit: 50
- Backend: Metal

```bash
for context in 4096 8192 16384; do
    for k in q8_0 q4_0; do
        python -m src.kv_cache.run_long_context_retrieval \
            --k-type "$k" --v-type f16 \
            --context "$context" --limit 50 --gpu-layers 99
    done
done
```

The F16/F16 baseline runs from Task 15 are reused.

Generate the summary CSV and plots:

```bash
python -m src.kv_cache.report_k_sweep
python -m src.kv_cache.plot_k_sweep
```

Summary and plots directory:
`results/kv_cache/task27_k_sweep/long_context/`

## Measurements

Depending on the experiment, collected measurements include:

- Retrieval or workload accuracy
- Baseline and peak server RSS
- Server RSS increase
- Prompt processing throughput
- Generation throughput, where available
- Evaluation time

RSS measures process-level memory usage rather than isolated
KV-cache allocation. Generation throughput is not reported for
workload experiments because generation timing was not validated.

## Additional Notes

- Reporting and plotting scripts use existing results and do not
  require rerunning experiments.
- Use `--help` with any script to view its supported arguments.
- Plotting scripts support `--input` and `--output-dir`.
- Use `--gpu-layers 0` for CPU-only long-context experiments.
- Keep preliminary runs separate from full experimental results
  to avoid duplicate configurations or mixed sample counts.
- Task 15 reporting requires all nine configurations with a
  sample limit of 50.