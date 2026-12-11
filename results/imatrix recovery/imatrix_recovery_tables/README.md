# Cross-family recovery tables

These files cover Llama, Gemma, and Qwen at six precision levels using
chat, math, and code calibration.

| Files | Contents |
| --- | --- |
| [benchmark_by_task.csv](benchmark_by_task.csv) | Benchmark scores and gains over runs at the same precision without calibration. |
| [output_by_domain.csv](output_by_domain.csv), [output_recovery.csv](output_recovery.csv) | Changes in next-token predictions, measured as KL divergence. |
| [local_tensor_detail.csv](local_tensor_detail.csv) | Reconstruction error for each tensor. |
| `precision_*.csv`, `block_*.csv`, `layer_type_*.csv` | Reconstruction error and recovery grouped by precision, block, or weight projection. |
| [manifest.json](manifest.json) | Model details, run settings, and file hashes. |
