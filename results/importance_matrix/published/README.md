# Audited Llama recovery tables

This folder contains eight CSVs from the matched Llama calibration runs.

- [model_metrics.csv](model_metrics.csv) and [benchmark_gains.csv](benchmark_gains.csv) contain model scores and paired score gains.
- [kl_by_domain.csv](kl_by_domain.csv) contains changes in next-token predictions.
- `local_errors_by_domain.csv`, `block_local_recovery.csv`, and `tensor_type_local_recovery.csv` summarize reconstruction error and recovery.
- `calibration_domain_transfer.csv` and `calibration_task_transfer.csv` compare how calibration transfers across domains and tasks.
- [experiment_manifest.json](experiment_manifest.json) records settings and table hashes.
