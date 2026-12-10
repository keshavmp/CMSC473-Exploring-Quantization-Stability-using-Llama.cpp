# Importance-matrix recovery data

Use the [cross-family recovery tables](../results/imatrix_recovery_tables/)
and the [audited Llama data](../results/published/imatrix_recovery/).
The [full sweep guide](imatrix_full_sweep.md) describes the matched controls.

```bash
python -m src.analysis.report_imatrix_recovery --verify-tables
python -m src.analysis.compare_imatrix_recovery
```

The second command needs the complete local sweep measurements.
