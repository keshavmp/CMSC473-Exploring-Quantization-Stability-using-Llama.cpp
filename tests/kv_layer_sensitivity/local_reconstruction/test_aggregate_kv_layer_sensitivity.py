# Check that each sample contains one valid result per cache configuration.
# Run with python -m pytest tests/kv_layer_sensitivity/local_reconstruction/test_aggregate_kv_layer_sensitivity.py.
import pandas as pd
import pytest

from src.kv_layer_sensitivity.local_reconstruction import aggregate_kv_layer_sensitivity as aggregate


def test_sample_validation_rejects_duplicate_configurations():
    sample = pd.DataFrame(
        sorted(aggregate.EXPECTED_CONFIGS), columns=["layer", "tensor", "quantization"],
    )
    for metric in aggregate.METRIC_COLUMNS:
        sample[metric] = 0.01
    aggregate.validate_sample(sample, "sample.csv")

    sample.iloc[1] = sample.iloc[0]
    with pytest.raises(ValueError, match="duplicate configurations"):
        aggregate.validate_sample(sample, "sample.csv")
