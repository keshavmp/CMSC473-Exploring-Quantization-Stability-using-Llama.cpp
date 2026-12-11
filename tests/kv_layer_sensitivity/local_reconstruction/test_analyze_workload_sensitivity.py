# Check how workload profiles compare layers when their largest errors tie.
# Run with python -m pytest tests/kv_layer_sensitivity/local_reconstruction/test_analyze_workload_sensitivity.py.
import pandas as pd

from src.kv_layer_sensitivity.local_reconstruction.analyze_workload_sensitivity import top_layers


def test_top_layers_keep_lower_layer_at_the_cutoff_tie():
    errors = pd.Series([4., 1., 3., 2., 2.])

    assert top_layers(errors) == {0, 2, 3}
