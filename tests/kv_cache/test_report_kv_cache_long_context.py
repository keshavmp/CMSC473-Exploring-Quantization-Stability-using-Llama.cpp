# Check that retrieval reports use the score for the requested context length.
# Run with python -m pytest tests/kv_cache/test_report_kv_cache_long_context.py.
import pytest

from src.kv_cache.report_kv_cache_long_context import get_quality


@pytest.mark.parametrize("length, expected", [(4096, 0.0), (8192, 0.8), (16384, None), (32768, None)])
def test_get_quality_selects_measured_context(length, expected):
    data = {"evaluation": {"results": {"niah_single_1": {
        "4096,none": 0.0, "8192,none": 0.8, "16384,none": -1,
    }}}}
    assert get_quality(data, length) == expected
