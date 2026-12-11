# Check which server counters are included in retrieval measurements.
# Run with python -m pytest tests/kv_cache/test_run_long_context_retrieval.py.
from src.kv_cache.run_long_context_retrieval import calculate_metric_deltas


def test_metric_deltas_include_only_shared_nonreset_counters():
    before = "tokens 4\nreset 3\nremoved 1\nunchanged 2\n"
    after = "# HELP tokens\ntokens 10\nreset 0\nnew 8\nunchanged 2\nbad invalid\n"

    assert calculate_metric_deltas(before, after) == {"tokens": 6.0, "unchanged": 0.0}
