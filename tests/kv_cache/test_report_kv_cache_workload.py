# Check primary metric selection in the cache workload report.
# Run with python -m pytest tests/kv_cache/test_report_kv_cache_workload.py.
from src.kv_cache.report_kv_cache_workload import score_for


def test_primary_score_keeps_a_zero_instead_of_using_the_fallback():
    metrics = {"exact_match,flexible-extract": 0.5, "exact_match,strict-match": 0}
    assert score_for("gsm8k", metrics) == ("exact_match,strict-match", 0.0)


def test_fallback_skips_stderr_and_boolean_flags():
    metrics = {"exact_match_stderr": 0.1, "completed": True, "accuracy": 0.7}
    assert score_for("other", metrics) == ("accuracy", 0.7)
