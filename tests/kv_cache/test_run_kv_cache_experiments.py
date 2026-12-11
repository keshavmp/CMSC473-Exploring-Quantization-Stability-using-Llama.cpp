# Check cache precision flags and the handling of cumulative counters.
# Run with python -m pytest tests/kv_cache/test_run_kv_cache_experiments.py.
from src.kv_cache.run_kv_cache_experiments import build_server_command, metric_delta


def test_server_command_passes_key_and_value_types_independently():
    command = build_server_command("llama-server", "model.gguf", port=8081,
                                   context_size=4096, gpu_layers=0, k_type="q4_0", v_type="f16")

    assert command[command.index("--cache-type-k") + 1] == "q4_0"
    assert command[command.index("--cache-type-v") + 1] == "f16"
    assert command[command.index("--n-gpu-layers") + 1] == "0"


def test_metric_delta_ignores_reset_or_missing_counters():
    before = "tokens_total 10"
    assert metric_delta(before, "tokens_total 13", "tokens_total") == 3.0
    assert metric_delta(before, "tokens_total 3", "tokens_total") is None
    assert metric_delta(before, "", "tokens_total") is None
