# Check the single-layer override passed to patched llama-perplexity.
# Run with python -m pytest tests/kv_layer_sensitivity/downstream_kl_divergence/test_run_kv_layer_kl.py.
import os

from src.kv_layer_sensitivity.downstream_kl_divergence.run_kv_layer_kl import build_environment


def test_baseline_clears_stale_overrides_and_mixed_run_sets_its_own(monkeypatch):
    monkeypatch.setenv("LLAMA_KV_OVERRIDE_LAYER", "99")
    monkeypatch.setenv("LLAMA_KV_OVERRIDE_TENSOR", "v")
    monkeypatch.setenv("LLAMA_KV_OVERRIDE_TYPE", "q8_0")

    baseline = build_environment()
    mixed = build_environment(layer=0, tensor="k", precision="q4_0")

    assert not any(key.startswith("LLAMA_KV_OVERRIDE_") for key in baseline)
    assert baseline["LLAMA_ATTN_ROT_DISABLE"] == mixed["LLAMA_ATTN_ROT_DISABLE"] == "1"
    assert mixed["LLAMA_KV_OVERRIDE_LAYER"] == "0"
    assert mixed["LLAMA_KV_OVERRIDE_TENSOR"] == "k"
    assert mixed["LLAMA_KV_OVERRIDE_TYPE"] == "q4_0"
    assert os.environ["LLAMA_KV_OVERRIDE_LAYER"] == "99"
