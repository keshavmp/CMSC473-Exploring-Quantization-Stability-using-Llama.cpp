# Check quantization type verification with fake GGUF metadata.
# Run with python -m pytest tests/weight_sensitivity/test_sensitivity.py.
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("control_type", ["Q8_0", "Q4_K"])
def test_only_the_target_block_can_use_the_lower_precision(monkeypatch, tmp_path, control_type):
    tensors = [
        SimpleNamespace(name=name, shape=shape, tensor_type=SimpleNamespace(name=kind))
        for name, shape, kind in [
            ("blk.0.attn_q.weight", (16, 16), control_type),
            ("blk.1.attn_q.weight", (16, 16), "Q4_K"),
            ("blk.1.attn_norm.weight", (16,), "F32"),
        ]
    ]
    reader = Mock(return_value=SimpleNamespace(tensors=tensors))
    monkeypatch.setitem(sys.modules, "gguf", SimpleNamespace(GGUFReader=reader))
    verify = runpy.run_module("src.weight_sensitivity.sensitivity")["verify"]
    model = tmp_path / "model.gguf"

    if control_type == "Q8_0":
        verify(model, "q4_k", block=1)
    else:
        with pytest.raises(RuntimeError, match=r"blk\.0\.attn_q\.weight"):
            verify(model, "q4_k", block=1)

    reader.assert_called_once_with(str(model))
