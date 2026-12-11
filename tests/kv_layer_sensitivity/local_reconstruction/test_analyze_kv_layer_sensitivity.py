# Check the reconstruction error calculation on small tensors.
# Run with python -m pytest tests/kv_layer_sensitivity/local_reconstruction/test_analyze_kv_layer_sensitivity.py.
import numpy as np
import pytest

from src.kv_layer_sensitivity.local_reconstruction.analyze_kv_layer_sensitivity import calculate_reconstruction_error


def test_reconstruction_error_uses_original_tensor_energy():
    result = calculate_reconstruction_error(np.array([2, -2]), np.array([1, 0]))
    assert result == pytest.approx((2.5, 0.625, 2))


def test_reconstruction_rejects_different_element_counts():
    with pytest.raises(ValueError, match="shapes do not match"):
        calculate_reconstruction_error(np.array([1, 2]), np.array([1]))
