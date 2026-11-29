"""The rotation check shared by ``OrientedModel`` and ``ElasticAnisotropic`` accepts any array-like."""

import importlib

import numpy as np
import pytest

from ticonstit.Stress_models.ElasticAnisotropic import _validate_rotation

# The packages re-export classes under the module names, so fetch the modules themselves.
oriented_model_module = importlib.import_module("ticonstit.OrientedModel")
elastic_anisotropic_module = importlib.import_module("ticonstit.Stress_models.ElasticAnisotropic")

_C, _S = np.cos(0.4), np.sin(0.4)
_ROT_Z = [[_C, -_S, 0.0], [_S, _C, 0.0], [0.0, 0.0, 1.0]]  # nested list, proper rotation


def test_both_modules_use_one_check():
    assert oriented_model_module._validate_rotation is elastic_anisotropic_module._validate_rotation


@pytest.mark.parametrize("kind", [list, tuple, np.asarray])
def test_valid_rotation_is_accepted_for_any_array_like(kind):
    R = kind([kind(row) for row in _ROT_Z]) if kind is not np.asarray else np.asarray(_ROT_Z)
    _validate_rotation(R)


@pytest.mark.parametrize(
    ("R", "message"),
    [
        ([[1.0, 0.0], [0.0, 1.0]], "3x3"),
        ([[1.0, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], "orthonormal"),
        ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], r"det\(R\) = 1"),
    ],
)
def test_invalid_nested_list_raises_value_error(R, message):
    # A nested list used to reach ``R.shape`` unconverted and raise AttributeError.
    with pytest.raises(ValueError, match=message):
        _validate_rotation(R)
