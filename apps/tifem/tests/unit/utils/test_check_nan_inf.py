"""``check_nan_inf`` counts non-finite entries; ``nan_inf_guard`` acts on them only in debug mode."""

from __future__ import annotations

import warnings

import pytest
import taichi as ti

from tifem.utils import check_nan_inf
from tifem.utils.numerics import nan_inf_guard

_NAN = float("nan")
_INF = float("inf")


@pytest.fixture(autouse=True)
def _taichi(taichi_initialized):
    if taichi_initialized is None:
        pytest.skip("Taichi not available")


def _scalar_field(values: list[float]) -> ti.ScalarField:
    f = ti.field(ti.f64, shape=(len(values),))
    for i, v in enumerate(values):
        f[i] = v
    return f


def _vector_field(rows: list[list[float]]) -> ti.VectorField:
    f = ti.Vector.field(len(rows[0]), dtype=ti.f64, shape=(len(rows),))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            f[i][j] = v
    return f


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([_NAN, 1.0, _NAN, 2.0, _NAN], 3),
        ([1.0, _INF, 3.0, -_INF], 2),
        ([_NAN], 1),
        ([1.0, 2.0, 0.0, 4.0], 0),
    ],
    ids=["nan", "pos_neg_inf", "single_nan", "clean"],
)
def test_scalar_field_count(values, expected):
    assert check_nan_inf(_scalar_field(values)) == expected


def test_vector_field_counts_each_component():
    field = _vector_field([[_NAN, _INF, 1.0], [2.0, -_INF, _NAN]])
    assert check_nan_inf(field) == 4
    assert check_nan_inf(_vector_field([[1.0, 2.0], [3.0, 4.0]])) == 0


def test_matrix_field_counts_each_component():
    f = ti.Matrix.field(2, 2, dtype=ti.f64, shape=(2,))
    f[0] = [[1.0, _NAN], [3.0, 4.0]]
    f[1] = [[_INF, 6.0], [7.0, -_INF]]
    assert check_nan_inf(f) == 3


def test_guard_is_noop_with_debug_off():
    assert nan_inf_guard(_scalar_field([_NAN, _INF]), name="u", debug=False) == 0


def test_guard_returns_zero_for_clean_field_in_debug():
    assert nan_inf_guard(_scalar_field([1.0, 2.0, 3.0]), name="stress", debug=True) == 0


def test_guard_raises_in_debug():
    with pytest.raises(RuntimeError, match="NaN/Inf"):
        nan_inf_guard(_scalar_field([1.0, _NAN]), name="u", debug=True, raise_on_bad=True)


def test_guard_warns_when_not_raising():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = nan_inf_guard(_scalar_field([_INF, 2.0]), name="v", debug=True, raise_on_bad=False)
    assert result > 0
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)


def test_debug_config_defaults_off_and_raising():
    from tifem.Sim_managers.config.schema import DebugConfig, SimConfig

    cfg = DebugConfig()
    assert (cfg.check_nan_inf, cfg.nan_inf_raise) == (False, True)
    assert "debug" in SimConfig.model_fields
