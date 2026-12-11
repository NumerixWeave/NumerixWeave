"""``clamp_field`` matches ``np.clip`` bit for bit and leaves non-finite entries alone;
``count_invalid_above`` counts NaN, infinite and above-bound entries.

Both read the IEEE exponent bits for finiteness, so the results hold with fast math on.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tifem.utils.field_ops import clamp_field, count_invalid_above

_DTYPES = [(ti.f64, np.float64, np.uint64), (ti.f32, np.float32, np.uint32)]


@pytest.fixture(autouse=True)
def _taichi(taichi_initialized):
    if taichi_initialized is None:
        pytest.skip("Taichi not available")


def _values(np_dtype):
    rng = np.random.default_rng(7)
    phi = rng.uniform(-0.5, 1.5, 4099).astype(np_dtype)
    one_up = np.nextafter(np_dtype(1.0), np_dtype(2.0))
    phi[:6] = [np.nan, np.inf, -np.inf, 1.0, one_up, -0.0]
    lower = rng.uniform(0.0, 0.6, phi.size).astype(np_dtype)
    return phi, lower


def _field(dtype, values):
    f = ti.field(dtype, shape=values.shape)
    f.from_numpy(values)
    return f


@pytest.mark.parametrize(("dtype", "np_dtype", "bits"), _DTYPES)
def test_clamp_matches_numpy_clip_bitwise_and_keeps_non_finite(dtype, np_dtype, bits):
    phi, lower = _values(np_dtype)
    f = _field(dtype, phi)
    clamp_field(f, _field(dtype, lower), 1.0)
    expected = np.where(np.isfinite(phi), np.clip(phi, lower, 1.0), phi)
    assert np.array_equal(f.to_numpy().view(bits), expected.view(bits))


@pytest.mark.parametrize(("dtype", "np_dtype", "bits"), _DTYPES)
def test_clamp_without_lower_bound_applies_only_the_upper(dtype, np_dtype, bits):
    phi, _ = _values(np_dtype)
    f = _field(dtype, phi)
    clamp_field(f, None, 1.0)
    expected = np.where(np.isfinite(phi), np.minimum(phi, 1.0), phi)
    assert np.array_equal(f.to_numpy().view(bits), expected.view(bits))


@pytest.mark.parametrize(("dtype", "np_dtype", "bits"), _DTYPES)
def test_count_invalid_above_counts_non_finite_and_above_bound(dtype, np_dtype, bits):
    phi, _ = _values(np_dtype)
    expected = int(np.sum(~np.isfinite(phi) | (phi > 1.0)))
    assert count_invalid_above(_field(dtype, phi), 1.0) == expected
    assert count_invalid_above(_field(dtype, np.full(8, 0.5, np_dtype)), 1.0) == 0
