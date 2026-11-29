"""Batched linear condensation: the NumPy route (A) and the Taichi route (B) agree with the scalar oracle."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.CompositeBoxel import (
    compare_linear_composite_boxel_routes,
    linear_composite_boxel,
    linear_composite_boxel_batch,
    linear_composite_boxel_batch_taichi,
    linear_voigt_mixture,
    linear_voigt_mixture_batch,
)
from ticonstit.utils.elastic_tensor import isotropic_C4, lame_from_Ev

from ._helpers import ATOL, RTOL, isotropic_pair, random_aniso_c4, unit


def _ti_session(default_fp):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=default_fp)
    yield
    gc.collect()
    ti.reset()


@pytest.fixture
def ti_f64():
    yield from _ti_session(ti.f64)


@pytest.fixture
def ti_f32():
    yield from _ti_session(ti.f32)


def _isotropic_batch_with_limits():
    C_plus, C_minus = isotropic_pair()
    c_plus = np.array([0.0, 0.25, 0.72, 1.0 - 1e-8, 1.0], dtype=np.float64)
    normals = np.stack(
        [
            unit([1.0, 0.0, 0.0]),
            unit([0.0, 1.0, 0.0]),
            unit([1.0, 1.0, 1.0]),
            unit([0.2, -0.5, 0.8]),
            unit([0.0, 0.0, 1.0]),
        ]
    )
    return C_plus, C_minus, c_plus, normals


def _anisotropic_batch(seed: int = 20260817):
    rng = np.random.default_rng(seed)
    C_plus = random_aniso_c4(rng, scale=1.0)
    C_minus = random_aniso_c4(rng, scale=0.4)
    c_plus = np.array([0.11, 0.37, 0.82], dtype=np.float64)
    normals = np.stack([unit(rng.normal(size=3)) for _ in range(3)])
    return C_plus, C_minus, c_plus, normals


BATCHES = {"isotropic_limits": _isotropic_batch_with_limits, "anisotropic": _anisotropic_batch}


# ---------------------------------------------------------------------------
# Route A (NumPy batch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_name", sorted(BATCHES))
def test_batch_matches_scalar(batch_name):
    C_plus, C_minus, c_plus, normals = BATCHES[batch_name]()
    batch = linear_composite_boxel_batch(C_plus, C_minus, c_plus, normals, chunk_size=2)
    for i, (c, n) in enumerate(zip(c_plus, normals, strict=True)):
        ref = linear_composite_boxel(C_plus, C_minus, float(c), n)
        np.testing.assert_allclose(batch.C_eff_tensor[i], ref.C_eff_tensor, rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(
            batch.C_eff_pattern2[i], ref.C_eff_pattern2, rtol=RTOL, atol=ATOL
        )
        np.testing.assert_allclose(batch.K_lam[i], ref.K_lam, rtol=RTOL, atol=ATOL)


def test_batch_empty_and_rejects_bad_inputs():
    C_plus, C_minus = isotropic_pair()
    empty = linear_composite_boxel_batch(C_plus, C_minus, np.zeros(0), np.zeros((0, 3)))
    assert empty.C_eff_tensor.shape == (0, 3, 3, 3, 3)
    assert empty.C_eff_pattern2.shape == (0, 6, 6)
    with pytest.raises(ValueError, match="c_plus"):
        linear_composite_boxel_batch(C_plus, C_minus, np.array([-0.1]), np.array([[1.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="normal_xyz"):
        linear_composite_boxel_batch(C_plus, C_minus, np.array([0.5]), np.array([[0.0, 0.0, 0.0]]))


def test_voigt_mixture_batch_matches_scalar():
    stiffnesses = tuple(
        isotropic_C4(*lame_from_Ev(E, nu))
        for E, nu in ((100.0, 0.25), (200.0, 0.30), (50.0, 0.20), (150.0, 0.28))
    )
    fractions = np.array(
        [[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25], [0.0, 0.0, 0.5, 0.5]],
        dtype=np.float64,
    )
    batched = linear_voigt_mixture_batch(stiffnesses, fractions)
    for i, frac in enumerate(fractions):
        ref = linear_voigt_mixture(stiffnesses, frac)
        np.testing.assert_allclose(batched[i], ref, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Route B (Taichi batch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_name", sorted(BATCHES))
def test_route_b_matches_route_a(batch_name, ti_f64):
    C_plus, C_minus, c_plus, normals = BATCHES[batch_name]()
    route_a = linear_composite_boxel_batch(C_plus, C_minus, c_plus, normals)
    route_b = linear_composite_boxel_batch_taichi(C_plus, C_minus, c_plus, normals)
    np.testing.assert_allclose(route_b.C_eff_pattern2, route_a.C_eff_pattern2, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(route_b.C_eff_tensor, route_a.C_eff_tensor, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(route_b.K_lam, route_a.K_lam, rtol=RTOL, atol=ATOL)


def test_route_b_stays_f64_under_default_fp_f32(ti_f32):
    C_plus, C_minus, c_plus, normals = _isotropic_batch_with_limits()
    route_a = linear_composite_boxel_batch(C_plus, C_minus, c_plus, normals)
    route_b = linear_composite_boxel_batch_taichi(C_plus, C_minus, c_plus, normals)
    np.testing.assert_allclose(route_b.C_eff_pattern2, route_a.C_eff_pattern2, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(route_b.C_eff_tensor, route_a.C_eff_tensor, rtol=RTOL, atol=ATOL)


def test_route_b_empty_and_rejects_bad_inputs(ti_f64):
    C_plus, C_minus = isotropic_pair()
    empty = linear_composite_boxel_batch_taichi(C_plus, C_minus, np.zeros(0), np.zeros((0, 3)))
    assert empty.C_eff_tensor.shape == (0, 3, 3, 3, 3)
    assert empty.C_eff_pattern2.shape == (0, 6, 6)
    with pytest.raises(ValueError, match="c_plus"):
        linear_composite_boxel_batch_taichi(
            C_plus, C_minus, np.array([-0.1]), np.array([[1.0, 0.0, 0.0]])
        )
    with pytest.raises(ValueError, match="normal_xyz"):
        linear_composite_boxel_batch_taichi(
            C_plus, C_minus, np.array([0.5]), np.array([[0.0, 0.0, 0.0]])
        )


def test_compare_routes_reports_agreement(ti_f64):
    C_plus, C_minus, c_plus, normals = _isotropic_batch_with_limits()
    report = compare_linear_composite_boxel_routes(C_plus, C_minus, c_plus, normals)
    assert report["wired_default"] == "A"
    assert report["route_C"] == "not_implemented"
    assert report["n_voxels"] == c_plus.shape[0]
    assert report["C_eff_p2_nbytes"] == c_plus.shape[0] * 6 * 6 * 8
    assert report["max_abs_p2_diff"] < 1e-12
