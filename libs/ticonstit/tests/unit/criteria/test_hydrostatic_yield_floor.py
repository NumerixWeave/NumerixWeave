"""J2 and Hill48 return the physical equivalent stress at and near the hydrostatic apex.

The derivative-safety floor guards denominators only; it never inflates ``q``.
``TI_ARCH=cuda`` runs the module on CUDA (it overrides the fixture's ``arch``).
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.criteria import Hill48Criterion, J2Criterion
from ticonstit.GTN.generalized_palette import GeneralizedHill48PaletteCriterion, hill_j2_transform

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# Derivative-safety floor on q**2 (denominators only): the returned q is exact
# zero at the apex and the true tiny value below the floor, never this value.
_LEGACY_Q_FLOOR = np.sqrt(1.5e-20)

_HILL_COEFFS = (0.71, 0.43, 0.62, 1.37, 1.19, 1.83)

_J2 = J2Criterion()
_HILL_F64 = Hill48Criterion(_HILL_COEFFS, ti.f64)
_HILL_F32 = Hill48Criterion(_HILL_COEFFS, ti.f32)

_G = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_P_DEV = np.eye(6)
_P_DEV[:3, :3] -= 1.0 / 3.0


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


@ti.kernel
def _eval_j2_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_value = _J2.value(sigma, 0.0, criterion_row(_J2))
    q_grad, n_grad, _q_p_grad = _J2.value_grad(sigma, 0.0, criterion_row(_J2))
    q_vgh, n_vgh, hess, _q_p, _n_p = _J2.value_grad_hess(sigma, 0.0, criterion_row(_J2))
    scalars[0] = q_value
    scalars[1] = q_grad
    scalars[2] = q_vgh
    for i in ti.static(range(6)):
        vectors[0, i] = n_grad[i]
        vectors[1, i] = n_vgh[i]
        for j in ti.static(range(6)):
            hessian[i, j] = hess[i, j]


@ti.kernel
def _eval_j2_f32(
    sigma_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f32, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_value = _J2.value(sigma, 0.0, criterion_row(_J2))
    q_grad, n_grad, _q_p_grad = _J2.value_grad(sigma, 0.0, criterion_row(_J2))
    q_vgh, n_vgh, hess, _q_p, _n_p = _J2.value_grad_hess(sigma, 0.0, criterion_row(_J2))
    scalars[0] = q_value
    scalars[1] = q_grad
    scalars[2] = q_vgh
    for i in ti.static(range(6)):
        vectors[0, i] = n_grad[i]
        vectors[1, i] = n_vgh[i]
        for j in ti.static(range(6)):
            hessian[i, j] = hess[i, j]


@ti.kernel
def _eval_hill_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_value = _HILL_F64.value(sigma, 0.0, criterion_row(_HILL_F64))
    q_grad, n_grad, _q_p_grad = _HILL_F64.value_grad(sigma, 0.0, criterion_row(_HILL_F64))
    q_vgh, n_vgh, hess, _q_p, _n_p = _HILL_F64.value_grad_hess(sigma, 0.0, criterion_row(_HILL_F64))
    scalars[0] = q_value
    scalars[1] = q_grad
    scalars[2] = q_vgh
    for i in ti.static(range(6)):
        vectors[0, i] = n_grad[i]
        vectors[1, i] = n_vgh[i]
        for j in ti.static(range(6)):
            hessian[i, j] = hess[i, j]


@ti.kernel
def _eval_hill_f32(
    sigma_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f32, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_value = _HILL_F32.value(sigma, 0.0, criterion_row(_HILL_F32))
    q_grad, n_grad, _q_p_grad = _HILL_F32.value_grad(sigma, 0.0, criterion_row(_HILL_F32))
    q_vgh, n_vgh, hess, _q_p, _n_p = _HILL_F32.value_grad_hess(sigma, 0.0, criterion_row(_HILL_F32))
    scalars[0] = q_value
    scalars[1] = q_grad
    scalars[2] = q_vgh
    for i in ti.static(range(6)):
        vectors[0, i] = n_grad[i]
        vectors[1, i] = n_vgh[i]
        for j in ti.static(range(6)):
            hessian[i, j] = hess[i, j]


_KERNELS = {
    ("j2", np.float64): _eval_j2_f64,
    ("j2", np.float32): _eval_j2_f32,
    ("hill", np.float64): _eval_hill_f64,
    ("hill", np.float32): _eval_hill_f32,
}


def _evaluate(model, stress, dtype=np.float64):
    """Return (scalars[value, value_grad_q, vgh_q], normals[grad, vgh], hessian)."""

    sigma = np.asarray(stress, dtype=dtype)
    scalars = np.empty(3, dtype=dtype)
    vectors = np.empty((2, 6), dtype=dtype)
    hessian = np.empty((6, 6), dtype=dtype)
    _KERNELS[(model, dtype)](sigma, scalars, vectors, hessian)
    return scalars, vectors, hessian


def _hill_metric(coeffs):
    F, G, H, L, M, N = coeffs
    return np.array(
        [
            [G + H, -H, -G, 0.0, 0.0, 0.0],
            [-H, F + H, -F, 0.0, 0.0, 0.0],
            [-G, -F, F + G, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0 * N, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 2.0 * M, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.0 * L],
        ]
    )


_HILL_M = _hill_metric(_HILL_COEFFS)


def _q_j2(stress):
    deviator = _P_DEV @ np.asarray(stress, dtype=np.float64)
    return float(np.sqrt(1.5 * deviator @ _G @ deviator))


def _q_hill(stress):
    sigma = np.asarray(stress, dtype=np.float64)
    return float(np.sqrt(sigma @ _HILL_M @ sigma))


# Pure shear whose equivalent stress is below the derivative floor yet representable
# in both dtypes.
_SUBFLOOR_SHEAR = np.array([0.0, 0.0, 0.0, 5.0e-13, 0.0, 0.0])


_MODELS = ("j2", "hill")
_DTYPES = (np.float64, np.float32)
_ORACLES = {"j2": _q_j2, "hill": _q_hill}


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model", _MODELS)
def test_hydrostatic_apex_has_exact_zero_q_and_vanishing_derivatives(model, dtype):
    scalars, vectors, hessian = _evaluate(model, [42.0, 42.0, 42.0, 0.0, 0.0, 0.0], dtype)
    np.testing.assert_array_equal(scalars, np.zeros(3, dtype=dtype))
    np.testing.assert_array_equal(vectors, np.zeros((2, 6), dtype=dtype))
    np.testing.assert_array_equal(hessian, np.zeros((6, 6), dtype=dtype))

    # Central differences of q around a hydrostatic base match the analytical
    # normal there (zero by symmetry).
    base = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    _, base_vectors, _ = _evaluate(model, base, dtype)
    step = dtype(1.0e-3)
    fd = np.empty(6, dtype=dtype)
    for j in range(6):
        perturbation = np.zeros(6, dtype=dtype)
        perturbation[j] = step
        plus, _, _ = _evaluate(model, base + perturbation, dtype)
        minus, _, _ = _evaluate(model, base - perturbation, dtype)
        fd[j] = (plus[0] - minus[0]) / (2.0 * step)
    assert np.all(np.isfinite(fd))
    atol = 1.0e-9 if dtype is np.float64 else 1.0e-3
    np.testing.assert_allclose(fd, base_vectors[0], atol=atol)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model", _MODELS)
def test_sub_floor_shear_keeps_true_q_and_a_nonzero_normal(model, dtype):
    scalars, vectors, hessian = _evaluate(model, _SUBFLOOR_SHEAR, dtype)
    rtol = 1.0e-10 if dtype is np.float64 else 1.0e-5
    np.testing.assert_allclose(scalars, np.full(3, _ORACLES[model](_SUBFLOOR_SHEAR)), rtol=rtol)
    assert 0.0 < scalars[0] < _LEGACY_Q_FLOOR
    assert np.all(np.isfinite(vectors))
    assert np.all(np.isfinite(hessian))
    assert np.linalg.norm(vectors[0]) > 0.0
    assert np.linalg.norm(vectors[1]) > 0.0


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model", _MODELS)
def test_one_ulp_off_the_apex_stays_finite(model, dtype):
    p = dtype(42.0)
    near = np.array([p, p, np.nextafter(p, dtype(1.0e30)), 0.0, 0.0, 0.0], dtype=dtype)
    scalars, vectors, hessian = _evaluate(model, near, dtype)
    assert np.all(np.isfinite(scalars))
    assert np.all(np.isfinite(vectors))
    assert np.all(np.isfinite(hessian))
    assert scalars[0] >= 0.0


_PALETTE_HILL_F64 = GeneralizedHill48PaletteCriterion(ti.f64)
_PALETTE_HILL_F32 = GeneralizedHill48PaletteCriterion(ti.f32)
_PALETTE_A = hill_j2_transform({"F": 0.4, "G": 0.55, "H": 0.5, "L": 1.4, "M": 1.6, "N": 1.5})


@ti.kernel
def _eval_palette_hill_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    a_in: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f64, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    a = ti.Matrix([[a_in[i, j] for j in ti.static(range(6))] for i in ti.static(range(6))])
    q_value = _PALETTE_HILL_F64.value(sigma, 0.0, a)
    q_grad, n_grad, _q_p_grad = _PALETTE_HILL_F64.value_grad(sigma, 0.0, a)
    q_vgh, n_vgh, hess, _q_p, _n_p = _PALETTE_HILL_F64.value_grad_hess(sigma, 0.0, a)
    scalars[0] = q_value
    scalars[1] = q_grad
    scalars[2] = q_vgh
    for i in ti.static(range(6)):
        vectors[0, i] = n_grad[i]
        vectors[1, i] = n_vgh[i]
        for j in ti.static(range(6)):
            hessian[i, j] = hess[i, j]


@ti.kernel
def _eval_palette_hill_f32(
    sigma_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    a_in: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=1),
    vectors: ti.types.ndarray(dtype=ti.f32, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    a = ti.Matrix([[a_in[i, j] for j in ti.static(range(6))] for i in ti.static(range(6))])
    q_value = _PALETTE_HILL_F32.value(sigma, 0.0, a)
    q_grad, n_grad, _q_p_grad = _PALETTE_HILL_F32.value_grad(sigma, 0.0, a)
    q_vgh, n_vgh, hess, _q_p, _n_p = _PALETTE_HILL_F32.value_grad_hess(sigma, 0.0, a)
    scalars[0] = q_value
    scalars[1] = q_grad
    scalars[2] = q_vgh
    for i in ti.static(range(6)):
        vectors[0, i] = n_grad[i]
        vectors[1, i] = n_vgh[i]
        for j in ti.static(range(6)):
            hessian[i, j] = hess[i, j]


def _evaluate_any(model, stress, dtype):
    if model != "palette_hill":
        return _evaluate(model, stress, dtype)
    kernel = _eval_palette_hill_f64 if dtype is np.float64 else _eval_palette_hill_f32
    scalars = np.empty(3, dtype=dtype)
    vectors = np.empty((2, 6), dtype=dtype)
    hessian = np.empty((6, 6), dtype=dtype)
    kernel(np.asarray(stress, dtype=dtype), _PALETTE_A.astype(dtype), scalars, vectors, hessian)
    return scalars, vectors, hessian


# s_i - mean(s) is not exactly zero at these hydrostatic stresses in at least one
# rounding of the mean: (s0+s1+s2)/3 (0.1, 0.7, 123.4 in f64), (s0+s1+s2)*(1/3)
# (7.3, 0.7), or the FMA fl(p - 3p*(1/3)) that CUDA contraction emits (all of
# them; 31.0 was the P10-7 CUDA sample, issue #909). Any residual used to flip
# the active branch and return the floored Hessian P/sqrt(1.5e-20) ~ 1e10.
_HYDROSTATIC_PRESSURES = (0.1, 0.7, 7.3, 31.0, 42.0, 123.4, -2.6, 2.9e5)


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("model", ("j2", "hill", "palette_hill"))
@pytest.mark.parametrize("pressure", _HYDROSTATIC_PRESSURES)
def test_every_hydrostatic_state_is_the_exact_apex(model, dtype, pressure):
    p = dtype(pressure)
    scalars, vectors, hessian = _evaluate_any(model, [p, p, p, 0.0, 0.0, 0.0], dtype)
    np.testing.assert_array_equal(scalars, np.zeros(3, dtype=dtype))
    np.testing.assert_array_equal(vectors, np.zeros((2, 6), dtype=dtype))
    np.testing.assert_array_equal(hessian, np.zeros((6, 6), dtype=dtype))
