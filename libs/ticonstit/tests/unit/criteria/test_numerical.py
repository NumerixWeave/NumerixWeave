"""CPU-kernel tests for the raw-Voigt numerical derivative utilities."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.criteria.numerical import (
    coordinate_gradient_from_value,
    hessian_from_gradient,
    peeq_derivatives,
    stress_scale,
    tensor_gradient_from_value,
)

_A = np.array(
    [
        [2.0, 0.3, -0.2, 0.7, -0.4, 0.1],
        [0.3, 1.7, 0.5, -0.6, 0.2, -0.3],
        [-0.2, 0.5, 2.3, 0.4, 0.8, -0.5],
        [0.7, -0.6, 0.4, 3.1, 0.9, -0.7],
        [-0.4, 0.2, 0.8, 0.9, 2.6, 1.1],
        [0.1, -0.3, -0.5, -0.7, 1.1, 3.4],
    ],
    dtype=np.float64,
)
_A_LINEAR = np.array([0.8, -1.1, 0.4, 1.7, -2.2, 0.9], dtype=np.float64)
_PEEQ_COUPLING = np.array([0.35, -0.45, 0.25, 1.2, -1.6, 2.1], dtype=np.float64)
_G_INV_DIAG = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
_PEEQ_LINEAR = -0.65
_PEEQ_QUADRATIC = 1.4
_CONSTANT = 0.75


class _EvolvingQuadraticCriterion:
    sigma_ref = 0.125

    def __init__(self, scalar_type):
        self.scalar_type = scalar_type

    @ti.func
    def value(self, sigma, peeq, params):
        matrix = ti.cast(
            ti.Matrix(
                [
                    [2.0, 0.3, -0.2, 0.7, -0.4, 0.1],
                    [0.3, 1.7, 0.5, -0.6, 0.2, -0.3],
                    [-0.2, 0.5, 2.3, 0.4, 0.8, -0.5],
                    [0.7, -0.6, 0.4, 3.1, 0.9, -0.7],
                    [-0.4, 0.2, 0.8, 0.9, 2.6, 1.1],
                    [0.1, -0.3, -0.5, -0.7, 1.1, 3.4],
                ]
            ),
            self.scalar_type,
        )
        linear = ti.cast(ti.Vector([0.8, -1.1, 0.4, 1.7, -2.2, 0.9]), self.scalar_type)
        coupling = ti.cast(ti.Vector([0.35, -0.45, 0.25, 1.2, -1.6, 2.1]), self.scalar_type)
        constant = ti.cast(0.75, self.scalar_type)
        half = ti.cast(0.5, self.scalar_type)
        peeq_linear = ti.cast(-0.65, self.scalar_type)
        peeq_quadratic = ti.cast(1.4, self.scalar_type)
        return (
            constant
            + linear.dot(sigma)
            + half * sigma.dot(matrix @ sigma)
            + peeq * (peeq_linear + coupling.dot(sigma))
            + half * peeq_quadratic * peeq * peeq
        )

    @ti.func
    def value_grad(self, sigma, peeq, params):
        q = self.value(sigma, peeq, params)
        matrix = ti.cast(
            ti.Matrix(
                [
                    [2.0, 0.3, -0.2, 0.7, -0.4, 0.1],
                    [0.3, 1.7, 0.5, -0.6, 0.2, -0.3],
                    [-0.2, 0.5, 2.3, 0.4, 0.8, -0.5],
                    [0.7, -0.6, 0.4, 3.1, 0.9, -0.7],
                    [-0.4, 0.2, 0.8, 0.9, 2.6, 1.1],
                    [0.1, -0.3, -0.5, -0.7, 1.1, 3.4],
                ]
            ),
            self.scalar_type,
        )
        linear = ti.cast(ti.Vector([0.8, -1.1, 0.4, 1.7, -2.2, 0.9]), self.scalar_type)
        coupling = ti.cast(ti.Vector([0.35, -0.45, 0.25, 1.2, -1.6, 2.1]), self.scalar_type)
        coordinate_gradient = linear + matrix @ sigma + peeq * coupling
        tensor_gradient = coordinate_gradient
        for i in ti.static(range(3, 6)):
            tensor_gradient[i] *= ti.cast(0.5, self.scalar_type)
        q_p = (
            ti.cast(-0.65, self.scalar_type)
            + coupling.dot(sigma)
            + ti.cast(1.4, self.scalar_type) * peeq
        )
        return q, tensor_gradient, q_p


class _CubicProbeCriterion:
    sigma_ref = 1.0e-12

    @ti.func
    def value(self, sigma, peeq, params):
        return sigma[0] * sigma[0] * sigma[0]


class _PiecewiseEvolvingCriterion:
    """Continuous coefficient with a slope knot at peeq=0.25."""

    sigma_ref = 0.25

    @ti.func
    def value(self, sigma, peeq, params):
        base = 0.4 + 1.2 * sigma[0] - 0.7 * sigma[3] + 0.3 * sigma[5]
        coefficient = 1.0 + 2.0 * peeq
        if peeq > 0.25:
            coefficient = 1.5 + 7.0 * (peeq - 0.25)
        return coefficient * base


_EVOLVING_F64 = _EvolvingQuadraticCriterion(ti.f64)
_EVOLVING_F32 = _EvolvingQuadraticCriterion(ti.f32)
_CUBIC = _CubicProbeCriterion()
_PIECEWISE_EVOLVING = _PiecewiseEvolvingCriterion()


@ti.kernel
def _evaluate_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    peeq: ti.f64,
    stress_rel_step: ti.f64,
    stress_abs_step: ti.f64,
    peeq_rel_step: ti.f64,
    peeq_abs_step: ti.f64,
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_coord, g_coord = coordinate_gradient_from_value(
        _EVOLVING_F64, sigma, peeq, 0, stress_rel_step, stress_abs_step
    )
    q_tensor, n_tensor = tensor_gradient_from_value(
        _EVOLVING_F64, sigma, peeq, 0, stress_rel_step, stress_abs_step
    )
    q_hess, n_hess, hess, q_p_hess = hessian_from_gradient(
        _EVOLVING_F64, sigma, peeq, 0, stress_rel_step, stress_abs_step
    )
    q_p, n_p = peeq_derivatives(
        _EVOLVING_F64,
        sigma,
        peeq,
        0,
        stress_rel_step,
        stress_abs_step,
        peeq_rel_step,
        peeq_abs_step,
    )
    out[0] = stress_scale(sigma, q_coord, _EVOLVING_F64.sigma_ref)
    out[1] = q_coord
    out[2] = q_tensor
    out[3] = q_hess
    out[4] = q_p_hess
    out[5] = q_p
    for i in ti.static(range(6)):
        out[6 + i] = g_coord[i]
        out[12 + i] = n_tensor[i]
        out[18 + i] = n_hess[i]
        out[24 + i] = n_p[i]
        for j in ti.static(range(6)):
            out[30 + 6 * i + j] = hess[i, j]


@ti.kernel
def _evaluate_f32(
    sigma_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    peeq: ti.f32,
    stress_rel_step: ti.f32,
    stress_abs_step: ti.f32,
    peeq_rel_step: ti.f32,
    peeq_abs_step: ti.f32,
    out: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    q_coord, g_coord = coordinate_gradient_from_value(
        _EVOLVING_F32, sigma, peeq, 0, stress_rel_step, stress_abs_step
    )
    q_tensor, n_tensor = tensor_gradient_from_value(
        _EVOLVING_F32, sigma, peeq, 0, stress_rel_step, stress_abs_step
    )
    q_hess, n_hess, hess, q_p_hess = hessian_from_gradient(
        _EVOLVING_F32, sigma, peeq, 0, stress_rel_step, stress_abs_step
    )
    q_p, n_p = peeq_derivatives(
        _EVOLVING_F32,
        sigma,
        peeq,
        0,
        stress_rel_step,
        stress_abs_step,
        peeq_rel_step,
        peeq_abs_step,
    )
    out[0] = stress_scale(sigma, q_coord, _EVOLVING_F32.sigma_ref)
    out[1] = q_coord
    out[2] = q_tensor
    out[3] = q_hess
    out[4] = q_p_hess
    out[5] = q_p
    for i in ti.static(range(6)):
        out[6 + i] = g_coord[i]
        out[12 + i] = n_tensor[i]
        out[18 + i] = n_hess[i]
        out[24 + i] = n_p[i]
        for j in ti.static(range(6)):
            out[30 + 6 * i + j] = hess[i, j]


@ti.kernel
def _stress_scales_f64(out: ti.types.ndarray(dtype=ti.f64, ndim=1)):
    small = ti.Vector([1.0e-9, -2.0e-9, 0.0, 3.0e-9, 0.0, 0.0])
    large = ti.Vector([1.0e9, -2.0e9, 0.0, 3.0e9, 0.0, 0.0])
    zero = ti.Vector.zero(ti.f64, 6)
    out[0] = stress_scale(small, -4.0e-9, 5.0e-12)
    out[1] = stress_scale(large, -4.0e8, 5.0e-12)
    out[2] = stress_scale(zero, 0.0, 5.0e-12)


@ti.kernel
def _cubic_gradient_f64(x: ti.f64, rel_step: ti.f64, abs_step: ti.f64) -> ti.f64:
    sigma = ti.Vector([x, 0.0, 0.0, 0.0, 0.0, 0.0])
    _, gradient = coordinate_gradient_from_value(_CUBIC, sigma, 0.0, 0, rel_step, abs_step)
    return gradient[0]


@ti.kernel
def _piecewise_peeq_derivatives_f64(
    stress_abs_step: ti.f64,
    peeq_rel_step: ti.f64,
    peeq_abs_step: ti.f64,
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([0.8, -0.2, 0.1, 0.6, -0.4, 1.1])
    q_p, n_p = peeq_derivatives(
        _PIECEWISE_EVOLVING,
        sigma,
        0.2,
        0,
        1.0e-5,
        stress_abs_step,
        peeq_rel_step,
        peeq_abs_step,
    )
    out[0] = q_p
    for i in ti.static(range(6)):
        out[1 + i] = n_p[i]


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def _analytic(sigma: np.ndarray, peeq: float):
    q = (
        _CONSTANT
        + _A_LINEAR @ sigma
        + 0.5 * sigma @ _A @ sigma
        + peeq * (_PEEQ_LINEAR + _PEEQ_COUPLING @ sigma)
        + 0.5 * _PEEQ_QUADRATIC * peeq**2
    )
    coordinate_gradient = _A_LINEAR + _A @ sigma + peeq * _PEEQ_COUPLING
    tensor_gradient = _G_INV_DIAG * coordinate_gradient
    hessian = _G_INV_DIAG[:, None] * _A
    q_p = _PEEQ_LINEAR + _PEEQ_COUPLING @ sigma + _PEEQ_QUADRATIC * peeq
    n_p = _G_INV_DIAG * _PEEQ_COUPLING
    return q, coordinate_gradient, tensor_gradient, hessian, q_p, n_p


@pytest.mark.parametrize(
    (
        "dtype",
        "kernel",
        "stress_rel_step",
        "stress_abs_step",
        "peeq_rel_step",
        "peeq_abs_step",
        "rtol",
        "atol",
    ),
    [
        (
            np.float64,
            _evaluate_f64,
            1.0e-5,
            1.0e-9,
            4.0e-3,
            1.0e-7,
            8.0e-6,
            2.0e-9,
        ),
        (
            np.float32,
            _evaluate_f32,
            2.0e-3,
            2.0e-5,
            5.0e-2,
            2.0e-5,
            8.0e-4,
            8.0e-4,
        ),
    ],
)
def test_central_derivatives_match_independent_evolving_quadratic(
    dtype,
    kernel,
    stress_rel_step,
    stress_abs_step,
    peeq_rel_step,
    peeq_abs_step,
    rtol,
    atol,
):
    sigma = np.array([0.7, -1.2, 0.35, 1.1, -0.8, 1.6], dtype=dtype)
    peeq = dtype(0.23)
    out = np.zeros(66, dtype=dtype)
    kernel(
        sigma,
        peeq,
        dtype(stress_rel_step),
        dtype(stress_abs_step),
        dtype(peeq_rel_step),
        dtype(peeq_abs_step),
        out,
    )

    q, g_coord, n, hess, q_p, n_p = _analytic(sigma.astype(np.float64), float(peeq))
    np.testing.assert_allclose(out[1:4], q, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out[4:6], q_p, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out[6:12], g_coord, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out[12:18], n, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out[18:24], n, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out[24:30], n_p, rtol=rtol, atol=atol)
    np.testing.assert_allclose(out[30:].reshape(6, 6), hess, rtol=rtol, atol=atol)
    assert out[0] == pytest.approx(
        max(np.linalg.norm(sigma, ord=np.inf), abs(q), _EVOLVING_F64.sigma_ref),
        rel=rtol,
        abs=atol,
    )


def test_raw_tensorial_shear_and_hessian_mutations_are_rejected():
    sigma = np.array([0.7, -1.2, 0.35, 1.1, -0.8, 1.6])
    peeq = 0.23
    out = np.zeros(66)
    _evaluate_f64(sigma, peeq, 1.0e-5, 1.0e-9, 4.0e-3, 1.0e-7, out)
    _, g_coord, n, hess, _, _ = _analytic(sigma, peeq)
    actual_n = out[12:18]
    actual_hess = out[30:].reshape(6, 6)

    np.testing.assert_allclose(actual_n, n, rtol=2.0e-9, atol=2.0e-9)
    assert not np.allclose(actual_n[3:], g_coord[3:], rtol=1.0e-3, atol=1.0e-3)

    swapped_xz_yz = n.copy()
    swapped_xz_yz[[4, 5]] = swapped_xz_yz[[5, 4]]
    assert not np.allclose(actual_n, swapped_xz_yz, rtol=1.0e-3, atol=1.0e-3)

    column_scaled = _A * _G_INV_DIAG[None, :]
    unjustifiably_symmetric = 0.5 * (hess + hess.T)
    np.testing.assert_allclose(actual_hess, hess, rtol=2.0e-9, atol=2.0e-9)
    assert not np.allclose(actual_hess, column_scaled, rtol=1.0e-3, atol=1.0e-3)
    assert not np.allclose(actual_hess, unjustifiably_symmetric, rtol=1.0e-3, atol=1.0e-3)


def test_peeq_stencil_is_independent_and_detects_crossing_a_nearby_knot():
    expected = np.array([2.54, 2.4, 0.0, 0.0, -0.7, 0.0, 0.3])

    small_stress_step = np.zeros(7)
    large_stress_step = np.zeros(7)
    _piecewise_peeq_derivatives_f64(1.0e-12, 2.5e-2, 1.0e-8, small_stress_step)
    _piecewise_peeq_derivatives_f64(1.0e-1, 2.5e-2, 1.0e-8, large_stress_step)
    np.testing.assert_allclose(small_stress_step, expected, rtol=2.0e-8, atol=2.0e-8)
    np.testing.assert_allclose(large_stress_step, expected, rtol=2.0e-8, atol=2.0e-8)

    # Mutation: if stress_abs_step=0.1 were incorrectly substituted for the
    # independent peeq_abs_step, h_p=0.105 would cross the knot at 0.25.
    wrong_coupled_h = 2.5e-2 * 0.2 + 1.0e-1
    coefficient_minus = 1.0 + 2.0 * (0.2 - wrong_coupled_h)
    coefficient_plus = 1.5 + 7.0 * (0.2 + wrong_coupled_h - 0.25)
    wrong_coupled_slope = (coefficient_plus - coefficient_minus) / (2.0 * wrong_coupled_h)
    wrong_coupled = np.array(
        [
            1.27 * wrong_coupled_slope,
            1.2 * wrong_coupled_slope,
            0.0,
            0.0,
            -0.35 * wrong_coupled_slope,
            0.0,
            0.15 * wrong_coupled_slope,
        ]
    )
    assert not np.allclose(large_stress_step, wrong_coupled, rtol=1.0e-3, atol=1.0e-3)

    independently_larger_peeq_step = np.zeros(7)
    _piecewise_peeq_derivatives_f64(1.0e-12, 1.0e-1, 1.0e-8, independently_larger_peeq_step)
    np.testing.assert_allclose(independently_larger_peeq_step, expected, rtol=2.0e-8, atol=2.0e-8)

    crossing_step = np.zeros(7)
    _piecewise_peeq_derivatives_f64(1.0e-12, 5.0e-1, 1.0e-8, crossing_step)
    assert not np.allclose(crossing_step, expected, rtol=1.0e-3, atol=1.0e-3)
    assert crossing_step[0] == pytest.approx(1.27 * 3.25, rel=2.0e-7)


def test_scale_sensitive_step_has_no_universal_one_pascal_floor():
    scales = np.zeros(3)
    _stress_scales_f64(scales)
    np.testing.assert_allclose(scales, [4.0e-9, 3.0e9, 5.0e-12], rtol=0, atol=0)

    x = 1.0e-9
    rel_step = 2.0e-3
    abs_step = 1.0e-15
    scale = max(abs(x), abs(x**3), _CUBIC.sigma_ref)
    h = rel_step * max(scale, abs(x)) + abs_step
    expected_central = 3.0 * x * x + h * h
    actual = _cubic_gradient_f64(x, rel_step, abs_step)
    assert actual == pytest.approx(expected_central, rel=2.0e-9, abs=1.0e-30)

    one_pascal_h = rel_step * max(1.0, abs(x)) + abs_step
    wrong_one_pascal = 3.0 * x * x + one_pascal_h * one_pascal_h
    assert not np.isclose(actual, wrong_one_pascal, rtol=1.0e-3, atol=1.0e-20)


def test_zero_and_hydrostatic_inputs_remain_finite():
    for sigma in (np.zeros(6), np.array([2.0, 2.0, 2.0, 0.0, 0.0, 0.0])):
        out = np.zeros(66)
        _evaluate_f64(sigma, 0.0, 1.0e-5, 1.0e-9, 4.0e-3, 1.0e-7, out)
        assert np.isfinite(out).all()
