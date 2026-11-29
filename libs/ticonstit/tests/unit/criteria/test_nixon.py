"""NixonCriterion: coefficient interpolation, card admissibility, q/n/q_p against source
goldens, NaN poisoning of invalid states, and the implicit stress/peeq derivatives."""

import gc
import os
import warnings
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit.criteria import (
    CRITERION_DEVICE_CONTRACT,
    CRITERION_TABLE,
    CriterionProtocol,
    validate_criterion_type,
)
from ticonstit.criteria.nixon_j2j3 import (
    NixonAdmissibilityError,
    NixonAdmissibilityWarning,
    NixonCriterion,
    NixonParams,
    _knot_c_admissible_interval,
    _segment_denominator_profile,
    interpolate_nixon_coefficients,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_ROOT = Path(__file__).resolve().parents[5]
_GOLDEN_PATH = _ROOT / "tests/oracles/data/nixon_goldens.npz"
with np.load(_GOLDEN_PATH, allow_pickle=False) as _golden:
    _KNOTS = tuple(float(value) for value in _golden["peeq_knots"])
    _COEFFICIENT_VALUES = _golden["coefficient_values"].copy()
    _FIXED_COEFFICIENTS = tuple(float(value) for value in _golden["a1_a5_a6"])
    _STATE_NAMES = _golden["state_names"].copy()
    _STATES = _golden["states"].copy()
    _PEEQ = _golden["peeq"].copy()
    _EXPECTED_Q = _golden["equivalent_stress"].copy()
    _EXPECTED_NORMAL = _golden["tensor_gradient"].copy()
    _EXPECTED_NUMERICAL_NORMAL = _golden["tensor_numerical_gradient"].copy()
    _EXPECTED_Q_P = _golden["derivative_peeq"].copy()
    _EXPECTED_NUMERICAL_Q_P = _golden["numerical_derivative_peeq"].copy()

_A2, _A3, _A4, _C = (tuple(float(value) for value in row) for row in _COEFFICIENT_VALUES)
_PARAMS = NixonParams(_KNOTS, _A2, _A3, _A4, _C, *_FIXED_COEFFICIENTS)
_NIXON_F64 = NixonCriterion(_PARAMS, ti.f64)
_NIXON_F32 = NixonCriterion(_PARAMS, ti.f32)
_ONES = (1.0,) * 6
_NEGATIVE_ONES = (-1.0,) * 6
_CRITICAL_NORMALIZATION_C = 1.5 * np.sqrt(3.0)
_G_INV = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
_MIXED_STRESS = np.array([510.0, -130.0, 85.0, 40.0, -65.0, 95.0])
_NO_STRENGTH_DIFFERENTIAL = NixonCriterion(
    NixonParams(_KNOTS, _A2, _A3, _A4, (0.0,) * 6, *_FIXED_COEFFICIENTS),
    ti.f64,
)
_COMPRESSION_STRESS = np.array([-900.0, 0.0, 0.0, 0.0, 0.0, 0.0])
_COMPRESSION_PEEQ = 0.0
_COMPRESSION_Q = 927.5106898573933
_COMPRESSION_NORMAL = np.array(
    [-1.0305674331748815, 0.6321844798810099, 0.3983829532938714, 0.0, 0.0, 0.0]
)
_COMPRESSION_Q_P = -210.28113708955735

# --- admissibility cards ---------------------------------------------------
# Mid-segment denominator dip: both knots of segment 0 have a positive
# denominator but the nonlinear interpolant dips negative in the interior.
_DIP_A2 = (0.443, 1.638, 1.638, 1.638, 1.638, 1.638)
_DIP_A3 = (1.715, 0.707, 0.707, 0.707, 0.707, 0.707)
_DIP_C = (4.405, 1.763, 1.763, 1.763, 1.763, 1.763)


def _dip_params():
    return NixonParams(_KNOTS, _DIP_A2, _DIP_A3, _ONES, _DIP_C, 1.0, 1.0, 1.0)


# c beyond |c| <= 3*sqrt(3)/2 with a2 = a3 = -1: P = a2*a3*(a2+a3) < 0 keeps the
# denominator 3^{3/2} + 2c positive, so the coefficient check only warns.
def _band_params(c_value):
    return NixonParams(_KNOTS, _NEGATIVE_ONES, _NEGATIVE_ONES, _ONES, (c_value,) * 6, 1.0, 1.0, 1.0)


# a2 == a3 == 0: Q vanishes for non-hydrostatic stress.
def _degenerate_params():
    return NixonParams(_KNOTS, (0.0,) * 6, (0.0,) * 6, _ONES, (0.1,) * 6, 1.0, 1.0, 1.0)


def _normalization_guard_criterion(c_value, ti_type):
    return NixonCriterion(
        NixonParams(_KNOTS, _ONES, _ONES, _ONES, (float(c_value),) * 6, 1.0, 1.0, 1.0),
        ti_type,
    )


_SINGULAR_F64 = _normalization_guard_criterion(_CRITICAL_NORMALIZATION_C, ti.f64)
_NEAR_SINGULAR_F64 = _normalization_guard_criterion(
    np.nextafter(_CRITICAL_NORMALIZATION_C, 0.0), ti.f64
)
_SINGULAR_F32 = _normalization_guard_criterion(np.float32(_CRITICAL_NORMALIZATION_C), ti.f32)
_NEAR_SINGULAR_F32 = _normalization_guard_criterion(
    np.nextafter(np.float32(_CRITICAL_NORMALIZATION_C), np.float32(0.0)), ti.f32
)


def _numerator_guard_criterion(c_value, ti_type):
    return NixonCriterion(
        NixonParams(
            _KNOTS,
            _NEGATIVE_ONES,
            _NEGATIVE_ONES,
            _ONES,
            (float(c_value),) * 6,
            1.0,
            1.0,
            1.0,
        ),
        ti_type,
    )


_CRITICAL_NUMERATOR_C_F64 = np.float64(1.5) * np.sqrt(np.float64(3.0))
_ZERO_NUMERATOR_C_F64 = np.nextafter(_CRITICAL_NUMERATOR_C_F64, np.float64(0.0))
_NEAR_ZERO_NUMERATOR_C_F64 = np.nextafter(_ZERO_NUMERATOR_C_F64, np.float64(0.0))
_NEGATIVE_NUMERATOR_C_F64 = np.float64(1.125) * _ZERO_NUMERATOR_C_F64
_CRITICAL_NUMERATOR_C_F32 = np.float32(1.5) * np.sqrt(np.float32(3.0))
_ZERO_NUMERATOR_C_F32 = np.nextafter(_CRITICAL_NUMERATOR_C_F32, np.float32(np.inf))
_NEAR_ZERO_NUMERATOR_C_F32 = np.nextafter(_ZERO_NUMERATOR_C_F32, np.float32(0.0))
_NEGATIVE_NUMERATOR_C_F32 = np.float32(1.125) * _ZERO_NUMERATOR_C_F32

_ZERO_NUMERATOR_F64 = _numerator_guard_criterion(_ZERO_NUMERATOR_C_F64, ti.f64)
_NEAR_ZERO_NUMERATOR_F64 = _numerator_guard_criterion(_NEAR_ZERO_NUMERATOR_C_F64, ti.f64)
_NEGATIVE_NUMERATOR_F64 = _numerator_guard_criterion(_NEGATIVE_NUMERATOR_C_F64, ti.f64)
_ZERO_NUMERATOR_F32 = _numerator_guard_criterion(_ZERO_NUMERATOR_C_F32, ti.f32)
_NEAR_ZERO_NUMERATOR_F32 = _numerator_guard_criterion(_NEAR_ZERO_NUMERATOR_C_F32, ti.f32)
_NEGATIVE_NUMERATOR_F32 = _numerator_guard_criterion(_NEGATIVE_NUMERATOR_C_F32, ti.f32)


def _isolated_numerator_terms(c_value, dtype):
    quadratic = dtype(6.0)
    cubic = dtype(2.0)
    normalization_base = dtype(3.0)
    normalization_product = dtype(-2.0)
    numerator_first = dtype(quadratic * np.sqrt(quadratic)) / dtype(
        dtype(54.0) * np.sqrt(dtype(2.0))
    )
    numerator_second = dtype(cubic * dtype(c_value)) / dtype(27.0)
    normalization_first = dtype(normalization_base * np.sqrt(normalization_base))
    normalization_second = dtype(normalization_product * dtype(c_value))
    return (
        dtype(numerator_first - numerator_second),
        dtype(abs(numerator_first) + abs(numerator_second)),
        dtype(normalization_first - normalization_second),
        dtype(abs(normalization_first) + abs(normalization_second)),
    )


@ti.kernel
def _evaluate_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    peeq: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    normals: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _NIXON_F64.value_grad(sigma, peeq[state], 0.0)
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        scalars[state, 2] = _NIXON_F64.value(sigma, peeq[state], 0.0)
        for coordinate in ti.static(range(6)):
            normals[state, coordinate] = normal[coordinate]


@ti.kernel
def _evaluate_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    peeq: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    normals: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _NIXON_F32.value_grad(sigma, peeq[state], 0.0)
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        scalars[state, 2] = _NIXON_F32.value(sigma, peeq[state], 0.0)
        for coordinate in ti.static(range(6)):
            normals[state, coordinate] = normal[coordinate]


@ti.kernel
def _evaluate_without_strength_differential(
    stress: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
    q, _normal, _q_p = _NO_STRENGTH_DIFFERENTIAL.value_grad(sigma, 0.0, 0.0)
    out[0] = q


@ti.kernel
def _evaluate_normalization_guards_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    normals: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _SINGULAR_F64.value_grad(sigma, 0.1, 0.0)
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        scalars[state, 2] = _SINGULAR_F64.value(sigma, 0.1, 0.0)
        for coordinate in ti.static(range(6)):
            normals[state, coordinate] = normal[coordinate]

        q, normal, q_p = _NEAR_SINGULAR_F64.value_grad(sigma, 0.1, 0.0)
        row = state + stresses.shape[0]
        scalars[row, 0] = q
        scalars[row, 1] = q_p
        scalars[row, 2] = _NEAR_SINGULAR_F64.value(sigma, 0.1, 0.0)
        for coordinate in ti.static(range(6)):
            normals[row, coordinate] = normal[coordinate]


@ti.kernel
def _evaluate_normalization_guards_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    normals: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _SINGULAR_F32.value_grad(sigma, 0.1, 0.0)
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        scalars[state, 2] = _SINGULAR_F32.value(sigma, 0.1, 0.0)
        for coordinate in ti.static(range(6)):
            normals[state, coordinate] = normal[coordinate]

        q, normal, q_p = _NEAR_SINGULAR_F32.value_grad(sigma, 0.1, 0.0)
        row = state + stresses.shape[0]
        scalars[row, 0] = q
        scalars[row, 1] = q_p
        scalars[row, 2] = _NEAR_SINGULAR_F32.value(sigma, 0.1, 0.0)
        for coordinate in ti.static(range(6)):
            normals[row, coordinate] = normal[coordinate]


@ti.kernel
def _evaluate_numerator_guards_f64(
    stress: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    normals: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
    q, normal, q_p = _ZERO_NUMERATOR_F64.value_grad(sigma, 0.1, 0.0)
    scalars[0, 0] = q
    scalars[0, 1] = q_p
    scalars[0, 2] = _ZERO_NUMERATOR_F64.value(sigma, 0.1, 0.0)
    for coordinate in ti.static(range(6)):
        normals[0, coordinate] = normal[coordinate]

    q, normal, q_p = _NEAR_ZERO_NUMERATOR_F64.value_grad(sigma, 0.1, 0.0)
    scalars[1, 0] = q
    scalars[1, 1] = q_p
    scalars[1, 2] = _NEAR_ZERO_NUMERATOR_F64.value(sigma, 0.1, 0.0)
    for coordinate in ti.static(range(6)):
        normals[1, coordinate] = normal[coordinate]

    q, normal, q_p = _NEGATIVE_NUMERATOR_F64.value_grad(sigma, 0.1, 0.0)
    scalars[2, 0] = q
    scalars[2, 1] = q_p
    scalars[2, 2] = _NEGATIVE_NUMERATOR_F64.value(sigma, 0.1, 0.0)
    for coordinate in ti.static(range(6)):
        normals[2, coordinate] = normal[coordinate]


@ti.kernel
def _evaluate_numerator_guards_f32(
    stress: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    normals: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
    q, normal, q_p = _ZERO_NUMERATOR_F32.value_grad(sigma, 0.1, 0.0)
    scalars[0, 0] = q
    scalars[0, 1] = q_p
    scalars[0, 2] = _ZERO_NUMERATOR_F32.value(sigma, 0.1, 0.0)
    for coordinate in ti.static(range(6)):
        normals[0, coordinate] = normal[coordinate]

    q, normal, q_p = _NEAR_ZERO_NUMERATOR_F32.value_grad(sigma, 0.1, 0.0)
    scalars[1, 0] = q
    scalars[1, 1] = q_p
    scalars[1, 2] = _NEAR_ZERO_NUMERATOR_F32.value(sigma, 0.1, 0.0)
    for coordinate in ti.static(range(6)):
        normals[1, coordinate] = normal[coordinate]

    q, normal, q_p = _NEGATIVE_NUMERATOR_F32.value_grad(sigma, 0.1, 0.0)
    scalars[2, 0] = q
    scalars[2, 1] = q_p
    scalars[2, 2] = _NEGATIVE_NUMERATOR_F32.value(sigma, 0.1, 0.0)
    for coordinate in ti.static(range(6)):
        normals[2, coordinate] = normal[coordinate]


@ti.kernel
def _evaluate_device_interpolation(
    peeq: ti.f64,
    values: ti.types.ndarray(dtype=ti.f64, ndim=1),
    slopes: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    (
        a1,
        a2,
        a3,
        a4,
        a5,
        a6,
        c,
        da2_dp,
        da3_dp,
        da4_dp,
        dc_dp,
    ) = _NIXON_F64._interpolate_coefficients(peeq, peeq)
    for index, value in ti.static(enumerate((a1, a2, a3, a4, a5, a6, c))):
        values[index] = value
    for index, slope in ti.static(enumerate((da2_dp, da3_dp, da4_dp, dc_dp))):
        slopes[index] = slope


@ti.kernel
def _evaluate_device_interpolation_f32(
    peeq: ti.f32,
    values: ti.types.ndarray(dtype=ti.f32, ndim=1),
    slopes: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    state = _NIXON_F32._interpolate_coefficients(peeq, peeq)
    for index in ti.static(range(7)):
        values[index] = state[index]
    for index in ti.static(range(4)):
        slopes[index] = state[index + 7]


def _endpoint_guard_criterion(dtype, ti_type):
    """Return a card finite at the base and singular at its plus peeq endpoint."""

    base = dtype(np.nextafter(dtype(_KNOTS[3]), dtype(np.inf)))
    relative_step = dtype(1.0e-5 if dtype is np.float64 else 5.0e-3)
    absolute_step = dtype(1.0e-8 if dtype is np.float64 else 2.0e-5)
    h = dtype(relative_step * abs(base) + absolute_step)
    critical = dtype(_CRITICAL_NORMALIZATION_C)
    base_c = dtype(0.5) * critical
    invalid_endpoint_c = dtype(1.001) * critical
    slope = dtype((invalid_endpoint_c - base_c) / h)
    lower = dtype(_KNOTS[3])
    upper = dtype(_KNOTS[4])
    c_lower = dtype(base_c - slope * dtype(base - lower))
    c_upper = dtype(c_lower + slope * dtype(upper - lower))
    c_values = (
        float(c_lower),
        float(c_lower),
        float(c_lower),
        float(c_lower),
        float(c_upper),
        float(c_upper),
    )
    criterion = NixonCriterion(
        NixonParams(_KNOTS, _ONES, _ONES, _ONES, c_values, 1.0, 1.0, 1.0),
        ti_type,
    )
    return criterion, float(base)


_ENDPOINT_F64, _ENDPOINT_PEEQ_F64 = _endpoint_guard_criterion(np.float64, ti.f64)
_ENDPOINT_F32, _ENDPOINT_PEEQ_F32 = _endpoint_guard_criterion(np.float32, ti.f32)
# Source-scalar numerator limits for the base below and its exact production
# positive-yz endpoint are 9.2021199919192 and 9.196547044921648.  Their
# midpoint makes only the endpoint inadmissible while the denominator is safe.
_STRESS_ENDPOINT_BASE_C_LIMIT = 9.2021199919192
_STRESS_ENDPOINT_PLUS_C_LIMIT = 9.196547044921648
_STRESS_ENDPOINT_C = 0.5 * (_STRESS_ENDPOINT_BASE_C_LIMIT + _STRESS_ENDPOINT_PLUS_C_LIMIT)
_STRESS_ENDPOINT_F64 = NixonCriterion(
    NixonParams(
        _KNOTS,
        _NEGATIVE_ONES,
        _NEGATIVE_ONES,
        _ONES,
        (_STRESS_ENDPOINT_C,) * 6,
        1.0,
        1.0,
        1.0,
    ),
    ti.f64,
)
_STRESS_ENDPOINT_BASE = np.array([0.0, 0.1, 0.0, -0.1, -0.1, 0.0])


@ti.kernel
def _evaluate_hess_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    peeq: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, hessian, q_p, n_p = _NIXON_F64.value_grad_hess(sigma, peeq[state], 0.0)
        out[state, 0] = q
        out[state, 1] = q_p
        for i in ti.static(range(6)):
            out[state, 2 + i] = normal[i]
            out[state, 8 + i] = n_p[i]
            for j in ti.static(range(6)):
                out[state, 14 + 6 * i + j] = hessian[i, j]


@ti.kernel
def _evaluate_hess_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    peeq: ti.types.ndarray(dtype=ti.f32, ndim=1),
    out: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, hessian, q_p, n_p = _NIXON_F32.value_grad_hess(sigma, peeq[state], 0.0)
        out[state, 0] = q
        out[state, 1] = q_p
        for i in ti.static(range(6)):
            out[state, 2 + i] = normal[i]
            out[state, 8 + i] = n_p[i]
            for j in ti.static(range(6)):
                out[state, 14 + 6 * i + j] = hessian[i, j]


@ti.kernel
def _evaluate_endpoint_guard_f64(
    stress: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
    q_base, normal_base, q_p_base = _ENDPOINT_F64.value_grad(sigma, _ENDPOINT_PEEQ_F64, 0.0)
    q, normal, hessian, q_p, n_p = _ENDPOINT_F64.value_grad_hess(sigma, _ENDPOINT_PEEQ_F64, 0.0)
    out[0] = q
    out[1] = q_p
    for i in ti.static(range(6)):
        out[2 + i] = normal[i]
        out[8 + i] = n_p[i]
        for j in ti.static(range(6)):
            out[14 + 6 * i + j] = hessian[i, j]
    out[50] = q_base
    out[51] = q_p_base
    for i in ti.static(range(6)):
        out[52 + i] = normal_base[i]


@ti.kernel
def _evaluate_endpoint_guard_f32(
    stress: ti.types.ndarray(dtype=ti.f32, ndim=1),
    out: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
    q_base, normal_base, q_p_base = _ENDPOINT_F32.value_grad(sigma, _ENDPOINT_PEEQ_F32, 0.0)
    q, normal, hessian, q_p, n_p = _ENDPOINT_F32.value_grad_hess(sigma, _ENDPOINT_PEEQ_F32, 0.0)
    out[0] = q
    out[1] = q_p
    for i in ti.static(range(6)):
        out[2 + i] = normal[i]
        out[8 + i] = n_p[i]
        for j in ti.static(range(6)):
            out[14 + 6 * i + j] = hessian[i, j]
    out[50] = q_base
    out[51] = q_p_base
    for i in ti.static(range(6)):
        out[52 + i] = normal_base[i]


@ti.kernel
def _evaluate_stress_endpoint_guard_f64(
    stress: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
    q_base, normal_base, q_p_base = _STRESS_ENDPOINT_F64.value_grad(sigma, 0.1, 0.0)
    scale = ti.max(ti.abs(q_base), ti.cast(_STRESS_ENDPOINT_F64.sigma_ref, ti.f64))
    for i in ti.static(range(6)):
        scale = ti.max(scale, ti.abs(sigma[i]))
    h = ti.cast(_STRESS_ENDPOINT_F64.stress_relative_step, ti.f64) * scale
    h += ti.cast(_STRESS_ENDPOINT_F64.stress_absolute_step, ti.f64)
    perturbation = sigma - sigma
    perturbation[5] = h
    q_endpoint, normal_endpoint, q_p_endpoint = _STRESS_ENDPOINT_F64.value_grad(
        sigma + perturbation, 0.1, 0.0
    )
    q, normal, hessian, q_p, n_p = _STRESS_ENDPOINT_F64.value_grad_hess(sigma, 0.1, 0.0)

    out[0] = q
    out[1] = q_p
    for i in ti.static(range(6)):
        out[2 + i] = normal[i]
        out[8 + i] = n_p[i]
        for j in ti.static(range(6)):
            out[14 + 6 * i + j] = hessian[i, j]
    out[50] = q_base
    out[51] = q_p_base
    out[58] = q_endpoint
    out[59] = q_p_endpoint
    for i in ti.static(range(6)):
        out[52 + i] = normal_base[i]
        out[60 + i] = normal_endpoint[i]


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


def _device_results(criterion_dtype, stresses, peeq):
    stresses = np.asarray(stresses, dtype=criterion_dtype)
    peeq = np.asarray(peeq, dtype=criterion_dtype)
    scalars = np.empty((len(stresses), 3), dtype=criterion_dtype)
    normals = np.empty((len(stresses), 6), dtype=criterion_dtype)
    if criterion_dtype is np.float32:
        _evaluate_f32(stresses, peeq, scalars, normals)
    else:
        _evaluate_f64(stresses, peeq, scalars, normals)
    return scalars, normals


def _grad_results(dtype, stresses, peeq):
    """Return ``[q, q_p, n_0..n_5]`` rows from ``value_grad``."""

    scalars, normals = _device_results(dtype, stresses, peeq)
    return np.hstack((scalars[:, :2], normals))


def _hess_results(dtype, stresses, peeq):
    stresses = np.asarray(stresses, dtype=dtype)
    peeq = np.asarray(peeq, dtype=dtype)
    out = np.empty((len(stresses), 50), dtype=dtype)
    (_evaluate_hess_f32 if dtype is np.float32 else _evaluate_hess_f64)(stresses, peeq, out)
    return out


def _independent_stress_hessian(dtype, sigma, peeq, relative_step):
    sigma = np.asarray(sigma, dtype=dtype)
    scale = max(float(np.max(np.abs(sigma))), 1.0)
    stresses = []
    peeq_values = []
    steps = []
    for column in range(6):
        h = dtype(relative_step * max(scale, abs(float(sigma[column]))))
        assert dtype(sigma[column] + h) != sigma[column]
        plus = sigma.copy()
        minus = sigma.copy()
        plus[column] += h
        minus[column] -= h
        stresses.extend((plus, minus))
        peeq_values.extend((peeq, peeq))
        steps.append(float(h))
    normals = _grad_results(dtype, stresses, np.full(len(stresses), peeq, dtype=dtype))[:, 2:]
    hessian = np.empty((6, 6), dtype=np.float64)
    for column, h in enumerate(steps):
        hessian[:, column] = (
            normals[2 * column].astype(np.float64) - normals[2 * column + 1].astype(np.float64)
        ) / (2.0 * h)
    return hessian


def _independent_peeq_normal(dtype, sigma, peeq, h, *, left_knot=False, first_knot=False):
    h = dtype(h)
    peeq = dtype(peeq)
    if first_knot:
        points = np.asarray((peeq, peeq + h, peeq + h + h), dtype=dtype)
        normals = _grad_results(dtype, np.repeat([sigma], 3, axis=0), points)[:, 2:]
        return (
            -3.0 * normals[0].astype(np.float64)
            + 4.0 * normals[1].astype(np.float64)
            - normals[2].astype(np.float64)
        ) / (2.0 * float(h))
    if left_knot:
        points = np.asarray((peeq, peeq - h, peeq - h - h), dtype=dtype)
        normals = _grad_results(dtype, np.repeat([sigma], 3, axis=0), points)[:, 2:]
        return (
            3.0 * normals[0].astype(np.float64)
            - 4.0 * normals[1].astype(np.float64)
            + normals[2].astype(np.float64)
        ) / (2.0 * float(h))
    points = np.asarray((peeq + h, peeq - h), dtype=dtype)
    normals = _grad_results(dtype, np.repeat([sigma], 2, axis=0), points)[:, 2:]
    return (normals[0].astype(np.float64) - normals[1].astype(np.float64)) / (2.0 * float(h))


def _device_state(peeq: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.empty(7)
    slopes = np.empty(4)
    _evaluate_device_interpolation(peeq, values, slopes)
    return values, slopes


def _device_state_f32(peeq: float) -> tuple[np.ndarray, np.ndarray]:
    values = np.empty(7, dtype=np.float32)
    slopes = np.empty(4, dtype=np.float32)
    _evaluate_device_interpolation_f32(peeq, values, slopes)
    return values, slopes


def _independent_expected(peeq: float, dtype=np.float64):
    knots = np.asarray(_KNOTS, dtype=dtype)
    rows = np.asarray((_A2, _A3, _A4, _C), dtype=dtype)
    p = dtype(peeq)
    if p > knots[-1]:
        evolving = rows[:, -1]
        slopes = np.zeros(4, dtype=dtype)
    else:
        upper = int(np.searchsorted(knots, p, side="left"))
        segment = max(0, upper - 1)
        slopes = (rows[:, segment + 1] - rows[:, segment]) / (knots[segment + 1] - knots[segment])
        evolving = rows[:, segment] + slopes * (p - knots[segment])
    fixed = np.asarray(_FIXED_COEFFICIENTS, dtype=dtype)
    values = np.asarray((fixed[0], *evolving[:3], fixed[1], fixed[2], evolving[3]), dtype=dtype)
    return values, slopes


def test_coefficients_and_slopes_use_the_left_segment_at_every_knot():
    rows = np.asarray((_A2, _A3, _A4, _C))
    probes = [
        0.0,
        0.01,
        *_KNOTS[1:],
        _KNOTS[-1] + 1.0e-9,
        float(np.nextafter(np.float32(_KNOTS[-1]), np.float32(np.inf))),
        1.0,
    ]
    for knot in _KNOTS[1:-1]:
        probes.extend((knot - 1.0e-9, knot + 1.0e-9))
    for peeq in probes:
        state = interpolate_nixon_coefficients(peeq, _PARAMS)
        if peeq > _KNOTS[-1]:
            expected_evolving = rows[:, -1]
            expected_slopes = np.zeros(4)
        else:
            upper = int(np.searchsorted(_KNOTS, peeq, side="left"))
            segment = max(0, upper - 1)
            delta = _KNOTS[segment + 1] - _KNOTS[segment]
            expected_slopes = (rows[:, segment + 1] - rows[:, segment]) / delta
            expected_evolving = rows[:, segment] + expected_slopes * (peeq - _KNOTS[segment])

        np.testing.assert_allclose(state.evolving_values, expected_evolving)
        np.testing.assert_allclose(state.evolving_slopes, expected_slopes)
        assert state.fixed_values == _FIXED_COEFFICIENTS

        device_values, device_slopes = _device_state(peeq)
        np.testing.assert_allclose(
            device_values,
            (
                _FIXED_COEFFICIENTS[0],
                *expected_evolving[:3],
                *_FIXED_COEFFICIENTS[1:],
                expected_evolving[3],
            ),
            rtol=2.0e-15,
            atol=2.0e-15,
        )
        np.testing.assert_allclose(device_slopes, expected_slopes, rtol=2.0e-15)

        expected_values_f32, expected_slopes_f32 = _independent_expected(peeq, np.float32)
        device_values_f32, device_slopes_f32 = _device_state_f32(peeq)
        np.testing.assert_allclose(
            device_values_f32,
            expected_values_f32,
            rtol=2.0e-6,
            atol=2.0e-7,
        )
        np.testing.assert_allclose(
            device_slopes_f32,
            expected_slopes_f32,
            rtol=2.0e-6,
            atol=2.0e-7,
        )

    left_slope = (rows[:, 2] - rows[:, 1]) / (_KNOTS[2] - _KNOTS[1])
    right_slope = (rows[:, 3] - rows[:, 2]) / (_KNOTS[3] - _KNOTS[2])
    knot_state = interpolate_nixon_coefficients(_KNOTS[2], _PARAMS)
    np.testing.assert_allclose(knot_state.evolving_values, rows[:, 2])
    np.testing.assert_allclose(knot_state.evolving_slopes, left_slope)
    assert not np.allclose(knot_state.evolving_slopes, right_slope)
    np.testing.assert_array_equal(
        interpolate_nixon_coefficients(_KNOTS[-1] + 1.0, _PARAMS).evolving_slopes,
        np.zeros(4),
    )


def test_malformed_cards_and_peeq_fail_loudly():
    with pytest.raises(FrozenInstanceError):
        _PARAMS.a2_values = tuple(reversed(_PARAMS.a2_values))
    with pytest.raises(ValueError, match="exactly six"):
        replace(_PARAMS, a2_values=_A2[:-1])
    with pytest.raises(ValueError, match=r"first peeq knot.*zero"):
        replace(_PARAMS, peeq_knots=(1.0e-4, *_KNOTS[1:]))
    accepted_near_zero = replace(_PARAMS, peeq_knots=(5.0e-13, *_KNOTS[1:]))
    assert accepted_near_zero.peeq_knots[0] == 0.0

    for knots in (
        (0.0, 0.02, 0.02, 0.10, 0.20, 0.40),
        (0.0, 0.05, 0.02, 0.10, 0.20, 0.40),
        (5.0e-13, 1.0e-13, 0.05, 0.10, 0.20, 0.40),
    ):
        with pytest.raises(ValueError, match="strictly increasing"):
            replace(_PARAMS, peeq_knots=knots)

    for field, values in (
        ("peeq_knots", (0.0, 0.02, 0.05, np.nan, 0.20, 0.40)),
        ("a2_values", (0.92, 0.97, np.inf, 1.08, 1.12, 1.15)),
        ("a3_values", (1.18, 1.14, 1.09, -np.inf, 1.00, 0.96)),
        ("a4_values", (0.84, 0.89, True, 1.01, 1.06, 1.10)),
        ("c_values", (0.12, 0.10, 0.075, "bad", 0.020, 0.0)),
    ):
        with pytest.raises((TypeError, ValueError), match=field):
            replace(_PARAMS, **{field: values})
    for field, value in (("a1", np.nan), ("a5", True), ("a6", np.inf)):
        with pytest.raises((TypeError, ValueError), match=field):
            replace(_PARAMS, **{field: value})

    for invalid_peeq in (-1.0e-15, np.nan, np.inf, -np.inf, True, "0.1"):
        with pytest.raises((TypeError, ValueError), match="peeq"):
            interpolate_nixon_coefficients(invalid_peeq, _PARAMS)
    with pytest.raises(TypeError, match="NixonParams"):
        interpolate_nixon_coefficients(0.1, object())

    with pytest.raises(TypeError, match="Nixon params"):
        NixonCriterion(object())
    with pytest.raises(TypeError, match="ti_type"):
        NixonCriterion(_PARAMS, ti.i32)
    with pytest.raises(ValueError, match="remain finite"):
        NixonCriterion(replace(_PARAMS, a2_values=(1.0e100,) * 6), ti.f32)
    with pytest.raises(ValueError, match="remain strictly increasing"):
        NixonCriterion(
            replace(
                _PARAMS,
                peeq_knots=(0.0, 1.0e-50, 0.05, 0.10, 0.20, 0.40),
            ),
            ti.f32,
        )

    for invalid_peeq in (-1.0e-15, np.nan, np.inf, -np.inf):
        device_values, device_slopes = _device_state(invalid_peeq)
        assert np.all(np.isnan(device_values))
        assert np.all(np.isnan(device_slopes))

    terminal = interpolate_nixon_coefficients(0.8, _PARAMS)
    extrapolated = np.asarray(terminal.evolving_values) + 0.4 * np.asarray(
        interpolate_nixon_coefficients(0.4, _PARAMS).evolving_slopes
    )
    assert not np.allclose(terminal.evolving_values, extrapolated)


def test_admissible_card_passes_every_gate():
    with warnings.catch_warnings():
        warnings.simplefilter("error", NixonAdmissibilityWarning)
        _PARAMS.check_admissibility(strict=True)
        _NIXON_F64.validate_admissibility(check_psd=True, strict=True)
    NixonCriterion(_PARAMS, ti.f64, validate_admissibility=True)


def test_segment_violations_are_rejected_naming_the_segment():
    def _denominator(a2, a3, c):
        g = a2 * a2 + a2 * a3 + a3 * a3
        return g**1.5 - c * (a2 * a3 * (a2 + a3))

    # Knot-only checks pass the dip card; its segment-0 interior goes negative.
    assert _denominator(_DIP_A2[0], _DIP_A3[0], _DIP_C[0]) > 0.0
    assert _denominator(_DIP_A2[1], _DIP_A3[1], _DIP_C[1]) > 0.0
    _t, denominator, _scale, _g = _segment_denominator_profile(
        _DIP_A2[0], _DIP_A2[1], _DIP_A3[0], _DIP_A3[1], _DIP_C[0], _DIP_C[1]
    )
    assert denominator < 0.0

    with pytest.raises(NixonAdmissibilityError) as excinfo:
        _dip_params().check_admissibility(strict=True)
    message = str(excinfo.value)
    assert "segment 0" in message
    assert "denominator" in message.lower()
    with pytest.raises(NixonAdmissibilityError):
        NixonCriterion(_dip_params(), ti.f64, validate_admissibility=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _dip_params().check_admissibility(strict=False)
    assert any(issubclass(w.category, NixonAdmissibilityWarning) for w in caught)

    with pytest.raises(NixonAdmissibilityError) as degenerate:
        _degenerate_params().check_admissibility(strict=True)
    assert "segment" in str(degenerate.value)
    assert "degenerate" in str(degenerate.value).lower()


def test_c_outside_the_classical_band_warns_and_a_nonpositive_denominator_errors():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _band_params(2.9).check_admissibility(strict=True)
    band_warnings = [w for w in caught if issubclass(w.category, NixonAdmissibilityWarning)]
    assert band_warnings
    message = str(band_warnings[0].message)
    assert "knot" in message
    assert "3*sqrt(3)/2" in message or "2.598" in message

    _lower, upper, product = _knot_c_admissible_interval(1.0, 1.0)
    assert product > 0.0
    with pytest.raises(NixonAdmissibilityError) as excinfo:
        NixonParams(
            _KNOTS, _ONES, _ONES, _ONES, (1.2 * upper,) * 6, 1.0, 1.0, 1.0
        ).check_admissibility(strict=True)
    assert "denominator" in str(excinfo.value).lower()


def test_indefinite_card_is_caught_only_by_the_hessian_psd_spot_check():
    # Denominator 3^{3/2} + 2*3.5 > 0 passes the coefficient gate; the surface
    # is non-convex.
    indefinite = NixonCriterion(_band_params(3.5), ti.f64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NixonAdmissibilityWarning)
        indefinite.params.check_admissibility(strict=True)
        with pytest.raises(NixonAdmissibilityError) as excinfo:
            indefinite.check_hessian_psd(strict=True)
    message = str(excinfo.value)
    assert "positive semidefinite" in message.lower()
    assert "eigenvalue" in message.lower()
    assert "sigma=" in message
    assert "peeq=" in message
    assert any(tag in message for tag in ("uniaxial", "shear", "biaxial", "lode", "mixed"))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        indefinite.check_hessian_psd(strict=False)
    assert any(
        issubclass(w.category, NixonAdmissibilityWarning)
        and "positive semidefinite" in str(w.message).lower()
        for w in caught
    )


def test_q_normal_and_peeq_slope_match_source_goldens():

    stresses = np.vstack((_STATES, _COMPRESSION_STRESS))
    peeq = np.append(_PEEQ, _COMPRESSION_PEEQ)
    expected_q = np.append(_EXPECTED_Q, _COMPRESSION_Q)
    expected_normal = np.vstack((_EXPECTED_NORMAL, _COMPRESSION_NORMAL))
    expected_q_p = np.append(_EXPECTED_Q_P, _COMPRESSION_Q_P)

    scalars_f64, normals_f64 = _device_results(np.float64, stresses, peeq)
    np.testing.assert_allclose(scalars_f64[:, 0], expected_q, rtol=4.0e-13, atol=4.0e-11)
    np.testing.assert_allclose(normals_f64, expected_normal, rtol=8.0e-13, atol=8.0e-13)
    np.testing.assert_allclose(scalars_f64[:, 1], expected_q_p, rtol=2.0e-12, atol=2.0e-10)
    # q from value() and from value_grad() are separate kernel paths: bitwise on arm64; CUDA
    # contracts them differently and misses by one ulp of max|q|, so elsewhere 4 ulps.
    if ti.lang.impl.current_cfg().arch == ti.arm64:
        np.testing.assert_array_equal(scalars_f64[:, 2], scalars_f64[:, 0])
    else:
        q_ulps = 4.0 * np.spacing(float(np.max(np.abs(scalars_f64[:, 0]))))
        np.testing.assert_allclose(scalars_f64[:, 2], scalars_f64[:, 0], rtol=0.0, atol=q_ulps)
    np.testing.assert_allclose(
        normals_f64[:-1],
        _EXPECTED_NUMERICAL_NORMAL,
        rtol=2.0e-7,
        atol=8.0e-10,
    )
    np.testing.assert_allclose(
        scalars_f64[1:6, 1],
        _EXPECTED_NUMERICAL_Q_P[1:6],
        rtol=2.0e-8,
        atol=2.0e-7,
    )

    scalars_f32, normals_f32 = _device_results(np.float32, stresses, peeq)
    np.testing.assert_allclose(scalars_f32[:, 0], expected_q, rtol=8.0e-5, atol=8.0e-4)
    np.testing.assert_allclose(normals_f32, expected_normal, rtol=8.0e-5, atol=8.0e-5)
    np.testing.assert_allclose(scalars_f32[:, 1], expected_q_p, rtol=3.0e-4, atol=5.0e-2)
    np.testing.assert_allclose(scalars_f32[:, 2], scalars_f32[:, 0], rtol=2.0e-6, atol=2.0e-5)

    tension = int(np.flatnonzero(_STATE_NAMES == "uniaxial")[0])
    assert scalars_f64[-1, 0] > scalars_f64[tension, 0]
    np.testing.assert_array_equal(scalars_f64[6], np.zeros(3))
    np.testing.assert_array_equal(normals_f64[6], np.zeros(6))

    invalid_stresses = np.vstack(
        (
            np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0, np.inf, 0.0, 0.0]),
            np.zeros(6),
        )
    )
    invalid_peeq = np.array([0.1, 0.1, np.nan])
    invalid_scalars, invalid_normals = _device_results(np.float64, invalid_stresses, invalid_peeq)
    assert np.all(np.isnan(invalid_scalars))
    assert np.all(np.isnan(invalid_normals))

    # Dropping the strength-differential coefficient c changes q in compression.
    no_strength_q = np.empty(1)
    _evaluate_without_strength_differential(_COMPRESSION_STRESS, no_strength_q)
    assert abs(no_strength_q[0] - _COMPRESSION_Q) > 20.0


def test_singular_normalization_poisons_nonzero_stress_and_keeps_hydrostatic_zero():

    stresses_f64 = np.array(
        (
            (100.0, -20.0, 10.0, 5.0, -7.0, 11.0),
            (200.0, 200.0, 200.0, 0.0, 0.0, 0.0),
        )
    )
    for value in (
        _CRITICAL_NORMALIZATION_C,
        np.nextafter(_CRITICAL_NORMALIZATION_C, 0.0),
        np.float32(_CRITICAL_NORMALIZATION_C),
        np.nextafter(np.float32(_CRITICAL_NORMALIZATION_C), np.float32(0.0)),
    ):
        assert np.isfinite(value)
    assert _SINGULAR_F64.normalization_relative_tolerance == pytest.approx(
        64.0 * np.finfo(np.float64).eps, rel=0.0, abs=0.0
    )
    assert _SINGULAR_F32.normalization_relative_tolerance == pytest.approx(
        64.0 * np.finfo(np.float32).eps, rel=0.0, abs=0.0
    )
    assert (
        _SINGULAR_F32.normalization_relative_tolerance
        > _SINGULAR_F64.normalization_relative_tolerance
    )

    for dtype, kernel in (
        (np.float64, _evaluate_normalization_guards_f64),
        (np.float32, _evaluate_normalization_guards_f32),
    ):
        stresses = stresses_f64.astype(dtype)
        scalars = np.empty((4, 3), dtype=dtype)
        normals = np.empty((4, 6), dtype=dtype)
        kernel(stresses, scalars, normals)
        assert np.all(np.isnan(scalars[[0, 2]]))
        assert np.all(np.isnan(normals[[0, 2]]))
        np.testing.assert_array_equal(scalars[[1, 3]], np.zeros((2, 3)))
        np.testing.assert_array_equal(normals[[1, 3]], np.zeros((2, 6)))


def test_nonpositive_numerator_poisons_q_normal_and_peeq_slope():

    stress_f64 = np.array((-1.0, 0.0, 0.0, 0.0, 0.0, 0.0))
    cases = (
        (
            np.float64,
            _evaluate_numerator_guards_f64,
            (
                _ZERO_NUMERATOR_C_F64,
                _NEAR_ZERO_NUMERATOR_C_F64,
                _NEGATIVE_NUMERATOR_C_F64,
            ),
        ),
        (
            np.float32,
            _evaluate_numerator_guards_f32,
            (
                _ZERO_NUMERATOR_C_F32,
                _NEAR_ZERO_NUMERATOR_C_F32,
                _NEGATIVE_NUMERATOR_C_F32,
            ),
        ),
    )
    for dtype, kernel, c_values in cases:
        assert np.nextafter(c_values[0], dtype(0.0), dtype=dtype) == c_values[1]
        relative_tolerance = dtype(64.0 * np.finfo(dtype).eps)
        for index, c_value in enumerate(c_values):
            numerator, numerator_scale, denominator, denominator_scale = _isolated_numerator_terms(
                c_value, dtype
            )
            assert denominator > relative_tolerance * denominator_scale
            if index == 0:
                assert numerator == dtype(0.0)
            elif index == 1:
                assert dtype(0.0) < numerator <= (relative_tolerance * numerator_scale)
            else:
                assert numerator < -(relative_tolerance * numerator_scale)

        scalars = np.empty((3, 3), dtype=dtype)
        normals = np.empty((3, 6), dtype=dtype)
        kernel(stress_f64.astype(dtype), scalars, normals)
        assert np.all(np.isnan(scalars))
        assert np.all(np.isnan(normals))


@pytest.mark.slow
def test_stress_hessian_and_peeq_normal_match_independent_differences():
    """Interior/final knots use the left segment; the first knot uses segment zero."""

    cases = (
        (np.float64, 4.0e-5, 2.0e-5, 2.0e-8, 1.0e-10, 3.0e-7),
        (np.float32, 6.0e-3, 2.0e-3, 2.0e-3, 5.0e-7, 2.5e-2),
    )
    for dtype, stress_step, peeq_step, hess_rtol, hess_atol, n_p_tol in cases:
        interior_peeq = dtype(0.13)
        knot_peeq = dtype(_KNOTS[4])
        final_knot_peeq = dtype(_KNOTS[-1])
        first_knot_peeq = dtype(_KNOTS[0])
        stresses = np.repeat([_MIXED_STRESS], 4, axis=0)
        peeq_values = (
            interior_peeq,
            knot_peeq,
            final_knot_peeq,
            first_knot_peeq,
        )
        result = _hess_results(dtype, stresses, peeq_values)
        direct = _grad_results(dtype, stresses, peeq_values)

        preservation_tolerance = 16.0 * np.finfo(dtype).eps
        np.testing.assert_allclose(
            result[:, 0], direct[:, 0], rtol=preservation_tolerance, atol=0.0
        )
        np.testing.assert_allclose(
            result[:, 1], direct[:, 1], rtol=preservation_tolerance, atol=0.0
        )
        np.testing.assert_allclose(
            result[:, 2:8],
            direct[:, 2:8],
            rtol=preservation_tolerance,
            atol=preservation_tolerance,
        )

        expected_hessian = _independent_stress_hessian(
            dtype, _MIXED_STRESS, interior_peeq, stress_step
        )
        actual_hessian = result[0, 14:].reshape(6, 6).astype(np.float64)
        assert not np.allclose(
            np.zeros_like(expected_hessian),
            expected_hessian,
            rtol=hess_rtol,
            atol=hess_atol,
        )
        np.testing.assert_allclose(actual_hessian, expected_hessian, rtol=hess_rtol, atol=hess_atol)

        expected_n_p = _independent_peeq_normal(dtype, _MIXED_STRESS, interior_peeq, peeq_step)
        np.testing.assert_allclose(result[0, 8:14], expected_n_p, rtol=n_p_tol, atol=n_p_tol)
        expected_left_knot = _independent_peeq_normal(
            dtype, _MIXED_STRESS, knot_peeq, peeq_step, left_knot=True
        )
        np.testing.assert_allclose(result[1, 8:14], expected_left_knot, rtol=n_p_tol, atol=n_p_tol)
        expected_final_left = _independent_peeq_normal(
            dtype, _MIXED_STRESS, final_knot_peeq, peeq_step, left_knot=True
        )
        np.testing.assert_allclose(result[2, 8:14], expected_final_left, rtol=n_p_tol, atol=n_p_tol)
        criterion = _NIXON_F32 if dtype is np.float32 else _NIXON_F64
        production_peeq_h = dtype(
            criterion.peeq_relative_step * abs(first_knot_peeq) + criterion.peeq_absolute_step
        )
        assert dtype(first_knot_peeq - production_peeq_h) < dtype(0.0)
        expected_first_right = _independent_peeq_normal(
            dtype,
            _MIXED_STRESS,
            first_knot_peeq,
            peeq_step,
            first_knot=True,
        )
        np.testing.assert_allclose(
            result[3, 8:14], expected_first_right, rtol=n_p_tol, atol=n_p_tol
        )

        beyond = dtype(np.nextafter(dtype(_KNOTS[-1]), dtype(np.inf)))
        terminal = _hess_results(dtype, [_MIXED_STRESS], [beyond])[0]
        np.testing.assert_array_equal(terminal[8:14], np.zeros(6, dtype=dtype))

        guarded = _hess_results(
            dtype,
            (
                np.zeros(6),
                np.array([250.0, 250.0, 250.0, 0.0, 0.0, 0.0]),
                np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ),
            np.full(3, 0.1, dtype=dtype),
        )
        np.testing.assert_array_equal(guarded[:2], np.zeros((2, 50), dtype=dtype))
        assert np.all(np.isnan(guarded[2]))


@pytest.mark.slow
def test_stress_hessian_and_peeq_normal_differ_from_wrong_conventions():

    knot = _KNOTS[4]
    result = _hess_results(np.float64, [_MIXED_STRESS], [knot])[0]
    hessian = result[14:].reshape(6, 6)
    n_p = result[8:14]
    wrong_column_metric = hessian @ _G_INV
    wrong_symmetrized = 0.5 * (hessian + hessian.T)
    assert np.max(np.abs(hessian - wrong_column_metric)) > 1.0e-5
    assert np.max(np.abs(hessian - wrong_symmetrized)) > 1.0e-5
    assert np.max(np.abs(n_p)) > 1.0e-3
    assert abs(result[1]) > 1.0

    h = 2.0e-5
    crossing = _independent_peeq_normal(np.float64, _MIXED_STRESS, knot, h, left_knot=False)
    assert np.max(np.abs(n_p - crossing)) > 1.0e-3


@pytest.mark.slow
def test_endpoint_invalid_derivatives_poison_and_the_criterion_binds():

    for dtype, endpoint_kernel in (
        (np.float64, _evaluate_endpoint_guard_f64),
        (np.float32, _evaluate_endpoint_guard_f32),
    ):
        endpoint = np.empty(58, dtype=dtype)
        endpoint_kernel(_MIXED_STRESS.astype(dtype), endpoint)
        assert np.all(np.isnan(endpoint[:50]))
        assert np.all(np.isfinite(endpoint[50:]))

    stress_endpoint = np.empty(66, dtype=np.float64)
    assert _STRESS_ENDPOINT_PLUS_C_LIMIT < _STRESS_ENDPOINT_C
    assert _STRESS_ENDPOINT_C < _STRESS_ENDPOINT_BASE_C_LIMIT
    _evaluate_stress_endpoint_guard_f64(_STRESS_ENDPOINT_BASE, stress_endpoint)
    assert np.all(np.isnan(stress_endpoint[:50]))
    assert np.all(np.isfinite(stress_endpoint[50:58]))
    assert np.all(np.isnan(stress_endpoint[58:]))

    assert NixonCriterion.device_contract == CRITERION_DEVICE_CONTRACT
    assert isinstance(_NIXON_F64, CriterionProtocol)
    _NIXON_F64.validate_params({})
    assert _NIXON_F64.make_param_type(ti.f64) == ti.f64
    validate_criterion_type(NixonCriterion, expected=CRITERION_TABLE["nixon_j2j3"])
    bound = CRITERION_TABLE["nixon_j2j3"].bind(NixonCriterion)
    assert bound.implementation is NixonCriterion
    assert CRITERION_TABLE["nixon_j2j3"].implementation is None
