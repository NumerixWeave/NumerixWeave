"""Derivative policy shared by Yld2004 and Yld2011: shipped backend defaults, relative
finite-difference steps, and the repeated-spectrum fallbacks."""

import gc
import importlib.util
import inspect
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.criteria import (
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_ROOT = Path(__file__).resolve().parents[5]
with np.load(_ROOT / "tests/oracles/data/yld2004_goldens.npz", allow_pickle=False) as _golden:
    _YLD2004_EXPONENT = float(_golden["parameters"][0])
    _YLD2004_COEFFICIENTS = _golden["source_coefficients"].copy()
    _YLD2004_PARAMS = Yld2004Params(
        _YLD2004_EXPONENT,
        tuple(float(value) for value in _YLD2004_COEFFICIENTS.flat),
    )
    _REFERENCE_STATES = _golden["states"].copy()
with np.load(_ROOT / "tests/oracles/data/yld2011_goldens.npz", allow_pickle=False) as _golden:
    _YLD2011_EXPONENT = float(_golden["parameters"][0])
    _YLD2011_COEFFICIENTS = _golden["source_coefficients"].copy()
    _YLD2011_PARAMS = Yld2011Params(
        _YLD2011_EXPONENT,
        tuple(float(value) for value in _YLD2011_COEFFICIENTS.flat),
    )


def _transformation(coefficients):
    c12, c13, c21, c23, c31, c32, c44, c55, c66 = coefficients
    source = np.array(
        [
            [0.0, -c12, -c13, 0.0, 0.0, 0.0],
            [-c21, 0.0, -c23, 0.0, 0.0, 0.0],
            [-c31, -c32, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c55, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c66],
        ]
    )
    deviator = np.eye(6)
    deviator[:3, :3] -= 1.0 / 3.0
    return source @ deviator


def _symmetric_matrix(raw):
    xx, yy, zz, xy, xz, yz = raw
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


_YLD2004_MAPS = tuple(_transformation(group) for group in _YLD2004_COEFFICIENTS)
_YLD2011_MAPS = tuple(_transformation(group) for group in _YLD2011_COEFFICIENTS)
_YLD2011_NORMALIZATION = (
    (4.0 / 3.0) ** _YLD2011_EXPONENT
    + 5.0 * (2.0 / 3.0) ** _YLD2011_EXPONENT
    + 6.0 * (1.0 / 3.0) ** _YLD2011_EXPONENT
)


def _equivalent_stress(stress, maps, exponent, normalization):
    spectra = tuple(np.linalg.eigvalsh(_symmetric_matrix(mapping @ stress)) for mapping in maps)
    if len(spectra) == 2:
        power_sum = np.sum(np.abs(spectra[0][:, None] - spectra[1][None, :]) ** exponent)
    else:
        power_sum = np.sum(np.abs(spectra[0][:, None] + spectra[1][None, :]) ** exponent)
        power_sum += np.sum(np.abs(spectra[2]) ** exponent)
    return float((power_sum / normalization) ** (1.0 / exponent))


def _source_derivatives(stress, scalar, step=0.01):
    """Whole-source central-difference gradient and Hessian of ``scalar``.

    ``step`` is a scalar or a length-6 per-coordinate vector; pass the device
    ``_stress_step`` so the oracle shares the device truncation error.
    """

    basis = np.eye(6)
    steps = np.broadcast_to(np.asarray(step, dtype=float), (6,))
    center = scalar(stress)
    coordinate_gradient = np.array(
        [
            (scalar(stress + steps[c] * basis[c]) - scalar(stress - steps[c] * basis[c]))
            / (2.0 * steps[c])
            for c in range(6)
        ]
    )
    coordinate_hessian = np.zeros((6, 6))
    for row in range(6):
        row_step = steps[row] * basis[row]
        coordinate_hessian[row, row] = (
            scalar(stress + row_step) - 2.0 * center + scalar(stress - row_step)
        ) / steps[row] ** 2
        for column in range(row):
            column_step = steps[column] * basis[column]
            mixed = (
                scalar(stress + row_step + column_step)
                - scalar(stress + row_step - column_step)
                - scalar(stress - row_step + column_step)
                + scalar(stress - row_step - column_step)
            ) / (4.0 * steps[row] * steps[column])
            coordinate_hessian[row, column] = mixed
            coordinate_hessian[column, row] = mixed
    inverse_metric = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    return inverse_metric @ coordinate_gradient, inverse_metric @ coordinate_hessian


def _normalized_spectral_gaps(stress, maps, dtype):
    """Compute each production-map normalized gap with independent eigvalsh."""

    stress = np.asarray(stress, dtype=dtype)
    gaps = []
    for mapping in maps:
        narrowed_map = np.asarray(mapping, dtype=dtype)
        eigenvalues = np.linalg.eigvalsh(_symmetric_matrix(narrowed_map @ stress))
        scale = float(np.max(np.abs(eigenvalues)))
        assert scale > 0.0
        gaps.append(float(np.min(np.diff(eigenvalues))) / scale)
    return np.asarray(gaps)


def _state_at_normalized_gap(repeated, maps, dtype, target_gap):
    """Bisect a fixed perturbation until the minimum map gap reaches target."""

    direction = np.array([19.0, -7.0, -12.0, 11.0, -13.0, 17.0])
    lower = 0.0
    upper = 1.0e-8
    while np.min(_normalized_spectral_gaps(repeated + upper * direction, maps, dtype)) < target_gap:
        upper *= 2.0
    for _ in range(80):
        middle = 0.5 * (lower + upper)
        middle_state = np.asarray(repeated + middle * direction, dtype=dtype)
        if np.min(_normalized_spectral_gaps(middle_state, maps, dtype)) < target_gap:
            lower = middle
        else:
            upper = middle
    return np.asarray(repeated + upper * direction, dtype=dtype)


def _spectral_jacobian(stress, mapping, dtype):
    """Return an independent eigensystem derivative for a production map."""

    stress = np.asarray(stress, dtype=dtype)
    mapping = np.asarray(mapping, dtype=dtype)
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetric_matrix(mapping @ stress))
    derivative_tensors = [_symmetric_matrix(mapping[:, coordinate]) for coordinate in range(6)]
    jacobian = np.array(
        [
            [
                eigenvectors[:, eigen_index] @ tensor @ eigenvectors[:, eigen_index]
                for tensor in derivative_tensors
            ]
            for eigen_index in range(3)
        ]
    )
    return eigenvalues, jacobian


def _analytical_tensor_gradient(stress, maps, exponent, normalization, dtype):
    """Evaluate an independent simple-spectrum Yld tensor gradient."""

    states = tuple(_spectral_jacobian(stress, mapping, dtype) for mapping in maps)
    coordinate_gradient = np.zeros(6)
    if len(states) == 2:
        first, first_jacobian = states[0]
        second, second_jacobian = states[1]
        differences = first[:, None] - second[None, :]
        power_sum = np.sum(np.abs(differences) ** exponent)
        slopes = np.sign(differences) * np.abs(differences) ** (exponent - 1.0)
        coordinate_gradient = np.sum(
            slopes[:, :, None] * (first_jacobian[:, None, :] - second_jacobian[None, :, :]),
            axis=(0, 1),
        )
    else:
        first, first_jacobian = states[0]
        second, second_jacobian = states[1]
        third, third_jacobian = states[2]
        pair_sums = first[:, None] + second[None, :]
        power_sum = np.sum(np.abs(pair_sums) ** exponent)
        power_sum += np.sum(np.abs(third) ** exponent)
        pair_slopes = np.abs(pair_sums) ** (exponent - 2.0) * pair_sums
        coordinate_gradient = np.sum(
            pair_slopes[:, :, None] * (first_jacobian[:, None, :] + second_jacobian[None, :, :]),
            axis=(0, 1),
        )
        coordinate_gradient += np.sum(
            (np.abs(third) ** (exponent - 2.0) * third)[:, None] * third_jacobian,
            axis=0,
        )
    q = _equivalent_stress(stress, maps, exponent, normalization)
    inverse_metric = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    return inverse_metric @ (q * coordinate_gradient / power_sum)


def _active_repeated_stress(coefficients):
    c12, c13, c21, c23 = coefficients[:4]
    x = c13 - c12 - c23
    y = -(c13 - c23 + c21)
    return 100.0 * np.array([x, y, -x - y, 0.0, 0.0, 0.0])


def _rotated_uniaxial(magnitude=200.0):
    direction = np.array([2.0, -1.0, 2.0]) / 3.0
    tensor = magnitude * np.outer(direction, direction)
    return np.array(
        [
            tensor[0, 0],
            tensor[1, 1],
            tensor[2, 2],
            tensor[0, 1],
            tensor[0, 2],
            tensor[1, 2],
        ]
    )


_YLD2004_REPEATED = _active_repeated_stress(_YLD2004_COEFFICIENTS[0])
_YLD2011_REPEATED = _active_repeated_stress(_YLD2011_COEFFICIENTS[0])
_YLD2011_ENDPOINT_DEGENERATE = _YLD2011_REPEATED + np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
_RANDOM = np.random.default_rng(734).normal(0.0, 90.0, size=6)
_REQUIRED_STATES = np.vstack(
    (
        np.zeros(6),
        np.array([125.0, 125.0, 125.0, 0.0, 0.0, 0.0]),
        _YLD2004_REPEATED,
        _YLD2011_REPEATED,
        np.array([125.0, 125.0, 125.0, 0.0, 0.0, 0.0])
        + 1.0e-9 * np.array([1.0, -2.0, 1.0, 3.0, -4.0, 5.0]),
        np.array([0.0, 0.0, 0.0, 90.0, 0.0, 0.0]),
        _rotated_uniaxial(),
        -_REFERENCE_STATES[7],
        _RANDOM,
        _YLD2011_ENDPOINT_DEGENERATE,
    )
)

_THRESHOLD_TOLERANCE = 1.0e-3
_YLD2004_THRESHOLD_MAPS_F64 = tuple(
    _transformation(group).astype(np.float64) for group in _YLD2004_COEFFICIENTS
)
_YLD2004_THRESHOLD_MAPS_F32 = tuple(
    _transformation(group).astype(np.float32) for group in _YLD2004_COEFFICIENTS
)
_YLD2011_THRESHOLD_MAPS_F64 = tuple(
    _transformation(group).astype(np.float64) for group in _YLD2011_COEFFICIENTS
)
_YLD2011_THRESHOLD_MAPS_F32 = tuple(
    _transformation(group).astype(np.float32) for group in _YLD2011_COEFFICIENTS
)

_YLD2004_F64 = Yld2004Criterion(
    _YLD2004_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess"
)
_YLD2004_F32 = Yld2004Criterion(
    _YLD2004_PARAMS, ti.f32, derivative_backend="analytic_grad_numeric_hess"
)
_YLD2011_F64 = Yld2011Criterion(_YLD2011_PARAMS, ti.f64)
_YLD2011_F32 = Yld2011Criterion(_YLD2011_PARAMS, ti.f32)
_YLD2004_THRESHOLD_F64 = Yld2004Criterion(
    _YLD2004_PARAMS,
    ti.f64,
    derivative_backend="analytic_grad_numeric_hess",
    eigenvalue_gap_tolerance=_THRESHOLD_TOLERANCE,
)
_YLD2004_THRESHOLD_F32 = Yld2004Criterion(
    _YLD2004_PARAMS,
    ti.f32,
    derivative_backend="analytic_grad_numeric_hess",
    eigenvalue_gap_tolerance=_THRESHOLD_TOLERANCE,
)
_YLD2011_THRESHOLD_F64 = Yld2011Criterion(
    _YLD2011_PARAMS,
    ti.f64,
    derivative_backend="analytic_grad_numeric_hess",
    eigenvalue_gap_tolerance=_THRESHOLD_TOLERANCE,
)
_YLD2011_THRESHOLD_F32 = Yld2011Criterion(
    _YLD2011_PARAMS,
    ti.f32,
    derivative_backend="analytic_grad_numeric_hess",
    eigenvalue_gap_tolerance=_THRESHOLD_TOLERANCE,
)
_YLD2004_ZERO_TOL_F64 = Yld2004Criterion(
    _YLD2004_PARAMS,
    ti.f64,
    derivative_backend="analytic_grad_numeric_hess",
    eigenvalue_gap_tolerance=0.0,
)
_YLD2004_ZERO_TOL_F32 = Yld2004Criterion(
    _YLD2004_PARAMS,
    ti.f32,
    derivative_backend="analytic_grad_numeric_hess",
    eigenvalue_gap_tolerance=0.0,
)
_YLD2011_ZERO_TOL_F64 = Yld2011Criterion(
    _YLD2011_PARAMS,
    ti.f64,
    derivative_backend="analytic_grad_numeric_hess",
    eigenvalue_gap_tolerance=0.0,
)
_YLD2011_ZERO_TOL_F32 = Yld2011Criterion(
    _YLD2011_PARAMS,
    ti.f32,
    derivative_backend="analytic_grad_numeric_hess",
    eigenvalue_gap_tolerance=0.0,
)
# Whole-source reference criterion: its value_grad_hess always returns the
# source second-difference Hessian, giving the exact device source column that
# the per-column policy must reuse for a degenerate column.
_YLD2011_SOURCE_F64 = Yld2011Criterion(_YLD2011_PARAMS, ti.f64, derivative_backend="source_numeric")


def _reference_tensor_hessian(stress, maps, exponent, normalization, dtype):
    """Richardson-extrapolated analytic tensor Hessian (asymmetric G^-1 H_qq).

    Fourth-order accurate central difference of the independent analytical
    tensor gradient; the contract Hessian scales only rows 3-6, so it is
    intentionally not symmetrized.  Columns whose endpoints straddle a repeated
    spectrum are not resolved by this reference and must not be asserted on.
    """

    stress = np.asarray(stress, dtype=np.float64)
    scale = max(float(np.max(np.abs(stress))), 1.0)

    def columns(step):
        h = step * scale
        out = np.zeros((6, 6))
        for coordinate in range(6):
            basis = np.zeros(6)
            basis[coordinate] = h
            out[:, coordinate] = (
                _analytical_tensor_gradient(stress + basis, maps, exponent, normalization, dtype)
                - _analytical_tensor_gradient(stress - basis, maps, exponent, normalization, dtype)
            ) / (2.0 * h)
        return out

    coarse, fine = columns(1.0e-4), columns(0.5e-4)
    return (4.0 * fine - coarse) / 3.0


@ti.func
def _write_result(
    criterion: ti.template(),
    sigma,
    state,
    scalars: ti.template(),
    gradients: ti.template(),
    hessians: ti.template(),
):
    q, normal, hessian, q_p, n_p = criterion.value_grad_hess(sigma, 0.2, criterion_row(criterion))
    scalars[state, 0] = q
    scalars[state, 1] = q_p
    for row in ti.static(range(6)):
        gradients[state, 0, row] = normal[row]
        gradients[state, 1, row] = n_p[row]
        for column in ti.static(range(6)):
            hessians[state, row, column] = hessian[row, column]


@ti.kernel
def _evaluate_yld2004_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_result(_YLD2004_F64, sigma, state, scalars, gradients, hessians)


@ti.kernel
def _evaluate_yld2004_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f32, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_result(_YLD2004_F32, sigma, state, scalars, gradients, hessians)


@ti.kernel
def _evaluate_yld2011_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_result(_YLD2011_F64, sigma, state, scalars, gradients, hessians)


@ti.kernel
def _evaluate_yld2011_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f32, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_result(_YLD2011_F32, sigma, state, scalars, gradients, hessians)


@ti.kernel
def _evaluate_yld2011_source_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_result(_YLD2011_SOURCE_F64, sigma, state, scalars, gradients, hessians)


@ti.kernel
def _classify_yld2011_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, source_fallback = _YLD2011_F32._hybrid_tensor_gradient(
            sigma, criterion_row(_YLD2011_F32)
        )
        scalars[state, 0] = q
        scalars[state, 1] = ti.cast(source_fallback, ti.f32)
        for coordinate in ti.static(range(6)):
            gradients[state, coordinate] = normal[coordinate]


@ti.func
def _write_gradient_classification(
    criterion: ti.template(),
    sigma,
    state,
    scalars: ti.template(),
    gradients: ti.template(),
):
    q, normal, source_fallback = criterion._hybrid_tensor_gradient(sigma, criterion_row(criterion))
    scalars[state, 0] = q
    scalars[state, 1] = ti.cast(source_fallback, criterion.float_ti)
    for coordinate in ti.static(range(6)):
        gradients[state, coordinate] = normal[coordinate]


@ti.func
def _write_reference_gradients(
    criterion: ti.template(),
    zero_tolerance_criterion: ti.template(),
    sigma,
    state,
    flags: ti.template(),
    gradients: ti.template(),
):
    _, source_normal = criterion._source_tensor_gradient(sigma, criterion_row(criterion))
    _, analytical_normal, analytical_fallback = zero_tolerance_criterion._hybrid_tensor_gradient(
        sigma, criterion_row(zero_tolerance_criterion)
    )
    flags[state] = ti.cast(analytical_fallback, criterion.float_ti)
    for coordinate in ti.static(range(6)):
        gradients[state, 0, coordinate] = source_normal[coordinate]
        gradients[state, 1, coordinate] = analytical_normal[coordinate]


@ti.kernel
def _threshold_yld2004_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_gradient_classification(
            _YLD2004_THRESHOLD_F64,
            sigma,
            state,
            scalars,
            gradients,
        )


@ti.kernel
def _threshold_yld2004_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_gradient_classification(
            _YLD2004_THRESHOLD_F32,
            sigma,
            state,
            scalars,
            gradients,
        )


@ti.kernel
def _threshold_yld2011_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_gradient_classification(
            _YLD2011_THRESHOLD_F64,
            sigma,
            state,
            scalars,
            gradients,
        )


@ti.kernel
def _threshold_yld2011_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_gradient_classification(
            _YLD2011_THRESHOLD_F32,
            sigma,
            state,
            scalars,
            gradients,
        )


@ti.kernel
def _reference_yld2004_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    flags: ti.types.ndarray(dtype=ti.f64, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_reference_gradients(
            _YLD2004_THRESHOLD_F64,
            _YLD2004_ZERO_TOL_F64,
            sigma,
            state,
            flags,
            gradients,
        )


@ti.kernel
def _reference_yld2004_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    flags: ti.types.ndarray(dtype=ti.f32, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_reference_gradients(
            _YLD2004_THRESHOLD_F32,
            _YLD2004_ZERO_TOL_F32,
            sigma,
            state,
            flags,
            gradients,
        )


@ti.kernel
def _reference_yld2011_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    flags: ti.types.ndarray(dtype=ti.f64, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_reference_gradients(
            _YLD2011_THRESHOLD_F64,
            _YLD2011_ZERO_TOL_F64,
            sigma,
            state,
            flags,
            gradients,
        )


@ti.kernel
def _reference_yld2011_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    flags: ti.types.ndarray(dtype=ti.f32, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        _write_reference_gradients(
            _YLD2011_THRESHOLD_F32,
            _YLD2011_ZERO_TOL_F32,
            sigma,
            state,
            flags,
            gradients,
        )


def test_yld2011_f32_gradient_classifies_every_required_state_finitely():
    stresses = _REQUIRED_STATES.astype(np.float32)
    scalars = np.empty((len(stresses), 2), dtype=np.float32)
    gradients = np.empty((len(stresses), 6), dtype=np.float32)
    _classify_yld2011_f32(stresses, scalars, gradients)

    assert np.isfinite(scalars).all(), scalars
    bad_gradient = np.argwhere(~np.isfinite(gradients))
    assert not len(bad_gradient), bad_gradient
    np.testing.assert_array_equal(scalars[:2, 1], np.ones(2, dtype=np.float32))


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


def _materialize(evaluator, dtype):
    stresses = _REQUIRED_STATES.astype(dtype)
    scalars = np.empty((len(stresses), 2), dtype=dtype)
    gradients = np.empty((len(stresses), 2, 6), dtype=dtype)
    hessians = np.empty((len(stresses), 6, 6), dtype=dtype)
    evaluator(stresses, scalars, gradients, hessians)
    return scalars, gradients, hessians


def _materialize_states(evaluator, states, dtype):
    stresses = np.asarray(states, dtype=dtype)
    scalars = np.empty((len(stresses), 2), dtype=dtype)
    gradients = np.empty((len(stresses), 2, 6), dtype=dtype)
    hessians = np.empty((len(stresses), 6, 6), dtype=dtype)
    evaluator(stresses, scalars, gradients, hessians)
    return scalars, gradients, hessians


def _device_stress_step(state, maps, exponent, normalization, coordinate):
    """Mirror ``_stress_step``: the criterion's f64 dtype-relative FD step."""

    state = np.asarray(state, dtype=np.float64)
    q = _equivalent_stress(state, maps, exponent, normalization)
    scale = max(abs(q), 1.0, float(np.max(np.abs(state))))  # sigma_ref = 1.0
    return 1.0e-5 * max(scale, abs(state[coordinate])) + 1.0e-7


def _column_endpoint_degenerate(state, maps, coordinate, exponent, normalization, tol):
    """True iff a device-step endpoint of ``coordinate`` is below the gap tol."""

    step = _device_stress_step(state, maps, exponent, normalization, coordinate)
    basis = step * np.eye(6)[coordinate]
    minus = np.min(_normalized_spectral_gaps(state - basis, maps, np.float64))
    plus = np.min(_normalized_spectral_gaps(state + basis, maps, np.float64))
    return min(minus, plus) <= tol


def _find_yld2011_mixed_state(tol):
    """Return a state with a simple center but exactly one degenerate column.

    Under the criterion's tiny dtype-relative FD step a column endpoint only
    crosses a repeated spectrum when the center sits within a few micro-steps of
    that repeat, so a mixed state (which separates the per-column fallback from a
    whole-source fallback) lives in a narrow offset band next to the active
    repeated spectrum.  The scan mirrors the device step exactly, so the device
    reproduces the same per-column classification.
    """

    basis0 = np.eye(6)[0]
    for offset in np.linspace(5.5e-4, 7.5e-4, 20000):
        state = _YLD2011_REPEATED + offset * basis0
        center_gap = float(np.min(_normalized_spectral_gaps(state, _YLD2011_MAPS, np.float64)))
        if center_gap <= 10.0 * tol:
            continue
        degenerate = [
            _column_endpoint_degenerate(
                state, _YLD2011_MAPS, c, _YLD2011_EXPONENT, _YLD2011_NORMALIZATION, tol
            )
            for c in range(6)
        ]
        if sum(degenerate) == 1 and degenerate[0]:
            return np.asarray(state, dtype=np.float64), degenerate
    raise AssertionError("no Yld2011 mixed degeneracy state found in the scanned band")


@pytest.mark.parametrize(
    ("criterion_type", "params"),
    (
        (Yld2004Criterion, _YLD2004_PARAMS),
        (Yld2011Criterion, _YLD2011_PARAMS),
    ),
)
def test_gap_tolerance_is_explicit_local_and_validated(criterion_type, params):
    criterion = criterion_type(params, ti.f64, eigenvalue_gap_tolerance=1.0e-5)

    assert criterion.eigenvalue_gap_tolerance == pytest.approx(1.0e-5)
    for wrong in (-1.0, 1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="eigenvalue gap tolerance"):
            criterion_type(params, ti.f64, eigenvalue_gap_tolerance=wrong)
    with pytest.raises(TypeError, match="eigenvalue gap tolerance"):
        criterion_type(params, ti.f64, eigenvalue_gap_tolerance="1e-6")


@pytest.mark.parametrize(
    (
        "evaluator",
        "reference_evaluator",
        "maps",
        "repeated",
        "exponent",
        "normalization",
        "dtype",
        "criterion",
    ),
    (
        (
            _threshold_yld2004_f64,
            _reference_yld2004_f64,
            _YLD2004_THRESHOLD_MAPS_F64,
            _YLD2004_REPEATED,
            _YLD2004_EXPONENT,
            4.0,
            np.float64,
            _YLD2004_THRESHOLD_F64,
        ),
        (
            _threshold_yld2004_f32,
            _reference_yld2004_f32,
            _YLD2004_THRESHOLD_MAPS_F32,
            _YLD2004_REPEATED,
            _YLD2004_EXPONENT,
            4.0,
            np.float32,
            _YLD2004_THRESHOLD_F32,
        ),
        (
            _threshold_yld2011_f64,
            _reference_yld2011_f64,
            _YLD2011_THRESHOLD_MAPS_F64,
            _YLD2011_REPEATED,
            _YLD2011_EXPONENT,
            _YLD2011_NORMALIZATION,
            np.float64,
            _YLD2011_THRESHOLD_F64,
        ),
        (
            _threshold_yld2011_f32,
            _reference_yld2011_f32,
            _YLD2011_THRESHOLD_MAPS_F32,
            _YLD2011_REPEATED,
            _YLD2011_EXPONENT,
            _YLD2011_NORMALIZATION,
            np.float32,
            _YLD2011_THRESHOLD_F32,
        ),
    ),
)
def test_configured_gap_threshold_straddles_source_and_analytical_gradients(
    evaluator,
    reference_evaluator,
    maps,
    repeated,
    exponent,
    normalization,
    dtype,
    criterion,
):
    below = 10.0 * _state_at_normalized_gap(repeated, maps, dtype, 0.8 * _THRESHOLD_TOLERANCE)
    above = 10.0 * _state_at_normalized_gap(repeated, maps, dtype, 1.2 * _THRESHOLD_TOLERANCE)
    states = np.vstack((below, above)).astype(dtype)
    gaps = np.array([_normalized_spectral_gaps(state, maps, dtype) for state in states])
    minimum_gaps = np.min(gaps, axis=1)

    assert 0.0 < minimum_gaps[0] < _THRESHOLD_TOLERANCE
    assert minimum_gaps[1] > _THRESHOLD_TOLERANCE
    assert np.argmin(gaps[0]) == 0
    assert np.argmin(gaps[1]) == 0

    scalars = np.empty((2, 2), dtype=dtype)
    gradients = np.empty((2, 6), dtype=dtype)
    evaluator(states, scalars, gradients)
    np.testing.assert_array_equal(scalars[:, 1], np.array([1.0, 0.0], dtype=dtype))

    reference_flags = np.empty(2, dtype=dtype)
    reference_gradients = np.empty((2, 2, 6), dtype=dtype)
    reference_evaluator(states, reference_flags, reference_gradients)
    np.testing.assert_array_equal(reference_flags, np.zeros(2, dtype=dtype))
    # The fallback flags above are what pin the branch on each side: Yld's power sum
    # has an even integer exponent, so q is smooth through repeated spectra and the
    # source and analytical gradients agree to within the source difference's own
    # roundoff (one ulp of q over 2 h is 8e-12 in f64 and 2e-5 in f32, the same size
    # as the jump between the two formulas here).
    #
    # The reference kernels evaluate the same formulas in separately compiled bodies.
    # Under fast math, with TI_CFG_OPTIMIZATION=0 or on CUDA (L504), LLVM may round
    # them differently. Source gradient: an endpoint value of q moves by an ulp and the
    # central difference carries that ulp to the gradient as ulp(q) / (2 h); three ulps
    # per endpoint (L503). Analytical gradient: rounding the transformed 3x3 tensor
    # moves the eigenvectors by eps over the normalized eigenvalue gap; three eps of
    # |n| over that gap.
    stress_scale = max(float(np.max(np.abs(states[0]))), abs(float(scalars[0, 0])), 1.0)
    steps = np.array(
        [
            criterion.stress_relative_step * max(stress_scale, abs(float(states[0, c])))
            + criterion.stress_absolute_step
            for c in range(6)
        ]
    )
    metric = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    source_atol = 6.0 * np.spacing(dtype(scalars[0, 0])) / (2.0 * steps) * metric
    source_miss = np.abs(gradients[0].astype(np.float64) - reference_gradients[0, 0])
    assert np.all(source_miss <= source_atol), (source_miss, source_atol)
    analytical_atol = (
        3.0
        * np.finfo(dtype).eps
        * float(np.max(np.abs(reference_gradients[1, 1])))
        / minimum_gaps[1]
    )
    np.testing.assert_allclose(
        gradients[1], reference_gradients[1, 1], rtol=0.0, atol=analytical_atol
    )

    analytical_below = _analytical_tensor_gradient(below, maps, exponent, normalization, dtype)
    analytical_above = _analytical_tensor_gradient(above, maps, exponent, normalization, dtype)
    rtol = 8.0e-3 if dtype == np.float32 else 3.0e-8
    atol = 8.0e-4 if dtype == np.float32 else 3.0e-9
    np.testing.assert_allclose(reference_gradients[0, 1], analytical_below, rtol=rtol, atol=atol)
    np.testing.assert_allclose(reference_gradients[1, 1], analytical_above, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    ("evaluator", "dtype"),
    (
        (_evaluate_yld2004_f64, np.float64),
        (_evaluate_yld2004_f32, np.float32),
        (_evaluate_yld2011_f64, np.float64),
        (_evaluate_yld2011_f32, np.float32),
    ),
)
def test_required_states_are_finite_and_deterministic(evaluator, dtype):
    first = _materialize(evaluator, dtype)
    second = _materialize(evaluator, dtype)

    for first_result, second_result in zip(first, second, strict=True):
        assert np.isfinite(first_result).all()
        np.testing.assert_array_equal(first_result, second_result)
    np.testing.assert_array_equal(first[0][:2], np.zeros((2, 2), dtype=dtype))
    # Zero and hydrostatic stress give a zero flow normal up to the analytic
    # path's roundoff (~1e-12 in f64).
    zero_atol = 1.0e-6 if dtype == np.float32 else 1.0e-10
    np.testing.assert_allclose(first[1][0], np.zeros((2, 6)), atol=zero_atol)
    # Hydrostatic f32: the central-difference arms cancel only while the deviator is odd in
    # the step; CUDA fuses sigma_i - S * third into one FMA and keeps ~0.5 ulp of |sigma| in
    # both arms (L504). Budget three ulps of the stress scale through the step (L503).
    hydrostatic_atol = (
        3.0 * np.finfo(np.float32).eps / _YLD2011_F32.stress_relative_step
        if dtype == np.float32
        else zero_atol
    )
    np.testing.assert_allclose(first[1][1], np.zeros((2, 6)), atol=hydrostatic_atol)


@pytest.mark.parametrize(
    (
        "evaluator",
        "dtype",
        "state_index",
        "scalar",
        "maps",
        "exponent",
        "normalization",
    ),
    (
        (
            _evaluate_yld2004_f64,
            np.float64,
            2,
            lambda stress: _equivalent_stress(stress, _YLD2004_MAPS, _YLD2004_EXPONENT, 4.0),
            _YLD2004_MAPS,
            _YLD2004_EXPONENT,
            4.0,
        ),
        (
            _evaluate_yld2011_f64,
            np.float64,
            3,
            lambda stress: _equivalent_stress(
                stress,
                _YLD2011_MAPS,
                _YLD2011_EXPONENT,
                _YLD2011_NORMALIZATION,
            ),
            _YLD2011_MAPS,
            _YLD2011_EXPONENT,
            _YLD2011_NORMALIZATION,
        ),
    ),
)
def test_active_repeated_spectra_use_whole_source_derivatives(
    evaluator, dtype, state_index, scalar, maps, exponent, normalization
):
    scalars, gradients, hessians = _materialize(evaluator, dtype)
    # Differentiate the oracle at the device's own ``_stress_step``.
    device_steps = np.array(
        [
            _device_stress_step(
                _REQUIRED_STATES[state_index], maps, exponent, normalization, coordinate
            )
            for coordinate in range(6)
        ]
    )
    expected_gradient, expected_hessian = _source_derivatives(
        _REQUIRED_STATES[state_index], scalar, step=device_steps
    )

    assert scalars[state_index, 0] > 0.0
    np.testing.assert_allclose(
        gradients[state_index, 0], expected_gradient, rtol=3.0e-8, atol=3.0e-9
    )
    np.testing.assert_array_equal(gradients[state_index, 1], np.zeros(6))
    # The source second difference carries an O(1e-6) cancellation floor: the
    # 2*q/h**2 term amplifies last-bit eigensolver disagreement by 2/h**2. The
    # step-matched oracle is what keeps the comparison at that floor.
    np.testing.assert_allclose(hessians[state_index], expected_hessian, rtol=2.0e-6, atol=2.0e-6)


def test_yld2011_simple_state_hybrid_hessian_beats_source_finite_difference():
    """On a well-separated spectrum the analytic first difference beats source FD."""

    stress = _rotated_uniaxial(200.0)
    # Robustly simple: every map gap is far above the dtype-aware switch.
    assert np.min(_normalized_spectral_gaps(stress, _YLD2011_MAPS, np.float64)) > 1.0e-2

    _, _, hybrid = _materialize_states(_evaluate_yld2011_f64, [stress], np.float64)
    _, _, source = _materialize_states(_evaluate_yld2011_source_f64, [stress], np.float64)
    hybrid = hybrid[0]
    source = source[0]
    reference = _reference_tensor_hessian(
        stress, _YLD2011_MAPS, _YLD2011_EXPONENT, _YLD2011_NORMALIZATION, np.float64
    )
    reference_scale = float(np.max(np.abs(reference)))

    hybrid_err = float(np.max(np.abs(hybrid - reference))) / reference_scale
    source_err = float(np.max(np.abs(source - reference))) / reference_scale
    assert hybrid_err < 1.0e-7
    assert source_err > 20.0 * hybrid_err


def test_yld2011_mixed_state_per_column_fallback_stays_finite_and_local():
    """One degenerate column takes the source column; the rest stay analytical."""

    tol = _YLD2011_F64.eigenvalue_gap_tolerance
    stress, degenerate = _find_yld2011_mixed_state(tol)
    assert degenerate == [True, False, False, False, False, False]

    scalars, _, per_column = _materialize_states(_evaluate_yld2011_f64, [stress], np.float64)
    _, _, whole_source = _materialize_states(_evaluate_yld2011_source_f64, [stress], np.float64)
    per_column = per_column[0]
    whole_source = whole_source[0]

    assert np.isfinite(per_column).all()
    assert scalars[0, 0] > 0.0  # active center -> analytical (per-column) branch
    # Near the repeat the analytical and source Hessians nearly coincide, so the
    # per-column result stays close to the whole-source one ...
    scale = float(np.max(np.abs(whole_source)))
    assert np.max(np.abs(per_column - whole_source)) < 1.0e-2 * scale
    # ... yet is not identical to it: the five simple columns took the analytical
    # first difference rather than the source second difference.
    assert np.max(np.abs(per_column - whole_source)) > 0.0


# --- shipped derivative-backend defaults ------------------------------------
_BENCHMARK_PATH = _ROOT / "libs/ticonstit/tests/benchmarks/benchmark_yld_backends.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_yld_backends", _BENCHMARK_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recorded_evidence_rule_reproduces_shipped_constructor_defaults():
    benchmark = _load_benchmark_module()
    benchmark.validate_evidence(benchmark.RECORDED_EVIDENCE)
    selected = benchmark.select_defaults(benchmark.RECORDED_EVIDENCE)
    for criterion_type, model in (
        (Yld2004Criterion, "yld2004"),
        (Yld2011Criterion, "yld2011"),
    ):
        default = inspect.signature(criterion_type).parameters["derivative_backend"].default
        assert selected[model] == default
        assert selected[model] == criterion_type.derivative_backend


def test_selection_rule_ignores_one_metric_wins_and_follows_a_full_pareto_win():
    benchmark = _load_benchmark_module()
    evidence = deepcopy(benchmark.RECORDED_EVIDENCE)
    challenger_runs = [
        run
        for run in evidence["cpu_runs"]
        if run["model"] == "yld2004" and run["backend"] == "source_numeric"
    ]

    for run in challenger_runs:
        run["warm_nanoseconds_per_point"]["hessian"] = 1.0
        run["warm_throughput_points_per_second"]["hessian"] = 1.0e9
    assert benchmark.select_defaults(evidence)["yld2004"] == "analytic_grad_numeric_hess"

    incumbent = {
        run["dtype"]: run
        for run in evidence["cpu_runs"]
        if run["model"] == "yld2004" and run["backend"] == "analytic_grad_numeric_hess"
    }
    for run in challenger_runs:
        for field in ("cold_compile_seconds", "warm_nanoseconds_per_point"):
            for operation in benchmark.OPERATIONS:
                run[field][operation] = 0.8 * incumbent[run["dtype"]][field][operation]
        for operation in benchmark.OPERATIONS:
            run["warm_throughput_points_per_second"][operation] = (
                1.0e9 / run["warm_nanoseconds_per_point"][operation]
            )
    incumbent_integrated = {
        run["dtype"]: run
        for run in evidence["integrated_runs"]
        if run["model"] == "yld2004" and run["backend"] == "analytic_grad_numeric_hess"
    }
    for run in evidence["integrated_runs"]:
        if run["model"] != "yld2004" or run["backend"] != "source_numeric":
            continue
        reference = incumbent_integrated[run["dtype"]]
        for operation in benchmark.INTEGRATED_OPERATIONS:
            run["cold_compile_seconds"][operation] = (
                0.8 * reference["cold_compile_seconds"][operation]
            )
            run["warm_nanoseconds_per_point"][operation] = (
                0.8 * reference["warm_nanoseconds_per_point"][operation]
            )
            run["warm_throughput_points_per_second"][operation] = (
                1.0e9 / run["warm_nanoseconds_per_point"][operation]
            )
        run["warm_update_with_tangent_nanoseconds_per_point"] = run["warm_nanoseconds_per_point"][
            "update_with_tangent"
        ]
        run["warm_update_with_tangent_points_per_second"] = run[
            "warm_throughput_points_per_second"
        ]["update_with_tangent"]
    assert benchmark.select_defaults(evidence)["yld2004"] == "source_numeric"


def _drop_cpu_run(evidence, _benchmark):
    evidence["cpu_runs"].pop(0)


def _fail_numerical_validation(evidence, _benchmark):
    evidence["cpu_runs"][0]["numerical_validation"] = "failed"


def _desynchronise_throughput(evidence, benchmark):
    run = evidence["cpu_runs"][0]
    run["warm_throughput_points_per_second"][benchmark.OPERATIONS[0]] *= 2.0


def _fabricate_unavailable_timing(evidence, _benchmark):
    evidence["accelerator_smoke"][0].update(status="unavailable", smoke_seconds=1.0)


def _unsupported_default(evidence, _benchmark):
    evidence["selected_defaults"]["yld2004"] = "source_numeric"


@pytest.mark.parametrize(
    ("mutate", "match"),
    (
        (lambda evidence, _benchmark: evidence.update(schema_version=1), "schema version 2"),
        (_drop_cpu_run, "cover every backend"),
        (_fail_numerical_validation, "numerical validation must pass"),
        (_desynchronise_throughput, "disagree"),
        (_fabricate_unavailable_timing, "fabricated timing"),
        (_unsupported_default, "not supported by recorded evidence"),
    ),
)
def test_validate_evidence_rejects_inconsistent_records(mutate, match):
    benchmark = _load_benchmark_module()
    evidence = deepcopy(benchmark.RECORDED_EVIDENCE)
    mutate(evidence, benchmark)
    with pytest.raises(ValueError, match=match):
        benchmark.validate_evidence(evidence)


# --- relative finite-difference steps ---------------------------------------
# Source-numeric (FD) and analytic-gradient criteria on the same cards.  The
# tensor normal is degree-0 and the stress Hessian degree -1 homogeneous, so the
# MPa and SI (Pa) evaluations are related by exact powers of the scale.
_FD_CRITERIA = {
    "yld2004": (
        Yld2004Criterion(_YLD2004_PARAMS, ti.f64, derivative_backend="source_numeric"),
        Yld2004Criterion(_YLD2004_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess"),
    ),
    "yld2011": (
        Yld2011Criterion(_YLD2011_PARAMS, ti.f64, derivative_backend="source_numeric"),
        Yld2011Criterion(_YLD2011_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess"),
    ),
}
_MPA_STATE = np.array([120.0, -60.0, 25.0, 40.0, -15.0, 10.0])
_SI_SCALE = 1.0e6
_SI_STATE = _MPA_STATE * _SI_SCALE
with np.load(_ROOT / "tests/oracles/data/yld2004_goldens.npz", allow_pickle=False) as _golden:
    _MIXED_INDEX = int(np.flatnonzero(_golden["state_names"] == "mixed")[0])
    _YLD2004_MIXED_STATE = _golden["states"][_MIXED_INDEX].copy()
    _YLD2004_MIXED_HESSIAN = _golden["tensor_numerical_hessian"][_MIXED_INDEX].copy()


@ti.kernel
def _fd_gradient(
    criterion: ti.template(),
    stress: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    # Called inside a loop, as production kernels call the criterion: at kernel top level
    # Taichi offloads unserialised loops as parallel tasks. see lesson L497
    for _ in range(1):
        sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
        q, normal, _q_p = criterion.value_grad(sigma, 0.0, criterion_row(criterion))
        out[0] = q
        for i in ti.static(range(6)):
            out[1 + i] = normal[i]


@ti.kernel
def _fd_hessian_and_steps(
    criterion: ti.template(),
    stress: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    # out = [q, H (36, row-major), _stress_step (6)]
    # Called inside a loop, as production kernels call the criterion: at kernel top level
    # Taichi offloads unserialised loops as parallel tasks. see lesson L497
    for _ in range(1):
        sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
        q = criterion.value(sigma, 0.0, criterion_row(criterion))
        _q, _normal, hessian, _q_p, _n_p = criterion.value_grad_hess(
            sigma, 0.0, criterion_row(criterion)
        )
        out[0] = q
        for i in ti.static(range(6)):
            out[37 + i] = criterion._stress_step(sigma, q, i)
            for j in ti.static(range(6)):
                out[1 + 6 * i + j] = hessian[i, j]


def _fd_normal(criterion, stress):
    out = np.empty(7)
    _fd_gradient(criterion, np.asarray(stress, dtype=np.float64), out)
    return out[1:]


def _fd_hessian(criterion, stress):
    """Return ``(q, H, per-coordinate stress steps)``."""

    out = np.empty(43)
    _fd_hessian_and_steps(criterion, np.asarray(stress, dtype=np.float64), out)
    return out[0], out[1:37].reshape(6, 6), out[37:]


@pytest.mark.parametrize("name", ("yld2004", "yld2011"))
def test_source_fd_gradient_matches_analytic_at_mpa_and_si_scale(name):
    source, analytic = _FD_CRITERIA[name]
    n_mpa = _fd_normal(source, _MPA_STATE)
    n_si = _fd_normal(source, _SI_STATE)
    n_an_mpa = _fd_normal(analytic, _MPA_STATE)
    n_an_si = _fd_normal(analytic, _SI_STATE)
    assert np.isfinite(n_si).all()
    np.testing.assert_allclose(n_mpa, n_an_mpa, rtol=3.0e-8, atol=3.0e-9)
    np.testing.assert_allclose(n_si, n_an_si, rtol=1.0e-6, atol=1.0e-8)
    np.testing.assert_allclose(n_si, n_mpa, rtol=1.0e-7, atol=1.0e-8)


@pytest.mark.parametrize("name", ("yld2004", "yld2011"))
def test_source_fd_hessian_is_degree_minus_one_homogeneous(name):
    source, _ = _FD_CRITERIA[name]
    _, h_mpa, _ = _fd_hessian(source, _MPA_STATE)
    _, h_si, _ = _fd_hessian(source, _SI_STATE)
    assert np.isfinite(h_si).all()
    # 1e-4 is the second-difference roundoff floor (a = 12 amplifies it for Yld2011).
    np.testing.assert_allclose(_SI_SCALE * h_si, h_mpa, rtol=1.0e-4, atol=1.0e-9)


def test_yld2004_source_fd_hessian_matches_golden_at_mpa_scale():
    source, _ = _FD_CRITERIA["yld2004"]
    _, hessian, _ = _fd_hessian(source, _YLD2004_MIXED_STATE)
    np.testing.assert_allclose(hessian, _YLD2004_MIXED_HESSIAN, rtol=2.0e-6, atol=2.0e-7)


@pytest.mark.parametrize("name", ("yld2004", "yld2011"))
def test_device_stress_step_follows_the_relative_step_rule(name):
    source, _ = _FD_CRITERIA[name]
    for state in (_MPA_STATE, _SI_STATE):
        q, _, steps = _fd_hessian(source, state)
        scale = max(float(np.max(np.abs(state))), abs(q), source.sigma_ref)
        expected = (
            source.stress_relative_step * np.maximum(scale, np.abs(state))
            + source.stress_absolute_step
        )
        assert np.all(steps > 0.0)
        assert source.stress_relative_step * scale > source.stress_absolute_step
        np.testing.assert_allclose(steps, expected, rtol=1.0e-13, atol=0.0)
