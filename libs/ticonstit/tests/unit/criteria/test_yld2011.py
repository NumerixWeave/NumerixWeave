"""Yld2011Criterion: host contract, q against source goldens, and the analytic tensor
gradient plus numeric/analytic Hessian backends in raw tensorial Voigt order."""

import gc
import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.criterion_rows import criterion_row

from ticonstit.criteria import (
    CRITERION_DEVICE_CONTRACT,
    CRITERION_TABLE,
    Yld2011Criterion,
    Yld2011Params,
)
from ticonstit.criteria.yld_common import make_stress_transformation

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_ROOT = Path(__file__).resolve().parents[5]
_GOLDEN_PATH = _ROOT / "tests/oracles/data/yld2011_goldens.npz"
with np.load(_GOLDEN_PATH, allow_pickle=False) as _golden:
    _EXPONENT = float(_golden["parameters"][0])
    _SOURCE_COEFFICIENTS = _golden["source_coefficients"].copy()
    _COEFFICIENTS = tuple(float(value) for value in _SOURCE_COEFFICIENTS.flat)
    _STATE_NAMES = _golden["state_names"].copy()
    _STATES = _golden["states"].copy()
    _EXPECTED_Q = _golden["equivalent_stress"].copy()
    _EXPECTED_TENSOR_NUMERICAL_GRADIENT = _golden["tensor_numerical_gradient"].copy()
    _EXPECTED_TENSOR_NUMERICAL_HESSIAN = _golden["tensor_numerical_hessian"].copy()
    _EXPECTED_COORDINATE_ANALYTICAL_GRADIENT = _golden["coordinate_analytical_gradient"].copy()
    _EXPECTED_TENSOR_ANALYTICAL_GRADIENT = _golden["tensor_analytical_gradient"].copy()
    _EXPECTED_TENSOR_ANALYTICAL_HESSIAN = _golden["tensor_analytical_hessian"].copy()
    _NONDEGENERATE_INDICES = _golden["nondegenerate_indices"].copy()

_PARAMS = Yld2011Params(_EXPONENT, _COEFFICIENTS)
_YLD_F64 = Yld2011Criterion(_PARAMS, ti.f64)
_YLD_F32 = Yld2011Criterion(_PARAMS, ti.f32)
_YLD_SOURCE_F64 = Yld2011Criterion(_PARAMS, ti.f64, derivative_backend="source_numeric")
_YLD_SOURCE_F32 = Yld2011Criterion(_PARAMS, ti.f32, derivative_backend="source_numeric")
_YLD_HYBRID_F64 = Yld2011Criterion(_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess")
_YLD_HYBRID_F32 = Yld2011Criterion(_PARAMS, ti.f32, derivative_backend="analytic_grad_numeric_hess")
_G_INVERSE = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
_G = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_NONFINITE_STATES = np.repeat(_STATES[[7]], 18, axis=0)
for _kind, _bad_value in enumerate((np.nan, np.inf, -np.inf)):
    for _slot in range(6):
        _NONFINITE_STATES[6 * _kind + _slot, _slot] = _bad_value
_FIRST_SOURCE_COEFFICIENTS = _SOURCE_COEFFICIENTS[0]
_C12, _C13, _C21, _C23 = _FIRST_SOURCE_COEFFICIENTS[:4]
_REPEATED_STRESS_X = _C13 - _C12 - _C23
_REPEATED_STRESS_Y = -(_C13 - _C23 + _C21)
_REPEATED_STRESS = 100.0 * np.array(
    [
        _REPEATED_STRESS_X,
        _REPEATED_STRESS_Y,
        -_REPEATED_STRESS_X - _REPEATED_STRESS_Y,
        0.0,
        0.0,
        0.0,
    ]
)


def _independent_transformation(coefficients):
    c12, c13, c21, c23, c31, c32, c44, c55, c66 = coefficients
    return np.array(
        [
            [0.0, -c12, -c13, 0.0, 0.0, 0.0],
            [-c21, 0.0, -c23, 0.0, 0.0, 0.0],
            [-c31, -c32, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c55, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c66],
        ]
    )


def _independent_matrix(raw_tensor):
    xx, yy, zz, xy, xz, yz = raw_tensor
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _independent_equivalent_stress(
    stress,
    coefficients=_SOURCE_COEFFICIENTS,
    *,
    normalization=None,
    project_deviator=True,
):
    stress = np.asarray(stress, dtype=np.float64).copy()
    if project_deviator:
        stress[:3] -= np.mean(stress[:3])
    eigenvalues = tuple(
        np.linalg.eigvalsh(_independent_matrix(_independent_transformation(group) @ stress))
        for group in coefficients
    )
    first, second, third = eigenvalues
    total = np.sum(np.abs(first[:, None] + second[None, :]) ** _EXPONENT)
    total += np.sum(np.abs(third) ** _EXPONENT)
    if normalization is None:
        normalization = (
            (4.0 / 3.0) ** _EXPONENT
            + 5.0 * (2.0 / 3.0) ** _EXPONENT
            + 6.0 * (1.0 / 3.0) ** _EXPONENT
        )
    return float((total / normalization) ** (1.0 / _EXPONENT))


def _independent_spectral_jacobian(stress, coefficients):
    deviator = np.eye(6)
    deviator[:3, :3] -= 1.0 / 3.0
    mapping = _independent_transformation(coefficients) @ deviator
    transformed = mapping @ stress
    eigenvalues, eigenvectors = np.linalg.eigh(_independent_matrix(transformed))
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    assert np.min(np.diff(eigenvalues)) > 64.0 * np.finfo(np.float64).eps * scale
    derivative_tensors = [_independent_matrix(mapping[:, coordinate]) for coordinate in range(6)]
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


def _independent_analytical_tensor_gradient(stress):
    first, first_jacobian = _independent_spectral_jacobian(stress, _SOURCE_COEFFICIENTS[0])
    second, second_jacobian = _independent_spectral_jacobian(stress, _SOURCE_COEFFICIENTS[1])
    third, third_jacobian = _independent_spectral_jacobian(stress, _SOURCE_COEFFICIENTS[2])
    pair = first[:, None] + second[None, :]
    power_sum = np.sum(np.abs(pair) ** _EXPONENT) + np.sum(np.abs(third) ** _EXPONENT)
    coordinate_gradient = np.sum(
        (np.abs(pair) ** (_EXPONENT - 2.0) * pair)[:, :, None]
        * (first_jacobian[:, None, :] + second_jacobian[None, :, :]),
        axis=(0, 1),
    )
    coordinate_gradient += np.sum(
        (np.abs(third) ** (_EXPONENT - 2.0) * third)[:, None] * third_jacobian,
        axis=0,
    )
    q = _independent_equivalent_stress(stress)
    return _G_INVERSE @ (q * coordinate_gradient / power_sum)


def _device_stress_steps(stress):
    """Per-coordinate relative FD steps matching the device ``_stress_step``.

    Mirrors ``h_j = rel * max(scale, |sigma_j|) + abs`` with
    ``scale = max(||sigma||_inf, |q|, sigma_ref)``.
    """
    stress = np.asarray(stress, dtype=np.float64)
    q = _independent_equivalent_stress(stress)
    scale = max(float(np.max(np.abs(stress))), abs(q), _YLD_SOURCE_F64.sigma_ref)
    rel = _YLD_SOURCE_F64.stress_relative_step
    abs_ = _YLD_SOURCE_F64.stress_absolute_step
    return rel * np.maximum(scale, np.abs(stress)) + abs_


def _independent_central_tensor_gradient(stress, step=1.0e-4, steps=None):
    stress = np.asarray(stress, dtype=np.float64)
    if steps is None:
        steps = np.full(6, step)
    coordinate_gradient = np.array(
        [
            (
                _independent_equivalent_stress(stress + steps[i] * basis)
                - _independent_equivalent_stress(stress - steps[i] * basis)
            )
            / (2.0 * steps[i])
            for i, basis in enumerate(np.eye(6))
        ]
    )
    return _G_INVERSE @ coordinate_gradient


def _independent_analytical_gradient_hessian(stress, steps=None):
    stress = np.asarray(stress, dtype=np.float64)
    if steps is None:
        steps = _device_stress_steps(stress)
    return np.column_stack(
        [
            (
                _independent_analytical_tensor_gradient(stress + steps[i] * basis)
                - _independent_analytical_tensor_gradient(stress - steps[i] * basis)
            )
            / (2.0 * steps[i])
            for i, basis in enumerate(np.eye(6))
        ]
    )


@ti.kernel
def _values_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    values: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        values[state] = _YLD_F64.value(sigma, 0.37, criterion_row(_YLD_F64))


@ti.kernel
def _values_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    values: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        values[state] = _YLD_F32.value(sigma, 0.37, criterion_row(_YLD_F32))


@ti.kernel
def _gradients_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _YLD_F64.value_grad(sigma, 0.37, criterion_row(_YLD_F64))
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for coordinate in ti.static(range(6)):
            gradients[state, coordinate] = normal[coordinate]


@ti.kernel
def _gradients_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _YLD_F32.value_grad(sigma, 0.37, criterion_row(_YLD_F32))
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for coordinate in ti.static(range(6)):
            gradients[state, coordinate] = normal[coordinate]


@ti.kernel
def _compatibility_hessians_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, hessian, q_p, n_p = _YLD_F64.value_grad_hess(
            sigma, 0.37, criterion_row(_YLD_F64)
        )
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for row in ti.static(range(6)):
            gradients[state, 0, row] = normal[row]
            gradients[state, 1, row] = n_p[row]
            for column in ti.static(range(6)):
                hessians[state, row, column] = hessian[row, column]


@ti.kernel
def _source_hessians_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, hessian, q_p, n_p = _YLD_SOURCE_F64.value_grad_hess(
            sigma, 0.37, criterion_row(_YLD_SOURCE_F64)
        )
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for row in ti.static(range(6)):
            gradients[state, 0, row] = normal[row]
            gradients[state, 1, row] = n_p[row]
            for column in ti.static(range(6)):
                hessians[state, row, column] = hessian[row, column]


@ti.kernel
def _source_hessians_f32(
    stress: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    # Called inside a loop, as production kernels call the criterion: at kernel top level
    # Taichi offloads unserialised loops as parallel tasks. see lesson L497
    for _ in range(1):
        sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
        q, normal, tangent, q_p, n_p = _YLD_SOURCE_F32.value_grad_hess(
            sigma, 0.37, criterion_row(_YLD_SOURCE_F32)
        )
        scalars[0] = q
        scalars[1] = q_p
        for row in ti.static(range(6)):
            gradients[0, row] = normal[row]
            gradients[1, row] = n_p[row]
            for column in ti.static(range(6)):
                hessian[row, column] = tangent[row, column]


@ti.kernel
def _hybrid_hessians_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, hessian, q_p, n_p = _YLD_HYBRID_F64.value_grad_hess(
            sigma, 0.37, criterion_row(_YLD_HYBRID_F64)
        )
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for row in ti.static(range(6)):
            gradients[state, 0, row] = normal[row]
            gradients[state, 1, row] = n_p[row]
            for column in ti.static(range(6)):
                hessians[state, row, column] = hessian[row, column]


@ti.kernel
def _hybrid_hessians_f32(
    stress: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=1),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
    hessian: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    # Called inside a loop, as production kernels call the criterion: at kernel top level
    # Taichi offloads unserialised loops as parallel tasks. see lesson L497
    for _ in range(1):
        sigma = ti.Vector([stress[i] for i in ti.static(range(6))])
        q, normal, tangent, q_p, n_p = _YLD_HYBRID_F32.value_grad_hess(
            sigma, 0.37, criterion_row(_YLD_HYBRID_F32)
        )
        scalars[0] = q
        scalars[1] = q_p
        for row in ti.static(range(6)):
            gradients[0, row] = normal[row]
            gradients[1, row] = n_p[row]
            for column in ti.static(range(6)):
                hessian[row, column] = tangent[row, column]


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


def test_host_contract_parameters_backends_and_rejections():
    mutable_coefficients = list(_COEFFICIENTS)
    params = Yld2011Params(np.float64(_EXPONENT), mutable_coefficients)
    criterion = Yld2011Criterion(params, ti.f64)
    mutable_coefficients[0] = 12345.0

    assert params.exponent == _EXPONENT
    assert params.coefficients == _COEFFICIENTS
    assert isinstance(params.coefficients, tuple)
    assert criterion.name == "yld2011_27p"
    assert criterion.device_contract is CRITERION_DEVICE_CONTRACT
    assert criterion.float_ti == ti.f64
    assert criterion.derivative_backend == "source_analytic"
    assert _YLD_SOURCE_F64.derivative_backend == "source_numeric"
    assert _YLD_HYBRID_F64.derivative_backend == "analytic_grad_numeric_hess"
    with pytest.raises(ValueError, match="Unsupported Yld2011 derivative backend"):
        Yld2011Criterion(_PARAMS, ti.f64, derivative_backend="wrong_backend")
    assert CRITERION_TABLE[criterion.name].implementation is None
    criterion.validate_params({})
    with pytest.raises(ValueError, match="unknown keys"):
        criterion.validate_params({"source_step_mpa": 0.01})
    row_type = criterion.make_param_type(ti.f32)
    assert (row_type.n, row_type.dtype) == (28, ti.f32)
    assert criterion.param_row == (criterion.params.exponent, *criterion.params.coefficients)
    assert criterion.encode_palette_row(criterion.param_row) == list(criterion.param_row)
    with pytest.raises(FrozenInstanceError):
        params.exponent = 8.0
    with pytest.raises(TypeError, match="Yld2011Params"):
        Yld2011Criterion({"exponent": _EXPONENT, "coefficients": _COEFFICIENTS})
    with pytest.raises(TypeError, match="ti.f32 or ti.f64"):  # noqa: RUF043 (deliberate regex)
        Yld2011Criterion(params, ti.i32)
    with pytest.raises(ValueError, match="remain finite"):
        Yld2011Criterion(Yld2011Params(1.0e100, _COEFFICIENTS), ti.f32)
    huge_coefficient = (*_COEFFICIENTS[:-1], 1.0e100)
    with pytest.raises(ValueError, match="remain finite"):
        Yld2011Criterion(Yld2011Params(_EXPONENT, huge_coefficient), ti.f32)


def test_source_numeric_f64_matches_read_only_gradient_and_hessian_goldens():
    scalars = np.empty((len(_STATES), 2), dtype=np.float64)
    gradients = np.empty((len(_STATES), 2, 6), dtype=np.float64)
    hessians = np.empty((len(_STATES), 6, 6), dtype=np.float64)
    _source_hessians_f64(_STATES, scalars, gradients, hessians)

    np.testing.assert_allclose(scalars[:, 0], _EXPECTED_Q, rtol=3.0e-13, atol=3.0e-12)
    np.testing.assert_array_equal(scalars[:, 1], np.zeros(len(_STATES)))
    np.testing.assert_allclose(
        gradients[:, 0], _EXPECTED_TENSOR_NUMERICAL_GRADIENT, rtol=3.0e-8, atol=3.0e-9
    )
    np.testing.assert_array_equal(gradients[:, 1], np.zeros((len(_STATES), 6)))
    np.testing.assert_allclose(
        hessians, _EXPECTED_TENSOR_NUMERICAL_HESSIAN, rtol=2.0e-6, atol=2.0e-7
    )
    source_coordinate_hessians = np.einsum("ij,njk->nik", _G, hessians)
    np.testing.assert_allclose(
        source_coordinate_hessians,
        source_coordinate_hessians.transpose(0, 2, 1),
        rtol=0.0,
        atol=3.0e-12,
    )


def test_source_numeric_f32_is_finite_and_dtype_accurate():
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    scalars32 = np.empty(2, dtype=np.float32)
    gradients32 = np.empty((2, 6), dtype=np.float32)
    hessian32 = np.empty((6, 6), dtype=np.float32)
    _source_hessians_f32(_STATES[mixed].astype(np.float32), scalars32, gradients32, hessian32)
    assert np.isfinite(scalars32).all()
    assert np.isfinite(gradients32).all()
    assert np.isfinite(hessian32).all()
    assert scalars32[0] == pytest.approx(_EXPECTED_Q[mixed], rel=7.0e-5)
    assert scalars32[1] == 0.0
    np.testing.assert_allclose(
        gradients32[0],
        _EXPECTED_TENSOR_NUMERICAL_GRADIENT[mixed],
        rtol=3.0e-3,
        atol=3.0e-4,
    )
    np.testing.assert_array_equal(gradients32[1], np.zeros(6, dtype=np.float32))
    np.testing.assert_allclose(
        hessian32, _EXPECTED_TENSOR_NUMERICAL_HESSIAN[mixed], rtol=8.0e-2, atol=2.0e-3
    )


def test_analytical_gradient_numeric_hessian_matches_independent_f64_paths():
    stresses = _STATES[_NONDEGENERATE_INDICES]
    scalars = np.empty((len(stresses), 2), dtype=np.float64)
    gradients = np.empty((len(stresses), 2, 6), dtype=np.float64)
    hessians = np.empty((len(stresses), 6, 6), dtype=np.float64)
    _hybrid_hessians_f64(stresses, scalars, gradients, hessians)

    independent = np.array(
        [_independent_analytical_gradient_hessian(stress) for stress in stresses]
    )
    np.testing.assert_allclose(
        scalars[:, 0], _EXPECTED_Q[_NONDEGENERATE_INDICES], rtol=3.0e-13, atol=3.0e-12
    )
    np.testing.assert_array_equal(scalars[:, 1], np.zeros(len(stresses)))
    np.testing.assert_allclose(
        gradients[:, 0],
        _EXPECTED_TENSOR_ANALYTICAL_GRADIENT,
        rtol=3.0e-10,
        atol=3.0e-11,
    )
    np.testing.assert_array_equal(gradients[:, 1], np.zeros((len(stresses), 6)))
    np.testing.assert_allclose(hessians, independent, rtol=3.0e-10, atol=3.0e-11)
    np.testing.assert_allclose(
        hessians, _EXPECTED_TENSOR_ANALYTICAL_HESSIAN, rtol=2.0e-6, atol=2.0e-7
    )
    coordinate_hessians = np.einsum("ij,njk->nik", _G, hessians)
    np.testing.assert_allclose(
        coordinate_hessians,
        coordinate_hessians.transpose(0, 2, 1),
        rtol=0.0,
        atol=4.0e-10,
    )


def test_analytical_gradient_numeric_hessian_is_finite_and_accurate_in_f32():
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    mixed_golden = int(np.flatnonzero(mixed == _NONDEGENERATE_INDICES)[0])
    scalars32 = np.empty(2, dtype=np.float32)
    gradients32 = np.empty((2, 6), dtype=np.float32)
    hessian32 = np.empty((6, 6), dtype=np.float32)
    _hybrid_hessians_f32(_STATES[mixed].astype(np.float32), scalars32, gradients32, hessian32)
    assert np.isfinite(scalars32).all()
    assert np.isfinite(gradients32).all()
    assert np.isfinite(hessian32).all()
    assert scalars32[0] == pytest.approx(_EXPECTED_Q[mixed], rel=7.0e-5)
    np.testing.assert_allclose(
        gradients32[0],
        _EXPECTED_TENSOR_ANALYTICAL_GRADIENT[mixed_golden],
        rtol=6.0e-4,
        atol=6.0e-5,
    )
    np.testing.assert_array_equal(gradients32[1], np.zeros(6, dtype=np.float32))
    np.testing.assert_allclose(
        hessian32,
        _EXPECTED_TENSOR_ANALYTICAL_HESSIAN[mixed_golden],
        rtol=3.0e-2,
        atol=4.0e-4,
    )


def test_source_analytic_compatibility_hessian_materializes_and_fails_loud():
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    mixed_golden = int(np.flatnonzero(mixed == _NONDEGENERATE_INDICES)[0])
    probes = np.vstack((_STATES[mixed], _NONFINITE_STATES[0]))
    scalars = np.empty((2, 2), dtype=np.float64)
    gradients = np.empty((2, 2, 6), dtype=np.float64)
    hessians = np.empty((2, 6, 6), dtype=np.float64)
    _compatibility_hessians_f64(probes, scalars, gradients, hessians)

    assert scalars[0, 0] == pytest.approx(_EXPECTED_Q[mixed], rel=3.0e-13)
    assert scalars[0, 1] == 0.0
    np.testing.assert_allclose(
        gradients[0, 0],
        _EXPECTED_TENSOR_ANALYTICAL_GRADIENT[mixed_golden],
        rtol=3.0e-10,
        atol=3.0e-11,
    )
    np.testing.assert_array_equal(gradients[0, 1], np.zeros(6))
    np.testing.assert_allclose(
        hessians[0],
        _EXPECTED_TENSOR_ANALYTICAL_HESSIAN[mixed_golden],
        rtol=2.0e-6,
        atol=2.0e-7,
    )

    assert np.isnan(scalars[1]).all()
    assert np.isnan(gradients[1]).all()
    assert np.isnan(hessians[1]).all()


def test_hessian_backends_fail_loud_at_explicit_unsupported_boundaries():
    hydrostatic = int(np.flatnonzero(_STATE_NAMES == "hydrostatic")[0])
    degenerate = np.vstack((np.zeros(6), _STATES[hydrostatic], _REPEATED_STRESS))
    scalars = np.empty((len(degenerate), 2), dtype=np.float64)
    gradients = np.empty((len(degenerate), 2, 6), dtype=np.float64)
    hessians = np.empty((len(degenerate), 6, 6), dtype=np.float64)
    _hybrid_hessians_f64(degenerate, scalars, gradients, hessians)

    assert np.isfinite(scalars).all()
    np.testing.assert_array_equal(scalars[:2], np.zeros((2, 2)))
    assert scalars[2, 0] > 0.0
    assert scalars[2, 1] == 0.0
    assert np.isfinite(gradients).all()
    # Zero-stress and hydrostatic gradients are zero to FD roundoff (~1e-11): the
    # +/- perturbations of the source fallback carry different prescale ties.
    np.testing.assert_allclose(gradients[:2, 0], np.zeros((2, 6)), atol=1.0e-9)
    np.testing.assert_allclose(
        gradients[2, 0],
        _independent_central_tensor_gradient(
            _REPEATED_STRESS, steps=_device_stress_steps(_REPEATED_STRESS)
        ),
        rtol=3.0e-8,
        atol=3.0e-9,
    )
    np.testing.assert_array_equal(gradients[:, 1], np.zeros((3, 6)))
    assert np.isfinite(hessians).all()

    nonfinite = _NONFINITE_STATES[[0, 10, 17]]
    for evaluator in (_source_hessians_f64, _hybrid_hessians_f64):
        evaluator(nonfinite, scalars, gradients, hessians)
        assert np.isnan(scalars).all()
        assert np.isnan(gradients).all()
        assert np.isnan(hessians).all()


@pytest.mark.parametrize("exponent", [True, "12", np.nan, np.inf, -np.inf, -2.0, 0.0, 1.0])
def test_invalid_exponents_fail_on_host(exponent):
    with pytest.raises((TypeError, ValueError)):
        Yld2011Params(exponent, _COEFFICIENTS)


def test_f32_rejects_exponent_that_narrows_to_one():
    exponent = 1.00000001
    params = Yld2011Params(exponent, _COEFFICIENTS)

    assert params.exponent > 1.0
    assert np.float32(params.exponent) == np.float32(1.0)
    with pytest.raises(ValueError, match="remain strictly greater than 1"):
        Yld2011Criterion(params, ti.f32)

    # The same host value remains admissible when the selected dtype preserves
    # its strict greater-than-one margin.
    Yld2011Criterion(params, ti.f64)

    next_f32_above_one = np.nextafter(np.float32(1.0), np.float32(2.0))
    adjacent_params = Yld2011Params(float(next_f32_above_one), _COEFFICIENTS)
    assert np.float32(adjacent_params.exponent) == next_f32_above_one
    Yld2011Criterion(adjacent_params, ti.f32)


@pytest.mark.parametrize(
    "coefficients",
    [
        _COEFFICIENTS[:-1],
        (*_COEFFICIENTS, 1.0),
        (*_COEFFICIENTS[:-1], True),
        (*_COEFFICIENTS[:-1], np.nan),
        (*_COEFFICIENTS[:-1], np.inf),
        "not-coefficients",
    ],
)
def test_invalid_coefficient_payloads_fail_on_host(coefficients):
    with pytest.raises((TypeError, ValueError)):
        Yld2011Params(_EXPONENT, coefficients)


def test_scalar_matches_all_read_only_goldens_in_both_device_dtypes():
    values64 = np.empty(len(_STATES), dtype=np.float64)
    values32 = np.empty(len(_STATES), dtype=np.float32)
    _values_f64(_STATES, values64)
    _values_f32(_STATES.astype(np.float32), values32)

    np.testing.assert_allclose(values64, _EXPECTED_Q, rtol=3.0e-13, atol=3.0e-12)
    np.testing.assert_allclose(values32, _EXPECTED_Q, rtol=7.0e-5, atol=7.0e-5)
    hydrostatic = int(np.flatnonzero(_STATE_NAMES == "hydrostatic")[0])
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    shifted = int(np.flatnonzero(_STATE_NAMES == "hydro_shifted")[0])
    assert values64[hydrostatic] == 0.0
    assert values32[hydrostatic] == 0.0
    assert values64[shifted] == pytest.approx(values64[mixed], rel=3.0e-13)

    probes = np.vstack((-_STATES, 2.0 * _STATES, np.zeros((1, 6))))
    probe_values = np.empty(len(probes), dtype=np.float64)
    _values_f64(probes, probe_values)
    np.testing.assert_allclose(probe_values[: len(_STATES)], values64, rtol=3.0e-13, atol=3.0e-12)
    np.testing.assert_allclose(
        probe_values[len(_STATES) : -1],
        2.0 * values64,
        rtol=3.0e-13,
        atol=6.0e-12,
    )
    assert probe_values[-1] == 0.0


def test_analytical_tensor_gradient_matches_source_goldens_and_independent_paths():
    stresses = _STATES[_NONDEGENERATE_INDICES]
    scalars64 = np.empty((len(stresses), 2), dtype=np.float64)
    gradients64 = np.empty((len(stresses), 6), dtype=np.float64)
    scalars32 = np.empty((len(stresses), 2), dtype=np.float32)
    gradients32 = np.empty((len(stresses), 6), dtype=np.float32)
    _gradients_f64(stresses, scalars64, gradients64)
    _gradients_f32(stresses.astype(np.float32), scalars32, gradients32)

    np.testing.assert_allclose(
        scalars64[:, 0],
        _EXPECTED_Q[_NONDEGENERATE_INDICES],
        rtol=3.0e-13,
        atol=3.0e-12,
    )
    np.testing.assert_array_equal(scalars64[:, 1], np.zeros(len(stresses)))
    np.testing.assert_allclose(
        gradients64,
        _EXPECTED_TENSOR_ANALYTICAL_GRADIENT,
        rtol=3.0e-10,
        atol=3.0e-11,
    )
    independent = np.array([_independent_analytical_tensor_gradient(stress) for stress in stresses])
    central = np.array([_independent_central_tensor_gradient(stress) for stress in stresses])
    np.testing.assert_allclose(gradients64, independent, rtol=3.0e-10, atol=3.0e-11)
    np.testing.assert_allclose(gradients64, central, rtol=3.0e-7, atol=3.0e-8)
    np.testing.assert_allclose(
        gradients64,
        _EXPECTED_TENSOR_NUMERICAL_GRADIENT[_NONDEGENERATE_INDICES],
        rtol=3.0e-8,
        atol=3.0e-9,
    )

    np.testing.assert_allclose(
        scalars32[:, 0],
        _EXPECTED_Q[_NONDEGENERATE_INDICES],
        rtol=7.0e-5,
        atol=7.0e-5,
    )
    np.testing.assert_array_equal(scalars32[:, 1], np.zeros(len(stresses)))
    np.testing.assert_allclose(
        gradients32,
        _EXPECTED_TENSOR_ANALYTICAL_GRADIENT,
        rtol=5.0e-4,
        atol=5.0e-5,
    )


def test_pure_shear_gradients_apply_inverse_voigt_factor_once():
    pure_names = ("pure_xy", "pure_xz", "pure_yz")
    state_indices = np.array([int(np.flatnonzero(name == _STATE_NAMES)[0]) for name in pure_names])
    golden_rows = np.array(
        [int(np.flatnonzero(index == _NONDEGENERATE_INDICES)[0]) for index in state_indices]
    )
    scalars = np.empty((3, 2), dtype=np.float64)
    gradients = np.empty((3, 6), dtype=np.float64)
    _gradients_f64(_STATES[state_indices], scalars, gradients)

    for row, shear_coordinate in enumerate(range(3, 6)):
        coordinate = _EXPECTED_COORDINATE_ANALYTICAL_GRADIENT[golden_rows[row], shear_coordinate]
        tensor = gradients[row, shear_coordinate]
        assert tensor == pytest.approx(0.5 * coordinate, rel=3.0e-13)
        assert abs(tensor - coordinate) > 0.5
        off_axis = np.delete(gradients[row], shear_coordinate)
        np.testing.assert_allclose(off_axis, np.zeros(5), atol=3.0e-15)


def test_analytical_gradient_invariance_and_unsupported_degeneracy_are_explicit():
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    shifted = int(np.flatnonzero(_STATE_NAMES == "hydro_shifted")[0])
    probes = np.vstack(
        (
            _STATES[mixed],
            _STATES[shifted],
            -_STATES[mixed],
            2.0 * _STATES[mixed],
            np.zeros(6),
            _STATES[int(np.flatnonzero(_STATE_NAMES == "hydrostatic")[0])],
        )
    )
    scalars = np.empty((len(probes), 2), dtype=np.float64)
    gradients = np.empty((len(probes), 6), dtype=np.float64)
    _gradients_f64(probes, scalars, gradients)

    assert scalars[0, 0] == pytest.approx(_EXPECTED_Q[mixed], rel=3.0e-13)
    assert scalars[1, 0] == pytest.approx(scalars[0, 0], rel=3.0e-13)
    assert scalars[2, 0] == pytest.approx(scalars[0, 0], rel=3.0e-13)
    assert scalars[3, 0] == pytest.approx(2.0 * scalars[0, 0], rel=3.0e-13)
    np.testing.assert_allclose(gradients[1], gradients[0], rtol=3.0e-12, atol=3.0e-13)
    np.testing.assert_allclose(gradients[2], -gradients[0], rtol=3.0e-12, atol=3.0e-13)
    np.testing.assert_allclose(gradients[3], gradients[0], rtol=3.0e-12, atol=3.0e-13)
    assert abs(np.sum(gradients[0, :3])) < 3.0e-13
    np.testing.assert_array_equal(scalars[4:, 0], np.zeros(2))
    np.testing.assert_array_equal(scalars[:, 1], np.zeros(len(probes)))
    # Zero-stress and hydrostatic gradients are zero to FD roundoff (~1e-11).
    np.testing.assert_allclose(gradients[4:], np.zeros((2, 6)), atol=1.0e-9)


def test_nonfinite_stress_poisons_value_and_gradient_in_both_dtypes():
    values64 = np.empty(len(_NONFINITE_STATES), dtype=np.float64)
    values32 = np.empty(len(_NONFINITE_STATES), dtype=np.float32)
    _values_f64(_NONFINITE_STATES, values64)
    _values_f32(_NONFINITE_STATES.astype(np.float32), values32)
    assert np.isnan(values64).all()
    assert np.isnan(values32).all()

    scalars64 = np.empty((len(_NONFINITE_STATES), 2), dtype=np.float64)
    gradients64 = np.empty((len(_NONFINITE_STATES), 6), dtype=np.float64)
    scalars32 = np.empty((len(_NONFINITE_STATES), 2), dtype=np.float32)
    gradients32 = np.empty((len(_NONFINITE_STATES), 6), dtype=np.float32)
    _gradients_f64(_NONFINITE_STATES, scalars64, gradients64)
    _gradients_f32(_NONFINITE_STATES.astype(np.float32), scalars32, gradients32)
    assert np.isnan(scalars64).all()
    assert np.isnan(gradients64).all()
    assert np.isnan(scalars32).all()
    assert np.isnan(gradients32).all()


def test_device_transformations_and_engineering_shear_discriminate_q():
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    stress = _STATES[mixed]
    probes = np.vstack((stress, stress[[0, 1, 2, 3, 5, 4]], stress * _G.diagonal()))
    values = np.empty(3, dtype=np.float64)
    _values_f64(probes, values)
    assert values[0] == pytest.approx(_EXPECTED_Q[mixed], rel=3.0e-13)
    assert abs(values[1] - values[0]) > 1.0
    assert abs(values[2] - values[0]) > 1.0

    # The device builds each transformation from its group of nine in the parameter row.
    row = _YLD_F64.param_row
    for index in range(3):
        actual = make_stress_transformation(row[1 + 9 * index : 10 + 9 * index])
        np.testing.assert_array_equal(
            actual, _independent_transformation(_SOURCE_COEFFICIENTS[index])
        )
