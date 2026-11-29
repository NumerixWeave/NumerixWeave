"""Yld2004Criterion: host contract, q against source goldens, and the analytic-gradient /
numeric-Hessian derivatives in raw tensorial Voigt order."""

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
    Yld2004Criterion,
    Yld2004Params,
    validate_criterion_type,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_ROOT = Path(__file__).resolve().parents[5]
_GOLDEN_PATH = _ROOT / "tests/oracles/data/yld2004_goldens.npz"
with np.load(_GOLDEN_PATH, allow_pickle=False) as _golden:
    _EXPONENT = float(_golden["parameters"][0])
    _COEFFICIENTS = tuple(float(value) for value in _golden["source_coefficients"].flat)
    _STATE_NAMES = _golden["state_names"].copy()
    _STATES = _golden["states"].copy()
    _EXPECTED_Q = _golden["equivalent_stress"].copy()
    _EXPECTED_TENSOR_GRADIENT = _golden["tensor_numerical_gradient"].copy()
    _EXPECTED_TENSOR_HESSIAN = _golden["tensor_numerical_hessian"].copy()

_PARAMS = Yld2004Params(_EXPONENT, _COEFFICIENTS)
_YLD_F64 = Yld2004Criterion(_PARAMS, ti.f64)
_YLD_F32 = Yld2004Criterion(_PARAMS, ti.f32)
_YLD_HYBRID_F64 = Yld2004Criterion(_PARAMS, ti.f64, derivative_backend="analytic_grad_numeric_hess")
_YLD_HYBRID_F32 = Yld2004Criterion(_PARAMS, ti.f32, derivative_backend="analytic_grad_numeric_hess")
_WRONG_COEFFICIENTS = list(_COEFFICIENTS)
_WRONG_COEFFICIENTS[7], _WRONG_COEFFICIENTS[8] = (
    _WRONG_COEFFICIENTS[8],
    _WRONG_COEFFICIENTS[7],
)
_WRONG_SHEAR_F64 = Yld2004Criterion(Yld2004Params(_EXPONENT, tuple(_WRONG_COEFFICIENTS)), ti.f64)
_NONFINITE_STATES = np.repeat(_STATES[[7]], 18, axis=0)
for _kind, _bad_value in enumerate((np.nan, np.inf, -np.inf)):
    for _slot in range(6):
        _NONFINITE_STATES[6 * _kind + _slot, _slot] = _bad_value
_NONFINITE_DERIVATIVE_STATES = _NONFINITE_STATES[[0, 10, 17]].copy()
_INACTIVE_STATES = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [125.0, 125.0, 125.0, 0.0, 0.0, 0.0]])
_NONDEGENERATE_NAMES = (
    "uniaxial_x",
    "pure_xy",
    "pure_xz",
    "pure_yz",
    "mixed",
    "hydro_shifted",
    "random",
    "near_repeated",
)
_NONDEGENERATE_INDICES = np.array(
    [int(np.flatnonzero(name == _STATE_NAMES)[0]) for name in _NONDEGENERATE_NAMES]
)
_DEGENERATE_STATE = np.array([51.81330558001644, -200.0, 148.18669441998358, 0.0, 0.0, 0.0])
_ENDPOINT_DEGENERATE_STATE = _DEGENERATE_STATE + np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
_G_INVERSE = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])


def _independent_transformation(coefficients):
    c12, c13, c21, c23, c31, c32, c44, c55, c66 = coefficients
    source_map = np.array(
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
    return source_map @ deviator


_FIRST_MAP = _independent_transformation(_COEFFICIENTS[:9])
_SECOND_MAP = _independent_transformation(_COEFFICIENTS[9:])


def _independent_matrix(raw_tensor):
    xx, yy, zz, xy, xz, yz = raw_tensor
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _independent_spectral_jacobian(stress, transformation):
    values, vectors = np.linalg.eigh(_independent_matrix(transformation @ stress))
    scale = max(1.0, float(np.max(np.abs(values))))
    assert np.min(np.diff(values)) > 64.0 * np.finfo(np.float64).eps * scale
    derivative_tensors = [
        _independent_matrix(transformation[:, coordinate]) for coordinate in range(6)
    ]
    jacobian = np.array(
        [
            [
                vectors[:, eigen_index] @ tensor @ vectors[:, eigen_index]
                for tensor in derivative_tensors
            ]
            for eigen_index in range(3)
        ]
    )
    return values, jacobian


def _independent_equivalent_stress(stress):
    first = np.linalg.eigvalsh(_independent_matrix(_FIRST_MAP @ stress))
    second = np.linalg.eigvalsh(_independent_matrix(_SECOND_MAP @ stress))
    return float(
        (0.25 * np.sum(np.abs(first[:, None] - second[None, :]) ** _EXPONENT)) ** (1.0 / _EXPONENT)
    )


def _independent_analytical_tensor_gradient(stress):
    first, first_jacobian = _independent_spectral_jacobian(stress, _FIRST_MAP)
    second, second_jacobian = _independent_spectral_jacobian(stress, _SECOND_MAP)
    differences = first[:, None] - second[None, :]
    power_sum = np.sum(np.abs(differences) ** _EXPONENT)
    slopes = np.sign(differences) * np.abs(differences) ** (_EXPONENT - 1.0)
    coordinate_gradient = (
        (0.25 * power_sum) ** (1.0 / _EXPONENT)
        / power_sum
        * np.sum(
            slopes[:, :, None] * (first_jacobian[:, None, :] - second_jacobian[None, :, :]),
            axis=(0, 1),
        )
    )
    return _G_INVERSE @ coordinate_gradient


def _independent_gradient_hessian(stress, gradient, step=0.01):
    return np.column_stack(
        [
            (gradient(stress + step * basis) - gradient(stress - step * basis)) / (2.0 * step)
            for basis in np.eye(6)
        ]
    )


def _independent_source_tensor_hessian(stress, step=0.01):
    center = _independent_equivalent_stress(stress)
    coordinate_hessian = np.zeros((6, 6))
    for row in range(6):
        row_step = step * np.eye(6)[row]
        coordinate_hessian[row, row] = (
            _independent_equivalent_stress(stress + row_step)
            - 2.0 * center
            + _independent_equivalent_stress(stress - row_step)
        ) / step**2
        for column in range(row):
            column_step = step * np.eye(6)[column]
            mixed = (
                _independent_equivalent_stress(stress + row_step + column_step)
                - _independent_equivalent_stress(stress + row_step - column_step)
                - _independent_equivalent_stress(stress - row_step + column_step)
                + _independent_equivalent_stress(stress - row_step - column_step)
            ) / (4.0 * step**2)
            coordinate_hessian[row, column] = mixed
            coordinate_hessian[column, row] = mixed
    return _G_INVERSE @ coordinate_hessian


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
def _derivatives_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f64, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q_grad, normal_grad, q_p_grad = _YLD_F64.value_grad(sigma, 0.37, criterion_row(_YLD_F64))
        q_hess, normal_hess, hessian, q_p_hess, n_p = _YLD_F64.value_grad_hess(
            sigma, 0.37, criterion_row(_YLD_F64)
        )
        scalars[state, 0] = q_grad
        scalars[state, 1] = q_hess
        scalars[state, 2] = q_p_grad
        scalars[state, 3] = q_p_hess
        for i in ti.static(range(6)):
            gradients[state, 0, i] = normal_grad[i]
            gradients[state, 1, i] = normal_hess[i]
            gradients[state, 2, i] = n_p[i]
            for j in ti.static(range(6)):
                hessians[state, i, j] = hessian[i, j]


@ti.kernel
def _derivatives_f32(
    stress_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalar_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
    gradient_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
    hessian_out: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    # Called inside a loop, as production kernels call the criterion: at kernel top level
    # Taichi offloads unserialised loops as parallel tasks. see lesson L497
    for _ in range(1):
        sigma = ti.Vector([stress_in[i] for i in ti.static(range(6))])
        q, normal, hessian, q_p, n_p = _YLD_F32.value_grad_hess(
            sigma, 0.37, criterion_row(_YLD_F32)
        )
        scalar_out[0] = q
        scalar_out[1] = q_p
        for i in ti.static(range(6)):
            gradient_out[i] = normal[i]
            scalar_out[2] += ti.abs(n_p[i])
            for j in ti.static(range(6)):
                hessian_out[i, j] = hessian[i, j]


@ti.kernel
def _hybrid_gradients_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _YLD_HYBRID_F64.value_grad(sigma, 0.37, criterion_row(_YLD_HYBRID_F64))
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for coordinate in ti.static(range(6)):
            gradients[state, coordinate] = normal[coordinate]


@ti.kernel
def _hybrid_gradients_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _YLD_HYBRID_F32.value_grad(sigma, 0.37, criterion_row(_YLD_HYBRID_F32))
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for coordinate in ti.static(range(6)):
            gradients[state, coordinate] = normal[coordinate]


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
def _invalid_gradient_f64(
    stresses: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f64, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _YLD_F64.value_grad(sigma, 0.37, criterion_row(_YLD_F64))
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for i in ti.static(range(6)):
            gradients[state, i] = normal[i]


@ti.kernel
def _invalid_gradient_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, q_p = _YLD_F32.value_grad(sigma, 0.37, criterion_row(_YLD_F32))
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for i in ti.static(range(6)):
            gradients[state, i] = normal[i]


@ti.kernel
def _invalid_hessian_f64(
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
        for i in ti.static(range(6)):
            gradients[state, 0, i] = normal[i]
            gradients[state, 1, i] = n_p[i]
            for j in ti.static(range(6)):
                hessians[state, i, j] = hessian[i, j]


@ti.kernel
def _invalid_hessian_f32(
    stresses: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars: ti.types.ndarray(dtype=ti.f32, ndim=2),
    gradients: ti.types.ndarray(dtype=ti.f32, ndim=3),
    hessians: ti.types.ndarray(dtype=ti.f32, ndim=3),
):
    for state in range(stresses.shape[0]):
        sigma = ti.Vector([stresses[state, i] for i in ti.static(range(6))])
        q, normal, hessian, q_p, n_p = _YLD_F32.value_grad_hess(
            sigma, 0.37, criterion_row(_YLD_F32)
        )
        scalars[state, 0] = q
        scalars[state, 1] = q_p
        for i in ti.static(range(6)):
            gradients[state, 0, i] = normal[i]
            gradients[state, 1, i] = n_p[i]
            for j in ti.static(range(6)):
                hessians[state, i, j] = hessian[i, j]


@ti.kernel
def _compare_wrong_shear_f64(
    stress_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    # Called inside a loop, as production kernels call the criterion: at kernel top level
    # Taichi offloads unserialised loops as parallel tasks. see lesson L497
    for _ in range(1):
        sigma = ti.Vector([stress_in[i] for i in ti.static(range(6))])
        out[0] = _YLD_F64.value(sigma, 0.0, criterion_row(_YLD_F64))
        out[1] = _WRONG_SHEAR_F64.value(sigma, 0.0, criterion_row(_WRONG_SHEAR_F64))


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
    params = Yld2004Params(np.float64(8.0), mutable_coefficients)
    criterion = Yld2004Criterion(params, ti.f64)
    source_numeric = Yld2004Criterion(params, ti.f64, derivative_backend="source_numeric")
    mutable_coefficients[0] = 12345.0

    assert params.exponent == 8.0
    assert params.coefficients == _COEFFICIENTS
    assert isinstance(params.coefficients, tuple)
    assert criterion.name == "yld2004_18p"
    assert criterion.derivative_backend == "analytic_grad_numeric_hess"
    assert source_numeric.derivative_backend == "source_numeric"
    assert criterion.device_contract is CRITERION_DEVICE_CONTRACT
    criterion.validate_params({})
    with pytest.raises(ValueError, match="unknown keys"):
        criterion.validate_params({"source_step_mpa": 0.1})
    row_type = criterion.make_param_type(ti.f32)
    assert (row_type.n, row_type.dtype) == (19, ti.f32)
    assert criterion.param_row == (criterion.params.exponent, *criterion.params.coefficients)
    assert criterion.encode_palette_row(criterion.param_row) == list(criterion.param_row)
    validate_criterion_type(Yld2004Criterion, expected=CRITERION_TABLE[criterion.name])
    assert CRITERION_TABLE[criterion.name].implementation is None
    with pytest.raises(FrozenInstanceError):
        params.exponent = 6.0
    with pytest.raises(TypeError, match="Yld2004Params"):
        Yld2004Criterion({"exponent": 8.0, "coefficients": _COEFFICIENTS})
    with pytest.raises(TypeError, match="ti.f32 or ti.f64"):  # noqa: RUF043 (deliberate regex)
        Yld2004Criterion(params, ti.i32)
    with pytest.raises(ValueError, match="Unsupported Yld2004 derivative backend"):
        Yld2004Criterion(params, ti.f64, derivative_backend="source_analytic")
    with pytest.raises(ValueError, match="remain finite"):
        Yld2004Criterion(Yld2004Params(1.0e100, _COEFFICIENTS), ti.f32)


@pytest.mark.parametrize("exponent", [True, "8", np.nan, np.inf, -np.inf, -2.0, 0.0, 1.0])
def test_invalid_exponents_fail_on_host(exponent):
    with pytest.raises((TypeError, ValueError)):
        Yld2004Params(exponent, _COEFFICIENTS)


def test_f32_rejects_exponent_that_narrows_to_one():
    exponent = 1.00000001
    params = Yld2004Params(exponent, _COEFFICIENTS)

    assert params.exponent > 1.0
    assert np.float32(params.exponent) == np.float32(1.0)
    with pytest.raises(ValueError, match="remain strictly greater than 1"):
        Yld2004Criterion(params, ti.f32)

    # The same host value remains admissible when the selected dtype preserves
    # its strict greater-than-one margin.
    Yld2004Criterion(params, ti.f64)

    next_f32_above_one = np.nextafter(np.float32(1.0), np.float32(2.0))
    adjacent_params = Yld2004Params(float(next_f32_above_one), _COEFFICIENTS)
    assert np.float32(adjacent_params.exponent) == next_f32_above_one
    Yld2004Criterion(adjacent_params, ti.f32)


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
        Yld2004Params(_EXPONENT, coefficients)


def test_scalar_matches_independent_goldens_before_derivative_assertions():
    values64 = np.empty(len(_STATES), dtype=np.float64)
    values32 = np.empty(len(_STATES), dtype=np.float32)
    _values_f64(_STATES, values64)
    _values_f32(_STATES.astype(np.float32), values32)

    np.testing.assert_allclose(values64, _EXPECTED_Q, rtol=3.0e-13, atol=3.0e-12)
    np.testing.assert_allclose(values32, _EXPECTED_Q, rtol=4.0e-5, atol=4.0e-5)
    hydrostatic = int(np.flatnonzero(_STATE_NAMES == "hydrostatic")[0])
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    shifted = int(np.flatnonzero(_STATE_NAMES == "hydro_shifted")[0])
    assert values64[hydrostatic] == 0.0
    assert values32[hydrostatic] == 0.0
    assert values64[shifted] == pytest.approx(values64[mixed], rel=3.0e-13)

    negative_values = np.empty(len(_STATES), dtype=np.float64)
    _values_f64(-_STATES, negative_values)
    np.testing.assert_allclose(negative_values, values64, rtol=3.0e-13, atol=3.0e-12)

    zero_values = np.empty(1, dtype=np.float64)
    _values_f64(np.zeros((1, 6)), zero_values)
    assert zero_values[0] == 0.0


def test_default_gradient_and_hessian_match_read_only_goldens():
    scalars = np.empty((len(_STATES), 4), dtype=np.float64)
    gradients = np.empty((len(_STATES), 3, 6), dtype=np.float64)
    hessians = np.empty((len(_STATES), 6, 6), dtype=np.float64)
    _derivatives_f64(_STATES, scalars, gradients, hessians)

    np.testing.assert_allclose(
        scalars[:, :2],
        np.repeat(_EXPECTED_Q[:, None], 2, axis=1),
        rtol=3e-13,
        atol=3e-12,
    )
    np.testing.assert_array_equal(scalars[:, 2:], np.zeros((len(_STATES), 2)))
    np.testing.assert_allclose(gradients[:, 0], _EXPECTED_TENSOR_GRADIENT, rtol=3.0e-8, atol=3.0e-9)
    np.testing.assert_allclose(gradients[:, 1], _EXPECTED_TENSOR_GRADIENT, rtol=3.0e-8, atol=3.0e-9)
    np.testing.assert_array_equal(gradients[:, 2], np.zeros((len(_STATES), 6)))
    np.testing.assert_allclose(hessians, _EXPECTED_TENSOR_HESSIAN, rtol=2.0e-6, atol=2.0e-7)

    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    negative_scalars = np.empty((1, 4), dtype=np.float64)
    negative_gradients = np.empty((1, 3, 6), dtype=np.float64)
    negative_hessians = np.empty((1, 6, 6), dtype=np.float64)
    _derivatives_f64(
        -_STATES[mixed : mixed + 1],
        negative_scalars,
        negative_gradients,
        negative_hessians,
    )
    np.testing.assert_allclose(
        negative_gradients[0, :2],
        -gradients[mixed, :2],
        rtol=3.0e-8,
        atol=3.0e-9,
    )
    np.testing.assert_allclose(negative_hessians[0], hessians[mixed], rtol=2.0e-6, atol=2.0e-7)


def test_float32_derivatives_are_finite_and_dtype_accurate():
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    scalar = np.zeros(3, dtype=np.float32)
    gradient = np.empty(6, dtype=np.float32)
    hessian = np.empty((6, 6), dtype=np.float32)
    _derivatives_f32(_STATES[mixed].astype(np.float32), scalar, gradient, hessian)

    assert np.isfinite(scalar).all()
    assert np.isfinite(gradient).all()
    assert np.isfinite(hessian).all()
    assert scalar[0] == pytest.approx(_EXPECTED_Q[mixed], rel=4.0e-5)
    assert scalar[1] == 0.0
    assert scalar[2] == 0.0
    np.testing.assert_allclose(gradient, _EXPECTED_TENSOR_GRADIENT[mixed], rtol=2.0e-3, atol=2.0e-4)
    np.testing.assert_allclose(hessian, _EXPECTED_TENSOR_HESSIAN[mixed], rtol=6.0e-2, atol=1.0e-3)


def test_analytical_gradient_panel_preserves_dtype_and_voigt_semantics():
    stresses64 = _STATES[_NONDEGENERATE_INDICES]
    scalars64 = np.empty((len(stresses64), 2))
    gradients64 = np.empty((len(stresses64), 6))
    _hybrid_gradients_f64(stresses64, scalars64, gradients64)
    expected64 = np.array(
        [_independent_analytical_tensor_gradient(stress) for stress in stresses64]
    )
    np.testing.assert_allclose(
        scalars64[:, 0],
        _EXPECTED_Q[_NONDEGENERATE_INDICES],
        rtol=3.0e-13,
        atol=3.0e-12,
    )
    np.testing.assert_array_equal(scalars64[:, 1], np.zeros(len(stresses64)))
    np.testing.assert_allclose(gradients64, expected64, rtol=3.0e-10, atol=3.0e-11)
    np.testing.assert_allclose(
        gradients64,
        _EXPECTED_TENSOR_GRADIENT[_NONDEGENERATE_INDICES],
        rtol=3.0e-8,
        atol=3.0e-9,
    )

    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    stresses32 = _STATES[[mixed]].astype(np.float32)
    scalars32 = np.empty((1, 2), dtype=np.float32)
    gradients32 = np.empty((1, 6), dtype=np.float32)
    _hybrid_gradients_f32(stresses32, scalars32, gradients32)
    assert np.isfinite(scalars32).all()
    assert np.isfinite(gradients32).all()
    assert scalars32[0, 0] == pytest.approx(_EXPECTED_Q[mixed], rel=4.0e-5)
    assert scalars32[0, 1] == 0.0
    np.testing.assert_allclose(
        gradients32[0],
        expected64[_NONDEGENERATE_NAMES.index("mixed")],
        rtol=4.0e-4,
        atol=4.0e-5,
    )

    coordinate = np.linalg.solve(_G_INVERSE, expected64[_NONDEGENERATE_NAMES.index("mixed")])
    assert not np.allclose(coordinate[3:], gradients64[_NONDEGENERATE_NAMES.index("mixed"), 3:])
    swapped = gradients64[_NONDEGENERATE_NAMES.index("mixed")][[0, 1, 2, 3, 5, 4]]
    assert not np.allclose(
        swapped,
        gradients64[_NONDEGENERATE_NAMES.index("mixed")],
        rtol=1.0e-3,
        atol=1.0e-3,
    )


def test_hessian_falls_back_to_source_when_a_stencil_endpoint_is_repeated():
    stresses = _ENDPOINT_DEGENERATE_STATE[None, :]
    scalars = np.empty((1, 2))
    gradients = np.empty((1, 2, 6))
    hessians = np.empty((1, 6, 6))
    _hybrid_hessians_f64(stresses, scalars, gradients, hessians)

    assert np.isfinite(scalars).all()
    assert np.isfinite(gradients).all()
    assert np.isfinite(hessians).all()
    np.testing.assert_allclose(
        hessians[0],
        _independent_source_tensor_hessian(_ENDPOINT_DEGENERATE_STATE),
        rtol=2.0e-6,
        atol=2.0e-7,
    )


def test_hessian_is_central_derivative_of_analytical_gradient():
    names = ("mixed", "random", "near_repeated")
    indices = np.array([int(np.flatnonzero(name == _STATE_NAMES)[0]) for name in names])
    stresses = _STATES[indices]
    scalars = np.empty((len(stresses), 2))
    gradients = np.empty((len(stresses), 2, 6))
    hessians = np.empty((len(stresses), 6, 6))
    _hybrid_hessians_f64(stresses, scalars, gradients, hessians)

    expected_gradients = np.array(
        [_independent_analytical_tensor_gradient(stress) for stress in stresses]
    )
    expected_hessians = np.array(
        [
            _independent_gradient_hessian(stress, _independent_analytical_tensor_gradient)
            for stress in stresses
        ]
    )
    np.testing.assert_allclose(scalars[:, 0], _EXPECTED_Q[indices], rtol=3.0e-13, atol=3.0e-12)
    np.testing.assert_array_equal(scalars[:, 1], np.zeros(len(stresses)))
    np.testing.assert_allclose(gradients[:, 0], expected_gradients, rtol=3.0e-10, atol=3.0e-11)
    np.testing.assert_array_equal(gradients[:, 1], np.zeros((len(stresses), 6)))
    np.testing.assert_allclose(hessians, expected_hessians, rtol=2.0e-6, atol=2.0e-7)
    np.testing.assert_allclose(
        hessians, _EXPECTED_TENSOR_HESSIAN[indices], rtol=2.0e-6, atol=2.0e-7
    )


def test_nonfinite_stress_poisons_value_gradient_and_hessian_in_both_dtypes():
    values64 = np.empty(len(_NONFINITE_STATES), dtype=np.float64)
    values32 = np.empty(len(_NONFINITE_STATES), dtype=np.float32)
    _values_f64(_NONFINITE_STATES, values64)
    _values_f32(_NONFINITE_STATES.astype(np.float32), values32)
    assert np.isnan(values64).all()
    assert np.isnan(values32).all()

    for dtype, gradient_kernel, hessian_kernel in (
        (np.float64, _invalid_gradient_f64, _invalid_hessian_f64),
        (np.float32, _invalid_gradient_f32, _invalid_hessian_f32),
    ):
        stresses = _NONFINITE_DERIVATIVE_STATES.astype(dtype)
        scalars = np.empty((len(stresses), 2), dtype=dtype)
        gradients = np.empty((len(stresses), 6), dtype=dtype)
        gradient_kernel(stresses, scalars, gradients)
        assert np.isnan(scalars).all()
        assert np.isnan(gradients).all()

        hessian_gradients = np.empty((len(stresses), 2, 6), dtype=dtype)
        hessians = np.empty((len(stresses), 6, 6), dtype=dtype)
        hessian_kernel(stresses, scalars, hessian_gradients, hessians)
        assert np.isnan(scalars).all()
        assert np.isnan(hessian_gradients).all()
        assert np.isnan(hessians).all()


def test_finite_zero_and_hydrostatic_states_remain_exactly_inactive():
    hydrostatic = int(np.flatnonzero(_STATE_NAMES == "hydrostatic")[0])
    for dtype, value_kernel, gradient_kernel, hessian_kernel in (
        (np.float64, _values_f64, _invalid_gradient_f64, _invalid_hessian_f64),
        (np.float32, _values_f32, _invalid_gradient_f32, _invalid_hessian_f32),
    ):
        gradient_atol = 64.0 * np.finfo(dtype).eps
        stresses = _INACTIVE_STATES.astype(dtype)
        values = np.empty(len(stresses), dtype=dtype)
        scalars = np.empty((len(stresses), 2), dtype=dtype)
        gradients = np.empty((len(stresses), 6), dtype=dtype)
        hessian_gradients = np.empty((len(stresses), 2, 6), dtype=dtype)
        hessians = np.empty((len(stresses), 6, 6), dtype=dtype)
        value_kernel(stresses, values)
        gradient_kernel(stresses, scalars, gradients)
        np.testing.assert_array_equal(values, np.zeros(2, dtype=dtype))
        np.testing.assert_array_equal(scalars, np.zeros((2, 2), dtype=dtype))
        assert np.isfinite(gradients).all()
        np.testing.assert_allclose(
            gradients[0],
            np.zeros(6, dtype=dtype),
            rtol=0.0,
            atol=gradient_atol,
        )

        hessian_kernel(stresses, scalars, hessian_gradients, hessians)
        np.testing.assert_array_equal(scalars, np.zeros((2, 2), dtype=dtype))
        assert np.isfinite(hessian_gradients[:, 0, :]).all()
        np.testing.assert_allclose(
            hessian_gradients[0, 0, :],
            np.zeros(6, dtype=dtype),
            rtol=0.0,
            atol=gradient_atol,
        )
        np.testing.assert_array_equal(hessian_gradients[:, 1, :], np.zeros((2, 6), dtype=dtype))
        assert np.isfinite(hessians).all()
        if dtype == np.float64:
            np.testing.assert_allclose(
                hessians[1],
                _EXPECTED_TENSOR_HESSIAN[hydrostatic],
                rtol=2.0e-6,
                atol=2.0e-7,
            )


def test_shear_coefficient_order_and_engineering_shear_change_q():
    pure_xz = int(np.flatnonzero(_STATE_NAMES == "pure_xz")[0])
    pure_yz = int(np.flatnonzero(_STATE_NAMES == "pure_yz")[0])
    mixed = int(np.flatnonzero(_STATE_NAMES == "mixed")[0])
    out = np.empty(2, dtype=np.float64)
    _compare_wrong_shear_f64(_STATES[mixed], out)
    assert abs(out[0] - out[1]) > 1.0e-3

    values = np.empty(3, dtype=np.float64)
    probes = _STATES[[pure_xz, pure_yz, mixed]].copy()
    _values_f64(probes, values)
    assert values[0] != pytest.approx(values[1], rel=1.0e-3)

    engineering = probes[2].copy()
    engineering[3:] *= 2.0
    engineering_value = np.empty(1, dtype=np.float64)
    _values_f64(engineering[None, :], engineering_value)
    assert abs(engineering_value[0] - values[2]) > 1.0
