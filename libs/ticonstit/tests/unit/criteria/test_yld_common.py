"""Common transformed-spectral primitives in raw tensorial Voigt order."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.criteria.yld_common import (
    deviatoric_stress,
    make_stress_transformation,
    minimum_normalized_eigenvalue_gap,
    transform_deviatoric_stress,
    transformed_spectral_state,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_COEFFICIENTS = (
    -0.069888,
    0.936408,
    0.079143,
    1.003060,
    0.524741,
    1.363180,
    0.954322,
    1.069060,
    1.023770,
)


def _independent_transformation(coefficients, dtype=np.float64):
    c12, c13, c21, c23, c31, c32, c44, c55, c66 = coefficients
    return np.array(
        [
            [0.0, -c12, -c13, 0.0, 0.0, 0.0],
            [-c21, 0.0, -c23, 0.0, 0.0, 0.0],
            [-c31, -c32, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c55, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c66],
        ],
        dtype=dtype,
    )


def _matrix_from_raw_voigt(stress):
    xx, yy, zz, xy, xz, yz = stress
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _independent_state(stress, transformation):
    stress = np.asarray(stress, dtype=transformation.dtype)
    deviator = stress.copy()
    deviator[:3] -= np.mean(deviator[:3], dtype=transformation.dtype)
    transformed = transformation @ deviator
    values = np.linalg.eigvalsh(_matrix_from_raw_voigt(transformed))
    scale = np.max(np.abs(values))
    gap = 0.0
    if scale > 0.0:
        gap = min(1.0, np.min(np.diff(values)) / scale)
    return deviator, transformed, values, gap, bool(scale > 0.0)


_TRANSFORM_F64 = ti.types.matrix(6, 6, ti.f64)(
    _independent_transformation(_COEFFICIENTS, np.float64)
)
_TRANSFORM_F32 = ti.types.matrix(6, 6, ti.f32)(
    _independent_transformation(_COEFFICIENTS, np.float32)
)
_IDENTITY_F64 = ti.types.matrix(6, 6, ti.f64)(np.eye(6, dtype=np.float64))
_IDENTITY_F32 = ti.types.matrix(6, 6, ti.f32)(np.eye(6, dtype=np.float32))
_NEAR_TRIPLE_COEFFICIENTS = (
    0.5,
    0.5,
    0.0,
    1.0 + 2.0e-12,
    0.0,
    1.0 - 2.0e-12,
    1.0,
    1.0,
    1.0,
)
_NEAR_TRIPLE_F64 = ti.types.matrix(6, 6, ti.f64)(
    _independent_transformation(_NEAR_TRIPLE_COEFFICIENTS, np.float64)
)
_SOURCE_GOLDEN_NEAR_REPEATED_COEFFICIENTS = (
    -0.069888,
    0.936408,
    0.079143,
    1.003060,
    0.524741,
    1.363180,
    0.954322,
    1.069060,
    1.023770,
)
_SOURCE_GOLDEN_NEAR_REPEATED_F64 = ti.types.matrix(6, 6, ti.f64)(
    _independent_transformation(_SOURCE_GOLDEN_NEAR_REPEATED_COEFFICIENTS, np.float64)
)


@ti.kernel
def _evaluate_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    vectors_out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    scalars_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    deviator = deviatoric_stress(sigma, ti.f64)
    transformed_direct = transform_deviatoric_stress(sigma, _TRANSFORM_F64, ti.f64)
    transformed, eigenvalues, gap, active = transformed_spectral_state(
        sigma, _TRANSFORM_F64, ti.f64
    )
    for i in ti.static(range(6)):
        vectors_out[0, i] = deviator[i]
        vectors_out[1, i] = transformed_direct[i]
        vectors_out[2, i] = transformed[i]
    for i in ti.static(range(3)):
        vectors_out[3, i] = eigenvalues[i]
    scalars_out[0] = gap
    scalars_out[1] = ti.cast(active, ti.f64)


@ti.kernel
def _evaluate_f32(
    sigma_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    vectors_out: ti.types.ndarray(dtype=ti.f32, ndim=2),
    scalars_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    deviator = deviatoric_stress(sigma, ti.f32)
    transformed_direct = transform_deviatoric_stress(sigma, _TRANSFORM_F32, ti.f32)
    transformed, eigenvalues, gap, active = transformed_spectral_state(
        sigma, _TRANSFORM_F32, ti.f32
    )
    for i in ti.static(range(6)):
        vectors_out[0, i] = deviator[i]
        vectors_out[1, i] = transformed_direct[i]
        vectors_out[2, i] = transformed[i]
    for i in ti.static(range(3)):
        vectors_out[3, i] = eigenvalues[i]
    scalars_out[0] = gap
    scalars_out[1] = ti.cast(active, ti.f32)


@ti.kernel
def _evaluate_repeated_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    eigenvalues_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    _, eigenvalues, gap, active = transformed_spectral_state(sigma, _IDENTITY_F64, ti.f64)
    for i in ti.static(range(3)):
        eigenvalues_out[i] = eigenvalues[i]
    scalars_out[0] = gap
    scalars_out[1] = ti.cast(active, ti.f64)


@ti.kernel
def _evaluate_repeated_f32(
    sigma_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    eigenvalues_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
    scalars_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    _, eigenvalues, gap, active = transformed_spectral_state(sigma, _IDENTITY_F32, ti.f32)
    for i in ti.static(range(3)):
        eigenvalues_out[i] = eigenvalues[i]
    scalars_out[0] = gap
    scalars_out[1] = ti.cast(active, ti.f32)


@ti.kernel
def _evaluate_gap_f64(
    eigenvalues_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
) -> ti.f64:
    eigenvalues = ti.Vector([eigenvalues_in[i] for i in ti.static(range(3))], dt=ti.f64)
    return minimum_normalized_eigenvalue_gap(eigenvalues, ti.f64)


@ti.kernel
def _evaluate_near_triple_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    eigenvalues_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    _, eigenvalues, gap, active = transformed_spectral_state(sigma, _NEAR_TRIPLE_F64, ti.f64)
    for i in ti.static(range(3)):
        eigenvalues_out[i] = eigenvalues[i]
    scalars_out[0] = gap
    scalars_out[1] = ti.cast(active, ti.f64)


@ti.kernel
def _evaluate_source_golden_near_repeated_f64(
    sigma_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    transformed_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    eigenvalues_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    scalars_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    sigma = ti.Vector([sigma_in[i] for i in ti.static(range(6))])
    transformed, eigenvalues, gap, active = transformed_spectral_state(
        sigma, _SOURCE_GOLDEN_NEAR_REPEATED_F64, ti.f64
    )
    for i in ti.static(range(6)):
        transformed_out[i] = transformed[i]
    for i in ti.static(range(3)):
        eigenvalues_out[i] = eigenvalues[i]
    scalars_out[0] = gap
    scalars_out[1] = ti.cast(active, ti.f64)


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


def _evaluate(stress, dtype):
    stress = np.asarray(stress, dtype=dtype)
    vectors = np.zeros((4, 6), dtype=dtype)
    scalars = np.zeros(2, dtype=dtype)
    kernel = _evaluate_f64 if dtype is np.float64 else _evaluate_f32
    kernel(stress, vectors, scalars)
    return vectors, scalars


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_host_transformation_builder_matches_independent_source_map(dtype):
    actual = make_stress_transformation(_COEFFICIENTS, dtype=dtype)
    expected = _independent_transformation(_COEFFICIENTS, dtype)
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "coefficients,dtype",
    [
        (_COEFFICIENTS[:-1], np.float64),
        ((*_COEFFICIENTS[:-1], np.nan), np.float64),
        ((*_COEFFICIENTS[:-1], True), np.float64),
        ("not-coefficients", np.float64),
        (_COEFFICIENTS, np.int64),
    ],
)
def test_host_transformation_builder_rejects_malformed_inputs(coefficients, dtype):
    with pytest.raises((TypeError, ValueError)):
        make_stress_transformation(coefficients, dtype=dtype)


def test_host_transformation_builder_rejects_nonfinite_dtype_narrowing():
    max_f32 = float(np.finfo(np.float32).max)
    overflow_f32 = (*_COEFFICIENTS[:-1], 2.0 * max_f32)
    assert np.isfinite(overflow_f32[-1])
    with pytest.raises(ValueError, match="finite when represented as float32"):
        make_stress_transformation(overflow_f32, dtype=np.float32)

    boundary_f32 = make_stress_transformation((*_COEFFICIENTS[:-1], max_f32), dtype=np.float32)
    assert np.all(np.isfinite(boundary_f32))
    assert boundary_f32[5, 5] == np.finfo(np.float32).max

    max_f64 = float(np.finfo(np.float64).max)
    boundary_f64 = make_stress_transformation((*_COEFFICIENTS[:-1], max_f64), dtype=np.float64)
    assert np.all(np.isfinite(boundary_f64))
    assert boundary_f64[5, 5] == np.finfo(np.float64).max


@pytest.mark.parametrize("dtype,rtol,atol", [(np.float64, 2e-13, 2e-13), (np.float32, 2e-5, 2e-5)])
@pytest.mark.parametrize(
    "stress",
    [
        [210.0, -35.0, 72.0, 19.0, -31.0, 47.0],
        [0.0, 0.0, 0.0, 0.0, 90.0, 0.0],
        [61.0, -147.0, 93.0, -22.0, 37.0, 11.0],
    ],
)
def test_device_transformed_spectrum_matches_independent_eigvalsh(dtype, rtol, atol, stress):
    transformation = _independent_transformation(_COEFFICIENTS, dtype)
    expected = _independent_state(np.asarray(stress, dtype=dtype), transformation)
    vectors, scalars = _evaluate(stress, dtype)
    np.testing.assert_allclose(vectors[0], expected[0], rtol=rtol, atol=atol)
    np.testing.assert_allclose(vectors[1], expected[1], rtol=rtol, atol=atol)
    np.testing.assert_allclose(vectors[2], expected[1], rtol=rtol, atol=atol)
    np.testing.assert_allclose(vectors[3, :3], expected[2], rtol=rtol, atol=atol)
    assert scalars[0] == pytest.approx(expected[3], rel=rtol, abs=atol)
    assert bool(scalars[1]) is expected[4]


@pytest.mark.parametrize("dtype,atol", [(np.float64, 2e-13), (np.float32, 2e-5)])
def test_pressure_shift_and_hydrostatic_zero(dtype, atol):
    mixed = np.array([210.0, -35.0, 72.0, 19.0, -31.0, 47.0], dtype=dtype)
    shifted = mixed + np.array([83.0, 83.0, 83.0, 0.0, 0.0, 0.0], dtype=dtype)
    mixed_vectors, mixed_scalars = _evaluate(mixed, dtype)
    shifted_vectors, shifted_scalars = _evaluate(shifted, dtype)
    np.testing.assert_allclose(shifted_vectors[1:3], mixed_vectors[1:3], atol=atol)
    np.testing.assert_allclose(shifted_vectors[3, :3], mixed_vectors[3, :3], atol=atol)
    np.testing.assert_allclose(shifted_scalars, mixed_scalars, atol=atol)

    for hydrostatic in (
        np.zeros(6, dtype=dtype),
        np.array([0.1, 0.1, 0.1, 0.0, 0.0, 0.0], dtype=dtype),
        np.array([125.0, 125.0, 125.0, 0.0, 0.0, 0.0], dtype=dtype),
    ):
        vectors, scalars = _evaluate(hydrostatic, dtype)
        np.testing.assert_array_equal(vectors[:3], np.zeros((3, 6), dtype=dtype))
        np.testing.assert_array_equal(vectors[3, :3], np.zeros(3, dtype=dtype))
        assert scalars[0] == 0.0
        assert scalars[1] == 0.0


@pytest.mark.parametrize("dtype,rtol,atol", [(np.float64, 2e-13, 2e-13), (np.float32, 2e-5, 2e-5)])
def test_rotated_uniaxial_stress_and_sign_reversal_match_independent_oracle(dtype, rtol, atol):
    direction = np.array([1.0, 2.0, 3.0], dtype=dtype)
    direction /= np.linalg.norm(direction)
    tensor = dtype(137.0) * np.outer(direction, direction)
    stress = np.array(
        [
            tensor[0, 0],
            tensor[1, 1],
            tensor[2, 2],
            tensor[0, 1],
            tensor[0, 2],
            tensor[1, 2],
        ],
        dtype=dtype,
    )
    transformation = _independent_transformation(_COEFFICIENTS, dtype)

    evaluated = []
    for signed_stress in (stress, -stress):
        expected = _independent_state(signed_stress, transformation)
        vectors, scalars = _evaluate(signed_stress, dtype)
        np.testing.assert_allclose(vectors[0], expected[0], rtol=rtol, atol=atol)
        np.testing.assert_allclose(vectors[2], expected[1], rtol=rtol, atol=atol)
        np.testing.assert_allclose(vectors[3, :3], expected[2], rtol=rtol, atol=atol)
        assert scalars[0] == pytest.approx(expected[3], rel=rtol, abs=atol)
        assert bool(scalars[1]) is expected[4]
        evaluated.append((vectors, scalars))

    positive, negative = evaluated
    np.testing.assert_allclose(negative[0][2], -positive[0][2], rtol=rtol, atol=atol)
    np.testing.assert_allclose(negative[0][3, :3], -positive[0][3, 2::-1], rtol=rtol, atol=atol)
    assert negative[1][0] == pytest.approx(positive[1][0], rel=rtol, abs=atol)


def test_three_nearly_equal_transformed_eigenvalues_match_independent_oracle():
    stress = np.array([2.0, -1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    transformation = _independent_transformation(_NEAR_TRIPLE_COEFFICIENTS, np.float64)
    expected = _independent_state(stress, transformation)
    eigenvalues = np.empty(3, dtype=np.float64)
    scalars = np.empty(2, dtype=np.float64)
    _evaluate_near_triple_f64(stress, eigenvalues, scalars)

    np.testing.assert_allclose(eigenvalues, expected[2], rtol=2e-13, atol=2e-13)
    assert 0.0 < np.ptp(eigenvalues) < 5.0e-12
    assert scalars[0] == pytest.approx(expected[3], rel=2e-13, abs=2e-13)
    assert 0.0 < scalars[0] < 5.0e-12
    assert scalars[1] == 1.0


def test_source_golden_near_repeated_matrix_uses_stable_eigvalsh():
    stress = np.array([100.0, 100.0002, -200.0002, 0.003, -0.002, 0.004], dtype=np.float64)
    expected_transformed = np.array(
        [
            194.2706012592,
            192.6979006120,
            -188.7923726360,
            0.002862966,
            -0.002138120,
            0.004095080,
        ],
        dtype=np.float64,
    )
    expected_matrix = _matrix_from_raw_voigt(expected_transformed)
    expected_eigenvalues = np.linalg.eigvalsh(expected_matrix)
    source_eigenvalues = np.array([-188.79237269189292, 192.69789544427624, 194.27060648281670])
    np.testing.assert_allclose(expected_eigenvalues, source_eigenvalues, rtol=0.0, atol=5.0e-13)

    transformation = _independent_transformation(
        _SOURCE_GOLDEN_NEAR_REPEATED_COEFFICIENTS, np.float64
    )
    independently_transformed = transformation @ stress
    np.testing.assert_allclose(
        independently_transformed, expected_transformed, rtol=0.0, atol=5.0e-13
    )

    transformed = np.empty(6, dtype=np.float64)
    eigenvalues = np.empty(3, dtype=np.float64)
    scalars = np.empty(2, dtype=np.float64)
    _evaluate_source_golden_near_repeated_f64(stress, transformed, eigenvalues, scalars)

    np.testing.assert_allclose(transformed, expected_transformed, rtol=0.0, atol=5.0e-13)
    np.testing.assert_allclose(eigenvalues, expected_eigenvalues, rtol=0.0, atol=2.0e-12)
    expected_gap = np.min(np.diff(expected_eigenvalues)) / np.max(np.abs(expected_eigenvalues))
    assert scalars[0] == pytest.approx(expected_gap, rel=0.0, abs=3.0e-14)
    assert scalars[1] == 1.0


@pytest.mark.parametrize(
    "dtype,kernel",
    [(np.float32, _evaluate_repeated_f32), (np.float64, _evaluate_repeated_f64)],
)
def test_rotated_exact_repeated_spectra_remain_degenerate(dtype, kernel):
    orientations = (
        np.array([0.5, 0.5, -1.0, 1.5, 0.0, 0.0]),
        np.array([0.5, -1.0, 0.5, 0.0, -1.5, 0.0]),
        np.array([-1.0, 0.5, 0.5, 0.0, 0.0, 1.5]),
    )
    for magnitude in (
        -(2.0**20),
        -1.0,
        -(2.0**-20),
        2.0**-20,
        1.0,
        2.0**20,
    ):
        expected = np.sort(np.asarray([-magnitude, -magnitude, 2.0 * magnitude], dtype=dtype))
        for orientation in orientations:
            stress = np.asarray(magnitude * orientation, dtype=dtype)
            eigenvalues = np.empty(3, dtype=dtype)
            scalars = np.empty(2, dtype=dtype)
            kernel(stress, eigenvalues, scalars)

            np.testing.assert_allclose(
                eigenvalues,
                expected,
                rtol=16.0 * np.finfo(dtype).eps,
                atol=0.0,
            )
            assert scalars[0] == 0.0
            assert scalars[1] == 1.0


def test_repeated_and_nearly_repeated_spectra_are_finite_and_bounded():
    eigenvalues = np.empty(3, dtype=np.float64)
    scalars = np.empty(2, dtype=np.float64)
    _evaluate_repeated_f64(np.array([3.0, 3.0, -6.0, 0.0, 0.0, 0.0]), eigenvalues, scalars)
    np.testing.assert_allclose(eigenvalues, [-6.0, 3.0, 3.0], atol=2e-13)
    assert scalars[0] == 0.0
    assert scalars[1] == 1.0

    for values in (
        np.zeros(3),
        np.array([2.0, 2.0, 9.0]),
        np.array([2.0, 2.0 + 1e-12, 9.0]),
        np.array([-1.0e300, 0.0, 1.0e300]),
    ):
        gap = _evaluate_gap_f64(values)
        assert np.isfinite(gap)
        assert 0.0 <= gap <= 1.0
    assert _evaluate_gap_f64(np.array([2.0, 2.0, 9.0])) == 0.0


def test_wrong_shear_order_engineering_factor_and_hydrostatic_leak_differ_from_device():
    transformation = _independent_transformation(_COEFFICIENTS)
    stress = np.array([201.0, -43.0, 88.0, 17.0, -29.0, 53.0])
    vectors, _ = _evaluate(stress, np.float64)
    correct = vectors[2]

    swapped = stress[[0, 1, 2, 3, 5, 4]]
    engineering = stress.copy()
    engineering[3:] *= 2.0
    no_deviator = transformation @ stress
    assert np.linalg.norm(transformation @ swapped - correct) > 1.0
    assert np.linalg.norm(transformation @ engineering - correct) > 1.0
    assert np.linalg.norm(no_deviator - correct) > 1.0
