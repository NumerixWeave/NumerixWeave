"""Dense 7x7 solver brick ``solve7``/``solve7_multi6``: accuracy, scaled pivoting, singularity."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.dense7 import solve7, solve7_multi6

_PIVOT_TOL = 1.0e-7


@ti.kernel
def _single_f64(
    matrix_in: ti.types.ndarray(dtype=ti.f64, ndim=2),
    rhs_in: ti.types.ndarray(dtype=ti.f64, ndim=1),
    solution_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
    status_out: ti.types.ndarray(dtype=ti.i32, ndim=1),
    pivot_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    matrix = ti.Matrix.zero(ti.f64, 7, 7)
    rhs = ti.Vector.zero(ti.f64, 7)
    for i, j in ti.static(ti.ndrange(7, 7)):
        matrix[i, j] = matrix_in[i, j]
    for i in ti.static(range(7)):
        rhs[i] = rhs_in[i]
    solution, success, min_scaled_pivot = solve7(matrix, rhs)
    for i in ti.static(range(7)):
        solution_out[i] = solution[i]
    status_out[0] = success
    status_out[1] = 1
    for i, j in ti.static(ti.ndrange(7, 7)):
        if matrix[i, j] != matrix_in[i, j]:
            status_out[1] = 0
    for i in ti.static(range(7)):
        if rhs[i] != rhs_in[i]:
            status_out[1] = 0
    pivot_out[0] = min_scaled_pivot


@ti.kernel
def _single_f32(
    matrix_in: ti.types.ndarray(dtype=ti.f32, ndim=2),
    rhs_in: ti.types.ndarray(dtype=ti.f32, ndim=1),
    solution_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
    status_out: ti.types.ndarray(dtype=ti.i32, ndim=1),
    pivot_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    matrix = ti.Matrix.zero(ti.f32, 7, 7)
    rhs = ti.Vector.zero(ti.f32, 7)
    for i, j in ti.static(ti.ndrange(7, 7)):
        matrix[i, j] = matrix_in[i, j]
    for i in ti.static(range(7)):
        rhs[i] = rhs_in[i]
    solution, success, min_scaled_pivot = solve7(matrix, rhs)
    for i in ti.static(range(7)):
        solution_out[i] = solution[i]
    status_out[0] = success
    status_out[1] = 1
    for i, j in ti.static(ti.ndrange(7, 7)):
        if matrix[i, j] != matrix_in[i, j]:
            status_out[1] = 0
    for i in ti.static(range(7)):
        if rhs[i] != rhs_in[i]:
            status_out[1] = 0
    pivot_out[0] = min_scaled_pivot


@ti.kernel
def _multi_f64(
    matrix_in: ti.types.ndarray(dtype=ti.f64, ndim=2),
    rhs_in: ti.types.ndarray(dtype=ti.f64, ndim=2),
    solution_out: ti.types.ndarray(dtype=ti.f64, ndim=2),
    status_out: ti.types.ndarray(dtype=ti.i32, ndim=1),
    pivot_out: ti.types.ndarray(dtype=ti.f64, ndim=1),
):
    matrix = ti.Matrix.zero(ti.f64, 7, 7)
    rhs = ti.Matrix.zero(ti.f64, 7, 6)
    for i, j in ti.static(ti.ndrange(7, 7)):
        matrix[i, j] = matrix_in[i, j]
    for i, j in ti.static(ti.ndrange(7, 6)):
        rhs[i, j] = rhs_in[i, j]
    solution, success, min_scaled_pivot = solve7_multi6(matrix, rhs)
    for i, j in ti.static(ti.ndrange(7, 6)):
        solution_out[i, j] = solution[i, j]
    status_out[0] = success
    status_out[1] = 1
    for i, j in ti.static(ti.ndrange(7, 7)):
        if matrix[i, j] != matrix_in[i, j]:
            status_out[1] = 0
    for i, j in ti.static(ti.ndrange(7, 6)):
        if rhs[i, j] != rhs_in[i, j]:
            status_out[1] = 0
    pivot_out[0] = min_scaled_pivot


@ti.kernel
def _multi_f32(
    matrix_in: ti.types.ndarray(dtype=ti.f32, ndim=2),
    rhs_in: ti.types.ndarray(dtype=ti.f32, ndim=2),
    solution_out: ti.types.ndarray(dtype=ti.f32, ndim=2),
    status_out: ti.types.ndarray(dtype=ti.i32, ndim=1),
    pivot_out: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    matrix = ti.Matrix.zero(ti.f32, 7, 7)
    rhs = ti.Matrix.zero(ti.f32, 7, 6)
    for i, j in ti.static(ti.ndrange(7, 7)):
        matrix[i, j] = matrix_in[i, j]
    for i, j in ti.static(ti.ndrange(7, 6)):
        rhs[i, j] = rhs_in[i, j]
    solution, success, min_scaled_pivot = solve7_multi6(matrix, rhs)
    for i, j in ti.static(ti.ndrange(7, 6)):
        solution_out[i, j] = solution[i, j]
    status_out[0] = success
    status_out[1] = 1
    for i, j in ti.static(ti.ndrange(7, 7)):
        if matrix[i, j] != matrix_in[i, j]:
            status_out[1] = 0
    for i, j in ti.static(ti.ndrange(7, 6)):
        if rhs[i, j] != rhs_in[i, j]:
            status_out[1] = 0
    pivot_out[0] = min_scaled_pivot


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, unrolling_limit=0)
    yield
    gc.collect()
    ti.reset()


def _run_single(matrix, rhs, dtype):
    matrix_arg = np.asarray(matrix, dtype=dtype)
    rhs_arg = np.asarray(rhs, dtype=dtype)
    matrix_before = matrix_arg.copy()
    rhs_before = rhs_arg.copy()
    solution = np.zeros(7, dtype=dtype)
    status = np.zeros(2, dtype=np.int32)
    pivot = np.zeros(1, dtype=dtype)
    kernel = _single_f64 if dtype is np.float64 else _single_f32
    kernel(matrix_arg, rhs_arg, solution, status, pivot)
    assert status[1] == 1
    np.testing.assert_array_equal(matrix_arg, matrix_before)
    np.testing.assert_array_equal(rhs_arg, rhs_before)
    return solution, int(status[0]), float(pivot[0])


def _run_multi(matrix, rhs, dtype):
    matrix_arg = np.asarray(matrix, dtype=dtype)
    rhs_arg = np.asarray(rhs, dtype=dtype)
    matrix_before = matrix_arg.copy()
    rhs_before = rhs_arg.copy()
    solution = np.zeros((7, 6), dtype=dtype)
    status = np.zeros(2, dtype=np.int32)
    pivot = np.zeros(1, dtype=dtype)
    kernel = _multi_f64 if dtype is np.float64 else _multi_f32
    kernel(matrix_arg, rhs_arg, solution, status, pivot)
    assert status[1] == 1
    np.testing.assert_array_equal(matrix_arg, matrix_before)
    np.testing.assert_array_equal(rhs_arg, rhs_before)
    return solution, int(status[0]), float(pivot[0])


def _pivot_trace(matrix, *, scaled):
    """Independent NumPy pivot reference for the dense7 device solver.

    ``scaled=True`` mirrors the production two-sided (row **and** column)
    equilibration: the matrix is balanced first, then partial pivoting runs on
    the equilibrated system and reports ``|pivot| / equilibrated_row_scale``.
    ``scaled=False`` models the unscaled raw path (no scaling in the pivot
    selection) and only exists as a foil the device must *not* reproduce.
    """

    work = np.array(matrix, dtype=np.float64, copy=True)
    if scaled:
        row0 = np.max(np.abs(work), axis=1)
        r_safe = np.where(row0 > 0.0, row0, 1.0)
        col0 = np.max(np.abs(work) / r_safe[:, None], axis=0)
        c_safe = np.where(col0 > 0.0, col0, 1.0)
        work = work / (r_safe[:, None] * c_safe[None, :])
    row_scales = np.max(np.abs(work), axis=1)
    min_scaled_pivot = 1.0
    for column in range(7):
        candidates = np.abs(work[column:, column])
        if scaled:
            candidates = np.divide(
                candidates,
                row_scales[column:],
                out=np.zeros_like(candidates),
                where=row_scales[column:] > 0.0,
            )
        pivot = column + int(np.argmax(candidates))
        if pivot != column:
            work[[column, pivot]] = work[[pivot, column]]
            row_scales[[column, pivot]] = row_scales[[pivot, column]]
        if row_scales[column] <= 0.0:
            return False, 0.0
        scaled_pivot = abs(work[column, column]) / row_scales[column]
        min_scaled_pivot = min(min_scaled_pivot, scaled_pivot)
        if scaled_pivot <= _PIVOT_TOL:
            return False, min_scaled_pivot
        for row in range(column + 1, 7):
            factor = work[row, column] / work[column, column]
            work[row, column] = 0.0
            work[row, column + 1 :] -= factor * work[column, column + 1 :]
    return True, min_scaled_pivot


def _well_conditioned_systems():
    rng = np.random.default_rng(20260717)
    bases = []
    for _ in range(4):
        left, _ = np.linalg.qr(rng.normal(size=(7, 7)))
        right, _ = np.linalg.qr(rng.normal(size=(7, 7)))
        singular_values = rng.uniform(0.7, 1.3, size=7)
        bases.append(left @ np.diag(singular_values) @ right.T)

    scaled_pivot_probe = np.eye(7)
    scaled_pivot_probe[:2, :2] = np.array([[0.1, 1.0], [1.0, 100.0]])
    bases.append(scaled_pivot_probe)

    for scale in (1.0e-9, 1.0, 1.0e9):
        for matrix in bases:
            yield scale * matrix


def _normalized_residual(matrix, solution, rhs):
    residual = np.linalg.norm(matrix @ solution - rhs, ord=np.inf)
    denominator = np.linalg.norm(matrix, ord=np.inf) * np.linalg.norm(
        solution, ord=np.inf
    ) + np.linalg.norm(rhs, ord=np.inf)
    return residual / max(denominator, np.finfo(np.float64).tiny)


@pytest.mark.parametrize(
    ("dtype", "solution_rtol", "solution_atol", "residual_tol"),
    [
        (np.float64, 2.0e-11, 2.0e-11, 2.0e-14),
        (np.float32, 4.0e-4, 4.0e-4, 3.0e-6),
    ],
)
def test_single_and_multi_rhs_match_independent_numpy_across_scales(
    dtype, solution_rtol, solution_atol, residual_tol
):
    rng = np.random.default_rng(20260718)
    for matrix in _well_conditioned_systems():
        rhs_single = rng.normal(size=7)
        rhs_multi = rng.normal(size=(7, 6))
        reference_single = np.linalg.solve(matrix, rhs_single)
        reference_multi = np.linalg.solve(matrix, rhs_multi)

        solution, success, min_pivot = _run_single(matrix, rhs_single, dtype)
        solution_multi, success_multi, min_pivot_multi = _run_multi(matrix, rhs_multi, dtype)

        assert success == 1
        assert success_multi == 1
        assert np.isfinite(min_pivot) and min_pivot > _PIVOT_TOL
        assert np.isfinite(min_pivot_multi) and min_pivot_multi > _PIVOT_TOL
        assert min_pivot_multi == pytest.approx(
            min_pivot, rel=2.0e-5 if dtype is np.float32 else 2.0e-13
        )
        np.testing.assert_allclose(
            solution, reference_single, rtol=solution_rtol, atol=solution_atol
        )
        np.testing.assert_allclose(
            solution_multi, reference_multi, rtol=solution_rtol, atol=solution_atol
        )
        single_residual = _normalized_residual(matrix, solution.astype(np.float64), rhs_single)
        multi_residual = _normalized_residual(matrix, solution_multi.astype(np.float64), rhs_multi)
        assert single_residual < residual_tol
        assert multi_residual < residual_tol


def test_scaled_pivot_metric_rejects_an_unscaled_pivot_mutation():
    matrix = np.eye(7)
    matrix[:2, :2] = np.array([[0.1, 1.0], [1.0, 100.0]])
    rhs = np.arange(1.0, 8.0)
    expected_success, expected_min_pivot = _pivot_trace(matrix, scaled=True)
    unscaled_success, wrong_unscaled_min_pivot = _pivot_trace(matrix, scaled=False)
    solution, success, min_pivot = _run_single(matrix, rhs, np.float64)

    assert expected_success and unscaled_success
    assert success == 1
    np.testing.assert_allclose(solution, np.linalg.solve(matrix, rhs), rtol=1.0e-12)
    assert min_pivot == pytest.approx(expected_min_pivot, rel=2.0e-13)
    assert not np.isclose(min_pivot, wrong_unscaled_min_pivot, rtol=1.0e-3)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_rank_deficient_and_zero_rows_fail_without_nonfinite_output(dtype):
    """A duplicated row and a zero row return ``success == 0`` with finite output."""

    singular = np.eye(7)
    singular[6] = singular[5]
    zero_row = np.eye(7)
    zero_row[3] = 0.0

    for matrix in (singular, zero_row):
        rhs = np.arange(1.0, 8.0)
        rhs_multi = np.arange(42.0).reshape(7, 6)
        solution, success, min_pivot = _run_single(matrix, rhs, dtype)
        solution_multi, success_multi, min_pivot_multi = _run_multi(matrix, rhs_multi, dtype)
        assert success == 0
        assert success_multi == 0
        assert np.isfinite(solution).all()
        assert np.isfinite(solution_multi).all()
        assert np.isfinite(min_pivot) and min_pivot <= _PIVOT_TOL
        assert np.isfinite(min_pivot_multi) and min_pivot_multi <= _PIVOT_TOL


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_badly_scaled_full_rank_system_solves_after_equilibration(dtype):
    """A full-rank, column-imbalanced system (determinant ``eps``) solves after equilibration."""

    epsilon = 1.0e-10 if dtype is np.float64 else 1.0e-8
    matrix = np.eye(7)
    matrix[6] = 0.0
    matrix[6, 5] = 1.0
    matrix[6, 6] = epsilon
    rhs = np.arange(1.0, 8.0)
    rhs_multi = np.arange(42.0).reshape(7, 6)
    reference = np.linalg.solve(matrix, rhs)
    reference_multi = np.linalg.solve(matrix, rhs_multi)

    solution, success, min_pivot = _run_single(matrix, rhs, dtype)
    solution_multi, success_multi, _min_pivot_multi = _run_multi(matrix, rhs_multi, dtype)

    assert success == 1
    assert success_multi == 1
    assert np.isfinite(solution).all()
    assert np.isfinite(solution_multi).all()
    assert min_pivot > _PIVOT_TOL
    solution_rtol = 2.0e-12 if dtype is np.float64 else 3.0e-4
    np.testing.assert_allclose(solution, reference, rtol=solution_rtol)
    np.testing.assert_allclose(solution_multi, reference_multi, rtol=solution_rtol)


@pytest.mark.parametrize("kernel,shape", [(_single_f64, (7,)), (_multi_f64, (7, 6))])
@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_nonfinite_pivot_reports_singular(kernel, shape, invalid):
    matrix = np.eye(7)
    matrix[6, 5] = 1.0
    matrix[6, 6] = invalid
    status = np.zeros(2, dtype=np.int32)
    solution = np.zeros(shape)
    kernel(matrix, np.ones(shape), solution, status, np.zeros(1))
    assert status[0] == 0
    assert np.isfinite(solution).all()
