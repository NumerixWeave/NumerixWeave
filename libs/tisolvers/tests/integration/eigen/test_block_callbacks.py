"""Native block callbacks reproduce the scalar contract, keep solver instances isolated, are budgeted, and keep the producer-solve-consumer interval free of host numerical transfers."""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from scipy.sparse import csr_matrix
from taichi.lang.field import ScalarField

from tisolvers.eigen import EigenStatus, LOBPCGSolver

COUNTS = ("operator_count", "preconditioner_count", "projector_count")


def tridiagonal(n):
    return 3 * np.eye(n) - np.eye(n, k=-1) - np.eye(n, k=1)


def snapshot(solver, result):
    report = solver.read_diagnostics()
    report["vectors"] = result.vectors.to_numpy()
    report["normalized_residuals"] = result.normalized_residuals.to_numpy()
    return report


def assert_same_solve(left, right, atol=0.0):
    assert left["status"] == right["status"]
    assert left["iterations"] == right["iterations"]
    for name in COUNTS:
        assert left[name] == right[name], name
    for name in ("values", "residuals", "vectors", "normalized_residuals"):
        np.testing.assert_allclose(left[name], right[name], rtol=0, atol=atol, err_msg=name)


def make_start(n, b, seed):
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(seed).normal(size=(n, b)))
    return start


def stencil_actions(n, diagonal=3.0):
    @ti.kernel
    def scalar(out: ti.template(), inp: ti.template()):
        for i in range(n):
            value = diagonal * inp[i]
            if i > 0:
                value -= inp[i - 1]
            if i + 1 < n:
                value -= inp[i + 1]
            out[i] = value

    @ti.kernel
    def block(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            value = diagonal * inp[i, j]
            if i > 0:
                value -= inp[i - 1, j]
            if i + 1 < n:
                value -= inp[i + 1, j]
            out[i, j] = value

    return scalar, block


def mask_actions(n, fixed_every=5):
    """Orthogonal coordinate projector and a fixed SPD Jacobi action."""

    @ti.kernel
    def projector(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = ti.cast(i % fixed_every != 0, ti.f64) * inp[i]

    @ti.kernel
    def projector_block(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            out[i, j] = ti.cast(i % fixed_every != 0, ti.f64) * inp[i, j]

    @ti.kernel
    def jacobi(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = inp[i] / 3.0

    @ti.kernel
    def jacobi_block(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            out[i, j] = inp[i, j] / 3.0

    return projector, projector_block, jacobi, jacobi_block


def test_dense_csr_and_stencil_block_actions_reproduce_scalar_solves():
    n, b, k = 16, 3, 2
    matrix = tridiagonal(n)
    sparse = csr_matrix(matrix)
    dense = ti.field(ti.f64, shape=(n, n))
    dense.from_numpy(matrix)
    indptr = ti.field(ti.i32, shape=n + 1)
    indices = ti.field(ti.i32, shape=sparse.nnz)
    data = ti.field(ti.f64, shape=sparse.nnz)
    indptr.from_numpy(sparse.indptr.astype(np.int32))
    indices.from_numpy(sparse.indices.astype(np.int32))
    data.from_numpy(sparse.data)

    @ti.kernel
    def dense_block(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            value = ti.cast(0.0, ti.f64)
            for k in range(n):
                value += dense[i, k] * inp[k, j]
            out[i, j] = value

    @ti.kernel
    def csr_block(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            value = ti.cast(0.0, ti.f64)
            for entry in range(indptr[i], indptr[i + 1]):
                value += data[entry] * inp[indices[entry], j]
            out[i, j] = value

    scalar, stencil_block = stencil_actions(n)
    start = make_start(n, b, 10)
    reference_solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=100, rtol=1e-8, atol=1e-10)
    reference_solver.set_operator(scalar)
    reference = snapshot(reference_solver, reference_solver.solve_device(start))
    assert reference["status"] == EigenStatus.CONVERGED
    np.testing.assert_allclose(
        reference["values"][:k], np.linalg.eigvalsh(matrix)[:k], rtol=0, atol=1e-8
    )
    for action in (dense_block, csr_block, stencil_block):
        solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=100, rtol=1e-8, atol=1e-10)
        solver.set_operator(action, block=True)
        # Same arithmetic per entry up to summation order of the user's action.
        assert_same_solve(snapshot(solver, solver.solve_device(start)), reference, atol=1e-12)


@pytest.mark.parametrize("form", ["block", "block_operator_only", "block_constraints_only"])
def test_projector_and_preconditioner_semantics_survive_block_registration(form):
    n, b, k = 30, 3, 2
    scalar, block = stencil_actions(n)
    projector, projector_block, jacobi, jacobi_block = mask_actions(n)
    start = make_start(n, b, 12)

    def solve(operator_block, constraints_block):
        solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=60, rtol=1e-9, atol=1e-11)
        solver.set_operator(block if operator_block else scalar, block=operator_block)
        solver.set_projector(
            projector_block if constraints_block else projector, block=constraints_block
        )
        solver.set_preconditioner(
            jacobi_block if constraints_block else jacobi, spd=True, block=constraints_block
        )
        return snapshot(solver, solver.solve_device(start))

    reference = solve(False, False)
    assert reference["status"] == EigenStatus.CONVERGED
    candidate = solve(form != "block_constraints_only", form != "block_operator_only")
    assert_same_solve(candidate, reference)
    # Pi A Pi on the free coordinates; fixed coordinates stay exactly zero.
    free = np.arange(n) % 5 != 0
    restricted = tridiagonal(n)[np.ix_(free, free)]
    np.testing.assert_allclose(
        candidate["values"][:k], np.linalg.eigvalsh(restricted)[:k], rtol=0, atol=1e-8
    )
    assert np.all(candidate["vectors"][~free] == 0.0)
    assert candidate["projector_count"] > 0 and candidate["preconditioner_count"] > 0


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_nonfinite_block_output_cannot_receive_certificate(invalid):
    n, b = 12, 2
    bad_value = ti.field(ti.f64, shape=())
    bad_value[None] = invalid

    @ti.kernel
    def action(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            out[i, j] = bad_value[None]

    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=2)
    solver.set_operator(action, block=True)
    result = solver.solve_device(make_start(n, b, 88))
    assert result.status[None] == EigenStatus.NONFINITE
    assert result.converged_count[None] == 0
    assert np.all(result.converged.to_numpy() == 0)


def test_alternating_solver_instances_share_no_state():
    n, b = 24, 2
    scalar, block = stencil_actions(n)
    projector, projector_block, _, _ = mask_actions(n, fixed_every=7)
    # Instances 0 and 2 solve the same problem from equal (distinct) start fields.
    starts = [make_start(n, b, seed) for seed in (3, 4, 3)]

    def build(action, block_form, constrained):
        solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=20, rtol=1e-9, atol=1e-11)
        solver.set_operator(action, block=block_form)
        if constrained:
            solver.set_projector(projector_block if block_form else projector, block=block_form)
        return solver

    # Two block instances share one callback object; a third uses scalar callbacks.
    solvers = [build(block, True, True), build(block, True, False)]
    solvers.append(build(scalar, False, True))
    assert solvers[0].block_input is not solvers[1].block_input
    assert solvers[2].block_input is None
    expected = []
    for start, solver in zip(starts, solvers):
        expected.append(snapshot(solver, solver.solve_device(start)))
    assert expected[0]["iterations"] > 0 and expected[0]["projector_count"] > 0
    assert_same_solve(expected[0], expected[2])  # identical problem, block vs scalar
    assert not np.allclose(expected[0]["values"], expected[1]["values"])
    for index in (1, 0, 2, 0, 1):
        solver = solvers[index]
        result = solver.solve_device(starts[index])
        assert_same_solve(snapshot(solver, result), expected[index])
    # A later solve on another instance never rewrites earlier result handles.
    for index, solver in enumerate(solvers):
        np.testing.assert_array_equal(solver.result.values.to_numpy(), expected[index]["values"])


def test_block_staging_is_counted_and_budgeted():
    n, b = 40, 2
    _, block = stencil_actions(n)
    scalar_bytes = LOBPCGSolver(n, nev=b, block_size=b).memory_bytes
    staging = 8 * n * 3 * b
    solver = LOBPCGSolver(n, nev=b, block_size=b, memory_budget_bytes=scalar_bytes)
    with pytest.raises(MemoryError):
        solver.set_operator(block, block=True)
    assert solver.operator is None and solver.block_input is None
    assert solver.allocation_manifest["block_staging_bytes"] == 0
    solver = LOBPCGSolver(n, nev=b, block_size=b)
    solver.set_operator(block, block=True)
    manifest = solver.allocation_manifest
    assert manifest["block_staging_bytes"] == staging
    assert solver.memory_bytes == manifest["total_bytes"] == scalar_bytes + staging
    assert manifest["total_bytes"] == manifest["floating_point_bytes"] + manifest["integer_bytes"]


def test_block_producer_solve_consumer_rejects_python_numerical_transfers(monkeypatch):
    n, b = 12, 2
    start = ti.field(ti.f64, shape=(n, b))
    consumed = ti.field(ti.f64, shape=())

    @ti.kernel
    def producer():
        for i, j in start:
            start[i, j] = ti.sin(ti.cast((i + 1) * (j + 2), ti.f64))

    @ti.kernel
    def action(out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(n, columns):
            out[i, j] = ti.cast(i + 1, ti.f64) * inp[i, j]

    @ti.kernel
    def consumer(vectors: ti.template(), values: ti.template()):
        consumed[None] = 0.0
        for i, j in ti.ndrange(n, b):
            consumed[None] += vectors[i, j] ** 2 * values[j]

    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=80, rtol=1e-8, atol=1e-10)
    solver.set_operator(action, block=True)
    producer()
    warm = solver.solve_device(start)
    consumer(warm.vectors, warm.values)

    def forbidden(*args, **kwargs):
        raise AssertionError("host numerical field access during device interval")

    with monkeypatch.context() as guard:
        for name in ("__getitem__", "__setitem__", "to_numpy", "from_numpy"):
            guard.setattr(ScalarField, name, forbidden)
        producer()
        result = solver.solve_device(start)
        consumer(result.vectors, result.values)

    assert result.status[None] == EigenStatus.CONVERGED
    np.testing.assert_allclose(result.values.to_numpy()[:b], [1.0, 2.0], atol=1e-7)
    np.testing.assert_allclose(consumed[None], 3.0, atol=1e-7)


def exercise_device_interval(monkeypatch):
    n, b = 12, 2
    start = ti.field(ti.f64, shape=(n, b))
    consumed = ti.field(ti.f64, shape=())

    @ti.kernel
    def producer():
        for i, j in start:
            start[i, j] = ti.sin(ti.cast((i + 1) * (j + 2), ti.f64))

    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = ti.cast(i + 1, ti.f64) * inp[i]

    @ti.kernel
    def consumer(vectors: ti.template(), values: ti.template()):
        consumed[None] = 0.0
        for i, j in ti.ndrange(n, b):
            consumed[None] += vectors[i, j] ** 2 * values[j]

    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=80, rtol=1e-8, atol=1e-10)
    solver.set_operator(action)
    producer()
    warm = solver.solve_device(start)
    consumer(warm.vectors, warm.values)

    def forbidden(*args, **kwargs):
        raise AssertionError("host numerical field access during device interval")

    with monkeypatch.context() as guard:
        for name in ("__getitem__", "__setitem__", "to_numpy", "from_numpy"):
            guard.setattr(ScalarField, name, forbidden)
        guard.setattr(np.linalg, "eigh", forbidden)
        guard.setattr(np.linalg, "eigvalsh", forbidden)
        producer()
        result = solver.solve_device(start)
        consumer(result.vectors, result.values)

    assert result.status[None] == EigenStatus.CONVERGED
    np.testing.assert_allclose(result.values.to_numpy()[:b], [1.0, 2.0], atol=1e-7)
    assert np.isfinite(consumed[None])
    np.testing.assert_allclose(consumed[None], 3.0, atol=1e-7)


def test_producer_solve_consumer_rejects_python_numerical_transfers(monkeypatch):
    exercise_device_interval(monkeypatch)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("NW_EIG_CUDA_QUALIFY") != "1",
    reason="explicit CUDA qualification opt-in required",
)
def test_cuda_f64_device_interval_and_original_pairs(monkeypatch):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False)
    assert ti.lang.impl.current_cfg().arch == ti.cuda
    exercise_device_interval(monkeypatch)
