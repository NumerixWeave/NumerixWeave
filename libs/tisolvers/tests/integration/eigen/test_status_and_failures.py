"""LOBPCG terminal statuses: non-finite and invalid inputs never certify, budgets exhaust and reset cleanly, projectors exclude null modes, and opt-in status polling returns the fixed-schedule result."""

import math

import numpy as np
import pytest
import taichi as ti
from taichi.lang.field import ScalarField

from tisolvers.eigen import EigenStatus, LOBPCGSolver


def diagonal_action(n):
    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = ti.cast(i, ti.f64) * inp[i]

    return action


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_nonfinite_operator_output_cannot_receive_residual_certificate(invalid):
    n, b = 12, 2
    bad_value = ti.field(ti.f64, shape=())
    bad_value[None] = invalid

    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = bad_value[None]

    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(88).normal(size=(n, b)))
    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=2)
    solver.set_operator(action)
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.NONFINITE
    assert result.converged_count[None] == 0
    assert np.all(result.converged.to_numpy()[:b] == 0)


@pytest.mark.parametrize("fill", [0.0, np.nan, np.inf])
def test_invalid_start_never_reports_converged(fill):
    n, b = 12, 2
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.full((n, b), fill))
    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=2)
    solver.set_operator(diagonal_action(n))
    result = solver.solve_device(start)
    expected = EigenStatus.RANK_BREAKDOWN if fill == 0 else EigenStatus.NONFINITE
    assert result.status[None] == expected
    assert result.converged_count[None] == 0


def test_zero_budget_reports_exhaustion_and_reset_allows_new_solve():
    n, b = 12, 2
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(30).normal(size=(n, b)))
    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=0, rtol=1e-8, atol=1e-10)
    solver.set_operator(diagonal_action(n))
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.MAXITER
    assert result.converged_count[None] < b
    # An invariant start converges at initialization even with no iterative budget.
    exact = np.zeros((n, b))
    exact[0, 0] = exact[1, 1] = 1.0
    start.from_numpy(exact)
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.CONVERGED
    np.testing.assert_allclose(result.values.to_numpy()[:b], [0.0, 1.0], atol=1e-12)
    assert np.all(result.converged.to_numpy()[:b] == 1)


def test_duplicate_start_breakdown_then_exact_start_resets_failure_and_masks():
    n, b = 12, 2
    start = ti.field(ti.f64, shape=(n, b))
    duplicated = np.ones((n, b))
    start.from_numpy(duplicated)
    solver = LOBPCGSolver(n, nev=b, block_size=b, maxiter=0, rtol=1e-8, atol=1e-10)
    solver.set_operator(diagonal_action(n))
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.RANK_BREAKDOWN
    assert result.converged_count[None] == 0
    assert np.all(result.converged.to_numpy() == 0)
    exact = np.zeros((n, b))
    exact[0, 0] = exact[1, 1] = 1.0
    start.from_numpy(exact)
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.CONVERGED
    assert result.converged_count[None] == b
    assert np.all(result.converged.to_numpy() == 1)
    np.testing.assert_allclose(result.values.to_numpy(), [0.0, 1.0], atol=1e-12)


def test_projector_excludes_constant_null_mode_of_periodic_laplacian():
    n, b, k = 12, 3, 2
    matrix = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    matrix[0, -1] = matrix[-1, 0] = -1.0

    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(n):
            out[i] = 2.0 * inp[i] - inp[(i + n - 1) % n] - inp[(i + 1) % n]

    @ti.kernel
    def projector(out: ti.template(), inp: ti.template()):
        mean = ti.cast(0.0, ti.f64)
        for i in range(n):
            mean += inp[i] / n
        for i in range(n):
            out[i] = inp[i] - mean

    solver = LOBPCGSolver(n, nev=k, block_size=b, maxiter=100, rtol=1e-8, atol=1e-10)
    solver.set_operator(action)
    solver.set_projector(projector)
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(45).normal(size=(n, b)))
    result = solver.solve_device(start)
    assert result.status[None] == EigenStatus.CONVERGED
    values = result.values.to_numpy()[:k]
    vectors = result.vectors.to_numpy()[:, :k]
    expected = np.repeat(2 - 2 * np.cos(2 * np.pi / n), k)
    np.testing.assert_allclose(values, expected, atol=1e-8)
    np.testing.assert_allclose(np.sum(vectors, axis=0), 0.0, atol=1e-10)
    assert np.max(np.linalg.norm(matrix @ vectors - vectors * values, axis=0)) < 1e-7


RESULT_FIELDS = (
    "vectors",
    "values",
    "residuals",
    "normalized_residuals",
    "converged",
    "status",
    "converged_count",
    "iterations",
    "orthogonality",
    "b_orthogonality",
)


def diagonal_operator(diagonal):
    storage = ti.field(ti.f64, shape=len(diagonal))
    storage.from_numpy(np.asarray(diagonal, dtype=np.float64))

    @ti.kernel
    def action(out: ti.template(), inp: ti.template()):
        for i in range(storage.shape[0]):
            out[i] = storage[i] * inp[i]

    return action, storage


def separated(n=48, b=3):
    values = np.linspace(100.0, 200.0, n)
    values[:b] = np.arange(1.0, b + 1)
    return values


def configure(case, **options):
    """Small cases; every operator and projector is deterministic on CPU."""
    if case == "plain":
        action, _ = diagonal_operator(separated())
        solver = LOBPCGSolver(48, nev=2, block_size=3, maxiter=60, rtol=1e-8, atol=1e-10, **options)
        solver.set_operator(action)
        return solver, 48, 3, 11
    if case == "preconditioned":
        diagonal = separated()
        action, _ = diagonal_operator(diagonal)
        inverse, _ = diagonal_operator(1.0 / diagonal)
        solver = LOBPCGSolver(48, nev=2, block_size=3, maxiter=60, rtol=1e-8, atol=1e-10, **options)
        solver.set_operator(action)
        solver.set_preconditioner(inverse, spd=True)
        return solver, 48, 3, 12
    if case == "projected":
        n = 12

        @ti.kernel
        def periodic(out: ti.template(), inp: ti.template()):
            for i in range(n):
                out[i] = 2.0 * inp[i] - inp[(i + n - 1) % n] - inp[(i + 1) % n]

        @ti.kernel
        def remove_mean(out: ti.template(), inp: ti.template()):
            mean = ti.cast(0.0, ti.f64)
            ti.loop_config(serialize=True)
            for i in range(n):
                mean += inp[i] / n
            for i in range(n):
                out[i] = inp[i] - mean

        solver = LOBPCGSolver(n, nev=2, block_size=3, maxiter=100, rtol=1e-8, atol=1e-10, **options)
        solver.set_operator(periodic)
        solver.set_projector(remove_mean)
        return solver, n, 3, 45
    if case == "metric":
        # Pencil (diag(separated), diag(m)): eigenvalues separated / m.
        action, _ = diagonal_operator(separated())
        metric, _ = diagonal_operator(np.linspace(1.0, 2.0, 48))
        solver = LOBPCGSolver(48, nev=2, block_size=3, maxiter=60, rtol=1e-8, atol=1e-10, **options)
        solver.set_operator(action)
        solver.set_metric(metric)
        return solver, 48, 3, 13
    if case == "exhausted":
        action, _ = diagonal_operator(np.geomspace(1.0, 100.0, 24))
        solver = LOBPCGSolver(24, nev=2, block_size=2, maxiter=5, rtol=1e-12, atol=1e-14, **options)
        solver.set_operator(action)
        return solver, 24, 2, 74
    if case == "nonfinite":
        invalid = ti.field(ti.f64, shape=())
        invalid[None] = np.nan

        @ti.kernel
        def action(out: ti.template(), inp: ti.template()):
            for i in range(12):
                out[i] = invalid[None]

        solver = LOBPCGSolver(12, nev=2, block_size=2, maxiter=10, **options)
        solver.set_operator(action)
        return solver, 12, 2, 88
    raise ValueError(case)


def solve(case, **options):
    solver, n, b, seed = configure(case, **options)
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(seed).normal(size=(n, b)))
    result = solver.solve_device(start)
    return solver, {name: getattr(result, name).to_numpy() for name in RESULT_FIELDS}


def assert_identical(left, right):
    for name in RESULT_FIELDS:
        np.testing.assert_array_equal(left[name], right[name], err_msg=name)


CASES = ["plain", "preconditioned", "projected", "metric", "exhausted", "nonfinite"]


@pytest.mark.parametrize("poll_interval", [1, 4])
@pytest.mark.parametrize("case", CASES)
def test_status_poll_returns_the_fixed_schedule_result(case, poll_interval):
    fixed_solver, fixed = solve(case)
    fixed_report = fixed_solver.read_diagnostics()
    assert fixed_report["status_polls"] == 0
    assert fixed_report["scheduled_iterations"] == fixed_solver.maxiter
    polled_solver, polled = solve(case, poll_interval=poll_interval)
    assert_identical(fixed, polled)
    report = polled_solver.read_diagnostics()
    scheduled, maxiter = report["scheduled_iterations"], polled_solver.maxiter
    status = int(polled["status"])
    if status == EigenStatus.MAXITER:
        assert scheduled == maxiter
        assert report["status_polls"] == math.ceil(maxiter / poll_interval)
    else:
        # The first poll at or after the terminal iteration stops the schedule.
        terminal = int(polled["iterations"])
        assert scheduled == min(maxiter, poll_interval * math.ceil(terminal / poll_interval))
        assert scheduled < maxiter
        assert report["status_polls"] == scheduled // poll_interval + 1
        assert report["operator_count"] < fixed_report["operator_count"]
    if case == "nonfinite":
        assert status == EigenStatus.NONFINITE and scheduled == 0


@pytest.mark.parametrize("case", ["plain", "preconditioned", "projected", "metric"])
def test_terminal_state_is_independent_of_remaining_budget(case):
    long_solver, long = solve(case)
    assert int(long["status"]) == EigenStatus.CONVERGED
    used = int(long["iterations"])
    assert used < long_solver.maxiter
    short_solver, _, _, _ = configure(case)
    short_solver.maxiter = used
    n, b = short_solver.n, short_solver.b
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(configure(case)[3]).normal(size=(n, b)))
    result = short_solver.solve_device(start)
    assert_identical(long, {name: getattr(result, name).to_numpy() for name in RESULT_FIELDS})


@pytest.mark.parametrize("poll_interval", [None, 2])
def test_status_poll_is_the_only_host_read(monkeypatch, poll_interval):
    solver, n, b, seed = configure("plain", poll_interval=poll_interval)
    start = ti.field(ti.f64, shape=(n, b))
    start.from_numpy(np.random.default_rng(seed).normal(size=(n, b)))
    solver.solve_device(start)  # compile outside the guarded interval
    reads = []
    original = ScalarField.__getitem__

    def recorded(field, key):
        reads.append(field)
        return original(field, key)

    def forbidden(*args, **kwargs):
        raise AssertionError("numerical host transfer during device interval")

    with monkeypatch.context() as guard:
        guard.setattr(ScalarField, "__getitem__", recorded)
        for name in ("__setitem__", "to_numpy", "from_numpy"):
            guard.setattr(ScalarField, name, forbidden)
        result = solver.solve_device(start)
    assert all(field is solver.status for field in reads)
    assert len(reads) == solver.status_polls
    assert (len(reads) > 0) == (poll_interval is not None)
    assert result.status[None] == EigenStatus.CONVERGED


def test_fused_certificate_matches_independent_host_recomputation():
    diagonal = np.geomspace(1.0, 100.0, 24)
    solver, results = solve("exhausted")
    assert int(results["status"]) == EigenStatus.MAXITER
    vectors, values = results["vectors"], results["values"]
    images = diagonal[:, None] * vectors
    np.testing.assert_allclose(solver.AX.to_numpy(), images, rtol=1e-14, atol=0)
    residual = images - vectors * values
    np.testing.assert_allclose(solver.R.to_numpy(), residual, rtol=1e-12, atol=1e-15)
    norms = np.linalg.norm(residual, axis=0)
    np.testing.assert_allclose(results["residuals"], norms, rtol=1e-13)
    scale = np.linalg.norm(images, axis=0) + np.abs(values) * np.linalg.norm(vectors, axis=0)
    np.testing.assert_allclose(results["normalized_residuals"], norms / scale, rtol=1e-13)
    expected = (norms <= solver.atol + solver.rtol * scale).astype(np.int32)
    np.testing.assert_array_equal(results["converged"], expected)
    assert int(results["converged_count"]) == expected[: solver.nev].sum()
    gram = vectors.T @ vectors
    assert abs(results["orthogonality"] - np.abs(gram - np.eye(2)).max()) <= 1e-15
