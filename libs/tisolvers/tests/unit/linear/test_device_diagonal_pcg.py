"""Physical residual checks and observation bounds for scalar diagonal PCG."""

import math

import numpy as np
import pytest
import taichi as ti
from taichi.lang import impl
from taichi.lang.field import ScalarField

from tisolvers.linear import CGPCGSolver, DiagonalPreconditioner, LayoutSpec, PreconditionerBase

_TRI = 4 * np.eye(3) - np.eye(3, k=-1) - np.eye(3, k=1)
_RHS = np.array([1.0, 2.0, 4.0])


def _problem(matrix=_TRI, diagonal=None, *, enabled=True, replace=0):
    n = matrix.shape[0]
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    solver = CGPCGSolver(
        layout,
        dtype=ti.f64,
        residual_replace_period=replace,
        recurrence_backend="auto" if enabled else "host",
    )
    if enabled:
        solver.enable_device_diagonal_pcg()
    data = ti.field(ti.f64, shape=(n, n))
    data.from_numpy(matrix)
    b = ti.field(ti.f64, shape=n)
    x = ti.field(ti.f64, shape=n)
    diag = ti.field(ti.f64, shape=n)
    diag.from_numpy(np.diag(matrix).copy() if diagonal is None else np.asarray(diagonal))

    @ti.kernel
    def apply(out: ti.template(), field: ti.template()):
        for i in range(n):
            value = 0.0
            for j in range(n):
                value += data[i, j] * field[j]
            out[i] = value

    solver.set_operator(apply)
    return solver, b, x, DiagonalPreconditioner(layout, diag)


def _counted_solve(solver, b, x, monkeypatch, **options):
    scalar_reads = []
    read = ScalarField.__getitem__

    def observe(field, key):
        assert field is solver.dot_acc
        scalar_reads.append(field)
        return read(field, key)

    def forbid(*args, **kwargs):
        pytest.fail("A warmed solve unexpectedly accessed host field data or synchronized")

    with monkeypatch.context() as observe_solve:
        observe_solve.setattr(ScalarField, "__getitem__", observe)
        for method in ("__setitem__", "to_numpy", "from_numpy"):
            observe_solve.setattr(ScalarField, method, forbid)
        observe_solve.setattr(type(impl.get_runtime()), "sync", forbid)
        result = solver.solve(b, x, **options)
    return result, len(scalar_reads)


def test_matched_cg_and_device_pcg_use_the_same_observations(monkeypatch):
    runtime = impl.get_runtime()
    outcomes = {}
    for mode in ("cg", "pcg", "device_pcg"):
        solver, b, x, diagonal = _problem(enabled=mode == "device_pcg")
        b.from_numpy(_RHS)
        options = {"precond": None if mode == "cg" else diagonal, "rtol": 1e-12, "atol": 1e-12}
        solver.solve(b, x, **options)
        x.fill(0.0)
        trees = runtime.prog.get_snode_tree_size()
        (info, it, rnorm), reads = _counted_solve(solver, b, x, monkeypatch, **options)
        assert (info, it) == (0, 3)
        assert rnorm == pytest.approx(np.linalg.norm(_RHS - _TRI @ x.to_numpy()), abs=2e-15)
        np.testing.assert_allclose(
            x.to_numpy(), np.linalg.solve(_TRI, _RHS), atol=1e-12, rtol=1e-12
        )
        if mode == "device_pcg":
            solver.enable_device_diagonal_pcg()
            assert runtime.prog.get_snode_tree_size() == trees
            # Test-only field downloads can materialize Taichi's copy helpers.
            x.fill(0.0)
            compiled = runtime.get_num_compiled_functions()
            _counted_solve(solver, b, x, monkeypatch, **options)
            assert runtime.get_num_compiled_functions() == compiled
        outcomes[mode] = reads
    assert outcomes == {"cg": 9, "pcg": 12, "device_pcg": 9}


def test_device_diagonal_pcg_uses_diagonal_and_replaces_physical_residual(monkeypatch):
    matrix = _TRI + np.diag([0.0, 8.0, 40.0])
    solver, b, x, diagonal = _problem(matrix, replace=2)
    b.from_numpy(_RHS)
    options = {"precond": diagonal, "rtol": 1e-12, "atol": 1e-13}
    solver.solve(b, x, **options)
    x.fill(0)
    (info, it, rnorm), reads = _counted_solve(solver, b, x, monkeypatch, **options)
    assert info == 0 and it > 2
    physical = np.linalg.norm(_RHS - matrix @ x.to_numpy())
    assert physical <= 1e-12 * np.linalg.norm(_RHS)
    assert rnorm == pytest.approx(physical, abs=2e-15)
    assert reads == 2 + 2 * it + it // 2 + (it % 2 != 0)

    x.fill(0)
    (info, it, _), reads = _counted_solve(solver, b, x, monkeypatch, maxiter=1, **options)
    assert (info, it, reads) == (1, 1, 4)
    z = _RHS / np.diag(matrix)
    expected = (_RHS @ z) / (z @ matrix @ z) * z
    np.testing.assert_allclose(x.to_numpy(), expected, atol=1e-14, rtol=1e-14)


def test_device_diagonal_pcg_verifies_an_estimated_convergence(monkeypatch):
    solver, b, x, diagonal = _problem()
    b.from_numpy(_RHS)
    observe = solver._observe_device_pcg_residual
    measured = []

    def simulate_residual_drift(precond):
        observation = observe(precond)
        measured.append(observation)
        if len(measured) == 1:
            return 0.0, False
        return observation

    monkeypatch.setattr(solver, "_observe_device_pcg_residual", simulate_residual_drift)
    info, it, rnorm = solver.solve(b, x, rtol=1e-12, atol=1e-12, maxiter=1, precond=diagonal)
    assert (info, it) == (1, 1)
    assert len(measured) == 2
    physical = np.linalg.norm(_RHS - _TRI @ x.to_numpy())
    assert physical > 1e-12 * np.linalg.norm(_RHS)
    assert rnorm == pytest.approx(physical, abs=2e-15)


def test_device_diagonal_pcg_rejects_bad_diagonals_at_existing_curvature_read(monkeypatch):
    solver, b, x, diagonal = _problem()
    b.from_numpy(_RHS)
    solver.solve(b, x, precond=diagonal)
    for invalid in (0.0, -1.0, np.nan, np.inf, -np.inf):
        diagonal.diag.from_numpy(np.array([4.0, invalid, 4.0]))
        x.fill(0.0)
        (info, it, rnorm), reads = _counted_solve(solver, b, x, monkeypatch, precond=diagonal)
        assert (info, it, reads) == (2, 0, 3)
        assert rnorm == pytest.approx(np.linalg.norm(_RHS))
        np.testing.assert_array_equal(x.to_numpy(), 0.0)


def test_device_diagonal_pcg_preserves_finite_residual_on_rho_overflow(monkeypatch):
    # The first step is finite and the SPD coupling increases the residual.
    # Its squared norm fits in f64, while its preconditioned dot overflows.
    matrix = np.array([[1.0, 1e149], [1e149, 1e300]])
    solver, b, x, diagonal = _problem(matrix, np.array([1.0, 1e-12]))
    b.from_numpy(np.array([1.0, 0.0]))
    options = {"precond": diagonal, "rtol": 1e-12, "atol": 1e-12}
    solver.solve(b, x, **options)
    x.fill(0.0)

    (info, iterations, residual), reads = _counted_solve(solver, b, x, monkeypatch, **options)

    assert (info, iterations, reads) == (2, 1, 4)
    assert residual == pytest.approx(1e149)
    np.testing.assert_array_equal(x.to_numpy(), [1.0, 0.0])


@pytest.mark.parametrize("scale", [-1.0, 0.0, np.finfo(np.float64).max])
def test_device_diagonal_pcg_rejects_nonpositive_or_nonfinite_curvature(scale):
    solver, b, x, diagonal = _problem(scale * np.eye(3), np.ones(3))
    b.from_numpy(_RHS)
    assert solver.solve(b, x, precond=diagonal)[:2] == (2, 0)
    np.testing.assert_array_equal(x.to_numpy(), 0.0)


def test_device_diagonal_pcg_exact_initial_residual_does_not_apply_diagonal(monkeypatch):
    solver, b, x, diagonal = _problem(diagonal=np.full(3, np.nan))
    for solution in (np.zeros(3), np.array([1.0, 2.0, 3.0])):
        b.from_numpy(_TRI @ solution)
        x.from_numpy(solution)
        (info, it, rnorm), reads = _counted_solve(solver, b, x, monkeypatch, precond=diagonal)
        assert (info, it, rnorm, reads) == (0, 0, 0.0, 2)
        np.testing.assert_array_equal(x.to_numpy(), solution)


def test_device_diagonal_pcg_workspace_and_supported_types_are_explicit():
    scalar = LayoutSpec(ndim=1, dims=(3,), kind="scalar")
    vector = LayoutSpec(ndim=1, dims=(3,), kind="vector", vec_dim=2)
    for layout, dtype, mode in (
        (scalar, ti.f32, "kahan"),
        (scalar, ti.f64, "pairwise"),
        (vector, ti.f64, "kahan"),
    ):
        solver = CGPCGSolver(layout, dtype=dtype, reduction_mode=mode)
        with pytest.raises(ValueError, match="scalar f64 layout and Kahan"):
            solver.enable_device_diagonal_pcg()
        assert solver.z is None
    solver, b, x, _ = _problem(enabled=False)
    assert solver.solve(b, x) == (0, 0, 0.0)
    with pytest.raises(RuntimeError, match="before the first solve"):
        solver.enable_device_diagonal_pcg()
    assert solver.z is None

    solver, b, x, diagonal = _problem()
    with pytest.raises(ValueError, match="matching positive f64 diagonal"):
        solver.solve(b, x, precond=PreconditionerBase())
    b.from_numpy(_RHS)
    info, it, rnorm = solver.solve(b, x, maxiter=0, precond=diagonal)
    assert (info, it) == (1, 0) and math.isfinite(rnorm)
