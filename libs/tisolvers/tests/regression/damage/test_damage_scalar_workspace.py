"""Repeated solves on one FISTA or PDAS-CG instance allocate no new Taichi fields, including
projected-gradient checks every iteration (issue #259).
"""

import numpy as np
import taichi as ti

from tisolvers.damage import DamageLayout, FISTASolver, PDASCGSolver


@ti.data_oriented
class _TinyLaplacian1D:
    def __init__(self, n: int = 8):
        self.n = n
        self.h = 1.0 / (n - 1)
        self.d = ti.field(dtype=ti.f32, shape=n)
        self.d_old = ti.field(dtype=ti.f32, shape=n)
        self.rhs = ti.field(dtype=ti.f32, shape=n)

    @ti.kernel
    def apply_A(self, y: ti.template(), x: ti.template()):
        h2 = self.h * self.h
        for i in range(self.n):
            if i == 0 or i == self.n - 1:
                y[i] = x[i]
            else:
                lap = (x[i - 1] - 2.0 * x[i] + x[i + 1]) / h2
                y[i] = -lap + x[i]

    def reset(self):
        coords = np.linspace(0.0, 1.0, self.n, dtype=np.float32)
        self.rhs.from_numpy(np.sin(np.pi * coords).astype(np.float32))
        self.d_old.from_numpy(np.zeros(self.n, dtype=np.float32))
        self.d.from_numpy(np.full(self.n, 0.25, dtype=np.float32))


def test_fista_reuses_scalar_workspace_across_solves():
    problem = _TinyLaplacian1D()
    layout = DamageLayout(ndim=1, dims=(problem.n,), kind="scalar")
    solver = FISTASolver(layout, dtype=ti.f32)
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    scratch_ids = (
        id(solver._step_scalar),
        id(solver._ub_scalar),
        id(solver._eps_scalar),
        id(solver._violation_count),
        id(solver._momentum_coef),
    )

    for _ in range(25):
        problem.reset()
        result = solver.solve(problem.d, problem.d_old, max_iter=5, tol=1e-4, verbose=0)
        assert result["iterations"] >= 1
        assert (
            id(solver._step_scalar),
            id(solver._ub_scalar),
            id(solver._eps_scalar),
            id(solver._violation_count),
            id(solver._momentum_coef),
        ) == scratch_ids


def test_pdas_reuses_scalar_workspace_across_solves():
    problem = _TinyLaplacian1D()
    layout = DamageLayout(ndim=1, dims=(problem.n,), kind="scalar")
    solver = PDASCGSolver(layout, dtype=ti.f32)
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    scratch_ids = (
        id(solver._step_scalar),
        id(solver._ub_scalar),
        id(solver._eps_scalar),
        id(solver._violation_count),
        id(solver.mask_old),
    )

    for _ in range(5):
        problem.reset()
        result = solver.solve(
            problem.d,
            problem.d_old,
            max_pdas_iter=3,
            max_cg_iter=10,
            tol_pdas=1e-4,
            tol_cg=1e-4,
            verbose=0,
        )
        assert result["iterations"] >= 1
        assert (
            id(solver._step_scalar),
            id(solver._ub_scalar),
            id(solver._eps_scalar),
            id(solver._violation_count),
            id(solver.mask_old),
        ) == scratch_ids


@ti.kernel
def _apply_identity(y: ti.template(), x: ti.template()):
    for I in ti.grouped(y):
        y[I] = x[I]


class TestFistaProjectedGradWorkspace:
    def test_fista_reuses_scalar_workspace_for_convergence_checks(self, monkeypatch):
        """Repeated ``check_interval=1`` solves must not allocate new fields."""
        n = 8
        d = ti.field(dtype=ti.f64, shape=n)
        d_old = ti.field(dtype=ti.f64, shape=n)
        rhs = ti.field(dtype=ti.f64, shape=n)

        for i in range(n):
            d[i] = 0.0
            d_old[i] = 0.0
            rhs[i] = 0.8

        layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
        solver = FISTASolver(layout, dtype=ti.f64)
        solver.set_operator(_apply_identity)
        solver.set_rhs(rhs)
        solver.finalize()

        warmup = solver.solve(
            d,
            d_old,
            lipschitz=2.0,
            max_iter=4,
            tol=1e-30,
            check_interval=1,
            verbose=0,
        )
        assert warmup["iterations"] == 4

        for i in range(n):
            d[i] = 0.0

        def _fail_ti_field(*args, **kwargs):
            raise AssertionError(
                "FISTASolver.solve() allocated a new ti.field at runtime; "
                "repeated solves must reuse the scalar workspace"
            )

        monkeypatch.setattr(ti, "field", _fail_ti_field)

        result = solver.solve(
            d,
            d_old,
            lipschitz=2.0,
            max_iter=4,
            tol=1e-30,
            check_interval=1,
            verbose=0,
        )

        assert result["iterations"] == 4
        assert result["converged"] is False
        assert result["residual_norm"] > 0.0

    def test_fista_reuses_scalar_workspace_with_auto_lipschitz(self, monkeypatch):
        """Repeated auto-Lipschitz solves must not allocate new fields."""
        n = 8
        d = ti.field(dtype=ti.f64, shape=n)
        d_old = ti.field(dtype=ti.f64, shape=n)
        rhs = ti.field(dtype=ti.f64, shape=n)

        for i in range(n):
            d[i] = 0.5
            d_old[i] = 0.0
            rhs[i] = 0.8

        layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
        solver = FISTASolver(layout, dtype=ti.f64)
        solver.set_operator(_apply_identity)
        solver.set_rhs(rhs)
        solver.finalize()

        warmup = solver.solve(
            d,
            d_old,
            lipschitz=None,
            max_iter=4,
            tol=1e-30,
            check_interval=1,
            verbose=0,
        )
        assert warmup["lipschitz_clamped"] is False
        assert warmup["lipschitz"] > 0.1

        for i in range(n):
            d[i] = 0.5

        def _fail_ti_field(*args, **kwargs):
            raise AssertionError(
                "FISTASolver.solve(lipschitz=None) allocated a new ti.field at runtime; "
                "auto-Lipschitz solves must reuse the scalar workspace too"
            )

        monkeypatch.setattr(ti, "field", _fail_ti_field)

        result = solver.solve(
            d,
            d_old,
            lipschitz=None,
            max_iter=4,
            tol=1e-30,
            check_interval=1,
            verbose=0,
        )

        assert result["lipschitz_clamped"] is False
        assert result["lipschitz"] > 0.1
        assert result["iterations"] == 4
        assert result["converged"] is False
        assert result["residual_norm"] > 0.0
