"""``ArcLengthSolver`` inner Krylov restart: cycles above 100, the default basis, and
restart escalation after an iteration cap.

The tangent is the cyclic shift ``(S v)_i = v_{i-1 mod n}``: its eigenvalues are the
``n``-th roots of unity, and restarted GMRES with a cycle shorter than ``n`` makes no
progress on ``S x = e_0`` (the residual stays exactly 1), while a cycle of ``n``
converges in ``n`` iterations.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear import ArcLengthSolver, NonlinLayout

pytestmark = pytest.mark.filterwarnings("ignore:.*restart=.*:UserWarning")


def _shift(n, **kw):
    """R = S u - lam e_0, the path u(lam) = lam S^-1 e_0 = lam e_{n-1}."""
    kw.setdefault("psi", 1.0)
    kw.setdefault("predictor", "tangent")
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    solver = ArcLengthSolver(layout, **kw)
    u = solver.build_field("u")
    R = solver.build_field("R")
    solver.place_fields(u, R)
    solver.finalize()
    lam = solver.lam

    @ti.kernel
    def residual():
        for i in range(n):
            R[i] = u[(i + n - 1) % n]
        R[0] -= lam[None]

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in range(n):
            out[i] = v[(i + n - 1) % n]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        for i in out:
            out[i] = 0.0
        out[0] = -1.0

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_load_derivative(dR_dlam)
    u.fill(0.0)
    return solver, u, R


def _run(solver, u, R, steps=3):
    return solver.solve(u, R, lam0=0.0, ds0=0.1, max_steps=steps, tol=1e-9, history="full")


def _on_path(u, lam):
    expected = np.zeros(u.shape[0])
    expected[-1] = lam
    np.testing.assert_allclose(u.to_numpy(), expected, atol=1e-8)


class TestDefaults:
    @pytest.mark.parametrize("method", ["gmres", "fgmres"])
    def test_default_basis_equals_cycle(self, method):
        layout = NonlinLayout(ndim=1, dims=(8,), kind="scalar")
        solver = ArcLengthSolver(layout, method=method, name=f"arc_def_{method}")
        assert solver.krylov_restart == solver.krylov_restart_max == 30
        assert solver.linear_solver.restart == solver.linear_solver._max_restart == 30
        assert not solver.linear_solver.can_escalate_restart()

    @pytest.mark.parametrize("method", ["gmres", "fgmres"])
    def test_cycle_above_100_is_honoured(self, method):
        layout = NonlinLayout(ndim=1, dims=(8,), kind="scalar")
        solver = ArcLengthSolver(
            layout, method=method, krylov_restart=150, krylov_restart_max=300, name="arc_big"
        )
        assert solver.linear_solver.restart == 150
        assert solver.linear_solver._max_restart == 300

    def test_short_cycle_without_capacity_fails_and_is_reported(self):
        solver, u, R = _shift(
            40, krylov_restart=20, krylov_maxiter=100, reject_inner_failures=True, name="arc_s20"
        )
        result = _run(solver, u, R)
        assert result["status"] == "failed"
        assert "inner_solve" in result["reason"]
        assert result["restart_escalations"] == 0
        assert result["effective_restart"] == 20
        assert result["history"][-1]["krylov_failures"] > 0

    def test_failure_counted_without_reject_inner_failures(self):
        solver, u, R = _shift(40, krylov_restart=20, krylov_maxiter=60, name="arc_s20_keep")
        rec = solver.step(u, R, 0.1, tol=1e-9, step_idx=0)
        assert rec["krylov_failures"] > 0


class TestEscalation:
    def test_stalled_cycle_widens_and_converges(self):
        solver, u, R = _shift(
            40,
            krylov_restart=20,
            krylov_restart_max=40,
            krylov_maxiter=100,
            reject_inner_failures=True,
            name="arc_esc40",
        )
        result = _run(solver, u, R)
        assert result["status"] == "max_steps", result["reason"]
        # The first solve stalls at 20, is repeated at 40 and the wider cycle is kept.
        assert result["restart_escalations"] == 1
        assert result["effective_restart"] == 40
        assert all(rec["krylov_failures"] == 0 for rec in result["history"])
        # The failed attempt's 100 iterations are counted with the converged solves.
        assert result["total_krylov_iters"] >= 100 + 40
        _on_path(u, result["lam"])

    def test_escalation_beyond_100(self):
        n = 120
        solver, u, R = _shift(
            n,
            krylov_restart=20,
            krylov_restart_max=150,
            krylov_maxiter=160,
            reject_inner_failures=True,
            name="arc_esc150",
        )
        result = _run(solver, u, R, steps=2)
        assert result["status"] == "max_steps", result["reason"]
        # 20 -> 40 -> 80 -> 150 (the capacity).
        assert result["restart_escalations"] == 3
        assert result["effective_restart"] == 150
        _on_path(u, result["lam"])

    def test_capacity_too_small_still_fails(self):
        solver, u, R = _shift(
            40,
            krylov_restart=10,
            krylov_restart_max=20,
            krylov_maxiter=60,
            reject_inner_failures=True,
            name="arc_esc_short",
        )
        result = _run(solver, u, R)
        assert result["status"] == "failed"
        assert "inner_solve" in result["reason"]
        assert result["restart_escalations"] == 1
        assert result["effective_restart"] == 20
        rec = result["history"][-1]
        assert rec["krylov_failures"] > 0
        # Both attempts of the failing solve are counted.
        assert rec["krylov_iters"] >= 2 * 60

    def test_solve_resets_the_cycle(self):
        solver, u, R = _shift(
            40,
            krylov_restart=20,
            krylov_restart_max=40,
            krylov_maxiter=100,
            reject_inner_failures=True,
            name="arc_esc_reset",
        )
        first = _run(solver, u, R, steps=1)
        assert solver.linear_solver.restart == 40
        u.fill(0.0)
        second = _run(solver, u, R, steps=1)
        assert first["restart_escalations"] == second["restart_escalations"] == 1
        assert first["total_krylov_iters"] == second["total_krylov_iters"]

    def test_converging_solves_do_not_escalate(self):
        solver, u, R = _shift(
            40,
            krylov_restart=40,
            krylov_restart_max=80,
            krylov_maxiter=100,
            reject_inner_failures=True,
            name="arc_noesc",
        )
        result = _run(solver, u, R)
        assert result["status"] == "max_steps"
        assert result["restart_escalations"] == 0
        assert result["effective_restart"] == 40


class TestValidation:
    def test_capacity_below_cycle(self):
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        with pytest.raises(ValueError, match="krylov_restart_max"):
            ArcLengthSolver(layout, krylov_restart=30, krylov_restart_max=20)

    @pytest.mark.parametrize("method", ["bicgstab", "cg"])
    def test_capacity_refused_without_restart(self, method):
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        with pytest.raises(ValueError, match="gmres"):
            ArcLengthSolver(layout, method=method, krylov_restart_max=60)

    def test_capacity_refused_with_supplied_solver(self):
        from tisolvers.linear.gmres import GMRESSolver

        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        inner = GMRESSolver(layout, restart=10)
        with pytest.raises(ValueError, match="supplied linear_solver"):
            ArcLengthSolver(layout, linear_solver=inner, krylov_restart_max=60)

    def test_non_restarted_methods_report_no_cycle(self):
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = ArcLengthSolver(layout, method="bicgstab", name="arc_bicg")
        assert not solver._can_escalate_restart()
