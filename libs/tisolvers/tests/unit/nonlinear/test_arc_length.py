"""``ArcLengthSolver`` (Crisfield arc length) follows closed-form equilibrium paths through
snap-through and snap-back (the shallow-truss cubic, the unit circle, a linear SPD path),
with step controllers, history modes and a bounded host-transfer budget.
"""

import math
from itertools import pairwise

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear import (
    ArcLengthSolver,
    IterationCountController,
    IterationRatioController,
    NonlinLayout,
)

# ---------------------------------------------------------------------------
# Problem builders
# ---------------------------------------------------------------------------


def _cubic_truss(method="gmres", analytic=True, **kw):
    """R(u, lam) = 3u - u^3 - lam on one DOF (dimensionless von Mises truss)."""
    kw.setdefault("psi", 1.0)
    layout = NonlinLayout(ndim=1, dims=(1,), kind="scalar")
    solver = ArcLengthSolver(layout, method=method, **kw)
    u = solver.build_field("u")
    R = solver.build_field("R")
    solver.place_fields(u, R)
    solver.finalize()
    lam = solver.lam

    @ti.kernel
    def residual():
        for i in u:
            R[i] = 3.0 * u[i] - u[i] ** 3 - lam[None]

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in u:
            out[i] = (3.0 - 3.0 * u[i] ** 2) * v[i]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        for i in out:
            out[i] = -1.0

    @ti.kernel
    def monitor(out: ti.template()):
        out[None] = u[0]

    solver.set_residual(residual)
    if analytic:
        solver.set_jacobian_vector_product(jvp)
        solver.set_load_derivative(dR_dlam)
    solver.set_monitor(monitor)
    u.fill(0.0)
    return solver, u, R


def _circle(method="gmres", analytic=True, **kw):
    """R1 = u1^2 + lam^2 - 1, R2 = u2 - u1 lam (nonsymmetric Jacobian)."""
    kw.setdefault("psi", 1.0)
    layout = NonlinLayout(ndim=1, dims=(2,), kind="scalar")
    solver = ArcLengthSolver(layout, method=method, **kw)
    u = solver.build_field("u")
    R = solver.build_field("R")
    solver.place_fields(u, R)
    solver.finalize()
    lam = solver.lam

    @ti.kernel
    def residual():
        R[0] = u[0] ** 2 + lam[None] ** 2 - 1.0
        R[1] = u[1] - u[0] * lam[None]

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        # J = [[2 u1, 0], [-lam, 1]] -- nonsymmetric.
        out[0] = 2.0 * u[0] * v[0]
        out[1] = -lam[None] * v[0] + v[1]

    @ti.kernel
    def dR_dlam(out: ti.template()):
        out[0] = 2.0 * lam[None]
        out[1] = -u[0]

    @ti.kernel
    def monitor(out: ti.template()):
        out[None] = u[0]

    solver.set_residual(residual)
    if analytic:
        solver.set_jacobian_vector_product(jvp)
        solver.set_load_derivative(dR_dlam)
    solver.set_monitor(monitor)
    u.from_numpy(np.array([1.0, 0.0]))
    return solver, u, R


def _linear(n=16, method="gmres", **kw):
    """R = K u - lam P with K the SPD tridiagonal (2, -1) matrix and P = ones."""
    kw.setdefault("psi", 1.0)
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    solver = ArcLengthSolver(layout, method=method, **kw)
    u = solver.build_field("u")
    R = solver.build_field("R")
    solver.place_fields(u, R)
    solver.finalize()
    lam = solver.lam

    @ti.kernel
    def residual():
        for i in range(n):
            s = 2.0 * u[i]
            if i > 0:
                s -= u[i - 1]
            if i < n - 1:
                s -= u[i + 1]
            R[i] = s - lam[None]

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in range(n):
            s = 2.0 * v[i]
            if i > 0:
                s -= v[i - 1]
            if i < n - 1:
                s -= v[i + 1]
            out[i] = s

    @ti.kernel
    def dR_dlam(out: ti.template()):
        for i in out:
            out[i] = -1.0

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    solver.set_load_derivative(dR_dlam)
    u.fill(0.0)
    K = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    return solver, u, R, K


# ---------------------------------------------------------------------------
# 1. Analytic snap-through (von Mises truss cubic)
# ---------------------------------------------------------------------------


class TestSnapThrough:
    def test_path_matches_cubic_and_limit_point_detected(self):
        solver, u, R = _cubic_truss()
        result = solver.solve(
            u,
            R,
            lam0=0.0,
            ds0=0.05,
            ds_max=0.05,
            max_steps=200,
            lam_min=-1.0,
            tol=1e-12,
            tol_constraint=1e-12,
        )
        assert result["status"] == "lambda_bound", result["reason"]
        us = np.asarray(result["monitor_history"])
        lams = np.asarray(result["lam_history"])
        # Every accepted state lies on lambda = 3u - u^3 (f64 policy).
        np.testing.assert_allclose(lams, 3.0 * us - us**3, rtol=1e-10, atol=1e-10)
        # Monotone in u: the path was followed forwards through the fold.
        assert np.all(np.diff(us) > 0.0)
        assert lams.max() == pytest.approx(2.0, abs=5e-3)  # chord of ds=0.05 at the apex
        assert lams[-1] < -1.0
        # One limit point from the tangent-sign (det K) reversal, reported at
        # the first accepted state past it: the apex u = 1 is bracketed by
        # steps k-1 and k, and lambda there is within one chord of 2.
        assert len(result["limit_points"]) == 1
        k, lam_lp = result["limit_points"][0]
        assert us[k - 1] <= 1.0 <= us[k]
        assert us[k] - us[k - 1] <= 0.05 + 1e-12
        assert lam_lp == pytest.approx(2.0, abs=0.05)
        # Reported as one 'load' turning point and no snap-back.
        kinds = [tp["kind"] for tp in result["turning_points"]]
        assert kinds == ["load"]
        # Diagnostics present.
        assert result["total_krylov_iters"] > 0
        assert all(rec["corrector_iters"] <= 6 for rec in result["history"])

    def test_spherical_corrector_follows_same_path(self):
        solver, u, R = _cubic_truss(corrector="spherical")
        result = solver.solve(
            u,
            R,
            lam0=0.0,
            ds0=0.05,
            ds_max=0.05,
            max_steps=200,
            lam_min=-1.0,
            tol=1e-12,
            tol_constraint=1e-12,
            history="full",  # constraint_residual is a full-record key
        )
        assert result["status"] == "lambda_bound", result["reason"]
        us = np.asarray(result["monitor_history"])
        lams = np.asarray(result["lam_history"])
        np.testing.assert_allclose(lams, 3.0 * us - us**3, rtol=1e-10, atol=1e-10)
        assert np.all(np.diff(us) > 0.0)
        assert len(result["limit_points"]) == 1
        # With psi = 1 the spherical constraint holds to the tolerance at every step.
        for rec in result["history"]:
            assert abs(rec["constraint_residual"]) <= 1e-12 * rec["ds"] ** 2

    def test_finite_difference_fallbacks(self):
        # A forward-difference operator is accurate to ~eps, so the Krylov
        # target must not be tighter than that (see the class docstring).
        solver, u, R = _cubic_truss(analytic=False, krylov_rtol=1e-6)
        result = solver.solve(
            u,
            R,
            lam0=0.0,
            ds0=0.05,
            ds_max=0.1,
            max_steps=100,
            lam_min=-0.5,
        )
        assert result["status"] == "lambda_bound", result["reason"]
        us = np.asarray(result["monitor_history"])
        lams = np.asarray(result["lam_history"])
        np.testing.assert_allclose(lams, 3.0 * us - us**3, atol=1e-8)
        assert len(result["limit_points"]) == 1
        assert result["jvp_calls"] > 0 and result["load_derivative_calls"] > 0


# ---------------------------------------------------------------------------
# 2. Snap-back: lambda and u both reverse (unit circle), nonsymmetric Jacobian
# ---------------------------------------------------------------------------


class TestSnapBack:
    @pytest.mark.parametrize("method", ["gmres", "bicgstab"])
    def test_full_loop_with_load_and_displacement_turns(self, method):
        solver, u, R = _circle(method=method)
        result = solver.solve(
            u,
            R,
            lam0=0.0,
            ds0=0.1,
            ds_max=0.1,
            max_steps=95,
            tol=1e-12,
            tol_constraint=1e-12,
        )
        assert result["status"] == "max_steps", result["reason"]
        u1 = np.asarray(result["monitor_history"])
        lams = np.asarray(result["lam_history"])
        # On the circle (f64 policy).
        np.testing.assert_allclose(u1**2 + lams**2, 1.0, rtol=1e-10, atol=1e-10)
        # The chord of 0.1 is measured in (u1, u2, lambda) with u2 = u1 lambda,
        # so a step covers ~0.07-0.08 rad of the circle and 95 steps exceed
        # one revolution: the path visited every quadrant.
        assert lams.max() > 0.99 and lams.min() < -0.99
        assert u1.max() > 0.99 and u1.min() < -0.99
        # The path never retraces: consecutive chords always turn forwards.
        pts = np.stack([u1, lams], axis=1)
        d = np.diff(pts, axis=0)
        assert np.all(np.sum(d[1:] * d[:-1], axis=1) > 0.0)
        kinds = [tp["kind"] for tp in result["turning_points"]]
        assert kinds.count("load") >= 2  # lambda turns at u = 0 (twice per loop)
        assert kinds.count("displacement") >= 2  # u turns at lambda = 0 (snap-backs)
        lam_turns = [tp["lam"] for tp in result["turning_points"] if tp["kind"] == "load"]
        assert all(abs(abs(v) - 1.0) < 0.01 for v in lam_turns)
        disp_turns = [tp["lam"] for tp in result["turning_points"] if tp["kind"] == "displacement"]
        assert all(abs(v) < 0.11 for v in disp_turns)
        # Limit points (det K = 2 u1 sign change) at u1 = 0, i.e. lambda = +-1.
        assert len(result["limit_points"]) >= 2
        assert all(abs(abs(lam) - 1.0) < 0.01 for _, lam in result["limit_points"])

    def test_secant_predictor(self):
        solver, u, R = _circle(predictor="secant")
        result = solver.solve(u, R, lam0=0.0, ds0=0.1, ds_max=0.1, max_steps=95)
        lams = np.asarray(result["lam_history"])
        assert result["status"] == "max_steps"
        assert lams.max() > 0.99 and lams.min() < -0.99
        # Secant steps have no tangent sign; limit points are not claimed.
        assert result["limit_points"] == []
        assert [tp["kind"] for tp in result["turning_points"]].count("load") >= 2

    def test_matrix_free_nonsymmetric_finite_difference_gmres(self):
        """No user Jacobian at all: FD JVP + FD load derivative through GMRES."""
        solver, u, R = _circle(method="gmres", analytic=False, krylov_rtol=1e-6)
        result = solver.solve(u, R, lam0=0.0, ds0=0.1, ds_max=0.1, max_steps=50)
        assert result["status"] == "max_steps", result["reason"]
        u1 = np.asarray(result["monitor_history"])
        lams = np.asarray(result["lam_history"])
        np.testing.assert_allclose(u1**2 + lams**2, 1.0, atol=1e-8)
        # Past the lambda turn (u1 = 0) and through the snap-back (u1 = -1).
        assert lams.max() > 0.99 and lams.min() < -0.8
        assert u1.min() < -0.99
        assert "displacement" in [tp["kind"] for tp in result["turning_points"]]


# ---------------------------------------------------------------------------
# 3. Linear problem and the f64 tolerance policy
# ---------------------------------------------------------------------------


class TestLinear:
    def test_reproduces_linear_solution_with_constant_increments(self):
        n = 16
        solver, u, R, K = _linear(n=n)
        P = np.ones(n)
        uP = np.linalg.solve(K, P)
        result = solver.solve(u, R, lam0=0.0, ds0=0.5, ds_max=0.5, max_steps=10, tol=1e-13)
        assert result["status"] == "max_steps"
        lams = np.asarray(result["lam_history"])
        # Tangent predictor on a linear path: no correction needed, constant dlam.
        dlam_exact = 0.5 / np.sqrt(uP @ uP + 1.0)
        np.testing.assert_allclose(np.diff(lams), dlam_exact, rtol=1e-10)
        np.testing.assert_allclose(lams, dlam_exact * np.arange(1, 11), rtol=1e-10)
        np.testing.assert_allclose(u.to_numpy(), lams[-1] * uP, rtol=1e-10)
        np.testing.assert_allclose(result["u_norm_history"], lams * np.linalg.norm(uP), rtol=1e-10)
        assert result["limit_points"] == [] and result["turning_points"] == []
        assert all(rec["corrector_iters"] <= 1 for rec in result["history"])

    def test_cylindrical_constraint_psi_zero(self):
        n = 8
        solver, u, R, K = _linear(n=n, psi=0.0)
        uP = np.linalg.solve(K, np.ones(n))
        result = solver.solve(u, R, lam0=0.0, ds0=0.3, ds_max=0.3, max_steps=5, tol=1e-13)
        lams = np.asarray(result["lam_history"])
        # |du| = ds exactly per step when psi = 0.
        np.testing.assert_allclose(np.diff(lams), 0.3 / np.linalg.norm(uP), rtol=1e-10)
        np.testing.assert_allclose(u.to_numpy(), lams[-1] * uP, rtol=1e-10)

    def test_f64_tolerance_policy_defaults(self):
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        assert ArcLengthSolver(layout, dtype=ti.f64).krylov_rtol == 1e-10
        assert ArcLengthSolver(layout, dtype=ti.f32, name="arc32").krylov_rtol == 1e-5
        assert ArcLengthSolver(layout, krylov_rtol=1e-6, name="arc_custom").krylov_rtol == 1e-6

    def test_converged_residuals_respect_tolerances(self):
        solver, u, R, _ = _linear(n=8)
        result = solver.solve(
            u, R, lam0=0.0, ds0=0.2, max_steps=6, tol=1e-11, tol_constraint=1e-12, history="full"
        )
        for rec in result["history"]:
            assert rec["residual_norm"] <= 1e-11
            assert abs(rec["constraint_residual"]) <= 1e-12 * rec["ds"] ** 2


# ---------------------------------------------------------------------------
# 4. Step control, stop criteria and diagnostics
# ---------------------------------------------------------------------------


class TestStepControl:
    def test_growth_and_cap(self):
        solver, u, R, _ = _linear(n=8, ds_growth=2.0, target_corrector_iters=5)
        result = solver.solve(u, R, lam0=0.0, ds0=0.1, ds_max=0.35, max_steps=5)
        ds = [rec["ds"] for rec in result["history"]]
        np.testing.assert_allclose(ds, [0.1, 0.2, 0.35, 0.35, 0.35])

    def test_cutback_then_recovery_and_failure(self):
        # Two corrector iterations are not enough for a ds = 1 chord on the
        # truss cubic; the step must cut back, then succeed with a shorter one.
        solver, u, R = _cubic_truss(max_corrector_iters=2, max_cutbacks=8, ds_growth=1.0)
        result = solver.solve(u, R, lam0=0.0, ds0=1.0, max_steps=3, tol=1e-8)
        assert result["status"] == "max_steps", result["reason"]
        assert result["history"][0]["cutbacks"] >= 1
        assert result["total_cutbacks"] >= 1
        assert result["history"][0]["ds"] < 1.0
        # With no cut-backs allowed the same step fails and the state is restored.
        solver2, u2, R2 = _cubic_truss(max_corrector_iters=1, max_cutbacks=0, name="arc_fail")
        result2 = solver2.solve(u2, R2, lam0=0.0, ds0=1.0, max_steps=3, tol=1e-10)
        assert result2["status"] == "failed"
        assert result2["reason"].startswith("step 0: corrector_failed:max_corrector_iters")
        assert float(u2[0]) == 0.0 and float(solver2.lam[None]) == 0.0
        assert result2["n_steps"] == 0

    def test_lambda_bounds_stop_and_direction(self):
        solver, u, R, _ = _linear(n=8)
        result = solver.solve(
            u, R, lam0=0.0, ds0=0.2, ds_max=0.2, max_steps=50, lam_min=-0.05, direction=-1.0
        )
        assert result["status"] == "lambda_bound"
        assert result["lam"] < -0.05
        assert all(d < 0 for d in np.diff([0.0, *result["lam_history"]]))

    def test_stop_callback_and_history_keys(self):
        solver, u, R, _ = _linear(n=8)
        result = solver.solve(
            u,
            R,
            lam0=0.0,
            ds0=0.2,
            max_steps=50,
            stop_callback=lambda rec: rec["step"] == 2,
            history="full",  # the per-iteration keys are kept under "full" only
        )
        assert result["status"] == "stopped" and result["n_steps"] == 3
        rec = result["history"][-1]
        for key in (
            "step",
            "lam",
            "u_norm",
            "ds",
            "dlam",
            "corrector_iters",
            "corrector_residuals",
            "residual_norm",
            "constraint_residual",
            "krylov_iters",
            "cutbacks",
            "tangent_sign",
            "limit_point",
            "turning",
            "turn_cos",
            "host_transfers",
        ):
            assert key in rec
        assert len(result["lam_history"]) == len(result["u_norm_history"]) == 3

    def test_constructor_validation(self):
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        with pytest.raises(ValueError):
            ArcLengthSolver(layout, psi=-1.0)
        with pytest.raises(ValueError):
            ArcLengthSolver(layout, predictor="chord")
        with pytest.raises(ValueError):
            ArcLengthSolver(layout, ds_shrink=1.0)
        with pytest.raises(ValueError):
            ArcLengthSolver(layout, ds_growth=0.9)
        with pytest.raises(ValueError):
            ArcLengthSolver(layout, target_corrector_iters=0)
        with pytest.raises(ValueError):
            ArcLengthSolver(layout, max_cutbacks=-1)
        with pytest.raises(ValueError):
            ArcLengthSolver(layout, step_control="crisfield")
        with pytest.raises(TypeError):
            ArcLengthSolver(layout, step_control=3.0)
        with pytest.raises(TypeError):
            # next_ds present but a hook that is not callable.
            ArcLengthSolver(layout, step_control=_BadHooks())
        solver = ArcLengthSolver(layout, name="arc_ok")
        u, R = solver.build_field("u"), solver.build_field("R")
        with pytest.raises(ValueError):
            solver.solve(u, R, ds0=0.0)
        with pytest.raises(ValueError):
            solver.solve(u, R, ds0=0.1, history="all")
        with pytest.raises(ValueError):
            solver.solve(u, R, ds0=0.1, ds_min=1.0, ds_max=0.5)

    def test_ratio_controller_validation(self):
        with pytest.raises(ValueError):
            IterationRatioController(target_corrector_iters=0)
        with pytest.raises(ValueError):
            IterationRatioController(exponent=0.0)
        with pytest.raises(ValueError):
            IterationRatioController(shrink_floor=0.0)
        with pytest.raises(ValueError):
            IterationRatioController(shrink_floor=1.5)
        with pytest.raises(ValueError):
            IterationRatioController(growth_cap=0.5)
        with pytest.raises(ValueError):
            IterationRatioController(ds_shrink=1.0)
        with pytest.raises(ValueError):
            IterationCountController(ds_growth=0.5)


class _BadHooks:
    def next_ds(self, record, ds):
        return ds

    reject = "not callable"


# ---------------------------------------------------------------------------
# 5. Step controllers (built-in and user-supplied; host values only)
# ---------------------------------------------------------------------------


class _RejectEveryFirstAttempt:
    """User controller: refuse every attempt above ``ds_waive``, log what it saw.

    The shape of an application criterion (energy or rotation bound, waived
    below a minimum arc length): it decides from the record alone.
    """

    def __init__(self, ds_waive, growth=1.0):
        self.ds_waive = ds_waive
        self.growth = growth
        self.seen = []  # (ds, corrector_iters, accepted-candidate) per converged attempt
        self.cutbacks = []

    def next_ds(self, record, ds):
        return ds * self.growth

    def cutback_ds(self, record, ds):
        self.cutbacks.append((record["step"], ds))
        return 0.25 * ds  # a cut-back factor of its own

    def reject(self, record):
        self.seen.append((record["ds"], record["corrector_iters"], record["lam"]))
        if record["ds"] > self.ds_waive:
            return "too_long"
        return False


class _TurnBound:
    """Reject a converged step whose increment turns by more than ``theta_max``."""

    def __init__(self, theta_max, ds_waive=0.0):
        self.cos_min = math.cos(theta_max)
        self.ds_waive = ds_waive
        self.rejected = 0
        self.attempts = []  # (step, corrector_iters) of every converged attempt offered

    def next_ds(self, record, ds):
        return ds * 1.5

    def reject(self, record):
        self.attempts.append((record["step"], record["corrector_iters"]))
        tc = record["turn_cos"]
        if tc is not None and tc < self.cos_min and record["ds"] > self.ds_waive:
            self.rejected += 1
            return True
        return False


class TestStepControllers:
    def test_iterations_controller_matches_default(self):
        # The explicit object and the string pick the same rule as the
        # legacy knobs; the three paths produce the same ds sequence.
        runs = {}
        for name, kw in (
            ("legacy", {"ds_growth": 2.0, "target_corrector_iters": 5}),
            (
                "string",
                {"ds_growth": 2.0, "target_corrector_iters": 5, "step_control": "iterations"},
            ),
            (
                "object",
                {"step_control": IterationCountController(target_corrector_iters=5, ds_growth=2.0)},
            ),
        ):
            solver, u, R, _ = _linear(n=8, name=f"arc_it_{name}", **kw)
            result = solver.solve(u, R, lam0=0.0, ds0=0.1, ds_max=0.35, max_steps=5)
            runs[name] = [rec["ds"] for rec in result["history"]]
            assert isinstance(solver.step_control, IterationCountController)
        for seq in runs.values():
            np.testing.assert_allclose(seq, [0.1, 0.2, 0.35, 0.35, 0.35])

    def test_ratio_controller_rule_on_1dof_snap_through(self):
        ctrl = IterationRatioController(
            target_corrector_iters=4, exponent=0.5, shrink_floor=0.5, growth_cap=2.0
        )
        solver, u, R = _cubic_truss(step_control=ctrl)
        result = solver.solve(
            u, R, lam0=0.0, ds0=0.05, ds_max=0.2, max_steps=200, lam_min=-1.0, tol=1e-12
        )
        assert result["status"] == "lambda_bound", result["reason"]
        us = np.asarray(result["monitor_history"])
        lams = np.asarray(result["lam_history"])
        np.testing.assert_allclose(lams, 3.0 * us - us**3, rtol=1e-10, atol=1e-10)
        assert np.all(np.diff(us) > 0.0)
        assert len(result["limit_points"]) == 1
        # The rule itself: ds_{k+1} = clip(ds_k * sqrt(4 / max(n_k, 1)), floor, cap), then [ds_min, ds_max].
        hist = result["history"]
        ds_min = 0.05 * 0.5**8
        for prev, nxt in pairwise(hist):
            n_used = max(prev["corrector_iters"], 1)
            factor = min(max(math.sqrt(4.0 / n_used), 0.5), 2.0)
            expected = min(max(prev["ds"] * factor, ds_min), 0.2)
            assert nxt["cutbacks"] == 0
            assert nxt["ds"] == pytest.approx(expected, rel=1e-12)
        assert max(r["ds"] for r in hist) == pytest.approx(0.2)  # reached the cap

    def test_ratio_controller_shrinks_after_hard_steps_on_circle(self):
        # Target 1 iteration with a linear exponent: every step that needed
        # more than one iteration must shrink the arc length (floor 0.5).
        ctrl = IterationRatioController(target_corrector_iters=1, exponent=1.0, shrink_floor=0.5)
        solver, u, R = _circle(step_control=ctrl, name="arc_ratio_circle")
        result = solver.solve(u, R, lam0=0.0, ds0=0.2, ds_min=1e-3, max_steps=30, tol=1e-12)
        assert result["status"] == "max_steps", result["reason"]
        u1 = np.asarray(result["monitor_history"])
        lams = np.asarray(result["lam_history"])
        np.testing.assert_allclose(u1**2 + lams**2, 1.0, rtol=1e-10, atol=1e-10)
        hist = result["history"]
        assert any(r["corrector_iters"] > 1 for r in hist)  # the shrink branch was exercised
        assert hist[-1]["ds"] < hist[0]["ds"]
        for p, n in pairwise(hist):
            n_used = max(p["corrector_iters"], 1)
            expected = min(max(p["ds"] * min(max(1.0 / n_used, 0.5), 2.0), 1e-3), 0.8)
            assert n["cutbacks"] == 0
            assert n["ds"] == pytest.approx(expected, rel=1e-12)
            assert n["ds"] <= p["ds"]

    def test_string_ratio_uses_solver_knobs(self):
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = ArcLengthSolver(
            layout, step_control="ratio", target_corrector_iters=3, ds_shrink=0.3, name="arc_r"
        )
        ctrl = solver.step_control
        assert isinstance(ctrl, IterationRatioController)
        assert ctrl.target_corrector_iters == 3 and ctrl.ds_shrink == 0.3
        assert ctrl.next_ds({"corrector_iters": 0}, 1.0) == pytest.approx(math.sqrt(3.0))
        assert ctrl.next_ds({"corrector_iters": 12}, 1.0) == pytest.approx(0.5)  # floored
        assert ctrl.cutback_ds({}, 1.0) == pytest.approx(0.3)

    def test_plain_callable_controller(self):
        calls = []

        def rule(record, ds):
            calls.append((record["step"], record["corrector_iters"], ds))
            return 0.9 * ds  # shrink every step; no cutback_ds / reject hooks

        solver, u, R, _ = _linear(n=8, step_control=rule, name="arc_callable")
        result = solver.solve(u, R, lam0=0.0, ds0=0.2, ds_min=1e-3, max_steps=5)
        assert result["status"] == "max_steps"
        np.testing.assert_allclose([r["ds"] for r in result["history"]], 0.2 * 0.9 ** np.arange(5))
        assert [c[0] for c in calls] == [0, 1, 2, 3, 4]
        assert all(c[2] == r["ds"] for c, r in zip(calls, result["history"]))

    def test_user_controller_reject_triggers_cutback_with_its_own_factor(self):
        # growth 16 = 1 / 0.25^2 so that step 1 starts again at 0.4 after two cut-backs.
        ctrl = _RejectEveryFirstAttempt(ds_waive=0.03, growth=16.0)
        solver, u, R = _cubic_truss(step_control=ctrl)
        result = solver.solve(
            u, R, lam0=0.0, ds0=0.4, ds_min=1e-4, max_steps=2, lam_min=-1.0, history="full"
        )
        assert result["status"] == "max_steps", result["reason"]
        # Attempts at 0.4, 0.1 were converged but refused; 0.025 was taken.
        for rec in result["history"]:
            assert rec["cutbacks"] == 2
            assert rec["ds"] == pytest.approx(0.4 * 0.25**2)
            assert rec["last_failure"] == "rejected:too_long"
            assert rec["accepted"]
        assert [round(s[0], 12) for s in ctrl.seen] == [0.4, 0.1, 0.025] * 2
        assert ctrl.cutbacks == [(0, 0.4), (0, 0.1), (1, 0.4), (1, 0.1)]
        assert result["total_cutbacks"] == 4
        # The accepted states are on the path and the refused ones left no trace.
        us = np.asarray(result["monitor_history"])
        lams = np.asarray(result["lam_history"])
        np.testing.assert_allclose(lams, 3.0 * us - us**3, rtol=1e-10, atol=1e-10)
        assert float(solver.lam[None]) == pytest.approx(lams[-1])

    def test_user_controller_reject_exhausts_cutbacks_and_restores_state(self):
        ctrl = _RejectEveryFirstAttempt(ds_waive=0.0)  # never waived: always refused
        solver, u, R = _cubic_truss(step_control=ctrl, max_cutbacks=2, name="arc_rej_fail")
        result = solver.solve(u, R, lam0=0.0, ds0=0.1, ds_min=1e-6, max_steps=3, history="full")
        assert result["status"] == "failed"
        assert result["reason"] == "step 0: step_rejected:too_long"
        assert result["n_steps"] == 0 and result["total_cutbacks"] == 2
        assert result["history"][0]["failure"] == "step_rejected:too_long"
        assert float(u[0]) == 0.0 and float(solver.lam[None]) == 0.0

    def test_turn_cos_and_rotation_bound_on_circle(self):
        # On the unit circle coupled to u2 = u1 lambda, a chord of 0.3 in
        # (u1, u2, lambda) turns by 0.16-0.61 rad per step (measured); a
        # 0.3 rad bound refuses some chords and a 0.7 rad bound accepts all.
        # turn_cos is None on the first step.
        for theta, expect_reject in ((0.7, False), (0.3, True)):
            ctrl = _TurnBound(theta_max=theta, ds_waive=0.05)
            solver, u, R = _circle(step_control=ctrl, name=f"arc_turn_{int(theta * 100)}")
            result = solver.solve(
                u, R, lam0=0.0, ds0=0.3, ds_max=0.3, ds_min=1e-3, max_steps=12, history="full"
            )
            assert result["status"] == "max_steps", result["reason"]
            hist = result["history"]
            assert hist[0]["turn_cos"] is None
            assert all(-1.0 <= r["turn_cos"] <= 1.0 for r in hist[1:])
            u1 = np.asarray(result["monitor_history"])
            lams = np.asarray(result["lam_history"])
            np.testing.assert_allclose(u1**2 + lams**2, 1.0, rtol=1e-10, atol=1e-10)
            assert (ctrl.rejected > 0) == expect_reject
            assert (result["total_cutbacks"] > 0) == expect_reject
            if expect_reject:
                # Every accepted step past the first satisfies the bound or was waived.
                for r in hist[1:]:
                    assert r["turn_cos"] >= ctrl.cos_min or r["ds"] <= 0.05
            else:
                assert all(r["cutbacks"] == 0 for r in hist)

    def test_controller_bad_return_values_are_errors(self):
        solver, u, R, _ = _linear(n=8, step_control=lambda rec, ds: -ds, name="arc_neg")
        with pytest.raises(ValueError, match="non-positive"):
            solver.solve(u, R, lam0=0.0, ds0=0.2, max_steps=2)

        class Grow:
            def next_ds(self, record, ds):
                return ds

            def cutback_ds(self, record, ds):
                return 2.0 * ds  # a cut-back that does not shrink

        solver2, u2, R2 = _cubic_truss(max_corrector_iters=1, step_control=Grow(), name="arc_grow")
        with pytest.raises(ValueError, match="cut-back must shrink"):
            solver2.solve(u2, R2, lam0=0.0, ds0=1.0, max_steps=2)


# ---------------------------------------------------------------------------
# 6. History modes (host memory only)
# ---------------------------------------------------------------------------


class TestHistoryModes:
    _SUMMARY = frozenset(
        {
            "step",
            "accepted",
            "lam",
            "u_norm",
            "ds",
            "dlam",
            "corrector_iters",
            "cutbacks",
            "limit_point",
            "turning",
            "host_transfers",
        }
    )
    _FULL_ONLY = frozenset(
        {
            "corrector_residuals",
            "residual_norm",
            "constraint_residual",
            "krylov_iters",
            "krylov_failures",
            "tangent_sign",
            "spherical_fallbacks",
            "du_norm",
            "monitor",
            "turn_cos",
            "last_failure",
        }
    )
    _TOTALS = (
        "status",
        "n_steps",
        "lam",
        "ds",
        "lam_history",
        "u_norm_history",
        "monitor_history",
        "limit_points",
        "turning_points",
        "total_corrector_iters",
        "total_krylov_iters",
        "total_cutbacks",
        "residual_evaluations",
        "jvp_calls",
        "load_derivative_calls",
        "host_transfers",
    )

    def _run(self, mode):
        solver, u, R = _cubic_truss(name=f"arc_hist_{mode}")
        return solver.solve(
            u, R, lam0=0.0, ds0=0.1, max_steps=40, lam_min=-0.5, tol=1e-12, history=mode
        )

    def test_record_keys_per_mode_and_totals_equal(self):
        results = {mode: self._run(mode) for mode in ("summary", "full", "none")}
        summary, full, none = results["summary"], results["full"], results["none"]
        assert summary["status"] == full["status"] == none["status"] == "lambda_bound"
        n = full["n_steps"]
        assert len(summary["history"]) == len(full["history"]) == n > 3
        assert none["history"] == []
        for rec in summary["history"]:
            assert set(rec) == self._SUMMARY
        for rec in full["history"]:
            assert set(rec) >= self._SUMMARY and set(rec) >= self._FULL_ONLY
            assert len(rec["corrector_residuals"]) == rec["corrector_iters"] + 1
        # Same path and the same totals in every mode (including host_transfers).
        for key in self._TOTALS:
            assert summary[key] == full[key] == none[key], key
        for s, f in zip(summary["history"], full["history"]):
            assert all(s[k] == f[k] for k in self._SUMMARY)
        # Limit point is flagged on the stored record under both record-keeping modes.
        k = full["limit_points"][0][0]
        assert full["history"][k]["limit_point"] and summary["history"][k]["limit_point"]
        assert none["limit_points"] == full["limit_points"]

    def test_default_is_summary_and_callbacks_see_full_records(self):
        solver, u, R = _cubic_truss(name="arc_hist_default")
        seen = []
        result = solver.solve(
            u,
            R,
            lam0=0.0,
            ds0=0.1,
            max_steps=5,
            accept_callback=lambda rec: seen.append(set(rec)),
            stop_callback=lambda rec: "corrector_residuals" not in rec,
        )
        assert result["status"] == "max_steps"  # the stop callback saw the full record each time
        assert all(keys >= self._FULL_ONLY for keys in seen)
        assert set(result["history"][0]) == self._SUMMARY

    def test_failed_step_record_per_mode(self):
        for mode in ("summary", "full", "none"):
            solver, u, R = _cubic_truss(
                max_corrector_iters=1, max_cutbacks=0, name=f"arc_hist_fail_{mode}"
            )
            result = solver.solve(u, R, lam0=0.0, ds0=1.0, max_steps=3, tol=1e-10, history=mode)
            assert result["status"] == "failed"
            assert result["reason"].startswith("step 0: corrector_failed:max_corrector_iters")
            if mode == "none":
                assert result["history"] == []
            else:
                rec = result["history"][0]
                assert rec["failure"] == "corrector_failed:max_corrector_iters"
                assert not rec["accepted"]
                assert ("corrector_residuals" in rec) == (mode == "full")


# ---------------------------------------------------------------------------
# 7. Host <-> device transfer budget
# ---------------------------------------------------------------------------


class TestHostTransfers:
    """One device-to-host read per corrector iteration (plus the final check), nothing else."""

    @staticmethod
    def _expected(rec):
        # Each attempt costs its corrector iterations + 1 (the check that
        # accepted or rejected it).  Without cut-backs there is one attempt.
        return rec["corrector_iters"] + 1

    def test_one_read_per_corrector_iteration(self):
        solver, u, R = _cubic_truss()
        result = solver.solve(u, R, lam0=0.0, ds0=0.1, max_steps=30, lam_min=-0.5, tol=1e-12)
        assert result["status"] == "lambda_bound", result["reason"]
        its = [rec["corrector_iters"] for rec in result["history"]]
        assert min(its) < max(its)  # the budget is exercised at different iteration counts
        for rec in result["history"]:
            assert rec["cutbacks"] == 0
            assert rec["host_transfers"] == self._expected(rec)
        assert result["host_transfers"] == sum(self._expected(r) for r in result["history"])
        # Independent of the Krylov work spent inside the tangent solves.
        assert result["total_krylov_iters"] > result["host_transfers"]

    def test_budget_independent_of_problem_size_and_tolerance(self):
        # Same corrector work (one pass on a linear path) at two sizes: the
        # count must not scale with n.  At a tolerance the inexact tangent
        # solve cannot meet in one pass the corrector iterates once more, and
        # the count follows the iteration count only.
        counts = {}
        for n, tol, name in ((8, 1e-6, "a"), (64, 1e-6, "b"), (64, 1e-12, "c")):
            solver, u, R, _ = _linear(n=n, name=f"arc_{name}")
            result = solver.solve(u, R, lam0=0.0, ds0=0.2, max_steps=4, tol=tol)
            assert result["status"] == "max_steps"
            counts[name] = result["host_transfers"]
            for rec in result["history"]:
                assert rec["host_transfers"] == self._expected(rec)
        assert counts["a"] == counts["b"] == 4  # the predictor is exact: one check per step
        assert counts["c"] > counts["b"]  # more corrector iterations, one read each
        assert counts["c"] == sum(r["corrector_iters"] + 1 for r in result["history"])

    def test_cutback_attempts_each_pay_their_check_only(self):
        solver, u, R = _cubic_truss(max_corrector_iters=2, max_cutbacks=8, ds_growth=1.0)
        result = solver.solve(u, R, lam0=0.0, ds0=1.0, max_steps=1, tol=1e-8)
        rec = result["history"][0]
        assert rec["cutbacks"] >= 1
        # Failed attempts hit max_corrector_iters: (max + 1) reads each; the
        # accepted attempt costs its iterations + 1.
        assert rec["host_transfers"] == rec["cutbacks"] * (2 + 1) + self._expected(rec)

    def test_budget_unchanged_by_ratio_and_user_controllers(self):
        """Controllers decide from host values only: same reads as the default rule."""
        # Ratio controller on the snap-back loop: one attempt per step, its + 1 reads.
        solver, u, R = _circle(
            step_control=IterationRatioController(target_corrector_iters=4), name="arc_ht_ratio"
        )
        result = solver.solve(u, R, lam0=0.0, ds0=0.3, ds_min=1e-3, max_steps=12, tol=1e-12)
        assert result["status"] == "max_steps", result["reason"]
        its = [rec["corrector_iters"] for rec in result["history"]]
        assert min(its) < max(its)
        for rec in result["history"]:
            assert rec["cutbacks"] == 0
            assert rec["host_transfers"] == self._expected(rec)
        assert result["host_transfers"] == sum(self._expected(r) for r in result["history"])

        # User controller with a reject hook that fires: every converged
        # attempt (refused or taken) costs its corrector iterations + 1 and
        # nothing else; the hook itself adds no read.
        ctrl = _TurnBound(theta_max=0.1, ds_waive=0.05)
        solver2, u2, R2 = _circle(step_control=ctrl, name="arc_ht_user")
        result2 = solver2.solve(
            u2,
            R2,
            lam0=0.0,
            ds0=0.3,
            ds_max=0.3,
            ds_min=1e-3,
            max_steps=12,
            tol=1e-12,
            history="full",
        )
        assert result2["status"] == "max_steps", result2["reason"]
        assert result2["total_cutbacks"] > 0 and ctrl.rejected > 0
        for rec in result2["history"]:
            assert rec["last_failure"] is None or rec["last_failure"].startswith("rejected:")
            attempts = [its for step, its in ctrl.attempts if step == rec["step"]]
            assert len(attempts) == rec["cutbacks"] + 1
            assert rec["host_transfers"] == sum(n + 1 for n in attempts)
        assert result2["host_transfers"] == sum(r["host_transfers"] for r in result2["history"])
        assert result2["host_transfers"] == sum(n + 1 for _, n in ctrl.attempts)
