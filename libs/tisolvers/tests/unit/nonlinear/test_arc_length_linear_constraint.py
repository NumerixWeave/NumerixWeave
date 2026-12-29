"""``ArcLengthSolver`` on a softening spring in series with an elastic one: the snap-back
path under the spherical constraint and under the linear constraint ``c . Du + c_lam
Dlambda = ds``, a change of constraint or of ``psi`` on one solver, steps at and next to a
fold, the pivot guards of the predictor and the corrector, and the precision of the
constraint when Taichi's default precision is narrower than the fields.
"""

import math

import numpy as np
import pytest
import taichi as ti
from _helpers.arc_length_problems import (
    K0,
    K_SPRING,
    U0,
    cubic_truss,
    set_state,
    softening_spring,
    spring_first_fold,
    spring_lam,
    spring_tangent,
    state,
)

PATH_ATOL = 1e-8 * U0  # with tol = 1e-10 on |R|, the load factor is off by at most tol / k


def _assert_on_path(result):
    us = np.asarray(result["monitor_history"])
    lams = np.asarray(result["lam_history"])
    np.testing.assert_allclose(lams, spring_lam(us), rtol=0.0, atol=PATH_ATOL)
    return us, lams


def _assert_two_load_turns(result, lams):
    """Two load turning points, the load factor falling between them and rising elsewhere."""
    turns = [tp["step"] for tp in result["turning_points"] if tp["kind"] == "load"]
    assert len(turns) == 2, result["turning_points"]
    first, second = turns
    assert 0 < first < second
    dlam = np.diff(lams)  # dlam[k - 1] is the increment of step k
    assert np.all(dlam[: first - 1] > 0.0)
    assert np.all(dlam[first - 1 : second - 1] < 0.0)
    assert np.all(dlam[second - 1 :] > 0.0)


class TestSphericalConstraint:
    @pytest.mark.parametrize("predictor", ["tangent", "secant"])
    def test_follows_snap_back(self, predictor):
        # psi = 0.1 balances the two axes: the load factor is about ten times the opening.
        prob = softening_spring(psi=0.1, predictor=predictor)
        result = prob.solver.solve(
            prob.u,
            prob.R,
            lam0=0.0,
            ds0=0.05,
            ds_max=0.1,
            max_steps=300,
            tol=1e-10,
            stop_callback=lambda rec: rec["monitor"] > 6.0 * U0,
            history="full",
        )
        assert result["status"] == "stopped", result["reason"]
        us, lams = _assert_on_path(result)
        assert np.all(np.diff(us) > 0.0)  # followed forwards through both folds
        _assert_two_load_turns(result, lams)
        if predictor == "tangent":
            assert len(result["limit_points"]) == 2
        else:
            assert result["limit_points"] == []
        # The predictor's load increment is reported for every step.
        assert all(math.isfinite(rec["dlam_pred"]) for rec in result["history"])


class TestLinearConstraint:
    def test_opening_control_passes_both_folds(self):
        # c picks u and c_lam = 0: every step opens the spring by ds, whatever lambda does.
        ds = 0.05 * U0
        prob = softening_spring()
        prob.solver.set_linear_constraint(prob.c, 0.0)
        result = prob.solver.solve(
            prob.u,
            prob.R,
            lam0=0.0,
            ds0=ds,
            ds_max=ds,
            max_steps=120,
            tol=1e-10,
            tol_constraint=1e-13,
            history="full",
        )
        assert result["status"] == "max_steps", result["reason"]
        us, lams = _assert_on_path(result)
        for rec in result["history"]:
            assert rec["cutbacks"] == 0 and rec["ds"] == ds
            assert abs(rec["du_norm"] - ds) <= 1e-12 * ds
            assert abs(rec["constraint_residual"]) <= 1e-12 * ds
        np.testing.assert_allclose(np.diff([0.0, *us]), ds, rtol=1e-12, atol=0.0)
        assert us[-1] > 5.9 * U0  # well past the second fold
        _assert_two_load_turns(result, lams)
        # The constraint fixes the predictor's sign: the load increment reverses at each fold.
        assert len(result["limit_points"]) == 2

    def test_load_control_without_field(self):
        # c = None, c_lam = 1: Dlambda = ds, plain load stepping on the rising branch.
        ds = 0.5
        prob = softening_spring()
        prob.solver.set_linear_constraint(None, 1.0)
        result = prob.solver.solve(
            prob.u,
            prob.R,
            lam0=0.0,
            ds0=ds,
            ds_max=ds,
            max_steps=12,
            tol=1e-10,
            history="full",
        )
        assert result["status"] == "max_steps", result["reason"]
        _, lams = _assert_on_path(result)
        assert lams[-1] < spring_lam(spring_first_fold())  # still below the load peak
        for rec in result["history"]:
            assert abs(rec["dlam"] - ds) <= 1e-12 * ds
            assert rec["dlam_pred"] == ds
        np.testing.assert_allclose(lams, ds * np.arange(1, 13), rtol=1e-12, atol=0.0)
        assert result["turning_points"] == []

    @pytest.mark.parametrize("predictor", ["tangent", "secant"])
    def test_constraint_change_takes_effect_at_the_next_step(self, predictor):
        # Load control, then opening control, then the spherical constraint, on one solver.
        tol_c = 1e-10
        prob = softening_spring(predictor=predictor)
        solver = prob.solver

        def take(k, ds):
            rec = solver.step(prob.u, prob.R, ds, tol=1e-10, tol_constraint=tol_c, step_idx=k)
            assert rec["accepted"], rec["failure"]
            u_now, lam_now = state(prob)
            assert abs(lam_now - spring_lam(u_now)) <= PATH_ATOL
            return rec

        solver.set_linear_constraint(None, 1.0)
        for k in (0, 1):
            rec = take(k, 0.5)
            assert abs(rec["dlam"] - 0.5) <= tol_c * 0.5
            assert abs(rec["constraint_residual"]) <= tol_c * 0.5

        solver.set_linear_constraint(prob.c, 0.0)
        for k in (2, 3):
            u_before, _ = state(prob)
            rec = take(k, 0.05)
            assert abs(rec["constraint_residual"]) <= tol_c * 0.05
            assert abs(state(prob)[0] - u_before - 0.05) <= 2.0 * tol_c * 0.05

        solver.set_linear_constraint(None, 0.0)
        for k in (4, 5):
            rec = take(k, 0.1)
            assert abs(rec["constraint_residual"]) <= tol_c * 0.1**2
            arc2 = rec["du_norm"] ** 2 + solver.psi**2 * rec["dlam"] ** 2
            assert abs(arc2 - 0.1**2) <= 2.0 * tol_c * 0.1**2
            assert rec["dlam"] > 0.0  # still moving up the rising branch

    @pytest.mark.parametrize("reject_inner_failures", [False, True])
    def test_one_host_read_per_corrector_iteration(self, reject_inner_failures):
        prob = softening_spring(reject_inner_failures=reject_inner_failures)
        prob.solver.set_linear_constraint(prob.c, 0.05)
        result = prob.solver.solve(
            prob.u, prob.R, lam0=0.0, ds0=0.05, ds_max=0.05, max_steps=20, tol=1e-10
        )
        assert result["status"] == "max_steps", result["reason"]
        _assert_on_path(result)
        for rec in result["history"]:
            assert rec["cutbacks"] == 0
            assert rec["host_transfers"] == rec["corrector_iters"] + 1
        assert result["host_transfers"] == sum(
            rec["corrector_iters"] + 1 for rec in result["history"]
        )

    def test_set_linear_constraint_rejects_nonfinite_weight(self):
        prob = softening_spring()
        with pytest.raises(ValueError, match="c_lam"):
            prob.solver.set_linear_constraint(prob.c, math.inf)


class TestLoadWeightChangedBetweenSteps:
    """The previous increment is measured with the ``psi`` of the step that uses it."""

    def test_secant_predictor_after_psi_is_set_from_the_first_step(self):
        # One load-control step with psi = 0, then the spherical constraint with psi and
        # ds chosen so that repeating the first increment satisfies it exactly:
        # |Du|^2 + psi^2 Dlambda^2 = 2 |Du|^2 = ds^2. The secant predictor must
        # therefore return the first load increment unscaled.
        prob = cubic_truss(psi=0.0, predictor="secant")
        solver = prob.solver
        solver.set_linear_constraint(None, 1.0)
        first = solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=0)
        assert first["accepted"], first["failure"]
        assert first["dlam"] == pytest.approx(0.1, rel=1e-12)
        assert first["du_norm"] > 0.0

        solver.psi = first["du_norm"] / abs(first["dlam"])
        ds = math.sqrt(2.0) * first["du_norm"]
        solver.set_linear_constraint(None, 0.0)
        rec = solver.step(prob.u, prob.R, ds, tol=1e-10, step_idx=1)
        assert rec["accepted"], rec["failure"]
        assert rec["cutbacks"] == 0
        assert rec["dlam_pred"] == pytest.approx(first["dlam"], rel=1e-12)
        # The path is almost straight here, and a cosine cannot exceed one.
        assert 0.99 < rec["turn_cos"] <= 1.0 + 1e-12

    def test_secant_pivot_floor_under_opening_control_does_not_see_psi(self):
        # psi takes no part in the linear constraint. The secant denominator c.Du_prev is
        # the previous ds = 0.1; a floor scaled by psi |Dlambda_prev| would refuse it.
        prob = softening_spring(psi=1e15, predictor="secant")
        solver = prob.solver
        solver.set_linear_constraint(prob.c, 0.0)
        first = solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=0)
        assert first["accepted"], first["failure"]
        rec = solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=1)
        assert rec["accepted"], rec["failure"]
        assert rec["cutbacks"] == 0 and rec["tangent_sign"] == 0.0
        assert rec["dlam_pred"] == pytest.approx(first["dlam"], rel=1e-9)
        u_end, lam_end = state(prob)
        assert abs(u_end - 0.2) <= 1e-9
        assert abs(lam_end - spring_lam(u_end)) <= PATH_ATOL


class TestDefaultPrecisionNarrowerThanTheFields:
    """f64 fields under ``default_fp=f32``: the constraint enforced is the caller's."""

    @pytest.mark.parametrize("with_field", [False, True])
    def test_accepted_state_satisfies_the_host_coefficients(self, taichi_suite_init, with_field):
        taichi_suite_init(arch=ti.cpu, default_fp=ti.f32)
        c_lam = 1.0 + 2.0**-25  # 1 when rounded to f32
        ds = 0.1  # not an f32 number
        tol_c = 1e-13
        assert float(np.float32(c_lam)) != c_lam and float(np.float32(ds)) != ds
        # The cubic's kernels hold small integers only, so f32 literals leave it exact.
        prob = cubic_truss()
        prob.solver.set_linear_constraint(prob.c if with_field else None, c_lam)
        rec = prob.solver.step(prob.u, prob.R, ds, tol=1e-8, tol_constraint=tol_c, step_idx=0)
        assert rec["accepted"], rec["failure"]
        assert abs(rec["constraint_residual"]) <= tol_c * ds
        # The same residual from the accepted fields and the coefficients as given.
        u_end, lam_end = state(prob)
        g = c_lam * lam_end - ds + (u_end if with_field else 0.0)
        assert abs(g) <= tol_c * ds


class TestFold:
    """The two-solve corrector needs an invertible tangent; at a fold it must fail cleanly."""

    def test_step_landing_next_to_a_fold(self):
        # Opening control with a step that ends on the load peak, where |T' + k| is
        # far below 1e-3 k. The step converges there, or one tangent solve is refused
        # and the shorter step converges; either way the accepted state is on the path.
        ds = 0.02 * U0
        u_fold = spring_first_fold()
        assert abs(spring_tangent(u_fold)) <= 1e-3 * K_SPRING
        prob = softening_spring(reject_inner_failures=True)
        set_state(prob, u_fold - ds, spring_lam(u_fold - ds))
        prob.solver.set_linear_constraint(prob.c, 0.0)
        rec = prob.solver.step(prob.u, prob.R, ds, tol=1e-10, step_idx=0)
        assert rec["accepted"], rec["failure"]
        u_end, lam_end = state(prob)
        assert abs(lam_end - spring_lam(u_end)) <= PATH_ATOL
        assert rec["last_failure"] in (None, "inner_solve_failed")
        if rec["cutbacks"] == 0:
            assert abs(u_end - u_fold) <= 1e-10 * U0
            assert abs(spring_tangent(u_end)) <= 1e-3 * K_SPRING
        else:
            assert u_fold - ds < u_end < u_fold

    def test_tangent_predictor_on_the_fold_ends_the_step(self):
        # dR/du is exactly zero here, so K b = -dR/dlambda has no solution. No shorter
        # step changes that: the step ends without cut-backs and without moving.
        prob = cubic_truss(reject_inner_failures=True)
        set_state(prob, 1.0, 2.0)
        prob.solver.set_linear_constraint(prob.c, 0.0)
        rec = prob.solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=0)
        assert not rec["accepted"]
        assert rec["failure"] == "predictor_failed:inner_solve"
        assert rec["cutbacks"] == 0
        assert state(prob) == (1.0, 2.0)

    def test_secant_predictor_leaves_the_fold(self):
        # The secant predictor makes no solve at the start state. One step elsewhere
        # gives it a previous increment; the state is then placed on the fold.
        prob = cubic_truss(reject_inner_failures=True, predictor="secant")
        solver = prob.solver
        solver.set_linear_constraint(prob.c, 0.0)
        set_state(prob, 0.8, 3.0 * 0.8 - 0.8**3)
        first = solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=0)
        assert first["accepted"], first["failure"]
        set_state(prob, 1.0, 2.0)
        rec = solver.step(prob.u, prob.R, 0.1, tol=1e-10, tol_constraint=1e-13, step_idx=1)
        assert rec["accepted"], rec["failure"]
        assert rec["tangent_sign"] == 0.0
        u_end, lam_end = state(prob)
        assert abs(u_end - 1.1) <= 1e-12
        assert abs(lam_end - (3.0 * u_end - u_end**3)) <= 1e-8
        assert lam_end < 2.0  # past the load peak


class TestPredictorPivot:
    def test_zero_pivot_is_refused_without_dividing(self):
        # At u = 0 the tangent direction is b = k / (K0 + k). With c picking u and
        # c_lam = -b the pivot c.b + c_lam vanishes up to round-off.
        b = K_SPRING / (K0 + K_SPRING)
        prob = softening_spring(max_cutbacks=0)
        prob.solver.set_linear_constraint(prob.c, -b)
        rec = prob.solver.step(prob.u, prob.R, 0.05, tol=1e-10, step_idx=0)
        assert not rec["accepted"]
        assert rec["last_failure"] == "singular_bordered_pivot"
        assert rec["failure"] == "corrector_failed:singular_bordered_pivot"
        assert rec["dlam_pred"] == 0.0
        assert all(math.isfinite(r) for r in rec["corrector_residuals"])
        assert state(prob) == (0.0, 0.0)

    def test_zero_pivot_ends_the_step_after_one_attempt(self):
        # The predictor's pivot is taken at the start state, so no shorter step changes
        # it: with cut-backs available the step still ends after the first attempt.
        b = K_SPRING / (K0 + K_SPRING)
        prob = softening_spring()
        assert prob.solver.max_cutbacks > 0
        prob.solver.set_linear_constraint(prob.c, -b)
        rec = prob.solver.step(prob.u, prob.R, 0.05, tol=1e-10, step_idx=0)
        assert not rec["accepted"]
        assert rec["failure"] == "corrector_failed:singular_bordered_pivot"
        assert rec["cutbacks"] == 0 and rec["host_transfers"] == 1
        assert state(prob) == (0.0, 0.0)

    def test_floor_does_not_overflow(self):
        # c.c and b.b are finite and their product is not. The floor is relative to
        # |c| |b|, which is finite, so the pivot c.b of the same size passes it, at the
        # predictor (b = 1.20) and in the corrector (b = 1.75 at u = 0.9).
        weight = 1.2e154
        u0 = 0.85
        b0 = 1.0 / (3.0 - 3.0 * u0**2)
        assert math.isfinite(weight * weight) and math.isinf(weight * weight * b0 * b0)
        prob = cubic_truss()
        prob.c[0] = weight
        set_state(prob, u0, 3.0 * u0 - u0**3)
        prob.solver.set_linear_constraint(prob.c, 0.0)
        rec = prob.solver.step(
            prob.u, prob.R, 0.05 * weight, tol=1e-10, tol_constraint=1e-13, step_idx=0
        )
        assert rec["accepted"], rec["failure"]
        assert rec["cutbacks"] == 0 and rec["corrector_iters"] >= 1
        u_end, lam_end = state(prob)
        assert abs(u_end - 0.9) <= 1e-12
        assert abs(lam_end - (3.0 * u_end - u_end**3)) <= 1e-8


class TestCorrectorPivot:
    def test_singular_pivot_leaves_the_trial_state_where_it_was(self):
        # c picks u and c_lam = -4/9. From the origin with ds = 1/6 the predictor lands
        # on u = -1/2, where b = 4/9 and the pivot c.b + c_lam vanishes. The residual
        # is defined for u >= -0.51 only: applying a = -K^-1 R without a load
        # correction would evaluate it at u = -5/9. The attempt must fail on the pivot
        # and the shorter step converge.
        prob = cubic_truss()
        visited = []

        def defined_above():
            visited.append(float(prob.u[0]))
            if visited[-1] < -0.51:
                raise RuntimeError(f"residual is not defined at u = {visited[-1]}")

        prob.before_residual = defined_above
        c_lam = -4.0 / 9.0
        ds = 1.0 / 6.0
        prob.solver.set_linear_constraint(prob.c, c_lam)
        rec = prob.solver.step(prob.u, prob.R, ds, tol=1e-10, tol_constraint=1e-13, step_idx=0)
        assert rec["accepted"], rec["failure"]
        assert rec["cutbacks"] == 1 and rec["ds"] == ds / 2.0
        assert rec["last_failure"] == "singular_bordered_pivot"
        assert min(visited) == pytest.approx(-0.5, abs=1e-12)
        u_end, lam_end = state(prob)
        assert abs(lam_end - (3.0 * u_end - u_end**3)) <= 1e-8
        assert abs(u_end + c_lam * lam_end - ds / 2.0) <= 1e-12
