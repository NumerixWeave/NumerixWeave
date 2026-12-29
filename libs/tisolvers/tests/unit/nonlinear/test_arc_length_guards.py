"""Acceptance guards of ``ArcLengthSolver``: step growth, measure reversal, residual growth.

On :func:`two_branch` a step through the step of the primary branch converges on the
detached branch (no load, any lambda) when nothing refuses it. The guards refuse that
step, the solver cuts back and stays on the primary branch. Two layouts of the problem:

- the default one (``v`` small, the step at ``u = 2``, ``ds = 0.01``): the jump undoes
  about 200 arc lengths of measure, so the step-growth and measure-reversal ratios are
  about 200 while the corrector converges without residual growth;
- ``WIDE`` (``v`` of order one, the step at ``u = 1``, ``ds0 = 0.02``): the corrector's
  residual grows 1.5e3 times before it converges on the detached branch.

Disabled guards change nothing, and enabled guards that do not fire change nothing either.
"""

import math

import numpy as np
import pytest
from _helpers.arc_length_problems import softening_spring, two_branch, two_branch_phi

OFF = {"max_step_growth": None, "max_measure_reversal": None, "max_residual_growth": None}
TOL = 1e-12
DEFAULT = {"problem": {}, "ds0": 0.01, "ds_max": 0.01, "lam_max": 12.0}
WIDE = {
    "problem": {"V": 0.6, "A": 0.5, "delta": 0.02, "u_step": 1.0},
    "ds0": 0.02,
    "ds_max": None,
    "lam_max": 6.0,
}


def _trace(layout, **guards):
    """Solve from the origin; return the problem, the result and the accepted ``(u, v, lam)``."""
    prob = two_branch(**layout["problem"], **guards)
    states = []

    def keep(rec):
        x = prob.x.to_numpy()
        states.append((float(x[0]), float(x[1]), float(rec["lam"])))

    result = prob.solver.solve(
        prob.x,
        prob.R,
        ds0=layout["ds0"],
        ds_max=layout["ds_max"],
        max_steps=400,
        tol=TOL,
        tol_constraint=TOL,
        lam_max=layout["lam_max"],
        history="full",
        accept_callback=keep,
    )
    return prob, result, np.array(states)


def _assert_on_primary(prob, states):
    u, v, lam = states.T
    phi = two_branch_phi(u, A=prob.A, delta=prob.delta, u_step=prob.u_step)
    np.testing.assert_allclose(v, phi, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(lam, u / (1.0 - v / prob.V), rtol=1e-9)


def _refusals(result):
    return {h["last_failure"] for h in result["history"] if h.get("last_failure")}


def _assert_jumped(prob, result, states):
    assert result["status"] == "lambda_bound"
    _assert_on_primary(prob, states[:-1])
    u, v, lam = states[-1]
    assert abs(u) < 1e-8 and v == pytest.approx(prob.V, abs=1e-10)
    # The constraint holds there: the measure undone, lambda absorbs it.
    last, prev = result["history"][-1], result["history"][-2]
    expected = (states[-2][0] + prob.c_lam * prev["lam"] + last["ds"]) / prob.c_lam
    assert lam == pytest.approx(expected, rel=1e-9)
    assert lam > 1e3 * result["history"][-2]["lam"]
    return last


@pytest.mark.parametrize("layout", [DEFAULT, WIDE], ids=["default", "wide"])
def test_unguarded_solver_jumps_to_the_detached_branch(layout):
    prob, result, states = _trace(layout, **OFF)
    assert _refusals(result) == set()
    last = _assert_jumped(prob, result, states)
    # The ratios are recorded with the guards off.
    if layout is DEFAULT:
        assert last["step_growth"] > 150.0 and last["measure_reversal"] > 150.0
    else:
        assert last["residual_growth"] > 1e3 and last["measure_reversal"] > 10.0


@pytest.mark.parametrize("layout", [DEFAULT, WIDE], ids=["default", "wide"])
def test_default_guards_cut_back_and_stay_on_the_primary_branch(layout):
    prob, result, states = _trace(layout)
    assert result["status"] == "lambda_bound"
    _assert_on_primary(prob, states)
    assert states[-1, 2] < 1.1 * layout["lam_max"]
    refused = _refusals(result)
    assert refused and refused <= {
        "residual_growth",
        "rejected:step_growth",
        "rejected:measure_reversal",
    }


@pytest.mark.parametrize(
    ("layout", "guard", "limit", "refusal"),
    [
        (DEFAULT, "max_step_growth", 1e2, "rejected:step_growth"),
        (DEFAULT, "max_measure_reversal", 20.0, "rejected:measure_reversal"),
        (WIDE, "max_residual_growth", 1e2, "residual_growth"),
    ],
    ids=["step_growth", "measure_reversal", "residual_growth"],
)
def test_each_guard_alone_refuses_the_jump(layout, guard, limit, refusal):
    prob, result, states = _trace(layout, **{**OFF, guard: limit})
    assert result["status"] == "lambda_bound"
    _assert_on_primary(prob, states)
    assert _refusals(result) == {refusal}
    # The other guards alone do not see this jump: with them only, it is accepted.
    others = {k: v for k, v in OFF.items() if k != guard}
    prob, result, states = _trace(layout, **others, **{guard: None})
    _assert_jumped(prob, result, states)


@pytest.mark.parametrize(
    ("layout", "guard", "limit", "failure"),
    [
        (DEFAULT, "max_step_growth", 1e2, "step_rejected:step_growth"),
        (DEFAULT, "max_measure_reversal", 20.0, "step_rejected:measure_reversal"),
        (WIDE, "max_residual_growth", 1e2, "corrector_failed:residual_growth"),
    ],
    ids=["step_growth", "measure_reversal", "residual_growth"],
)
def test_a_refusal_with_no_cutback_left_names_the_guard(layout, guard, limit, failure):
    prob = two_branch(**layout["problem"], **{**OFF, guard: limit}, max_cutbacks=0)
    result = prob.solver.solve(
        prob.x,
        prob.R,
        ds0=layout["ds0"],
        ds_max=layout["ds_max"],
        max_steps=400,
        tol=TOL,
        tol_constraint=TOL,
        lam_max=layout["lam_max"],
        history="full",
    )
    assert result["status"] == "failed"
    assert result["history"][-1]["failure"] == failure
    assert failure in result["reason"]
    # The failed step left the last accepted state, on the primary branch.
    x = prob.x.to_numpy()
    phi = two_branch_phi(x[0], A=prob.A, delta=prob.delta, u_step=prob.u_step)
    assert x[1] == pytest.approx(phi, abs=1e-10)


def _histories(**kw):
    """Snap-back of the softening spring under the linear constraint and the spherical one."""
    out = []
    for constraint in ("linear", "spherical"):
        prob = softening_spring(psi=0.1, **kw)
        if constraint == "linear":
            prob.solver.set_linear_constraint(prob.c, 0.0)
        result = prob.solver.solve(
            prob.u,
            prob.R,
            ds0=0.05,
            ds_max=0.1,
            max_steps=200,
            tol=1e-10,
            lam_max=40.0,
            history="full",
        )
        out.append((result, float(prob.u[0])))
    return out


def test_guards_that_do_not_fire_change_nothing():
    on = _histories()
    off = _histories(**OFF)
    for (r_on, u_on), (r_off, u_off) in zip(on, off, strict=True):
        assert u_on == u_off
        assert r_on["lam_history"] == r_off["lam_history"]
        assert r_on["host_transfers"] == r_off["host_transfers"]
        assert len([t for t in r_on["turning_points"] if t["kind"] == "load"]) == 2
        for h_on, h_off in zip(r_on["history"], r_off["history"], strict=True):
            assert h_on.keys() == h_off.keys()
            for key in h_on:
                if isinstance(h_on[key], float) and math.isnan(h_on[key]):
                    assert math.isnan(h_off[key])
                else:
                    assert h_on[key] == h_off[key], key


@pytest.mark.parametrize("guard", sorted(OFF))
@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan])
def test_guard_limits_must_be_positive(guard, bad):
    with pytest.raises(ValueError, match=guard):
        softening_spring(**{guard: bad})


def test_none_disables_a_guard():
    solver = softening_spring(**OFF).solver
    assert solver.max_step_growth == math.inf
    assert solver.max_measure_reversal == math.inf
    assert solver.max_residual_growth == math.inf


def test_step_growth_is_measured_against_a_step_of_the_same_constraint():
    prob = softening_spring()
    solver = prob.solver
    solver.set_linear_constraint(prob.c, 0.0)
    kw = {"tol": 1e-10, "tol_constraint": 1e-10}
    first = solver.step(prob.u, prob.R, 0.05, step_idx=0, **kw)
    second = solver.step(prob.u, prob.R, 0.05, step_idx=1, **kw)
    assert first["step_growth"] is None
    assert second["step_growth"] == pytest.approx(1.0)  # |Du| = ds under c = 1, c_lam = 0
    assert second["measure_reversal"] == pytest.approx(-1.0)
    # A new load weight changes the units of ds: the next step is not compared.
    solver.set_linear_constraint(prob.c, 0.01)
    third = solver.step(prob.u, prob.R, 0.05, step_idx=2, **kw)
    fourth = solver.step(prob.u, prob.R, 0.05, step_idx=3, **kw)
    assert third["accepted"] and third["step_growth"] is None
    assert fourth["step_growth"] is not None
    # Under the spherical constraint there is no measure; psi set anew starts over too.
    solver.set_linear_constraint(None, 0.0)
    fifth = solver.step(prob.u, prob.R, 0.05, step_idx=4, **kw)
    assert fifth["measure_reversal"] is None and fifth["step_growth"] is None
    solver.psi = 0.5
    sixth = solver.step(prob.u, prob.R, 0.05, step_idx=5, **kw)
    assert sixth["step_growth"] is None


def test_default_guards_are_step_growth_and_residual_growth():
    """Measure reversal is off by default (its margin over legitimate steps was a factor of
    6 and it refuses equilibrated steps); step and residual growth stay on, and the default
    solver still refuses the jump, by step growth."""
    import tisolvers.nonlinear.arc_length as al

    assert al.DEFAULT_MAX_MEASURE_REVERSAL is None
    solver = softening_spring().solver
    assert solver.max_step_growth == 1e2
    assert solver.max_measure_reversal == math.inf
    assert solver.max_residual_growth == 1e3
    prob, result, states = _trace(DEFAULT)
    assert result["status"] == "lambda_bound"
    _assert_on_primary(prob, states)
    assert _refusals(result) == {"rejected:step_growth"}
