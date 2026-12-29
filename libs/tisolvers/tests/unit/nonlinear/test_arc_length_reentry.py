"""``ArcLengthSolver.step`` / ``solve`` refuse re-entry before touching any state.

A callback of a step (transaction, controller hook, provider, admissibility) or of a solve
(accept / stop callback) that calls back into the same solver must not overwrite the saved
start state, the counters or the history: the outer step's rollback has to return to its own
base.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers.arc_length_problems import softening_spring, state


@pytest.fixture(autouse=True)
def _ti():
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    ti.reset()


def _advance(prob, n=3, ds=0.2):
    for k in range(n):
        rec = prob.solver.step(prob.u, prob.R, ds, tol=1e-10, step_idx=k)
        assert rec["accepted"]
    return n


class _NestingTx:
    """Transaction whose ``check`` runs one nested step of the same solver, then raises."""

    def __init__(self, prob, nested_idx):
        self.prob = prob
        self.nested_idx = nested_idx
        self.nested_error = None
        self.rollbacks = 0

    def begin(self):
        return None

    def check(self, record):
        p = self.prob
        try:
            p.solver.step(p.u, p.R, 0.05, tol=1e-10, step_idx=self.nested_idx)
        except RuntimeError as e:  # the fixed solver refuses the nested call
            self.nested_error = str(e)
        raise ValueError("callback failed after a nested step")

    def rollback(self, record):
        self.rollbacks += 1

    def commit(self, record):
        raise AssertionError("never accepted")


def test_nested_step_from_a_step_callback_leaves_the_base_intact():
    prob = softening_spring(predictor="secant")
    k = _advance(prob)
    solver = prob.solver
    base_u, base_lam = state(prob)
    du_prev = solver.du_prev.to_numpy().copy()
    dlam_prev = float(solver.dlam_prev[None])
    counters = (solver.residual_evaluations, solver.jvp_calls, solver.host_transfers)
    tx = _NestingTx(prob, k + 1)
    with pytest.raises(ValueError, match="nested step"):
        solver.step(prob.u, prob.R, 0.2, tol=1e-10, step_idx=k, transaction=tx)
    assert tx.nested_error is not None and "re-enter" in tx.nested_error
    assert state(prob) == (base_u, base_lam)
    assert np.array_equal(solver.du_prev.to_numpy(), du_prev)
    assert float(solver.dlam_prev[None]) == dlam_prev
    assert tx.rollbacks == 1
    # The refused nested call evaluated nothing: only the outer attempt counts.
    assert solver.residual_evaluations > counters[0]
    # The next step from the kept base equals a clean run's.
    clean = softening_spring(predictor="secant")
    _advance(clean)
    ra = solver.step(prob.u, prob.R, 0.2, tol=1e-10, step_idx=k)
    rb = clean.solver.step(clean.u, clean.R, 0.2, tol=1e-10, step_idx=k)
    assert ra["accepted"] and rb["accepted"]
    assert state(prob) == state(clean) and ra["lam"] == rb["lam"]


def test_nested_solve_and_step_from_solve_callbacks_are_refused():
    prob = softening_spring(predictor="secant")
    solver = prob.solver
    seen = []

    def accept(rec):
        for call in (
            lambda: solver.solve(prob.u, prob.R, ds0=0.1, max_steps=2),
            lambda: solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=rec["step"] + 1),
        ):
            with pytest.raises(RuntimeError, match="re-enter"):
                call()
        seen.append((rec["step"], state(prob)))

    res = solver.solve(prob.u, prob.R, ds0=0.2, max_steps=4, tol=1e-10, accept_callback=accept)
    assert res["n_steps"] == 4 and len(seen) == 4
    clean = softening_spring(predictor="secant")
    ref = clean.solver.solve(clean.u, clean.R, ds0=0.2, max_steps=4, tol=1e-10)
    assert res["lam_history"] == ref["lam_history"]
    assert res["residual_evaluations"] == ref["residual_evaluations"]
    # Not stuck: a step after the solve is allowed again.
    assert solver.step(prob.u, prob.R, 0.1, tol=1e-10, step_idx=4)["accepted"]


def test_step_from_a_residual_callback_is_refused_before_touching_the_start_state():
    prob = softening_spring(predictor="secant")
    k = _advance(prob)
    solver = prob.solver
    base = state(prob)
    errors = []

    def nested():
        prob.before_residual = None
        try:
            solver.step(prob.u, prob.R, 0.05, tol=1e-10, step_idx=k + 1)
        except RuntimeError as e:
            errors.append(str(e))

    prob.before_residual = nested
    rec = solver.step(prob.u, prob.R, 0.2, tol=1e-10, step_idx=k)
    assert errors and "re-enter" in errors[0]
    assert rec["accepted"]
    clean = softening_spring(predictor="secant")
    _advance(clean)
    clean.solver.step(clean.u, clean.R, 0.2, tol=1e-10, step_idx=k)
    assert state(prob) == state(clean)
    assert base != state(prob)
