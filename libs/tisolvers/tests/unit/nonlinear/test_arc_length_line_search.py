"""The line search of the arc-length corrector (``ArcLengthSolver(line_search=...)``).

On a unilateral stop beside a softening spring the full Newton corrector alternates between
two pieces of the response and never reaches the solution on the third (a 2-cycle shown in
closed form in :func:`stop_beside_softening`); the line search reaches it with the Krylov and
the direct inner solvers. Where every full step already converges, the path with the line
search on is the path without it, bit for bit, under the linear, spherical and trial
constraints. A refused attempt with the line search on is rolled back and replayed like any
other. The shared step-length rules are checked on their own.
"""

import importlib.util
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
from _helpers.arc_length_problems import (
    STOP_A,
    STOP_B,
    STOP_H,
    STOP_K,
    STOP_KB,
    cubic_truss,
    set_state,
    softening_spring,
    spring_lam,
    state,
    stop_beside_softening,
    stop_solution,
)

from tisolvers.linear import LayoutSpec, NpCSR, SparseDirectSolver
from tisolvers.nonlinear import CorrectorLineSearch
from tisolvers.nonlinear._line_search import (
    CycleDetector,
    armijo_accepts,
    next_step_length,
    nonmonotone_reference,
)

TOL = 1e-10
U_BASE, LAM_BASE, C_LAM, DS = 0.5, 0.5, 0.2, 1.0


# ----------------------------------------------------------------------------- shared rules


def test_armijo_needs_a_strict_and_sufficient_decrease():
    assert armijo_accepts(0.5, 1.0, 1.0, 1e-4)
    assert not armijo_accepts(1.0, 1.0, 1e-20, 1e-4)  # equal: never accepted
    assert not armijo_accepts(0.99995, 1.0, 1.0, 1e-4)  # above (1 - c1 a) ref
    assert not armijo_accepts(math.nan, 1.0, 1.0, 1e-4)
    assert not armijo_accepts(math.inf, 1.0, 1.0, 1e-4)
    assert nonmonotone_reference([3.0, 2.0], 1.0) == 3.0
    assert nonmonotone_reference([], 1.0) == 1.0


def test_next_step_length_is_the_safeguarded_quadratic_minimiser():
    # phi(a) = 0.5 |r|^2 with |r(1)| = 2 |r0|: the quadratic minimiser 1 / (2 (4 - 1 + 2) / 2)
    # = 0.2 lies in [0.1, 0.5].
    assert next_step_length(1.0, 1.0, 2.0, 0.5, "quadratic") == pytest.approx(0.2, rel=1e-15)
    assert next_step_length(1.0, 1.0, 100.0, 0.5, "quadratic") == 0.1  # clipped below
    assert next_step_length(1.0, 1.0, 0.9, 0.5, "quadratic") == 0.5  # clipped above
    assert next_step_length(1.0, 1.0, math.nan, 0.5, "quadratic") == 0.5  # no model
    assert next_step_length(0.8, 1.0, 2.0, 0.25, "halving") == 0.2


def test_cycle_detector_reports_the_period_and_ignores_a_stall():
    det = CycleDetector(window=4, rtol=1e-9)
    assert [det.observe(v) for v in (4.15, 8.3, 4.15, 8.3)] == [0, 0, 2, 2]
    det = CycleDetector(window=4, rtol=1e-9)
    assert [det.observe(v) for v in (1.0, 2.0, 3.0, 1.0)] == [0, 0, 0, 3]
    det = CycleDetector(window=4, rtol=1e-9)
    assert [det.observe(v) for v in (1.0, 1.0, 1.0)] == [0, 0, 2]  # lag 1 alone is no cycle
    det = CycleDetector(window=2, rtol=1e-9)
    assert [det.observe(v) for v in (1.0, 2.0, 3.0, 1.0)] == [0, 0, 0, 0]  # beyond the window
    with pytest.raises(ValueError):
        CycleDetector(window=1)


@pytest.mark.parametrize(
    "kw",
    [
        {"c1": 0.0},
        {"rho": 1.0},
        {"interp": "cubic"},
        {"max_backtracks": -1},
        {"nonmonotone_window": 0},
        {"cycle_damping": 1.0},
        {"cycle_window": 1},
        {"engage": "sometimes"},
    ],
)
def test_line_search_settings_are_checked(kw):
    with pytest.raises(ValueError):
        CorrectorLineSearch(**kw)


def test_line_search_must_be_a_corrector_line_search():
    with pytest.raises(TypeError, match="CorrectorLineSearch"):
        softening_spring(line_search=True)


# ----------------------------------------------------------------------------- the 2-cycle


def _slope(x):
    if x < STOP_A:
        return STOP_KB
    if x <= STOP_B:
        return STOP_KB + STOP_K
    return STOP_KB - STOP_H


def _stop(inner="gmres", **kw):
    """The stop problem at the base, under ``u - u_base + C_LAM (lam - lam_base) = ds``."""
    if inner == "direct":
        holder = {}

        def csr():
            x = float(holder["prob"].u[0])
            return NpCSR((np.array([_slope(x)]), (np.array([0]), np.array([0]))), shape=(1, 1))

        kw["linear_solver"] = SparseDirectSolver(
            LayoutSpec(ndim=1, dims=(1,), kind="scalar"), ti.f64, csr_provider=csr
        )
        prob = stop_beside_softening(**kw)
        holder["prob"] = prob
    else:
        prob = stop_beside_softening(method=inner, **kw)
    set_state(prob, U_BASE, LAM_BASE)
    prob.solver.set_linear_constraint(prob.c, C_LAM)
    return prob


def _one_step(prob, **kw):
    return prob.solver.step(prob.u, prob.R, DS, tol=TOL, tol_constraint=1e-10, step_idx=0, **kw)


def test_full_newton_corrector_cycles_between_the_open_and_softening_pieces():
    prob = _stop(max_cutbacks=0)
    rec = _one_step(prob)
    assert rec["failure"] == "corrector_failed:max_corrector_iters"
    res = rec["corrector_residuals"]
    # 4/3 (softening piece) and -0.05 (open piece), alternately: R = 4.15 and 8.3.
    assert res[0] == pytest.approx(4.15, rel=1e-12)
    assert res[1] == pytest.approx(8.3, rel=1e-12)
    for k in range(2, len(res)):
        assert res[k] == pytest.approx(res[k - 2], rel=1e-9)
    assert state(prob) == (U_BASE, LAM_BASE)


@pytest.mark.parametrize("engage", ["always", "on_cycle"])
@pytest.mark.parametrize("inner", ["gmres", "bicgstab", "direct"])
def test_line_search_reaches_the_solution_on_the_stiff_piece(inner, engage):
    prob = _stop(inner, max_cutbacks=0, line_search=CorrectorLineSearch(engage=engage))
    rec = _one_step(prob)
    assert rec["accepted"], rec["failure"]
    u, lam = state(prob)
    u_ref, lam_ref = stop_solution(U_BASE, LAM_BASE, C_LAM, DS)
    assert u == pytest.approx(u_ref, rel=1e-12)
    assert lam == pytest.approx(lam_ref, rel=1e-12)
    assert STOP_A <= u <= STOP_B
    assert rec["line_search_backtracks"] >= 1
    assert rec["line_search_cycles"] >= 1  # the full step from the softening piece repeats
    assert rec["line_search_alphas"][-1] == 1.0  # the last step, on the stiff piece, is full
    res = rec["corrector_residuals"]
    if engage == "always":
        # Every accepted iterate lowered the residual (the constraint stays exact on this line).
        assert rec["line_search_engaged_at"] == 0
        assert all(b < a for a, b in pairwise(res))
    else:
        # Full steps until the cycle shows (4.15, 8.3, 4.15), searched from there.
        assert rec["line_search_engaged_at"] == 2
        assert res[:3] == pytest.approx([4.15, 8.3, 4.15], rel=1e-12)
        assert all(b < a for a, b in pairwise(res[2:]))
    # The tangent predictor's residual at the base, one per kept iterate and one per
    # backtrack (analytic tangent and load derivative: no other evaluation).
    expected = 1 + (rec["corrector_iters"] + 1) + rec["line_search_backtracks"]
    assert prob.solver.residual_evaluations == expected


def test_line_search_that_runs_out_fails_by_name_and_leaves_the_base():
    prob = _stop(max_cutbacks=0, line_search=CorrectorLineSearch(max_backtracks=0))
    du_prev = prob.solver.du_prev.to_numpy().copy()
    rec = _one_step(prob)
    assert rec["failure"] == "corrector_failed:line_search_failed"
    assert rec["last_failure"] == "line_search_failed"
    assert state(prob) == (U_BASE, LAM_BASE)
    assert np.array_equal(prob.solver.du_prev.to_numpy(), du_prev)
    assert float(prob.solver.dlam_prev[None]) == 0.0


# ----------------------------------------------------------------------------- no change


def _path(prob, n, ds, constraint, engaged=None):
    constraint(prob)
    rows = []
    for k in range(n):
        rec = prob.solver.step(prob.u, prob.R, ds, tol=TOL, tol_constraint=1e-10, step_idx=k)
        assert rec["accepted"], rec["failure"]
        rows.append((state(prob), rec["corrector_iters"], rec["cutbacks"]))
        if engaged is not None:
            engaged.append(rec.get("line_search_engaged_attempts", 0))
        ds = prob.solver.next_ds(rec, rec["ds"], ds_min=1e-8, ds_max=10 * ds)
    return rows


_LINEAR = (softening_spring, lambda p: p.solver.set_linear_constraint(p.c, 0.05), 0.05)
_SPHERICAL = (softening_spring, lambda p: None, 0.05)
_TRUSS = (cubic_truss, lambda p: None, 0.1)


@pytest.mark.parametrize(
    "engage,case",
    [
        ("on_cycle", _LINEAR),
        ("on_cycle", _SPHERICAL),
        ("on_cycle", _TRUSS),
        ("always", _LINEAR),
    ],
    ids=["on_cycle-linear", "on_cycle-spherical", "on_cycle-truss", "always-linear"],
)
def test_where_full_steps_converge_the_path_is_unchanged_bit_for_bit(engage, case):
    """Under the linear constraint every full step lowers the scaled residual here, so even
    the search from the first iteration keeps it; ``on_cycle`` keeps every full step that no
    cycle precedes, under any constraint."""
    build, constraint, ds = case
    off = build()
    on = build(line_search=CorrectorLineSearch(engage=engage))
    engaged = []
    a = _path(off, 40, ds, constraint)
    b = _path(on, 40, ds, constraint, engaged)
    assert a == b
    # The search engaged only in attempts that failed without it (steps that were cut back),
    # and failed there too: the same cut-backs, the same accepted states.
    if engage == "on_cycle":
        assert all(cut > 0 for (_, _, cut), n in zip(a, engaged, strict=True) if n)
    else:
        assert on.solver.line_search_backtracks == 0
    if on.solver.line_search_backtracks == 0:
        assert on.solver.residual_evaluations == off.solver.residual_evaluations


@pytest.mark.parametrize("case", [_SPHERICAL, _TRUSS], ids=["spherical", "truss"])
def test_searching_from_the_first_iteration_changes_spherical_steps_but_stays_on_the_path(case):
    """Under the spherical constraint the linearised closure leaves the quadratic remainder
    |du|^2 + psi^2 dlam^2 in g, which over g_tol = tol_constraint ds^2 can raise the merit on a
    full step that the full corrector would still have converged from: ``always`` then
    backtracks where no backtrack was needed. The points stay on the exact path."""
    build, constraint, ds = case
    on = build(line_search=CorrectorLineSearch())
    rows = _path(on, 40, ds, constraint)
    assert on.solver.line_search_backtracks > 0
    for (u, lam), _, _ in rows:
        exact = spring_lam(u) if build is softening_spring else 3.0 * u - u**3
        assert lam == pytest.approx(exact, abs=1e-8 * max(1.0, abs(exact)))


@pytest.mark.parametrize("engage", ["on_cycle", "always"])
def test_under_the_trial_constraint_the_snap_back_path(engage):
    path = Path(__file__).with_name("test_arc_length_trial_constraint.py")
    spec = importlib.util.spec_from_file_location("_trial_constraint_problem", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ra, ea = module.trace(module.make())
    p = module.make(line_search=CorrectorLineSearch(engage=engage))
    rb, eb = module.trace(p)
    if engage == "on_cycle":
        assert [e[:2] for e in ea] == [e[:2] for e in eb]
        assert [r["lam"] for r in ra] == [r["lam"] for r in rb]
        assert [r["s"] for r in ra] == [r["s"] for r in rb]
        # Engaged only in attempts that failed without the search (cut back there too).
        for x, y in zip(ra, rb):
            if y["rec"].get("line_search_engaged_attempts"):
                assert x["rec"]["cutbacks"] > 0 or x["rec"].get("last_failure")
    else:
        # The search changes steps under the energy constraint too; the path is the analytic
        # one (the same check as the trace test without a line search).
        assert p.solver.line_search_backtracks > 0
        assert [e[0] for e in eb][:1] == ["in"]
        for r in rb:
            assert r["lam"] == pytest.approx(module.lam_of(r["s"]), abs=1e-7)


# ----------------------------------------------------------------------------- transaction


class _RefuseFirst:
    """Refuses the first converged attempt; counts the hooks; ``history`` is dirtied by every
    residual evaluation (trial states included) and put back by ``rollback``."""

    def __init__(self, prob):
        self.calls = []
        self.committed = None
        self.history = None
        self.refused = False
        prob.before_residual = self.mark

    def mark(self):
        self.history = "trial"

    def begin(self):
        self.calls.append("begin")

    def check(self, record):
        self.calls.append("check")
        if not self.refused:
            self.refused = True
            return "injected"
        return None

    def commit(self, record):
        self.calls.append("commit")
        self.committed = record["lam"]
        self.history = self.committed

    def rollback(self, record):
        self.calls.append("rollback")
        self.history = self.committed


def test_a_refused_attempt_with_backtracks_replays_like_a_clean_cut_back():
    ls = CorrectorLineSearch()
    run = _stop(line_search=ls)
    tx = _RefuseFirst(run)
    rec = _one_step(run, transaction=tx)
    assert rec["accepted"] and rec["cutbacks"] == 1
    assert tx.calls == ["begin", "check", "rollback", "check", "commit"]
    assert tx.history == tx.committed == rec["lam"]
    # A clean solver given the cut-back arc length reaches the same state, bit for bit.
    clean = _stop(line_search=ls)
    ref = clean.solver.step(clean.u, clean.R, rec["ds"], tol=TOL, tol_constraint=1e-10, step_idx=0)
    assert ref["accepted"]
    assert state(run) == state(clean)
    assert np.array_equal(run.solver.du_prev.to_numpy(), clean.solver.du_prev.to_numpy())
    assert float(run.solver.dlam_prev[None]) == float(clean.solver.dlam_prev[None])
