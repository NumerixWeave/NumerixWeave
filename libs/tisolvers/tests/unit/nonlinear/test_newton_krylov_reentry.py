"""Serial ``NewtonKrylov``: a callback that calls ``step``, ``solve`` or ``solve_linearized``
on the solver that is running is refused before any solver state is touched (``step``
called by ``solve``'s own loop is the only nesting allowed).
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov

_N = 8


def _matrix():
    rng = np.random.default_rng(3)
    return np.eye(_N) + 0.1 * rng.standard_normal((_N, _N)), rng.standard_normal(_N)


def _run(method, nested):
    """Solve with a direction observer that, at the first Newton iteration, calls
    ``nested`` (``None``, ``"step"``, ``"solve"``, ``"solve_linearized"``) on the running
    solver with other fields; returns the result, ``x`` and what the nested call did."""
    a, b = _matrix()
    layout = NonlinLayout(ndim=1, dims=(_N,), kind="scalar")
    solver = NewtonKrylov(layout, dtype=ti.f64, method=method, krylov_restart=4)
    names = ("x", "F", "x2", "F2", "rhs", "out")
    x, F, x2, F2, rhs, out = (solver.build_field(n) for n in names)
    solver.place_fields(x, F, x2, F2, rhs, out)
    solver.finalize()

    def residual():
        xs = solver.x.to_numpy()
        solver.F.from_numpy(a @ xs + xs**3 - b)

    solver.set_residual(residual)
    seen = []

    def observer(s, info):
        if nested is None or seen:
            return
        before = (s.x, s.F, s._F_history.copy(), s._step_idx, s._tol_current)
        try:
            if nested == "step":
                s.step(x2, F2)
            elif nested == "solve":
                s.solve(x2, F2, max_iters=2)
            else:
                s.solve_linearized(x2, F2, rhs, out, atol=1e-6)
            seen.append(("ok", ""))
        except RuntimeError as exc:
            seen.append(("RuntimeError", str(exc)))
        after = (s.x, s.F, s._F_history, s._step_idx, s._tol_current)
        seen.append(all(p is q or p == q for p, q in zip(before, after, strict=True)))

    solver.direction_observer = observer
    x.fill(0.5)
    result = solver.solve(x, F, max_iters=20, tol=1e-10, collect_history=True)
    return result, x.to_numpy().copy(), seen


@pytest.mark.parametrize("nested", ["step", "solve", "solve_linearized"])
@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_a_reentrant_call_from_a_callback_is_refused_before_it_touches_the_solver(method, nested):
    """Mutation caught: no reentry guard. The nested call rebound ``x`` and ``F`` to the
    callback's fields, ran its own residuals (a nested ``solve`` also reset the history,
    the step index and the tolerance), so the outer solve went on from another state.
    Now it raises ``RuntimeError`` before touching anything; the outer solve, which the
    callback let continue, is bit for bit the solve without the nested call."""
    want, want_x, _ = _run(method, None)
    got, got_x, seen = _run(method, nested)
    assert seen[0][0] == "RuntimeError" and "running" in seen[0][1], seen
    assert seen[1] is True
    assert repr(got["history"]) == repr(want["history"])
    assert got_x.tobytes() == want_x.tobytes()


def _plain(method="gmres", *, scale=None, wrap=False, tol=1e-10):
    """A solve with an optional residual ``scale`` callback and, with ``wrap``, an
    instance-level ``step`` wrapper installed and removed the way TiFEM's strategies do
    (``quasi_static.py`` and ``sub_solvers/mechanical.py``: the wrapper calls the bound
    method it replaced). Returns the result, ``x``, the wrapper's rows and the solver."""
    a, b = _matrix()
    layout = NonlinLayout(ndim=1, dims=(_N,), kind="scalar")
    solver = NewtonKrylov(layout, dtype=ti.f64, method=method, krylov_restart=4)
    x, F = (solver.build_field(n) for n in ("x", "F"))
    solver.place_fields(x, F)
    solver.finalize()

    def residual():
        xs = solver.x.to_numpy()
        solver.F.from_numpy(a @ xs + xs**3 - b)

    solver.set_residual(residual)
    if scale is not None:
        solver.set_residual_scale(lambda: scale(solver, x, F))
    rows = []
    nonlinear_dict = solver.__dict__
    had_instance_step = "step" in nonlinear_dict
    original_instance_step = nonlinear_dict.get("step")
    original_bound_step = solver.step
    if wrap:

        def wrapped_step(x, F, iter_idx: int = 0, step_idx: int = 0):
            diags = original_bound_step(x, F, iter_idx=iter_idx, step_idx=step_idx)
            rows.append((iter_idx, diags["F_norm"]))
            return diags

        solver.step = wrapped_step
    x.fill(0.5)
    try:
        result = solver.solve(x, F, max_iters=20, tol=tol, collect_history=True)
    finally:
        if wrap:
            if had_instance_step:
                solver.step = original_instance_step
            else:
                delattr(solver, "step")
    return result, x.to_numpy().copy(), rows, solver


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_a_scale_callback_that_calls_step_is_refused(method):
    """Mutation caught: ``step`` admitted any call made while ``solve`` runs as the loop's
    own. The scale callback runs after the loop's step returned; its ``step`` ran a nested
    iteration that moved ``x`` and the history. Now it raises ``RuntimeError`` and the
    solve is bit for bit the solve without it."""
    seen = []

    def scale(solver, x, F):
        if not seen:
            try:
                solver.step(x, F)
                seen.append("ok")
            except RuntimeError as exc:
                seen.append(str(exc))
        return 1.0

    # tol 0: the solve runs into the round-off floor, where the scale is read.
    want, want_x, _, _ = _plain(method, scale=lambda *_: 1.0, tol=0.0)
    got, got_x, _, _ = _plain(method, scale=scale, tol=0.0)
    assert want["status"] == "converged_at_floor"
    assert len(seen) == 1 and "running" in seen[0], seen
    assert repr(got["history"]) == repr(want["history"])
    assert got_x.tobytes() == want_x.tobytes()


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_an_instance_step_wrapper_still_runs_on_every_iteration(method):
    """TiFEM's strategies wrap ``nonlinear.step`` per instance and rely on ``solve`` calling
    the instance attribute: the wrapper runs once per Newton iteration, the solve is bit for
    bit the unwrapped one, and the instance attribute is removed afterwards."""
    want, want_x, _, _ = _plain(method)
    got, got_x, rows, solver = _plain(method, wrap=True)
    assert got["status"] == "converged"
    assert [r[0] for r in rows] == list(range(got["iters"]))
    assert [r[1] for r in rows] == [h["F_norm"] for h in got["history"]]
    assert repr(got["history"]) == repr(want["history"])
    assert got_x.tobytes() == want_x.tobytes()
    assert "step" not in solver.__dict__
    assert solver._running is None and solver._loop_step_token is False


def test_a_wrapper_that_calls_step_twice_is_refused_the_second_time():
    """The loop's token is taken by the first ``step`` under it: a second call from the
    same wrapper is a reentry, not another loop iteration."""
    a, b = _matrix()
    layout = NonlinLayout(ndim=1, dims=(_N,), kind="scalar")
    solver = NewtonKrylov(layout, dtype=ti.f64, method="gmres", krylov_restart=4)
    x, F = (solver.build_field(n) for n in ("x", "F"))
    solver.place_fields(x, F)
    solver.finalize()

    def residual():
        xs = solver.x.to_numpy()
        solver.F.from_numpy(a @ xs + xs**3 - b)

    solver.set_residual(residual)
    original = solver.step
    calls = []

    def twice(x, F, iter_idx=0, step_idx=0):
        diags = original(x, F, iter_idx=iter_idx, step_idx=step_idx)
        try:
            original(x, F, iter_idx=iter_idx, step_idx=step_idx)
            calls.append("ok")
        except RuntimeError:
            calls.append("RuntimeError")
        return diags

    solver.step = twice
    x.fill(0.5)
    solver.solve(x, F, max_iters=3, tol=1e-10)
    assert calls and set(calls) == {"RuntimeError"}, calls
