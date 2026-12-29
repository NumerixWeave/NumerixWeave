"""After a rejected line search ``F`` is ``F(x)`` again, bit for bit.

When the line search rejects the direction, ``NewtonKrylov.step`` widens the inner restart
and solves ``J(x) delta = -F(x)`` again. The finite-difference products of that retry must
be taken at the base ``x`` against the base ``F(x)``: the masked FGMRES product takes the
live ``F`` as its baseline, and the trials leave the last trial residual there, so the
solver restores ``F`` from the inner right-hand side ``-F(x)`` it holds. A line search that
fails for good leaves ``F = F(x)`` at the returned ``x`` the same way.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov

_N = 8


def _problem():
    """``F(x) = A x + x^3 - b``, started at ``x = 3`` where ``||F|| = 86``."""
    rng = np.random.default_rng(3)
    a = np.eye(_N) + 0.1 * rng.standard_normal((_N, _N))
    b = rng.standard_normal(_N)
    return lambda x: a @ x + x**3 - b


def _rejecting_solver(method, residual, *, restart_max=8, flags=False, **kw):
    """One line-search trial with ``c1 = 0.99``: the full Newton step from ``x = 3`` lowers
    ``||F||`` by less than 99 %, so the search fails and (with ``restart_max > 4``) the
    restart retry runs once."""
    layout = NonlinLayout(ndim=1, dims=(_N,), kind="scalar")
    solver = NewtonKrylov(
        layout,
        dtype=ti.f64,
        method=method,
        krylov_restart=4,
        krylov_restart_max=restart_max,
        krylov_maxiter=40,
        max_ls_iters=1,
        armijo_c1=0.99,
        eta_choice="constant",
        eta_constant=1e-6,
        **kw,
    )
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()
    solver.set_residual(lambda: F.from_numpy(residual(x.to_numpy())))
    if flags:
        solver.set_residual_failure_flags((ti.field(ti.i32, shape=()),))
    x.from_numpy(np.full(_N, 3.0))
    return solver, x, F


def _record_products(solver, x, residual):
    """Wrap both products: each active product's relative distance to the dense forward
    difference ``(F(x + h v) - F(x)) / h`` at the base ``x``, tagged with the inner solve."""
    solve_index = [0]
    records = []
    inner = solver.linear_solver
    solve = inner.solve

    def counted(*args, **kw):
        solve_index[0] += 1
        return solve(*args, **kw)

    inner.solve = counted

    def wrap(name):
        product = getattr(solver, name)

        def recorded(out, v, *active):
            product(out, v, *active)
            if active and int(active[0][None]) == 0:
                return
            base, direction = x.to_numpy(), v.to_numpy()
            if not direction.any():
                return
            h = solver.finite_diff_epsilon / np.linalg.norm(direction)
            dense = (residual(base + h * direction) - residual(base)) / h
            error = np.linalg.norm(out.to_numpy() - dense) / np.linalg.norm(dense)
            records.append((solve_index[0], error))

        setattr(solver, name, recorded)

    wrap("_jacobian_vector_product")
    wrap("_jacobian_vector_product_masked")
    return records


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_the_retry_after_a_rejected_line_search_differentiates_at_the_base_point(method):
    """Mutation caught: no restore before the retry. The FGMRES retry products were then off
    by 2e8 relative from the dense difference, the live ``F`` 69 % away from ``F(x)`` and
    the retry ended with ``info = 2``. Measured with the restore: within 2.5e-8
    (truncation) for both methods."""
    residual = _problem()
    solver, x, F = _rejecting_solver(method, residual)
    records = _record_products(solver, x, residual)
    diags = solver.step(x, F)
    assert diags["restart_escalations"] == 1
    assert not diags["ls_success"]
    assert {index for index, _ in records} == {1, 2}
    for index, error in records:
        assert error <= 1e-6, (index, error)


@pytest.mark.parametrize("reevaluate", [True, False])
@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_a_product_that_reads_the_last_evaluation_gets_the_base_state_for_the_retry(
    method, reevaluate
):
    """A product with a tangent cached by the last residual evaluation. Without
    ``reevaluate_before_retry`` the retry solves with the tangent of the rejected trial."""
    residual = _problem()
    solver, x, F = _rejecting_solver(method, residual, reevaluate_before_retry=reevaluate)
    a = np.eye(_N) + 0.1 * np.random.default_rng(3).standard_normal((_N, _N))
    evaluated, used, solves = [], [], [0]

    def evaluate():
        evaluated.append(x.to_numpy())
        F.from_numpy(residual(evaluated[-1]))

    def product(out, v):
        used.append((solves[0], evaluated[-1]))
        out.from_numpy((a + np.diag(3.0 * evaluated[-1] ** 2)) @ v.to_numpy())

    solve = solver.linear_solver.solve

    def counted(*args, **kw):
        solves[0] += 1
        return solve(*args, **kw)

    solver.linear_solver.solve = counted
    solver.set_residual(evaluate)
    solver.set_jacobian_vector_product(product)
    base = x.to_numpy()
    diags = solver.step(x, F)
    assert diags["restart_escalations"] == 1 and not diags["ls_success"]
    # The base point, one trial per solve, and the base point again before the retry.
    assert len(evaluated) == (4 if reevaluate else 3)
    at_base = {index: {bool((p == base).all()) for k, p in used if k == index} for index in (1, 2)}
    assert at_base == {1: {True}, 2: {reevaluate}}
    assert F.to_numpy().tobytes() == residual(base).tobytes()


def _snapshot_rhs(solver):
    """Wrap the inner solve: the right-hand side's bytes before and after each solve."""
    seen = []
    inner = solver.linear_solver
    solve = inner.solve

    def recorded(b, *args, **kw):
        before = b.to_numpy().tobytes()
        out = solve(b, *args, **kw)
        seen.append(before == b.to_numpy().tobytes())
        return out

    inner.solve = recorded
    return seen


@pytest.mark.parametrize("extra", ["plain", "flags", "scale", "user_masked"])
@pytest.mark.parametrize("retry", [True, False], ids=["after_retry", "no_retry"])
@pytest.mark.parametrize("method", ["gmres", "fgmres", "bicgstab", "gmres_fused", "minres"])
def test_a_failed_line_search_leaves_f_equal_to_f_of_the_returned_x(method, retry, extra):
    """Mutation caught: no restore on the final failure. ``solve`` returned ``failed`` with
    ``F`` holding the last trial residual instead of ``F(x)`` at the returned ``x``.
    The restore is ``F = -tmp`` with ``tmp = -F(x)`` the inner right-hand side, so it is
    exact; every inner solve here leaves ``tmp`` unchanged. ``retry=False`` gives no
    restart headroom (or an inner solver without one), so the first failure is final.
    With a residual scale the floor check re-evaluates ``F(x)`` afterwards; with failure
    flags the norms are checked ones; ``user_masked`` is an exact product that does not
    read ``F``."""
    if extra == "user_masked" and method != "fgmres":
        pytest.skip("the masked product is FGMRES's")
    residual = _problem()
    solver, x, F = _rejecting_solver(
        method, residual, restart_max=8 if retry else 4, flags=extra == "flags"
    )
    if extra == "scale":
        solver.set_residual_scale(lambda: 1.0)
    if extra == "user_masked":
        rng = np.random.default_rng(3)
        a = np.eye(_N) + 0.1 * rng.standard_normal((_N, _N))

        def jvp(out, v):
            xs = x.to_numpy()
            out.from_numpy((a + np.diag(3.0 * xs**2)) @ v.to_numpy())

        def masked(out, v, active):
            jvp(out, v)
            if int(active[None]) == 0:
                out.fill(0.0)

        solver.set_jacobian_vector_product(jvp, masked_apply=masked)
    rhs_kept = _snapshot_rhs(solver)
    x_start = x.to_numpy().copy()
    result = solver.solve(x, F, max_iters=5, tol=1e-12, collect_history=True)
    assert result["status"] == "failed", result.get("reason")
    first = result["history"][0]
    assert not first["ls_success"]
    if retry and method in ("gmres", "fgmres"):
        assert first["restart_escalations"] == 1
    assert x.to_numpy().tobytes() == x_start.tobytes()
    assert F.to_numpy().tobytes() == residual(x.to_numpy()).tobytes()
    assert rhs_kept and all(rhs_kept)
