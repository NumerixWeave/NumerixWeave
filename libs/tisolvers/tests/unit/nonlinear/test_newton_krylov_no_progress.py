"""``NewtonKrylov`` ends an attempt that makes no progress instead of spinning to ``max_iters``.

A direction that does not lower ``||F||`` (a capped inner solve, or a Jacobian product that
disagrees with the residual) sends the line search to step lengths at which ``x`` no longer
changes. Those steps must count as a failed line search, whatever the inner ``info``; a
legitimately tiny converging step and a short but useful backtrack must be unaffected.
"""

import math

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import KRYLOV_METHODS, NewtonKrylov

ti.init(arch=ti.cpu, default_fp=ti.f64)

_N = 4


class _ScaledRhsSolver:
    """Inner-solver stub: ``out = scale * b`` reported with a fixed ``info``.

    ``scale = -10`` turns ``b = -F`` into the ascent direction ``+10 F``, as a Krylov solve
    stopped at its cap with a useless iterate can. ``res_factor * ||b||`` is the reported
    inner residual.
    """

    def __init__(self, info, scale, res_factor=1.5):
        self.info = info
        self.scale = scale
        self.res_factor = res_factor
        self.nk = None
        self.calls = 0

    def finalize(self):
        pass

    def set_operator(self, apply, masked_apply=None):
        pass

    def set_preconditioner(self, precond):
        pass

    def solve(self, b, out, rtol=0.0, atol=0.0, maxiter=100, precond=None):
        self.calls += 1
        self.nk.copy(out, b)
        self.nk.scale(out, self.scale)
        return self.info, maxiter, self.res_factor * self.nk.norm2(b)


def _linear_problem(*, jac, res_scale=1.0, x0, linear_solver=None, **kwargs):
    """``F = res_scale (x - 1)`` with the product ``J v = jac v``.

    ``jac != res_scale`` makes the product disagree with the residual, so the inner solve
    returns a direction the residual does not follow.
    """
    layout = NonlinLayout.scalar(ndim=1, dims=(_N,))
    solver = NewtonKrylov(layout, dtype=ti.f64, linear_solver=linear_solver, **kwargs)
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()
    if isinstance(linear_solver, _ScaledRhsSolver):
        linear_solver.nk = solver

    @ti.kernel
    def residual():
        for i in x:
            F[i] = res_scale * (x[i] - 1.0)

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in v:
            out[i] = jac * v[i]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(x0)
    return solver, x, F


def _assert_prompt_line_search_failure(result, x, x0):
    assert result["status"] == "failed", result["status"]
    assert result["iters"] == 1
    assert result["reason"] == "line search failed to reduce ||F||"
    last = result["last_step"]
    assert last["alpha"] == 0.0 and not last["ls_success"]
    # The rejected direction leaves x alone, so a caller's cut-back restarts from it.
    np.testing.assert_array_equal(x.to_numpy(), x0)


def test_capped_inner_solve_with_a_useless_direction_fails_promptly():
    """Inner cap (info 1) and residual above ||F||: the direction ``+10 F`` raises ||F||.

    The 20-trial line search used to reach ``alpha = 1e-17``, where ``x + alpha delta == x``
    and ``1 - c1 alpha`` rounds to 1, and accept a step that changed nothing, every
    iteration, to ``max_iters``.
    """
    inner = _ScaledRhsSolver(info=1, scale=-10.0)
    solver, x, F = _linear_problem(
        jac=1.0, x0=2.0, linear_solver=inner, max_ls_iters=20, krylov_maxiter=100
    )
    result = solver.solve(x, F, max_iters=30, tol=1e-8, collect_history=True)
    _assert_prompt_line_search_failure(result, x, 2.0)
    assert result["last_step"]["krylov_info"] == 1
    assert result["F_norm"] == pytest.approx(2.0)
    assert inner.calls == 1


@pytest.mark.parametrize("method", ["gmres", "minres", "bicgstab"])
def test_converged_inner_solve_on_an_inconsistent_jacobian_fails_promptly(method):
    """The product ``J v = -0.1 v`` disagrees with ``F = x - 1``; the inner solve converges
    (info 0) to ``delta = 10 F``, an ascent direction."""
    solver, x, F = _linear_problem(
        jac=-0.1, x0=2.0, method=method, max_ls_iters=20, krylov_maxiter=20, krylov_restart=4
    )
    result = solver.solve(x, F, max_iters=30, tol=1e-8)
    _assert_prompt_line_search_failure(result, x, 2.0)
    assert result["last_step"]["krylov_info"] == 0


def test_line_search_needs_a_representable_decrease():
    """``F`` does not depend on ``x`` along the direction; halving reaches ``alpha ~ 1e-12``,
    where ``1 - c1 alpha`` is exactly 1 but ``alpha ||delta||`` still moves ``x``.

    Accepting ``F_trial == F`` there used to move ``x`` without lowering ``||F||``, every
    iteration.
    """
    solver, x, F = _linear_problem(
        jac=1e-3, res_scale=0.0, x0=0.0, method="gmres", max_ls_iters=50, krylov_restart=4
    )

    @ti.kernel
    def constant_residual():
        for i in x:
            F[i] = 1.0

    solver.set_residual(constant_residual)
    result = solver.solve(x, F, max_iters=10, tol=1e-8)
    _assert_prompt_line_search_failure(result, x, 0.0)


def test_tiny_converging_step_still_converges():
    """``F = 1e16 (x - 1)`` from ``x - 1 = 2^-48``: the Newton step is below the resolution
    of ``x`` and lands on the root; convergence is reported, not stagnation."""
    for inner in (None, _ScaledRhsSolver(info=1, scale=1e-16, res_factor=0.5)):
        kwargs = {"method": "gmres", "krylov_restart": 4} if inner is None else {}
        solver, x, F = _linear_problem(
            jac=1e16, res_scale=1e16, x0=1.0 + 2.0**-48, linear_solver=inner, **kwargs
        )
        result = solver.solve(x, F, max_iters=10, tol=1e-6, collect_history=True)
        assert result["status"] == "converged" and result["iters"] == 1
        assert result["history"][0]["ls_skipped"]  # the below-resolution branch
        assert not result["last_step"]["stagnated"]
        np.testing.assert_array_equal(x.to_numpy(), 1.0)


def test_capped_inner_null_step_that_does_not_lower_F_is_a_failure_not_stagnation():
    """A below-resolution step from an inner solve that did not converge (info 1) says
    nothing about a round-off floor: it ends the attempt as failed, leaving ``x``."""
    inner = _ScaledRhsSolver(info=1, scale=1e-30)
    solver, x, F = _linear_problem(jac=1.0, x0=2.0, linear_solver=inner)
    result = solver.solve(x, F, max_iters=30, tol=1e-8)
    assert result["status"] == "failed" and result["iters"] == 1
    assert "no usable Newton direction" in result["reason"]
    assert result["last_step"]["zero_direction"] and result["last_step"]["krylov_info"] == 1
    np.testing.assert_array_equal(x.to_numpy(), 2.0)


def _atan_problem():
    """``F_i = atan(x_i)`` from ``x = 20``: the full Newton step overshoots to ``-600`` and
    the line search has to cut it to a short step before Newton recovers."""
    layout = NonlinLayout.scalar(ndim=1, dims=(_N,))
    solver = NewtonKrylov(layout, dtype=ti.f64, method="gmres", krylov_restart=4)
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def residual():
        for i in x:
            F[i] = ti.atan2(x[i], 1.0)

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in v:
            out[i] = v[i] / (1.0 + x[i] * x[i])

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(20.0)
    return solver, x, F


def test_short_backtracked_step_followed_by_recovery_converges():
    solver, x, F = _atan_problem()
    result = solver.solve(x, F, max_iters=50, tol=1e-10, collect_history=True)
    assert result["status"] == "converged"
    alphas = [row["alpha"] for row in result["history"]]
    assert min(alphas[:2]) < 0.05  # an early, strongly backtracked step
    assert alphas[-1] == 1.0  # full Newton steps once in the basin
    assert result["iters"] == 8
    np.testing.assert_allclose(x.to_numpy(), 0.0, atol=1e-10)


@pytest.mark.parametrize("method", KRYLOV_METHODS)
def test_inner_breakdown_with_each_method_still_stops_on_the_first_iteration(method):
    infos = (2, 3, 4, -2) if method == "minres" else (2,)
    for info in infos:
        solver, x, F = _linear_problem(jac=1.0, x0=0.0, method=method, krylov_restart=4)

        def broken(b, out, info=info, solver=solver, **kwargs):
            solver.zero_fields(out)
            return info, 0, math.nan

        solver.linear_solver.solve = broken
        result = solver.solve(x, F, max_iters=10, tol=1e-10)
        assert result["status"] == "failed" and result["iters"] == 1, (method, info)
        assert "no usable Newton direction" in result["reason"]
        assert result["last_step"]["zero_direction"]
        np.testing.assert_array_equal(x.to_numpy(), 0.0)
