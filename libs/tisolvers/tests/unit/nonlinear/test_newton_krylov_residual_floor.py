"""``NewtonKrylov`` ends at the round-off floor of the residual when the caller supplies its scale.

The model problems carry a residual floor of known size ``amp * sqrt(n)``:

* ``F_i = k (x_i - c) + amp w_i`` started at ``x = c`` with ``k`` so large that the Newton
  correction ``amp / k`` is below the resolution of ``x``: every step leaves ``x`` unchanged
  and the iteration stagnates at ``||F|| = amp ||w||``.
* ``F_i = (x_i - 1) + amp sin(1e13 x_i)``: any step at the floor redraws the noise, so the
  iteration wanders at ``||F|| ~ amp sqrt(n / 2)`` without converging.

The registered scale sets ``floor = C eps S``; a floor above the noise ends the solve with
``converged_at_floor``, a floor below it leaves the previous statuses.
"""

import math

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import (
    DEFAULT_RESIDUAL_FLOOR_FACTOR,
    NewtonKrylov,
    machine_epsilon,
)

ti.init(arch=ti.cpu, default_fp=ti.f64)

_N = 8
_EPS = 2.0**-52


def _solver(**kwargs):
    layout = NonlinLayout.scalar(ndim=1, dims=(_N,))
    solver = NewtonKrylov(layout, dtype=ti.f64, method="gmres", krylov_restart=4, **kwargs)
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()
    return solver, x, F


def _stagnating_problem(amp=1e-6, k=1e12, c=1000.0, **kwargs):
    """``F = k (x - c) + amp w`` with ``w_i = +-1``; ``||F|| = amp sqrt(n)`` at ``x = c``.

    The coefficients sit in f64 fields: Python scalars captured by a kernel are constants
    the compiler may fold or reassociate (``k x - k c`` would lose ``amp w``).
    """
    solver, x, F = _solver(**kwargs)
    coef = ti.field(ti.f64, shape=3)
    coef.from_numpy(np.array([k, c, amp]))

    @ti.kernel
    def residual():
        for i in x:
            w = 1.0 - 2.0 * ti.cast(i % 2, ti.f64)
            F[i] = coef[0] * (x[i] - coef[1]) + coef[2] * w

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in v:
            out[i] = coef[0] * v[i]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(c)
    return solver, x, F, amp * math.sqrt(_N)


def _noisy_problem(amp=1e-9, **kwargs):
    """``F = (x - 1) + amp sin(1e13 x)``: the noise changes completely over a step of ``amp``."""
    solver, x, F = _solver(**kwargs)
    coef = ti.field(ti.f64, shape=2)
    coef.from_numpy(np.array([amp, 1e13]))

    @ti.kernel
    def residual():
        for i in x:
            F[i] = (x[i] - 1.0) + coef[0] * ti.sin(coef[1] * x[i])

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in v:
            out[i] = v[i]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(2.0)
    return solver, x, F, amp * math.sqrt(_N)


def _scale_for(floor):
    """The scale ``S`` that puts ``C eps S`` at ``floor`` for the default ``C``."""
    return floor / (DEFAULT_RESIDUAL_FLOOR_FACTOR * _EPS)


def test_machine_epsilon_per_dtype():
    assert machine_epsilon(ti.f64) == 2.0**-52
    assert machine_epsilon(ti.f32) == 2.0**-23


def test_stagnation_below_the_floor_is_converged_at_floor():
    solver, x, F, noise = _stagnating_problem()
    scale = _scale_for(10.0 * noise)
    solver.set_residual_scale(lambda: scale)
    result = solver.solve(x, F, max_iters=20, tol=1e-12 * noise)

    assert result["status"] == "converged_at_floor", result.get("reason")
    assert result["iters"] == 1
    assert result["F_norm"] == pytest.approx(noise, rel=1e-12)
    assert result["residual_scale"] == scale
    assert result["residual_floor_factor"] == DEFAULT_RESIDUAL_FLOOR_FACTOR
    assert result["residual_floor"] == pytest.approx(10.0 * noise, rel=1e-12)
    assert "round-off floor" in result["reason"]
    np.testing.assert_array_equal(x.to_numpy(), 1000.0)


def test_stagnation_above_the_floor_stays_stagnated():
    solver, x, F, noise = _stagnating_problem()
    solver.set_residual_scale(lambda: _scale_for(0.1 * noise))
    result = solver.solve(x, F, max_iters=20, tol=1e-12 * noise)
    assert result["status"] == "stagnated"
    assert "residual_floor" not in result


def test_without_a_scale_the_result_is_unchanged():
    """No scale, or a dropped one, gives the previous status and iterate bit for bit."""
    outcomes = []
    for register in (False, True):
        solver, x, F, noise = _noisy_problem()
        if register:
            solver.set_residual_scale(lambda: 1e300)
            solver.set_residual_scale(None)
        result = solver.solve(x, F, max_iters=12, tol=1e-6 * noise)
        outcomes.append((result["status"], result["iters"], result["F_norm"], x.to_numpy()))
    assert outcomes[0][:3] == outcomes[1][:3]
    assert outcomes[0][0] != "converged_at_floor"
    np.testing.assert_array_equal(outcomes[0][3], outcomes[1][3])


def test_wandering_at_the_noise_level_is_converged_at_floor():
    """Steps are accepted or rejected at random at the floor; without a scale the solve runs out."""
    solver, x, F, noise = _noisy_problem()
    unbounded = solver.solve(x, F, max_iters=40, tol=1e-6 * noise)
    assert unbounded["status"] in ("max_iters", "failed")

    solver, x, F, noise = _noisy_problem()
    solver.set_residual_scale(lambda: _scale_for(4.0 * noise))
    result = solver.solve(x, F, max_iters=40, tol=1e-6 * noise, collect_history=True)
    assert result["status"] == "converged_at_floor", result.get("reason")
    assert result["F_norm"] <= result["residual_floor"]
    last = result["last_step"]
    assert last["krylov_info"] == 0
    assert last["F_norm"] >= 0.5 * last["F_norm_old"]
    # Converged to the floor: x is within the noise of the root.
    assert np.max(np.abs(x.to_numpy() - 1.0)) < 10.0 * 1e-9
    # F belongs to the returned x, also after a rejected line search.
    F_returned = F.to_numpy().copy()
    solver.x, solver.F = x, F
    solver._eval_F()
    np.testing.assert_array_equal(F.to_numpy(), F_returned)


def test_a_fast_converging_solve_is_not_stopped_at_the_floor():
    """A huge floor does not end an iteration that still contracts: the progress test holds."""
    solver, x, F, _noise = _noisy_problem(amp=0.0)
    solver.set_residual_scale(lambda: _scale_for(1e3))
    result = solver.solve(x, F, max_iters=20, tol=1e-12)
    assert result["status"] == "converged"


def test_a_line_search_failure_above_the_floor_stays_failed():
    """``J v = -0.1 v`` disagrees with ``F = x - 1``: the converged direction is uphill."""
    solver, x, F = _solver(max_ls_iters=20)

    @ti.kernel
    def residual():
        for i in x:
            F[i] = x[i] - 1.0

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in v:
            out[i] = -0.1 * v[i]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(2.0)
    solver.set_residual_scale(lambda: _scale_for(1e-3))
    result = solver.solve(x, F, max_iters=10, tol=1e-8)
    assert result["status"] == "failed"
    assert result["reason"] == "line search failed to reduce ||F||"


def test_residual_floor_factor_must_be_positive():
    layout = NonlinLayout.scalar(ndim=1, dims=(_N,))
    with pytest.raises(ValueError, match="residual_floor_factor"):
        NewtonKrylov(layout, dtype=ti.f64, residual_floor_factor=0.0)
