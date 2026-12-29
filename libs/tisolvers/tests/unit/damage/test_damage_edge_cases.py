"""Edge cases of the damage solvers: iteration budgets of zero and of a wrong type, upper bounds,
active sets and counts on a vector layout, and KKT diagnostics of a gradient that is not finite.

Probe problem: ``A = I``, so the solution is the load clipped to the box.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

import math

import numpy as np
import pytest
import taichi as ti

from tisolvers.damage import (
    DamageLayout,
    FISTASolver,
    HybridDamageSolver,
    PDASCGSolver,
    PDASVISolver,
)

N = 5
VDIM = 2


@ti.kernel
def _identity(y: ti.template(), x: ti.template()):
    for i in x:
        y[i] = x[i]


def _field(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        f = ti.field(ti.f64, shape=values.shape[0])
    else:
        f = ti.Vector.field(values.shape[1], ti.f64, shape=values.shape[0])
    f.from_numpy(values)
    return f


def _solver(cls, load, mode="kahan"):
    vector = np.ndim(load) == 2
    layout = DamageLayout(
        ndim=1,
        dims=(len(load),),
        kind="vector" if vector else "scalar",
        vec_dim=VDIM if vector else 1,
    )
    solver = cls(layout, dtype=ti.f64, reduction_mode=mode)
    if cls is not HybridDamageSolver:
        solver.finalize()
    solver.set_operator(_identity)
    solver.set_rhs(_field(load))
    return solver


def test_fista_without_an_iteration_only_projects():
    solver = _solver(FISTASolver, np.full(N, 0.5))
    d, lb = _field([-1.0, 0.0, 0.4, 1.0, 3.0]), _field(np.full(N, 0.1))
    result = solver.solve(d, lb, lipschitz=1.0, max_iter=0, verbose=1)
    assert result["iterations"] == 0
    assert result["converged"] is False
    assert result["stop_reason"] is None
    assert math.isnan(result["residual_norm"])
    np.testing.assert_array_equal(d.to_numpy(), [0.1, 0.1, 0.4, 1.0, 1.0])


def test_fista_without_an_iteration_does_not_call_the_operator():
    """Neither for the step size nor for the reference of the relative tolerance."""
    solver = _solver(FISTASolver, np.full(N, 0.5))
    calls = []
    solver.set_operator(lambda y, x: calls.append(1))
    d, lb = _field([-1.0, 0.0, 0.4, 1.0, 3.0]), _field(np.full(N, 0.1))
    result = solver.solve(d, lb, max_iter=0, rtol=1e-3, verbose=0)
    assert calls == []
    assert (result["iterations"], result["converged"], result["stop_reason"]) == (0, False, None)
    assert math.isnan(result["lipschitz"])
    np.testing.assert_array_equal(d.to_numpy(), [0.1, 0.1, 0.4, 1.0, 1.0])


@pytest.mark.parametrize(
    ("cls", "name"),
    [
        (FISTASolver, "max_iter"),
        (PDASCGSolver, "max_pdas_iter"),
        (PDASCGSolver, "max_cg_iter"),
        (PDASVISolver, "max_pdas_iter"),
        (PDASVISolver, "inner_maxiter"),
        (HybridDamageSolver, "fista_iters"),
        (HybridDamageSolver, "pdas_max_iter"),
        (HybridDamageSolver, "cg_max_iter"),
    ],
)
def test_an_iteration_budget_must_be_an_integer(cls, name):
    solver = _solver(cls, np.full(N, 0.5))
    d, lb = _field(np.zeros(N)), _field(np.zeros(N))
    with pytest.raises(TypeError, match=f"{name} must be an integer, got 20.0"):
        solver.solve(d, lb, verbose=0, **{name: 20.0})
    np.testing.assert_array_equal(d.to_numpy(), 0.0)
    result = solver.solve(d, lb, verbose=0, **{name: np.int64(20)})
    assert result.get("converged", result.get("status") == "converged")


@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("cls", [PDASCGSolver, PDASVISolver])
def test_components_of_one_point_are_active_independently(cls, mode):
    """The first point has an active and a free component, the second a free one and one on
    the upper bound."""
    load = np.array([[-1.0, 0.5], [0.3, 2.0], [0.25, 0.75]])
    solver = _solver(cls, load, mode)
    d, lb = _field(np.zeros_like(load)), _field(np.zeros_like(load))
    result = solver.solve(d, lb, verbose=0)
    assert result.get("converged", result.get("status") == "converged")
    np.testing.assert_allclose(d.to_numpy(), np.clip(load, 0.0, 1.0), atol=1e-12)
    np.testing.assert_array_equal(solver.mask_free.to_numpy(), [[0, 1], [1, 0], [1, 1]])


@pytest.mark.parametrize(("cap", "stop"), [(0.75, (None, 3)), (0.4, ("active_frac_cap", 1))])
def test_the_active_fraction_of_a_vector_layout_counts_components(cap, stop):
    """Two of the four components move, both at one of the two points."""
    load = np.array([[0.5, 0.5], [0.0, 0.0]])
    solver = _solver(FISTASolver, load)
    d, lb = _field(np.zeros_like(load)), _field(np.zeros_like(load))
    result = solver.solve(
        d,
        lb,
        lipschitz=2.0,
        max_iter=3,
        tol=0.0,
        atol_state=1e-30,
        active_frac_cap=cap,
        check_interval=1,
        stop_units="gradient",
        verbose=0,
    )
    assert result["n_active"] == 2
    assert (result["stop_reason"], result["iterations"]) == stop


def test_pdas_cg_without_an_iteration_reports_none():
    solver = _solver(PDASCGSolver, np.full(N, 0.5))
    d, lb = _field(np.zeros(N)), _field(np.zeros(N))
    result = solver.solve(d, lb, max_pdas_iter=0, verbose=1)
    assert (result["iterations"], result["total_cg_iterations"]) == (0, 0)
    assert (result["converged"], result["stop_reason"]) == (False, "maxiter")

    result = solver.solve(d, lb, max_pdas_iter=2, max_cg_iter=0, verbose=0)
    assert (result["iterations"], result["total_cg_iterations"]) == (2, 0)
    assert result["converged"] is False
    np.testing.assert_array_equal(d.to_numpy(), 0.0)


def test_hybrid_without_a_warmup_iteration_still_refines():
    """A residual that was not measured is no reason to skip the PDAS stage."""
    solver = _solver(HybridDamageSolver, np.array([-0.5, 0.25, 0.5, 0.75, 1.5]))
    d, lb = _field(np.full(N, 0.1)), _field(np.zeros(N))
    result = solver.solve(d, lb, fista_iters=0, fista_lipschitz=1.0, verbose=0)
    assert result["fista_iterations"] == 0
    assert result["pdas_iterations"] > 0
    assert result["converged"]
    np.testing.assert_allclose(d.to_numpy(), [0.0, 0.25, 0.5, 0.75, 1.0], atol=1e-12)


@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
def test_an_upper_bound_field_on_a_vector_layout_caps_each_component(mode):
    load = np.array([[5.0, 0.3], [0.2, 5.0], [5.0, 5.0], [-1.0, 0.6]])
    caps = np.array([[0.5, 0.9], [0.9, 0.7], [0.4, 0.8], [0.9, 0.5]])
    solver = _solver(FISTASolver, load, mode)
    d, lb, ub = _field(np.zeros_like(load)), _field(np.zeros_like(load)), _field(caps)
    result = solver.solve(d, lb, lipschitz=1.0, ub_field=ub, tol=1e-14, verbose=2)
    assert result["converged"]
    expected = np.clip(load, 0.0, caps)
    np.testing.assert_allclose(d.to_numpy(), expected, atol=1e-14)
    counts = (result["n_lower_active"], result["n_free"], result["n_upper_active"])
    assert counts == (1, 2, 5)
    assert result["constraint_violations"] == 0

    # The helpers on their own, at a point outside some caps, against NumPy.
    point = np.full_like(load, 0.6)
    x, g = _field(point), _field(point - load)
    r = point - np.clip(point - 0.5 * (point - load), 0.0, caps)
    norm, largest, moving = np.linalg.norm(r), np.abs(r).max(), np.count_nonzero(r)
    assert solver.projected_grad_norm(x, g, lb, 1.0, 0.5, ub_field=ub) == pytest.approx(
        norm, rel=1e-12
    )
    stats = solver.projected_grad_stats(x, g, lb, 1.0, 0.5, ub_field=ub)
    assert stats == pytest.approx((norm, moving, largest), rel=1e-12)
    violations = solver.count_constraint_violations(x, lb, 1.0, ub_field=ub)
    assert violations == np.count_nonzero(point > caps + 1e-6)


@pytest.mark.parametrize("value", [math.nan, math.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("vector", [False, True], ids=["scalar", "vector"])
def test_projected_metrics_are_nan_when_the_gradient_is_not_finite(vector, mode, value):
    """On the lower bound the projection returns the bound, so the residual of the entry reads
    zero, and nothing else moves here."""
    shape = (N, VDIM) if vector else (N,)
    solver = _solver(FISTASolver, np.zeros(shape), mode)
    gradient = np.zeros(shape)
    gradient[2] = value
    d, lb = _field(np.zeros(shape)), _field(np.zeros(shape))
    clean = solver.kkt_diagnostics(d, _field(np.zeros(shape)), lb, 1.0)
    bad = solver.kkt_diagnostics(d, _field(gradient), lb, 1.0)
    assert not math.isfinite(bad["raw_gradient_l2"])
    for key in ("projected_residual_l2", "projected_residual_inf", "projected_residual_rms"):
        assert clean[key] == 0.0
        assert math.isnan(bad[key])
