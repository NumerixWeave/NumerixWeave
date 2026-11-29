"""``FISTASolver``: O'Donoghue-Candes gradient restart, KKT diagnostics at the stored iterate,
the metric (diagonal-majorizer) variant and its physical certificate, per-DOF upper bounds
and the zero-Lipschitz guard, against bounded NumPy and scipy references.
"""

import gc
import itertools
import math
import os

import numpy as np
import pytest
import taichi as ti
from scipy.optimize import minimize

from tisolvers.damage import DamageLayout, FISTASolver

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

N = 65


RHS_VALUE = 1.5e-3  # puts the unconstrained peak just past the ub, so the box bites


LB_VALUE = 0.3


UB_VALUE = 1.0


LIPSCHITZ = 4.0  # Gershgorin bound of the unscaled 1D Laplacian


@ti.kernel
def _apply_unscaled_laplacian(y: ti.template(), x: ti.template()):
    """``y = -x''`` with Dirichlet rows replaced by identity (unscaled)."""
    for i in range(N):
        if i == 0 or i == N - 1:
            y[i] = x[i]
        else:
            y[i] = 2.0 * x[i] - x[i - 1] - x[i + 1]


def _build_fista(name):
    layout = DamageLayout(ndim=1, dims=(N,), kind="scalar")
    solver = FISTASolver(layout, dtype=ti.f64, name=name)
    solver.finalize()
    d = ti.field(ti.f64, shape=(N,))
    lb = ti.field(ti.f64, shape=(N,))
    rhs = ti.field(ti.f64, shape=(N,))
    rhs.from_numpy(np.full(N, RHS_VALUE))
    lb.from_numpy(np.full(N, LB_VALUE))
    solver.set_operator(_apply_unscaled_laplacian)
    solver.set_rhs(rhs)
    return solver, d, lb


# --------------------------------------------------------------------------
# (a) the restart fires, and it pays for itself
# --------------------------------------------------------------------------


def test_restart_fires_and_cuts_the_iteration_count():
    """Same tolerance, same problem: restart converges where plain FISTA orbits."""
    solver_off, d_off, lb_off = _build_fista("restart_off")
    res_off = solver_off.solve(
        d_off,
        lb_off,
        lipschitz=LIPSCHITZ,
        max_iter=2000,
        tol=1e-9,
        adaptive_restart=False,
        verbose=0,
    )

    solver_on, d_on, lb_on = _build_fista("restart_on")
    res_on = solver_on.solve(
        d_on, lb_on, lipschitz=LIPSCHITZ, max_iter=2000, tol=1e-9, adaptive_restart=True, verbose=0
    )

    assert res_on["n_restarts"] > 0
    assert res_off["n_restarts"] == 0

    # The un-restarted run does not reach the tolerance at all inside the
    # budget; the restarted one does, in a fraction of it.
    assert res_off["converged"] is False
    assert res_on["converged"] is True
    assert res_on["iterations"] < res_off["iterations"]
    assert res_on["residual_norm"] <= 1e-9 < res_off["residual_norm"]


def test_restart_iterations_are_reported_and_capped():
    """``n_restarts`` counts every restart; the index list is bounded evidence."""
    from tisolvers.damage.fista import _MAX_RECORDED_RESTARTS

    solver, d, lb = _build_fista("restart_report")
    res = solver.solve(d, lb, lipschitz=LIPSCHITZ, max_iter=2000, tol=1e-12, verbose=0)

    assert res["adaptive_restart"] is True
    assert res["n_restarts"] >= 1
    assert len(res["restart_iterations"]) == min(res["n_restarts"], _MAX_RECORDED_RESTARTS)
    assert len(res["restart_iterations"]) <= _MAX_RECORDED_RESTARTS
    # Strictly increasing, and never iteration 0 — there is no momentum to
    # reset on the first step.
    idx = res["restart_iterations"]
    assert all(b > a for a, b in itertools.pairwise(idx))
    assert 0 not in idx


def test_first_iteration_never_restarts():
    """``k == 0`` has no momentum, so the test must not be evaluated there."""
    solver, d, lb = _build_fista("restart_k0")
    res = solver.solve(d, lb, lipschitz=LIPSCHITZ, max_iter=1, tol=1e-30, verbose=0)
    assert res["iterations"] == 1
    assert res["n_restarts"] == 0
    assert np.isnan(res["restart_dot"])


# --------------------------------------------------------------------------
# (b) correctness — both settings solve the same problem
# --------------------------------------------------------------------------


def test_both_modes_reach_the_same_solution():
    """Restart changes the PATH, not the fixed point."""
    solver_on, d_on, lb_on = _build_fista("same_on")
    res_on = solver_on.solve(
        d_on, lb_on, lipschitz=LIPSCHITZ, max_iter=50_000, tol=1e-12, verbose=0
    )
    solver_off, d_off, lb_off = _build_fista("same_off")
    res_off = solver_off.solve(
        d_off,
        lb_off,
        lipschitz=LIPSCHITZ,
        max_iter=50_000,
        tol=1e-12,
        adaptive_restart=False,
        verbose=0,
    )

    assert res_on["converged"] is True
    assert res_off["converged"] is True

    a, b = d_on.to_numpy(), d_off.to_numpy()
    # Both are converged to the same projected-gradient tolerance, so they
    # agree to (roughly) tol/L on a field whose peak is 1.0.
    assert np.linalg.norm(a - b) < 1e-8
    assert np.max(np.abs(a - b)) < 1e-8
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(b), rel=1e-9)


# --------------------------------------------------------------------------
# (c) no-op guard — the legacy path is untouched
# --------------------------------------------------------------------------


def test_restart_bookkeeping_is_observation_not_participation():
    """While the test never FIRES, restart-on must be bit-identical to restart-off."""
    solver_a, d_a, lb_a = _build_fista("inert_a")
    res_a = solver_a.solve(
        d_a, lb_a, lipschitz=LIPSCHITZ, max_iter=100, tol=1e-30, adaptive_restart=False, verbose=0
    )
    solver_b, d_b, lb_b = _build_fista("inert_b")
    res_b = solver_b.solve(
        d_b, lb_b, lipschitz=LIPSCHITZ, max_iter=100, tol=1e-30, adaptive_restart=True, verbose=0
    )

    assert res_b["n_restarts"] == 0  # the branch really was never taken
    assert res_a["iterations"] == res_b["iterations"]
    assert res_a["residual_norm"] == res_b["residual_norm"]
    assert np.array_equal(d_a.to_numpy(), d_b.to_numpy())


def test_dtol_fusion_does_not_change_the_trace():
    """The fused (dot + max|Δd|) pass must agree bit-for-bit with the split one."""
    solver_a, d_a, lb_a = _build_fista("fuse_a")
    res_a = solver_a.solve(d_a, lb_a, lipschitz=LIPSCHITZ, max_iter=600, tol=1e-30, verbose=0)
    solver_b, d_b, lb_b = _build_fista("fuse_b")
    res_b = solver_b.solve(
        d_b, lb_b, lipschitz=LIPSCHITZ, max_iter=600, tol=1e-30, dtol=0.0, verbose=0
    )

    assert res_a["n_restarts"] > 0
    assert res_a["n_restarts"] == res_b["n_restarts"]
    assert res_a["restart_iterations"] == res_b["restart_iterations"]
    assert np.array_equal(d_a.to_numpy(), d_b.to_numpy())
    # The fused pass still produced a usable max|Δd|.
    assert res_b["delta_inf"] >= 0.0


# --------------------------------------------------------------------------
# (d) box-constraint interaction
# --------------------------------------------------------------------------


def test_restart_resets_to_a_feasible_point_with_bounds_active():
    """``y <- d^{k+1}`` is feasible by construction — assert it where bounds bite."""
    probe, d_p, lb_p = _build_fista("box_probe")
    res_p = probe.solve(d_p, lb_p, lipschitz=LIPSCHITZ, max_iter=2000, tol=1e-30, verbose=0)
    assert res_p["n_restarts"] > 0
    first_restart = res_p["restart_iterations"][0]

    # Re-run stopping exactly at the first restart (k == first_restart is the
    # last executed iteration).
    solver, d, lb = _build_fista("box_stop")
    res = solver.solve(d, lb, lipschitz=LIPSCHITZ, max_iter=first_restart + 1, tol=1e-30, verbose=0)
    assert res["n_restarts"] == 1
    assert res["restart_iterations"] == [first_restart]

    d_np = d.to_numpy()
    y_np = solver.y.to_numpy()

    # The momentum was killed: y IS the iterate, not an extrapolation past it.
    assert np.array_equal(y_np, d_np)
    # ...and both are strictly inside the box.
    assert np.all(d_np >= LB_VALUE)
    assert np.all(d_np <= UB_VALUE)
    assert np.all(y_np >= LB_VALUE)
    assert np.all(y_np <= UB_VALUE)
    assert solver.count_constraint_violations(solver.y, lb, UB_VALUE, eps=0.0) == 0
    # The bounds really are active here, so this is not a vacuous check.
    assert np.max(d_np) == pytest.approx(UB_VALUE) or np.min(d_np) == pytest.approx(LB_VALUE)


def test_full_restarted_solve_stays_feasible():
    """No iterate of a restarted solve leaves the box."""
    solver, d, lb = _build_fista("box_full")
    res = solver.solve(d, lb, lipschitz=LIPSCHITZ, max_iter=2000, tol=1e-12, verbose=2)
    assert res["n_restarts"] > 0
    assert res["constraint_violations"] == 0
    arr = d.to_numpy()
    assert np.all(arr >= LB_VALUE) and np.all(arr <= UB_VALUE)


# --------------------------------------------------------------------------
# (e) the reduction itself
# --------------------------------------------------------------------------


def test_momentum_restart_dot_matches_numpy_scalar():
    """``<g, d_new - d>`` on the partials bank equals the numpy inner product."""
    solver, _d, _lb = _build_fista("dot_scalar")
    g = ti.field(ti.f64, shape=(N,))
    d_new = ti.field(ti.f64, shape=(N,))
    d_prev = ti.field(ti.f64, shape=(N,))

    rng = np.random.default_rng(20260821)
    g_np = rng.standard_normal(N)
    new_np = rng.standard_normal(N)
    prev_np = rng.standard_normal(N)
    g.from_numpy(g_np)
    d_new.from_numpy(new_np)
    d_prev.from_numpy(prev_np)

    expected = float(g_np @ (new_np - prev_np))
    assert solver.momentum_restart_dot(g, d_new, d_prev) == pytest.approx(expected, rel=1e-12)
    # The fused variant must produce the SAME dot (it also folds max|Δd|).
    solver.reset_delta_max()
    assert solver.momentum_restart_dot(g, d_new, d_prev, accumulate_delta=True) == pytest.approx(
        expected, rel=1e-12
    )
    assert solver.read_delta_max() == pytest.approx(np.max(np.abs(new_np - prev_np)), rel=1e-12)


def test_momentum_restart_dot_matches_numpy_vector():
    """Same, on a 2D vector-valued layout (the ``_vdim`` branch of the kernel)."""
    dims = (6, 5)
    vdim = 3
    layout = DamageLayout(ndim=2, dims=dims, kind="vector", vec_dim=vdim)
    solver = FISTASolver(layout, dtype=ti.f64, name="dot_vector")
    solver.finalize()
    g = ti.Vector.field(vdim, ti.f64, shape=dims)
    d_new = ti.Vector.field(vdim, ti.f64, shape=dims)
    d_prev = ti.Vector.field(vdim, ti.f64, shape=dims)

    rng = np.random.default_rng(11)
    g_np = rng.standard_normal((*dims, vdim))
    new_np = rng.standard_normal((*dims, vdim))
    prev_np = rng.standard_normal((*dims, vdim))
    g.from_numpy(g_np)
    d_new.from_numpy(new_np)
    d_prev.from_numpy(prev_np)

    expected = float(np.sum(g_np * (new_np - prev_np)))
    assert solver.momentum_restart_dot(g, d_new, d_prev) == pytest.approx(expected, rel=1e-12)


def test_restart_dot_lane_is_reset_between_calls():
    """The dot lane is a per-iteration quantity, not an accumulator."""
    solver, _d, _lb = _build_fista("dot_reset")
    g = ti.field(ti.f64, shape=(N,))
    d_new = ti.field(ti.f64, shape=(N,))
    d_prev = ti.field(ti.f64, shape=(N,))
    g.from_numpy(np.full(N, 2.0))
    d_new.from_numpy(np.full(N, 1.0))
    d_prev.from_numpy(np.zeros(N))

    first = solver.momentum_restart_dot(g, d_new, d_prev)
    second = solver.momentum_restart_dot(g, d_new, d_prev)
    assert first == pytest.approx(2.0 * N, rel=1e-12)
    assert second == first


@pytest.fixture(autouse=True)
def _cpu_f64_runtime():
    """Run every KKT assertion on an explicit isolated CPU/f64 Taichi runtime."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


@ti.data_oriented
class _CountedDenseOperator:
    """Small dense SPD operator with a host-visible application counter."""

    def __init__(self, matrix):
        self.n = int(matrix.shape[0])
        self.matrix = ti.field(dtype=ti.f64, shape=(self.n, self.n))
        self.matrix.from_numpy(np.asarray(matrix, dtype=np.float64))
        self.calls = 0

    @ti.kernel
    def _apply(self, y: ti.template(), x: ti.template()):
        for i in range(self.n):
            total = 0.0
            for j in range(self.n):
                total += self.matrix[i, j] * x[j]
            y[i] = total

    def apply(self, y, x):
        """Apply ``A`` and record the Python-level solver call."""
        self.calls += 1
        self._apply(y, x)


def _build_fista_problem(matrix, rhs, initial, lower, name):
    """Build a one-dimensional scalar FISTA problem with fields placed first."""
    n = len(rhs)
    d = ti.field(dtype=ti.f64, shape=n)
    lb = ti.field(dtype=ti.f64, shape=n)
    b = ti.field(dtype=ti.f64, shape=n)
    d.from_numpy(np.asarray(initial, dtype=np.float64))
    lb.from_numpy(np.asarray(lower, dtype=np.float64))
    b.from_numpy(np.asarray(rhs, dtype=np.float64))

    operator = _CountedDenseOperator(np.asarray(matrix, dtype=np.float64))
    solver = FISTASolver(DamageLayout(ndim=1, dims=(n,), kind="scalar"), dtype=ti.f64, name=name)
    solver.set_operator(operator.apply)
    solver.set_rhs(b)
    solver.finalize()
    return solver, operator, d, lb


def _solve_exact_diagonal(rhs, lower, name):
    """Solve ``A=I`` long enough that the one-step projected optimum is stored."""
    n = len(rhs)
    solver, operator, d, lb = _build_fista_problem(np.eye(n), rhs, np.full(n, 0.37), lower, name)
    result = solver.solve(
        d,
        lb,
        lipschitz=1.0,
        max_iter=1,
        tol=1e-14,
        rtol=0.0,
        check_interval=1,
        adaptive_restart=False,
        verbose=0,
    )
    return result, d, operator


def test_interior_optimum_reports_zero_raw_and_projected_residual():
    """PURPOSE: certify an unconstrained stationary point."""
    result, d, _operator = _solve_exact_diagonal(
        rhs=np.array([0.5]), lower=np.array([0.0]), name="kkt_interior"
    )

    np.testing.assert_allclose(d.to_numpy(), [0.5], atol=1e-14, rtol=0.0)
    assert result["converged"] is True
    assert result["raw_gradient_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["free_set_residual_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["projected_residual_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["projected_residual_inf"] == pytest.approx(0.0, abs=1e-13)
    assert result["projected_residual_rms"] == pytest.approx(0.0, abs=1e-13)
    assert result["n_free"] == 1
    assert result["n_lower_active"] == 0
    assert result["n_upper_active"] == 0


def test_lower_bound_optimum_keeps_nonzero_raw_gradient_but_zero_kkt_residual():
    """PURPOSE: distinguish a valid lower-bound KKT point from an interior one."""
    result, d, _operator = _solve_exact_diagonal(
        rhs=np.array([-0.25]), lower=np.array([0.0]), name="kkt_lower"
    )

    np.testing.assert_allclose(d.to_numpy(), [0.0], atol=1e-14, rtol=0.0)
    assert result["converged"] is True
    assert result["raw_gradient_l2"] == pytest.approx(0.25, abs=1e-13)
    assert result["free_set_residual_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["projected_residual_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["n_free"] == 0
    assert result["n_lower_active"] == 1
    assert result["n_upper_active"] == 0


def test_upper_bound_optimum_keeps_nonzero_raw_gradient_but_zero_kkt_residual():
    """PURPOSE: distinguish a valid upper-bound KKT point from an interior one."""
    result, d, _operator = _solve_exact_diagonal(
        rhs=np.array([1.25]), lower=np.array([0.0]), name="kkt_upper"
    )

    np.testing.assert_allclose(d.to_numpy(), [1.0], atol=1e-14, rtol=0.0)
    assert result["converged"] is True
    assert result["raw_gradient_l2"] == pytest.approx(0.25, abs=1e-13)
    assert result["free_set_residual_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["projected_residual_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["n_free"] == 0
    assert result["n_lower_active"] == 0
    assert result["n_upper_active"] == 1


def test_mixed_active_and_free_solution_reports_counts_and_norms():
    """PURPOSE: validate all three box-state reductions in one solve."""
    rhs = np.array([-1.0, 0.50, 2.0, 0.25])
    result, d, _operator = _solve_exact_diagonal(rhs=rhs, lower=np.zeros(4), name="kkt_mixed")

    np.testing.assert_allclose(d.to_numpy(), [0.0, 0.5, 1.0, 0.25], atol=1e-14, rtol=0.0)
    assert result["converged"] is True
    assert result["raw_gradient_l2"] == pytest.approx(math.sqrt(2.0), abs=1e-13)
    assert result["free_set_residual_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["projected_residual_l2"] == pytest.approx(0.0, abs=1e-13)
    assert result["projected_residual_inf"] == pytest.approx(0.0, abs=1e-13)
    assert result["projected_residual_rms"] == pytest.approx(0.0, abs=1e-13)
    assert result["n_free"] == 2
    assert result["n_lower_active"] == 1
    assert result["n_upper_active"] == 1
    assert result["n_free"] + result["n_lower_active"] + result["n_upper_active"] == 4


def test_fista_matches_scipy_bounded_quadratic_solution():
    """PURPOSE: compare the matrix-free constrained solve with an independent optimizer."""
    matrix = np.array([[2.0, -0.3, 0.2], [-0.3, 1.5, -0.1], [0.2, -0.1, 1.0]])
    rhs = np.array([-0.2, 0.75, 1.5])
    lower = np.array([0.1, 0.0, 0.0])
    solver, _operator, d, lb = _build_fista_problem(
        matrix, rhs, initial=np.array([0.7, 0.2, 0.4]), lower=lower, name="kkt_scipy"
    )
    result = solver.solve(
        d,
        lb,
        lipschitz=3.0,
        max_iter=2_000,
        tol=1e-11,
        rtol=0.0,
        check_interval=5,
        adaptive_restart=True,
        verbose=0,
    )

    def objective(x):
        return 0.5 * float(x @ matrix @ x) - float(rhs @ x)

    def jacobian(x):
        return matrix @ x - rhs

    scipy_solution = minimize(
        objective,
        x0=np.array([0.7, 0.2, 0.4]),
        jac=jacobian,
        bounds=list(zip(lower, np.ones_like(lower), strict=True)),
        method="L-BFGS-B",
        options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10_000},
    )
    assert scipy_solution.success, scipy_solution.message
    np.testing.assert_allclose(d.to_numpy(), scipy_solution.x, atol=2e-8, rtol=2e-8)
    assert result["projected_residual_l2"] <= 2e-11


def test_reported_kkt_residual_is_evaluated_at_final_stored_phi():
    """PURPOSE: prevent reuse of ``grad J(y^k)`` after updating ``d^{k+1}``."""
    rhs = np.array([0.7])
    solver, _operator, d, lb = _build_fista_problem(
        np.eye(1), rhs, initial=np.array([0.0]), lower=np.array([0.0]), name="kkt_final_phi"
    )
    result = solver.solve(
        d,
        lb,
        lipschitz=2.0,
        max_iter=3,
        tol=1e-30,
        rtol=0.0,
        check_interval=3,
        adaptive_restart=False,
        verbose=0,
    )

    final_phi = float(d.to_numpy()[0])
    final_gradient = final_phi - rhs[0]
    final_projected = final_phi - np.clip(final_phi - 0.5 * final_gradient, 0.0, 1.0)

    # Reconstruct y^2, the extrapolated point whose gradient produced the third
    # update.  The corrected check overwrites ``solver.g`` with g(d^3), so the
    # stale gradient must be formed independently rather than read from solver
    # workspace after the solve.
    d_1 = 0.5 * rhs[0]
    t_1 = 0.5 * (1.0 + math.sqrt(5.0))
    d_2 = d_1 + 0.5 * (rhs[0] - d_1)
    t_2 = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_1 * t_1))
    y_2 = d_2 + ((t_1 - 1.0) / t_2) * (d_2 - d_1)
    stale_gradient = y_2 - rhs[0]
    stale_projected = final_phi - np.clip(final_phi - 0.5 * stale_gradient, 0.0, 1.0)
    assert abs(final_projected - stale_projected) > 1e-4
    assert float(solver.g.to_numpy()[0]) == pytest.approx(final_gradient, abs=1e-13)
    assert result["raw_gradient_l2"] == pytest.approx(abs(final_gradient), abs=1e-13)
    assert result["free_set_residual_l2"] == pytest.approx(abs(final_gradient), abs=1e-13)
    assert result["projected_residual_l2"] == pytest.approx(abs(final_projected), abs=1e-13)
    assert result["projected_residual_inf"] == pytest.approx(abs(final_projected), abs=1e-13)
    assert result["projected_residual_rms"] == pytest.approx(abs(final_projected), abs=1e-13)
    assert result["n_free"] == 1
    assert result["n_lower_active"] == 0
    assert result["n_upper_active"] == 0
    assert result["residual_norm"] == pytest.approx(abs(final_projected), abs=1e-13)


def test_degenerate_fully_damaged_box_has_disjoint_active_counts():
    """PURPOSE: keep KKT state counts meaningful when irreversibility fixes phi=1."""
    result, d, _operator = _solve_exact_diagonal(
        rhs=np.array([1.0]), lower=np.array([1.0]), name="kkt_fixed_box"
    )

    np.testing.assert_allclose(d.to_numpy(), [1.0], atol=1e-14, rtol=0.0)
    assert result["n_free"] == 0
    assert result["n_lower_active"] == 1
    assert result["n_upper_active"] == 0
    assert result["n_free"] + result["n_lower_active"] + result["n_upper_active"] == 1


def test_kkt_check_uses_one_extra_operator_application_per_check_only():
    """PURPOSE: bound the cost of correctness-first KKT certification."""
    solver, operator, d, lb = _build_fista_problem(
        np.eye(1),
        rhs=np.array([0.73]),
        initial=np.array([0.0]),
        lower=np.array([0.0]),
        name="kkt_operator_cost",
    )
    result = solver.solve(
        d,
        lb,
        lipschitz=2.0,
        max_iter=5,
        tol=1e-30,
        rtol=0.0,
        check_interval=2,
        adaptive_restart=False,
        verbose=0,
    )

    assert result["iterations"] == 5
    assert operator.calls == 5 + 3


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_metric_fista_matches_projected_reference(dtype):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=dtype, **_TI_CACHE)
    n = 16
    m = np.geomspace(1, 1e7, n)
    A = np.diag(m + 2) - np.eye(n, k=1) - np.eye(n, k=-1)
    A[0, 0] -= 1
    A[-1, -1] -= 1
    P = 1.05 * (m + 4)
    rhs = m * np.linspace(-0.2, 1.3, n)
    lower = np.full(n, 0.1)
    initial = np.full(n, 0.2)
    matrix = ti.field(dtype, shape=(n, n))
    matrix.from_numpy(A)

    @ti.kernel
    def apply(out: ti.template(), x: ti.template()):
        for i in range(n):
            v = 0.0
            for j in range(n):
                v += matrix[i, j] * x[j]
            out[i] = v

    solver = FISTASolver(DamageLayout(ndim=1, dims=(n,), kind="scalar"), dtype=dtype)
    solver.finalize()
    x, lb, b, metric = [ti.field(dtype, shape=n) for _ in range(4)]
    for field, values in [(x, initial), (lb, lower), (b, rhs), (metric, P)]:
        field.from_numpy(values)
    solver.set_operator(apply)
    solver.set_rhs(b)
    info = solver.solve(
        x,
        lb,
        diagonal_majorizer=metric,
        stop_units="gradient",
        max_iter=25,
        check_interval=1,
        tol=0,
        verbose=0,
    )
    current = initial.copy()
    y = current.copy()
    t = 1.0
    for _ in range(25):
        candidate = np.clip(y - (A @ y - rhs) / P, lower, 1)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        if np.dot(P * (y - candidate), candidate - current) > 0:
            tn = 1.0
            yn = candidate.copy()
        else:
            yn = candidate + (t - 1) / tn * (candidate - current)
        y, current, t = yn, candidate, tn
    np.testing.assert_allclose(x.to_numpy(), current, atol=2e-6 if dtype == ti.f32 else 1e-10)
    assert info["diagonal_preconditioned"]
    # Invalid metrics cannot silently turn into a convergence claim.
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        metric[0] = bad
        with pytest.raises(ValueError, match="finite and strictly positive"):
            solver.solve(x, lb, diagonal_majorizer=metric, stop_units="gradient", verbose=0)


@pytest.mark.unit
def test_small_scaled_step_does_not_certify_large_physical_residual():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    solver = FISTASolver(DamageLayout(ndim=1, dims=(4,), kind="scalar"), dtype=ti.f64)
    solver.finalize()
    x, lb, rhs, metric = [ti.field(ti.f64, shape=4) for _ in range(4)]
    rhs.fill(1)
    metric.fill(1e12)

    @ti.kernel
    def identity(out: ti.template(), src: ti.template()):
        for i in range(4):
            out[i] = src[i]

    solver.set_operator(identity)
    solver.set_rhs(rhs)
    result = solver.solve(
        x,
        lb,
        diagonal_majorizer=metric,
        stop_units="gradient",
        max_iter=1,
        check_interval=1,
        tol=1e-6,
        verbose=0,
    )
    assert not result["converged"]
    assert result["projected_residual_inf"] > 0.99
    assert np.max(x.to_numpy()) < 1e-10


@pytest.mark.unit
def test_authoritative_certificate_cannot_be_bypassed_by_loose_legacy_stops():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    n = 1000
    solver = FISTASolver(DamageLayout(ndim=1, dims=(n,), kind="scalar"), dtype=ti.f64)
    solver.finalize()
    x, lb, rhs, metric = [ti.field(ti.f64, shape=n) for _ in range(4)]
    x.fill(0.5)
    rhs.fill(0.50000001)
    rhs[0] = 0.52
    metric.fill(1e8)

    @ti.kernel
    def identity(out: ti.template(), src: ti.template()):
        for i in range(n):
            out[i] = src[i]

    solver.set_operator(identity)
    solver.set_rhs(rhs)
    options = {
        "diagonal_majorizer": metric,
        "stop_units": "gradient",
        "certificate_scale": 20.0,
        "certificate_tol": 1e-4,
        "max_iter": 1,
        "check_interval": 1,
        "tol": 100.0,
        "atol_state": 100.0,
        "dtol": 1.0,
        "verbose": 0,
    }
    result = solver.solve(x, lb, **options)
    assert not result["converged"]
    assert result["projected_residual_inf"] == pytest.approx(0.001, rel=1e-6)
    metric.fill(1.0)
    result = solver.solve(x, lb, **options)
    assert result["converged"]
    assert result["stop_reason"] == "kkt_certificate"


@pytest.mark.unit
def test_certificate_rejects_nonfinite_physical_gradient():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    solver = FISTASolver(DamageLayout(ndim=1, dims=(4,), kind="scalar"), dtype=ti.f64)
    solver.finalize()
    x, lb, rhs, metric = [ti.field(ti.f64, shape=4) for _ in range(4)]
    rhs.fill(float("nan"))
    metric.fill(1.0)

    @ti.kernel
    def identity(out: ti.template(), src: ti.template()):
        for i in range(4):
            out[i] = src[i]

    solver.set_operator(identity)
    solver.set_rhs(rhs)
    result = solver.solve(
        x,
        lb,
        diagonal_majorizer=metric,
        stop_units="gradient",
        certificate_scale=20.0,
        certificate_tol=1e-4,
        max_iter=1,
        check_interval=1,
        verbose=0,
    )
    assert not result["converged"]


@ti.data_oriented
class _Identity:
    def __init__(self, n):
        self.n = int(n)

    @ti.kernel
    def apply(self, y: ti.template(), x: ti.template()):
        for i in range(self.n):
            y[i] = x[i]


def _build(rhs, lower, name, initial=None):
    n = len(rhs)
    d = ti.field(dtype=ti.f64, shape=n)
    lb = ti.field(dtype=ti.f64, shape=n)
    b = ti.field(dtype=ti.f64, shape=n)
    ub = ti.field(dtype=ti.f64, shape=n)
    d.from_numpy(np.asarray(np.full(n, 0.0) if initial is None else initial, dtype=np.float64))
    lb.from_numpy(np.asarray(lower, dtype=np.float64))
    b.from_numpy(np.asarray(rhs, dtype=np.float64))
    solver = FISTASolver(DamageLayout(ndim=1, dims=(n,), kind="scalar"), dtype=ti.f64, name=name)
    solver.set_operator(_Identity(n).apply)
    solver.set_rhs(b)
    solver.finalize()
    return solver, d, lb, ub


def _solve(solver, d, lb, **kwargs):
    return solver.solve(
        d,
        lb,
        lipschitz=1.0,
        max_iter=50,
        tol=1e-14,
        rtol=0.0,
        check_interval=1,
        adaptive_restart=False,
        verbose=0,
        **kwargs,
    )


def test_field_upper_bound_clamps_each_dof_at_its_own_cap():
    """PURPOSE: the admissible set is per dof, not one scalar."""
    rhs = np.full(4, 5.0)
    solver, d, lb, ub = _build(rhs, np.zeros(4), "ub_field_clamp")
    caps = np.array([0.999, 1.0, 0.999, 1.0])
    ub.from_numpy(caps)
    result = _solve(solver, d, lb, ub_field=ub)
    np.testing.assert_allclose(d.to_numpy(), caps, atol=1e-14, rtol=0.0)
    assert result["n_upper_active"] == 4
    assert result["projected_residual_inf"] == pytest.approx(0.0, abs=1e-13)
    assert result["raw_gradient_l2"] > 1.0  # the raw gradient does NOT vanish


def test_uniform_field_upper_bound_reproduces_the_scalar_path():
    """PURPOSE: the new facility must not move the historical answer."""
    rhs = np.array([0.2, 5.0, -1.0, 0.75])
    lower = np.array([0.0, 0.0, 0.1, 0.0])
    s1, d1, lb1, _ub1 = _build(rhs, lower, "ub_scalar_ref")
    r1 = _solve(s1, d1, lb1)
    s2, d2, lb2, ub2 = _build(rhs, lower, "ub_field_ones")
    ub2.from_numpy(np.ones(4))
    r2 = _solve(s2, d2, lb2, ub_field=ub2)
    np.testing.assert_array_equal(d1.to_numpy(), d2.to_numpy())
    for key in (
        "n_free",
        "n_lower_active",
        "n_upper_active",
        "iterations",
        "converged",
    ):
        assert r1[key] == r2[key]
    assert r1["projected_residual_inf"] == pytest.approx(r2["projected_residual_inf"], abs=0.0)


def test_feasibility_count_uses_the_same_per_dof_bound():
    """PURPOSE: the violation count must not certify against ``ub = 1``."""
    solver, d, lb, ub = _build(np.zeros(3), np.zeros(3), "ub_field_count")
    d.from_numpy(np.full(3, 0.9))
    ub.from_numpy(np.full(3, 0.5))
    assert solver.count_constraint_violations(d, lb, 1.0) == 0
    assert solver.count_constraint_violations(d, lb, 1.0, ub_field=ub) == 3


def test_projected_grad_norm_honours_the_field_bound():
    solver, d, lb, ub = _build(np.zeros(3), np.zeros(3), "ub_field_pg")
    d.from_numpy(np.full(3, 0.5))
    ub.from_numpy(np.full(3, 0.5))
    g = ti.field(dtype=ti.f64, shape=3)
    g.from_numpy(np.full(3, -1.0))  # pushes the iterate UP, into the cap
    # Against ub = 1 the iterate wants to move; against its own cap it does not.
    assert solver.projected_grad_norm(d, g, lb, 1.0, 1.0) > 0.5
    assert solver.projected_grad_norm(d, g, lb, 1.0, 1.0, ub_field=ub) == pytest.approx(
        0.0, abs=1e-15
    )


L_FLOOR_F64 = 1e-12


@ti.kernel
def _fill_zero(y: ti.template(), x: ti.template()):
    for I in ti.grouped(y):
        y[I] = 0.0


@ti.kernel
def _apply_identity(y: ti.template(), x: ti.template()):
    for I in ti.grouped(y):
        y[I] = x[I]


class TestFistaLipschitzClamp:
    def test_fista_zero_operator_does_not_crash(self):
        n = 8
        ub = 1.0

        # Fields first (default builder), THEN solver (own builder).
        d = ti.field(dtype=ti.f64, shape=n)
        d_old = ti.field(dtype=ti.f64, shape=n)
        rhs = ti.field(dtype=ti.f64, shape=n)

        d_old_host = np.linspace(0.1, 0.4, n, dtype=np.float64)
        for i in range(n):
            d_old[i] = float(d_old_host[i])
            d[i] = float(d_old_host[i]) + 0.1
            rhs[i] = 0.5

        layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
        solver = FISTASolver(layout, dtype=ti.f64)
        solver.set_operator(_fill_zero)
        solver.set_rhs(rhs)
        solver.finalize()

        result = solver.solve(
            d,
            d_old,
            lipschitz=None,  # estimate via power iteration → will hit floor
            max_iter=50,
            tol=1e-6,
            ub_scalar=ub,
            verbose=0,
        )

        assert result["converged"] is True, f"zero-operator FISTA did not converge: {result}"
        # Default check_interval is 10; with a fully-clipped update the
        # projected gradient at the first check is zero → converged.
        assert result["iterations"] <= 10, (
            f"zero-operator should converge in ≤10 iters, got {result['iterations']}"
        )
        assert result["lipschitz_clamped"] is True, (
            f"L_FLOOR clamp did not activate on zero operator: {result}"
        )
        assert result["lipschitz"] == L_FLOOR_F64, (
            f"lipschitz must equal L_FLOOR after clamp; got {result['lipschitz']}"
        )

        # Box projection: d[i] ∈ [d_old[i], ub] at every DOF.
        d_host = d.to_numpy()
        d_old_np = d_old.to_numpy()
        assert np.all(d_host >= d_old_np - 1e-12), (
            f"irreversibility violated: min(d - d_old) = {(d_host - d_old_np).min():.3e}"
        )
        assert np.all(d_host <= ub + 1e-12), (
            f"upper bound violated: max(d) = {d_host.max():.6f} > ub = {ub}"
        )

    def test_fista_nonzero_operator_sets_clamp_false(self):
        n = 8
        ub = 1.0

        d = ti.field(dtype=ti.f64, shape=n)
        d_old = ti.field(dtype=ti.f64, shape=n)
        rhs = ti.field(dtype=ti.f64, shape=n)

        for i in range(n):
            d_old[i] = 0.0
            d[i] = 0.5
            rhs[i] = 0.5

        layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
        solver = FISTASolver(layout, dtype=ti.f64)
        solver.set_operator(_apply_identity)
        solver.set_rhs(rhs)
        solver.finalize()

        result = solver.solve(
            d,
            d_old,
            lipschitz=None,
            max_iter=200,
            tol=1e-8,
            ub_scalar=ub,
            verbose=0,
        )

        assert result["lipschitz_clamped"] is False, (
            f"flag must stay False on nonzero operator; got {result}"
        )
        assert result["lipschitz"] >= L_FLOOR_F64, (
            f"lipschitz must be ≥ L_FLOOR; got {result['lipschitz']:.3e}"
        )
        # Sanity: identity operator has λ_max = 1, with safety_factor 1.1 the
        # estimate should be ~1.1 — far above L_FLOOR.
        assert result["lipschitz"] > 0.1, (
            f"identity-operator L estimate suspiciously low: {result['lipschitz']:.3e}"
        )
