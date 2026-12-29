"""``LBFGSAdapter``: convergence on quadratic and Rosenbrock objectives, Armijo and Wolfe line
searches, the curvature condition and circular history, state reset, and the compensated
triple-dot and history-dot reductions.
"""

# NOTE: no ``from __future__ import annotations`` (Taichi annotation gotcha).
import gc
import math
import sys
import warnings

import numpy as np
import pytest
import taichi as ti
from _helpers.lbfgs import require_device_history

from tisolvers.nonlinear.lbfgs_adapt import LBFGSAdapter
from tisolvers.utils.layout import Layout

# Only initialize Taichi when running a single test (not when running as test harness)
# The test harness spawns subprocess for each test, which will initialize Taichi
if len(sys.argv) == 3 or "pytest" in sys.modules:
    import taichi as ti

    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    from tisolvers.nonlinear.base import NonlinLayout
    from tisolvers.nonlinear.lbfgs_adapt import LBFGSAdapter
else:
    # Running as test harness - defer imports
    ti = None
    LBFGSAdapter = None
    NonlinLayout = None


# =============================================================================
# Test Fixtures and Helper Functions
# =============================================================================


def create_quadratic_problem_adapter(
    n: int, condition_number: float = 10.0, history_backend="auto"
):
    """Factory function to create a quadratic problem using the adapter interface."""

    # Create SPD matrix with controlled condition number
    np.random.seed(42)
    Q, _ = np.linalg.qr(np.random.randn(n, n))
    eigenvalues = np.linspace(1.0, condition_number, n)
    # Suppress spurious numpy warnings from internal matmul operations
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        A = Q @ np.diag(eigenvalues) @ Q.T
    b = np.random.randn(n)
    x_opt = np.linalg.solve(A, b)
    f_opt = -0.5 * b @ x_opt

    # Create layout
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")

    # Create solver
    solver = LBFGSAdapter(
        layout, history_size=10, line_search="armijo", history_backend=history_backend
    )

    # Create fields
    x = solver.build_field("x")
    g = solver.build_field("g")
    loss = ti.field(dtype=ti.f64, shape=())

    solver.place_fields(x, g)
    # loss field auto-placed by shape=()

    # Create problem-specific fields (auto-placed with shape)
    A_field = ti.field(dtype=ti.f64, shape=(n, n))
    b_field = ti.field(dtype=ti.f64, shape=(n,))

    @ti.kernel
    def eval_energy():
        result = 0.0
        for i in range(n):
            for j in range(n):
                result += 0.5 * x[i] * A_field[i, j] * x[j]
            result -= b_field[i] * x[i]
        loss[None] = result

    @ti.kernel
    def eval_grad():
        for i in range(n):
            grad_i = 0.0
            for j in range(n):
                grad_i += A_field[i, j] * x[j]
            grad_i -= b_field[i]
            g[i] = grad_i

    # Set objective and finalize BEFORE from_numpy
    solver.set_objective(eval_energy, eval_grad)
    solver.finalize()

    # Now we can use from_numpy
    A_field.from_numpy(A)
    b_field.from_numpy(b)

    class Problem:
        pass

    prob = Problem()
    prob.n = n
    prob.x = x
    prob.g = g
    prob.loss = loss
    prob.solver = solver
    prob.A = A
    prob.b = b
    prob.x_opt = x_opt
    prob.f_opt = f_opt
    prob.set_x = lambda x_np: x.from_numpy(x_np)
    prob.get_x = lambda: x.to_numpy()

    return prob


def create_rosenbrock_problem_adapter(n: int = 10, **options):
    """Factory function to create a Rosenbrock problem using the adapter interface."""
    assert n % 2 == 0, "n must be even for Rosenbrock"

    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    solver = LBFGSAdapter(
        layout, history_size=10, max_ls_evals=30, **({"line_search": "strong_wolfe"} | options)
    )

    x = solver.build_field("x")
    g = solver.build_field("g")
    loss = ti.field(dtype=ti.f64, shape=())

    solver.place_fields(x, g)
    # loss field auto-placed by shape=()

    n_half = n // 2

    @ti.kernel
    def eval_energy():
        result = 0.0
        for i in range(n_half):
            x_even = x[2 * i]
            x_odd = x[2 * i + 1]
            result += 100.0 * (x_odd - x_even**2) ** 2 + (1.0 - x_even) ** 2
        loss[None] = result

    @ti.kernel
    def eval_grad():
        for i in range(n):
            g[i] = 0.0

        for i in range(n_half):
            x_even = x[2 * i]
            x_odd = x[2 * i + 1]
            g[2 * i] = -400.0 * x_even * (x_odd - x_even**2) - 2.0 * (1.0 - x_even)
            g[2 * i + 1] = 200.0 * (x_odd - x_even**2)

    solver.set_objective(eval_energy, eval_grad)
    solver.finalize()

    class Problem:
        pass

    prob = Problem()
    prob.n = n
    prob.x = x
    prob.g = g
    prob.loss = loss
    prob.solver = solver
    prob.x_opt = np.ones(n)
    prob.f_opt = 0.0
    prob.set_x = lambda x_np: x.from_numpy(x_np)
    prob.get_x = lambda: x.to_numpy()

    return prob


def create_vector_field_problem_adapter(n: int, dim: int = 3):
    """Factory function to create a vector field problem using the adapter interface."""

    layout = NonlinLayout(ndim=1, dims=(n,), kind="vector", vec_dim=dim)
    solver = LBFGSAdapter(layout, history_size=5, line_search="armijo")

    x = solver.build_field("x")
    g = solver.build_field("g")
    loss = ti.field(dtype=ti.f64, shape=())

    solver.place_fields(x, g)
    # loss field auto-placed by shape=()

    @ti.kernel
    def eval_energy():
        result = 0.0
        for i in range(n):
            result += 0.5 * x[i].dot(x[i])
        loss[None] = result

    @ti.kernel
    def eval_grad():
        for i in range(n):
            g[i] = x[i]

    solver.set_objective(eval_energy, eval_grad)
    solver.finalize()

    class Problem:
        pass

    prob = Problem()
    prob.n = n
    prob.dim = dim
    prob.x = x
    prob.g = g
    prob.loss = loss
    prob.solver = solver
    prob.x_opt = np.zeros((n, dim))
    prob.f_opt = 0.0
    prob.set_x = lambda x_np: x.from_numpy(x_np)
    prob.get_x = lambda: x.to_numpy()

    return prob


# =============================================================================
# Test Class: Basic Functionality
# =============================================================================


class TestBasicFunctionality:
    """Test basic L-BFGS optimization using the adapter interface."""

    def test_quadratic_convergence(self):
        """L-BFGS should solve a quadratic problem."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=10.0)

        # Start from random point
        x0 = np.random.randn(n)
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.g, prob.loss, max_iters=50, verbose=False)

        assert result["status"] in ("converged", "converged_f_reduction"), (
            f"Failed to converge: {result['status']}"
        )
        assert result["grad_norm"] < 1e-4, f"Gradient norm too large: {result['grad_norm']}"

        x_final = prob.get_x()
        assert np.allclose(x_final, prob.x_opt, atol=1e-4), (
            f"Solution incorrect: ||x - x*|| = {np.linalg.norm(x_final - prob.x_opt)}"
        )

    def test_rosenbrock_convergence(self):
        """L-BFGS should converge on Rosenbrock."""
        n = 10
        prob = create_rosenbrock_problem_adapter(n)

        # Standard starting point
        x0 = np.zeros(n)
        x0[::2] = -1.2
        x0[1::2] = 1.0
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.g, prob.loss, max_iters=200, verbose=False)

        assert result["f"] < 1e-8, f"Function value too large: {result['f']}"

        x_final = prob.get_x()
        assert np.allclose(x_final, prob.x_opt, atol=1e-3), (
            f"Solution incorrect: ||x - x*|| = {np.linalg.norm(x_final - prob.x_opt)}"
        )

    def test_vector_field_handling(self):
        """L-BFGS should work with ti.Vector.field."""
        n, dim = 100, 3
        prob = create_vector_field_problem_adapter(n, dim)

        # Random starting point
        x0 = np.random.randn(n, dim)
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.g, prob.loss, max_iters=50, verbose=False)

        assert result["status"] in ("converged", "converged_f_reduction")
        assert result["f"] < 1e-15, f"Function value should be ~0: {result['f']}"


# =============================================================================
# Test Class: Line Search
# =============================================================================


class TestLineSearch:
    """Test line search functionality."""

    def test_armijo_condition(self):
        """Verify Armijo condition is satisfied."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=100.0)

        x0 = np.random.randn(n) * 10
        prob.set_x(x0)

        # Set solver fields for direct step() calls
        prob.solver.x = prob.x
        prob.solver.g = prob.g
        prob.solver.loss = prob.loss
        prob.solver.reset()

        # Run a few steps
        for _ in range(10):
            prob.loss[None] = 0.0
            prob.solver._eval_objective()
            f0 = prob.loss[None]

            diags = prob.solver.step()

            if diags["ls_accepted"]:
                f_new = diags["f_new"]
                assert f_new <= f0 + 1e-10, f"Function should decrease: f0={f0}, f_new={f_new}"

    def test_wolfe_line_search(self):
        """Test Strong Wolfe line search."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=10.0)

        # Recreate with Wolfe
        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        solver = LBFGSAdapter(layout, line_search="strong_wolfe")

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64, shape=())
        solver.place_fields(x, g)
        # loss field auto-placed by shape=()

        A_field = ti.field(dtype=ti.f64, shape=(n, n))
        b_field = ti.field(dtype=ti.f64, shape=(n,))

        @ti.kernel
        def eval_energy():
            result = 0.0
            for i in range(n):
                for j in range(n):
                    result += 0.5 * x[i] * A_field[i, j] * x[j]
                result -= b_field[i] * x[i]
            loss[None] = result

        @ti.kernel
        def eval_grad():
            for i in range(n):
                grad_i = 0.0
                for j in range(n):
                    grad_i += A_field[i, j] * x[j]
                grad_i -= b_field[i]
                g[i] = grad_i

        solver.set_objective(eval_energy, eval_grad)
        solver.finalize()

        # Now we can use from_numpy
        A_field.from_numpy(prob.A)
        b_field.from_numpy(prob.b)
        x0 = np.random.randn(n)
        x.from_numpy(x0)

        result = solver.solve(x, g, loss, max_iters=50, verbose=False)

        assert result["status"] in ("converged", "converged_f_reduction"), (
            f"Failed with Wolfe: {result['status']}"
        )


# =============================================================================
# Test Class: History Management
# =============================================================================


class TestHistoryManagement:
    """Test L-BFGS history updates."""

    def test_curvature_condition(self):
        """Verify curvature pairs are accepted when s^T y > 0."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=10.0)

        x0 = np.random.randn(n)
        prob.set_x(x0)

        # Set solver fields for direct step() calls
        prob.solver.x = prob.x
        prob.solver.g = prob.g
        prob.solver.loss = prob.loss
        prob.solver.reset()

        accepted_count = 0
        for _ in range(20):
            prob.solver.step()
            if prob.solver.curvature_ok_flag[None] == 1:
                accepted_count += 1

        assert accepted_count >= 15, f"Too few curvature pairs accepted: {accepted_count}/20"

    def test_gamma_last_stability(self):
        """Verify gamma_last only updates on accepted pairs."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=10.0)

        x0 = np.random.randn(n)
        prob.set_x(x0)

        # Set solver fields for direct step() calls
        prob.solver.x = prob.x
        prob.solver.g = prob.g
        prob.solver.loss = prob.loss
        prob.solver.reset()

        gamma_values = []
        for _ in range(20):
            prob.solver.step()
            gamma_values.append(prob.solver.gamma_last[None])

        for gamma in gamma_values:
            assert gamma > 0, f"Gamma should be positive: {gamma}"
            assert gamma < 1e10, f"Gamma too large: {gamma}"

    def test_history_circular_buffer(self):
        """Verify history buffer wraps correctly."""
        n = 10
        history_size = 5
        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        solver = LBFGSAdapter(layout, history_size=history_size)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64, shape=())
        solver.place_fields(x, g)
        # loss field auto-placed by shape=()

        # Simple quadratic
        @ti.kernel
        def eval_energy():
            result = 0.0
            for i in range(n):
                result += 0.5 * x[i] * x[i]
            loss[None] = result

        @ti.kernel
        def eval_grad():
            for i in range(n):
                g[i] = x[i]

        solver.set_objective(eval_energy, eval_grad)
        solver.finalize()

        # Set solver fields for direct step() calls
        solver.x = x
        solver.g = g
        solver.loss = loss
        solver.reset()

        x0 = np.random.randn(n)
        x.from_numpy(x0)

        for _ in range(history_size * 3):
            solver.step()

        assert solver.m_size[None] <= history_size, (
            f"History size exceeded: {solver.m_size[None]} > {history_size}"
        )
        assert 0 <= solver.head[None] < history_size, (
            f"Head index out of bounds: {solver.head[None]}"
        )


# =============================================================================
# Test Class: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Test edge cases and robustness."""

    def test_near_optimum_start(self):
        """Verify behavior when starting near optimum."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=10.0)

        x0 = prob.x_opt + np.random.randn(n) * 1e-8
        prob.set_x(x0)

        result = prob.solver.solve(
            prob.x, prob.g, prob.loss, max_iters=10, tol=1e-10, verbose=False
        )

        assert result["iters"] <= 5, f"Too many iterations near optimum: {result['iters']}"

    def test_zero_gradient(self):
        """Verify behavior when gradient is exactly zero."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=10.0)

        prob.set_x(prob.x_opt)

        result = prob.solver.solve(
            prob.x, prob.g, prob.loss, max_iters=10, tol=1e-10, verbose=False
        )

        assert result["status"] in ("converged", "converged_f_reduction"), (
            f"Should recognize optimum: {result['status']}"
        )
        assert result["iters"] <= 2, "Should converge in 1-2 iterations at optimum"

    def test_large_scale(self):
        """Test with larger problem size."""
        n = 500
        prob = create_quadratic_problem_adapter(n, condition_number=100.0)

        x0 = np.random.randn(n)
        prob.set_x(x0)

        result = prob.solver.solve(
            prob.x, prob.g, prob.loss, max_iters=300, tol=1e-6, verbose=False
        )

        assert result["grad_norm"] < 1e-3, f"Failed on large problem: {result['grad_norm']}"


# =============================================================================
# Test Class: State Management
# =============================================================================


class TestStateManagement:
    """Test solver state management."""

    def test_reset_clears_history(self):
        """Verify reset() clears history correctly."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=10.0)

        x0 = np.random.randn(n)
        prob.set_x(x0)

        # Set solver fields for direct step() calls
        prob.solver.x = prob.x
        prob.solver.g = prob.g
        prob.solver.loss = prob.loss
        prob.solver.reset()

        # Run some iterations
        for _ in range(10):
            prob.solver.step()

        assert prob.solver.m_size[None] > 0, "History should be populated"

        # Reset
        prob.solver.reset()

        assert prob.solver.m_size[None] == 0, "History should be cleared"
        assert prob.solver.head[None] == 0, "Head should be reset"
        assert prob.solver.gamma_last[None] == 1.0, "Gamma should be reset to 1.0"

    def test_multiple_solves(self):
        """Verify solver can be reused for multiple optimizations."""
        n = 10
        prob = create_quadratic_problem_adapter(n, condition_number=10.0)

        for run in range(3):
            x0 = np.random.randn(n)
            prob.set_x(x0)
            prob.solver.reset()

            result = prob.solver.solve(prob.x, prob.g, prob.loss, max_iters=50, verbose=False)

            assert result["grad_norm"] < 1e-4, (
                f"Run {run + 1} failed to converge: {result['grad_norm']}"
            )


# =============================================================================
# Run Tests
# =============================================================================


MODES = ("pairwise", "kahan")


@pytest.mark.parametrize("mode", MODES)
def test_lbfgs_triple_dots_matches_reference(mode):
    n = 200_000
    layout = Layout(ndim=1, dims=(n,), kind="scalar")
    solver = LBFGSAdapter(layout, history_size=3, reduction_mode=mode)
    s, y = (solver.build_field(nm) for nm in ("s_vec", "y_vec"))
    solver.place_fields(s, y)
    solver.finalize()

    rng = np.random.default_rng(21)
    sn, yn = rng.standard_normal(n), rng.standard_normal(n)
    s.from_numpy(sn)
    y.from_numpy(yn)

    solver.sTy[None] = 0.0
    solver.yTy[None] = 0.0
    solver.sTs[None] = 0.0
    solver._triple_dots(s, y, solver.sTy, solver.yTy, solver.sTs)

    for got, truth in (
        (float(solver.sTy[None]), math.fsum((sn * yn).tolist())),
        (float(solver.yTy[None]), math.fsum((yn * yn).tolist())),
        (float(solver.sTs[None]), math.fsum((sn * sn).tolist())),
    ):
        assert abs(got - truth) <= 1e-12 * max(abs(truth), 1.0)


def test_lbfgs_triple_dots_lanes_do_not_alias():
    """The three outputs must be three DIFFERENT sums (lane mix-up guard)."""
    n = 50_000
    layout = Layout(ndim=1, dims=(n,), kind="scalar")
    solver = LBFGSAdapter(layout, history_size=3)
    s, y = (solver.build_field(nm) for nm in ("s_vec", "y_vec"))
    solver.place_fields(s, y)
    solver.finalize()

    rng = np.random.default_rng(22)
    # scale s and y very differently so the three sums cannot coincide
    sn = 3.0 * rng.standard_normal(n)
    yn = 0.1 * rng.standard_normal(n)
    s.from_numpy(sn)
    y.from_numpy(yn)

    solver._triple_dots(s, y, solver.sTy, solver.yTy, solver.sTs)
    sTy, yTy, sTs = (float(solver.sTy[None]), float(solver.yTy[None]), float(solver.sTs[None]))
    assert yTy > 0.0 and sTs > 0.0
    assert sTs > 100.0 * yTy  # s is ~30x larger, so s·s is ~900x y·y
    assert abs(sTy) < sTs


@pytest.mark.parametrize("mode", MODES)
def test_lbfgs_dot_history_matches_reference(mode):
    n = 100_000
    m = 4
    layout = Layout(ndim=1, dims=(n,), kind="scalar")
    solver = LBFGSAdapter(layout, history_size=m, reduction_mode=mode)
    (vec,) = (solver.build_field("vec"),)
    solver.place_fields(vec)
    solver.finalize()

    rng = np.random.default_rng(23)
    hist = rng.standard_normal((m, n))
    vn = rng.standard_normal(n)
    solver.s_hist.from_numpy(hist)
    vec.from_numpy(vn)

    for idx in range(m):
        solver.dot_acc[None] = 0.0
        solver._dot_history(solver.s_hist, idx, vec, solver.dot_acc)
        truth = math.fsum((hist[idx] * vn).tolist())
        assert abs(float(solver.dot_acc[None]) - truth) <= 1e-12 * max(abs(truth), 1.0)


@pytest.mark.parametrize("mode", MODES)
def test_lbfgs_minimizes_a_quadratic_in_both_modes(mode):
    """End-to-end: both modes still drive a separable quadratic to its minimum."""
    n = 512
    layout = Layout(ndim=1, dims=(n,), kind="scalar")

    solver = LBFGSAdapter(layout, history_size=5, reduction_mode=mode)
    x = solver.build_field("x")
    g = solver.build_field("g")
    solver.place_fields(x, g)
    loss = ti.field(dtype=ti.f64, shape=())

    w_field = ti.field(dtype=ti.f64, shape=(n,))
    t_field = ti.field(dtype=ti.f64, shape=(n,))

    @ti.kernel
    def eval_energy():
        result = 0.0
        for i in range(n):
            d = x[i] - t_field[i]
            result += 0.5 * w_field[i] * d * d
        loss[None] = result

    @ti.kernel
    def eval_grad():
        for i in range(n):
            g[i] = w_field[i] * (x[i] - t_field[i])

    solver.set_objective(eval_energy, eval_grad)
    solver.finalize()

    rng = np.random.default_rng(24)
    w_np = rng.uniform(1.0, 10.0, n)
    t_np = rng.standard_normal(n)
    w_field.from_numpy(w_np)
    t_field.from_numpy(t_np)
    x.from_numpy(np.zeros(n))

    result = solver.solve(x, g, loss, max_iters=300, tol=1e-10)
    assert result["status"].startswith("converged"), (
        f"L-BFGS did not converge in {mode} mode: {result}"
    )
    assert result["iters"] > 1, "test problem was too easy to exercise the recursion"
    np.testing.assert_allclose(x.to_numpy(), t_np, rtol=1e-4, atol=1e-6)


def test_iteration_guard_separates_lbfgs_direction_and_history():
    from tisolvers.utils.transfer_guard import TransferGuard

    problem = create_quadratic_problem_adapter(4, history_backend="host")
    records = []
    with TransferGuard(on_record=records.append):
        result = problem.solver.solve(problem.x, problem.g, problem.loss, max_iters=3)

    setup, first, second, warm, summary = records
    assert setup["type"] == "setup" and setup["iteration"] == 0
    assert [first["iteration"], second["iteration"]] == [1, 2]
    assert result["iters"] == summary["iterations"] == 3
    assert first["solve_id"] == second["solve_id"] == summary["solve_id"]
    for row, count, size in ((first, 1, 4), (second, 6, 36)):
        direction = row["sections"]["two_loop"]["scalar_read"]
        assert (direction["count"], direction["bytes"]) == (count, size)
        indexed = row["sections"]["two_loop"]["indexed_read"]
        expected_indexed = 0 if row is first else 3
        assert (indexed["count"], indexed["bytes"]) == (expected_indexed, 8 * expected_indexed)
        history = row["sections"]["history_update"]["scalar_read"]
        assert (history["count"], history["bytes"]) == (7, 44)
        assert row["kinds"]["scalar_read"]["seconds"] >= direction["seconds"] + history["seconds"]
    for name, mean in summary["section_mean_host_wait_seconds"].items():
        assert (
            mean
            == sum(
                sum(
                    m["seconds"]
                    for k, m in row["sections"][name].items()
                    if k != "kernel_arg_upload"
                )
                for row in (first, second, warm)
            )
            / 3
        )
        assert summary["steady_state_iterations"] == 1
        assert summary["section_steady_state_mean_host_wait_seconds"][name] == sum(
            v["seconds"] for k, v in warm["sections"][name].items() if k != "kernel_arg_upload"
        )
        assert summary["section_steady_state_mean_backlog_seconds"][name] == sum(
            v["backlog_seconds"] for v in warm["sections"][name].values()
        )


def test_device_iteration_guard_and_host_agreement():
    from tisolvers.utils.transfer_guard import TransferGuard

    require_device_history()
    host, device = [create_quadratic_problem_adapter(16, 50, b) for b in ("host", "device")]

    def solve(p):
        return p.solver.solve(p.x, p.g, p.loss, tol=1e-9)

    expected = solve(host)
    records = []
    with TransferGuard(on_record=records.append):
        actual = solve(device)
    assert actual["iters"] == expected["iters"] > 10
    assert actual["status"] == expected["status"]
    for key in ("f", "grad_norm"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(device.x.to_numpy(), host.x.to_numpy(), rtol=1e-10, atol=1e-12)
    assert len(records[1:-1]) == actual["iters"]
    for row in records[1:-1]:
        if row["iteration"] > 1:
            assert row["sections"]["two_loop"]["kernel_arg_upload"]["count"] > 0
        for section in ("two_loop", "history_update"):
            for kind in ("scalar_read", "indexed_read", "kernel_return", "to_numpy"):
                assert row["sections"][section][kind]["count"] == 0


@pytest.mark.parametrize("fast_math", [False, True])
def test_device_history_breakdowns(fast_math, taichi_suite_init):
    taichi_suite_init(default_fp=ti.f64, fast_math=fast_math)
    require_device_history()
    problem = create_quadratic_problem_adapter(2, history_backend="device")
    solver = problem.solver
    solver.x, solver.g, solver.loss = problem.x, problem.g, problem.loss
    solver.finalize()
    solver.reset()
    solver.q.fill(1)
    solver.p.fill(2)
    solver._update_history(solver.q, solver.p)
    for s, y in [(0, 1), (1, 0), (1, -1), (1e-8, 1e-8), (np.nan, 1), (1, np.nan)]:
        solver.q.fill(s)
        solver.p.fill(y)
        solver._update_history(solver.q, solver.p)
        assert solver.curvature_ok_flag[None] == 0
        assert (solver.m_size[None], solver.head[None], solver.gamma_last[None]) == (1, 1, 0.5)
    solver.rho[solver.M - 1] = np.nan
    solver.g.fill(1)
    solver._compute_direction(depth_bound=solver._accepted_steps)
    np.testing.assert_array_equal(solver.p.to_numpy(), [-0.5, -0.5])
    solver._accepted_steps = 0
    solver._compute_direction()
    np.testing.assert_array_equal(solver.p.to_numpy(), [-0.5, -0.5])
    solver.p.fill(1)
    result = solver._gTp_and_sd_fallback(solver.g)
    assert result.used_sd and result.slope == -2
    solver.p.fill(np.inf)
    result = solver._gTp_and_sd_fallback(solver.g)
    assert result.used_sd and math.isnan(result.slope)
    solver.p.fill(np.nan)
    result = solver._gTp_and_sd_fallback(solver.g)
    assert not result.used_sd and math.isnan(result.slope)
    solver.max_ls_evals = 0
    assert solver.step()["ls_failed"]
    assert (solver.m_size[None], solver.head[None], solver.gamma_last[None]) == (0, 0, 1.0)


@pytest.mark.parametrize("line_search", ["armijo", "strong_wolfe"])
def test_rosenbrock_history_backends(line_search):
    require_device_history()
    results = []
    for backend in ("host", "device"):
        p = create_rosenbrock_problem_adapter(2, history_backend=backend, line_search=line_search)
        p.set_x(np.zeros(2) if line_search == "armijo" else np.array([-1.2, 1.0]))
        result = p.solver.solve(p.x, p.g, p.loss, max_iters=200, tol=1e-9)
        results.append((result, p.get_x()))
    (host, x), (device, y) = results
    assert host["status"] == device["status"] and host["status"].startswith("converged")
    assert abs(host["iters"] - device["iters"]) <= 1 and host["iters"] > 10
    np.testing.assert_allclose(
        [host["f"], host["grad_norm"]], [device["f"], device["grad_norm"]], rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kind", ["scalar", "vector", "matrix"])
@pytest.mark.parametrize("mode,gamma", [("kahan", "(sTy)/(yTy)"), ("pairwise", "(sTs)/(sTy)")])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
def test_quadratic_history_backends(kind, mode, gamma, dtype, taichi_suite_init):
    taichi_suite_init(default_fp=dtype)
    require_device_history()
    n = 16
    layout = Layout(ndim=1, dims=(n,), kind=kind, vec_dim=2, mat_dim=2)

    def run(backend):
        solver = LBFGSAdapter(
            layout,
            dtype=dtype,
            history_size=3,
            reduction_mode=mode,
            gamma_rule=gamma,
            history_backend=backend,
        )
        x, g = solver.build_field("x"), solver.build_field("g")
        solver.place_fields(x, g)
        loss = ti.field(dtype, shape=())

        @ti.kernel
        def objective():
            for i in range(n):
                val = x[i] * x[i]
                if ti.static(kind == "scalar"):
                    loss[None] += 0.5 * (1 + i) * val
                else:
                    loss[None] += 0.5 * (1 + i) * val.sum()

        @ti.kernel
        def gradient():
            for i in range(n):
                g[i] = (1 + i) * x[i]

        solver.set_objective(objective, gradient)
        solver.finalize()
        shape = {"scalar": (n,), "vector": (n, 2), "matrix": (n, 2, 2)}[kind]
        x.from_numpy(np.random.default_rng(81).uniform(0.2, 1, size=shape))
        result = solver.solve(x, g, loss, max_iters=180, tol=1e-5 if dtype == ti.f32 else 1e-9)
        return result, x.to_numpy()

    host, x = run("host")
    device, y = run("device")
    assert host["status"].startswith("converged") and device["status"] == host["status"]
    assert host["iters"] > 10 and abs(host["iters"] - device["iters"]) <= (
        3 if dtype == ti.f32 else 1
    )
    # Partial sums can round differently across atomic orders and compensated folds.
    rtol, atol = (1e-4, 1e-5) if dtype == ti.f32 else (1e-10, 1e-12)
    np.testing.assert_allclose(
        [host["f"], host["grad_norm"]], [device["f"], device["grad_norm"]], rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)


@pytest.mark.parametrize("boxed", [False, True])
def test_solve_rebinds_fields(boxed):
    from tisolvers.nonlinear.lbfgs_box import LBFGSBoxAdapter

    require_device_history()

    def run(backend):
        cls = LBFGSBoxAdapter if boxed else LBFGSAdapter
        solver = cls(Layout(ndim=1, dims=(2,), kind="scalar"), history_backend=backend)
        loss = ti.field(ti.f64, shape=())
        lower = ti.field(ti.f64, shape=2)
        pairs = [(ti.field(ti.f64, shape=2), ti.field(ti.f64, shape=2)) for _ in range(2)]
        solver.finalize()
        lower.fill(-2.0)

        @ti.kernel
        def energy(x: ti.template()):
            for i in x:
                loss[None] += 0.5 * (i + 1) * x[i] ** 2

        @ti.kernel
        def gradient(x: ti.template(), g: ti.template()):
            for i in x:
                g[i] = (i + 1) * x[i]

        results = []
        for (x, g), values in zip(pairs, ([0.4, 0.3], [0.8, 0.1]), strict=True):
            x.from_numpy(np.array(values))
            solver.set_objective(lambda x=x: energy(x), lambda x=x, g=g: gradient(x, g))
            result = solver.solve(x, g, loss, *([lower] if boxed else []), max_iters=3)
            assert result["iterations" if boxed else "iters"] >= 2
            results.append((result["status"], result["f"], x.to_numpy(), g.to_numpy()))
        return results, pairs[0][0].to_numpy()

    host, first_host = run("host")
    device, first_device = run("device")
    for expected, actual in zip(host, device, strict=True):
        assert actual[0] == expected[0]
        for left, right in zip(actual[1:], expected[1:], strict=True):
            np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(first_device, first_host, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("at_minimum", [False, True])
def test_a_solve_without_iterations_returns_the_start(at_minimum):
    problem = create_quadratic_problem_adapter(6)
    start = problem.x_opt if at_minimum else np.ones(6)
    problem.set_x(start)
    result = problem.solver.solve(problem.x, problem.g, problem.loss, max_iters=0, tol=1e-6)
    gradient = problem.A @ start - problem.b
    assert (result["status"], result["iters"]) == ("converged" if at_minimum else "max_iters", 0)
    energy = 0.5 * start @ problem.A @ start - problem.b @ start
    assert result["f"] == pytest.approx(energy, rel=1e-12)
    assert result["grad_norm"] == pytest.approx(np.linalg.norm(gradient), rel=1e-12, abs=1e-12)
    assert np.array_equal(problem.get_x(), start)
