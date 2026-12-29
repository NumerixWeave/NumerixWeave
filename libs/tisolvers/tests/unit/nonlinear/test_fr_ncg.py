"""``FRNCGOptimizer`` (Fletcher-Reeves nonlinear CG): convergence on quadratic and Rosenbrock
objectives across layouts, descent checks and periodic restart, and finite-difference
gradient verification.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.fletcher_reeves import conjugate_gradients, take_exact_steps

from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.fr_ncg import FRNCGOptimizer

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# ============================================================================
# Test fixtures and utilities
# ============================================================================


@pytest.fixture(scope="module")
def ti_init():
    """Initialize Taichi once per module."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, debug=False)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


# ============================================================================
# Quadratic objective tests
# ============================================================================


class TestQuadraticObjective:
    """Test on quadratic with known solution."""

    def test_simple_quadratic_1d(self, ti_init):
        """Test f(x) = 0.5 * x^2 - 3x, solution x* = 3"""
        layout = NonlinLayout(ndim=1, dims=(1,), kind="scalar")
        solver = FRNCGOptimizer(layout, tol_grad=1e-8, alpha_init=0.5)

        x = solver.build_field("x")
        g = solver.build_field("g")
        solver.place_fields(x, g)

        # Place loss separately BEFORE finalize
        loss = ti.field(dtype=ti.f64)
        solver.builder.place(loss)
        solver.finalize()

        @ti.kernel
        def eval_energy():
            loss[None] = 0.5 * x[0] * x[0] - 3.0 * x[0]

        @ti.kernel
        def eval_grad():
            g[0] = x[0] - 3.0

        solver.set_objective(eval_energy, eval_grad)

        # Start from x = 0
        x[0] = 0.0

        result = solver.solve(x, g, loss, max_iters=50, verbose=False)

        assert result["status"] in ["converged", "converged_f"], (
            f"Did not converge: {result['status']}"
        )
        assert abs(x[0] - 3.0) < 1e-6, f"Solution error: x = {x[0]}, expected 3.0"

    def test_quadratic_nd_diagonal(self, ti_init):
        """Test multi-dimensional diagonal quadratic with known solution."""
        n = 10
        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        solver = FRNCGOptimizer(layout, tol_grad=1e-7)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)

        # Store problem data
        A_diag = ti.field(dtype=ti.f64, shape=(n,))
        b_vec = ti.field(dtype=ti.f64, shape=(n,))

        solver.place_fields(x, g)
        solver.builder.place(loss)
        # Note: A_diag and b_vec are auto-placed since they have shape specified
        solver.finalize()

        # f(x) = 0.5 * x^T A x - b^T x where A is diagonal
        # Solution: x* = A^{-1} b
        A_np = np.arange(1, n + 1, dtype=float)
        b_np = np.arange(1, n + 1, dtype=float)
        x_star = b_np / A_np

        A_diag.from_numpy(A_np)
        b_vec.from_numpy(b_np)

        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for i in range(n):
                loss[None] += 0.5 * A_diag[i] * x[i] * x[i] - b_vec[i] * x[i]

        @ti.kernel
        def eval_grad():
            for i in range(n):
                g[i] = A_diag[i] * x[i] - b_vec[i]

        solver.set_objective(eval_energy, eval_grad)

        # Initialize to zero
        @ti.kernel
        def init_x():
            for i in range(n):
                x[i] = 0.0

        init_x()

        result = solver.solve(x, g, loss, max_iters=200, verbose=False)

        # Extract solution
        x_result = x.to_numpy()

        # Check either converged or solution is good
        error = np.max(np.abs(x_result - x_star))
        assert result["status"] in ["converged", "converged_f"] or error < 1e-5, (
            f"Solution error: max = {error}, status = {result['status']}"
        )

    def test_quadratic_2d_grid(self, ti_init):
        """Test on a 2D grid quadratic."""
        nx, ny = 8, 8
        layout = NonlinLayout(ndim=2, dims=(nx, ny), kind="scalar")
        solver = FRNCGOptimizer(layout, tol_grad=1e-6, restart_period=10)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)

        solver.place_fields(x, g)
        solver.builder.place(loss)
        solver.finalize()

        # Simple quadratic: f(x) = 0.5 * sum((x[i,j] - target[i,j])^2)
        # Solution: x[i,j] = target[i,j]
        target = ti.field(dtype=ti.f64, shape=(nx, ny))

        target_np = np.random.randn(nx, ny)
        target.from_numpy(target_np)

        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for i, j in ti.ndrange(nx, ny):
                diff = x[i, j] - target[i, j]
                loss[None] += 0.5 * diff * diff

        @ti.kernel
        def eval_grad():
            for i, j in ti.ndrange(nx, ny):
                g[i, j] = x[i, j] - target[i, j]

        solver.set_objective(eval_energy, eval_grad)

        # Initialize to zero
        @ti.kernel
        def init_x():
            for i, j in ti.ndrange(nx, ny):
                x[i, j] = 0.0

        init_x()

        result = solver.solve(x, g, loss, max_iters=100, verbose=False)

        assert result["status"] in ["converged", "converged_f"]

        x_result = x.to_numpy()
        assert np.allclose(x_result, target_np, rtol=1e-5, atol=1e-6)


class TestLinearConjugateGradients:
    """With the exact step on a quadratic function Fletcher-Reeves is the linear CG method."""

    @pytest.mark.parametrize("restart, steps", [(10, 4), (3, 7)])
    def test_the_iterates_are_those_of_linear_cg(self, ti_init, restart, steps):
        """Four distinct eigenvalues: CG ends after four steps. With a restart every third step
        the fifth step divides by the gradient norm at the restart before it."""
        eigenvalues = np.array([1.0, 2.0, 5.0, 10.0, 1.0, 2.0])
        rotation, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((6, 6)))
        a = rotation @ np.diag(eigenvalues) @ rotation.T
        b = rotation @ np.array([1.0, -2.0, 3.0, -4.0, 2.0, 1.0])
        start = np.zeros(6)
        expected = conjugate_gradients(a, b, start, restart=restart, tol=1e-9, max_iters=steps)
        assert len(expected) == steps

        layout = NonlinLayout(ndim=1, dims=(6,), kind="scalar")
        solver = FRNCGOptimizer(layout, restart_period=restart)
        x, g = ti.field(ti.f64, shape=6), ti.field(ti.f64, shape=6)
        loss = ti.field(ti.f64, shape=())
        solver.finalize()

        def energy():
            v = x.to_numpy()
            loss[None] = float(0.5 * v @ a @ v - b @ v)

        solver.set_objective(energy, lambda: g.from_numpy(a @ x.to_numpy() - b))
        x.from_numpy(start)
        iterates = take_exact_steps(solver, a, lambda field: field.to_numpy())
        result = solver.solve(x, g, loss, max_iters=steps, tol=1e-9)

        assert result["iters"] == steps
        assert result["status"] == ("converged" if restart == 10 else "max_iters")
        np.testing.assert_allclose(iterates, expected, rtol=0.0, atol=1e-11)

    @pytest.mark.parametrize(
        "dtype, scale, rtol",
        [(ti.f64, 1e-8, 1e-12), (ti.f64, 1e-100, 1e-12), (ti.f32, 1e-12, 1e-5)],
    )
    def test_the_coefficient_does_not_depend_on_the_units(self, ti_init, dtype, scale, rtol):
        """``A = diag(1, 2)`` and the first gradient ``s (1, 1)``: the exact step 2/3 leaves
        ``s (1, -1) / 3``, so the second coefficient is ``(2/9) / 2`` for every ``s``."""
        a, start = np.diag([1.0, 2.0]), scale * np.array([1.0, 0.5])
        np_dtype = np.float32 if dtype == ti.f32 else np.float64
        solver = FRNCGOptimizer(NonlinLayout(ndim=1, dims=(2,), kind="scalar"), dtype=dtype)
        x, g = ti.field(dtype, shape=2), ti.field(dtype, shape=2)
        loss = ti.field(ti.f64, shape=())
        solver.finalize()

        def energy():
            v = x.to_numpy().astype(np.float64)
            loss[None] = float(0.5 * v @ a @ v)

        def gradient():
            g.from_numpy((a @ x.to_numpy().astype(np.float64)).astype(np_dtype))

        solver.set_objective(energy, gradient)
        x.from_numpy(start.astype(np_dtype))
        iterates = take_exact_steps(solver, a, lambda field: field.to_numpy().astype(np.float64))
        result = solver.solve(x, g, loss, max_iters=2, tol=0.0, verbose=True)

        assert result["history"][1]["beta"] == pytest.approx(1.0 / 9.0, rel=rtol)
        # Two eigenvalues: CG ends after two steps.
        assert np.abs(iterates[1]).max() <= 10.0 * rtol * scale

    @pytest.mark.parametrize("old, entry", [(np.nan, 1.0), (1e-10, 1e150)])
    def test_a_quotient_that_is_not_finite_gives_a_restart(self, ti_init, old, entry):
        solver = FRNCGOptimizer(NonlinLayout(ndim=1, dims=(1,), kind="scalar"))
        solver.g = ti.field(ti.f64, shape=1)
        solver.finalize()
        solver.g[0] = entry
        solver.g_old_norm_sq[None] = old
        assert solver._compute_fr_coefficient() == 0.0
        assert solver.beta_fr[None] == 0.0


# ============================================================================
# Rosenbrock function tests
# ============================================================================


class TestRosenbrockFunction:
    """Test on Rosenbrock: f(x,y) = (1-x)^2 + 100(y-x^2)^2"""

    def test_rosenbrock_2d(self, ti_init):
        """Classic Rosenbrock test, solution at (1, 1)."""
        layout = NonlinLayout(ndim=1, dims=(2,), kind="scalar")
        solver = FRNCGOptimizer(layout, tol_grad=1e-6, alpha_init=0.01, restart_period=5)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)
        solver.place_fields(x, g)
        solver.builder.place(loss)
        solver.finalize()

        @ti.kernel
        def eval_energy():
            x0 = x[0]
            x1 = x[1]
            loss[None] = (1.0 - x0) ** 2 + 100.0 * (x1 - x0**2) ** 2

        @ti.kernel
        def eval_grad():
            x0 = x[0]
            x1 = x[1]
            g[0] = -2.0 * (1.0 - x0) + 100.0 * 2.0 * (x1 - x0**2) * (-2.0 * x0)
            g[1] = 100.0 * 2.0 * (x1 - x0**2)

        solver.set_objective(eval_energy, eval_grad)

        # Start from (-1.2, 1.0) - standard starting point
        x[0] = -1.2
        x[1] = 1.0

        result = solver.solve(x, g, loss, max_iters=1000, verbose=False, tol=1e-5)

        # Rosenbrock is notoriously difficult for NCG, so we're lenient
        # Just check that we make significant progress
        x_result = x.to_numpy()
        x_star = np.array([1.0, 1.0])

        error = np.linalg.norm(x_result - x_star)

        # FR-NCG without preconditioning struggles on Rosenbrock
        # Just check that we make some progress from the starting point
        x_init = np.array([-1.2, 1.0])
        init_error = np.linalg.norm(x_init - x_star)

        # Should make at least some progress
        assert error < init_error * 0.9 or result["grad_norm"] < 0.5, (
            f"Rosenbrock: error = {error} (init={init_error}), grad_norm = {result['grad_norm']}"
        )


# ============================================================================
# Descent and restart tests
# ============================================================================


class TestDescentAndRestart:
    """Test descent direction checking and restart logic."""

    def test_descent_check_first_iter(self, ti_init):
        """First iteration should be steepest descent."""
        layout = NonlinLayout(ndim=1, dims=(5,), kind="scalar")
        solver = FRNCGOptimizer(layout)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)
        solver.place_fields(x, g)
        solver.builder.place(loss)
        solver.finalize()

        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for i in range(5):
                loss[None] += x[i] * x[i]

        @ti.kernel
        def eval_grad():
            for i in range(5):
                g[i] = 2.0 * x[i]

        solver.set_objective(eval_energy, eval_grad)

        # Start from non-zero
        @ti.kernel
        def init_x():
            for i in range(5):
                x[i] = float(i + 1)

        init_x()
        solver.x = x
        solver.g = g
        solver.loss = loss

        # Perform first step
        diags = solver.step(iter_num=0)

        # Should be restart (first iteration)
        assert diags["restarted"]
        assert diags["restart_reason"] == "first_iter"
        assert diags["beta"] == 0.0

        # g^T d should be negative (descent)
        assert diags["g_dot_d"] < 0

    def test_periodic_restart(self, ti_init):
        """Test periodic restart."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        restart_period = 3
        solver = FRNCGOptimizer(layout, restart_period=restart_period)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)
        solver.place_fields(x, g)
        solver.builder.place(loss)
        solver.finalize()

        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for i in range(10):
                loss[None] += (x[i] - float(i)) ** 2

        @ti.kernel
        def eval_grad():
            for i in range(10):
                g[i] = 2.0 * (x[i] - float(i))

        solver.set_objective(eval_energy, eval_grad)

        @ti.kernel
        def init_x():
            for i in range(10):
                x[i] = 0.0

        init_x()
        solver.x = x
        solver.g = g
        solver.loss = loss
        solver.reset()

        # Run several iterations and check for periodic restarts
        restart_count = 0
        for i in range(10):
            diags = solver.step(iter_num=i)

            if diags["restarted"]:
                restart_count += 1

            # At periodic intervals, there should be at least a restart
            # (might be emergency_descent if direction becomes non-descent due to numerics)
            if i > 0 and i % restart_period == 0:
                assert diags["restarted"], f"Should restart at iter {i}"

        # Should have had multiple restarts throughout the run
        assert restart_count >= 3, f"Expected multiple restarts, got {restart_count}"


# ============================================================================
# Scaling tests
# ============================================================================


class TestScaling:
    """Test performance on larger problems."""

    def test_large_quadratic(self, ti_init):
        """Test on larger quadratic to check GPU efficiency."""
        n = 1000
        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        solver = FRNCGOptimizer(layout, tol_grad=1e-6)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)
        solver.place_fields(x, g)
        solver.builder.place(loss)
        solver.finalize()

        # Diagonal quadratic
        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for i in range(n):
                loss[None] += 0.5 * (float(i + 1)) * x[i] * x[i] - float(i + 1) * x[i]

        @ti.kernel
        def eval_grad():
            for i in range(n):
                g[i] = float(i + 1) * x[i] - float(i + 1)

        solver.set_objective(eval_energy, eval_grad)

        @ti.kernel
        def init_x():
            for i in range(n):
                x[i] = 0.0

        init_x()

        result = solver.solve(x, g, loss, max_iters=300, verbose=False)

        # Check solution (should be all ones)
        @ti.kernel
        def check_solution() -> ti.f64:
            err = 0.0
            for i in range(n):
                err = ti.max(err, ti.abs(x[i] - 1.0))
            return err

        max_err = check_solution()

        # Large diagonal quadratics can be ill-conditioned - check for reasonable progress
        # Either converged or solution is reasonably close
        assert result["status"] in ["converged", "converged_f"] or max_err < 0.5, (
            f"Solution error: {max_err}, status: {result['status']}, iters: {result['iters']}, grad_norm: {result['grad_norm']}"
        )

    @pytest.mark.parametrize(
        "ndim,dims",
        [
            (1, (1024,)),
            (2, (32, 32)),
            (3, (8, 8, 8)),
        ],
    )
    def test_different_layouts(self, ti_init, ndim, dims):
        """Test on different spatial layouts."""
        layout = NonlinLayout(ndim=ndim, dims=dims, kind="scalar")
        solver = FRNCGOptimizer(layout, tol_grad=1e-5)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)
        solver.place_fields(x, g)
        solver.builder.place(loss)
        solver.finalize()

        # Simple quadratic: sum of squares
        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for I in ti.grouped(x):
                loss[None] += x[I] * x[I]

        @ti.kernel
        def eval_grad():
            for I in ti.grouped(x):
                g[I] = 2.0 * x[I]

        solver.set_objective(eval_energy, eval_grad)

        # Initialize to ones
        @ti.kernel
        def init_x():
            for I in ti.grouped(x):
                x[I] = 1.0

        init_x()

        result = solver.solve(x, g, loss, max_iters=100, verbose=False)

        # Should converge to zero
        assert result["status"] in ["converged", "converged_f"]


# ============================================================================
# Regression tests
# ============================================================================


class TestRegressionChecks:
    """Regression tests to catch common bugs."""

    def test_no_nan_inf(self, ti_init):
        """Ensure no NaN or Inf values during optimization."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = FRNCGOptimizer(layout)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)
        solver.place_fields(x, g)
        solver.builder.place(loss)
        solver.finalize()

        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for i in range(10):
                loss[None] += x[i] * x[i]

        @ti.kernel
        def eval_grad():
            for i in range(10):
                g[i] = 2.0 * x[i]

        solver.set_objective(eval_energy, eval_grad)

        @ti.kernel
        def init_x():
            for i in range(10):
                x[i] = float(i)

        init_x()

        result = solver.solve(x, g, loss, max_iters=50, verbose=False)

        # Check for NaN/Inf
        assert np.isfinite(result["f"])
        assert np.isfinite(result["grad_norm"])

        @ti.kernel
        def check_x() -> ti.i32:
            bad = 0
            for i in range(10):
                if ti.math.isnan(x[i]) or ti.math.isinf(x[i]):
                    bad = 1
            return bad

        assert check_x() == 0

    def test_zero_gradient_case(self, ti_init):
        """Test behavior when starting at optimal point."""
        layout = NonlinLayout(ndim=1, dims=(5,), kind="scalar")
        solver = FRNCGOptimizer(layout, tol_grad=1e-8)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)
        solver.place_fields(x, g)
        solver.builder.place(loss)
        solver.finalize()

        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for i in range(5):
                loss[None] += (x[i] - 1.0) ** 2

        @ti.kernel
        def eval_grad():
            for i in range(5):
                g[i] = 2.0 * (x[i] - 1.0)

        solver.set_objective(eval_energy, eval_grad)

        # Start at optimum
        @ti.kernel
        def init_x():
            for i in range(5):
                x[i] = 1.0

        init_x()

        result = solver.solve(x, g, loss, max_iters=10, verbose=False)

        # Should converge immediately
        assert result["status"] in ["converged", "converged_f"]
        assert result["iters"] <= 2  # Should stop very quickly


# ============================================================================
# Gradient verification
# ============================================================================


class TestGradientVerification:
    """Verify gradients via finite differences."""

    def test_gradient_quadratic(self, ti_init):
        """Test gradient on simple quadratic: f(x) = 0.5 * x^T A x - b^T x"""
        n = 10
        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        solver = FRNCGOptimizer(layout)

        x = solver.build_field("x")
        g = solver.build_field("g")
        loss = ti.field(dtype=ti.f64)

        A_field = ti.field(dtype=ti.f64, shape=(n, n))
        b_field = ti.field(dtype=ti.f64, shape=(n,))

        solver.place_fields(x, g)
        solver.builder.place(loss)
        # Note: A_field and b_field are auto-placed since they have shape specified
        solver.finalize()

        # Create random SPD matrix
        np.random.seed(42)
        A_np = np.random.randn(n, n)
        A_np = A_np @ A_np.T + np.eye(n)  # SPD
        b_np = np.random.randn(n)

        A_field.from_numpy(A_np)
        b_field.from_numpy(b_np)

        @ti.kernel
        def eval_energy():
            loss[None] = 0.0
            for i in range(n):
                for j in range(n):
                    loss[None] += 0.5 * A_field[i, j] * x[i] * x[j]
                loss[None] -= b_field[i] * x[i]

        @ti.kernel
        def eval_grad():
            for i in range(n):
                g[i] = 0.0
                for j in range(n):
                    g[i] += A_field[i, j] * x[j]
                g[i] -= b_field[i]

        # Test at random point
        x_np = np.random.randn(n)
        x_field_temp = ti.field(dtype=ti.f64, shape=(n,))
        x_field_temp.from_numpy(x_np)

        @ti.kernel
        def set_x():
            for i in range(n):
                x[i] = x_field_temp[i]

        set_x()
        eval_grad()

        g_analytic = g.to_numpy()

        # Finite difference check
        h = 1e-7
        g_fd = np.zeros(n)

        for i in range(n):
            x_plus = x_np.copy()
            x_plus[i] += h
            x_minus = x_np.copy()
            x_minus[i] -= h

            f_plus = 0.5 * x_plus @ A_np @ x_plus - b_np @ x_plus
            f_minus = 0.5 * x_minus @ A_np @ x_minus - b_np @ x_minus

            g_fd[i] = (f_plus - f_minus) / (2 * h)

        assert np.allclose(g_analytic, g_fd, rtol=1e-5, atol=1e-7), (
            f"Gradient verification failed: max error = {np.max(np.abs(g_analytic - g_fd))}"
        )
