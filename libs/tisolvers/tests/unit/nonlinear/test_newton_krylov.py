"""``NewtonKrylov``: convergence with GMRES, BiCGSTAB, CG and FGMRES inner solves, line search
and Eisenstat-Walker forcing, masked finite-difference JVPs, tangent and preconditioner
update-frequency gating, restart escalation on inner stagnation, and retained diagnostics.
"""

import gc
import math

import numpy as np
import pytest
import taichi as ti
from taichi.lang.field import ScalarField

from tisolvers.linear import GMRESSolverFusedV2
from tisolvers.linear.base import PreconditionerBase
from tisolvers.linear.fgmres import FGMRESSolver

# Import the solver
# NOTE: no ``from __future__ import annotations`` (Taichi annotation gotcha).
from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import (
    FREQ_EVERY_N,
    FREQ_PER_NEWTON,
    FREQ_PER_STEP,
    NewtonKrylov,
    _parse_freq,
    _validate_freq_coarseness,
)
from tisolvers.utils.layout import Layout
from tisolvers.utils.partials import InvalidResidual

# Initialize Taichi
ti.init(arch=ti.cpu, default_fp=ti.f64)


# =============================================================================
# Test Fixtures
# =============================================================================


def create_scalar_cubic_problem(n: int = 10):
    """
    Create a scalar cubic equation problem: x^3 - x - 2 = 0
    Solution: x ≈ 1.5214 for each component
    """
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    solver = NewtonKrylov(layout, method="gmres", krylov_maxiter=50)

    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def eval_residual():
        for i in x:
            F[i] = x[i] ** 3 - x[i] - 2.0

    solver.set_residual(eval_residual)

    # Analytical solution
    x_exact = np.full(n, 1.5214)  # Approximate root of x^3 - x - 2 = 0

    class Problem:
        pass

    prob = Problem()
    prob.solver = solver
    prob.x = x
    prob.F = F
    prob.x_exact = x_exact
    prob.set_x = lambda x_np: x.from_numpy(x_np)
    prob.get_x = lambda: x.to_numpy()

    return prob


def create_nonlinear_system_problem(n: int = 10):
    """
    Create a coupled nonlinear system:
    F_i = x_i^2 + x_{i+1}^2 - 1 = 0 (for i < n-1)
    F_{n-1} = x_{n-1}^2 - 0.25 = 0

    Has solution x_i = 1/sqrt(2) for i < n-1, x_{n-1} = 0.5
    """
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    solver = NewtonKrylov(layout, method="gmres", krylov_maxiter=100)

    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def eval_residual():
        for i in range(n - 1):
            F[i] = x[i] ** 2 + x[i + 1] ** 2 - 1.0
        F[n - 1] = x[n - 1] ** 2 - 0.25

    solver.set_residual(eval_residual)

    # Approximate solution
    x_exact = np.full(n, 1.0 / np.sqrt(2))
    x_exact[-1] = 0.5

    class Problem:
        pass

    prob = Problem()
    prob.solver = solver
    prob.x = x
    prob.F = F
    prob.x_exact = x_exact
    prob.set_x = lambda x_np: x.from_numpy(x_np)
    prob.get_x = lambda: x.to_numpy()

    return prob


def create_broyden_problem(n: int = 10):
    """
    Broyden tridiagonal problem:
    F_i = (3 - 2*x_i)*x_i - x_{i-1} - 2*x_{i+1} + 1
    with boundary handling.
    """
    layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
    solver = NewtonKrylov(layout, method="gmres", krylov_maxiter=100)

    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def eval_residual():
        for i in range(n):
            Fi = (3.0 - 2.0 * x[i]) * x[i] + 1.0
            if i > 0:
                Fi -= x[i - 1]
            if i < n - 1:
                Fi -= 2.0 * x[i + 1]
            F[i] = Fi

    solver.set_residual(eval_residual)

    # Initial guess: zeros or small values work
    x_exact = None  # No simple closed form

    class Problem:
        pass

    prob = Problem()
    prob.solver = solver
    prob.x = x
    prob.F = F
    prob.x_exact = x_exact
    prob.set_x = lambda x_np: x.from_numpy(x_np)
    prob.get_x = lambda: x.to_numpy()

    return prob


def create_vector_field_problem(n: int = 20, dim: int = 2):
    """
    Vector field problem: F(x) = x + x^3 = 0
    Solution: x = 0
    """
    layout = NonlinLayout(ndim=1, dims=(n,), kind="vector", vec_dim=dim)
    solver = NewtonKrylov(layout, method="gmres", krylov_maxiter=50)

    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def eval_residual():
        for i in range(n):
            for d in ti.static(range(dim)):
                F[i][d] = x[i][d] + x[i][d] ** 3

    solver.set_residual(eval_residual)

    x_exact = np.zeros((n, dim))

    class Problem:
        pass

    prob = Problem()
    prob.solver = solver
    prob.x = x
    prob.F = F
    prob.x_exact = x_exact
    prob.set_x = lambda x_np: x.from_numpy(x_np)
    prob.get_x = lambda: x.to_numpy()

    return prob


# =============================================================================
# Test Class: Basic Functionality
# =============================================================================


class TestBasicFunctionality:
    """Test basic Newton-Krylov functionality."""

    def test_scalar_cubic_equation(self):
        """Solve scalar cubic equation."""
        prob = create_scalar_cubic_problem(n=10)

        # Initial guess
        x0 = np.ones(10) * 1.0
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged", f"Failed to converge: {result['status']}"
        assert result["F_norm"] < 1e-6, f"Residual too large: {result['F_norm']}"

        x_final = prob.get_x()
        # Check that x^3 - x - 2 ≈ 0
        residual = x_final**3 - x_final - 2.0
        assert np.allclose(residual, 0.0, atol=1e-5), (
            f"Solution incorrect: max residual = {np.max(np.abs(residual))}"
        )

    def test_nonlinear_system(self):
        """Solve coupled nonlinear system."""
        prob = create_nonlinear_system_problem(n=10)

        # Initial guess
        x0 = np.ones(10) * 0.6
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.F, max_iters=30, tol=1e-8, verbose=False)

        assert result["status"] == "converged", f"Failed to converge: {result['status']}"
        assert result["F_norm"] < 1e-6, f"Residual too large: {result['F_norm']}"

    def test_broyden_tridiagonal(self):
        """Solve Broyden tridiagonal problem."""
        prob = create_broyden_problem(n=10)

        # Initial guess
        x0 = np.ones(10) * (-1.0)
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.F, max_iters=30, tol=1e-8, verbose=False)

        assert result["status"] in ("converged", "max_iters"), (
            f"Unexpected status: {result['status']}"
        )
        assert result["F_norm"] < 1e-4, f"Residual too large: {result['F_norm']}"

    def test_vector_field_system(self):
        """Solve vector field nonlinear system."""
        prob = create_vector_field_problem(n=20, dim=2)

        # Initial guess near solution
        x0 = np.random.randn(20, 2) * 0.5
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged", f"Failed to converge: {result['status']}"
        assert result["F_norm"] < 1e-6, f"Residual too large: {result['F_norm']}"

        x_final = prob.get_x()
        assert np.allclose(x_final, 0.0, atol=1e-4), (
            f"Solution should be zero: max = {np.max(np.abs(x_final))}"
        )


# =============================================================================
# Test Class: Krylov Methods
# =============================================================================


class TestKrylovMethods:
    """Test different Krylov methods."""

    def test_gmres_method(self):
        """Test with GMRES."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", krylov_restart=10)

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 2 - 4.0

        solver.set_residual(eval_residual)

        x.fill(1.0)
        result = solver.solve(x, F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged", f"GMRES failed: {result['status']}"
        assert result["F_norm"] < 1e-6

    def test_bicgstab_method(self):
        """Test with BiCGSTAB."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = NewtonKrylov(layout, method="bicgstab")

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 2 - 4.0

        solver.set_residual(eval_residual)

        x.fill(1.0)
        result = solver.solve(x, F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged", f"BiCGSTAB failed: {result['status']}"
        assert result["F_norm"] < 1e-6

    def test_cg_method(self):
        """Test with CG (for symmetric problems)."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = NewtonKrylov(layout, method="cg")

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        # Simple problem with symmetric positive definite Jacobian.
        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] + x[i] ** 3

        solver.set_residual(eval_residual)

        x.fill(0.5)
        result = solver.solve(x, F, max_iters=20, tol=1e-6, verbose=False)

        # CG may not converge for non-symmetric Jacobians, but should make progress
        assert result["F_norm"] < 1.0


# =============================================================================
# Test Class: Line Search
# =============================================================================


class TestLineSearch:
    """Test line search functionality."""

    def test_with_line_search(self):
        """Test with line search enabled."""
        prob = create_scalar_cubic_problem(n=10)

        # Bad initial guess to test line search
        x0 = np.ones(10) * 5.0
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.F, max_iters=30, tol=1e-8, verbose=False)

        # Should still converge with line search
        assert result["status"] in ("converged", "max_iters")
        assert result["F_norm"] < 1.0

    def test_without_line_search(self):
        """Test without line search."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", line_search=False)

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 3 - x[i] - 2.0

        solver.set_residual(eval_residual)

        # Good initial guess (doesn't need line search)
        x.fill(1.5)
        result = solver.solve(x, F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged"

    def test_adaptive_c1_preserves_steady_modified_newton_descent(self):
        """A ratio-0.5 modified-Newton direction must remain admissible."""
        n = 8
        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        solver = NewtonKrylov(
            layout,
            method="gmres",
            armijo_c1_adapt=True,
            eta_choice="constant",
            eta_constant=1e-10,
            krylov_maxiter=20,
        )
        x = solver.build_field("modified_newton_x")
        residual_field = solver.build_field("modified_newton_residual")
        solver.place_fields(x, residual_field)
        solver.finalize()

        @ti.kernel
        def residual():
            for i in x:
                residual_field[i] = x[i] - 1.0

        @ti.kernel
        def surrogate_jvp(out: ti.template(), direction: ti.template()):
            for i in direction:
                out[i] = 2.0 * direction[i]

        solver.set_residual(residual)
        solver.set_jacobian_vector_product(surrogate_jvp)
        x.fill(0.0)

        result = solver.solve(
            x,
            residual_field,
            max_iters=40,
            tol=1e-10,
            collect_history=True,
        )

        assert result["status"] == "converged"
        assert result["iters"] == 35
        assert all(step["ls_success"] for step in result["history"])
        assert all(step["alpha"] == pytest.approx(1.0) for step in result["history"])
        assert solver.armijo_c1 <= solver._armijo_c1_initial


# =============================================================================
# Test Class: Forcing Terms
# =============================================================================


class TestForcingTerms:
    """Test forcing term strategies."""

    def test_constant_forcing(self):
        """Test with constant forcing term."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="constant", eta_constant=1e-3)

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 2 - 4.0

        solver.set_residual(eval_residual)

        x.fill(1.0)
        result = solver.solve(x, F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged"

    def test_eisenstat_walker_forcing(self):
        """Test with Eisenstat-Walker forcing term."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 2 - 4.0

        solver.set_residual(eval_residual)

        x.fill(1.0)
        result = solver.solve(x, F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged"

    def test_eisenstat_walker_bootstraps_from_eta_initial(self):
        """The first EW forcing term should use eta_initial (canonical EW96 value: 0.5), independent of eta_constant which only governs the constant strategy."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(
            layout,
            method="gmres",
            eta_choice="eisenstat_walker",
            eta_constant=1e-3,
            eta_initial=0.5,
        )

        eta = solver._compute_forcing_term(
            F_norm=5.0,
            F_norm_old=float("inf"),
            eta_old=solver.eta_initial,
        )

        assert eta == solver.eta_initial
        assert eta != solver.eta_constant  # Decoupled from constant path

    def test_eisenstat_walker_eta_initial_independent_of_eta_constant(self):
        """eta_initial must be independent of eta_constant — switching from constant to EW must not silently inherit a tight constant tolerance as the EW seed."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        # Mimic a config that had a tight constant target but is now using EW.
        solver = NewtonKrylov(
            layout,
            method="gmres",
            eta_choice="eisenstat_walker",
            eta_constant=1e-6,  # very tight (legacy from constant mode)
            eta_initial=0.5,
        )
        eta = solver._compute_forcing_term(
            F_norm=10.0,
            F_norm_old=float("inf"),
            eta_old=solver.eta_initial,
        )
        assert eta == 0.5  # bootstrap uses eta_initial, not eta_constant

    def test_eisenstat_walker_choice2_basic(self):
        """Choice 2 formula: eta = gamma * (F_k / F_{k-1})^alpha when no safeguard binds (eta_old small enough that the floor is inactive)."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")

        # eta_old = 0.05 -> gamma*eta_old^2 = 0.00225 < 0.1 floor threshold
        # ratio = 0.5 -> eta_A = 0.9 * 0.25 = 0.225
        eta = solver._compute_forcing_term(F_norm=1.0, F_norm_old=2.0, eta_old=0.05)
        assert eta == pytest.approx(0.225, rel=1e-12)

    def test_eisenstat_walker_floor_binds_when_eta_old_large(self):
        """When gamma*eta_old^alpha > 0.1 the safeguard floor must bind: eta_k must NOT fall below gamma*eta_old^alpha even if Choice 2 says so."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")

        # eta_old = 0.5 -> floor = 0.9 * 0.25 = 0.225 > 0.1 (active)
        # ratio = 0.01 -> eta_A = 0.9 * 1e-4 = 9e-5 (lucky undershoot)
        # Correct EW: eta = max(9e-5, 0.225) = 0.225
        eta = solver._compute_forcing_term(F_norm=0.01, F_norm_old=1.0, eta_old=0.5)
        assert eta == pytest.approx(0.225, rel=1e-12)

    def test_eisenstat_walker_floor_inactive_when_eta_old_small(self):
        """When gamma*eta_old^alpha <= 0.1 the safeguard does NOT activate: eta is allowed to drop freely toward small values."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")

        # eta_old = 0.1 -> floor = 0.9 * 0.01 = 0.009 < 0.1 (inactive)
        # ratio = 0.01 -> eta_A = 9e-5
        # Correct EW: eta = 9e-5 (no floor)
        eta = solver._compute_forcing_term(F_norm=0.01, F_norm_old=1.0, eta_old=0.1)
        assert eta == pytest.approx(9e-5, rel=1e-12)

    def test_eisenstat_walker_eta_max_caps_growth(self):
        """When the residual ratio is large (slow Newton progress), eta_A could exceed eta_max=0.9 — must be clamped down."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")

        # ratio = 1.5 -> eta_A = 0.9 * 2.25 = 2.025 -> capped at 0.9
        eta = solver._compute_forcing_term(F_norm=1.5, F_norm_old=1.0, eta_old=0.05)
        assert eta == pytest.approx(0.9, rel=1e-12)

    def test_eisenstat_walker_can_grow_back_up(self):
        """Regression test for the inverted-safeguard bug: after eta has been small, it must be ALLOWED to grow back up if Newton's progress slows down."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")

        # eta_old = 1e-4 -> floor = 0.9 * 1e-8 = 9e-9 < 0.1 (inactive)
        # ratio = 0.5 (slow Newton) -> eta_A = 0.9 * 0.25 = 0.225
        # Correct EW: eta = 0.225 (free to grow)
        # Buggy implementation would have returned min(0.225, 0.9*1e-4) = 9e-5
        eta = solver._compute_forcing_term(F_norm=0.5, F_norm_old=1.0, eta_old=1e-4)
        assert eta == pytest.approx(0.225, rel=1e-12)
        assert eta > 1e-3  # explicit guard against the old buggy ceiling

    def test_eisenstat_walker_oversolving_guard_binds_near_tol(self):
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")
        solver._tol_current = 1e-8  # mimic solve(tol=1e-8)

        # Choice 2: ratio=0.01 -> eta_A = 0.9*1e-4 = 9e-5
        # F_norm=2e-8 -> oversolving guard = 0.5*1e-8/2e-8 = 0.25
        # Correct EW: eta = max(9e-5, 0.25) = 0.25
        eta = solver._compute_forcing_term(F_norm=2e-8, F_norm_old=2e-6, eta_old=0.01)
        assert eta == pytest.approx(0.25, rel=1e-12)

    def test_eisenstat_walker_oversolving_guard_inactive_far_from_tol(self):
        """When ||F|| is far above tol, the oversolving guard must not bite — Choice 2's eta dominates."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")
        solver._tol_current = 1e-8

        # Choice 2: ratio=0.5 -> eta_A = 0.9*0.25 = 0.225
        # F_norm=1.0 -> oversolving guard = 0.5*1e-8/1.0 = 5e-9 (inactive)
        eta = solver._compute_forcing_term(F_norm=1.0, F_norm_old=2.0, eta_old=0.05)
        assert eta == pytest.approx(0.225, rel=1e-12)

    def test_eisenstat_walker_oversolving_guard_skipped_when_tol_unset(self):
        """When _tol_current is None (e.g."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")
        assert solver._tol_current is None

        # Same setup as the "binds" test, but without tol — guard is skipped.
        eta = solver._compute_forcing_term(F_norm=2e-8, F_norm_old=2e-6, eta_old=0.01)
        # No guard, no floor (eta_floor=0.9*0.01^2=9e-5 < 0.1) -> Choice 2 wins
        assert eta == pytest.approx(9e-5, rel=1e-12)

    def test_solve_clears_tol_current_after_return(self):
        """solve() must clear the transient EW tolerance guard on every exit path."""
        layout = NonlinLayout(ndim=1, dims=(4,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres", eta_choice="eisenstat_walker")

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 2 - 4.0

        solver.set_residual(eval_residual)

        x.fill(2.0)
        converged = solver.solve(x, F, max_iters=10, tol=1e-10, verbose=False)
        assert converged["status"] == "converged"
        assert solver._tol_current is None

        x.fill(1.0)
        exhausted = solver.solve(x, F, max_iters=0, tol=1e-6, verbose=False)
        assert exhausted["status"] == "max_iters"
        assert solver._tol_current is None


# =============================================================================
# Test Class: Custom Jacobian
# =============================================================================


class TestCustomJacobian:
    """Test custom Jacobian-vector products."""

    def test_user_jacobian_vector_product(self):
        """Test with user-provided Jacobian-vector product."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres")

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)

        # Create a temporary field for J*v
        v_temp = solver.build_field("v_temp")
        solver.place_fields(v_temp)
        solver.finalize()

        # Problem: F(x) = x^2 - 4, so J(x) = diag(2*x)
        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 2 - 4.0

        @ti.kernel
        def jacobian_vector_product(out: ti.template(), v: ti.template()):
            """J(x) * v = diag(2*x) * v"""
            for i in x:
                out[i] = 2.0 * x[i] * v[i]

        solver.set_residual(eval_residual)
        solver.set_jacobian_vector_product(jacobian_vector_product)

        x.fill(1.0)
        result = solver.solve(x, F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged"
        assert result["F_norm"] < 1e-6


# =============================================================================
# Test Class: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Test edge cases and robustness."""

    def test_near_solution_start(self):
        """Test when starting very close to solution."""
        prob = create_scalar_cubic_problem(n=10)

        # Start very close to solution
        x0 = np.full(10, 1.5214)
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.F, max_iters=10, tol=1e-10, verbose=False)

        assert result["status"] == "converged"
        assert result["iters"] <= 3, f"Should converge quickly: {result['iters']} iters"

    def test_at_solution(self):
        """Test when starting exactly at solution."""
        layout = NonlinLayout(ndim=1, dims=(10,), kind="scalar")
        solver = NewtonKrylov(layout, method="gmres")

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 2 - 4.0

        solver.set_residual(eval_residual)

        # Start at solution
        x.fill(2.0)

        result = solver.solve(x, F, max_iters=10, tol=1e-10, verbose=False)

        assert result["status"] == "converged"
        assert result["iters"] <= 1

    def test_large_system(self):
        """Test with larger system."""
        prob = create_scalar_cubic_problem(n=500)

        x0 = np.ones(500) * 1.0
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.F, max_iters=30, tol=1e-6, verbose=False)

        assert result["status"] in ("converged", "max_iters")
        assert result["F_norm"] < 1e-3


# =============================================================================
# Test Class: Diagnostics
# =============================================================================


class TestDiagnostics:
    """Test diagnostic information."""

    def test_iteration_counts(self):
        """Test that iteration counts are reported."""
        prob = create_scalar_cubic_problem(n=10)
        x0 = np.ones(10) * 1.0
        prob.set_x(x0)

        result = prob.solver.solve(prob.x, prob.F, max_iters=20, tol=1e-8, verbose=False)

        assert "iters" in result
        assert "total_krylov_iters" in result
        assert result["iters"] > 0
        assert result["total_krylov_iters"] > 0

    def test_inner_solves_at_the_cap_are_counted(self):
        """``krylov_cap_hits`` counts the iterations whose inner solve ended at the cap."""
        prob = create_broyden_problem(n=30)
        solver = prob.solver
        solver.krylov_maxiter = 2
        solver.eta_choice = "constant"
        solver.eta_constant = 1e-10
        prob.set_x(np.full(30, -1.0))

        result = solver.solve(prob.x, prob.F, max_iters=4, tol=1e-30, collect_history=True)

        capped = sum(int(h["krylov_info"]) == 1 for h in result["history"])
        assert capped >= 1
        assert result["krylov_cap_hits"] == capped
        assert result["krylov_maxiter"] == 2
        assert result["krylov_method"] == "gmres"

        prob_free = create_broyden_problem(n=10)
        prob_free.set_x(np.full(10, -1.0))
        free = prob_free.solver.solve(prob_free.x, prob_free.F, max_iters=20, tol=1e-8)
        assert free["status"] == "converged"
        assert free["krylov_cap_hits"] == 0

    def test_verbose_output(self):
        """Test verbose output doesn't crash."""
        prob = create_scalar_cubic_problem(n=5)
        x0 = np.ones(5) * 1.0
        prob.set_x(x0)

        # Should not crash with verbose=True
        result = prob.solver.solve(prob.x, prob.F, max_iters=10, tol=1e-8, verbose=True)

        assert result["status"] == "converged"


# =============================================================================
# Run Tests
# =============================================================================


def _fd_problem(dtype, *, epsilon):
    layout = NonlinLayout.scalar(ndim=1, dims=(3,))
    solver = NewtonKrylov(
        layout,
        dtype=dtype,
        method="fgmres",
        finite_diff_epsilon=epsilon,
        krylov_restart=2,
        krylov_maxiter=4,
        line_search=False,
    )
    x = solver.build_field("nk_fgmres_x")
    F = solver.build_field("nk_fgmres_F")
    direction = solver.build_field("nk_fgmres_direction")
    out = solver.build_field("nk_fgmres_out")
    scratch = solver.build_field("nk_fgmres_residual_scratch")
    solver.place_fields(x, F, direction, out, scratch)
    solver.finalize()

    @ti.kernel
    def residual():
        for i in x:
            F[i] = x[i] * x[i] - 2.0
            scratch[i] = x[i] + 11.0

    solver.set_residual(residual)
    solver.x = x
    solver.F = F
    return solver, x, F, direction, out, scratch, residual


def test_method_dispatches_to_fgmres():
    solver = NewtonKrylov(
        NonlinLayout.scalar(ndim=1, dims=(2,)),
        method="fgmres",
        krylov_restart=2,
        krylov_maxiter=2,
    )
    assert isinstance(solver.linear_solver, FGMRESSolver)


@pytest.mark.parametrize(
    ("dtype", "epsilon", "rtol", "atol"),
    [(ti.f32, 1e-3, 3e-3, 3e-3), (ti.f64, 1e-7, 2e-7, 2e-7)],
)
def test_masked_fd_jvp_matches_analytic_and_restores_state(dtype, epsilon, rtol, atol):
    solver, x, F, direction, out, _, residual = _fd_problem(dtype, epsilon=epsilon)
    active = ti.field(ti.i32, shape=())
    active[None] = 1
    x0 = np.array([1.25, -0.75, 2.0])
    v0 = np.array([0.5, -1.5, 0.25])
    if dtype == ti.f32:
        x0 = x0.astype(np.float32)
        v0 = v0.astype(np.float32)
    x.from_numpy(x0)
    direction.from_numpy(v0)
    residual()
    F0 = F.to_numpy().copy()

    solver._jacobian_vector_product_masked(out, direction, active)

    np.testing.assert_allclose(out.to_numpy(), 2.0 * x0 * v0, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(x.to_numpy(), x0)
    np.testing.assert_array_equal(F.to_numpy(), F0)
    assert solver.residual_evaluations == 1


def test_masked_fd_zero_direction_and_inactive_slot_produce_zero():
    solver, x, _, direction, out, _, residual = _fd_problem(ti.f64, epsilon=1e-7)
    active = ti.field(ti.i32, shape=())
    x.from_numpy(np.array([1.0, 2.0, 3.0]))
    direction.fill(0.0)
    out.fill(9.0)
    residual()

    active[None] = 1
    solver._jacobian_vector_product_masked(out, direction, active)
    np.testing.assert_array_equal(out.to_numpy(), np.zeros(3))

    direction.fill(2.0)
    out.fill(float("nan"))
    active[None] = 0
    solver._jacobian_vector_product_masked(out, direction, active)
    np.testing.assert_array_equal(out.to_numpy(), np.zeros(3))


def test_masked_fd_restores_x_and_F_when_residual_raises():
    solver, x, F, direction, out, _, _ = _fd_problem(ti.f64, epsilon=1e-7)
    active = ti.field(ti.i32, shape=())
    active[None] = 1
    x0 = np.array([1.0, 2.0, 3.0])
    F0 = np.array([4.0, 5.0, 6.0])
    x.from_numpy(x0)
    F.from_numpy(F0)
    direction.fill(1.0)

    @ti.kernel
    def corrupt_live_fields():
        for i in x:
            x[i] = -100.0
            F[i] = -200.0

    def raising_residual():
        corrupt_live_fields()
        raise RuntimeError("residual failure")

    solver.set_residual(raising_residual)
    with pytest.raises(RuntimeError, match="residual failure"):
        solver._jacobian_vector_product_masked(out, direction, active)

    np.testing.assert_array_equal(x.to_numpy(), x0)
    np.testing.assert_array_equal(F.to_numpy(), F0)


@pytest.mark.parametrize(
    ("dtype", "epsilon", "direction_value"),
    [(ti.f64, 1e-7, float("nan")), (ti.f32, 1e-300, 1.0)],
)
def test_invalid_fd_norm_or_field_step_poison_output(dtype, epsilon, direction_value):
    solver, x, F, direction, out, _, residual = _fd_problem(dtype, epsilon=epsilon)
    active = ti.field(ti.i32, shape=())
    active[None] = 1
    x.fill(1.0)
    direction.fill(direction_value)
    residual()

    solver._jacobian_vector_product_masked(out, direction, active)

    assert np.isnan(out.to_numpy()).all()
    np.testing.assert_array_equal(x.to_numpy(), np.ones(3, dtype=x.to_numpy().dtype))
    np.testing.assert_array_equal(F.to_numpy(), -np.ones(3, dtype=F.to_numpy().dtype))


@pytest.mark.parametrize(
    ("dtype", "epsilon", "tol", "solution_atol"),
    [(ti.f32, 1e-3, 2e-5, 2e-4), (ti.f64, 1e-7, 1e-7, 2e-6)],
)
def test_fgmres_inner_operator_never_uses_host_norm2(dtype, epsilon, tol, solution_atol):
    solver, x, F, _, _, _, _ = _fd_problem(dtype, epsilon=epsilon)
    x.fill(1.0)
    inner_fields = {
        id(solver.linear_solver.Ax),
        id(solver.linear_solver.v_in),
        id(solver.linear_solver.z_work),
        id(solver.linear_solver.candidate),
    }
    original_norm2 = solver.norm2

    def guarded_norm2(field):
        if id(field) in inner_fields:
            raise AssertionError("FGMRES inner operator fell back to host norm2")
        return original_norm2(field)

    solver.norm2 = guarded_norm2
    result = solver.solve(x, F, max_iters=8, tol=tol)

    assert result["status"] == "converged", result
    np.testing.assert_allclose(x.to_numpy(), np.sqrt(2.0), rtol=0.0, atol=solution_atol)


def test_analytic_jvp_masked_wrapper_is_registered_for_injected_fgmres():
    layout = NonlinLayout.scalar(ndim=1, dims=(2,))
    inner = FGMRESSolver(layout, restart=2, max_restart=2)
    solver = NewtonKrylov(layout, method="gmres", linear_solver=inner)
    calls = []

    def analytic(out, direction):
        calls.append("ordinary")

    def masked(out, direction, active):
        calls.append(("masked", active))

    solver.set_jacobian_vector_product(analytic, masked_apply=masked)
    solver._setup_linear_solver()

    assert inner._A_apply_masked is not None
    assert calls == []


@pytest.mark.parametrize("line_search", [True, False])
@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_a_nonfinite_base_residual_is_a_failed_solve(method, line_search):
    solver = NewtonKrylov(
        NonlinLayout.scalar(ndim=1, dims=(3,)),
        method=method,
        krylov_restart=4,
        line_search=line_search,
    )
    x = solver.build_field("nk_nan_x")
    F = solver.build_field("nk_nan_F")
    solver.place_fields(x, F)
    solver.finalize()
    x.fill(2.0)

    def residual():
        F.from_numpy(np.array([1.0, np.nan, 1.0]))

    solver.set_residual(residual)
    result = solver.solve(x, F, max_iters=5, tol=1e-10)
    assert (result["status"], result["iters"]) == ("failed", 1)
    assert result["last_step"]["krylov_info"] == 2
    assert math.isnan(result["F_norm"])
    np.testing.assert_array_equal(x.to_numpy(), 2.0)


def test_fgmres_inner_work_is_bounded_by_convergence_not_by_krylov_maxiter():
    # Through the finite-difference path every scheduled Arnoldi slot costs one
    # residual evaluation, inactive or not. Without the per-block host stop the
    # fixed schedule would spend ``krylov_maxiter`` residual evaluations per
    # Newton step on this 3-dof problem that GMRES solves in 3 Krylov steps.
    layout = NonlinLayout.scalar(ndim=1, dims=(3,))
    solver = NewtonKrylov(
        layout,
        method="fgmres",
        finite_diff_epsilon=1e-7,
        krylov_restart=4,
        krylov_maxiter=60,
        line_search=False,
    )
    assert solver.linear_solver.host_stop_check is True
    x = solver.build_field("nk_bound_x")
    F = solver.build_field("nk_bound_F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def residual():
        for i in x:
            F[i] = x[i] * x[i] - 2.0

    solver.set_residual(residual)
    solver.x = x
    solver.F = F
    x.fill(1.0)
    result = solver.solve(x, F, max_iters=8, tol=1e-10)
    assert result["status"] == "converged", result
    newton_steps = result["iters"]
    # Per Newton step: the base residual, the initial ``A x0`` slot, one
    # restart block of 4 Arnoldi slots (the 4th is a frozen post-breakdown
    # slot that still pays its residual evaluation), one certification, and
    # the post-update residual -- 8, far below the 60-slot schedule.
    assert solver.residual_evaluations <= newton_steps * (4 + 4)
    work = result["linear_work"]
    assert work["arnoldi_operator_applications"] > 0
    assert work["true_residual_verification_applications"] >= newton_steps
    assert np.isfinite(work["final_true_residual"])
    assert np.isfinite(work["acceptance_threshold"])


# Taichi must be initialized once per process; use CPU for unit tests.
# (ti.init is idempotent when called with the same arch.)
try:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
except Exception:
    pass  # already initialized


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------


def _make_minimal_layout(n: int = 4):
    """Return a tiny scalar 1-D layout suitable for tests."""
    return NonlinLayout(ndim=1, dims=(n,), kind="scalar")


def _make_scalar_solver(layout, **kwargs):
    """Create a NewtonKrylov with a simple cubic residual, ready for solve()."""
    solver = NewtonKrylov(layout, method="gmres", krylov_maxiter=50, **kwargs)

    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def eval_residual():
        for i in x:
            F[i] = x[i] ** 3 - x[i] - 2.0

    solver.set_residual(eval_residual)
    return solver, x, F


# ---------------------------------------------------------------------------
# MockPreconditioner: real PreconditionerBase subclass with call counting
# ---------------------------------------------------------------------------


@ti.data_oriented
class MockPreconditioner(PreconditionerBase):
    """Concrete PreconditionerBase subclass for testing.

    Counts calls to assemble() and apply() without doing any real work.
    The no-op apply() satisfies the abstract interface contract.
    """

    def __init__(self):
        self.assemble_calls = 0
        self.apply_calls = 0

    def assemble(self) -> None:
        """Record one assemble() invocation."""
        self.assemble_calls += 1

    def apply(self, z, r) -> None:
        """No-op apply — copy r to z (satisfies abstract interface)."""
        self.apply_calls += 1
        self._copy(z, r)


# ---------------------------------------------------------------------------
# Helper: run N step() calls on a real solver by driving the gate machinery
# directly.  We bypass the normal "finalize → solve" path so that we can
# count assembler/precond calls in isolation without needing full convergence.
# ---------------------------------------------------------------------------


def _drive_steps(solver, x, F, n_iters: int, step_idx: int = 0):
    """Call solver.step(x, F, iter_idx=i, step_idx=step_idx) for i in 0..n_iters-1."""
    solver.x = x
    solver.F = F
    # Ensure workspace is allocated (finalize is idempotent)
    solver.finalize()
    solver.linear_solver.finalize()
    solver._F_norm_old = float("inf")
    solver._eta_old = solver.eta_constant
    for i in range(n_iters):
        solver.step(x, F, iter_idx=i, step_idx=step_idx)


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestNewtonKrylovPrecondFreqGating:
    """Preconditioner + update-frequency gating inside NewtonKrylov.step()."""

    # ------------------------------------------------------------------
    # 1. Tangent assembler gating
    # ------------------------------------------------------------------

    def test_tangent_assembler_per_newton_invoked_every_iter(self):
        layout = _make_minimal_layout()
        solver, x, F = _make_scalar_solver(layout, tangent_update_freq="per_newton")

        counter = {"n": 0}

        def assembler():
            counter["n"] += 1

        solver.set_tangent_assembler(assembler)

        x.from_numpy(np.ones(4) * 1.0)
        _drive_steps(solver, x, F, n_iters=6, step_idx=0)

        assert counter["n"] == 6, f"Expected 6 tangent assembler calls, got {counter['n']}"

    def test_tangent_assembler_per_step_invoked_once(self):
        layout = _make_minimal_layout()
        solver, x, F = _make_scalar_solver(layout, tangent_update_freq="per_step")

        counter = {"n": 0}

        def assembler():
            counter["n"] += 1

        solver.set_tangent_assembler(assembler)

        x.from_numpy(np.ones(4) * 1.0)
        _drive_steps(solver, x, F, n_iters=6, step_idx=0)

        assert counter["n"] == 1, (
            f"Expected 1 tangent assembler call (per_step), got {counter['n']}"
        )

    def test_tangent_assembler_every_3_iters_invoked_at_0_3_6(self):
        layout = _make_minimal_layout()
        solver, x, F = _make_scalar_solver(layout, tangent_update_freq="every_N_iters:3")

        invoked_at = []

        # Capture the iter_idx at each invocation via a closure over a mutable counter
        _iter_tracker = {"current": 0}

        def assembler():
            invoked_at.append(_iter_tracker["current"])

        solver.set_tangent_assembler(assembler)

        # Patch step to record iter_idx before forwarding
        x.from_numpy(np.ones(4) * 1.0)
        solver.finalize()
        solver.linear_solver.finalize()
        solver._F_norm_old = float("inf")
        solver._eta_old = solver.eta_constant
        for i in range(6):
            _iter_tracker["current"] = i
            solver.step(x, F, iter_idx=i, step_idx=0)

        assert len(invoked_at) == 2, f"Expected 2 calls, got {len(invoked_at)}: {invoked_at}"
        assert invoked_at == [0, 3], f"Expected calls at iter_idx 0 and 3, got {invoked_at}"

    # ------------------------------------------------------------------
    # 2. Preconditioner assemble() gating
    # ------------------------------------------------------------------

    def test_preconditioner_assemble_per_step_invoked_once(self):
        layout = _make_minimal_layout()
        precond = MockPreconditioner()
        solver, x, F = _make_scalar_solver(
            layout,
            preconditioner=precond,
            tangent_update_freq="per_step",
            preconditioner_update_freq="per_step",
        )

        x.from_numpy(np.ones(4) * 1.0)
        _drive_steps(solver, x, F, n_iters=6, step_idx=0)

        assert precond.assemble_calls == 1, (
            f"Expected 1 assemble() call (per_step), got {precond.assemble_calls}"
        )

    def test_preconditioner_assemble_per_newton_invoked_every_iter(self):
        layout = _make_minimal_layout()
        precond = MockPreconditioner()
        # preconditioner_update_freq mirrors tangent when None; set explicitly here
        solver, x, F = _make_scalar_solver(
            layout,
            preconditioner=precond,
            tangent_update_freq="per_newton",
            preconditioner_update_freq="per_newton",
        )

        x.from_numpy(np.ones(4) * 1.0)
        _drive_steps(solver, x, F, n_iters=6, step_idx=0)

        assert precond.assemble_calls == 6, (
            f"Expected 6 assemble() calls (per_newton), got {precond.assemble_calls}"
        )

    def test_preconditioner_assemble_every_2_iters_invoked_at_0_2_4(self):
        layout = _make_minimal_layout()
        precond = MockPreconditioner()
        solver, x, F = _make_scalar_solver(
            layout,
            preconditioner=precond,
            tangent_update_freq="per_newton",
            preconditioner_update_freq="every_N_iters:2",
        )

        x.from_numpy(np.ones(4) * 1.0)
        _drive_steps(solver, x, F, n_iters=6, step_idx=0)

        assert precond.assemble_calls == 3, (
            f"Expected 3 assemble() calls (every_N_iters:2 over iters 0-5), "
            f"got {precond.assemble_calls}"
        )

    # ------------------------------------------------------------------
    # 3. Linear solver set_preconditioner called before every solve()
    # ------------------------------------------------------------------

    def test_linear_solver_set_preconditioner_before_every_solve(self):
        layout = _make_minimal_layout()
        precond = MockPreconditioner()
        solver, x, F = _make_scalar_solver(
            layout,
            preconditioner=precond,
            tangent_update_freq="per_newton",
        )

        real_set_precond = solver.linear_solver.set_preconditioner
        nk_set_precond_calls = []

        def tracking_set_preconditioner(p):
            if p is precond:
                nk_set_precond_calls.append(p)
            real_set_precond(p)

        solver.linear_solver.set_preconditioner = tracking_set_preconditioner

        n_steps = 6
        x.from_numpy(np.ones(4) * 1.0)
        _drive_steps(solver, x, F, n_iters=n_steps, step_idx=0)

        # 1. NK's contract: set_preconditioner(precond) at least once per step.
        assert len(nk_set_precond_calls) >= n_steps, (
            f"Expected at least {n_steps} set_preconditioner(precond) calls "
            f"(one per NK step()), got {len(nk_set_precond_calls)}"
        )
        # 2. Precond actually survived into the Krylov iteration (regression
        #    guard — would fail if NK ever stops threading precond=).
        assert solver.linear_solver._precond is precond, (
            "linear_solver._precond should reference NK's preconditioner after "
            "step() runs; if Identity is here, the precond plumbing has regressed."
        )
        # 3. Precond was exercised inside the Krylov loop.
        assert precond.apply_calls > 0, (
            "MockPreconditioner.apply() should have been invoked inside the "
            "Krylov iteration; got 0 calls."
        )

    def test_set_preconditioner_always_idempotent(self):
        layout = _make_minimal_layout()
        precond = MockPreconditioner()
        solver, x, F = _make_scalar_solver(layout, preconditioner=precond)

        real_set_precond = solver.linear_solver.set_preconditioner
        nk_precond_calls = []

        def tracking_set_preconditioner(p):
            if p is precond:
                nk_precond_calls.append(p)
            real_set_precond(p)

        solver.linear_solver.set_preconditioner = tracking_set_preconditioner

        x.from_numpy(np.ones(4) * 1.0)

        # Should not raise
        n_iters = 6
        _drive_steps(solver, x, F, n_iters=n_iters, step_idx=0)

        # Idempotency: solver.preconditioner attribute unchanged.
        assert solver.preconditioner is precond
        # NK's contract: set_preconditioner(precond) at least once per iter.
        assert len(nk_precond_calls) >= n_iters, (
            f"Expected at least {n_iters} set_preconditioner(precond) calls "
            f"(one per NK step()), got {len(nk_precond_calls)}"
        )
        # Precond still installed on the linear solver after the loop.
        assert solver.linear_solver._precond is precond, (
            "linear_solver._precond should still reference NK's preconditioner "
            "after the final step(); precond plumbing has regressed if not."
        )

    # ------------------------------------------------------------------
    # 4. Back-compat: no preconditioner
    # ------------------------------------------------------------------

    def test_no_preconditioner_backwards_compatible(self):
        layout = _make_minimal_layout()
        solver, x, F = _make_scalar_solver(layout)  # no preconditioner

        assert solver.preconditioner is None

        x.from_numpy(np.ones(4) * 1.0)
        # Must not raise
        _drive_steps(solver, x, F, n_iters=3, step_idx=0)

        # NK's preconditioner attribute stays None throughout
        assert solver.preconditioner is None
        # No MockPreconditioner instance was ever registered — the inner
        # solver's _precond will be an IdentityPreconditioner (GMRES default)
        assert not isinstance(solver.linear_solver._precond, MockPreconditioner)

    # ------------------------------------------------------------------
    # 5. Coarser precond + tangent at different cadences
    # ------------------------------------------------------------------

    def test_coarser_precond_respects_both_freqs(self):
        layout = _make_minimal_layout()
        precond = MockPreconditioner()
        solver, x, F = _make_scalar_solver(
            layout,
            preconditioner=precond,
            tangent_update_freq="per_newton",
            preconditioner_update_freq="per_step",
        )

        tangent_calls = {"n": 0}

        def assembler():
            tangent_calls["n"] += 1

        solver.set_tangent_assembler(assembler)

        x.from_numpy(np.ones(4) * 1.0)
        _drive_steps(solver, x, F, n_iters=6, step_idx=0)

        assert tangent_calls["n"] == 6, (
            f"Expected 6 tangent assembler calls (per_newton), got {tangent_calls['n']}"
        )
        assert precond.assemble_calls == 1, (
            f"Expected 1 precond.assemble() call (per_step), got {precond.assemble_calls}"
        )

    # ------------------------------------------------------------------
    # 6. Precond ALWAYS assembles on iter_idx==0
    # ------------------------------------------------------------------

    def test_precond_assembles_on_first_iter_regardless_of_freq(self):
        layout = _make_minimal_layout()
        precond = MockPreconditioner()
        solver, x, F = _make_scalar_solver(
            layout,
            preconditioner=precond,
            tangent_update_freq="per_step",
            preconditioner_update_freq="per_step",
        )

        x.from_numpy(np.ones(4) * 1.0)

        # Simulate step_idx=0: 3 Newton iters → assemble at iter_idx=0 only
        solver.finalize()
        solver.linear_solver.finalize()
        solver._F_norm_old = float("inf")
        solver._eta_old = solver.eta_constant
        for i in range(3):
            solver.step(x, F, iter_idx=i, step_idx=0)

        assert precond.assemble_calls == 1, (
            f"Step 0: expected 1 assemble call, got {precond.assemble_calls}"
        )

        # Simulate step_idx=1: 3 Newton iters → assemble at iter_idx=0 only
        solver._F_norm_old = float("inf")
        solver._eta_old = solver.eta_constant
        x.from_numpy(np.ones(4) * 1.0)
        for i in range(3):
            solver.step(x, F, iter_idx=i, step_idx=1)

        assert precond.assemble_calls == 2, (
            f"Step 0+1: expected 2 total assemble calls, got {precond.assemble_calls}"
        )

    # ------------------------------------------------------------------
    # 7. Back-compat: existing NK convergence tests unchanged
    # ------------------------------------------------------------------

    def test_existing_newton_krylov_convergence_unchanged(self):
        layout = _make_minimal_layout(n=10)
        solver = NewtonKrylov(layout, method="gmres", krylov_maxiter=50)

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 3 - x[i] - 2.0

        solver.set_residual(eval_residual)
        x.from_numpy(np.ones(10) * 1.0)

        result = solver.solve(x, F, max_iters=20, tol=1e-8, verbose=False)

        assert result["status"] == "converged", (
            f"Back-compat: expected convergence, got {result['status']}"
        )
        assert result["F_norm"] < 1e-6, f"Residual too large: {result['F_norm']}"

        # Verify x satisfies x^3 - x - 2 ≈ 0
        x_np = x.to_numpy()
        residual = x_np**3 - x_np - 2.0
        assert np.allclose(residual, 0.0, atol=1e-5), (
            f"Solution incorrect: max residual = {np.max(np.abs(residual))}"
        )

    def test_step_idx_increments_across_solve_calls(self):
        layout = _make_minimal_layout(n=10)
        solver, x, F = _make_scalar_solver(layout)

        assert solver._step_idx == -1, "Expected _step_idx = -1 before first solve()"

        x.from_numpy(np.ones(10) * 2.0)
        solver.solve(x, F, max_iters=1, tol=1e-12)
        assert solver._step_idx == 0, (
            f"Expected _step_idx=0 after 1st solve, got {solver._step_idx}"
        )

        x.from_numpy(np.ones(10) * 2.0)
        solver.solve(x, F, max_iters=1, tol=1e-12)
        assert solver._step_idx == 1, (
            f"Expected _step_idx=1 after 2nd solve, got {solver._step_idx}"
        )

    def test_set_tangent_assembler_method_exists(self):
        layout = _make_minimal_layout()
        solver, x, F = _make_scalar_solver(layout)

        assert solver._tangent_assembler is None, "Default _tangent_assembler should be None"

        calls = {"n": 0}

        def my_assembler():
            calls["n"] += 1

        solver.set_tangent_assembler(my_assembler)
        assert solver._tangent_assembler is my_assembler

        # Calling step() once at iter_idx=0 triggers the assembler
        x.from_numpy(np.ones(4) * 1.0)
        solver.finalize()
        solver.linear_solver.finalize()
        solver._F_norm_old = float("inf")
        solver._eta_old = solver.eta_constant
        solver.step(x, F, iter_idx=0, step_idx=0)

        assert calls["n"] == 1, "Expected 1 assembler call on first step"

    # ------------------------------------------------------------------
    # 9. Precond actually flows into the Krylov solve
    # ------------------------------------------------------------------

    def test_precond_flows_into_linear_solver_solve_invocation(self):
        from tisolvers.linear.gmres import GMRESSolver

        layout = _make_minimal_layout(n=4)
        precond = MockPreconditioner()
        solver, x, F = _make_scalar_solver(layout, preconditioner=precond)

        # Verify the underlying solver is GMRES (default method)
        assert isinstance(solver.linear_solver, GMRESSolver)

        # Wrap solve() to record the precond kwarg
        captured_precond = []
        real_solve = solver.linear_solver.solve

        def tracking_solve(b, x_arg, rtol=1e-8, atol=1e-12, maxiter=500, precond=None):
            captured_precond.append(precond)
            return real_solve(b, x_arg, rtol=rtol, atol=atol, maxiter=maxiter, precond=precond)

        solver.linear_solver.solve = tracking_solve

        x.from_numpy(np.ones(4) * 1.0)
        solver.finalize()
        solver.linear_solver.finalize()
        solver._F_norm_old = float("inf")
        solver._eta_old = solver.eta_constant
        solver.step(x, F, iter_idx=0, step_idx=0)

        assert len(captured_precond) == 1, "Expected exactly one solve() call"
        assert captured_precond[0] is precond, (
            f"Expected NK's MockPreconditioner to reach solve(), "
            f"got {type(captured_precond[0]).__name__}"
        )
        # After solve(), _precond on the linear solver should still be our precond
        # (GMRES calls set_preconditioner(precond) at top of solve() when precond is given)
        assert solver.linear_solver._precond is precond, (
            "linear_solver._precond was overwritten; precond did not survive into Krylov solve"
        )

    # ------------------------------------------------------------------
    # 10. assemble() is a formal protocol method on PreconditionerBase
    # ------------------------------------------------------------------

    def test_assemble_is_optional_protocol_method(self):
        from tisolvers.linear.base import IdentityPreconditioner

        layout = _make_minimal_layout(n=4)
        identity_precond = IdentityPreconditioner()

        # Confirm base-class assemble() exists and is callable
        assert hasattr(identity_precond, "assemble"), "PreconditionerBase must declare assemble()"
        # Calling it should not raise
        identity_precond.assemble()  # no-op

        # Wire to NK and drive a step — must not raise AttributeError
        solver, x, F = _make_scalar_solver(layout, preconditioner=identity_precond)
        x.from_numpy(np.ones(4) * 1.0)
        solver.finalize()
        solver.linear_solver.finalize()
        solver._F_norm_old = float("inf")
        solver._eta_old = solver.eta_constant

        # Must complete without AttributeError
        solver.step(x, F, iter_idx=0, step_idx=0)

    # ------------------------------------------------------------------
    # 11. apply_calls is incremented and assertable
    # ------------------------------------------------------------------

    def test_mock_preconditioner_apply_calls_tracked(self):
        layout = _make_minimal_layout(n=10)
        precond = MockPreconditioner()
        solver = NewtonKrylov(layout, method="gmres", krylov_maxiter=50, preconditioner=precond)

        x = solver.build_field("x")
        F = solver.build_field("F")
        solver.place_fields(x, F)
        solver.finalize()

        @ti.kernel
        def eval_residual():
            for i in x:
                F[i] = x[i] ** 3 - x[i] - 2.0

        solver.set_residual(eval_residual)
        x.from_numpy(np.ones(10) * 1.0)

        result = solver.solve(x, F, max_iters=20, tol=1e-8)
        assert result["status"] == "converged"

        # precond.apply() is called inside the Krylov loop
        assert precond.apply_calls > 0, (
            f"Expected apply_calls > 0 after solve(), got {precond.apply_calls}. "
            "NK may not be routing the preconditioner into the Krylov inner loop."
        )


# Taichi must be initialized once per process; use CPU for unit tests.
ti.init(arch=ti.cpu, default_fp=ti.f64)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@ti.data_oriented
class _DummyPreconditioner(PreconditionerBase):
    """Minimal PreconditionerBase subclass for constructor-level tests.

    Provides a no-op apply() so it is a valid drop-in for the preconditioner
    slot without requiring any real Taichi field machinery.
    """

    def apply(self, z, r) -> None:
        """No-op: copy r to z via the inherited _copy kernel."""
        self._copy(z, r)


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------


class TestNewtonKrylovUpdateFreq:
    """NK constructor — tangent_update_freq, preconditioner_update_freq, _should_rebuild."""

    def test_freq_parser_accepts_valid_formats(self):
        kind, period = _parse_freq("per_newton")
        assert kind == FREQ_PER_NEWTON
        assert period == 1.0

        kind, period = _parse_freq("per_step")
        assert kind == FREQ_PER_STEP
        assert math.isinf(period) and period > 0

        kind, period = _parse_freq("every_N_iters:5")
        assert kind == FREQ_EVERY_N
        assert period == 5.0

        # every_N_iters:1 is semantically identical to per_newton (rebuild every iter).
        # Parser canonicalizes to (FREQ_PER_NEWTON, 1.0) so downstream gating sees
        # one representation, not two.
        kind, period = _parse_freq("every_N_iters:1")
        assert kind == FREQ_PER_NEWTON
        assert period == 1.0

        # Large N
        kind, period = _parse_freq("every_N_iters:100")
        assert kind == FREQ_EVERY_N
        assert period == 100.0

    def test_freq_parser_rejects_invalid_formats(self):
        # N == 0 is forbidden
        with pytest.raises(ValueError, match="N > 0"):
            _parse_freq("every_N_iters:0")

        # Negative N is also forbidden
        with pytest.raises(ValueError, match="N > 0"):
            _parse_freq("every_N_iters:-3")

        # Non-integer N
        with pytest.raises(ValueError):
            _parse_freq("every_N_iters:2.5")

        # Missing colon-N suffix
        with pytest.raises(ValueError):
            _parse_freq("every_N")

        # Empty string
        with pytest.raises(ValueError):
            _parse_freq("")

        # Whitespace-only string
        with pytest.raises(ValueError):
            _parse_freq("   ")

        # None
        with pytest.raises(ValueError):
            _parse_freq(None)

        # Integer passed directly
        with pytest.raises(ValueError):
            _parse_freq(5)  # type: ignore[arg-type]

        # Completely unknown keyword
        with pytest.raises(ValueError):
            _parse_freq("weekly")

    def test_coarseness_validator_accepts_valid_pairs(self):
        # Equal cadences — always OK
        _validate_freq_coarseness("per_newton", "per_newton")
        _validate_freq_coarseness("per_step", "per_step")
        _validate_freq_coarseness("every_N_iters:3", "every_N_iters:3")

        # Precond is coarser — OK
        _validate_freq_coarseness("per_newton", "per_step")
        _validate_freq_coarseness("per_newton", "every_N_iters:3")
        _validate_freq_coarseness("every_N_iters:3", "every_N_iters:6")
        _validate_freq_coarseness("every_N_iters:3", "per_step")

        # all combinations yielding coarser precond pass without raising
        # (no assertions needed — not raising IS the assertion)

    def test_coarseness_validator_rejects_finer_preconditioner(self):
        # per_step tangent but per_newton precond: precond (period=1) < tangent (period=inf)
        with pytest.raises(ValueError, match="finer"):
            _validate_freq_coarseness("per_step", "per_newton")

        # every_N_iters:5 tangent, every_N_iters:3 precond: precond (3) < tangent (5)
        with pytest.raises(ValueError, match="finer"):
            _validate_freq_coarseness("every_N_iters:5", "every_N_iters:3")

        # every_N_iters:10 tangent, per_newton precond: precond (1) < tangent (10)
        with pytest.raises(ValueError, match="finer"):
            _validate_freq_coarseness("every_N_iters:10", "per_newton")

    def test_should_rebuild_per_newton_always_true(self):
        layout = _make_minimal_layout()
        solver = NewtonKrylov(layout, tangent_update_freq="per_newton")

        for iter_idx in [0, 1, 2, 5, 10, 99, 100]:
            for step_idx in [0, 1, 5]:
                assert solver._should_rebuild("tangent", iter_idx, step_idx) is True, (
                    f"Expected True for per_newton at iter={iter_idx}, step={step_idx}"
                )

        # Same for precond (mirrors tangent when preconditioner_update_freq=None)
        for iter_idx in [0, 1, 5, 100]:
            assert solver._should_rebuild("precond", iter_idx, 0) is True

    def test_should_rebuild_per_step_true_only_at_step_start(self):
        layout = _make_minimal_layout()
        solver = NewtonKrylov(layout, tangent_update_freq="per_step")

        # True only at iter_idx == 0, regardless of step_idx
        for step_idx in [0, 1, 5, 10]:
            assert solver._should_rebuild("tangent", 0, step_idx) is True, (
                f"Expected True at iter=0, step={step_idx}"
            )

        # False for all iter_idx > 0
        for iter_idx in [1, 2, 3, 5, 10, 50]:
            for step_idx in [0, 1, 5]:
                assert solver._should_rebuild("tangent", iter_idx, step_idx) is False, (
                    f"Expected False for per_step at iter={iter_idx}, step={step_idx}"
                )

    def test_should_rebuild_every_n_iters_modulo_period(self):
        layout = _make_minimal_layout()
        solver = NewtonKrylov(layout, tangent_update_freq="every_N_iters:3")

        # True: multiples of 3
        for iter_idx in [0, 3, 6, 9, 12, 99]:
            assert solver._should_rebuild("tangent", iter_idx, 0) is True, (
                f"Expected True at iter={iter_idx} for every_N_iters:3"
            )

        # False: non-multiples of 3
        for iter_idx in [1, 2, 4, 5, 7, 8, 10, 11, 100]:
            assert solver._should_rebuild("tangent", iter_idx, 0) is False, (
                f"Expected False at iter={iter_idx} for every_N_iters:3"
            )

        # Test with period=5
        solver5 = NewtonKrylov(layout, tangent_update_freq="every_N_iters:5")
        for iter_idx in [0, 5, 10, 15, 20]:
            assert solver5._should_rebuild("tangent", iter_idx, 0) is True
        for iter_idx in [1, 2, 3, 4, 6, 7, 8, 9, 11]:
            assert solver5._should_rebuild("tangent", iter_idx, 0) is False

    def test_newton_krylov_constructor_backwards_compatible(self):
        layout = _make_minimal_layout()

        # Original minimal call — must not raise
        solver = NewtonKrylov(layout)
        assert solver is not None

        # All original keyword combos still work
        solver2 = NewtonKrylov(
            layout,
            method="bicgstab",
            line_search=False,
            eta_choice="constant",
            eta_constant=1e-3,
        )
        assert solver2 is not None

        # Defaults for new params
        assert solver.preconditioner is None
        assert solver.tangent_update_freq == "per_newton"
        assert solver.preconditioner_update_freq is None

        # Parsed internal descriptors
        assert solver._tangent_freq == (FREQ_PER_NEWTON, 1.0)
        # Mirrors tangent when preconditioner_update_freq is None
        assert solver._precond_freq == solver._tangent_freq

    def test_newton_krylov_stores_constructor_params(self):
        layout = _make_minimal_layout()
        p = _DummyPreconditioner()

        solver = NewtonKrylov(
            layout,
            preconditioner=p,  # type: ignore[arg-type]
            tangent_update_freq="per_newton",
        )

        assert solver.preconditioner is p
        assert solver.tangent_update_freq == "per_newton"
        assert solver.preconditioner_update_freq is None
        # Parsed descriptor
        assert solver._tangent_freq == (FREQ_PER_NEWTON, 1.0)
        assert solver._precond_freq == (FREQ_PER_NEWTON, 1.0)

        # Also test with per_step
        solver2 = NewtonKrylov(
            layout,
            tangent_update_freq="per_step",
        )
        assert solver2.tangent_update_freq == "per_step"
        kind, period = solver2._tangent_freq
        assert kind == FREQ_PER_STEP
        assert math.isinf(period)

        # every_N_iters:7
        solver3 = NewtonKrylov(
            layout,
            tangent_update_freq="every_N_iters:7",
        )
        assert solver3._tangent_freq == (FREQ_EVERY_N, 7.0)

    def test_newton_krylov_constructor_validates_freq_coarseness(self):
        layout = _make_minimal_layout()

        # per_step tangent + per_newton precond: precond (period=1) < tangent (period=inf) -> FAIL
        with pytest.raises(ValueError, match="finer"):
            NewtonKrylov(
                layout,
                tangent_update_freq="per_step",
                preconditioner_update_freq="per_newton",
            )

        # every_N_iters:5 tangent + every_N_iters:3 precond: precond period < tangent period -> FAIL
        with pytest.raises(ValueError, match="finer"):
            NewtonKrylov(
                layout,
                tangent_update_freq="every_N_iters:5",
                preconditioner_update_freq="every_N_iters:3",
            )

    def test_newton_krylov_accepts_coarser_precond(self):
        layout = _make_minimal_layout()

        # every_N_iters:3 tangent + per_step precond: precond (inf) >= tangent (3) -> OK
        solver = NewtonKrylov(
            layout,
            tangent_update_freq="every_N_iters:3",
            preconditioner_update_freq="per_step",
        )
        assert solver._tangent_freq == (FREQ_EVERY_N, 3.0)
        assert solver._precond_freq[0] == FREQ_PER_STEP
        assert math.isinf(solver._precond_freq[1])

        # per_newton tangent + per_step precond -> OK
        solver2 = NewtonKrylov(
            layout,
            tangent_update_freq="per_newton",
            preconditioner_update_freq="per_step",
        )
        assert solver2._tangent_freq == (FREQ_PER_NEWTON, 1.0)
        assert solver2._precond_freq[0] == FREQ_PER_STEP

        # every_N_iters:3 tangent + every_N_iters:6 precond -> OK
        solver3 = NewtonKrylov(
            layout,
            tangent_update_freq="every_N_iters:3",
            preconditioner_update_freq="every_N_iters:6",
        )
        assert solver3._tangent_freq == (FREQ_EVERY_N, 3.0)
        assert solver3._precond_freq == (FREQ_EVERY_N, 6.0)

        # Verify _should_rebuild uses the correct descriptors for each kind
        assert solver._should_rebuild("tangent", 0, 0) is True  # 0 % 3 == 0
        assert solver._should_rebuild("tangent", 1, 0) is False  # 1 % 3 != 0
        assert solver._should_rebuild("tangent", 3, 0) is True  # 3 % 3 == 0
        assert solver._should_rebuild("precond", 0, 0) is True  # iter_idx==0 -> per_step
        assert solver._should_rebuild("precond", 1, 0) is False  # per_step, not at start

    def test_existing_constructor_signatures_still_work(self):
        # Sanity import + construction proves back-compat at module level.
        from tisolvers.nonlinear.base import NonlinLayout as NLL
        from tisolvers.nonlinear.newton_krylov import NewtonKrylov as NK

        # Reproduce exactly the constructor calls used in test_newton_krylov.py
        layout_scalar = NLL(ndim=1, dims=(10,), kind="scalar")
        solver_gmres = NK(layout_scalar, method="gmres", krylov_maxiter=50)
        assert solver_gmres is not None
        assert solver_gmres.method == "gmres"

        solver_bicg = NK(layout_scalar, method="bicgstab")
        assert solver_bicg is not None

        solver_cg = NK(layout_scalar, method="cg")
        assert solver_cg is not None

        # None of the new params should alter existing behaviour
        assert solver_gmres.preconditioner is None
        assert solver_gmres.tangent_update_freq == "per_newton"
        assert solver_gmres.preconditioner_update_freq is None


class _ScriptedKrylov:
    """Minimal escalatable linear solver with a fixed contraction and info code."""

    def __init__(self, *, contraction, info, restart=10, max_restart=40):
        self.contraction = float(contraction)
        self.info = int(info)
        self._base_restart = int(restart)
        self._max_restart = int(max_restart)
        self.restart = int(restart)
        self.restart_per_solve: list[int] = []
        self.last_solve_diagnostics = None

    def finalize(self):
        pass

    def set_operator(self, apply, **_kwargs):
        self.operator = apply

    def set_preconditioner(self, precond):
        self.precond = precond

    def can_escalate_restart(self):
        return self.restart < self._max_restart

    def escalate_restart(self, factor=2):
        self.restart = min(max(self.restart * factor, self.restart + 1), self._max_restart)
        return self.restart

    def reset_effective_restart(self):
        self.restart = self._base_restart

    def solve(self, b, x, rtol=0.0, atol=0.0, maxiter=1, precond=None):
        self.restart_per_solve.append(self.restart)
        rhs = b.to_numpy()
        x.from_numpy(self.contraction * rhs)
        residual = (1.0 - self.contraction) * float(np.linalg.norm(rhs))
        return self.info, int(maxiter), residual


def _solve(linear, *, max_iters, stall_ratio=0.5, line_search=True):
    layout = NonlinLayout.scalar(ndim=1, dims=(1,))
    solver = NewtonKrylov(
        layout,
        dtype=ti.f64,
        linear_solver=linear,
        line_search=line_search,
        krylov_maxiter=7,
        krylov_stall_ratio=stall_ratio,
    )
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def residual():
        F[0] = x[0] - 1.0

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        out[0] = v[0]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(0.0)
    result = solver.solve(x, F, max_iters=max_iters, tol=1e-300, collect_history=True)
    return solver, result


def test_stalled_inner_solve_widens_restart_for_the_next_newton_step():
    linear = _ScriptedKrylov(contraction=0.1, info=1, restart=10, max_restart=40)
    _solver, result = _solve(linear, max_iters=2)

    # Each stalled step is still a descent direction, so the line search
    # accepts it: the escalation must come from the forward trigger.
    assert result["last_step"]["ls_success"]
    assert result["last_step"]["alpha"] == 1.0
    assert linear.restart_per_solve == [10, 20]
    assert linear.restart == 40


def test_widened_restart_respects_the_ceiling_and_resets_per_solve():
    linear = _ScriptedKrylov(contraction=0.1, info=1, restart=10, max_restart=40)
    solver, result = _solve(linear, max_iters=5)

    assert linear.restart_per_solve == [10, 20, 40, 40, 40]
    assert linear.restart == 40
    # Per-step diagnostics: escalations stop at the ceiling; the effective
    # restart is the one each step's inner solve ran with.
    history = result["history"]
    assert [h["restart_escalations"] for h in history] == [1, 1, 0, 0, 0]
    assert [h["effective_restart"] for h in history] == [10, 20, 40, 40, 40]
    assert [h["linear_work"]["restart_escalations"] for h in history] == [1, 1, 0, 0, 0]
    assert result["linear_work"]["restart_escalations"] == 2
    assert result["linear_work"]["effective_restart"] == 40

    # The next solve() starts again from the base restart.
    solver.x.fill(0.0)
    solver.solve(solver.x, solver.F, max_iters=1, tol=1e-300)
    assert linear.restart_per_solve[-1] == 10


@pytest.mark.parametrize(
    ("contraction", "info"),
    [
        (0.1, 0),  # converged inner solve (info == 0): never a stall
        (0.9, 0),
        (0.6, 1),  # budget exhausted but the residual fell below 0.5 ||F||
    ],
    ids=["converged_poor_reduction", "converged", "budget_exhausted_below_ratio"],
)
def test_no_escalation_without_a_stall(contraction, info):
    linear = _ScriptedKrylov(contraction=contraction, info=info, restart=10, max_restart=40)
    _solver, result = _solve(linear, max_iters=3)

    assert linear.restart_per_solve == [10, 10, 10]
    assert [h["restart_escalations"] for h in result["history"]] == [0, 0, 0]
    assert result["linear_work"]["restart_escalations"] == 0
    assert result["linear_work"]["effective_restart"] == 10


def test_breakdown_is_not_a_stall():
    linear = _ScriptedKrylov(contraction=0.1, info=2, restart=10, max_restart=40)
    _solve(linear, max_iters=2)

    assert linear.restart_per_solve == [10, 10]


def test_stall_ratio_none_disables_forward_escalation():
    linear = _ScriptedKrylov(contraction=0.1, info=1, restart=10, max_restart=40)
    _solve(linear, max_iters=3, stall_ratio=None)

    assert linear.restart_per_solve == [10, 10, 10]


def test_forward_escalation_does_not_require_a_line_search():
    linear = _ScriptedKrylov(contraction=0.1, info=1, restart=10, max_restart=40)
    _solve(linear, max_iters=2, line_search=False)

    assert linear.restart_per_solve == [10, 20]


@pytest.mark.parametrize("ratio", [-0.1, float("nan"), float("inf")])
def test_invalid_stall_ratio_is_rejected(ratio):
    layout = NonlinLayout.scalar(ndim=1, dims=(1,))
    linear = _ScriptedKrylov(contraction=0.1, info=1)
    with pytest.raises(ValueError, match="krylov_stall_ratio"):
        NewtonKrylov(layout, dtype=ti.f64, linear_solver=linear, krylov_stall_ratio=ratio)


def test_escalation_record_is_additive_to_the_work_ledger():
    from tisolvers.nonlinear.newton_krylov import (
        _GMRES_WORK_COUNT_KEYS,
        _accumulate_gmres_work,
        _empty_gmres_work,
    )

    work = _empty_gmres_work()
    assert work["restart_escalations"] == 0
    assert work["effective_restart"] is None
    assert all(work[key] == 0 for key in _GMRES_WORK_COUNT_KEYS)

    # A linear solver's diagnostics carry no escalation keys: counts add, the
    # escalation record is untouched.
    solver_diag = dict.fromkeys(_GMRES_WORK_COUNT_KEYS, 3)
    solver_diag.update(final_true_residual=1e-9, acceptance_threshold=1e-8)
    _accumulate_gmres_work(work, solver_diag)
    assert work["arnoldi_operator_applications"] == 3
    assert work["restart_escalations"] == 0
    assert work["effective_restart"] is None

    # Newton step ledgers carry them: escalations sum, the restart is the latest.
    _accumulate_gmres_work(work, {**solver_diag, "restart_escalations": 2, "effective_restart": 20})
    _accumulate_gmres_work(work, {**solver_diag, "restart_escalations": 1, "effective_restart": 40})
    assert work["restart_escalations"] == 3
    assert work["effective_restart"] == 40


@pytest.mark.parametrize("wrong_sign", [False, True])
@pytest.mark.parametrize("history", [False, True])
def test_retains_actual_step_and_observes_before_trial(wrong_sign, history):
    layout = NonlinLayout.scalar(ndim=1, dims=(1,))
    linear = GMRESSolverFusedV2(layout, dtype=ti.f64, restart=3)
    solver = NewtonKrylov(
        layout, dtype=ti.f64, linear_solver=linear, max_ls_iters=3, armijo_c1_adapt=False
    )
    solver.finalize()
    linear.finalize()
    x, f = ti.field(ti.f64, shape=1), ti.field(ti.f64, shape=1)
    sign = ti.field(ti.f64, shape=())
    sign[None] = -1.0 if wrong_sign else 1.0

    @ti.kernel
    def residual():
        f[0] = x[0] - 1.0

    @ti.kernel
    def jvp(out: ti.template(), vector: ti.template()):
        out[0] = sign[None] * vector[0]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    observed = []

    def observe(nk, info):
        observed.append((float(x[0]), float(f[0]), float(nk.delta[0]), dict(info)))

    solver.direction_observer = observe
    result = solver.solve(x, f, max_iters=2, tol=1e-8, collect_history=history)
    assert len(observed) == 1
    assert observed[0][0:2] == (0.0, -1.0)
    assert result["last_step"]["krylov_info"] == 0
    assert result["last_step"]["krylov_res"] < 1e-8
    assert result["linear_work"]["arnoldi_operator_applications"] == 1
    assert result["linear_work"]["true_residual_verification_applications"] == 2
    assert result["linear_work"]["estimated_pass_true_fail_events"] == 0
    assert result["linear_work"]["residual_replacement_restarts"] == 0
    assert result["linear_work"]["singular_pivot_rejections"] == 0
    assert result["linear_work"]["final_true_residual"] < 1e-8
    assert result["linear_work"]["acceptance_threshold"] > 0.0
    assert result["last_step"]["alpha"] == (0.0 if wrong_sign else 1.0)
    assert result["status"] == ("failed" if wrong_sign else "converged")
    assert x[0] == (0.0 if wrong_sign else 1.0)
    if history:
        assert result["history"] == [result["last_step"]]
    else:
        assert "history" not in result


@pytest.mark.unit
def test_jvp_zero_and_nonfinite_directions_do_not_evaluate_physics():
    solver = NewtonKrylov(NonlinLayout.scalar(ndim=1, dims=(2,)), dtype=ti.f64)
    x, f, v, out = [solver.build_field(n) for n in ("x", "f", "v", "out")]
    solver.place_fields(x, f, v, out)
    solver.finalize()
    solver.linear_solver.finalize()
    solver.x, solver.F = x, f
    x.fill(2)
    f.fill(3)
    calls = []
    solver.set_residual(lambda: calls.append(True))
    v.fill(0)
    out.fill(7)
    solver._jacobian_vector_product(out, v)
    np.testing.assert_array_equal(out.to_numpy(), 0)
    for value in [float("inf"), float("nan"), 1e300]:
        v.fill(value)
        with pytest.raises(FloatingPointError, match="direction norm"):
            solver._jacobian_vector_product(out, v)
    assert calls == []
    np.testing.assert_array_equal(x.to_numpy(), 2)
    np.testing.assert_array_equal(f.to_numpy(), 3)


def test_newton_krylov_propagates_the_mode_to_its_inner_solver():
    """NK builds its own inner Krylov solver — it must not silently downgrade."""
    layout = Layout(ndim=1, dims=(64,), kind="scalar")
    nk = NewtonKrylov(layout, method="cg")
    assert nk.linear_solver.reduction_mode == "kahan"

    nk_legacy = NewtonKrylov(layout, method="cg", reduction_mode="pairwise")
    assert nk_legacy.linear_solver.reduction_mode == "pairwise"


def test_default_dtype_and_fd_step_follow_default_fp():
    """f64 keeps dtype f64 and the 1e-8 step; f32 sizes the step to sqrt(eps_f32) per entry."""
    layout = Layout(ndim=2, dims=(8, 8), kind="scalar")
    nk64 = NewtonKrylov(layout)
    assert nk64.dtype == ti.f64 and nk64.finite_diff_epsilon == 1e-8
    assert NewtonKrylov(layout, finite_diff_epsilon=3e-7).finite_diff_epsilon == 3e-7

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32)
    nk32 = NewtonKrylov(layout)
    assert nk32.dtype == ti.f32
    assert nk32.finite_diff_epsilon == pytest.approx(math.sqrt(2.0**-23) * 8.0)
    assert NewtonKrylov(layout, dtype=ti.f64).finite_diff_epsilon == 1e-8
    assert NewtonKrylov(layout, finite_diff_epsilon=1e-3).finite_diff_epsilon == 1e-3


def _cg_problem(jacobian_sign, x0):
    """``F = s (x - 1)`` with the analytic product ``J v = s v``; ``s = -1`` makes CG break
    down on its first ``p.Ap <= 0`` and return a null direction (info 2)."""
    layout = NonlinLayout.scalar(ndim=1, dims=(4,))
    solver = NewtonKrylov(layout, dtype=ti.f64, method="cg", krylov_maxiter=20)
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()
    s = float(jacobian_sign)

    @ti.kernel
    def residual():
        for i in x:
            F[i] = s * (x[i] - 1.0)

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in v:
            out[i] = s * v[i]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(x0)
    return solver, x, F


def test_inner_breakdown_with_a_null_step_stops_instead_of_repeating():
    solver, x, F = _cg_problem(-1.0, 0.0)
    result = solver.solve(x, F, max_iters=25, tol=1e-10, collect_history=True)

    assert result["status"] == "failed"
    assert result["iters"] == 1  # not 25 identical iterations
    assert "no usable Newton direction" in result["reason"]
    last = result["last_step"]
    assert last["zero_direction"] and last["krylov_info"] == 2
    assert last["alpha"] == 0.0 and not last["ls_success"]
    np.testing.assert_array_equal(x.to_numpy(), 0.0)  # the rejected step left x alone
    assert result["F_norm"] == pytest.approx(2.0)


def test_null_step_at_tolerance_still_converges():
    # F(x0) = 0: the inner solve returns delta = 0 legitimately.
    solver, x, F = _cg_problem(1.0, 1.0)
    result = solver.solve(x, F, max_iters=5, tol=1e-10)
    assert result["status"] == "converged" and result["iters"] == 1
    assert not result["last_step"]["zero_direction"]


def test_spd_problem_is_unaffected_by_the_breakdown_guard():
    solver, x, F = _cg_problem(1.0, 0.0)
    result = solver.solve(x, F, max_iters=5, tol=1e-10)
    assert result["status"] == "converged"
    np.testing.assert_allclose(x.to_numpy(), 1.0, rtol=1e-12)


def test_round_off_floor_is_reported_as_stagnated_not_spun():
    """A residual floor the Jacobian does not see (constant 1e-15): the Newton step is at the
    resolution of x and leaves ||F|| unchanged; an unreachable tol used to repeat the iteration
    to max_iters."""
    layout = NonlinLayout.scalar(ndim=1, dims=(4,))
    solver = NewtonKrylov(layout, dtype=ti.f64, method="cg", krylov_maxiter=20)
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    @ti.kernel
    def residual():
        for i in x:
            F[i] = 1e-15

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in v:
            out[i] = v[i]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(1.0)
    result = solver.solve(x, F, max_iters=25, tol=1e-300)
    assert result["status"] == "stagnated" and result["iters"] == 1
    assert "round-off" in result["reason"]
    assert result["last_step"]["stagnated"] and not result["last_step"]["zero_direction"]


@pytest.mark.parametrize("reduction_mode", ["pairwise", "kahan"])
@pytest.mark.parametrize("use_linear_solver", [False, True])
def test_checked_norm_reuses_the_existing_scalar_read(
    monkeypatch, reduction_mode, use_linear_solver
):
    nonlinear, _, residual = _make_scalar_solver(
        _make_minimal_layout(), reduction_mode=reduction_mode
    )
    solver = nonlinear.linear_solver if use_linear_solver else nonlinear
    solver.finalize()
    residual.fill(0.0)
    flags = tuple(ti.field(ti.i32, shape=()) for _ in range(2))
    assert solver.norm2_checked(residual, flags) == 0.0
    scalar_access = ScalarField.__getitem__
    reads = []

    def observe(field, key):
        reads.append(field)
        return scalar_access(field, key)

    monkeypatch.setattr(ScalarField, "__getitem__", observe)
    assert solver.norm2(residual) == 0.0
    assert reads == [solver.dot_acc]
    reads.clear()
    flags[1].fill(1)
    with pytest.raises(InvalidResidual) as failure:
        solver.norm2_checked(residual, flags)
    assert failure.value.flag_index == 1
    assert reads == [solver.dot_acc]
    reads.clear()
    assert solver.norm2(residual) == 0.0
    assert reads == [solver.dot_acc]


def test_newton_checks_status_from_tangent_before_zero_direction(monkeypatch):
    solver, x, residual = _make_scalar_solver(_make_minimal_layout())
    flag = ti.field(ti.i32, shape=())
    solver.set_residual(lambda: residual.fill(0.0))
    solver.set_tangent_assembler(lambda: flag.fill(1))
    solver.set_residual_failure_flags((flag,))

    def unexpected_linear_solve():
        pytest.fail("Invalid tangent reached the inner solver")

    monkeypatch.setattr(solver, "_setup_linear_solver", unexpected_linear_solve)
    with pytest.raises(InvalidResidual):
        solver.solve(x, residual)
    assert solver._tol_current is None


@pytest.mark.parametrize("line_search", [False, True])
def test_newton_checks_status_from_candidate_residual(line_search):
    solver, x, residual = _make_scalar_solver(_make_minimal_layout(), line_search=line_search)
    flag = ti.field(ti.i32, shape=())

    @ti.kernel
    def evaluate():
        for i in x:
            residual[i] = x[i] - 1.0
        if x[0] > 0.5:
            flag[None] = 1

    solver.set_residual(evaluate)
    solver.set_jacobian_vector_product(solver.copy)
    solver.set_residual_failure_flags((flag,))
    with pytest.raises(InvalidResidual):
        solver.solve(x, residual)
    assert solver._tol_current is None
    if line_search:
        np.testing.assert_array_equal(x.to_numpy(), 0.0)


def test_a_flagged_trial_is_shortened_when_asked_for():
    """The product is half the derivative, so the full step ends at 0.8, beyond the flagged 0.5,
    and half of it at the root 0.4."""
    solver, x, residual = _make_scalar_solver(_make_minimal_layout(), line_search=True)
    flag = ti.field(ti.i32, shape=())

    @ti.kernel
    def evaluate():
        for i in x:
            residual[i] = x[i] - 0.4
        if x[0] > 0.5:
            flag[None] = 1

    @ti.kernel
    def product(out: ti.template(), v: ti.template()):
        for i in v:
            out[i] = 0.5 * v[i]

    solver.set_residual(evaluate)
    solver.set_jacobian_vector_product(product)
    solver.set_residual_failure_flags((flag,), retry_flagged_trials=True)
    result = solver.solve(x, residual, tol=1e-6, collect_history=True)
    assert result["status"] == "converged"
    assert [step["ls_backtracks"] for step in result["history"]] == [1]
    np.testing.assert_allclose(x.to_numpy(), 0.4, rtol=1e-6)
    assert flag[None] == 0


@pytest.mark.parametrize(
    ("method", "expected"),
    [("minres", "MINRESSolver"), ("gmres_fused", "GMRESSolverFused")],
)
def test_method_builds_the_named_inner_solver(method, expected):
    solver = NewtonKrylov(NonlinLayout.scalar(ndim=1, dims=(4,)), method=method, krylov_restart=4)
    assert type(solver.linear_solver).__name__ == expected
    if method == "gmres_fused":
        assert not solver.linear_solver.can_escalate_restart()
    else:
        assert not hasattr(solver.linear_solver, "escalate_restart")


def test_unknown_method_is_refused():
    with pytest.raises(ValueError, match="Unknown Krylov method"):
        NewtonKrylov(NonlinLayout.scalar(ndim=1, dims=(4,)), method="qmr")


# Symmetric indefinite diagonal: CG's first p.Ap is negative from x = 0.
_INDEFINITE_DIAG = (2.0, -3.0, 1.0, -1.5)


def _indefinite_problem(method):
    """``F_i = a_i (x_i - 1) + 0.01 (x_i - 1)^3``, root ``x = 1``; ``J`` is indefinite there."""
    layout = NonlinLayout.scalar(ndim=1, dims=(len(_INDEFINITE_DIAG),))
    solver = NewtonKrylov(layout, dtype=ti.f64, method=method, krylov_maxiter=20)
    x = solver.build_field("x")
    F = solver.build_field("F")
    a = solver.build_field("a")
    solver.place_fields(x, F, a)
    solver.finalize()
    a.from_numpy(np.array(_INDEFINITE_DIAG))

    @ti.kernel
    def residual():
        for i in x:
            e = x[i] - 1.0
            F[i] = a[i] * e + 0.01 * e * e * e

    @ti.kernel
    def jvp(out: ti.template(), v: ti.template()):
        for i in v:
            e = x[i] - 1.0
            out[i] = (a[i] + 0.03 * e * e) * v[i]

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(0.0)
    return solver, x, F


def test_minres_inner_solve_converges_where_cg_breaks_down():
    solver, x, F = _indefinite_problem("cg")
    result = solver.solve(x, F, max_iters=20, tol=1e-10)
    assert result["status"] == "failed"
    assert result["last_step"]["krylov_info"] == 2

    solver, x, F = _indefinite_problem("minres")
    result = solver.solve(x, F, max_iters=20, tol=1e-10)
    assert result["status"] == "converged"
    np.testing.assert_allclose(x.to_numpy(), 1.0, rtol=1e-10)


class _NoMetricPreconditioner(PreconditionerBase):
    def apply(self, z, r):
        self._copy(z, r)


def test_minres_refuses_a_preconditioner_without_a_metric():
    solver, x, F = _indefinite_problem("minres")
    solver.preconditioner = _NoMetricPreconditioner()
    with pytest.raises(ValueError, match="has_metric"):
        solver.solve(x, F, max_iters=5, tol=1e-10)


def test_minres_null_direction_from_a_breakdown_is_rejected():
    """MINRES reports an unusable start (r.M^-1 r <= 0) as info -2 with delta = 0."""
    solver, x, F = _indefinite_problem("minres")
    original = solver.linear_solver.solve

    def broken_start(b, out, **kwargs):
        solver.zero_fields(out)
        return -2, 0, float("nan")

    solver.linear_solver.solve = broken_start
    result = solver.solve(x, F, max_iters=5, tol=1e-10)
    solver.linear_solver.solve = original
    assert result["status"] == "failed" and result["iters"] == 1
    assert result["last_step"]["zero_direction"]
