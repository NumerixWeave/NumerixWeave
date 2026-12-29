"""Primal-dual active-set solvers ``PDASVISolver`` and ``PDASCGSolver``: projection and active-
set classification, the masked operator and reduced right-hand side, inner-solver wiring,
convergence, KKT checks and the initial residual.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.damage import (
    DamageLayout,
    PDASCGSolver,
    PDASVISolver,
)

# ============================================================================
# Test Problem: 1D Laplacian
# ============================================================================


@ti.data_oriented
class Laplacian1DProblem:
    """
    Simple 1D test problem: -d'' + c*d = f
    With Dirichlet BCs: d(0) = d(n-1) = 0
    """

    def __init__(self, n: int, c: float = 1.0):
        self.n = n
        self.c = c
        self.h = 1.0 / (n - 1)

        # Fields
        self.d = ti.field(dtype=ti.f32, shape=n)
        self.d_old = ti.field(dtype=ti.f32, shape=n)
        self.rhs = ti.field(dtype=ti.f32, shape=n)

    @ti.kernel
    def apply_A(self, y: ti.template(), x: ti.template()):
        """Apply A: y = -x'' + c*x"""
        h2 = self.h * self.h
        c = self.c

        for i in range(self.n):
            if i == 0 or i == self.n - 1:
                y[i] = x[i]
            else:
                laplacian = (x[i - 1] - 2.0 * x[i] + x[i + 1]) / h2
                y[i] = -laplacian + c * x[i]

    def setup_problem(self, lb_value: float = 0.2, rhs_scale: float = 1.0):
        """Set up test problem with bounds and RHS."""
        # Set RHS
        for i in range(self.n):
            x = i * self.h
            self.rhs[i] = rhs_scale * np.sin(np.pi * x)

        # Set lower bound
        for i in range(self.n):
            x = i * self.h
            self.d_old[i] = lb_value * (1.0 - x * x) ** 2

        # Initialize d
        for i in range(self.n):
            self.d[i] = max(self.d_old[i], 0.5)


# ============================================================================
# Step 1: Masking + Projection Utilities
# ============================================================================


def test_projection_bounds():
    """Test projection onto box constraints."""
    n = 20
    problem = Laplacian1DProblem(n)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32)
    solver.finalize()

    # Set up d with some values outside bounds
    lb_val = 0.3
    ub_val = 0.9
    for i in range(n):
        problem.d_old[i] = lb_val
        # Some below, some in range, some above
        if i < n // 3:
            problem.d[i] = lb_val - 0.1  # Below
        elif i < 2 * n // 3:
            problem.d[i] = (lb_val + ub_val) / 2  # In range
        else:
            problem.d[i] = ub_val + 0.1  # Above

    # Project
    solver._project_bounds(problem.d, problem.d_old, ub_val)

    # Verify all values are in [lb, ub]
    d_np = problem.d.to_numpy()
    d_old_np = problem.d_old.to_numpy()

    assert np.all(d_np >= d_old_np - 1e-6), "Projection violated lower bound"
    assert np.all(d_np <= ub_val + 1e-6), "Projection violated upper bound"

    # Check actual projection values
    for i in range(n):
        if i < n // 3:
            assert abs(d_np[i] - lb_val) < 1e-5, "Lower bound not enforced"
        elif i < 2 * n // 3:
            # Should be unchanged
            expected = (lb_val + ub_val) / 2
            assert abs(d_np[i] - expected) < 1e-5, "Free value changed"
        else:
            assert abs(d_np[i] - ub_val) < 1e-5, "Upper bound not enforced"


def test_active_set_classification():
    """Test KKT-based active set classification."""
    n = 20
    problem = Laplacian1DProblem(n)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32)
    solver.allocate_workspace()
    solver.finalize()

    lb_val = 0.3
    ub_val = 0.9
    eps_x = 1e-8
    eps_g = 1e-10

    # Set up controlled test cases
    for i in range(n):
        problem.d_old[i] = lb_val

    # Case 1: Lower active (d = lb, g > 0)
    problem.d[0] = lb_val
    solver.g[0] = 0.1  # Positive gradient

    # Case 2: Upper active (d = ub, g < 0)
    problem.d[1] = ub_val
    solver.g[1] = -0.1  # Negative gradient

    # Case 3: Free (d in (lb, ub))
    problem.d[2] = (lb_val + ub_val) / 2
    solver.g[2] = 0.01  # Small gradient

    # Case 4: At lower bound but g < 0 (should be free, wants to move in)
    problem.d[3] = lb_val
    solver.g[3] = -0.1

    # Case 5: At upper bound but g > 0 (should be free, wants to move in)
    problem.d[4] = ub_val
    solver.g[4] = 0.1

    # Classify
    solver._classify_active_set(
        solver.mask_free,
        problem.d,
        solver.g,
        problem.d_old,
        ub_val,
        eps_x,
        eps_g,
    )

    mask = solver.mask_free.to_numpy()

    # Verify classification
    assert mask[0] == 0, "Lower active not detected (d=lb, g>0)"
    assert mask[1] == 0, "Upper active not detected (d=ub, g<0)"
    assert mask[2] == 1, "Free case not detected (d in (lb,ub))"
    assert mask[3] == 1, "False lower active (d=lb, g<0 should be free)"
    assert mask[4] == 1, "False upper active (d=ub, g>0 should be free)"


def test_mask_copy_and_changes():
    """Test mask copying and change detection."""
    n = 10
    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32)
    solver.allocate_workspace()
    solver.finalize()

    # Set up two different masks
    for i in range(n):
        solver.mask_free[i] = 1 if i % 2 == 0 else 0
        solver.mask_free_prev[i] = 1 if i % 2 == 0 else 0

    # No changes
    solver._count_mask_changes(
        solver.mask_changed_field,
        solver.mask_free,
        solver.mask_free_prev,
    )
    assert solver.mask_changed_field[None] == 0, "False positive mask change"

    # Make a change
    solver.mask_free[5] = 1  # Was 0

    solver._count_mask_changes(
        solver.mask_changed_field,
        solver.mask_free,
        solver.mask_free_prev,
    )
    assert solver.mask_changed_field[None] == 1, "Mask change not detected"

    # Test copy
    solver._copy_mask(solver.mask_free_prev, solver.mask_free)
    mask_prev = solver.mask_free_prev.to_numpy()
    mask_curr = solver.mask_free.to_numpy()
    np.testing.assert_array_equal(mask_prev, mask_curr, err_msg="Mask copy failed")


# ============================================================================
# Step 2: Masked Operator Wrapper
# ============================================================================


def test_masked_operator():
    """Test masked operator wrapper correctness."""
    n = 20
    problem = Laplacian1DProblem(n, c=1.0)
    problem.setup_problem()

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32, inner_method="cg")
    solver.allocate_workspace()
    solver.set_operator(problem.apply_A)
    solver.finalize()

    # Create mask: free in middle, active at boundaries
    for i in range(n):
        if i < 5 or i >= 15:
            solver.mask_free[i] = 0  # Active
        else:
            solver.mask_free[i] = 1  # Free

    # Create input vector
    x = solver.build_field("x_test")
    y = solver.build_field("y_test")
    x_masked = solver.build_field("x_masked_test")
    y_expected = solver.build_field("y_expected_test")
    solver.place_fields(x, y, x_masked, y_expected)
    solver.finalize()

    # Initialize x
    for i in range(n):
        x[i] = np.sin(2 * np.pi * i / n)

    # Compute masked operator
    apply_A_free = solver._create_masked_operator()
    apply_A_free(y, x)

    # Manually construct expected result:
    # 1. x_masked = mask .* x
    # 2. y_expected = A * x_masked
    # 3. y_expected = mask .* y_expected
    for i in range(n):
        x_masked[i] = x[i] if solver.mask_free[i] == 1 else 0.0

    problem.apply_A(y_expected, x_masked)

    for i in range(n):
        y_expected[i] = y_expected[i] if solver.mask_free[i] == 1 else 0.0

    # Verify y matches y_expected
    y_np = y.to_numpy()
    y_expected_np = y_expected.to_numpy()

    np.testing.assert_allclose(
        y_np,
        y_expected_np,
        rtol=1e-5,
        atol=1e-6,
        err_msg="Masked operator output doesn't match expected result",
    )


# ============================================================================
# Step 3: Reduced RHS Construction
# ============================================================================


def test_reduced_rhs_construction():
    """Test reduced RHS construction for free set."""
    n = 20
    problem = Laplacian1DProblem(n, c=1.0)
    problem.setup_problem()

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32)
    solver.allocate_workspace()
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    # Create mask and set d
    for i in range(n):
        if i < n // 2:
            solver.mask_free[i] = 0  # Active
            problem.d[i] = problem.d_old[i]  # At lower bound
        else:
            solver.mask_free[i] = 1  # Free
            problem.d[i] = 0.5

    # Build reduced RHS
    solver._build_reduced_rhs(problem.d, problem.d_old)

    # Verify structure
    rhs_free_np = solver.rhs_free.to_numpy()

    # On active set, rhs_free should be zero (masked out)
    for i in range(n // 2):
        assert abs(rhs_free_np[i]) < 1e-6, f"Reduced RHS not zero on active set at i={i}"

    # On free set, should be b - A*d_active
    # (hard to verify exact value without computing manually, but check it's non-zero)
    free_sum = np.sum(np.abs(rhs_free_np[n // 2 :]))
    assert free_sum > 1e-4, "Reduced RHS is zero on free set (suspicious)"


# ============================================================================
# Step 4: Inner Solver Wiring
# ============================================================================


def test_inner_solver_wiring():
    """Test that inner solver is created and wired correctly."""
    n = 30
    problem = Laplacian1DProblem(n, c=1.0)
    problem.setup_problem(lb_value=0.0, rhs_scale=1.0)

    # Test each inner method
    for inner_method in ["cg", "minres", "gmres"]:
        layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
        solver = PDASVISolver(layout, dtype=ti.f32, inner_method=inner_method)
        solver.set_operator(problem.apply_A)
        solver.set_rhs(problem.rhs)
        solver.finalize()

        # Create inner solver
        solver._create_inner_solver()

        assert solver._inner_solver is not None, (
            f"Inner solver not created for method={inner_method}"
        )
        assert solver._inner_solver_finalized, (
            f"Inner solver not finalized for method={inner_method}"
        )

        # Test that we can call solve (even if it doesn't converge perfectly)
        # Set all free (no constraints for this test)
        solver._initialize_mask(solver.mask_free, 1)

        # Create masked operator and solve a small problem
        apply_A_free = solver._create_masked_operator()
        solver._inner_solver.set_operator(apply_A_free)

        # Create simple RHS and solution
        b_test = solver.build_field("b_test")
        x_test = solver.build_field("x_test")
        solver.place_fields(b_test, x_test)
        solver.finalize()

        # Initialize
        for i in range(n):
            b_test[i] = problem.rhs[i]
            x_test[i] = 0.0

        # Solve
        info, iters, _rnorm = solver._inner_solver.solve(
            b_test, x_test, rtol=1e-4, atol=1e-10, maxiter=100
        )

        # Should converge or at least run without crashing
        assert info in [0, 1], f"Inner solver failed with info={info} for method={inner_method}"
        assert iters > 0, f"No iterations performed for method={inner_method}"


# ============================================================================
# Step 5: Full PDAS Outer Loop + Convergence
# ============================================================================


def test_pdas_convergence_simple():
    """Test PDAS converges to constrained solution."""
    n = 30
    problem = Laplacian1DProblem(n, c=1.0)
    problem.setup_problem(lb_value=0.3, rhs_scale=1.0)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32, inner_method="cg")
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    # Solve
    result = solver.solve(
        problem.d,
        problem.d_old,
        max_pdas_iter=20,
        inner_maxiter=100,
        tol_pdas=2e-4,  # Relaxed for f32 precision
        inner_rtol=1e-4,
        inner_atol=1e-10,
        ub_scalar=1.0,
        verbose=1,  # Reduced verbosity
    )

    # Check convergence
    assert result["status"] == "converged", f"PDAS did not converge: {result['status']}"
    assert result["pg_norm"] < 5e-4, f"Projected gradient too large: {result['pg_norm']}"
    assert result["violations"] == 0, f"KKT violations detected: {result['violations']}"

    # Verify constraints satisfied
    d_np = problem.d.to_numpy()
    d_old_np = problem.d_old.to_numpy()

    assert np.all(d_np >= d_old_np - 1e-6), "Lower bound violated"
    assert np.all(d_np <= 1.0 + 1e-6), "Upper bound violated"

    print("\nPDAS Convergence Test Results:")
    print(f"  Status: {result['status']}")
    print(f"  PDAS iters: {result['pdas_iters']}")
    print(f"  Total inner iters: {result['total_inner_iters']}")
    print(f"  Final pg_norm: {result['pg_norm']:.3e}")
    print(f"  Active set flips: {result['active_set_flips']}")


def test_pdas_different_inner_methods():
    """Test PDAS with different inner methods all converge."""
    n = 25
    problem = Laplacian1DProblem(n, c=1.0)

    results = {}

    for inner_method in ["cg", "minres"]:  # Skip gmres for now (slower)
        # Reset problem
        problem.setup_problem(lb_value=0.2, rhs_scale=0.8)

        layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
        solver = PDASVISolver(layout, dtype=ti.f32, inner_method=inner_method)
        solver.set_operator(problem.apply_A)
        solver.set_rhs(problem.rhs)
        solver.finalize()

        result = solver.solve(
            problem.d,
            problem.d_old,
            max_pdas_iter=15,
            inner_maxiter=150,
            tol_pdas=2e-4,  # Relaxed for f32
            inner_rtol=1e-4,
            inner_atol=1e-8,
            verbose=1,
        )

        results[inner_method] = result

        assert result["status"] == "converged", f"Method {inner_method} did not converge"
        assert result["pg_norm"] < 1e-3, (
            f"Method {inner_method} has large pg_norm: {result['pg_norm']}"
        )

    print("\nComparison of inner methods:")
    for method, res in results.items():
        print(
            f"  {method:8s}: {res['pdas_iters']:2d} outer, "
            f"{res['total_inner_iters']:4d} total inner, "
            f"pg_norm={res['pg_norm']:.2e}"
        )


def test_kkt_violations_check():
    """Test KKT violations counting."""
    n = 20
    problem = Laplacian1DProblem(n)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32)
    solver.allocate_workspace()
    solver.finalize()

    lb_val = 0.3
    ub_val = 0.9
    eps_x = 1e-8
    eps_g = 1e-10

    # Set up violations
    for i in range(n):
        problem.d_old[i] = lb_val

    # Case 1: At lower bound with g < 0 (violation)
    problem.d[0] = lb_val
    solver.g[0] = -0.1

    # Case 2: At upper bound with g > 0 (violation)
    problem.d[1] = ub_val
    solver.g[1] = 0.1

    # Case 3: Valid lower active (d=lb, g>0)
    problem.d[2] = lb_val
    solver.g[2] = 0.1

    # Case 4: Valid upper active (d=ub, g<0)
    problem.d[3] = ub_val
    solver.g[3] = -0.1

    # Count violations
    solver._count_kkt_violations(
        solver.violations_count,
        problem.d,
        solver.g,
        problem.d_old,
        ub_val,
        eps_x,
        eps_g,
    )

    violations = solver.violations_count[None]
    assert violations == 2, f"Expected 2 violations, got {violations}"


def test_projected_gradient_norm():
    """Test projected gradient norm computation."""
    n = 20
    problem = Laplacian1DProblem(n)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32)
    solver.allocate_workspace()
    solver.finalize()

    lb_val = 0.3
    ub_val = 0.9
    eps_x = 1e-8

    for i in range(n):
        problem.d_old[i] = lb_val
        problem.d[i] = (lb_val + ub_val) / 2  # All free
        solver.g[i] = 0.0  # Zero gradient

    # Should have zero pg_norm
    solver._compute_projected_gradient_norm2(
        solver.pg_norm2_field,
        problem.d,
        solver.g,
        problem.d_old,
        ub_val,
        eps_x,
    )
    pg_norm = np.sqrt(solver.pg_norm2_field[None])
    assert pg_norm < 1e-10, f"Expected zero pg_norm for free with g=0, got {pg_norm}"

    # Add gradient on free set
    for i in range(n):
        solver.g[i] = 0.1

    solver._compute_projected_gradient_norm2(
        solver.pg_norm2_field,
        problem.d,
        solver.g,
        problem.d_old,
        ub_val,
        eps_x,
    )
    pg_norm = np.sqrt(solver.pg_norm2_field[None])
    expected = 0.1 * np.sqrt(n)
    assert abs(pg_norm - expected) < 1e-3, f"Wrong pg_norm for free set: {pg_norm} vs {expected}"


# ============================================================================
# Step 6: Active Set Analysis
# ============================================================================


def test_active_set_statistics():
    """Test that active set statistics are tracked correctly."""
    n = 30
    problem = Laplacian1DProblem(n, c=1.0)
    problem.setup_problem(lb_value=0.4, rhs_scale=0.5)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32, inner_method="cg")
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    result = solver.solve(
        problem.d,
        problem.d_old,
        max_pdas_iter=20,
        inner_maxiter=100,
        tol_pdas=2e-4,  # Relaxed for f32
        verbose=1,
    )

    assert result["status"] == "converged", "PDAS did not converge"

    # Check that free_dofs_history is tracked
    assert len(result["free_dofs_history"]) > 0, "No free DOF history"
    assert result["free_dofs_history"][-1] > 0, "No free DOFs at end (suspicious)"

    # Check active set flips
    assert result["active_set_flips"] >= 0, "Negative active set flips"

    print("\nActive set statistics:")
    print(f"  Free DOFs history: {result['free_dofs_history']}")
    print(f"  Active set flips: {result['active_set_flips']}")


# ============================================================================
# Step 7: Performance Sanity
# ============================================================================


def test_no_premature_sync():
    """Sanity test that solver runs without crashing."""
    n = 50
    problem = Laplacian1DProblem(n, c=1.0)
    problem.setup_problem(lb_value=0.25, rhs_scale=1.0)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASVISolver(layout, dtype=ti.f32, inner_method="cg")
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    # Run with minimal verbosity (no per-iteration prints)
    result = solver.solve(
        problem.d,
        problem.d_old,
        max_pdas_iter=15,
        inner_maxiter=100,
        tol_pdas=1e-5,
        verbose=0,  # Silent
    )

    assert result["status"] in {"converged", "max_iters"}, "Solver failed in silent mode"
    assert result["pdas_iters"] > 0, "No iterations performed"


# ============================================================================
# Integration Tests
# ============================================================================


def test_comparison_with_pdas_cg():
    """Compare PDAS VI (with CG) against existing PDAS+CG solver."""
    from tisolvers.damage import PDASCGSolver

    n = 25
    problem1 = Laplacian1DProblem(n, c=1.0)
    problem2 = Laplacian1DProblem(n, c=1.0)

    # Same setup
    problem1.setup_problem(lb_value=0.3, rhs_scale=0.8)
    problem2.setup_problem(lb_value=0.3, rhs_scale=0.8)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")

    # PDAS VI
    solver_vi = PDASVISolver(layout, dtype=ti.f32, inner_method="cg")
    solver_vi.set_operator(problem1.apply_A)
    solver_vi.set_rhs(problem1.rhs)
    solver_vi.finalize()

    result_vi = solver_vi.solve(
        problem1.d,
        problem1.d_old,
        max_pdas_iter=20,
        inner_maxiter=100,
        tol_pdas=2e-4,
        inner_rtol=1e-4,
        inner_atol=1e-8,
        verbose=1,
    )

    # PDAS+CG
    solver_cg = PDASCGSolver(layout, dtype=ti.f32)
    solver_cg.set_operator(problem2.apply_A)
    solver_cg.set_rhs(problem2.rhs)
    solver_cg.finalize()

    result_cg = solver_cg.solve(
        problem2.d,
        problem2.d_old,
        max_pdas_iter=20,
        max_cg_iter=100,
        tol_pdas=2e-4,
        verbose=1,
    )

    # Both should converge
    assert result_vi["status"] == "converged", "PDAS VI did not converge"
    assert result_cg["converged"], "PDAS+CG did not converge"

    # Solutions should be close
    d_vi = problem1.d.to_numpy()
    d_cg = problem2.d.to_numpy()
    diff = np.linalg.norm(d_vi - d_cg) / np.linalg.norm(d_cg)

    print("\nPDAS VI vs PDAS+CG comparison:")
    print(f"  PDAS VI iters: {result_vi['pdas_iters']}")
    print(f"  PDAS+CG iters: {result_cg['iterations']}")
    print(f"  Solution diff (relative): {diff:.3e}")

    assert diff < 0.05, f"Solutions differ too much: {diff}"


def test_init_residual_scalar():
    # Setup
    layout = DamageLayout.scalar(ndim=2, dims=(4, 4))
    solver = PDASCGSolver(layout)

    # We need to place our test fields before finalize
    b = solver.build_field("b_test")
    tmp = solver.build_field("tmp_test")
    solver.place_fields(b, tmp)

    solver.finalize()

    # Initialize data
    b_np = np.random.rand(4, 4).astype(np.float32)
    tmp_np = np.random.rand(4, 4).astype(np.float32)
    mask_np = np.random.randint(0, 2, size=(4, 4)).astype(np.uint8)

    b.from_numpy(b_np)
    tmp.from_numpy(tmp_np)
    solver.mask_free.from_numpy(mask_np)

    # Run kernel
    solver._init_residual(solver.r, b, tmp, solver.mask_free)

    # Verify
    r_np = solver.r.to_numpy()
    expected_r = np.where(mask_np == 1, b_np - tmp_np, 0.0)

    assert np.allclose(r_np, expected_r, atol=1e-6)


def test_init_residual_vector():
    # Setup
    vdim = 3
    layout = DamageLayout(ndim=1, dims=(10,), kind="vector", vec_dim=vdim)
    solver = PDASCGSolver(layout)

    b = solver.build_field("b_vec_test")
    tmp = solver.build_field("tmp_vec_test")
    solver.place_fields(b, tmp)

    solver.finalize()

    # Initialize data
    b_np = np.random.rand(10, vdim).astype(np.float32)
    tmp_np = np.random.rand(10, vdim).astype(np.float32)
    mask_np = np.random.randint(0, 2, size=(10, vdim)).astype(np.uint8)

    b.from_numpy(b_np)
    tmp.from_numpy(tmp_np)
    solver.mask_free.from_numpy(mask_np)

    # Run kernel
    solver._init_residual(solver.r, b, tmp, solver.mask_free)

    # Verify
    r_np = solver.r.to_numpy()
    expected_r = np.where(mask_np == 1, b_np - tmp_np, 0.0)

    assert np.allclose(r_np, expected_r, atol=1e-6)


# ============================================================================
# PDASCGSolver vector layout: 3-D box problem with a known active set
# ============================================================================

_BOX_N = 4
_BOX_VDIM = 3
_BOX_MAX_PDAS = 20
_BOX_TOL_PDAS = 1e-6


@ti.data_oriented
class Box3DOperator:
    """``diag(c) + 7-point Laplacian`` (zero Dirichlet outside) on an ``N^3`` grid.

    An SPD M-matrix, applied identically to every component of a vector field.
    """

    def __init__(self, n: int = _BOX_N):
        self.n = n

    @ti.kernel
    def apply_A(self, y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            c = 1.0 + 0.1 * (I[0] + 2 * I[1] + 3 * I[2])
            acc = (c + 6.0) * x[I]
            for ax in ti.static(range(3)):
                e = ti.Vector.unit(3, ax, ti.i32)
                if I[ax] + 1 < self.n:
                    acc -= x[I + e]
                if I[ax] - 1 >= 0:
                    acc -= x[I - e]
            y[I] = acc


def _box_apply_np(x):
    """NumPy reference of :class:`Box3DOperator` on ``(N, N, N[, V])`` arrays."""
    n = x.shape[0]
    i, j, k = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
    c = 1.0 + 0.1 * (i + 2 * j + 3 * k)
    if x.ndim == 4:
        c = c[..., None]
    y = (c + 6.0) * x
    for ax in range(3):
        lo = [slice(None)] * x.ndim
        hi = [slice(None)] * x.ndim
        lo[ax], hi[ax] = slice(0, n - 1), slice(1, n)
        y[tuple(lo)] -= x[tuple(hi)]
        y[tuple(hi)] -= x[tuple(lo)]
    return y


def _box_scalar_problem():
    """One component with a known solution ``x*`` and active set ``S``.

    ``x* = lb`` on ``S`` and ``lb + delta`` (``delta`` in [0.25, 0.27]) off it;
    ``b = A x* - lam`` with ``lam = 0.5`` on ``S``, so at ``x*`` the gradient
    ``A x* - b`` is ``+0.5`` (outward for the lower bound) on ``S`` and 0 on the free
    set: strict complementarity. ``max x* = 0.55``, so ``ub = 1`` stays inactive.
    """
    n = _BOX_N
    i, j, k = np.meshgrid(*(np.arange(n),) * 3, indexing="ij")
    active = (i + j + k) % 3 == 0
    lb = 0.1 + 0.02 * (i + j + k)
    x_star = np.where(active, lb, lb + 0.25 + 0.005 * ((7 * i + 3 * j + k) % 5))
    b = _box_apply_np(x_star) - np.where(active, 0.5, 0.0)
    return lb, b, x_star, active


def _box_vector_problem():
    """Three scaled copies (1.0, 0.8, 1.2) of :func:`_box_scalar_problem`; every
    component is active exactly on ``S``. Initial guess ``d0 = lb``."""
    lb0, b0, x0, active = _box_scalar_problem()
    scales = np.array([1.0, 0.8, 1.2])
    lb = lb0[..., None] * scales
    return lb, b0[..., None] * scales, x0[..., None] * scales, active, lb.copy()


def _run_pdas_cg(layout, lb, b, d0):
    """Run ``PDASCGSolver.solve`` (f64) on the box operator; return result, mask, d."""
    op = Box3DOperator()
    solver = PDASCGSolver(layout, dtype=ti.f64, name=f"PDAS-CG-box-{layout.kind}")
    solver.set_operator(op.apply_A)
    b_f, d_f, lb_f = solver.build_and_place("b", "d", "d_old")
    solver.set_rhs(b_f)
    solver.finalize()
    b_f.from_numpy(b)
    lb_f.from_numpy(lb)
    d_f.from_numpy(d0)
    result = solver.solve(
        d_f,
        lb_f,
        max_pdas_iter=_BOX_MAX_PDAS,
        max_cg_iter=200,
        tol_pdas=_BOX_TOL_PDAS,
        tol_cg=1e-10,
        ub_scalar=1.0,
        verbose=0,
    )
    return result, solver.mask_free.to_numpy(), d_f.to_numpy()


def _solve_box_vector():
    """Vector-layout (``vec_dim=3``) solve of :func:`_box_vector_problem`."""
    lb, b, x_star, active, d0 = _box_vector_problem()
    layout = DamageLayout(ndim=3, dims=(_BOX_N,) * 3, kind="vector", vec_dim=_BOX_VDIM)
    result, mask, d = _run_pdas_cg(layout, lb, b, d0)
    return result, mask, d, lb, b, x_star, active


def _assert_box_vector_solution(result, mask, d, lb, b, x_star, active):
    assert result["converged"], result
    assert result["iterations"] < _BOX_MAX_PDAS, result
    # Masks are 1 = free, 0 = active, per component.
    np.testing.assert_array_equal(mask, np.repeat(~active[..., None], _BOX_VDIM, axis=-1))
    # Active DOFs are clamped into [lb, ub]; here they sit exactly on lb.
    assert np.all(d[active] >= lb[active]) and np.all(d[active] <= 1.0)
    np.testing.assert_array_equal(d[active], lb[active])
    assert np.all(d >= lb) and np.all(d <= 1.0)
    # Free DOFs satisfy the masked residual tolerance of the outer test.
    r = b - _box_apply_np(d)
    assert np.linalg.norm(r[~active]) < _BOX_TOL_PDAS
    np.testing.assert_allclose(d, x_star, rtol=0, atol=1e-8)


def test_pdas_cg_vector_layout_solve_recovers_known_active_set():
    """Vector-layout ``solve()`` (4^3, vec_dim 3) finds the lower-active set of a
    problem with a known solution, clamps it and solves the free block."""
    _assert_box_vector_solution(*_solve_box_vector())


def test_pdas_cg_vector_component_zero_matches_scalar_layout():
    """With components 1 and 2 kept free (lb = -1, far below the iterates), the
    vector-layout mask of component 0 equals the scalar-layout mask, and the other two are
    solved at the points where component 0 is active."""
    lb0, b0, x0, active = _box_scalar_problem()
    dims = (_BOX_N,) * 3

    res_s, mask_s, d_s = _run_pdas_cg(DamageLayout.scalar(ndim=3, dims=dims), lb0, b0, lb0.copy())

    x_free = np.full(dims, 0.4)
    lb = np.stack([lb0, np.full(dims, -1.0), np.full(dims, -1.0)], axis=-1)
    b = np.stack([b0, _box_apply_np(x_free), _box_apply_np(0.5 * x_free)], axis=-1)
    d0 = np.stack([lb0, np.zeros(dims), np.zeros(dims)], axis=-1)
    layout = DamageLayout(ndim=3, dims=dims, kind="vector", vec_dim=_BOX_VDIM)
    res_v, mask_v, d_v = _run_pdas_cg(layout, lb, b, d0)

    assert res_s["converged"] and res_v["converged"]
    np.testing.assert_array_equal(mask_s, (~active).astype(np.uint8))
    np.testing.assert_array_equal(mask_v[..., 0], mask_s)
    np.testing.assert_array_equal(mask_v[..., 1:], 1)
    np.testing.assert_allclose(d_v[..., 0], d_s, rtol=0, atol=1e-8)
    np.testing.assert_allclose(d_v[..., 1], x_free, rtol=0, atol=1e-8)
    np.testing.assert_allclose(d_v[..., 2], 0.5 * x_free, rtol=0, atol=1e-8)
    np.testing.assert_allclose(d_s, x0, rtol=0, atol=1e-8)


def test_pdas_cg_classifies_each_component_of_a_vector_point():
    """``_classify_active_set`` vector branch: an active component leaves the others free."""
    vdim = 3
    n = 6
    layout = DamageLayout(ndim=1, dims=(n,), kind="vector", vec_dim=vdim)
    solver = PDASCGSolver(layout, dtype=ti.f64)
    d, lb = solver.build_and_place("d_cls", "lb_cls")
    solver.finalize()

    lb_np = np.full((n, vdim), 0.3)
    d_np = np.full((n, vdim), 0.6)  # interior
    g_np = np.full((n, vdim), 0.1)
    d_np[1, 0] = 0.3  # point 1: lower active in component 0 only
    d_np[2, 2] = 0.9
    g_np[2, 2] = -0.1  # point 2: upper active in the last component only
    d_np[3, 1] = 0.3
    g_np[3, 1] = -0.1  # point 3: on the lower bound, gradient inward: free
    d_np[4] = 0.3  # point 4: every component lower active
    d_np[5, 1] = 0.9  # point 5: on the upper bound, gradient inward: free
    d.from_numpy(d_np)
    lb.from_numpy(lb_np)
    solver.g.from_numpy(g_np)
    solver._ub_scalar[None] = 0.9
    solver._eps_scalar[None] = 1e-8
    solver._grad_scale[None] = 1.0

    solver._classify_active_set(
        solver.mask_free,
        d,
        solver.g,
        lb,
        solver._ub_scalar,
        solver._eps_scalar,
        solver._grad_scale,
    )

    expected = np.ones((n, vdim))
    expected[1, 0] = expected[2, 2] = 0
    expected[4] = 0
    np.testing.assert_array_equal(solver.mask_free.to_numpy(), expected)


def test_pdas_cg_classifies_by_the_sign_of_a_tiny_gradient():
    """On a bound the sign of the gradient decides, however small it is. Next to a bound the
    gradient must exceed the operator scale times the distance."""
    cases = [  # d, g, free
        (0.0, -1e-20, 1),  # pushed into the box by a tiny drive
        (0.0, 1e-20, 0),
        (0.0, 0.0, 1),
        (1.0, 1e-20, 1),
        (1.0, -1e-20, 0),
        (1e-9, 1e-12, 1),  # a gradient of the size of the CG error
        (1e-9, 1e-6, 0),
        (0.5, 1e3, 1),
    ]
    d_np, g_np, free = (np.array(column) for column in zip(*cases, strict=True))
    n = len(cases)
    solver = PDASCGSolver(DamageLayout.scalar(ndim=1, dims=(n,)), dtype=ti.f64)
    d, lb = solver.build_and_place("d_sign", "lb_sign")
    solver.finalize()
    d.from_numpy(d_np)
    solver.g.from_numpy(g_np)
    solver._ub_scalar[None] = 1.0
    solver._eps_scalar[None] = 1e-8
    solver._grad_scale[None] = 4.0

    solver._classify_active_set(
        solver.mask_free,
        d,
        solver.g,
        lb,
        solver._ub_scalar,
        solver._eps_scalar,
        solver._grad_scale,
    )
    np.testing.assert_array_equal(solver.mask_free.to_numpy(), free)


# Child process: an abort (LLVM verifier) would kill the interpreter.
_LANE_CHILD = r"""
import importlib.util
import sys

import taichi as ti

# Cache off: the test must see this kernel compile, not load it from disk.
ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False, log_level=ti.WARN)
spec = importlib.util.spec_from_file_location("_pdas_vector_lane", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod._assert_box_vector_solution(*mod._solve_box_vector())
print("PDAS_VECTOR_OK")
"""


def test_pdas_cg_vector_solve_compiles_without_cfg_or_advanced_optimization():
    """The vector-layout ``solve()`` compiles and converges with CFG and advanced
    optimization off (the F1 lane; see lesson L502)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    src = Path(__file__).resolve().parents[3] / "src"
    # TI_ARCH is dropped, not set to "cpu": Taichi itself only takes arch names
    # ("x64", "arm64"), and the child pins ``arch=ti.cpu`` in ``ti.init``.
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("TI_CFG_OPTIMIZATION", "TI_ADVANCED_OPTIMIZATION", "TI_OPT_LEVEL", "TI_ARCH")
    }
    env.update(
        TI_CFG_OPTIMIZATION="0",
        TI_ADVANCED_OPTIMIZATION="0",
        TI_OFFLINE_CACHE="0",
        PYTHONPATH=os.pathsep.join(filter(None, [str(src), env.get("PYTHONPATH", "")])),
    )
    proc = subprocess.run(
        [sys.executable, "-c", _LANE_CHILD, str(Path(__file__).resolve())],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert "does not dominate" not in output, output[-4000:]
    assert "TaichiSyntaxError" not in output, output[-4000:]
    assert proc.returncode == 0, output[-4000:]
    assert "PDAS_VECTOR_OK" in proc.stdout, output[-4000:]


def test_pdas_cg_does_not_depend_on_the_units_of_the_operator():
    """The same problem in units a million times larger: same iterates, same solution.

    ``<p, A p>`` falls with the square of the residual, so a fixed bound on it would end the
    inner CG of the small problem before it converged.
    """
    n = 24
    stiffness = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1) + 0.05 * np.eye(n)
    load = 0.04 * np.sin(np.linspace(0.0, 3.0 * np.pi, n))
    lower = np.where(np.arange(n) < 4, 0.3, 0.0)

    def solve(unit):
        matrix = ti.field(ti.f64, shape=(n, n))
        matrix.from_numpy(unit * stiffness)

        @ti.kernel
        def apply_A(y: ti.template(), x: ti.template()):
            for i in y:
                total = ti.f64(0.0)
                for j in range(n):
                    total += matrix[i, j] * x[j]
                y[i] = total

        d, d_old, rhs = (ti.field(ti.f64, shape=n) for _ in range(3))
        d.from_numpy(lower)
        d_old.from_numpy(lower)
        rhs.from_numpy(unit * load)
        solver = PDASCGSolver(DamageLayout(kind="scalar", ndim=1, dims=(n,)), dtype=ti.f64)
        solver.set_operator(apply_A)
        solver.set_rhs(rhs)
        result = solver.solve(
            d, d_old, max_cg_iter=200, tol_pdas=1e-9 * unit, tol_cg=1e-11, verbose=0
        )
        assert result["converged"], result
        return d.to_numpy(), result["iterations"]

    small, small_iterations = solve(1.0e-6)
    large, large_iterations = solve(1.0)
    assert small_iterations == large_iterations
    np.testing.assert_allclose(small, large, rtol=0.0, atol=1e-9)
    assert (large == lower).any() and (large > lower).any()


# ============================================================================
# PDASCGSolver on a chain: second-difference stiffness plus a reaction, f64
# ============================================================================


def _chain_apply_np(x, reaction):
    y = (2.0 + reaction) * x
    y[1:] -= x[:-1]
    y[:-1] -= x[1:]
    return y


def _solve_chain(load, reaction, unit=1.0, **options):
    """Solve with ``A = unit * tridiag(-1, 2 + reaction, -1)`` and ``b = unit * load`` on
    ``0 <= d <= 1`` from ``d = 0``, with the default outer tolerance."""
    n = load.size
    diagonal, d, d_old, rhs = (ti.field(ti.f64, shape=n) for _ in range(4))
    neighbour = ti.field(ti.f64, shape=())
    diagonal.fill(unit * (2.0 + reaction))
    neighbour[None] = unit
    rhs.from_numpy(unit * load)

    @ti.kernel
    def apply_A(y: ti.template(), x: ti.template()):
        for i in y:
            total = diagonal[i] * x[i]
            if i > 0:
                total -= neighbour[None] * x[i - 1]
            if i < n - 1:
                total -= neighbour[None] * x[i + 1]
            y[i] = total

    solver = PDASCGSolver(DamageLayout.scalar(ndim=1, dims=(n,)), dtype=ti.f64)
    solver.set_operator(apply_A)
    solver.set_rhs(rhs)
    options = {"max_cg_iter": 5000, "tol_cg": 1e-11, "verbose": 0, **options}
    result = solver.solve(d, d_old, **options)
    return result, d.to_numpy()


def _assert_chain_solution(d, load, reaction, atol=1e-7):
    """Feasible, and the natural map ``d - P(d - grad)`` is zero everywhere."""
    assert d.min() >= 0.0 and d.max() <= 1.0
    grad = _chain_apply_np(d, reaction) - load
    natural = d - np.clip(d - grad, 0.0, 1.0)
    assert np.abs(natural).max() < atol


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_pdas_cg_frees_a_wide_region_of_tiny_drive_at_once(unit):
    """A positive load that decays over 3000 unknowns: the whole chain is free.

    The load falls below 1e-8 near unknown 1150 and to 1e-16 at the end. A fixed gradient
    tolerance of 1e-8 calls the tail active and frees it one unknown per outer iteration.
    """
    n, reaction = 3000, 0.01
    load = 1e-3 * np.exp(-np.arange(n) / 100.0)
    result, d = _solve_chain(load, reaction, unit)
    assert result["converged"], result
    assert result["iterations"] <= 2
    assert result["outer_residual"] <= result["outer_tolerance"]

    # Thomas algorithm for the unconstrained chain, whose solution is positive.
    pivot, forward = np.empty(n), np.empty(n)
    pivot[0], forward[0] = 2.0 + reaction, load[0]
    for i in range(1, n):
        pivot[i] = 2.0 + reaction - 1.0 / pivot[i - 1]
        forward[i] = load[i] + forward[i - 1] / pivot[i - 1]
    exact = np.empty(n)
    exact[-1] = forward[-1] / pivot[-1]
    for i in range(n - 2, -1, -1):
        exact[i] = (forward[i] + exact[i + 1]) / pivot[i]
    assert exact.min() > 0.0 and np.count_nonzero(exact < 1e-8) > n // 3
    assert d.min() >= 0.0
    np.testing.assert_allclose(d, exact, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_pdas_cg_with_both_bounds_active(unit):
    n, reaction = 400, 0.05
    load = 0.2 * np.sin(np.linspace(0.0, 4.0 * np.pi, n))
    result, d = _solve_chain(load, reaction, unit, max_pdas_iter=100)
    assert result["converged"], result
    _assert_chain_solution(d, load, reaction)
    assert np.count_nonzero(d == 0.0) > n // 10
    assert np.count_nonzero(d == 1.0) > n // 10
    assert np.count_nonzero((d > 0.0) & (d < 1.0)) > 10


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_pdas_cg_with_a_threshold_leaves_most_unknowns_at_the_bound(unit):
    """AT1 has a constant term against the drive: damage starts only where the drive exceeds it."""
    n, reaction = 2000, 0.01
    position = np.arange(n) - n // 2
    load = 0.02 * np.exp(-((position / 40.0) ** 2)) - 0.005
    result, d = _solve_chain(load, reaction, unit, max_pdas_iter=200)
    assert result["converged"], result
    _assert_chain_solution(d, load, reaction)
    assert np.count_nonzero(d == 0.0) > 0.8 * n
    assert d.max() > 0.1


def test_pdas_cg_stops_when_only_weakly_active_unknowns_change():
    """An unknown on its bound with a gradient of round-off size may change set for ever.

    ``A = 2 I`` and the start is the solution. On the left half the multiplier is 1e-14, so the
    first iteration makes these unknowns active: the set changes, and the solve still stops.
    With a multiplier of 1e-3 the change is not weak, and one iteration is not enough.
    """
    n = 200
    left = np.arange(n) < n // 2
    target = np.where(left, 0.0, 0.5)

    @ti.kernel
    def apply_A(y: ti.template(), x: ti.template()):
        for i in y:
            y[i] = 2.0 * x[i]

    def solve(multiplier):
        d, d_old, rhs = (ti.field(ti.f64, shape=n) for _ in range(3))
        d.from_numpy(target)
        rhs.from_numpy(np.where(left, -multiplier, 1.0))
        solver = PDASCGSolver(DamageLayout.scalar(ndim=1, dims=(n,)), dtype=ti.f64)
        solver.set_operator(apply_A)
        solver.set_rhs(rhs)
        result = solver.solve(d, d_old, max_pdas_iter=1, verbose=0)
        assert result["outer_active_set_changes"] == n // 2
        np.testing.assert_array_equal(d.to_numpy(), target)
        return result["converged"]

    assert solve(1e-14)
    assert not solve(1e-3)
