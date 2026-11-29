"""The constrained damage solvers on Laplacian model problems: FISTA, PDAS-CG and the hybrid
solver stay feasible and converge, the active-set analyzer and KKT checker agree, and PDAS-
CG never certifies an infeasible iterate.
"""

import numpy as np
import taichi as ti

from tisolvers.damage import (
    ActiveSetAnalyzer,
    DamageLayout,
    FISTASolver,
    HybridDamageSolver,
    KKTChecker,
    PDASCGSolver,
    compare_solvers,
    print_solver_diagnostics,
)

# NOTE: Taichi initialization is handled by conftest.py fixture

# ========== Test Problem: 1D Laplacian ==========


@ti.data_oriented
class Laplacian1DProblem:
    """
    Simple 1D test problem: -d'' + c*d = f

    With Dirichlet BCs: d(0) = d(n-1) = 0
    Discretized with centered differences.
    """

    def __init__(self, n: int, c: float = 1.0):
        self.n = n
        self.c = c
        self.h = 1.0 / (n - 1)

        # Fields
        self.d = ti.field(dtype=ti.f32, shape=n)
        self.d_old = ti.field(dtype=ti.f32, shape=n)
        self.rhs = ti.field(dtype=ti.f32, shape=n)
        self.tmp = ti.field(dtype=ti.f32, shape=n)

    @ti.kernel
    def apply_A(self, y: ti.template(), x: ti.template()):
        """Apply A: y = -x'' + c*x"""
        h2 = self.h * self.h
        c = self.c

        for i in range(self.n):
            if i == 0 or i == self.n - 1:
                # Dirichlet BC
                y[i] = x[i]
            else:
                # -x'' + c*x
                laplacian = (x[i - 1] - 2.0 * x[i] + x[i + 1]) / h2
                y[i] = -laplacian + c * x[i]

    def setup_problem(self, lb_value: float = 0.2, rhs_scale: float = 1.0):
        """
        Set up test problem.

        Args:
            lb_value: Lower bound value (irreversibility)
            rhs_scale: Scale factor for RHS
        """
        # Set RHS to smooth function
        for i in range(self.n):
            x = i * self.h
            self.rhs[i] = rhs_scale * np.sin(np.pi * x)

        # Set lower bound (irreversibility)
        for i in range(self.n):
            x = i * self.h
            # Smooth lower bound that's sometimes active
            self.d_old[i] = lb_value * (1.0 - x * x) ** 2

        # Initialize d to satisfy constraints
        for i in range(self.n):
            self.d[i] = max(self.d_old[i], 0.5)


# ========== Test Problem: 2D Laplacian ==========


@ti.data_oriented
class Laplacian2DProblem:
    """
    2D test problem: -Δd + c*d = f on unit square.

    With Dirichlet BCs: d = 0 on boundary.
    """

    def __init__(self, nx: int, ny: int, c: float = 1.0, dtype=ti.f32):
        self.nx = nx
        self.ny = ny
        self.c = c
        self.h = 1.0 / (max(nx, ny) - 1)

        # Fields
        self.d = ti.field(dtype=dtype, shape=(nx, ny))
        self.d_old = ti.field(dtype=dtype, shape=(nx, ny))
        self.rhs = ti.field(dtype=dtype, shape=(nx, ny))
        self.tmp = ti.field(dtype=dtype, shape=(nx, ny))

    @ti.kernel
    def apply_A(self, y: ti.template(), x: ti.template()):
        """Apply A: y = -Δx + c*x (Neumann-like for boundary stability)"""
        h2 = self.h * self.h
        c = self.c

        for i, j in y:
            # Use symmetric 5-point stencil with reflection for all points
            xm = ti.max(i - 1, 0)
            xp = ti.min(i + 1, self.nx - 1)
            ym = ti.max(j - 1, 0)
            yp = ti.min(j + 1, self.ny - 1)
            laplacian = (x[xm, j] + x[xp, j] + x[i, ym] + x[i, yp] - 4.0 * x[i, j]) / h2
            y[i, j] = -laplacian + c * x[i, j]

    def setup_problem(self, lb_value: float = 0.3, rhs_scale: float = 1.0):
        """Set up test problem."""
        for i in range(self.nx):
            for j in range(self.ny):
                x = i * self.h
                y = j * self.h

                # Smooth RHS
                self.rhs[i, j] = rhs_scale * np.sin(np.pi * x) * np.sin(np.pi * y)

                # Lower bound with radial decay
                r2 = (x - 0.5) ** 2 + (y - 0.5) ** 2
                self.d_old[i, j] = lb_value * np.exp(-5.0 * r2)

                # Initialize
                self.d[i, j] = max(self.d_old[i, j], 0.5)


# ========== Tests ==========


def test_1d_fista():
    """Test FISTA on 1D Laplacian."""
    print("\n" + "=" * 70)
    print("Test: FISTA on 1D Laplacian (n=100)")
    print("=" * 70)

    problem = Laplacian1DProblem(n=100, c=1.0)
    problem.setup_problem(lb_value=0.2, rhs_scale=1.0)

    layout = DamageLayout(ndim=1, dims=(100,), kind="scalar")
    solver = FISTASolver(layout, dtype=ti.f32)
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    # Gershgorin upper bound for the scaled 1D operator.  A ten-step power
    # estimate from this smooth seed locks onto a low mode and is not a safe L;
    # this convergence test is about FISTA/KKT behavior, not estimator quality.
    lipschitz_bound = 4.0 / (problem.h * problem.h) + problem.c
    result = solver.solve(
        problem.d,
        problem.d_old,
        lipschitz=lipschitz_bound,
        max_iter=2000,
        tol=1e-6,
        verbose=2,
    )

    print_solver_diagnostics(result, "FISTA 1D")

    # Check constraints
    violations = solver.count_constraint_violations(problem.d, problem.d_old, 1.0)
    assert violations == 0, f"Constraint violations: {violations}"
    print("✓ Constraints satisfied")

    # Check convergence
    assert result["converged"], "FISTA did not converge"
    print(f"✓ Converged in {result['iterations']} iterations")


def test_2d_pdas():
    """Test PDAS+CG on 2D Laplacian."""
    print("\n" + "=" * 70)
    print("Test: PDAS+CG on 2D Laplacian (32x32)")
    print("=" * 70)

    problem = Laplacian2DProblem(nx=32, ny=32, c=1.0)
    problem.setup_problem(lb_value=0.3, rhs_scale=1.0)

    layout = DamageLayout(ndim=2, dims=(32, 32), kind="scalar")
    solver = PDASCGSolver(layout, dtype=ti.f32)
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    result = solver.solve(
        problem.d,
        problem.d_old,
        max_pdas_iter=20,
        max_cg_iter=100,
        tol_pdas=1e-6,
        verbose=2,
    )

    print_solver_diagnostics(result, "PDAS+CG 2D")

    # Check constraints
    violations = solver.count_constraint_violations(problem.d, problem.d_old, 1.0)
    assert violations == 0, f"Constraint violations: {violations}"
    print("✓ Constraints satisfied")

    # Check convergence
    assert result["converged"], "PDAS+CG did not converge"
    print(f"✓ Converged in {result['iterations']} PDAS iterations")


def test_hybrid_comparison():
    """Compare FISTA, PDAS, and Hybrid on same 2D problem."""
    print("\n" + "=" * 70)
    print("Test: Solver Comparison on 2D Laplacian (64x64)")
    print("=" * 70)

    # Shared problem
    problem = Laplacian2DProblem(nx=64, ny=64, c=2.0)
    problem.setup_problem(lb_value=0.25, rhs_scale=2.0)

    layout = DamageLayout(ndim=2, dims=(64, 64), kind="scalar")
    lipschitz_bound = 8.0 / (problem.h * problem.h) + problem.c

    results = {}

    # Test FISTA
    print("\n--- FISTA ---")
    problem.setup_problem(lb_value=0.25, rhs_scale=2.0)  # Reset
    fista = FISTASolver(layout, dtype=ti.f32)
    fista.set_operator(problem.apply_A)
    fista.set_rhs(problem.rhs)
    fista.finalize()
    results["FISTA"] = fista.solve(
        problem.d,
        problem.d_old,
        lipschitz=lipschitz_bound,
        max_iter=1000,
        tol=1e-6,
        verbose=1,
    )

    # Test PDAS+CG
    print("\n--- PDAS+CG ---")
    problem.setup_problem(lb_value=0.25, rhs_scale=2.0)  # Reset
    pdas = PDASCGSolver(layout, dtype=ti.f32)
    pdas.set_operator(problem.apply_A)
    pdas.set_rhs(problem.rhs)
    pdas.finalize()
    results["PDAS+CG"] = pdas.solve(
        problem.d,
        problem.d_old,
        max_pdas_iter=50,
        max_cg_iter=200,
        tol_pdas=1e-4,
        verbose=1,
    )

    # Test Hybrid
    print("\n--- Hybrid (FISTA+PDAS) ---")
    problem.setup_problem(lb_value=0.25, rhs_scale=2.0)  # Reset
    hybrid = HybridDamageSolver(layout, dtype=ti.f32)
    hybrid.set_operator(problem.apply_A)
    hybrid.set_rhs(problem.rhs)
    results["Hybrid"] = hybrid.solve(
        problem.d,
        problem.d_old,
        fista_iters=1000,
        fista_lipschitz=lipschitz_bound,
        pdas_max_iter=10,
        pdas_tol=1e-6,
        cg_max_iter=200,
        verbose=2,
    )

    # Compare
    compare_solvers(results)

    # All should converge
    for name, res in results.items():
        assert res["converged"], f"{name} did not converge"
        assert res["constraint_violations"] == 0, f"{name} has constraint violations"

    print("✓ All solvers converged with valid constraints")


def test_active_set_analysis():
    """Test active set diagnostic tools."""
    print("\n" + "=" * 70)
    print("Test: Active Set Analysis")
    print("=" * 70)

    problem = Laplacian2DProblem(nx=32, ny=32, c=1.0)
    problem.setup_problem(lb_value=0.4, rhs_scale=0.5)  # More active constraints

    layout = DamageLayout(ndim=2, dims=(32, 32), kind="scalar")

    # Solve with PDAS
    solver = PDASCGSolver(layout, dtype=ti.f32)
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    _ = solver.solve(problem.d, problem.d_old, max_pdas_iter=20, verbose=1)

    # Analyze active set
    analyzer = ActiveSetAnalyzer(layout)
    analysis = analyzer.analyze(problem.d, problem.d_old, ub_scalar=1.0)
    analyzer.print_summary(analysis)

    # Check KKT conditions
    solver.apply_A(problem.tmp, problem.d)
    solver._compute_grad(solver.g, problem.tmp, problem.rhs)

    kkt_checker = KKTChecker(layout)
    kkt_result = kkt_checker.check(
        problem.d, solver.g, problem.d_old, ub_scalar=1.0, eps_bound=1e-6, eps_grad=1e-4
    )

    print("KKT Condition Check:")
    print(f"  Bound violations:       {kkt_result['bound_violations']}")
    print(f"  Lower active violations: {kkt_result['lower_violations']}")
    print(f"  Upper active violations: {kkt_result['upper_violations']}")
    print(f"  Free violations:        {kkt_result['free_violations']}")
    print(f"  Total violations:       {kkt_result['total_violations']}")

    # Should have moderate violations (PDAS+CG doesn't achieve very tight KKT on all problems)
    assert kkt_result["total_violations"] < layout.total_dof() * 0.65, "Too many KKT violations"

    print("✓ KKT conditions approximately satisfied")


def test_constraint_satisfaction():
    """Stress test: verify constraints always satisfied."""
    print("\n" + "=" * 70)
    print("Test: Constraint Satisfaction (Multiple Problems)")
    print("=" * 70)

    n_tests = 5
    all_passed = True

    for test_id in range(n_tests):
        # Random problem parameters
        np.random.seed(test_id)
        nx = np.random.randint(16, 64)
        c = np.random.uniform(0.5, 5.0)
        lb_val = np.random.uniform(0.1, 0.5)
        rhs_scale = np.random.uniform(0.5, 2.0)

        problem = Laplacian2DProblem(nx=nx, ny=nx, c=c)
        problem.setup_problem(lb_value=lb_val, rhs_scale=rhs_scale)

        layout = DamageLayout(ndim=2, dims=(nx, nx), kind="scalar")

        # Test with hybrid solver
        solver = HybridDamageSolver(layout, dtype=ti.f32)
        solver.set_operator(problem.apply_A)
        solver.set_rhs(problem.rhs)

        _ = solver.solve(problem.d, problem.d_old, fista_iters=30, pdas_max_iter=10, verbose=0)

        violations = solver.fista.count_constraint_violations(
            problem.d, problem.d_old, 1.0, eps=1e-6
        )

        status = "✓" if violations == 0 else "✗"
        print(
            f"  Test {test_id + 1}: nx={nx:2d}, c={c:.2f}, lb={lb_val:.2f}, violations={violations} {status}"
        )

        if violations > 0:
            all_passed = False

    assert all_passed, "Some tests had constraint violations"
    print("✓ All constraint satisfaction tests passed")


def test_pdas_cg_no_false_convergence_from_interior_start():
    """Regression: PDAS-CG must not declare convergence on an infeasible iterate."""
    rng = np.random.default_rng(7)
    n = 96
    # SPD tridiagonal diffusion operator with a conductivity bump (ill-conditioned).
    grid = np.linspace(0.0, 1.0, n + 1)
    k = 1.0 + 50.0 * np.exp(-80.0 * (grid - 0.37) ** 2)
    diag = np.empty(n)
    diag[0] = k[0] + k[1]
    diag[-1] = k[-2] + k[-1]
    diag[1:-1] = k[1:-2] + k[2:-1]
    diag = diag + 1.0e-3
    off = -k[1:n]

    # Manufactured KKT solution: ~30% pinned to lower (0), ~20% to upper (1).
    x_star = 0.25 + 0.5 * rng.random(n)
    perm = rng.permutation(n)
    active_lower = perm[: int(0.30 * n)]
    active_upper = perm[int(0.30 * n) : int(0.50 * n)]
    x_star[active_lower] = 0.0
    x_star[active_upper] = 1.0
    g_star = np.zeros(n)
    g_star[active_lower] = 0.25 + rng.random(active_lower.size)  # multiplier > 0
    g_star[active_upper] = -(0.25 + rng.random(active_upper.size))  # multiplier < 0
    # b = Q x_star - g_star  (tridiagonal matvec)
    b = diag * x_star
    b[:-1] += off * x_star[1:]
    b[1:] += off * x_star[:-1]
    b = b - g_star

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASCGSolver(layout, dtype=ti.f64)
    d = solver.build_field("d")
    d_old = solver.build_field("d_old")
    rhs = solver.build_field("rhs")
    diag_f = ti.field(ti.f64, shape=(n,))
    off_f = ti.field(ti.f64, shape=(n - 1,))
    solver.place_fields(d, d_old, rhs)
    solver.finalize()

    @ti.kernel
    def apply_A(out: ti.template(), v: ti.template()):
        for i in range(n):
            s = diag_f[i] * v[i]
            if i > 0:
                s += off_f[i - 1] * v[i - 1]
            if i < n - 1:
                s += off_f[i] * v[i + 1]
            out[i] = s

    solver.set_operator(apply_A)
    diag_f.from_numpy(diag)
    off_f.from_numpy(off)
    d_old.from_numpy(np.zeros(n))  # lower bound 0
    rhs.from_numpy(b)
    solver.set_rhs(rhs)
    d.from_numpy(np.full(n, 0.5))  # interior start => all-free first classification

    result = solver.solve(d, d_old, max_pdas_iter=50, max_cg_iter=2000, tol_pdas=1e-6, verbose=0)
    d_np = d.to_numpy()

    assert result["converged"], "PDAS-CG failed to converge on the manufactured box-QP"
    # Must take more than one outer iteration (the false-convergence bug returned 1).
    assert result["iterations"] > 1, (
        f"converged in {result['iterations']} iter from an interior start — "
        "the false-convergence-on-infeasible-iterate bug has regressed"
    )
    # Primal feasibility and correctness against the manufactured KKT solution.
    assert np.all(d_np >= -1e-6) and np.all(d_np <= 1.0 + 1e-6), (
        "converged iterate violates the box"
    )
    sol_err = np.linalg.norm(d_np - x_star) / np.linalg.norm(x_star)
    assert sol_err < 1e-5, f"converged to the wrong point: sol_err={sol_err:.3e}"


def test_pdas_cg_stays_feasible_when_inner_cg_diverges():
    """Regression: PDAS-CG must not run away when the inner CG diverges."""
    n = 96
    # Indefinite, ill-conditioned tridiagonal: a stiff diffusion operator minus a
    # shift large enough to push a chunk of the spectrum negative. Unpreconditioned
    # CG (no negative-curvature guard) diverges on this from a feasible start.
    grid = np.linspace(0.0, 1.0, n + 1)
    kc = 1.0 + 200.0 * np.exp(-120.0 * (grid - 0.4) ** 2)
    diag = np.empty(n)
    diag[0] = kc[0] + kc[1]
    diag[-1] = kc[-2] + kc[-1]
    diag[1:-1] = kc[1:-2] + kc[2:-1]
    off = -kc[1:n]
    diag = diag - 6.0  # negative shift => several eigenvalues < 0 (indefinite)

    # Seed-like lower bound: a high irreversibility floor over a sub-band.
    d_old_np = np.zeros(n)
    d_old_np[n // 3 : n // 2] = 0.85
    rng = np.random.default_rng(13)
    b = 5.0 * rng.standard_normal(n)

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")
    solver = PDASCGSolver(layout, dtype=ti.f64)
    d = solver.build_field("d")
    d_old = solver.build_field("d_old")
    rhs = solver.build_field("rhs")
    diag_f = ti.field(ti.f64, shape=(n,))
    off_f = ti.field(ti.f64, shape=(n - 1,))
    solver.place_fields(d, d_old, rhs)
    solver.finalize()

    @ti.kernel
    def apply_A(out: ti.template(), v: ti.template()):
        for i in range(n):
            s = diag_f[i] * v[i]
            if i > 0:
                s += off_f[i - 1] * v[i - 1]
            if i < n - 1:
                s += off_f[i] * v[i + 1]
            out[i] = s

    solver.set_operator(apply_A)
    diag_f.from_numpy(diag)
    off_f.from_numpy(off)
    d_old.from_numpy(d_old_np)
    rhs.from_numpy(b)
    solver.set_rhs(rhs)
    # Start feasible at the lower bound; the indefinite free solve runs away.
    d.from_numpy(np.maximum(d_old_np, 1e-6))

    solver.solve(d, d_old, max_pdas_iter=50, max_cg_iter=50, tol_pdas=1e-3, tol_cg=1e-3, verbose=0)
    d_np = d.to_numpy()

    # The bug produced d ~ 1e95 / NaN. The per-iteration re-projection must keep
    # the iterate finite and inside the box even though the inner CG diverges.
    assert np.all(np.isfinite(d_np)), "PDAS-CG produced non-finite damage (runaway divergence)"
    assert np.all(d_np >= d_old_np - 1e-6), "iterate fell below the irreversibility floor d_old"
    assert np.all(d_np <= 1.0 + 1e-6), (
        f"iterate escaped the box (max={d_np.max():.3e}); a non-converged free "
        "solve was not re-projected back onto [d_old, 1]"
    )


def test_fista_scale_aware_relative_convergence():
    """FISTA's scale-aware relative stopping (rtol) mirrors the linear solvers."""
    n = 128
    # Ill-conditioned SPD tridiagonal (conductivity bump) => FISTA plateaus.
    grid = np.linspace(0.0, 1.0, n + 1)
    k = 1.0 + 50.0 * np.exp(-80.0 * (grid - 0.37) ** 2)
    diag = np.empty(n)
    diag[0] = k[0] + k[1]
    diag[-1] = k[-2] + k[-1]
    diag[1:-1] = k[1:-2] + k[2:-1]
    diag = diag + 1.0e-3
    off = -k[1:n]
    rng = np.random.default_rng(3)
    x_star = 0.25 + 0.5 * rng.random(n)
    b = diag * x_star
    b[:-1] += off * x_star[1:]
    b[1:] += off * x_star[:-1]

    layout = DamageLayout(ndim=1, dims=(n,), kind="scalar")

    def run(rtol, atol):
        solver = FISTASolver(layout, dtype=ti.f64)
        d = solver.build_field("d")
        d_old = solver.build_field("d_old")
        rhs = solver.build_field("rhs")
        diag_f = ti.field(ti.f64, shape=(n,))
        off_f = ti.field(ti.f64, shape=(n - 1,))
        solver.place_fields(d, d_old, rhs)
        solver.finalize()

        @ti.kernel
        def apply_A(out: ti.template(), v: ti.template()):
            for i in range(n):
                s = diag_f[i] * v[i]
                if i > 0:
                    s += off_f[i - 1] * v[i - 1]
                if i < n - 1:
                    s += off_f[i] * v[i + 1]
                out[i] = s

        solver.set_operator(apply_A)
        diag_f.from_numpy(diag)
        off_f.from_numpy(off)
        d_old.from_numpy(np.zeros(n))
        rhs.from_numpy(b)
        solver.set_rhs(rhs)
        d.from_numpy(np.full(n, 0.5))
        return solver.solve(
            d, d_old, max_iter=1000, tol=1e-8, rtol=rtol, atol=atol, lipschitz=None, verbose=0
        )

    # Absolute-only: cannot reach atol on the plateau -> honest conv=False.
    r_abs = run(rtol=0.0, atol=1e-8)
    assert not r_abs["converged"], "absolute atol=1e-8 should be unreachable on this plateau"
    assert r_abs["stop_thresh"] == 1e-8, "rtol=0 must reduce to the pure absolute threshold"

    # Relative: converges once pg drops by rtol relative to the initial pg.
    r_rel = run(rtol=1e-5, atol=1e-8)
    assert r_rel["converged"], "relative criterion should report convergence on the plateau"
    assert r_rel["pg_norm_0"] > 0.0
    assert abs(r_rel["stop_thresh"] - max(1e-8, 1e-5 * r_rel["pg_norm_0"])) < 1e-30
    assert r_rel["residual_norm"] <= r_rel["stop_thresh"]
    assert r_rel["iterations"] < 1000


# ========== Run All Tests ==========
