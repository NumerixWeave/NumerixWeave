"""Regression: FISTA Lipschitz estimate must not collapse on a zero seed.

Zero initial guess must not collapse the Lipschitz estimate (issue #695).
see lesson L060
"""

import numpy as np
import taichi as ti

from tisolvers.damage import (
    DamageLayout,
    FISTASolver,
)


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


def test_fista_lipschitz_zero_initial_guess():
    nx = ny = 32
    c = 1.0
    # f64: the check compares against a dense reference, so keep FISTA's
    # finishing accuracy out of the picture (f32 stalls near ~2e-2 here).
    problem = Laplacian2DProblem(nx=nx, ny=ny, c=c, dtype=ti.f64)
    problem.setup_problem(lb_value=0.0, rhs_scale=1.0)
    problem.d.fill(0.0)
    problem.d_old.fill(0.0)

    layout = DamageLayout(ndim=2, dims=(nx, ny), kind="scalar")
    solver = FISTASolver(layout, dtype=ti.f64)
    solver.set_operator(problem.apply_A)
    solver.set_rhs(problem.rhs)
    solver.finalize()

    # Unit level: the estimate must reflect the operator's spectrum, not the
    # (zero) seed. Gershgorin for the reflected 5-point stencil: 8/h^2 + c.
    h2 = problem.h * problem.h
    lam_gersh = 8.0 / h2 + c
    L = solver.estimate_lipschitz(problem.d)
    assert 0.1 * lam_gersh < L, f"zero-seed Lipschitz estimate collapsed: L = {L:.3e}"
    assert 1.1 * lam_gersh * 1.01 >= L, f"L = {L:.3e} exceeds Gershgorin bound {lam_gersh:.3e}"

    # Dense NumPy reference: assemble the same reflected stencil and solve.
    n = nx * ny
    A = np.zeros((n, n))
    for i in range(nx):
        for j in range(ny):
            row = i * ny + j
            A[row, row] += 4.0 / h2 + c
            for ii, jj in (
                (max(i - 1, 0), j),
                (min(i + 1, nx - 1), j),
                (i, max(j - 1, 0)),
                (i, min(j + 1, ny - 1)),
            ):
                A[row, ii * ny + jj] -= 1.0 / h2
    d_ref = np.linalg.solve(A, problem.rhs.to_numpy().astype(np.float64).ravel())
    assert d_ref.min() >= 0.0 and d_ref.max() <= 1.0, "reference must be box-inactive"

    # pg_norm is step-scaled (||d - proj(d - g/L)|| ~ ||g||/L in the interior),
    # so the tolerance must be tight for the solution error to land below 1e-3.
    result = solver.solve(
        problem.d,
        problem.d_old,
        lipschitz=None,
        max_iter=20000,
        tol=1e-6,
        verbose=0,
    )

    assert result["lipschitz_clamped"] is False, (
        f"cold-start estimate hit the L_FLOOR clamp: {result}"
    )
    assert result["converged"], f"cold-start FISTA did not converge: {result}"

    err = np.abs(problem.d.to_numpy().astype(np.float64).ravel() - d_ref).max()
    assert err < 1e-3, (
        f"cold-start lipschitz=None solve is wrong: max|d - d_ref| = {err:.3e} "
        f"(pre-fix saturation gives ~{np.abs(1.0 - d_ref).max():.2f})"
    )
