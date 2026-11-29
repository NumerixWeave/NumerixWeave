"""A restarted GMRES that stalls on an ill-conditioned Jacobian is re-solved with a widened
restart instead of returning a stale failed iterate.
"""

import numpy as np
import taichi as ti

from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov


class TestGMRESStagnationRecovery:
    """Regression: inner GMRES stagnation must not surface as a wrong-answer fail."""

    @staticmethod
    def _make_illconditioned_cubic(n=512, contrast=100.0, base_restart=10, restart_max=None):
        """Variable-coefficient 1-D diffusion + cubic: F(x) = A x + a x^3 - b.

        ``A`` is the SPD tridiagonal from a Gaussian-bump conductivity field
        (the ``spd_diffusion_1d`` recipe used by the external benchmark suite).
        Its n^2-scaled conditioning makes restarted GMRES with a small cycle
        stall, mirroring the demos where this bug was found.  Stored as three
        bands so the matvec kernel is O(n), not O(n^2).
        """
        grid = np.linspace(0.0, 1.0, n + 1)
        k = 1.0 + contrast * np.exp(-80.0 * (grid - 0.37) ** 2)
        diag = np.empty(n)
        diag[0] = k[0] + k[1]
        diag[-1] = k[-2] + k[-1]
        if n > 2:
            diag[1:-1] = k[1:-2] + k[2:-1]
        diag = diag + 1.0e-3
        off = -k[1:n]  # length n-1: couples (i, i+1)
        a = 0.1
        x_star = 0.5 * np.sin(np.linspace(0.0, np.pi, n))
        # b = A x_star + a x_star^3, with A the tridiagonal (diag, off).
        Ax = diag * x_star
        Ax[:-1] += off * x_star[1:]
        Ax[1:] += off * x_star[:-1]
        b = Ax + a * x_star**3

        layout = NonlinLayout(ndim=1, dims=(n,), kind="scalar")
        solver = NewtonKrylov(
            layout,
            dtype=ti.f64,
            method="gmres",
            krylov_maxiter=300,
            krylov_restart=base_restart,
            krylov_restart_max=restart_max,
        )
        x = solver.build_field("x")
        F = solver.build_field("F")
        diag_f = ti.field(ti.f64, shape=(n,))
        off_f = ti.field(ti.f64, shape=(n - 1,))
        bf = ti.field(ti.f64, shape=(n,))
        solver.place_fields(x, F)

        @ti.kernel
        def eval_residual():
            for i in range(n):
                s = diag_f[i] * x[i]
                if i > 0:
                    s += off_f[i - 1] * x[i - 1]
                if i < n - 1:
                    s += off_f[i] * x[i + 1]
                F[i] = s + a * x[i] * x[i] * x[i] - bf[i]

        @ti.kernel
        def jac_vec(out: ti.template(), v: ti.template()):
            for i in range(n):
                s = diag_f[i] * v[i]
                if i > 0:
                    s += off_f[i - 1] * v[i - 1]
                if i < n - 1:
                    s += off_f[i] * v[i + 1]
                out[i] = s + 3.0 * a * x[i] * x[i] * v[i]

        solver.set_residual(eval_residual)
        solver.set_jacobian_vector_product(jac_vec)
        solver.finalize()
        diag_f.from_numpy(diag)
        off_f.from_numpy(off)
        bf.from_numpy(b)
        x.from_numpy(np.zeros(n))
        return solver, x, F, x_star, base_restart

    def test_no_headroom_stagnates(self):
        solver, x, F, _x_star, _ = self._make_illconditioned_cubic(restart_max=10)
        result = solver.solve(x, F, max_iters=50, tol=1e-8, verbose=False)
        assert result["status"] != "converged", (
            "control problem unexpectedly converged without escalation; "
            "pick a more ill-conditioned case so the recovery test is not vacuous"
        )

    def test_escalation_recovers_convergence(self):
        """With escalation headroom, the inner GMRES subspace grows on stall and Newton converges to the manufactured root instead of failing."""
        solver, x, F, x_star, base_restart = self._make_illconditioned_cubic(restart_max=60)
        result = solver.solve(x, F, max_iters=50, tol=1e-8, verbose=False)

        assert result["status"] == "converged", f"escalation failed: {result['status']}"
        assert result["F_norm"] < 1e-6
        # Solution matches the manufactured root (not a spurious stall point).
        sol_err = np.linalg.norm(x.to_numpy() - x_star) / np.linalg.norm(x_star)
        assert sol_err < 1e-4, f"converged to wrong point: sol_err={sol_err:.2e}"
        # The effective restart actually escalated past the base (recovery fired).
        assert solver.linear_solver.restart > base_restart, (
            "expected the inner GMRES effective restart to escalate on stagnation"
        )
