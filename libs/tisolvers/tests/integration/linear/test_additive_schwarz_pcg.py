"""``AdditiveSchwarzPreconditioner`` driven by ``CGPCGSolver`` on a 1-D Laplacian: identity,
diagonal and Jacobi local solves converge, and Jacobi needs no more iterations than
diagonal.
"""

import numpy as np
import taichi as ti

from tisolvers.linear import (
    AdditiveSchwarzPreconditioner,
    CGPCGSolver,
    IdentityPreconditioner,
    LayoutSpec,
)


@ti.kernel
def _global_laplacian_1d_kernel(z: ti.template(), x: ti.template()):
    """Apply the 1D Dirichlet Laplacian ``z = -x[i-1] + 2*x[i] - x[i+1]``."""
    n = x.shape[0]
    for i in range(n):
        left = 0.0
        if i > 0:
            left = x[i - 1]
        right = 0.0
        if i < n - 1:
            right = x[i + 1]
        z[i] = -left + 2.0 * x[i] - right


def _build_1d_laplacian_callback(asp):
    """Return a callback applying the 1D Laplacian over each patch extent.

    Reads ``local_u_field[s, li, 0, 0]`` over the actual patch extents
    and writes ``local_Au_field[s, li, 0, 0]`` over the same extents.
    Uses ``to_numpy`` / ``from_numpy`` — not fast, but correct for tests.

    Out-of-patch nodes are 0-padded by the extract kernel,
    which correctly represents Dirichlet BCs for boundary blocks.
    """

    def callback(s: int, local_u_field, local_Au_field) -> None:
        ps = asp.patch_start_py[s]
        pe = asp.patch_end_py[s]
        patch_width = pe[0] - ps[0]

        buf_np = local_u_field.to_numpy()  # shape (num_blocks, n0, 1, 1)
        u_local = buf_np[s, :patch_width, 0, 0].copy()

        Au_local = np.zeros(patch_width, dtype=np.float64)
        for li in range(patch_width):
            left = u_local[li - 1] if li > 0 else 0.0
            right = u_local[li + 1] if li < patch_width - 1 else 0.0
            Au_local[li] = -left + 2.0 * u_local[li] - right

        Au_buf = local_Au_field.to_numpy()
        Au_buf[s, :patch_width, 0, 0] = Au_local
        local_Au_field.from_numpy(Au_buf)

    return callback


class TestAdditiveSchwarzPCG:
    # N=64 is well above the Krylov-dimension floor where CG would saturate;
    # this lets the keystone test (jacobi <= diagonal iterations) be meaningful
    # rather than held by equality at the floor. Still tiny for CPU CI.
    _N = 64
    _BLOCK = (16,)
    _OVERLAP = 2
    _RTOL = 1e-8
    _ATOL = 1e-12
    _MAXITER = 500

    def _make_setup(self):
        """Build a 1D Laplacian solver setup (layout, solver, b, x fields)."""
        layout = LayoutSpec(ndim=1, dims=(self._N,), kind="scalar")
        solver = CGPCGSolver(layout, reduction_mode="pairwise")
        solver.set_operator(_global_laplacian_1d_kernel)

        rng = np.random.default_rng(seed=42)
        b_np = rng.standard_normal(size=layout.dims).astype(np.float64)

        b = ti.field(ti.f64, shape=layout.dims)
        b.from_numpy(b_np)
        x = ti.field(ti.f64, shape=layout.dims)
        x.fill(0.0)
        return layout, solver, b, x, b_np

    def _make_diag_field(self, layout):
        """Constant Laplacian diagonal d=2.0 over the grid."""
        diag = ti.field(ti.f64, shape=layout.dims)
        diag.from_numpy(np.full(layout.dims, 2.0, dtype=np.float64))
        return diag

    def test_pcg_laplacian_with_identity_as_converges_like_unpreconditioned(self):
        """PCG with AS(local_solver='identity') converges similarly to plain CG."""
        # Plain CG baseline.
        _, solver_cg, b_cg, x_cg, _ = self._make_setup()
        info_cg, it_cg, _ = solver_cg.solve(
            b_cg,
            x_cg,
            rtol=self._RTOL,
            atol=self._ATOL,
            maxiter=self._MAXITER,
            precond=IdentityPreconditioner(),
        )
        assert info_cg == 0, f"plain CG must converge; info={info_cg}, iters={it_cg}"

        # PCG with identity-AS.
        layout_as, solver_as, b_as, x_as, _ = self._make_setup()
        asp = AdditiveSchwarzPreconditioner(
            layout_as,
            block_shape=self._BLOCK,
            overlap=self._OVERLAP,
            mode="weighted",
            local_solver="identity",
        )
        info_as, it_as, _ = solver_as.solve(
            b_as,
            x_as,
            rtol=self._RTOL,
            atol=self._ATOL,
            maxiter=self._MAXITER,
            precond=asp,
        )
        assert info_as == 0, f"PCG identity-AS must converge; info={info_as}, iters={it_as}"
        # Identity-AS is mathematically equivalent to identity (PoU weights
        # sum to 1 at every node), so iteration counts must agree closely.
        assert it_as <= it_cg + 2, (
            f"identity-AS PCG should match plain CG iters; cg_iters={it_cg}, as_iters={it_as}"
        )

    def test_pcg_laplacian_with_diagonal_as_converges(self):
        """PCG with AS(local_solver='diagonal') converges on a 1D Laplacian."""
        layout, solver, b, x, _ = self._make_setup()
        diag = self._make_diag_field(layout)

        asp = AdditiveSchwarzPreconditioner(
            layout,
            block_shape=self._BLOCK,
            overlap=self._OVERLAP,
            mode="weighted",
            local_solver="diagonal",
        )
        asp.set_diagonal(diag)

        info, iters, rnorm = solver.solve(
            b,
            x,
            rtol=self._RTOL,
            atol=self._ATOL,
            maxiter=self._MAXITER,
            precond=asp,
        )
        assert info == 0, (
            f"PCG diagonal-AS must converge; info={info}, iters={iters}, rnorm={rnorm}"
        )
        assert iters < self._MAXITER

    def test_pcg_laplacian_with_jacobi_as_converges(self):
        """PCG with AS(local_solver='python_jacobi_debug') converges on a 1D Laplacian."""
        layout, solver, b, x, _ = self._make_setup()
        diag = self._make_diag_field(layout)

        asp = AdditiveSchwarzPreconditioner(
            layout,
            block_shape=self._BLOCK,
            overlap=self._OVERLAP,
            mode="weighted",
            local_solver="python_jacobi_debug",
            local_sweeps=1,
            omega=0.8,
        )
        asp.set_diagonal(diag)
        asp.set_local_operator(_build_1d_laplacian_callback(asp))

        info, iters, rnorm = solver.solve(
            b,
            x,
            rtol=self._RTOL,
            atol=self._ATOL,
            maxiter=self._MAXITER,
            precond=asp,
        )
        assert info == 0, f"PCG jacobi-AS must converge; info={info}, iters={iters}, rnorm={rnorm}"
        assert iters < self._MAXITER

    def test_pcg_laplacian_jacobi_as_not_worse_than_diagonal_iterations(self):
        """Jacobi-AS PCG iterations <= diagonal-AS PCG iterations."""
        # Diagonal-AS run.
        layout_d, solver_d, b_d, x_d, _ = self._make_setup()
        diag_d = self._make_diag_field(layout_d)
        asp_d = AdditiveSchwarzPreconditioner(
            layout_d,
            block_shape=self._BLOCK,
            overlap=self._OVERLAP,
            mode="weighted",
            local_solver="diagonal",
        )
        asp_d.set_diagonal(diag_d)
        info_d, it_d, _ = solver_d.solve(
            b_d,
            x_d,
            rtol=self._RTOL,
            atol=self._ATOL,
            maxiter=self._MAXITER,
            precond=asp_d,
        )
        assert info_d == 0, f"diagonal-AS PCG must converge; info={info_d}, iters={it_d}"

        # Jacobi-AS run on the same problem (independent fields/solver).
        layout_j, solver_j, b_j, x_j, _ = self._make_setup()
        diag_j = self._make_diag_field(layout_j)
        asp_j = AdditiveSchwarzPreconditioner(
            layout_j,
            block_shape=self._BLOCK,
            overlap=self._OVERLAP,
            mode="weighted",
            local_solver="python_jacobi_debug",
            local_sweeps=1,
            omega=0.8,
        )
        asp_j.set_diagonal(diag_j)
        asp_j.set_local_operator(_build_1d_laplacian_callback(asp_j))
        info_j, it_j, _ = solver_j.solve(
            b_j,
            x_j,
            rtol=self._RTOL,
            atol=self._ATOL,
            maxiter=self._MAXITER,
            precond=asp_j,
        )
        assert info_j == 0, f"jacobi-AS PCG must converge; info={info_j}, iters={it_j}"

        assert it_j <= it_d, (
            f"jacobi-AS should not require more iterations than diagonal-AS; "
            f"diag_iters={it_d}, jacobi_iters={it_j}"
        )
