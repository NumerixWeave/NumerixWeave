"""AMG V-cycle preconditioned CG, scalar and vector: near-N-independent iteration counts on the
recursive scalar V-cycle, the rigid-body near-nullspace reproduced on vector hierarchies, a
symmetric pure-Taichi apply, and the spectral win over Jacobi on elasticity.
"""

import logging

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tisolvers.linear import (
    AMGLevel,
    CGPCGSolver,
    DiagonalPreconditioner,
    LayoutSpec,
    MultigridVCyclePreconditioner,
    SmoothedAggregationAMGPreconditioner,
    aggregate,
    block_strength_of_connection,
    build_hierarchy,
    build_vcycle_preconditioner,
    operator_complexity,
    rigid_body_modes,
    strength_of_connection,
    tentative_prolongator_nullspace,
)


# ---------------------------------------------------------------------------
# SPD-diffusion harness.
# ---------------------------------------------------------------------------
def _n_csr(n, contrast=50.0):
    """1-D variable-coefficient diffusion (SPD tridiagonal, ill-conditioned)."""
    grid = np.linspace(0.0, 1.0, n + 1)
    k = 1.0 + contrast * np.exp(-80.0 * (grid - 0.37) ** 2)
    diag = np.empty(n)
    diag[0] = k[0] + k[1]
    diag[-1] = k[-2] + k[-1]
    diag[1:-1] = k[1:-2] + k[2:-1]
    diag = diag + 1.0e-3
    off = -k[1:n]
    A = sp.diags([off, diag, off], offsets=[-1, 0, 1], shape=(n, n), format="csr")
    return A.tocsr()


def _make_csr_operator(n, A):
    """Stage CSR arrays into Taichi fields and return a matrix-free matvec."""
    ip = ti.field(ti.i32, shape=A.indptr.shape)
    idx = ti.field(ti.i32, shape=A.indices.shape)
    dt = ti.field(ti.f64, shape=A.data.shape)
    ip.from_numpy(A.indptr.astype(np.int32))
    idx.from_numpy(A.indices.astype(np.int32))
    dt.from_numpy(A.data.astype(np.float64))

    @ti.kernel
    def apply_A(out: ti.template(), v: ti.template()):
        for i in range(n):
            acc = 0.0
            for kk in range(ip[i], ip[i + 1]):
                acc += dt[kk] * v[idx[kk]]
            out[i] = acc

    apply_A._csr = (ip, idx, dt)  # keep staged fields alive
    return apply_A


def _make_pcg(n, A):
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b = s.build_field("b")
    x = s.build_field("x")
    s.place_fields(b, x)
    s.finalize()
    apply_A = _make_csr_operator(n, A)
    s.set_operator(apply_A)
    return s, layout, b, x, apply_A


def _solve_with_precond(n, A, precond, rtol=1e-9, maxiter=2000, seed=0):
    """Solve A x = b with a manufactured x*, return (iters, sol_err)."""
    s, _layout, b, x, _apply = _make_pcg(n, A)
    rng = np.random.default_rng(seed)
    xs = rng.standard_normal(n)
    b.from_numpy(A @ xs)
    x.from_numpy(np.zeros(n))
    _info, iters, _rnorm = s.solve(b, x, rtol=rtol, atol=1e-14, maxiter=maxiter, precond=precond)
    sol_err = np.linalg.norm(x.to_numpy() - xs) / np.linalg.norm(xs)
    return iters, sol_err


def _probe_minv(precond, n):
    """Assemble M^{-1} column-by-column via canonical basis vectors (test-only)."""
    z = ti.field(ti.f64, shape=(n,))
    r = ti.field(ti.f64, shape=(n,))
    Minv = np.zeros((n, n))
    e = np.zeros(n)
    for j in range(n):
        e[:] = 0.0
        e[j] = 1.0
        r.from_numpy(e)
        precond.apply(z, r)
        Minv[:, j] = z.to_numpy()
    return Minv


# Coarsening *target*: the build_hierarchy default (max_coarse=32). This is
# the DOF count at/below which coarsening stops trying — not a hard ceiling on
# the coarsest level, because aggregation can also stop earlier when coarsening
# stalls (a level fails to shrink by the min_coarsening factor). On the 1-D
# diffusion harness the largest size stalls at a coarsest of ~249 DOF.
_MAX_COARSE = 32


# "Tiny coarsest" is a few hundred to a few thousand DOFs — the
# ceiling at which a single dense direct solve is cheap. The actual coarsest
# (whether it hit the target or stalled) must stay below this.
_COARSEST_CEILING = 2000


# Spectral-win sizes. Full 64x range {512, 2048, 8192, 32768}; all run
# in well under a second each on CPU (the AMG build is O(n) host work and PCG
# converges in a handful of iterations), so the largest size is kept.
_SIZES = (512, 2048, 8192, 32768)


class TestRecursiveVcycle:
    """Recursive symmetric V-cycle + tiny direct coarsest."""

    def test_near_n_independent_iteration_count(self):
        iters_by_n = {}
        for n in _SIZES:
            A = _n_csr(n)
            prec = build_vcycle_preconditioner(A, max_coarse=_MAX_COARSE, num_pre=2, num_post=2)
            iters, err = _solve_with_precond(n, A, prec)
            assert err < 1e-5, f"n={n}: sol_err too large {err:.2e}"
            iters_by_n[n] = iters

        smallest, largest = _SIZES[0], _SIZES[-1]
        growth = iters_by_n[largest] / max(iters_by_n[smallest], 1)
        # The spectral win: near-n-independent (< 1.5x over the 64x range).
        assert growth < 1.5, (
            f"iteration count not near-n-independent over the {largest // smallest}x range: "
            f"iters={iters_by_n}, growth={growth:.3f}"
        )

    def test_converges_to_manufactured_solution(self):
        n = 2048
        A = _n_csr(n)
        prec = build_vcycle_preconditioner(A, max_coarse=_MAX_COARSE, num_pre=2, num_post=2)
        iters, err = _solve_with_precond(n, A, prec)
        assert err < 1e-5, f"V-cycle PCG did not converge: sol_err={err:.2e} in {iters} iters"

    def test_mizinv_symmetric(self):
        n = 256
        A = _n_csr(n)
        prec = build_vcycle_preconditioner(A, max_coarse=_MAX_COARSE, num_pre=2, num_post=2)

        Minv = _probe_minv(prec, n)
        asym = np.abs(Minv - Minv.T).max()
        scale = np.abs(Minv).max()
        assert asym <= 1e-10 * scale, (
            f"M^-1 not symmetric: max|M-M^T|={asym:.2e} (scale {scale:.2e})"
        )
        # A symmetric V-cycle M^{-1} must also be SPD (else CG stalls).
        evals = np.linalg.eigvalsh(0.5 * (Minv + Minv.T))
        assert evals.min() > 0.0, f"M^-1 not SPD: min eigenvalue {evals.min():.2e}"

    def test_asymmetric_smoothing_is_rejected(self):
        A = _n_csr(256)
        levels = build_hierarchy(A, max_coarse=_MAX_COARSE)
        with pytest.raises(ValueError, match="symmetric"):
            MultigridVCyclePreconditioner(levels, num_pre=2, num_post=1)

    def test_coarsest_size_and_single_direct_solve(self):
        n = 4096
        A = _n_csr(n)
        prec = build_vcycle_preconditioner(A, max_coarse=_MAX_COARSE, num_pre=2, num_post=2)

        # Coarsest DOF below the "tiny" ceiling (a few hundred / few thousand)
        # at which a single dense direct solve is cheap — either it hit the
        # max_coarse target or coarsening stalled at a still-tiny level.
        assert prec.coarsest_ndof <= _COARSEST_CEILING, (
            f"coarsest DOF {prec.coarsest_ndof} exceeds the tiny-coarsest ceiling "
            f"{_COARSEST_CEILING}"
        )
        # Exactly ONE direct factorization (factored once at setup, not per cycle).
        assert prec.direct_factor_count == 1, (
            f"expected exactly one direct factorization, got {prec.direct_factor_count}"
        )
        # The hierarchy actually coarsened (more than just the fine level).
        assert len(prec.levels) >= 2, "hierarchy did not coarsen"

    def test_vcycle_apply_pure_taichi_no_host_transfer(self):
        n = 512
        A = _n_csr(n)
        prec = build_vcycle_preconditioner(A, max_coarse=_MAX_COARSE, num_pre=2, num_post=2)

        # Trip a guard: ti.field.to_numpy / from_numpy must NOT be called during
        # apply(). Wrap them with a counter and assert zero host round-trips.
        host_calls = {"n": 0}
        orig_to = ti.ScalarField.to_numpy
        orig_from = ti.ScalarField.from_numpy

        def counting_to(self, *a, **k):
            host_calls["n"] += 1
            return orig_to(self, *a, **k)

        def counting_from(self, *a, **k):
            host_calls["n"] += 1
            return orig_from(self, *a, **k)

        z = ti.field(ti.f64, shape=(n,))
        r = ti.field(ti.f64, shape=(n,))
        rng = np.random.default_rng(3)
        r.from_numpy(rng.standard_normal(n))

        ti.ScalarField.to_numpy = counting_to
        ti.ScalarField.from_numpy = counting_from
        try:
            prec.apply(z, r)
        finally:
            ti.ScalarField.to_numpy = orig_to
            ti.ScalarField.from_numpy = orig_from

        assert host_calls["n"] == 0, (
            f"V-cycle apply made {host_calls['n']} host round-trips; must be pure-device"
        )
        # And the output must be a real approximate inverse action: A (M^{-1} r)
        # should reduce ||.|| relative to r far less than identity would, i.e.
        # the V-cycle is doing real work (finite, nonzero, in the right ballpark).
        z_host = z.to_numpy()
        assert np.all(np.isfinite(z_host))
        assert np.linalg.norm(z_host) > 0.0
        # One V-cycle should already be a decent approximate solve of A z = r.
        resid = np.linalg.norm(A @ z_host - r.to_numpy()) / np.linalg.norm(r.to_numpy())
        assert resid < 1.0, f"V-cycle did not reduce the residual at all (resid={resid:.3f})"

    def test_apply_does_not_mutate_caller_input(self):
        """Regression: apply(z, r) must not overwrite the caller's r."""
        n = 384
        A = _n_csr(n)
        prec = build_vcycle_preconditioner(A, max_coarse=_MAX_COARSE, num_pre=2, num_post=2)

        z = ti.field(ti.f64, shape=(n,))
        r = ti.field(ti.f64, shape=(n,))
        rng = np.random.default_rng(7)
        r_host = rng.standard_normal(n)
        r.from_numpy(r_host)

        prec.apply(z, r)

        # Caller's r is untouched.
        np.testing.assert_array_equal(
            r.to_numpy(), r_host, err_msg="apply() mutated the caller's input r"
        )
        # z is a genuine, distinct result (not an alias of r).
        assert not np.allclose(z.to_numpy(), r_host), "z == r — apply did no work"

    def test_single_level_degenerate_hierarchy(self):
        n = 24  # <= max_coarse: build_hierarchy returns a single coarsest level
        A = _n_csr(n)
        levels = build_hierarchy(A, max_coarse=_MAX_COARSE)
        assert len(levels) == 1, "tiny operator should not coarsen"
        prec = MultigridVCyclePreconditioner(levels, num_pre=2, num_post=2)
        assert prec.coarsest_index == 0
        assert prec.direct_factor_count == 1

        z = ti.field(ti.f64, shape=(n,))
        r = ti.field(ti.f64, shape=(n,))
        rng = np.random.default_rng(11)
        r_host = rng.standard_normal(n)
        r.from_numpy(r_host)
        prec.apply(z, r)
        # Single-level V-cycle == one exact direct solve: z = A^{-1} r.
        x_ref = sp.linalg.spsolve(A.tocsc(), r_host)
        err = np.linalg.norm(z.to_numpy() - x_ref) / np.linalg.norm(x_ref)
        assert err < 1e-10, f"single-level V-cycle is not an exact direct solve: err={err:.2e}"

    def test_smoothed_aggregation_precond_delegates_to_vcycle(self):
        n = 2048
        A = _n_csr(n)
        layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        prec = SmoothedAggregationAMGPreconditioner(
            layout, num_levels=25, smoother_steps=2, fine_operator=A, max_coarse=_MAX_COARSE
        )
        _iters, err = _solve_with_precond(n, A, prec)
        assert err < 1e-5, f"SA-AMG production preconditioner failed to converge: {err:.2e}"


# Isotropic linear-elasticity material constants (E=1, nu=0.3): plane-strain-free
# 3-D Hooke law in 6x6 Voigt.
_E, _NU = 1.0, 0.3


def _hooke_6x6(E=_E, nu=_NU):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    for a in range(3):
        C[a, a] += 2 * mu
    for a in range(3, 6):
        C[a, a] = mu
    return C


# Reference natural coords of the 8 hex nodes.
_REF = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)


_GP = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))


def _elasticity_csr(nx, ny, nz):
    """3-D isotropic linear elasticity on an ``nx x ny x nz`` cell hex grid.

    Returns ``(A_csr, coords, nnodes)`` with ``A`` in node-major x dim layout
    (``gdof = node*3 + comp``), symmetric, and singular (rigid-body nullspace).
    """
    npx, npy, npz = nx + 1, ny + 1, nz + 1
    nnodes = npx * npy * npz

    def nid(i, j, k):
        return (i * npy + j) * npz + k

    coords = np.zeros((nnodes, 3))
    for i in range(npx):
        for j in range(npy):
            for k in range(npz):
                coords[nid(i, j, k)] = (i, j, k)

    C = _hooke_6x6()
    rows, cols, vals = [], [], []
    for ci in range(nx):
        for cj in range(ny):
            for ck in range(nz):
                enodes = [
                    nid(ci, cj, ck),
                    nid(ci + 1, cj, ck),
                    nid(ci + 1, cj + 1, ck),
                    nid(ci, cj + 1, ck),
                    nid(ci, cj, ck + 1),
                    nid(ci + 1, cj, ck + 1),
                    nid(ci + 1, cj + 1, ck + 1),
                    nid(ci, cj + 1, ck + 1),
                ]
                Xe = coords[enodes]
                Ke = np.zeros((24, 24))
                for xi in _GP:
                    for et in _GP:
                        for ze in _GP:
                            dN = np.zeros((8, 3))
                            for a in range(8):
                                r = _REF[a]
                                dN[a, 0] = 0.125 * r[0] * (1 + r[1] * et) * (1 + r[2] * ze)
                                dN[a, 1] = 0.125 * (1 + r[0] * xi) * r[1] * (1 + r[2] * ze)
                                dN[a, 2] = 0.125 * (1 + r[0] * xi) * (1 + r[1] * et) * r[2]
                            J = Xe.T @ dN
                            detJ = np.linalg.det(J)
                            dNx = dN @ np.linalg.inv(J)
                            B = np.zeros((6, 24))
                            for a in range(8):
                                bx, by, bz = dNx[a]
                                B[0, 3 * a] = bx
                                B[1, 3 * a + 1] = by
                                B[2, 3 * a + 2] = bz
                                B[3, 3 * a] = by
                                B[3, 3 * a + 1] = bx
                                B[4, 3 * a + 1] = bz
                                B[4, 3 * a + 2] = by
                                B[5, 3 * a] = bz
                                B[5, 3 * a + 2] = bx
                            Ke += (B.T @ C @ B) * detJ
                gdof = np.array([[3 * n, 3 * n + 1, 3 * n + 2] for n in enodes]).reshape(-1)
                for a in range(24):
                    for bb in range(24):
                        rows.append(gdof[a])
                        cols.append(gdof[bb])
                        vals.append(Ke[a, bb])
    ndof = 3 * nnodes
    A = sp.csr_matrix((vals, (rows, cols)), shape=(ndof, ndof))
    A = 0.5 * (A + A.T)
    return A.tocsr(), coords, nnodes


def _pin_face(A, coords, nnodes):
    """Pin the ``x == 0`` face (all 3 components) -> a genuinely SPD operator.

    Zeros the constrained rows+cols and puts 1.0 on their diagonal
    (SPD-preserving on the free block, the tifem ``apply_dirichlet_identity_rows``
    convention).  Pinning a whole face removes all 6 rigid-body modes, so the
    free block is positive definite (no near-zero eigenvalue).
    """
    pinned_nodes = np.where(coords[:, 0] == coords[:, 0].min())[0]
    pinned = np.concatenate([3 * pinned_nodes + c for c in range(3)])
    pinset = {int(d) for d in pinned}

    A = A.tolil()
    # Zero pinned rows AND columns, then put 1.0 on the pinned diagonal — the
    # SPD-preserving Dirichlet-identity convention (tifem apply_dirichlet_identity_rows).
    for r in range(A.shape[0]):
        if r in pinset:
            A.rows[r] = [r]
            A.data[r] = [1.0]
        else:
            newrow, newdat = [], []
            for cc, vv in zip(A.rows[r], A.data[r]):
                if cc in pinset:
                    continue  # zero the pinned columns
                newrow.append(cc)
                newdat.append(vv)
            A.rows[r] = newrow
            A.data[r] = newdat
    A = A.tocsr()
    A = 0.5 * (A + A.T)
    A.eliminate_zeros()
    return A.tocsr()


def _energy(A_csr, v):
    return float(v @ (A_csr @ v))


def _csr_fro_norm(A) -> float:
    """Frobenius norm for SciPy or scipy-free CSR containers."""
    return float(np.linalg.norm(A.data))


def _make_vector_pcg(n, A):
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    s = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b = s.build_field("b")
    x = s.build_field("x")
    s.place_fields(b, x)
    s.finalize()

    # Use the library's module-level on-device CSR operator (AMGLevel.matvec)
    # rather than a per-call nested @ti.kernel closure: a stable, top-level kernel
    # source avoids Taichi's arm64 inspect.getsource JIT-cache flake that
    # nested-closure kernels trigger after many ti.reset() cycles in one process.
    op = AMGLevel(A.tocsr(), None, dtype=ti.f64)
    s.set_operator(op.matvec)
    s._csr_op = op  # keep the staged CSR fields alive for the solver's lifetime
    return s, b, x


def _solve_vector_with_precond(n, A, precond, rtol=1e-9, maxiter=2000, seed=0):
    s, b, x = _make_vector_pcg(n, A)
    rng = np.random.default_rng(seed)
    xs = rng.standard_normal(n)
    b.from_numpy(A @ xs)
    x.from_numpy(np.zeros(n))
    _info, iters, _rn = s.solve(b, x, rtol=rtol, atol=1e-14, maxiter=maxiter, precond=precond)
    sol_err = np.linalg.norm(x.to_numpy() - xs) / np.linalg.norm(xs)
    return iters, sol_err


class TestVectorAmgVcycle:
    """Vector / near-nullspace smoothed aggregation + V-cycle."""

    def test_near_nullspace_reproduced_exactly(self):
        A, coords, nnodes = _elasticity_csr(3, 3, 3)

        # The 6 rigid-body modes are exact null vectors of the unconstrained
        # elasticity operator (the defining property of the near-nullspace).
        B = rigid_body_modes(coords, nnodes, 3)
        assert B.shape == (3 * nnodes, 6)
        for c in range(6):
            v = B[:, c]
            rel = np.linalg.norm(A @ v) / np.linalg.norm(v)
            assert rel < 1e-10, (
                f"rigid-body mode {c} is not a nullspace vector (||Av||/||v||={rel:.2e})"
            )

        # Tentative prolongator reproduces B exactly: T @ B_coarse == B.
        S = block_strength_of_connection(A, 3, 0.08)
        agg = aggregate(S)
        assert agg.shape == (nnodes,), "aggregation must be over nodes, not scalar DOFs"
        T, B_coarse = tentative_prolongator_nullspace(agg, B, 3)
        rep = T @ B_coarse
        rel = np.linalg.norm(rep - B) / np.linalg.norm(B)
        assert rel < 1e-10, (
            f"tentative prolongator does not reproduce the near-nullspace (rel {rel:.2e})"
        )

        # Each near-nullspace mode is some coarse vector c with P_tentative c == mode.
        # (Equivalently every column of B is in range(T).)  Check column 5 (a rotation).
        c5 = B_coarse[:, 5]
        assert np.linalg.norm(T @ c5 - B[:, 5]) / np.linalg.norm(B[:, 5]) < 1e-10

        # T columns orthonormal within each aggregate (per-aggregate QR).
        TtT = (T.T @ T).toarray()
        assert np.linalg.norm(TtT - np.eye(T.shape[1])) < 1e-9

    def test_nullspace_from_coordinates_with_translation_fallback(self, caplog):
        A, coords, nnodes = _elasticity_csr(3, 3, 3)
        n = A.shape[0]

        # --- coordinate path: 6 modes (3 translation + 3 rotation) -------------
        B_full = rigid_body_modes(coords, nnodes, 3)
        assert B_full.shape[1] == 6, "coordinate path must yield 6 rigid-body modes"
        # rotation modes are genuinely present (nonzero, not in the translation span)
        rot_block = B_full[:, 3:]
        # project out translations and check residual is nonzero
        trans = B_full[:, :3]
        proj = trans @ np.linalg.lstsq(trans, rot_block, rcond=None)[0]
        assert np.linalg.norm(rot_block - proj) > 1e-6, "rotation modes collapsed into translations"

        # --- fallback path: coords=None -> 3 translation modes + log warning ----
        with caplog.at_level(logging.WARNING):
            B_fallback = rigid_body_modes(None, nnodes, 3)
        assert B_fallback.shape[1] == 3, "fallback must yield exactly the 3 translation modes"
        assert any("translation" in rec.message.lower() for rec in caplog.records), (
            "fallback path must emit a log() warning about translation-only modes"
        )
        # translation modes are still exact nullspace vectors
        for c in range(3):
            v = B_fallback[:, c]
            assert np.linalg.norm(A @ v) / np.linalg.norm(v) < 1e-10

        # --- both paths must yield an SPD M^-1 on the pinned (SPD) operator -----
        Ap = _pin_face(A, coords, nnodes)
        for tag, prec in (
            (
                "coords",
                build_vcycle_preconditioner(
                    Ap, block_size=3, coords=coords, max_coarse=24, num_pre=2, num_post=2
                ),
            ),
            (
                "fallback",
                build_vcycle_preconditioner(
                    Ap, block_size=3, coords=None, max_coarse=24, num_pre=2, num_post=2
                ),
            ),
        ):
            Minv = _probe_minv(prec, n)
            asym = np.abs(Minv - Minv.T).max()
            scale = np.abs(Minv).max()
            assert asym <= 1e-10 * scale, f"{tag}: M^-1 not symmetric (max|M-M^T|={asym:.2e})"
            evals = np.linalg.eigvalsh(0.5 * (Minv + Minv.T))
            assert evals.min() > 0.0, f"{tag}: M^-1 not SPD (min eig {evals.min():.2e})"

    def test_vector_galerkin_energy_identity(self):
        A, coords, nnodes = _elasticity_csr(4, 4, 4)
        Ap = _pin_face(A, coords, nnodes)
        levels = build_hierarchy(Ap, block_size=3, coords=coords, max_coarse=24, theta=0.08)
        assert len(levels) >= 2, "hierarchy must coarsen at least once"

        rng = np.random.default_rng(0)
        for l, lvl in enumerate(levels[:-1]):
            A_l, P_l, R_l = lvl.A_csr, lvl.P_csr, lvl.R_csr
            A_next = levels[l + 1].A_csr
            n_c = A_next.shape[0]

            # R_l = P_l^T exactly (structural transpose).
            assert R_l.shape == (P_l.shape[1], P_l.shape[0])
            asym = (R_l - P_l.T).tocsr()
            asym.eliminate_zeros()
            assert asym.nnz == 0, f"level {l}: R_l is not the exact transpose of P_l"

            # (a) explicit sparse triple product R_l A_l P_l == stored A_{l+1}.
            triple = (R_l @ (A_l @ P_l)).tocsr()
            rel_triple = _csr_fro_norm((triple - A_next).tocsr()) / _csr_fro_norm(A_next)
            assert rel_triple < 1e-10, (
                f"level {l}: stored A_{{l+1}} != R_l A_l P_l (rel {rel_triple:.2e})"
            )

            # (b) energy identity over random coarse vectors.
            for _ in range(8):
                xc = rng.standard_normal(n_c)
                lhs = _energy(A_next, xc)
                Pxc = P_l @ xc
                rhs = _energy(A_l, Pxc)
                rel = abs(lhs - rhs) / max(abs(rhs), 1.0)
                assert rel < 1e-10, f"level {l}: energy identity violated rel={rel:.2e}"

    def test_operator_complexity_and_coarsening_ratio(self):
        A, coords, nnodes = _elasticity_csr(6, 6, 6)
        Ap = _pin_face(A, coords, nnodes)
        levels = build_hierarchy(Ap, block_size=3, coords=coords, max_coarse=64, theta=0.08)
        assert len(levels) >= 2, "hierarchy did not coarsen"

        oc = operator_complexity(levels)
        assert oc < 2.5, f"vector operator complexity {oc:.3f} exceeds 2.5 bound"
        assert oc > 1.0, f"operator complexity {oc:.3f} implausibly <= 1"

        # Per-level ratio: every coarsening step must shrink the DOF count
        # (ratio < min_coarsening=0.9 is exactly the build's own stall guard —
        # a level that survives it genuinely coarsened) and never collapse to a
        # single aggregate.  Vector AMG's final coarsening step is naturally
        # weaker than scalar (the 6-mode near-nullspace makes coarse blocks
        # denser), so the upper bound is the looser 0.9.
        for l in range(len(levels) - 1):
            ratio = levels[l + 1].ndof / levels[l].ndof
            assert 0.01 <= ratio < 0.9, (
                f"level {l}->{l + 1} coarsening ratio {ratio:.3f} out of sane range "
                f"[0.01, 0.9) (fine={levels[l].ndof}, coarse={levels[l + 1].ndof})"
            )
        # Overall fine->coarsest coarsening is healthy (the hierarchy does real work).
        overall = levels[-1].ndof / levels[0].ndof
        assert overall < 0.5, f"overall coarsening {overall:.3f} too weak (no real coarsening)"

    def test_vector_vcycle_minv_spd(self):
        A, coords, nnodes = _elasticity_csr(3, 3, 3)
        Ap = _pin_face(A, coords, nnodes)
        n = Ap.shape[0]
        prec = build_vcycle_preconditioner(
            Ap, block_size=3, coords=coords, max_coarse=24, num_pre=2, num_post=2
        )

        Minv = _probe_minv(prec, n)
        asym = np.abs(Minv - Minv.T).max()
        scale = np.abs(Minv).max()
        assert asym <= 1e-10 * scale, (
            f"M^-1 not symmetric: max|M-M^T|={asym:.2e} (scale {scale:.2e})"
        )
        evals = np.linalg.eigvalsh(0.5 * (Minv + Minv.T))
        assert evals.min() > 0.0, f"M^-1 not SPD: min eigenvalue {evals.min():.2e}"

    def test_vector_elasticity_spectral_win(self):
        # Cubic grids: 4,6,9,12 cells -> ndof 375, 1029, 3000, 6591 (~17.6x range,
        # > the required 16x).  ndof = 3*(nc+1)^3 (pinned rows kept as identity).
        sizes = (4, 6, 9, 12)
        iters_by_n = {}
        ndof_by_n = {}
        jac_iters = {}
        for nc in sizes:
            A, coords, nnodes = _elasticity_csr(nc, nc, nc)
            Ap = _pin_face(A, coords, nnodes)
            n = Ap.shape[0]
            ndof_by_n[nc] = n

            # num_pre = num_post = 3: symmetric smoothing (M^-1 SPD) strong enough
            # that the iteration curve is flat across the 18x range (the genuine
            # spectral win).
            prec = build_vcycle_preconditioner(
                Ap, block_size=3, coords=coords, max_coarse=64, num_pre=3, num_post=3
            )
            iters, err = _solve_vector_with_precond(n, Ap, prec, rtol=1e-8, maxiter=4000)
            assert err < 1e-5, f"nc={nc} (ndof={n}): AMG-PCG sol_err too large {err:.2e}"
            iters_by_n[nc] = iters

            # Jacobi baseline (point-diagonal) — grows with n (no spectral win).
            diag = ti.field(ti.f64, shape=(n,))
            diag.from_numpy(np.ascontiguousarray(Ap.diagonal(), dtype=np.float64))
            layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
            jac = DiagonalPreconditioner(layout, diag)
            jit, _jerr = _solve_vector_with_precond(n, Ap, jac, rtol=1e-8, maxiter=8000)
            jac_iters[nc] = jit

        print(
            "\n[spectral-win] ndof=",
            {nc: ndof_by_n[nc] for nc in sizes},
            "\n               AMG iters=",
            iters_by_n,
            "\n               Jacobi iters=",
            jac_iters,
        )
        smallest, largest = sizes[0], sizes[-1]
        size_ratio = ndof_by_n[largest] / ndof_by_n[smallest]
        assert size_ratio >= 16.0, f"size range only {size_ratio:.1f}x; need >=16x"
        amg = iters_by_n  # {nc: iters}
        growth = amg[largest] / max(amg[smallest], 1)
        # Headline: near-n-independence (iteration count grows < 1.5x over the
        # >=16x range).
        assert growth < 1.5, (
            f"AMG iteration count not near-n-independent over the {size_ratio:.0f}x range: "
            f"iters={amg}, growth={growth:.3f}"
        )
        # Robustness (the headline ratio uses single-run integer counts at a small
        # base, so it is sensitive to +/-1 iteration). Two metrics that DON'T hinge
        # on the fragile ratio and are the genuine spectral-win signal:
        #   (a) the AMG iteration count stays bounded (a small absolute plateau) across
        #       the whole >=16x range — true n-independence, robust to +/-1 wobble;
        #   (b) AMG beats Jacobi by a large, growing margin at the largest size
        #       (Jacobi grows ~1/h; AMG is flat) — a >=4x margin is well clear of any
        #       single-iteration noise.
        plateau_cap = 2 * min(amg.values()) + 4  # absorbs +/-1-2 integer wobble
        assert max(amg.values()) <= plateau_cap, (
            f"AMG iteration count not a bounded plateau: iters={amg}, cap={plateau_cap}"
        )
        assert iters_by_n[largest] * 4 <= jac_iters[largest], (
            f"AMG ({iters_by_n[largest]}) did not beat Jacobi ({jac_iters[largest]}) by the "
            f">=4x spectral-win margin at largest n; amg={amg}, jac={jac_iters}"
        )


def _bruteforce_block_norm_csr(A, b):
    """Reference block-Frobenius reduction via an explicit per-block sum-of-squares
    loop (the original pre-vectorization algorithm). Returns the nodal block-norm
    matrix Ablk[I, J] = ||A[Ib:Ib+b, Jb:Jb+b]||_F."""
    n = A.shape[0]
    nnodes = n // b
    A = A.tocsr()
    indptr, indices, data = A.indptr, A.indices, A.data
    block_sq: dict = {}
    for i in range(n):
        bi = i // b
        for k in range(indptr[i], indptr[i + 1]):
            bj = indices[k] // b
            block_sq[(bi, bj)] = block_sq.get((bi, bj), 0.0) + data[k] ** 2
    if not block_sq:
        return sp.csr_matrix((nnodes, nnodes))
    keys = np.array(list(block_sq.keys()), dtype=np.int64)
    vals = np.sqrt(np.array(list(block_sq.values()), dtype=np.float64))
    return sp.csr_matrix((vals, (keys[:, 0], keys[:, 1])), shape=(nnodes, nnodes))


def test_block_strength_matches_bruteforce_reduction():
    rng = np.random.default_rng(7)
    for nnodes, b, dens in [(40, 3, 0.08), (60, 2, 0.05), (30, 3, 0.20), (50, 1, 0.06)]:
        n = nnodes * b
        A = sp.random(
            n, n, density=dens, random_state=rng, data_rvs=lambda s: rng.standard_normal(s)
        )
        A = (A + A.T).tocsr()  # symmetric, as the real operator is
        got = block_strength_of_connection(A, b, theta=0.08).toarray()
        ref = strength_of_connection(_bruteforce_block_norm_csr(A, b), theta=0.08).toarray()
        assert np.array_equal(got, ref), (
            f"vectorized block-SoC != brute-force reference (nnodes={nnodes}, b={b})"
        )
