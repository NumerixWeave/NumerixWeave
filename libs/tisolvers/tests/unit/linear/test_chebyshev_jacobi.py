"""``ChebyshevJacobi`` smoothers, point and nodal-block: SPD symmetry, lifted BCs, the lambda-
max estimate and the device block-Gershgorin bound, regularised singular blocks, and the
block V-cycle beating the point one.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tisolvers.linear import (
    BSR3Operator,
    CGPCGSolver,
    ChebyshevJacobi,
    LayoutSpec,
    block_chebyshev_smoother_factory,
    build_hierarchy,
    build_vcycle_preconditioner,
)
from tisolvers.linear.multigrid_vcycle import _block_gershgorin_lambda_max, _gershgorin_lambda_max
from tisolvers.utils.backend import resolve_reduce_dtype
from tisolvers.utils.layout import Layout


def _spd_diffusion_csr(n, contrast=50.0):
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
    return A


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

    # Keep the staged fields alive by attaching them to the callback object.
    apply_A._csr = (ip, idx, dt)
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


def _diag_field(A):
    d = ti.field(ti.f64, shape=A.shape[:1])
    d.from_numpy(A.diagonal().astype(np.float64))
    return d


def _solve_iters(n, A, precond, rtol=1e-9, maxiter=30000):
    s, _layout, b, x, _apply = _make_pcg(n, A)
    rng = np.random.default_rng(0)
    xs = rng.standard_normal(n)
    b.from_numpy(A @ xs)
    x.from_numpy(np.zeros(n))
    _info, iters, _rnorm = s.solve(b, x, rtol=rtol, atol=1e-14, maxiter=maxiter, precond=precond)
    sol_err = np.linalg.norm(x.to_numpy() - xs) / np.linalg.norm(xs)
    return iters, sol_err


def _assemble_minv(precond, n):
    """Probe M^{-1} column-by-column via canonical basis vectors (host loop;
    test-only, not a hot path)."""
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


class TestChebyshevJacobiSmoother:
    """Matrix-free Chebyshev-Jacobi smoother: PCG convergence, symmetry, lifted BC, spectrum estimate and tiny-Dinv clamp."""

    def test_converges_on_spd_diffusion_vs_unpreconditioned_cg(self):
        n = 512
        A = _spd_diffusion_csr(n)
        layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        apply_A = _make_csr_operator(n, A)
        diag = _diag_field(A)
        prec = ChebyshevJacobi(layout, apply_A, diag, degree=4)
        prec.estimate()

        it_cheb, err_cheb = _solve_iters(n, A, prec)
        it_plain, err_plain = _solve_iters(n, A, None)

        assert err_cheb < 1e-5, f"Chebyshev-PCG sol_err too large: {err_cheb:.2e}"
        assert err_plain < 1e-4, f"plain CG did not converge: {err_plain:.2e}"
        assert it_cheb < it_plain, (
            f"expected fewer iters than unpreconditioned CG; got cheb={it_cheb}, plain={it_plain}"
        )

    def test_symmetry_of_preconditioner(self):
        n = 64
        A = _spd_diffusion_csr(n)
        layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        apply_A = _make_csr_operator(n, A)
        diag = _diag_field(A)
        prec = ChebyshevJacobi(layout, apply_A, diag, degree=4)
        prec.estimate()

        Minv = _assemble_minv(prec, n)
        asym = np.abs(Minv - Minv.T).max()
        scale = np.abs(Minv).max()
        assert asym <= 1e-10 * scale, (
            f"M^-1 not symmetric: max|M-M^T|={asym:.2e} (scale {scale:.2e})"
        )
        # M^{-1} must also be SPD (a nonsymmetric/indefinite precond breaks CG).
        evals = np.linalg.eigvalsh(0.5 * (Minv + Minv.T))
        assert evals.min() > 0.0, f"M^-1 not SPD: min eigenvalue {evals.min():.2e}"

    def test_lifted_bc_correctness(self):
        n = 128
        A = _spd_diffusion_csr(n)
        layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        apply_A = _make_csr_operator(n, A)
        diag = _diag_field(A)

        # Constrain both endpoints (classic Dirichlet boundary DOFs).
        sel = np.ones(n)
        bc_dofs = [0, n - 1]
        sel[bc_dofs] = 0.0
        selection = ti.field(ti.f64, shape=(n,))
        selection.from_numpy(sel)

        prec = ChebyshevJacobi(layout, apply_A, diag, degree=4, selection=selection)
        prec.estimate()

        # An arbitrary residual with nonzero entries on the constrained DOFs.
        rng = np.random.default_rng(1)
        r_host = rng.standard_normal(n)
        z = ti.field(ti.f64, shape=(n,))
        r = ti.field(ti.f64, shape=(n,))
        r.from_numpy(r_host)
        prec.apply(z, r)
        z_host = z.to_numpy()

        # The correction must be exactly zero on Dirichlet DOFs: the lifted-BC
        # update never moves the constrained DOFs off their prescribed value, so
        # the residual there (b - A x) stays zero through the iteration.
        for i in bc_dofs:
            assert z_host[i] == 0.0, f"DOF {i} got a nonzero correction: {z_host[i]:.2e}"
        # Free DOFs must still receive a real (nonzero, finite) correction.
        free = np.array([i for i in range(n) if i not in bc_dofs])
        assert np.all(np.isfinite(z_host))
        assert np.linalg.norm(z_host[free]) > 0.0, "free DOFs got no correction"

    def test_beta_estimate_within_bound_of_true_lambda_max(self):
        n = 256
        A = _spd_diffusion_csr(n)
        layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        apply_A = _make_csr_operator(n, A)
        diag = _diag_field(A)
        prec = ChebyshevJacobi(layout, apply_A, diag, degree=4, inflate=1.1, rho=0.1)
        prec.estimate()

        # True λ_max(B) = λ_max(D^{-1}A) (similar matrices).
        Dinv = sp.diags(1.0 / A.diagonal())
        T = (Dinv @ A).toarray()
        T = 0.5 * (T + T.T)
        true_lmax = np.linalg.eigvalsh(T).max()

        # Power iteration is lower-biased: the estimate should approach but not
        # wildly overshoot the truth.
        assert prec.lambda_max <= true_lmax * 1.02, (
            f"lambda_max estimate overshoots truth: est={prec.lambda_max:.4f}, true={true_lmax:.4f}"
        )
        assert prec.lambda_max >= true_lmax * 0.8, (
            f"lambda_max estimate too low (power iteration not converged): "
            f"est={prec.lambda_max:.4f}, true={true_lmax:.4f}"
        )
        # beta = inflate * lambda_max must be a strict upper bound on the truth.
        assert prec.beta >= true_lmax, (
            f"beta must upper-bound true lambda_max; beta={prec.beta:.4f}, true={true_lmax:.4f}"
        )
        # alpha = rho * beta.
        assert abs(prec.alpha - prec.rho * prec.beta) < 1e-12
        assert prec.alpha < prec.beta

    def test_no_nan_under_tiny_dinv_clamp(self):
        n = 96
        A = _spd_diffusion_csr(n)
        layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        apply_A = _make_csr_operator(n, A)

        # Force pathological diagonal entries: exact zeros and tiny values.
        d_host = A.diagonal().astype(np.float64).copy()
        d_host[10] = 0.0
        d_host[20] = 1e-300
        d_host[30] = -0.0
        diag = ti.field(ti.f64, shape=(n,))
        diag.from_numpy(d_host)

        prec = ChebyshevJacobi(layout, apply_A, diag, degree=4)
        prec.estimate()

        rng = np.random.default_rng(2)
        z = ti.field(ti.f64, shape=(n,))
        r = ti.field(ti.f64, shape=(n,))
        r.from_numpy(rng.standard_normal(n))
        prec.apply(z, r)
        z_host = z.to_numpy()
        assert np.all(np.isfinite(z_host)), "tiny-Dinv clamp failed: NaN/Inf in apply output"
        # The D^{-1/2} field itself must be finite (clamp applied).
        assert np.all(np.isfinite(prec.dhalf_inv.to_numpy()))

    def test_power_iteration_beta_estimator(self):
        n = 200
        A = _spd_diffusion_csr(n)
        layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        apply_A = _make_csr_operator(n, A)
        diag = _diag_field(A)
        prec = ChebyshevJacobi(layout, apply_A, diag, degree=4)

        # Default estimate: 20-step Lanczos, no power cycles used.
        assert prec.estimate_method == "lanczos"
        assert prec.estimate_steps == 20
        assert prec.power_cycles == 3
        # Naming a power schedule selects the power method, at its new default
        # length; the shipped 3 x 6 is what the window defect was made of.
        powered = ChebyshevJacobi(layout, apply_A, diag, degree=4, power_steps=6)
        assert powered.estimate_method == "power"
        assert powered.estimate_steps == 6
        assert ChebyshevJacobi(layout, apply_A, diag, degree=4).power_steps == 24

        b1 = prec.estimate()
        lm1 = prec.lambda_max
        b2 = prec.estimate()
        lm2 = prec.lambda_max
        # The seed vector is deterministic, but each Lanczos dot product is an
        # atomic-add reduction whose summation order is not fixed on a GPU, so a
        # repeat agrees only to rounding: each of the 20 steps' n-term sums is
        # good to n * eps relative, giving 20 * n * eps (8.9e-13 at n = 200).
        budget = prec.estimate_steps * n * np.finfo(np.float64).eps
        assert abs(b1 - b2) <= budget * abs(b1)
        assert abs(lm1 - lm2) <= budget * abs(lm1)

        # set_spectrum is an independent API path: a known lambda_max must yield
        # beta = inflate*lambda_max and alpha = rho*beta.
        prec.set_spectrum(5.0)
        assert abs(prec.beta - prec.inflate * 5.0) < 1e-12
        assert abs(prec.alpha - prec.rho * prec.beta) < 1e-12


# ---------------------------------------------------------------------------
# Harnesses
# ---------------------------------------------------------------------------
def _elasticity_like_csr(nx=4, ny=4, nz=4, dim=3, seed=1, off_scale=0.3, diag_floor=2.0):
    """A vector (elasticity-shaped) SPD operator in node-major x dim layout.

    Builds a structured nearest-neighbour graph on an ``nx*ny*nz`` node grid and
    assigns each coupled node pair a dense ``dim x dim`` block (random, then
    symmetrised), with an SPD diagonal block per node carrying genuine 3x3
    intra-node coupling.  The result is SPD, has genuine intra-node block
    coupling (so the block smoother has something to exploit that a point
    diagonal throws away), and is laid out node-major x dim (scalar DOF =
    node*dim + comp), exactly the BSR / V-cycle ordering.

    ``off_scale`` sets the off-diagonal block strength and ``diag_floor`` the SPD
    diagonal-block floor: a smaller ``diag_floor`` / larger ``off_scale`` makes
    the operator less diagonally dominant, so the *intra-node* block coupling the
    point smoother throws away matters more (sharpens the smoothing-factor / iteration-count contrast).  The
    diagonal floor is auto-raised to keep the assembled operator SPD.
    """
    rng = np.random.default_rng(seed)
    nn = nx * ny * nz

    def idx(i, j, k):
        return (i * ny + j) * nz + k

    rows, cols, data = [], [], []

    def add_block(I, J, blk):
        for a in range(dim):
            for b in range(dim):
                rows.append(I * dim + a)
                cols.append(J * dim + b)
                data.append(blk[a, b])

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                I = idx(i, j, k)
                # off-diagonal couplings to +x/+y/+z neighbours (symmetrised)
                for di, dj, dk in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    ii, jj, kk = i + di, j + dj, k + dk
                    if ii < nx and jj < ny and kk < nz:
                        J = idx(ii, jj, kk)
                        C = rng.standard_normal((dim, dim)) * off_scale
                        add_block(I, J, C)
                        add_block(J, I, C.T)
    A = sp.coo_matrix((data, (rows, cols)), shape=(nn * dim, nn * dim)).tocsr()
    A = A + A.T  # ensure exact symmetry of the assembled offdiagonals
    # SPD diagonal block per node (anisotropic, full 3x3 coupling).
    diag_rows, diag_cols, diag_data = [], [], []
    for I in range(nn):
        D = rng.standard_normal((dim, dim))
        D = D @ D.T + diag_floor * np.eye(dim)  # SPD
        for a in range(dim):
            for b in range(dim):
                diag_rows.append(I * dim + a)
                diag_cols.append(I * dim + b)
                diag_data.append(D[a, b])
    Adiag = sp.coo_matrix((diag_data, (diag_rows, diag_cols)), shape=(nn * dim, nn * dim)).tocsr()
    A = (A + Adiag).tocsr()
    A = 0.5 * (A + A.T)
    # Guarantee SPD: lift the spectrum if the weak-diagonal variant dipped below 0.
    lam_min = np.linalg.eigvalsh(A.toarray()).min()
    if lam_min <= 1e-8:
        A = (A + (1e-6 - lam_min) * sp.eye(A.shape[0])).tocsr()
    A.sort_indices()
    return A.tocsr()


def _stage_flat_matvec(A):
    """Stage a scipy CSR into a flat-scalar matrix-free matvec (out = A v)."""
    A = A.tocsr()
    n = A.shape[0]
    ip = ti.field(ti.i32, shape=A.indptr.shape)
    idxf = ti.field(ti.i32, shape=A.indices.shape)
    dt = ti.field(ti.f64, shape=A.data.shape)
    ip.from_numpy(A.indptr.astype(np.int32))
    idxf.from_numpy(A.indices.astype(np.int32))
    dt.from_numpy(A.data.astype(np.float64))

    @ti.kernel
    def matvec(out: ti.template(), v: ti.template()):
        for i in range(n):
            acc = 0.0
            for kk in range(ip[i], ip[i + 1]):
                acc += dt[kk] * v[idxf[kk]]
            out[i] = acc

    matvec._csr = (ip, idxf, dt)  # keep staged fields alive
    return matvec


def _probe_minv_flat(precond, n):
    """Assemble M^{-1} column-by-column on flat scalar fields."""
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


def _smoothing_factor(Minv, A):
    """High-frequency smoothing factor of the error-propagation operator.

    The error propagator is ``E = I - M^{-1} A``.  A smoother is responsible
    ONLY for the high-frequency band (the modes the coarse grid cannot resolve);
    the *full* spectral radius of ``E`` is governed by the LOW-frequency modes a
    smoother deliberately leaves alone, so it is the same for any reasonable
    smoother and does not measure smoothing quality.

    The smoothing factor (Brandt) is therefore the max amplification restricted
    to the high-frequency half of ``A``'s spectrum.  We symmetrise via
    ``Ehat = I - A^{1/2} M^{-1} A^{1/2}`` (eigenvalues == those of ``E``, real),
    classify each eigenvector by its Rayleigh quotient w.r.t. ``A`` (upper half
    of ``[lambda_min, lambda_max]`` == high frequency), and return the max
    ``|eigenvalue|`` over the high-frequency modes.
    """
    Adense = 0.5 * (A.toarray() + A.toarray().T)
    wA, _ = np.linalg.eigh(Adense)
    lam_min, lam_max = wA.min(), wA.max()
    lam_mid = 0.5 * (lam_min + lam_max)
    # A^{1/2} (SPD) for the symmetric similarity transform.
    wq, Vq = np.linalg.eigh(Adense)
    Ahalf = Vq @ np.diag(np.sqrt(np.maximum(wq, 0.0))) @ Vq.T
    Ehat = np.eye(A.shape[0]) - Ahalf @ Minv @ Ahalf
    Ehat = 0.5 * (Ehat + Ehat.T)
    evals, evecs = np.linalg.eigh(Ehat)
    # Each Ehat eigenvector u corresponds to A-eigenvector v = A^{-1/2} u; its
    # frequency is the Rayleigh quotient v^T A v / v^T v.  A^{1/2} u back-maps;
    # equivalently use Rayleigh of (Ahalf @ u) under A.
    worst = 0.0
    for k in range(len(evals)):
        u = evecs[:, k]
        v = Vq @ np.diag(1.0 / np.sqrt(np.maximum(wq, lam_min * 1e-12))) @ Vq.T @ u
        rq = (v @ (Adense @ v)) / (v @ v)
        if rq >= lam_mid:  # high-frequency mode
            worst = max(worst, abs(evals[k]))
    return float(worst)


def _make_block_smoother(A, degree=3):
    """A standalone block Chebyshev-Jacobi smoother on the full operator A.

    Uses the BSR block-diagonal (the production source) + the block-Gershgorin
    spectral bound, exactly as the V-cycle fine-level factory does.
    """
    dim = 3
    nnodes = A.shape[0] // dim
    bsr = BSR3Operator(A, block_size=dim)
    block_diag = bsr.extract_block_diagonal()
    layout = Layout(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)
    prec = ChebyshevJacobi(layout, bsr.matvec_flat, block_diag, degree=degree)
    prec.set_spectrum(_block_gershgorin_lambda_max(A, dim, bsr=bsr))  # production: BSR fields
    prec._bsr = bsr  # keep alive
    return prec


def _make_block_smoother_sel(A, selection_np, degree=3):
    """A standalone block Chebyshev-Jacobi smoother with a per-component
    Dirichlet selection mask (a flat scalar ``ndof`` field, ``1`` free /
    ``0`` constrained, node-major x dim).
    """
    dim = 3
    nnodes = A.shape[0] // dim
    bsr = BSR3Operator(A, block_size=dim)
    block_diag = bsr.extract_block_diagonal()
    layout = Layout(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)
    sel = ti.field(ti.f64, shape=(A.shape[0],))
    sel.from_numpy(np.ascontiguousarray(selection_np, dtype=np.float64))
    prec = ChebyshevJacobi(layout, bsr.matvec_flat, block_diag, degree=degree, selection=sel)
    prec.set_spectrum(_block_gershgorin_lambda_max(A, dim, bsr=bsr))  # production: BSR fields
    prec._bsr = bsr  # keep alive
    prec._sel = sel  # keep alive
    return prec


def _make_point_smoother(A, degree=3):
    """A standalone point Chebyshev-Jacobi smoother on the full operator A."""
    n = A.shape[0]
    matvec = _stage_flat_matvec(A)
    diag = ti.field(ti.f64, shape=(n,))
    diag.from_numpy(np.ascontiguousarray(A.diagonal(), dtype=np.float64))
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    prec = ChebyshevJacobi(layout, matvec, diag, degree=degree)
    prec.set_spectrum(_gershgorin_lambda_max(A))
    prec._matvec = matvec  # keep alive
    return prec


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestChebyshevBlockJacobiSmoother:
    """Chebyshev-accelerated block-Jacobi smoother: symmetry, smoothing factor, V-cycle iterations."""

    def test_block_smoother_Minv_symmetry(self):
        A = _elasticity_like_csr(nx=3, ny=3, nz=3, dim=3, seed=2)
        n = A.shape[0]

        # (a) the standalone block smoother M^{-1} is symmetric + SPD.
        prec = _make_block_smoother(A, degree=3)
        Minv = _probe_minv_flat(prec, n)
        asym = np.abs(Minv - Minv.T).max()
        scale = np.abs(Minv).max()
        assert asym <= 1e-10 * scale, (
            f"block smoother M^-1 not symmetric: max|M-M^T|={asym:.2e} (scale {scale:.2e})"
        )
        evals = np.linalg.eigvalsh(0.5 * (Minv + Minv.T))
        assert evals.min() > 0.0, f"block smoother M^-1 not SPD: min eigenvalue {evals.min():.2e}"

        # (b) R_a is the genuine symmetric inverse-sqrt of the SPD nodal block
        #     (the structural reason M^{-1} = R q(B) R stays symmetric).
        dim = 3
        nnodes = n // dim
        Rnp = prec.Rblk.to_numpy()
        for a in range(min(nnodes, 6)):
            Ga = A.toarray()[a * dim : a * dim + dim, a * dim : a * dim + dim]
            w, V = np.linalg.eigh(0.5 * (Ga + Ga.T))
            Rexp = V @ np.diag(w**-0.5) @ V.T
            rel = np.linalg.norm(Rnp[a] - Rexp) / np.linalg.norm(Rexp)
            assert rel < 1e-9, f"node {a}: R_a != G_a^-1/2 (rel={rel:.2e})"

        # (c) the FULL block-smoothed V-cycle M^{-1} is symmetric + SPD (the
        #     downstream invariant: symmetric smoother + num_pre==num_post).
        vcyc = build_vcycle_preconditioner(
            A,
            block_size=dim,
            max_coarse=24,
            num_pre=2,
            num_post=2,
            use_block_smoother=True,
        )
        Minv_v = _probe_minv_flat(vcyc, n)
        asym_v = np.abs(Minv_v - Minv_v.T).max()
        scale_v = np.abs(Minv_v).max()
        assert asym_v <= 1e-10 * scale_v, (
            f"block V-cycle M^-1 not symmetric: max|M-M^T|={asym_v:.2e} (scale {scale_v:.2e})"
        )
        ev_v = np.linalg.eigvalsh(0.5 * (Minv_v + Minv_v.T))
        assert ev_v.min() > 0.0, f"block V-cycle M^-1 not SPD: min eigenvalue {ev_v.min():.2e}"

    def test_block_smoother_Minv_symmetry_partial_node_selection(self):
        A = _elasticity_like_csr(nx=2, ny=2, nz=2, dim=3, seed=12)
        dim = 3
        n = A.shape[0]
        nnodes = n // dim

        # A genuine roller BC: some nodes fully free, some PARTIALLY constrained
        # (a subset of their components), some fully constrained.
        sel = np.ones(n)
        # node 0: x-only constrained (y, z free) -> partial.
        sel[0 * dim + 0] = 0.0
        # node 7: y + z constrained (x free) -> partial.
        sel[7 * dim + 1] = 0.0
        sel[7 * dim + 2] = 0.0
        # node 3: fully constrained.
        sel[3 * dim : 3 * dim + dim] = 0.0
        assert nnodes >= 8

        prec = _make_block_smoother_sel(A, sel, degree=3)
        Minv = _probe_minv_flat(prec, n)

        asym = np.abs(Minv - Minv.T).max()
        scale = np.abs(Minv).max()
        assert scale > 0.0, "M^-1 is all-zero — the selection masked everything"
        assert asym <= 1e-10 * scale, (
            f"partial-node block smoother M^-1 not symmetric: "
            f"max|M-M^T|={asym:.3e} (rel {asym / scale:.3e}); the per-component "
            f"selection must commute with the nodal inverse-sqrt block"
        )
        # Constrained DOFs receive no correction (lifted BC) and stay symmetric.
        constrained = np.where(sel == 0.0)[0]
        assert np.allclose(Minv[constrained, :], 0.0, atol=1e-300), (
            "constrained DOFs (rows) received a non-zero correction"
        )
        assert np.allclose(Minv[:, constrained], 0.0, atol=1e-300), (
            "constrained DOFs (columns) received a non-zero correction"
        )

    def test_block_smoothing_factor_le_point_chebyshev(self):
        A = _elasticity_like_csr(nx=3, ny=3, nz=3, dim=3, seed=3)
        n = A.shape[0]

        block = _make_block_smoother(A, degree=3)
        point = _make_point_smoother(A, degree=3)

        Minv_block = _probe_minv_flat(block, n)
        Minv_point = _probe_minv_flat(point, n)

        rho_block = _smoothing_factor(Minv_block, A)
        rho_point = _smoothing_factor(Minv_point, A)

        # The block smoother must not be WORSE than the point smoother; on a
        # genuinely block-coupled elasticity operator it is strictly better.
        assert rho_block <= rho_point + 1e-12, (
            f"block smoothing factor {rho_block:.4f} exceeds point "
            f"{rho_point:.4f} (block should be <=)"
        )
        # Both must be stable smoothers (the polynomial must not amplify).
        assert rho_block <= 1.0 + 1e-8, f"block smoother unstable: rho={rho_block:.4f}"
        assert rho_point <= 1.0 + 1e-8, f"point smoother unstable: rho={rho_point:.4f}"

    def test_block_vcycle_fewer_iterations_than_point(self):
        # A less diagonally-dominant variant so the intra-node block coupling the
        # point smoother throws away genuinely matters (otherwise both converge
        # in the same handful of iterations and the test cannot discriminate).
        A = _elasticity_like_csr(nx=5, ny=5, nz=5, dim=3, seed=4, off_scale=0.6, diag_floor=1.0)
        n = A.shape[0]
        dim = 3

        rng = np.random.default_rng(11)
        b_host = rng.standard_normal(n)

        def pcg_iters(use_block):
            layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
            s = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
            bf = s.build_field("b")
            xf = s.build_field("x")
            s.place_fields(bf, xf)
            s.finalize()
            matvec = _stage_flat_matvec(A)
            s.set_operator(matvec)
            prec = build_vcycle_preconditioner(
                A,
                block_size=dim,
                max_coarse=24,
                num_pre=1,
                num_post=1,
                use_bsr_fine=not use_block,  # point path still uses BSR fine op
                use_block_smoother=use_block,
            )
            bf.from_numpy(b_host)
            xf.from_numpy(np.zeros(n))
            _info, iters, _rnorm = s.solve(bf, xf, rtol=1e-8, atol=1e-14, maxiter=500, precond=prec)
            return iters, xf.to_numpy(), matvec

        it_block, x_block, _mb = pcg_iters(use_block=True)
        it_point, x_point, _mp = pcg_iters(use_block=False)

        # Both must converge to the same solution (genuine reference).
        res_block = np.linalg.norm(A @ x_block - b_host) / np.linalg.norm(b_host)
        res_point = np.linalg.norm(A @ x_point - b_host) / np.linalg.norm(b_host)
        assert res_block < 1e-6, f"block PCG did not converge (res={res_block:.2e})"
        assert res_point < 1e-6, f"point PCG did not converge (res={res_point:.2e})"

        # On a genuinely block-coupled elasticity operator the block smoother
        # reaches the same residual in STRICTLY fewer PCG iterations.
        assert it_block < it_point, (
            f"block V-cycle did not reduce the PCG iteration count: block "
            f"{it_block} vs point {it_point} (block should be strictly fewer)"
        )

    # ----------------------------------------------------------- failure paths
    def test_singular_nodal_block_regularized_finite_symmetric(self):
        A = _elasticity_like_csr(nx=2, ny=2, nz=2, dim=3, seed=5)
        Adense = A.toarray()
        dim = 3
        n = A.shape[0]
        # Force node 0's diagonal block to be (numerically) rank-deficient: zero
        # the whole 3x3 diagonal block.  The operator's offdiagonals keep A SPD
        # enough that the regularised inverse-sqrt must stay finite.
        Adense[0:dim, 0:dim] = 0.0
        Asing = sp.csr_matrix(0.5 * (Adense + Adense.T))
        Asing.sort_indices()

        bsr = BSR3Operator(Asing, block_size=dim)
        block_diag = bsr.extract_block_diagonal()
        nnodes = n // dim
        layout = Layout(ndim=1, dims=(nnodes,), kind="vector", vec_dim=dim)
        prec = ChebyshevJacobi(layout, bsr.matvec_flat, block_diag, degree=3)
        prec.set_spectrum(2.0)

        Rnp = prec.Rblk.to_numpy()
        assert np.all(np.isfinite(Rnp)), "R_a is non-finite on a singular block"
        # Node 0's R block is symmetric (the floor preserves symmetry).
        R0 = Rnp[0]
        assert np.abs(R0 - R0.T).max() <= 1e-10 * max(np.abs(R0).max(), 1e-30), (
            "regularised R_a on a singular block is not symmetric"
        )

        # apply() produces a finite, symmetric M^{-1} action.
        Minv = _probe_minv_flat(prec, n)
        assert np.all(np.isfinite(Minv)), "M^-1 non-finite with a singular block"
        asym = np.abs(Minv - Minv.T).max() / max(np.abs(Minv).max(), 1e-30)
        assert asym <= 1e-10, f"M^-1 not symmetric on singular block (asym={asym:.2e})"

    def test_degenerate_nodal_block_inverse_sqrt_correct(self):
        """Risk/physics: ``R_a = G_a^{-1/2}`` must be CORRECT on degenerate / near-degenerate SPD nodal blocks too (repeated eigenvalues)."""
        dim = 3
        A = _elasticity_like_csr(nx=2, ny=2, nz=2, dim=3, seed=21).toarray()

        # Orthogonal frame to rotate the degenerate spectra off-axis (so the
        # block is genuinely full-3x3, not a trivial diagonal).
        Q, _ = np.linalg.qr(np.random.default_rng(99).standard_normal((dim, dim)))

        def spd_from_eigs(evs):
            return Q @ np.diag(evs) @ Q.T

        # node -> (block, rel-tolerance).  Exact-degenerate -> 1e-10 (basis-free,
        # machine precision); near-double -> conditioning floor ~eps/gap.
        cases = {
            0: (spd_from_eigs([2.5, 2.5, 2.5]), 1e-10),  # exact triple (c*I)
            1: (spd_from_eigs([3.0, 1.2, 1.2]), 1e-10),  # exact double
            2: (spd_from_eigs([2.0, 1.0, 1.0 + 1e-5]), 1e-10),  # gap 1e-5 (clean)
            3: (spd_from_eigs([2.0, 1.0, 1.0 + 1e-7]), 1e-8),  # near-double 1e-7
        }
        for a, (Ga, _tol) in cases.items():
            A[a * dim : a * dim + dim, a * dim : a * dim + dim] = Ga
        A = 0.5 * (A + A.T)
        Acsr = sp.csr_matrix(A)
        Acsr.sort_indices()
        n = A.shape[0]

        prec = _make_block_smoother(Acsr, degree=3)
        Rnp = prec.Rblk.to_numpy()

        for a, (Ga, tol) in cases.items():
            w, V = np.linalg.eigh(0.5 * (Ga + Ga.T))
            Rexp = V @ np.diag(w**-0.5) @ V.T
            rel = np.linalg.norm(Rnp[a] - Rexp) / np.linalg.norm(Rexp)
            assert rel <= tol, (
                f"degenerate node {a} (eigs {np.round(w, 9)}): "
                f"R_a != G_a^-1/2 (rel={rel:.3e} > {tol:.0e}); the eigenbasis "
                f"must be orthonormal across the repeated subspace"
            )
            R = Rnp[a]
            assert np.abs(R - R.T).max() <= 1e-10 * max(np.abs(R).max(), 1e-30), (
                f"degenerate node {a}: R_a not symmetric"
            )
            # R_a is a genuine inverse-sqrt: R_a @ G_a @ R_a == I.  Basis-free,
            # so it holds tightly even when the eigenvector directions are
            # ill-conditioned (near-double).
            ident = R @ Ga @ R
            assert np.allclose(ident, np.eye(dim), atol=1e-8), (
                f"degenerate node {a}: R_a G_a R_a != I (max dev "
                f"{np.abs(ident - np.eye(dim)).max():.3e})"
            )

        # The full M^{-1} is still finite + symmetric with degenerate blocks.
        Minv = _probe_minv_flat(prec, n)
        assert np.all(np.isfinite(Minv)), "M^-1 non-finite with degenerate blocks"
        asym = np.abs(Minv - Minv.T).max() / max(np.abs(Minv).max(), 1e-30)
        assert asym <= 1e-10, f"M^-1 not symmetric with degenerate blocks (asym={asym:.2e})"

    def test_coarse_level_point_jacobi_fallback(self):
        A = _elasticity_like_csr(nx=4, ny=4, nz=4, dim=3, seed=6)
        dim = 3
        levels = build_hierarchy(A, block_size=dim, max_coarse=24)
        bsr = BSR3Operator(levels[0].A_csr, block_size=dim)
        factory = block_chebyshev_smoother_factory(bsr, degree=3)

        # There must be at least one coarse (non-fine) level to exercise fallback.
        assert len(levels) >= 2, "need a coarse level to test the point-smoother fallback"

        # Fine level -> block smoother (vector layout).
        fine_diag = ti.field(ti.f64, shape=(levels[0].ndof,))
        fine_diag.from_numpy(np.ascontiguousarray(levels[0].A_csr.diagonal()))
        fine_sm = factory(levels[0], fine_diag, None)
        assert fine_sm.layout.kind == "vector", "fine level must use the block (vector) smoother"
        assert fine_sm._is_block is True

        # Coarse level (li=1) -> point Chebyshev-Jacobi (scalar layout), even if
        # its ndof happens to be a multiple of 3 (it is NOT the fine ndof).
        coarse = levels[1]
        coarse_diag = ti.field(ti.f64, shape=(coarse.ndof,))
        coarse_diag.from_numpy(np.ascontiguousarray(coarse.A_csr.diagonal()))
        coarse_sm = factory(coarse, coarse_diag, None)
        assert coarse_sm.layout.kind == "scalar", (
            "coarse level must fall back to the point (scalar) smoother"
        )
        assert coarse_sm._is_block is False
        assert coarse.ndof != levels[0].ndof, "the fallback selection key is ndof != fine_ndof"

    def test_scalar_path_unchanged_and_guard_lifted(self):
        # Scalar path still works (no regression).
        n = 60
        rng = np.random.default_rng(7)
        M = rng.standard_normal((n, n))
        As = sp.csr_matrix(0.5 * (M @ M.T + n * np.eye(n)))
        point = _make_point_smoother(As, degree=4)
        Minv = _probe_minv_flat(point, n)
        asym = np.abs(Minv - Minv.T).max() / max(np.abs(Minv).max(), 1e-30)
        assert asym <= 1e-10, f"scalar smoother M^-1 not symmetric (asym={asym:.2e})"

        # The guard is lifted: a vector layout constructs without raising.
        A = _elasticity_like_csr(nx=2, ny=2, nz=2, dim=3, seed=8)
        bsr = BSR3Operator(A, block_size=3)
        block_diag = bsr.extract_block_diagonal()
        layout = Layout(ndim=1, dims=(A.shape[0] // 3,), kind="vector", vec_dim=3)
        prec = ChebyshevJacobi(layout, bsr.matvec_flat, block_diag, degree=3)
        assert prec._is_block is True

        # An unsupported vector vec_dim (e.g. 2) still raises (not silently wrong).
        bad = Layout(ndim=1, dims=(4,), kind="vector", vec_dim=2)
        dummy = ti.Matrix.field(2, 2, ti.f64, shape=(4,))
        with pytest.raises(NotImplementedError, match="vec_dim"):
            ChebyshevJacobi(bad, lambda o, v: None, dummy, degree=3)


BLOCK_SIZES = [1, 2, 3, 4, 6]


def _compute_dtype():
    return resolve_reduce_dtype(ti.f32)


def _rtol():
    return 1e-12 if _compute_dtype() == ti.f64 else 2e-5


def _numpy_block_gershgorin(A, b):
    """Batched numpy O(nnz) bound (the former production path for B != 3; the test oracle)."""
    A = A.tocsr()
    As = ((A + A.T) * 0.5).tobsr(blocksize=(b, b))
    As.sort_indices()
    bindptr, bindices, bdata = As.indptr, As.indices, As.data
    nb = A.shape[0] // b
    brow = np.repeat(np.arange(nb), np.diff(bindptr))
    G = np.zeros((nb, b, b))
    on_diag = bindices == brow
    G[brow[on_diag]] = bdata[on_diag]
    tr = np.trace(G, axis1=1, axis2=2)
    eps = np.maximum(1e-10 * np.abs(tr) / b, 1e-30)
    w, V = np.linalg.eigh(G + eps[:, None, None] * np.eye(b))
    w = np.maximum(w, eps[:, None])
    R = np.einsum("aik,ak,ajk->aij", V, w**-0.5, V)
    M = np.einsum("kij,kjl,klm->kim", R[brow], bdata, R[bindices])
    rows = np.zeros((nb, b))
    np.add.at(rows, brow, np.abs(M).sum(axis=2))
    return float(rows.max())


def _dense_block_gershgorin(A, b):
    """Dense definition: max abs row sum of R sym(A) R."""
    D = A.toarray()
    n = D.shape[0]
    R = np.zeros((n, n))
    for a in range(n // b):
        sl = slice(a * b, a * b + b)
        G = 0.5 * (D[sl, sl] + D[sl, sl].T)
        eps = max(1e-10 * abs(np.trace(G)) / b, 1e-30)
        w, V = np.linalg.eigh(G + eps * np.eye(b))
        R[sl, sl] = V @ np.diag(np.maximum(w, eps) ** -0.5) @ V.T
    Bm = R @ D @ R
    return float(np.abs(0.5 * (Bm + Bm.T)).sum(axis=1).max())


def _block_sparse_spd(nn, b, seed, variant="plain"):
    """Random block-sparse SPD operator on ``nn`` nodes of ``b`` DOF (node-major x dim).

    ``variant``: ``"plain"``; ``"dirichlet"`` (an identity row/column, as tifem's CSR provider emits for a constrained
    DOF); ``"graded"`` (node scales over six decades, so the blocks are far from equilibrated); ``"unsymmetric"``
    (upper block triangle plus a diagonal shift: the transpose block of every stored off-diagonal block is absent).
    """
    rng = np.random.default_rng(seed)
    pattern = sp.random(nn, nn, density=0.12, random_state=int(rng.integers(1 << 30)), format="csr")
    pattern = ((pattern + pattern.T + sp.eye(nn)) != 0).astype(float)
    # nodal block pattern -> scalar pattern, random values; M M^T keeps it block-sparse and SPD
    M = sp.kron(pattern, np.ones((b, b)), format="csr")
    M.data = rng.standard_normal(M.nnz)
    A = (M @ M.T + 0.5 * sp.eye(nn * b)).tocsr()
    if variant == "dirichlet":
        A = A.tolil()
        A[b + 1 if b > 1 else 1, :] = 0.0
        A[:, b + 1 if b > 1 else 1] = 0.0
        A[b + 1 if b > 1 else 1, b + 1 if b > 1 else 1] = 1.0
        A = A.tocsr()
    elif variant == "graded":
        s = np.repeat(10.0 ** rng.uniform(-3, 3, nn), b)
        A = (sp.diags(s) @ A @ sp.diags(s)).tocsr()
    elif variant == "unsymmetric":
        A = (
            sp.triu(sp.kron(sp.triu(pattern), np.ones((b, b))).multiply(A)) + 3.0 * sp.eye(nn * b)
        ).tocsr()
    A.eliminate_zeros()
    A.sort_indices()
    return A


@pytest.mark.parametrize("b", BLOCK_SIZES)
@pytest.mark.parametrize("variant", ["plain", "dirichlet", "graded", "unsymmetric"])
def test_device_bound_matches_numpy_oracle_and_dense_definition(b, variant):
    A = _block_sparse_spd(24, b, seed=100 + b, variant=variant)
    dense = _dense_block_gershgorin(A, b)
    oracle = _numpy_block_gershgorin(A, b)
    assert oracle == pytest.approx(dense, rel=1e-12)
    got = _block_gershgorin_lambda_max(A, b)
    assert got == pytest.approx(oracle, rel=_rtol())
    assert got == pytest.approx(dense, rel=_rtol())


@pytest.mark.parametrize("b", BLOCK_SIZES)
@pytest.mark.parametrize("variant", ["plain", "unsymmetric"])
def test_device_bound_reads_bsr_fields_without_upload(b, variant):
    A = _block_sparse_spd(20, b, seed=200 + b, variant=variant)
    bsr = BSR3Operator(A, block_size=b, dtype=_compute_dtype())
    from_fields = _block_gershgorin_lambda_max(None, b, bsr=bsr)
    from_host = _block_gershgorin_lambda_max(A, b)
    assert from_fields == pytest.approx(from_host, rel=_rtol())
    assert from_fields == pytest.approx(_dense_block_gershgorin(A, b), rel=_rtol())


@pytest.mark.parametrize("b", BLOCK_SIZES)
def test_device_bound_brackets_lambda_max(b):
    A = _block_sparse_spd(16, b, seed=300 + b, variant="graded")
    D = A.toarray()
    G = np.zeros_like(D)
    for a in range(D.shape[0] // b):
        sl = slice(a * b, a * b + b)
        G[sl, sl] = D[sl, sl]
    lam = float(np.max(np.real(np.linalg.eigvals(np.linalg.solve(G, D)))))
    assert _block_gershgorin_lambda_max(A, b) >= lam * (1.0 - _rtol())


def test_empty_and_structurally_empty_operators():
    assert _block_gershgorin_lambda_max(sp.csr_matrix((0, 0)), 3) == 1.0
    assert _block_gershgorin_lambda_max(sp.csr_matrix((6, 6)), 3) == 0.0
    with pytest.raises(ValueError, match="multiple of block_size"):
        _block_gershgorin_lambda_max(sp.eye(7, format="csr"), 3)


def test_fine_level_factory_uses_the_device_bsr_bound():
    if _compute_dtype() != ti.f64:
        pytest.skip(
            "the block Chebyshev-Jacobi smoother's sym_eig3 inverse square root is f64-only"
        )
    from tisolvers.linear._csr import NpCSR
    from tisolvers.linear.smoothed_aggregation import AMGLevel

    A = _block_sparse_spd(20, 3, seed=7)
    level = AMGLevel(NpCSR((A.data, A.indices, A.indptr), shape=A.shape), None)
    bsr = BSR3Operator(level.A_csr, block_size=3)
    prec = block_chebyshev_smoother_factory(bsr)(level, None)
    assert prec.lambda_max_is_upper_bound
    assert prec.lambda_max == pytest.approx(_block_gershgorin_lambda_max(A, 3), rel=1e-14)
