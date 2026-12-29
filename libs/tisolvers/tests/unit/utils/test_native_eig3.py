"""NW_Engine adapters of ``utils/eig3`` and their use in the block smoothers.

The adapters ``sym_eig3_nw`` and ``sym_invsqrt3_nw`` are compared in f64 with the reference
``sym_eig3`` (and the floored inverse square root the sites form from it) and with values
computed independently. Bounds, with ``eps`` the f64 machine epsilon and ``S`` the largest
absolute eigenvalue:

* eigenvalues: absolute error up to ``32 eps S``, residual ``||A V - V diag(w)||`` and
  reconstruction ``64 eps S``, orthonormality ``32 eps`` (the engine's documented bounds,
  which the reference's closed form shares outside its isotropy guard); ``8 eps S`` more
  for the rounding of the numpy check itself;
* eigenvectors only through sign-independent quantities: the projector of a root, or of a
  cluster of roots closer than ``1e-6 S``, separated by ``gap`` from the others is within
  ``128 eps S / gap + 64 eps`` (residual over gap, Davis-Kahan);
* the floored inverse square root ``f(A) = sum_k v_k v_k^T / sqrt(max(lam_k, floor))``:
  with ``lam_eff = max(lam_min, floor)``, ``kappa = S / lam_eff`` and
  ``fmax = lam_eff**-0.5``, an eigenvalue error moves ``f`` by ``16 kappa eps fmax``, the
  backward error of the decomposition by ``3 * 32 kappa eps fmax`` (``|f'| <= fmax /
  (2 lam_eff)``, Daleckii-Krein), the rounding of the sum by a few ``eps fmax``: one path is
  within ``(128 kappa + 128) eps fmax`` of the exact value;
* two paths, or one path against a numpy decomposition (also backward stable): twice that.

Near isotropy (scaled deviator below the reference's 1e-12 guard) the reference returns the
mean of the diagonal on purpose; the engine resolves the deviator, so there the engine path
is checked against the series of the exact values and the reference only against its own
guard. Nothing is compared bitwise except the default path against the forced reference,
which compile the same code.

The suite's backend (``TI_ARCH``, or ``TI_BACKEND=cuda`` for the module-scoped solves) is
used; the adapters need f64. The V-cycle solves compile a whole hierarchy, so they run once
per path in a module-scoped fixture; the offline cache stays as configured (its key is taken
from the compiled IR, so the two paths never share an entry).
"""

import gc
import os

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tisolvers import _nw_engine
from tisolvers.linear import CGPCGSolver, LayoutSpec
from tisolvers.linear._csr import as_npcsr
from tisolvers.linear.chebyshev_jacobi import ChebyshevJacobi
from tisolvers.linear.multigrid_vcycle import (
    _block_gershgorin_lambda_max,
    build_vcycle_preconditioner,
)
from tisolvers.linear.smoothed_aggregation import AMGLevel
from tisolvers.utils import eig3

_EPS = float(np.finfo(np.float64).eps)
_CLUSTER_RTOL = 1e-6
# Regularisation of the block smoothers (ChebyshevJacobi and block-Gershgorin defaults).
_EPS_REL = 1e-10
_EPS_ABS = 1e-30
# Stiffness scale next to an identity row of a constrained component (partial symmetry BC).
_C = 1.159e12
_O = 1.526e-5


def _require_f64_backend():
    if _nw_engine.current_arch_name() not in ("x64", "arm64", "cuda"):
        pytest.skip("the 3x3 eigen paths of the block smoothers are f64-only")


def _native_available() -> bool:
    nw = _nw_engine.engine()
    if nw is None or nw.CAPABILITIES_VERSION < eig3.EIG3_MIN_CAPABILITIES_VERSION:
        return False
    arch = _nw_engine.current_arch_name()
    return all(
        _nw_engine.supports(operation, dtype="f64", arch=arch) for operation in eig3.EIG3_OPERATIONS
    )


def _require_native():
    _require_f64_backend()
    if not _native_available():
        pytest.skip("this Taichi has no ti.nw.spectral sym_eig3 / sym_invsqrt for f64 here")


def _with_path(path, build):
    """``build()`` with every adapted operation forced to ``path`` while it compiles."""
    previous = _nw_engine.set_path_override(path)
    try:
        return build()
    finally:
        _nw_engine.set_path_override(previous)


# --------------------------------------------------------------------------
# Kernels (a new kernel per call: the path is fixed when a kernel is compiled)


def _run_eig(func, A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    vals = ti.Vector.field(3, ti.f64, shape=n)
    vecs = ti.Matrix.field(3, 3, ti.f64, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            w, V = func(Af[i])
            vals[i] = w
            vecs[i] = V

    run()
    return vals.to_numpy(), vecs.to_numpy()


@ti.func
def _reference_invsqrt(A, floor):
    """The floored inverse square root as the sites form it from the reference ``sym_eig3``."""
    evals, V = eig3.sym_eig3(A)
    R = ti.Matrix.zero(ti.f64, 3, 3)
    for ii in ti.static(range(3)):
        for jj in ti.static(range(3)):
            s = ti.cast(0.0, ti.f64)
            for k in ti.static(range(3)):
                s += V[ii, k] * (1.0 / ti.sqrt(ti.max(evals[k], floor))) * V[jj, k]
            R[ii, jj] = s
    return R


def _run_invsqrt(func, A, floors):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, ti.f64, shape=n)
    fl = ti.field(ti.f64, shape=n)
    out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    Af.from_numpy(A)
    fl.from_numpy(np.ascontiguousarray(floors, dtype=np.float64))

    @ti.kernel
    def run():
        for i in Af:
            out[i] = func(Af[i], fl[i])

    run()
    return out.to_numpy()


# --------------------------------------------------------------------------
# Inputs and independent values


def _rotation(rng):
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    return q * np.sign(np.diag(r))


def _from_spectrum(Q, lam):
    A = Q @ np.diag(lam) @ Q.T
    return 0.5 * (A + A.T)


# Nodal blocks these solvers decompose: well separated SPD, exactly and nearly repeated
# roots, graded spectra, a rank-deficient block (the floor takes over), and axis-aligned
# stiffness blocks next to the identity row of a constrained component.
_SPECTRA = (
    (0.5, 1.3, 2.7),
    (0.8, 1.7, 1.7),
    (1.5, 1.5 * (1.0 + 1e-9), 3.0),
    (1e-6, 1.0, 1e6),
    (1e-4, 1.0, 1e4),
    (0.0, 1.0, 2.0),
)
_BC_BLOCKS = (
    np.array([[_C, 0.0, _O], [0.0, 1.0, 0.0], [_O, 0.0, _C]]),
    np.array([[1.0, 0.0, _O], [0.0, _C, 0.0], [_O, 0.0, _C]]),
    np.array([[_C, _O, 0.0], [_O, _C, 0.0], [0.0, 0.0, 1.0]]),
    np.array([[_C, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, _C]]),
)


def _blocks(seed):
    rng = np.random.default_rng(seed)
    spd = [_from_spectrum(_rotation(rng), np.asarray(lam, dtype=float)) for lam in _SPECTRA]
    return np.array(spd + [0.5 * (B + B.T) for B in _BC_BLOCKS])


def _site_floor(G):
    """``eps_a`` of the block smoothers for the block ``G``."""
    return max(_EPS_REL * abs(G[0, 0] + G[1, 1] + G[2, 2]) / 3.0, _EPS_ABS)


def _numpy_invsqrt(G, floor):
    w, V = np.linalg.eigh(G)
    lam = np.maximum(w, floor)
    return V @ np.diag(lam**-0.5) @ V.T, lam


def _invsqrt_bound(lam):
    """One path against the exact floored inverse square root (``lam`` floored roots)."""
    lam_eff = lam.min()
    kappa = np.abs(lam).max() / lam_eff
    return (128.0 * kappa + 128.0) * _EPS * lam_eff**-0.5


def _clusters(w, S):
    """Index groups of ascending roots ``w`` whose neighbours are within ``1e-6 S``."""
    groups = [[0]]
    for k in range(1, 3):
        if w[k] - w[k - 1] <= _CLUSTER_RTOL * S:
            groups[-1].append(k)
        else:
            groups.append([k])
    return groups


def _projector(V, idx):
    return V[:, idx] @ V[:, idx].T


def _check_decomposition(A, w, V, w_exact, V_exact, label):
    """Eigenvalues, residual, orthonormality and cluster projectors of one path."""
    S = np.abs(w_exact).max()
    assert np.abs(w - w_exact).max() <= 40.0 * _EPS * S, label
    assert np.abs(A @ V - V * w).max() <= 72.0 * _EPS * S, label
    assert np.abs(V.T @ V - np.eye(3)).max() <= 36.0 * _EPS, label
    groups = _clusters(w_exact, S)
    for idx in groups:
        others = [k for k in range(3) if k not in idx]
        if not others:
            continue
        gap = min(abs(w_exact[i] - w_exact[j]) for i in idx for j in others)
        bound = 2.0 * (128.0 * _EPS * S / gap + 64.0 * _EPS)
        assert np.abs(_projector(V, idx) - _projector(V_exact, idx)).max() <= bound, label


# --------------------------------------------------------------------------
# Adapter parity


def test_sym_eig3_native_matches_reference_and_numpy():
    _require_native()
    A = _blocks(20261208)
    w_nat, V_nat = _run_eig(eig3.sym_eig3_nw, A)
    w_ref, V_ref = _run_eig(eig3.sym_eig3, A)
    for n in range(A.shape[0]):
        w_exact, V_exact = np.linalg.eigh(A[n])
        _check_decomposition(A[n], w_nat[n], V_nat[n], w_exact, V_exact, ("native", n))
        _check_decomposition(A[n], w_ref[n], V_ref[n], w_exact, V_exact, ("reference", n))
        S = np.abs(w_exact).max()
        assert np.abs(w_nat[n] - w_ref[n]).max() <= 80.0 * _EPS * S, n
        # Reconstruction: independent of signs and of the basis inside a cluster.
        recon_nat = V_nat[n] @ np.diag(w_nat[n]) @ V_nat[n].T
        recon_ref = V_ref[n] @ np.diag(w_ref[n]) @ V_ref[n].T
        assert np.abs(recon_nat - recon_ref).max() <= 2.0 * 72.0 * _EPS * S, n


def test_sym_invsqrt_native_matches_reference_and_numpy():
    _require_native()
    A = _blocks(20261209)
    floors = np.array([_site_floor(G) for G in A])
    nat = _run_invsqrt(eig3.sym_invsqrt3_nw, A, floors)
    ref = _run_invsqrt(_reference_invsqrt, A, floors)
    for n in range(A.shape[0]):
        exact, lam = _numpy_invsqrt(A[n], floors[n])
        bound = 2.0 * _invsqrt_bound(lam)
        assert np.abs(nat[n] - exact).max() <= bound, n
        assert np.abs(ref[n] - exact).max() <= bound, n
        assert np.abs(nat[n] - ref[n]).max() <= bound, n


# --------------------------------------------------------------------------
# Near isotropy: engine path against the exact values


def _near_isotropic(seed, scale, rel):
    """``scale I`` and ``scale (I + rel D)`` (``max |D| = 1``), and ``X = (A - m I) / m``.

    The diagonal differences ``A_ii - m`` are exact (Sterbenz), so ``X`` is exact up to one
    rounding of entries of size ``rel``.
    """
    rng = np.random.default_rng(seed)
    D = rng.standard_normal((3, 3))
    D = 0.5 * (D + D.T)
    D /= np.abs(D).max()
    perturbed = scale * np.eye(3) + (rel * scale) * D
    A = np.array([scale * np.eye(3), 0.5 * (perturbed + perturbed.T)])
    X = (A - scale * np.eye(3)) / scale
    return A, X


def _series_invsqrt(m, X):
    """``(m (I + X))^-1/2``; the next term is of order ``|X|^3``, below 1e-36 here."""
    return m**-0.5 * (np.eye(3) - 0.5 * X + 0.375 * (X @ X))


def test_native_is_exact_near_isotropy():
    """The reference's guard drops a scaled deviator up to 1e-12 of the scale (eigenvalue
    error up to ``2e-12 S``); the engine resolves it, so it is checked against the exact
    eigenvalues ``m (1 + eig(X))`` and the series of the inverse square root."""
    _require_native()
    m = 3.7
    A, X = _near_isotropic(20261210, m, 4e-13)
    w_nat, V_nat = _run_eig(eig3.sym_eig3_nw, A)
    w_ref, _V_ref = _run_eig(eig3.sym_eig3, A)
    floors = np.full(A.shape[0], 1e-300)
    R_nat = _run_invsqrt(eig3.sym_invsqrt3_nw, A, floors)
    for n in range(A.shape[0]):
        x = np.linalg.eigvalsh(X[n])  # absolute error ~ eps |X|, far below eps
        w_exact = m + m * x
        S = np.abs(w_exact).max()
        assert np.abs(w_nat[n] - w_exact).max() <= 40.0 * _EPS * S, n
        assert np.abs(A[n] @ V_nat[n] - V_nat[n] * w_nat[n]).max() <= 72.0 * _EPS * S, n
        assert np.abs(V_nat[n].T @ V_nat[n] - np.eye(3)).max() <= 36.0 * _EPS, n
        assert np.abs(w_ref[n] - w_exact).max() <= 2e-12 * S + 40.0 * _EPS * S, n
        exact_R = _series_invsqrt(m, X[n])
        assert np.abs(R_nat[n] - exact_R).max() <= _invsqrt_bound(w_exact), n


def test_native_nonfinite_input_gives_nan(taichi_suite_init):
    """The engine reports an infinite entry by status; the adapters return NaN there, as
    the reference's arithmetic does (``inf * 0`` in its scaling). Strict math: fast math may
    assume finite values."""
    taichi_suite_init(fast_math=False)
    _require_native()
    A = np.array([np.eye(3), np.eye(3)])
    A[1, 0, 1] = A[1, 1, 0] = np.inf
    w_nat, V_nat = _run_eig(eig3.sym_eig3_nw, A)
    w_ref, _V_ref = _run_eig(eig3.sym_eig3, A)
    R_nat = _run_invsqrt(eig3.sym_invsqrt3_nw, A, np.full(2, 1e-30))
    assert np.isnan(w_nat[1]).all() and np.isnan(V_nat[1]).all()
    assert np.isnan(R_nat[1]).all()
    assert not np.isfinite(w_ref[1]).all()
    assert np.isfinite(w_nat[0]).all() and np.isfinite(R_nat[0]).all()


# --------------------------------------------------------------------------
# Site: ChebyshevJacobi block scaling R_a = G_a^-1/2


def _no_operator(out, v):
    raise AssertionError("the block scaling does not apply the operator")


def _chebyshev_R(blocks, selection, path, keep):
    """``Rblk`` of a block ChebyshevJacobi built (and so compiled) on ``path``.

    The smoother is appended to ``keep``: its kernels are compiled per instance, and an
    instance freed before the next one is built could hand its id, and with it a kernel
    compiled on the other path, to that one.
    """
    nn = blocks.shape[0]
    G = ti.Matrix.field(3, 3, ti.f64, shape=nn)
    G.from_numpy(np.ascontiguousarray(blocks))
    sel = None
    if selection is not None:
        sel = ti.field(ti.f64, shape=3 * nn)
        sel.from_numpy(np.ascontiguousarray(selection, dtype=np.float64))
    layout = LayoutSpec(ndim=1, dims=(nn,), kind="vector", vec_dim=3)

    def build():
        return ChebyshevJacobi(layout, _no_operator, G, selection=sel, dtype=ti.f64)

    prec = _with_path(path, build)
    keep.append(prec)
    return prec.Rblk.to_numpy()


def _masked(G, s):
    """``P G P + (I - P)`` with ``P = diag(s)``, as the masked scaling forms it."""
    P = np.diag(s)
    return P @ G @ P + np.diag(1.0 - s)


# Free-component masks per node: all free, one or two components held, all held.
_MASKS = ((1, 1, 1), (1, 0, 1), (0, 1, 1), (1, 0, 0), (0, 0, 0))


@pytest.mark.parametrize("masked", [False, True], ids=["plain", "masked"])
def test_chebyshev_block_scaling_native_matches_reference(masked):
    _require_native()
    blocks = _blocks(20261211)
    selection = None
    effective = blocks
    if masked:
        s = np.array([_MASKS[a % len(_MASKS)] for a in range(blocks.shape[0])], dtype=float)
        selection = s.reshape(-1)
        effective = np.array([_masked(G, sa) for G, sa in zip(blocks, s)])
    keep = []
    nat = _chebyshev_R(blocks, selection, _nw_engine.NATIVE, keep)
    ref = _chebyshev_R(blocks, selection, _nw_engine.REFERENCE, keep)
    for a, G in enumerate(effective):
        eps_a = _site_floor(G)
        exact, lam = _numpy_invsqrt(G + eps_a * np.eye(3), eps_a)
        bound = 2.0 * _invsqrt_bound(lam)
        assert np.abs(nat[a] - exact).max() <= bound, a
        assert np.abs(ref[a] - exact).max() <= bound, a
        assert np.abs(nat[a] - ref[a]).max() <= bound, a


def test_chebyshev_block_scaling_native_is_exact_near_isotropy():
    _require_native()
    m = 2.5e5
    A, _X = _near_isotropic(20261212, m, 4e-13)
    nat = _chebyshev_R(A, None, _nw_engine.NATIVE, [])
    for a, G in enumerate(A):
        eps_a = _site_floor(G)
        # The scaling adds eps_a to the diagonal: (G + eps_a I) = m2 (I + X2), X2 exact as above.
        Gr = G + eps_a * np.eye(3)
        m2 = m + eps_a
        X2 = (Gr - m2 * np.eye(3)) / m2
        exact = _series_invsqrt(m2, X2)
        lam = m2 + m2 * np.linalg.eigvalsh(X2)
        assert np.abs(nat[a] - exact).max() <= _invsqrt_bound(lam), a


def test_chebyshev_block_scaling_nonfinite_block_is_nan_on_both_paths(taichi_suite_init):
    """A non-finite block gives a non-finite R on the reference (its arithmetic) and an
    all-NaN R on the native path (non-zero status); the other blocks stay finite. Strict
    math: fast math may assume finite values."""
    taichi_suite_init(fast_math=False)
    _require_native()
    blocks = _blocks(20261213)[:3].copy()
    blocks[1, 0, 1] = blocks[1, 1, 0] = np.inf
    keep = []
    nat = _chebyshev_R(blocks, None, _nw_engine.NATIVE, keep)
    ref = _chebyshev_R(blocks, None, _nw_engine.REFERENCE, keep)
    assert np.isnan(nat[1]).all()
    assert not np.isfinite(ref[1]).all()
    for a in (0, 2):
        assert np.isfinite(nat[a]).all() and np.isfinite(ref[a]).all()


@pytest.mark.bit_identity
def test_chebyshev_block_scaling_default_path_is_the_selected_path_bitwise():
    """Without an override the scaling compiles the path the selection picks here. Exact:
    one path against itself on one machine, strict math."""
    _require_f64_backend()
    blocks = _blocks(20261214)
    keep = []
    default = _chebyshev_R(blocks, None, None, keep)
    path = _nw_engine.REFERENCE
    if eig3.eig3_selected_path(ti.f64) == _nw_engine.NATIVE:
        path = _nw_engine.NATIVE
    chosen = _chebyshev_R(blocks, None, path, keep)
    np.testing.assert_array_equal(default, chosen)


# --------------------------------------------------------------------------
# Site: block-Gershgorin bound of the V-cycle's fine block smoother


def _block_sparse_spd(nn, seed, variant):
    """Block-sparse SPD operator on ``nn`` nodes of 3 DOF; ``"dirichlet"`` adds an identity
    row/column for one component, ``"graded"`` node scales over six decades."""
    rng = np.random.default_rng(seed)
    pattern = sp.random(nn, nn, density=0.12, random_state=int(rng.integers(1 << 30)))
    pattern = ((pattern + pattern.T + sp.eye(nn)) != 0).astype(float)
    M = sp.kron(pattern, np.ones((3, 3)), format="csr")
    M.data = rng.standard_normal(M.nnz)
    A = (M @ M.T + 0.5 * sp.eye(nn * 3)).tocsr()
    if variant == "dirichlet":
        A = A.tolil()
        A[4, :] = 0.0
        A[:, 4] = 0.0
        A[4, 4] = 1.0
        A = A.tocsr()
    elif variant == "graded":
        s = np.repeat(10.0 ** rng.uniform(-3, 3, nn), 3)
        A = (sp.diags(s) @ A @ sp.diags(s)).tocsr()
    A.eliminate_zeros()
    A.sort_indices()
    return A


def _gershgorin_oracle_and_tolerance(A):
    """Numpy bound ``max_i sum_j |(R S R)_ij|`` and the tolerance of one path against it.

    With ``e_a = _invsqrt_bound`` the max-entry error of ``R_a`` (spectral norm at most
    ``3 e_a``) and ``f_a = ||R_a||_2``, a row of ``|R_a S_ab R_b|`` (three entries, at most
    ``sqrt(3)`` times the spectral norm) moves by at most
    ``3 sqrt(3) (e_a f_b + f_a e_b) ||S_ab||_2``; the row sums add ``64 eps`` of the bound.
    """
    D = A.toarray()
    S = 0.5 * (D + D.T)
    nb = D.shape[0] // 3
    R = np.zeros_like(D)
    err = np.zeros(nb)
    norm = np.zeros(nb)
    for a in range(nb):
        sl = slice(3 * a, 3 * a + 3)
        G = S[sl, sl]
        eps_a = _site_floor(G)
        R[sl, sl], lam = _numpy_invsqrt(G + eps_a * np.eye(3), eps_a)
        err[a] = _invsqrt_bound(lam)
        norm[a] = lam.min() ** -0.5
    value = float(np.abs(R @ S @ R).sum(axis=1).max())
    row_err = np.zeros(nb)
    for a in range(nb):
        for b in range(nb):
            Sab = S[3 * a : 3 * a + 3, 3 * b : 3 * b + 3]
            if np.any(Sab):
                coupling = np.linalg.norm(Sab, 2)
                row_err[a] += (err[a] * norm[b] + norm[a] * err[b]) * coupling
    return value, 3.0 * np.sqrt(3.0) * row_err.max() + 64.0 * _EPS * value


@pytest.mark.parametrize("variant", ["plain", "dirichlet", "graded"])
def test_block_gershgorin_native_matches_reference(variant):
    _require_native()
    A = _block_sparse_spd(24, 400 + len(variant), variant)
    oracle, tol = _gershgorin_oracle_and_tolerance(A)
    ref = _with_path(_nw_engine.REFERENCE, lambda: _block_gershgorin_lambda_max(A, 3))
    nat = _with_path(_nw_engine.NATIVE, lambda: _block_gershgorin_lambda_max(A, 3))
    # Each path and the numpy oracle are within tol of the exact bound.
    assert abs(ref - oracle) <= 2.0 * tol
    assert abs(nat - oracle) <= 2.0 * tol
    assert abs(nat - ref) <= 2.0 * tol


# --------------------------------------------------------------------------
# Solver level: PCG with the block-smoothed V-cycle, both paths


def _hex8_ke(nu=0.3):
    """Unit-cube HEX8 isotropic-elasticity stiffness (E = 1, 2x2x2 Gauss)."""
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1.0 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = mu * np.eye(3)
    xi = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)  # fmt: skip
    Ke = np.zeros((24, 24))
    for gp in xi / np.sqrt(3.0):
        dN = (
            0.25
            * xi
            * np.prod(1 + xi[:, None, :] * gp[None, None, :] * (1 - np.eye(3))[None], axis=2)
        )
        Bm = np.zeros((6, 24))
        for a, (dx, dy, dz) in enumerate(dN):
            Bm[[0, 3, 5], 3 * a] = dx, dy, dz
            Bm[[1, 3, 4], 3 * a + 1] = dy, dx, dz
            Bm[[2, 4, 5], 3 * a + 2] = dz, dy, dx
        Ke += Bm.T @ D @ Bm / 8.0
    return Ke


def _elastic_problem(ne=3, seed=5):
    """HEX8 block, clamped at z = 0, symmetry planes x = 0 (u_x held) and y = 0 (u_y held).

    Held DOFs get a zeroed row and column with a unit diagonal, as tifem's CSR provider
    emits them; on the symmetry planes this puts an identity row inside a nodal stiffness
    block, the near-double-root case of the block smoothers.
    """
    nn = ne + 1
    I, J, K = np.meshgrid(np.arange(ne), np.arange(ne), np.arange(ne), indexing="ij")
    base = ((I * nn + J) * nn + K).ravel()
    off = np.array([0, nn * nn, nn * nn + nn, nn, 1, nn * nn + 1, nn * nn + nn + 1, nn + 1])
    conn = base[:, None] + off[None, :]
    X = np.stack(np.meshgrid(*(np.arange(nn),) * 3, indexing="ij"), -1).reshape(-1, 3)
    X = X.astype(np.float64)
    held = np.zeros((X.shape[0], 3), dtype=bool)
    held[X[:, 2] == 0, :] = True
    held[X[:, 0] == 0, 0] = True
    held[X[:, 1] == 0, 1] = True
    held = held.ravel()

    scale = np.random.default_rng(seed).uniform(0.5, 1.5, len(conn))
    Ke = _hex8_ke()
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), 24)
    vals = (scale[:, None, None] * Ke).ravel()
    rows, cols = np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel()
    A = sp.csr_matrix((vals, (rows, cols)), shape=(3 * X.shape[0], 3 * X.shape[0]))
    A.sum_duplicates()
    A.sort_indices()
    r = np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
    kill = held[r] | held[A.indices]
    A.data[kill] = 0.0
    A.data[kill & (r == A.indices)] = 1.0
    return A, X


_RTOL = 1e-8


def _vcycle_solve(A, X, path, keep):
    """PCG with the block-smoothed V-cycle built (and so compiled) on ``path``.

    The V-cycle is appended to ``keep`` (see :func:`_chebyshev_R`).
    """
    n = A.shape[0]
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    prec = _with_path(
        path,
        lambda: build_vcycle_preconditioner(
            A, block_size=3, coords=X, use_block_smoother=True, layout=layout
        ),
    )
    keep.append(prec)
    solver = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b = solver.build_field("b")
    x = solver.build_field("x")
    solver.place_fields(b, x)
    solver.finalize()
    op = AMGLevel(as_npcsr(A), None)
    solver.set_operator(op.matvec)
    x_star = np.random.default_rng(11).standard_normal(n)
    b_host = A @ x_star
    b.from_numpy(b_host)
    x.from_numpy(np.zeros(n))
    info, iterations, residual = solver.solve(b, x, rtol=_RTOL, atol=0.0, maxiter=500, precond=prec)
    result = {
        "info": int(info),
        "iterations": int(iterations),
        "residual": float(residual),
        "x": x.to_numpy(),
        "x_star": x_star,
        "b": b_host,
        "beta": float(prec.smoothers[0].lambda_max),
    }
    return result


def _module_backend():
    name = os.environ.get("TI_BACKEND") or os.environ.get("TI_ARCH", "cpu")
    return ti.cuda if name.lower() == "cuda" else ti.cpu


@pytest.fixture(scope="module")
def vcycle_solves():
    """Both paths solved once for the module; numpy results only, so the per-test Taichi
    reset of the suite does not touch them. ``native`` is None without the engine."""
    gc.collect()
    ti.reset()
    ti.init(arch=_module_backend(), default_fp=ti.f64, log_level=ti.WARN)
    keep = []
    try:
        A, X = _elastic_problem()
        reference = _vcycle_solve(A, X, _nw_engine.REFERENCE, keep)
        native = None
        if _native_available():
            native = _vcycle_solve(A, X, _nw_engine.NATIVE, keep)
    finally:
        for prec in keep:
            prec.release()
        keep.clear()
        gc.collect()
        ti.reset()
    return A, reference, native


def _check_converged(A, result, lam_min):
    """Converged to the solver's own threshold ``rtol ||b||`` (x0 = 0, so ``r0 = b``).

    The solver stops on its recurrence residual and returns the recomputed one; they differ
    by rounding of order ``eps kappa(A) ||b||``, kept below ``rtol ||b||`` here, so the true
    residual is within ``2 rtol ||b||`` and the error within ``||A^-1||`` times that.
    """
    bnorm = np.linalg.norm(result["b"])
    assert result["info"] == 0
    assert result["residual"] <= 2.0 * _RTOL * bnorm
    assert np.linalg.norm(result["b"] - A @ result["x"]) <= 2.0 * _RTOL * bnorm
    err = np.linalg.norm(result["x"] - result["x_star"])
    assert err <= 2.0 * _RTOL * bnorm / lam_min


@pytest.mark.slow
def test_vcycle_pcg_reference_converges(vcycle_solves):
    A, reference, _native = vcycle_solves
    lam = np.linalg.eigvalsh(A.toarray())
    assert lam.min() > 0.0
    assert _EPS * lam.max() / lam.min() <= 0.1 * _RTOL
    _check_converged(A, reference, lam.min())


@pytest.mark.slow
def test_vcycle_pcg_native_matches_reference(vcycle_solves):
    """Same convergence, solutions within the solver tolerance, iteration counts within one
    (the smoother scalings differ by rounding, so a count may move by one), and the fine
    block smoother's Gershgorin beta within its stated tolerance."""
    A, reference, native = vcycle_solves
    if native is None:
        pytest.skip("this Taichi has no ti.nw.spectral sym_eig3 / sym_invsqrt for f64 here")
    lam_min = float(np.linalg.eigvalsh(A.toarray()).min())
    _check_converged(A, native, lam_min)
    assert abs(native["iterations"] - reference["iterations"]) <= 1
    bnorm = np.linalg.norm(reference["b"])
    assert np.linalg.norm(native["x"] - reference["x"]) <= 4.0 * _RTOL * bnorm / lam_min
    _oracle, tol = _gershgorin_oracle_and_tolerance(A)
    assert abs(native["beta"] - reference["beta"]) <= 2.0 * tol


# --------------------------------------------------------------------------
# Path selection


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_default_selection_per_dtype_and_arch(monkeypatch, arch, dtype):
    """On an engine that provides both operations the default is native in f64 on x64, arm64
    and CUDA and the reference elsewhere; the reference override and upstream Taichi always
    give the reference."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(
        _nw_engine, "engine", lambda: _FakeEngine(eig3.EIG3_MIN_CAPABILITIES_VERSION)
    )
    previous = _nw_engine.set_path_override(None)
    try:
        native = dtype == ti.f64 and arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert eig3.eig3_selected_path(dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert eig3.eig3_selected_path(dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert eig3.eig3_selected_path(dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


class _FakeEngine:
    """An engine that claims every operation, with a chosen capabilities version."""

    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


@pytest.mark.parametrize("version", [17, 18])
def test_native_needs_capabilities_version_18(monkeypatch, version):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(version))
    arch = _nw_engine.current_arch_name()
    monkeypatch.setattr(
        eig3, "EIG3_QUALIFIED", frozenset((op, "f64", arch) for op in eig3.EIG3_OPERATIONS)
    )
    previous = _nw_engine.set_path_override(None)
    try:
        expected = _nw_engine.NATIVE if version >= 18 else _nw_engine.REFERENCE
        assert eig3.eig3_selected_path(ti.f64) == expected
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        if version >= 18:
            assert eig3.eig3_selected_path(ti.f64) == _nw_engine.NATIVE
        else:
            with pytest.raises(RuntimeError, match="capabilities version"):
                eig3.eig3_selected_path(ti.f64)
    finally:
        _nw_engine.set_path_override(previous)
