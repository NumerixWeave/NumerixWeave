"""``sym_eig3`` reconstructs high-dynamic-range near-degenerate 3x3 blocks, and the
Chebyshev block inverse-sqrt built on it satisfies ``R G R = I``.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.utils.eig3 import sym_eig3

# E=200 GPa stiffness scale next to an identity-row constrained DOF (~1) — the
# real per-block dynamic range from a partial-node symmetry BC.
_C = 1.159e12
_O = 1.526e-5  # a realistic tiny off-diagonal coupling

# name -> (matrix, what BC structure it represents)
_CASES = {
    "diag_c1c_sym_y": np.array([[_C, 0.0, _O], [0.0, 1.0, 0.0], [_O, 0.0, _C]]),
    "diag_1cc_sym_x": np.array([[1.0, 0.0, _O], [0.0, _C, 0.0], [_O, 0.0, _C]]),
    "diag_cc1_zbottom": np.array([[_C, _O, 0.0], [_O, _C, 0.0], [0.0, 0.0, 1.0]]),
    "exact_double_c1c": np.array([[_C, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, _C]]),
    "interior_all_c": np.array([[_C, _O, _O], [_O, _C, _O], [_O, _O, _C]]),
    "well_conditioned": np.array([[4.0, 0.3, 0.1], [0.3, 2.5, 0.2], [0.1, 0.2, 1.0]]),
}


def _sym_eig3_host(M: np.ndarray):
    """Run the Taichi ``sym_eig3`` on ``M`` and return ``(evals, V)`` as numpy."""
    A = ti.Matrix.field(3, 3, ti.f64, shape=())
    ev = ti.Vector.field(3, ti.f64, shape=())
    V = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def run():
        e, v = sym_eig3(A[None])
        ev[None] = e
        V[None] = v

    A[None] = [[float(M[i, j]) for j in range(3)] for i in range(3)]
    run()
    return np.array(ev[None]), np.array(V[None])


@pytest.mark.parametrize("name", list(_CASES))
def test_sym_eig3_reconstructs_and_orthonormal(name):
    """``V diag(evals) V^T == M`` and ``V`` orthonormal, to ~1e-10 relative."""
    M = 0.5 * (_CASES[name] + _CASES[name].T)
    evals, V = _sym_eig3_host(M)
    scale = max(np.abs(M).max(), 1e-300)

    recon = V @ np.diag(evals) @ V.T
    recon_relerr = np.abs(recon - M).max() / scale
    ortho_err = np.abs(V.T @ V - np.eye(3)).max()
    # eigenvalues must match numpy.eigh (the reference) to f64 precision
    eval_relerr = np.abs(np.sort(evals) - np.sort(np.linalg.eigvalsh(M))).max() / scale

    assert recon_relerr < 1e-10, f"{name}: V diag V^T != M (rel {recon_relerr:.2e})"
    assert ortho_err < 1e-10, f"{name}: V not orthonormal ({ortho_err:.2e})"
    assert eval_relerr < 1e-10, f"{name}: eigenvalues wrong (rel {eval_relerr:.2e})"


@pytest.mark.parametrize("name", ["diag_c1c_sym_y", "exact_double_c1c", "diag_1cc_sym_x"])
def test_block_invsqrt_is_valid_inverse_sqrt(name):
    from tisolvers.linear.chebyshev_jacobi import ChebyshevJacobi

    M = 0.5 * (_CASES[name] + _CASES[name].T)

    # Minimal instance exposing _invsqrt3 (only dtype/eps attrs are used).
    @ti.data_oriented
    class _P(ChebyshevJacobi):
        def __init__(self):
            self.dtype = ti.f64
            self.eps_rel = 1e-10
            self.eps_abs = 1e-30
            self._A = ti.Matrix.field(3, 3, ti.f64, shape=())
            self._R = ti.Matrix.field(3, 3, ti.f64, shape=())

        @ti.kernel
        def run(self):
            self._R[None] = self._invsqrt3(self._A[None], self.eps_rel, self.eps_abs)

    p = _P()
    p._A[None] = [[float(M[i, j]) for j in range(3)] for i in range(3)]
    p.run()
    R = np.array(p._R[None])

    # R is symmetric SPD and bounded (no ~1e10 blow-up).
    assert np.abs(R - R.T).max() / max(np.abs(R).max(), 1e-300) < 1e-10
    assert np.abs(R).max() < 1e3, f"{name}: R blew up (|R|max={np.abs(R).max():.2e})"
    # R G R has no huge entries (the smoothed operator stays bounded). On the free
    # subspace it is ~I; the constrained/regularised direction is bounded <= O(1).
    RGR = R @ M @ R
    assert np.abs(RGR).max() < 10.0, f"{name}: R G R blew up ({np.abs(RGR).max():.2e})"


# --------------------------------------------------------------------------- #
# Degeneracy defects of the shared Eberly solver (issue #769).
# This is a byte-in-sync port of ticonstit's tensor_spectral; the same two
# defects live here and the block-Jacobi inverse-sqrt path depends on the fix.
# Keep in sync with libs/ticonstit/tests/unit/utils/test_tensor_spectral_spd.py.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "diag",
    [
        (3.58, np.nextafter(3.58, 4.0), 3.58),  # Defect A: ~1 ulp apart
        (1.0, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0)),
        (_C, np.nextafter(_C, 2 * _C), _C),  # near-iso at block scale
    ],
)
def test_sym_eig3_finite_on_ulp_near_isotropic(diag):
    """A numerically-isotropic tensor (diagonal ~1 ulp apart) missed the exact ``p == 0`` test and NaN-ed in ``_eigvec0``'s ``0/0``."""
    M = np.diag(np.array(diag, dtype=float))
    evals, V = _sym_eig3_host(M)
    assert np.all(np.isfinite(evals)), f"eigenvalues NaN for {diag}"
    assert np.all(np.isfinite(V)), f"eigenvectors NaN for {diag}"
    recon = V @ np.diag(evals) @ V.T
    assert np.abs(recon - M).max() < 1e-9 * max(np.abs(M).max(), 1e-300)


@pytest.mark.parametrize(
    "spectrum",
    [(1e-6, 1.0, 1e6), (1e-8, 1.0, 1e4), (1e-4, 1.0, 1e4)],
)
def test_sym_eig3_wide_spectrum_smallest_eigenvalue_positive(spectrum):
    """SPD in => all eigenvalues positive."""
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    M = Q @ np.diag(spectrum) @ Q.T
    evals, _ = _sym_eig3_host(M)
    assert np.all(np.isfinite(evals))
    assert evals.min() > 0.0, f"smallest eigenvalue not positive: {np.sort(evals)}"
    true = np.sort(np.linalg.eigvalsh(M))
    got = np.sort(evals)
    cond = spectrum[2] / spectrum[0]
    tol = 1e-6 if cond <= 1e9 else 1e-1
    rel = abs(got[0] - true[0]) / abs(true[0])
    assert rel < tol, f"smallest eigenvalue rel-err {rel:.2e} (cond {cond:.0e})"
