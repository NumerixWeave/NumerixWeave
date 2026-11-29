"""Per-frequency acoustic tensor and Green symbol of ``ReferenceGreenPreconditioner``.

The reference is checked against an acoustic tensor built independently from the
fourth-order isotropic stiffness, ``K_km = C_klmn conj(xi_l) xi_n``. The FD scheme is
the discriminating case: its symbol components carry direction-dependent phases, so
``conj(xi_k) xi_m`` is complex and the shear term must be its transpose. Under Standard
and Rotated all components share one phase and that outer product is real symmetric.
"""

# No postponed annotations: Taichi kernel annotations must stay concrete.

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifft.Operators.GOps import GOps
from tifft.Sim_managers.wiring.reference_green import ReferenceGreenPreconditioner

# Odd and even axes of different lengths, so mixed modes and unpinned Nyquist bins exist.
_DIMS = (6, 5, 4)
_LAMBDA = 7.0
_MU = 3.0
_SCHEMES = (
    ("Standard", "component"),
    ("Rotated", "component"),
    ("Rotated", "native"),
    ("FD", "component"),
    ("FD", "native"),
)


def _isotropic_stiffness(lam: float, mu: float) -> np.ndarray:
    delta = np.eye(3)
    return lam * np.einsum("ij,kl->ijkl", delta, delta) + mu * (
        np.einsum("ik,jl->ijkl", delta, delta) + np.einsum("il,jk->ijkl", delta, delta)
    )


def _assembled(freq: str, nyquist: str):
    gops = GOps(_DIMS, 1, 1.0 / _DIMS[0], freq=freq, ndim=3, default_fp=ti.f64, nyquist=nyquist)
    xis = ti.Vector.field(4, ti.f64, shape=_DIMS)
    xis_imag = ti.Vector.field(4, ti.f64, shape=_DIMS)
    gops.fill_Xi(xis, xis_imag)
    sd = SimpleNamespace(Xis=xis, Xis_imag=xis_imag, xi_flag=False, default_fp=ti.f64)
    precond = ReferenceGreenPreconditioner(sd, reference=(_LAMBDA, _MU))
    precond.assemble()
    xi = xis.to_numpy()[..., :3] + 1j * xis_imag.to_numpy()[..., :3]
    inverse = precond.N_real.to_numpy() + 1j * precond.N_imag.to_numpy()
    return precond, xi, inverse


@pytest.mark.parametrize(("freq", "nyquist"), _SCHEMES)
def test_reference_acoustic_tensor_matches_the_isotropic_stiffness_contraction(freq, nyquist):
    _, xi, inverse = _assembled(freq, nyquist)
    stiffness = _isotropic_stiffness(_LAMBDA, _MU)
    expected = np.einsum("klmn,...l,...n->...km", stiffness, np.conjugate(xi), xi)

    live = np.einsum("...i,...i->...", np.conjugate(xi), xi).real > 0.0
    assert live.sum() > 0
    if freq == "FD":
        # The case under test: some live mode has a genuinely complex outer product.
        outer = np.einsum("...k,...m->...km", np.conjugate(xi[live]), xi[live])
        assert np.max(np.abs(outer.imag)) > 1.0

    # Compare K itself (inverse of the stored N), so the tolerance is relative to K.
    assembled = np.linalg.inv(inverse[live])
    scale = np.max(np.abs(expected[live]), axis=(-2, -1), keepdims=True)
    error = float(np.max(np.abs(assembled - expected[live]) / scale))
    assert error < 1.0e-10, f"{freq}/{nyquist}: acoustic tensor off by {error:.3e}"
    np.testing.assert_array_equal(inverse[~live], 0.0)


@pytest.mark.parametrize(("freq", "nyquist"), _SCHEMES)
def test_reference_green_symbol_inverts_the_homogeneous_operator(freq, nyquist):
    """``Gamma0(C : (u ⊗ xi)) = u ⊗ xi`` on every live mode: ``A Gamma0 A = A`` per mode."""
    precond, xi, _ = _assembled(freq, nyquist)
    stiffness = _isotropic_stiffness(_LAMBDA, _MU)
    rng = np.random.default_rng(3)
    u = rng.normal(size=(*_DIMS, 3)) + 1j * rng.normal(size=(*_DIMS, 3))
    gradient = np.einsum("...i,...j->...ij", u, xi)
    stress = np.einsum("ijkl,...kl->...ij", stiffness, gradient)

    real = np.ascontiguousarray(stress.real)
    imag = np.ascontiguousarray(stress.imag)
    precond._apply_gamma0(real, imag)
    result = real + 1j * imag

    live = np.einsum("...i,...i->...", np.conjugate(xi), xi).real > 0.0
    scale = float(np.max(np.abs(gradient[live])))
    error = float(np.max(np.abs(result[live] - gradient[live]))) / scale
    assert error < 1.0e-10, f"{freq}/{nyquist}: Gamma0 is not A^-1 on range(G): {error:.3e}"
