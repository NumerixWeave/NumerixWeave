"""Surface-jump laminate with the same stiffness on both sides: bulk and interface in series.

When both constituents carry the same ``C``, kinematic compatibility leaves no strain jump
between them, so the bulk strain is uniform, ``eps_b = eps - a_gamma sym(s (x) n)``, the stress
is ``C : eps_b`` whatever the volume fractions, and the traction ``C : eps_b . n`` equals the
interface traction. Below the damage onset that is a linear system in the separation,

    (K + a_gamma A) s = (C : eps) . n,   A_ik = n_j C_ijkl n_l,

with ``K = diag(K_n, K_t, K_t)`` in the ``(n, t1, t2)`` frame (``s`` and ``t`` are returned in
the global frame). This is the configuration of two
touching plies of the same material and orientation, the like-ply delamination case.
"""

from __future__ import annotations

import numpy as np
import pytest

from ticonstit.CohesiveChen2021 import resolve_chen2021_params
from ticonstit.CompositeLocalCZM import interface_frame, solve_local_czm
from ticonstit.utils.elastic_tensor import isotropic_C4, lame_from_Ev

PARAMS = resolve_chen2021_params(
    {"t0n": 30.0e6, "t0t": 40.0e6, "GIc": 100.0, "GIIc": 150.0, "eta": 0.99}
)
A_GAMMA = 1.0e3  # 1/m: one plane across a 1 mm element


def _transversely_isotropic(R: np.ndarray) -> np.ndarray:
    """A carbon/epoxy-like ply stiffness (fibre along material 1), rotated by ``R``."""
    E1, E2, G12, G23, nu12 = 140.0e9, 10.0e9, 5.0e9, 3.5e9, 0.3
    nu23 = E2 / (2.0 * G23) - 1.0
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E2
    S[0, 1] = S[1, 0] = S[0, 2] = S[2, 0] = -nu12 / E1
    S[1, 2] = S[2, 1] = -nu23 / E2
    S[3, 3], S[4, 4], S[5, 5] = 1 / G23, 1 / G12, 1 / G12  # Voigt 23, 13, 12
    C6 = np.linalg.inv(S)
    pairs = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    C = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(pairs):
        for b, (k, m) in enumerate(pairs):
            for p, q in ((i, j), (j, i)):
                for r, s in ((k, m), (m, k)):
                    C[p, q, r, s] = C6[a, b]
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C)


def _rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


STIFFNESSES = {
    "isotropic": isotropic_C4(*lame_from_Ev(70.0e9, 0.3)),
    "rotated_ply": _transversely_isotropic(_rotation([1.0, 2.0, 0.5], 0.7)),
}


def _series_closed_form(C, eps, n_xyz):
    n, t1, t2 = interface_frame(n_xyz)
    Q = np.stack([n, t1, t2])  # rows: local axes
    A = np.einsum("j,ijkl,l->ik", n, C, n)
    K = np.diag([PARAMS.K_n, PARAMS.K_t, PARAMS.K_t])
    rhs = np.einsum("ijkl,kl,j->i", C, eps, n)
    s_glob = np.linalg.solve(Q.T @ K @ Q + A_GAMMA * A, rhs)
    jump = 0.5 * (np.outer(s_glob, n) + np.outer(n, s_glob))
    sigma = np.einsum("ijkl,kl->ij", C, eps - A_GAMMA * jump)
    return s_glob, sigma


@pytest.mark.parametrize("name", sorted(STIFFNESSES))
@pytest.mark.parametrize("f_plus", [0.2, 0.5, 0.75])
def test_below_onset_the_solve_is_the_series_closed_form(name, f_plus):
    C = STIFFNESSES[name]
    n = np.array([1.0, 0.4, -0.3])
    n /= np.linalg.norm(n)
    # Mixed opening + shear well below either strength (|t| ~ 0.3 t0).
    eps = 1.0e-4 * (np.outer(n, n) + 0.3 * (np.outer(n, [0, 1, 0]) + np.outer([0, 1, 0], n)))
    res = solve_local_czm(eps, C, C, f_plus, 1.0 - f_plus, A_GAMMA, n, 0.0, PARAMS)
    assert res.converged
    assert res.z == 0.0
    s_ref, sigma_ref = _series_closed_form(C, eps, n)
    scale = np.abs(sigma_ref).max()
    np.testing.assert_allclose(res.s, s_ref, rtol=0, atol=1.0e-10 * np.abs(s_ref).max())
    np.testing.assert_allclose(res.stress_bar, sigma_ref, rtol=0, atol=1.0e-10 * scale)
    # No strain jump between the two sides: the bulk strain is uniform.
    np.testing.assert_allclose(res.eps_yarn, res.eps_matrix, rtol=0, atol=1.0e-12 * 1.0e-4)


@pytest.mark.parametrize("name", sorted(STIFFNESSES))
def test_in_softening_the_bulk_stays_uniform_and_carries_the_interface_traction(name):
    """Past the peak the law is nonlinear; series still means one bulk strain and t = sigma . n."""
    C = STIFFNESSES[name]
    n = np.array([0.2, 1.0, 0.1])
    n /= np.linalg.norm(n)
    eps = 4.0e-3 * np.outer(n, n)
    results = [solve_local_czm(eps, C, C, f, 1.0 - f, A_GAMMA, n, 0.0, PARAMS) for f in (0.3, 0.6)]
    for res in results:
        assert res.converged
        assert 0.0 < res.z < 1.0, res.z  # in softening
        np.testing.assert_allclose(res.eps_yarn, res.eps_matrix, rtol=0, atol=1.0e-12 * 4.0e-3)
        jump = res.s  # global frame
        eps_b = eps - A_GAMMA * 0.5 * (np.outer(jump, n) + np.outer(n, jump))
        sigma = np.einsum("ijkl,kl->ij", C, eps_b)
        scale = np.abs(sigma).max()
        np.testing.assert_allclose(res.stress_bar, sigma, rtol=0, atol=1.0e-10 * scale)
        np.testing.assert_allclose(sigma @ n, res.t, rtol=0, atol=1.0e-10 * scale)
    # The volume fractions do not enter: same separation, damage and stress.
    a, b = results
    np.testing.assert_allclose(a.s, b.s, rtol=1.0e-10)
    assert a.z == pytest.approx(b.z, rel=1.0e-10)
    np.testing.assert_allclose(a.stress_bar, b.stress_bar, rtol=0, atol=1.0e-10 * scale)
