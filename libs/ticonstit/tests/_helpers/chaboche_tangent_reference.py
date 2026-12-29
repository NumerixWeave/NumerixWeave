"""Independent consistent tangent of the Chaboche backward-Euler step, in 3x3 tensors.

It differentiates the full, unreduced system of ``chaboche_reference`` (unknowns ``eta``,
``X_1..X_n`` as 3x3 tensors and ``dp``) by the implicit function theorem. Every partial
derivative is a complex-step derivative of the residual written out in tensors, so no
hand-derived formula (scalar reduction, ``Y``, ``N (x) N``, Voigt metric) enters. The
solution itself comes from ``chaboche_reference.point_update`` and is polished by Newton
on the same residual.

Units inside: MPa, as in ``chaboche_reference``.
"""

import numpy as np

from . import chaboche_reference as ref

_MPA = 1.0e6
_I = np.eye(3)
_H = 1.0e-30  # complex step; exact to round-off for these smooth functions


def _dev(t):
    return t - np.trace(t) / 3.0 * _I


def _sym_unit(k):
    """Strain tensor of a unit change of Voigt component ``k`` (tensorial shear: both
    off-diagonal entries move)."""
    i, j = ref._VOIGT[k]
    e = np.zeros((3, 3))
    e[i, j] = e[j, i] = 1.0
    return e


class _Step:
    def __init__(self, card, sigma_n, d_eps, p_n, X_n):
        self.card = card
        self.G = card.G / _MPA
        self.K = card.K / _MPA
        self.C = [c / _MPA for c in card.C]
        self.gam = list(card.gamma)
        self.n = len(card.C)
        self.sigma_n = sigma_n / _MPA
        self.d_eps = d_eps
        self.p_n = p_n
        self.Xn = [x / _MPA for x in X_n]

    def sig_tr(self, d):
        return self.sigma_n + self.K * np.trace(d) * _I + 2.0 * self.G * _dev(d)

    def unpack(self, z):
        eta = z[:9].reshape(3, 3)
        X = [z[9 + 9 * i : 18 + 9 * i].reshape(3, 3) for i in range(self.n)]
        return eta, X, z[-1]

    def residual(self, z, d):
        eta, X, dp = self.unpack(z)
        s_tr = _dev(self.sig_tr(d))
        q = np.sqrt(1.5 * np.sum(eta * eta))
        unit = eta / q
        r_eta = eta - (s_tr - 3.0 * self.G * dp * unit - sum(X))
        r_X = [
            X[i] - (self.Xn[i] + self.C[i] * dp * unit - self.gam[i] * dp * X[i])
            for i in range(self.n)
        ]
        r_f = q - self.card.R(self.p_n + dp) / _MPA
        return np.concatenate([r_eta.ravel(), *[r.ravel() for r in r_X], [r_f]])

    def stress(self, z, d):
        eta, _X, dp = self.unpack(z)
        q = np.sqrt(1.5 * np.sum(eta * eta))
        return self.sig_tr(d) - 3.0 * self.G * dp * eta / q

    def jacobian(self, z, d):
        m = z.size
        J = np.zeros((m, m))
        for k in range(m):
            zc = z.astype(complex)
            zc[k] += 1j * _H
            J[:, k] = self.residual(zc, d).imag / _H
        return J


def consistent_tangent(card, sigma_n, d_eps, p_n, X_n):
    """``d sigma / d(d_eps)`` as a 6x6 Voigt matrix (raw tensorial components, column ``k``
    the change per unit of Voigt strain component ``k``), and the step's ``dp``.

    Tensors are 3x3 in Pa; returns ``(C_alg in Pa, dp, sigma in Pa)``.
    """
    sigma, _p, X, dp, _ = ref.point_update(card, sigma_n, d_eps, p_n, X_n)
    step = _Step(card, sigma_n, d_eps, p_n, X_n)
    out = np.zeros((6, 6))
    if dp == 0.0:
        for k in range(6):
            dc = d_eps.astype(complex) + 1j * _H * _sym_unit(k)
            out[:, k] = ref.to_voigt(step.sig_tr(dc).imag / _H)
        return out * _MPA, 0.0, sigma
    eta = ref.dev(sigma) / _MPA - sum(x / _MPA for x in X)
    z = np.concatenate([eta.ravel(), *[x.ravel() / _MPA for x in X], [dp]])
    for _ in range(4):  # polish the reference's root
        z = z - np.linalg.solve(step.jacobian(z, d_eps), step.residual(z, d_eps))
    J = step.jacobian(z, d_eps)
    for k in range(6):
        dc = d_eps.astype(complex) + 1j * _H * _sym_unit(k)
        r_t = step.residual(z.astype(complex), dc).imag / _H
        dz = -np.linalg.solve(J, r_t)
        s = step.stress(z.astype(complex) + 1j * _H * dz, dc)
        out[:, k] = ref.to_voigt(s.imag / _H)
    return out * _MPA, float(z[-1]), step.stress(z, d_eps) * _MPA
