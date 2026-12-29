"""Independent numpy reference for J2 plasticity with backstresses on the Hencky route.

Written apart from the production code. The polar rotation comes from
``scipy.linalg.polar``, the logarithm and exponential of symmetric matrices from
``numpy.linalg.eigh``, and the return map from ``chaboche_reference.point_update``, which
solves the full backward-Euler system for the shifted stress, the backstresses and ``dp``
without the scalar reduction of the production map. Uniaxial stress solves the lateral
stretches itself with ``scipy.optimize.root``.

Tensors are 3x3 numpy arrays in Pa. One step::

    b_tr = F_d b_e F_d^T,  F_d = F F_t^-1
    tau_tr = K tr(e) I + 2 G dev(e),  e = ln(b_tr) / 2
    X_i <- Q X_i Q^T,  Q = R R_t^T  (polar rotations)
    return map in Kirchhoff stress
    b_e = exp(ln b_tr - 2 d_eps_p),  P = tau F^-T
"""

import numpy as np
from scipy.linalg import polar
from scipy.optimize import root

from . import chaboche_reference as cref

_I = np.eye(3)


def log_sym(A):
    w, V = np.linalg.eigh(0.5 * (A + A.T))
    return (V * np.log(w)) @ V.T


def exp_sym(A):
    w, V = np.linalg.eigh(0.5 * (A + A.T))
    return (V * np.exp(w)) @ V.T


def rotation(axis, angle):
    """Rotation by ``angle`` (radians) about ``axis`` (Rodrigues)."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return _I + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)


def step(card, F, F_t, b_e, p, X):
    """One step; returns ``(P, tau, b_e, p, X list, dp)``."""
    F_d = F @ np.linalg.inv(F_t)
    b_tr = F_d @ b_e @ F_d.T
    ln_b_tr = log_sym(b_tr)
    e = 0.5 * ln_b_tr
    tau_tr = card.K * np.trace(e) * _I + 2.0 * card.G * cref.dev(e)
    Q = polar(F)[0] @ polar(F_t)[0].T
    X_tr = [Q @ x @ Q.T for x in X]
    tau, p_new, X_new, dp, d_eps_p = cref.point_update(card, tau_tr, np.zeros((3, 3)), p, X_tr)
    b_new = exp_sym(ln_b_tr - 2.0 * d_eps_p)
    P = tau @ np.linalg.inv(F).T
    return P, tau, b_new, p_new, X_new, dp


def deformation_path(card, F_path):
    """Run ``F_path`` (``(steps, 3, 3)``) from ``F = b_e = I``; returns the histories
    ``(tau, b_e, p, X)`` with the start included, ``X`` as ``(steps + 1, n, 3, 3)``."""
    F_t = _I.copy()
    b_e = _I.copy()
    p = 0.0
    X = [np.zeros((3, 3)) for _ in card.C]
    taus, bs, ps, Xs = [np.zeros((3, 3))], [b_e], [p], [np.array(X)]
    for F in F_path:
        _P, tau, b_e, p, X, _dp = step(card, F, F_t, b_e, p, X)
        F_t = F
        taus.append(tau)
        bs.append(b_e)
        ps.append(p)
        Xs.append(np.array(X))
    return np.array(taus), np.array(bs), np.array(ps), np.array(Xs)


def uniaxial_stress(card, stretches):
    """Uniaxial stress: ``F_11`` prescribed, ``F_22`` and ``F_33`` from ``P_22 = P_33 = 0``.

    Returns ``(F, P, p)`` histories with the start included."""
    F_t = _I.copy()
    b_e = _I.copy()
    p = 0.0
    X = [np.zeros((3, 3)) for _ in card.C]
    Fs, Ps, ps = [F_t], [np.zeros((3, 3))], [p]
    guess = np.array([1.0, 1.0])
    for lam in stretches:

        def lateral(u, lam=lam):
            F = np.diag([lam, u[0], u[1]])
            P, *_ = step(card, F, F_t, b_e, p, X)
            return np.array([P[1, 1], P[2, 2]]) / 1.0e6

        sol = root(lateral, guess, method="hybr", options={"xtol": 1.0e-14})
        if not np.max(np.abs(lateral(sol.x))) < 1.0e-7:
            raise RuntimeError("reference lateral solve failed")
        guess = sol.x
        F = np.diag([lam, *sol.x])
        P, _tau, b_e, p, X, _dp = step(card, F, F_t, b_e, p, X)
        F_t = F
        Fs.append(F)
        Ps.append(P)
        ps.append(p)
    return np.array(Fs), np.array(Ps), np.array(ps)
