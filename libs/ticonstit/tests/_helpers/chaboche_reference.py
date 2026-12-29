"""Independent numpy references for the Chaboche law (backward Euler, small strain).

Written apart from the production return map. It uses 3x3 tensors and solves the full
backward-Euler system for ``(eta, X_1..X_n, dp)`` with ``eta = s - sum X`` by
``scipy.optimize.root``, without the scalar reduction. Uniaxial stress has its own
reference: a 1D backward-Euler integrator with its own scalar solve, and a 3D one that
solves the lateral strains itself.

Units inside: MPa for stress and moduli, so the unknowns are of order one.
"""

import numpy as np
from scipy.optimize import brentq, root

_MPA = 1.0e6
_I = np.eye(3)
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def to_tensor(v):
    t = np.zeros((3, 3))
    for k, (i, j) in enumerate(_VOIGT):
        t[i, j] = t[j, i] = v[k]
    return t


def to_voigt(t):
    return np.array([t[i, j] for i, j in _VOIGT])


def dev(t):
    return t - np.trace(t) / 3.0 * _I


def mises(t):
    d = dev(t)
    return np.sqrt(1.5 * np.sum(d * d))


class Card:
    """Material constants in Pa (stress) as on the card."""

    def __init__(self, E, nu, sigma0, Q, b, C, gamma):
        self.E, self.nu = E, nu
        self.G = E / (2.0 * (1.0 + nu))
        self.K = E / (3.0 * (1.0 - 2.0 * nu))
        self.sigma0, self.Q, self.b = sigma0, Q, b
        self.C = tuple(C)
        self.gamma = tuple(gamma)

    def R(self, p):
        return self.sigma0 + self.Q * (1.0 - np.exp(-self.b * p))

    def as_card(self):
        return (
            {"E": self.E, "nu": self.nu},
            {"rho": 7850.0},
            {
                "sigma0": self.sigma0,
                "Q": self.Q,
                "b": self.b,
                "backstress": [
                    {"C": c, "gamma": g} for c, g in zip(self.C, self.gamma, strict=True)
                ],
            },
        )


REFERENCE_CARD = Card(200.0e9, 0.3, 200.0e6, 100.0e6, 10.0, (60.0e9, 2.0e9), (600.0, 10.0))


def point_update(card, sigma_n, d_eps, p_n, X_n):
    """One backward-Euler step. Tensors 3x3 in Pa; returns (sigma, p, X list, dp, d_eps_p)."""
    G, K = card.G / _MPA, card.K / _MPA
    n = len(card.C)
    sig_tr = sigma_n / _MPA + K * np.trace(d_eps) * _I + 2.0 * G * dev(d_eps)
    Xn = [x / _MPA for x in X_n]
    s_tr = dev(sig_tr)
    eta_tr = s_tr - sum(Xn)
    R_n = card.R(p_n) / _MPA
    if mises(eta_tr) <= R_n * (1.0 + 1.0e-13):
        return sig_tr * _MPA, p_n, [x * _MPA for x in Xn], 0.0, np.zeros((3, 3))

    C = [c / _MPA for c in card.C]
    gam = card.gamma

    def unpack(z):
        eta = z[:9].reshape(3, 3)
        X = [z[9 + 9 * i : 18 + 9 * i].reshape(3, 3) for i in range(n)]
        return eta, X, z[-1] * 1.0e-3

    def residual(z):
        eta, X, dp = unpack(z)
        q = np.sqrt(1.5 * np.sum(eta * eta))
        unit = eta / q  # 2/3 of the flow direction
        r_eta = eta - (s_tr - 3.0 * G * dp * unit - sum(X))
        r_X = [X[i] - (Xn[i] + C[i] * dp * unit - gam[i] * dp * X[i]) for i in range(n)]
        r_f = q - card.R(p_n + dp) / _MPA
        return np.concatenate([r_eta.ravel(), *[r.ravel() for r in r_X], [r_f]])

    # dp is solved in units of 1e-3 to keep the unknowns of order one.
    dp0 = (mises(eta_tr) - R_n) / (3.0 * G + sum(C)) * 1.0e3
    z0 = np.concatenate([eta_tr.ravel() * R_n / mises(eta_tr), *[x.ravel() for x in Xn], [dp0]])
    sol = root(residual, z0, method="hybr", tol=1.0e-15, options={"xtol": 1.0e-15, "maxfev": 20000})
    eta, X, dp = unpack(sol.x)
    if not np.max(np.abs(residual(sol.x))) < 1.0e-9:
        raise RuntimeError(f"reference solve failed: {sol.message}")
    q = np.sqrt(1.5 * np.sum(eta * eta))
    d_eps_p = 1.5 * dp * eta / q
    sigma = sig_tr - 2.0 * G * d_eps_p
    return sigma * _MPA, p_n + dp, [x * _MPA for x in X], dp, d_eps_p


def strain_path(card, increments):
    """Strain-driven path, Voigt increments ``(steps, 6)`` with tensorial shear."""
    sigma = np.zeros((3, 3))
    p = 0.0
    X = [np.zeros((3, 3)) for _ in card.C]
    out_s, out_p, out_X, out_w = [to_voigt(sigma)], [p], [[to_voigt(x) for x in X]], []
    for d in increments:
        sigma, p, X, _dp, deps_p = point_update(card, sigma, to_tensor(d), p, X)
        out_s.append(to_voigt(sigma))
        out_p.append(p)
        out_X.append([to_voigt(x) for x in X])
        out_w.append(float(np.sum(sigma * deps_p)))
    return np.array(out_s), np.array(out_p), np.array(out_X), np.array(out_w)


def uniaxial_stress_3d(card, axial_increments):
    """Uniaxial stress: the reference solves the five lateral strain increments itself."""
    sigma = np.zeros((3, 3))
    p = 0.0
    X = [np.zeros((3, 3)) for _ in card.C]
    guess = np.zeros(5)
    stress, peeq = [0.0], [0.0]
    for de in axial_increments:

        def lateral(u, de=de):
            d = to_tensor(np.array([de, *u]))
            s, *_ = point_update(card, sigma, d, p, X)
            return to_voigt(s)[1:] / _MPA

        if not np.any(guess):
            guess = np.array([-card.nu * de, -card.nu * de, 0.0, 0.0, 0.0])
        sol = root(lateral, guess, method="hybr", options={"xtol": 1.0e-14})
        if not np.max(np.abs(lateral(sol.x))) < 1.0e-8:
            raise RuntimeError("reference lateral solve failed")
        guess = sol.x
        sigma, p, X, _dp, _ = point_update(card, sigma, to_tensor(np.array([de, *sol.x])), p, X)
        stress.append(sigma[0, 0])
        peeq.append(p)
    return np.array(stress), np.array(peeq)


def uniaxial_1d(card, increments, stress_control=False):
    """1D backward Euler under uniaxial stress.

    ``alpha_i`` is the axial backstress (``3/2 X_i,xx``). With ``stress_control`` the
    increments are axial stress increments; else axial strain increments. Returns
    ``(stress, strain, p, alpha)`` histories.
    """
    E = card.E
    n = len(card.C)
    sig, eps, p = 0.0, 0.0, 0.0
    alpha = np.zeros(n)
    hist = {"s": [sig], "e": [eps], "p": [p], "a": [alpha.copy()]}
    for inc in increments:
        if stress_control:
            # Unknown: the plastic increment, signed by the shifted stress.
            sig_new = sig + inc
            shifted = sig_new - alpha.sum()
            sgn = np.sign(shifted)

            def f(dp, sig_new=sig_new, sgn=sgn):
                a = (alpha + np.array(card.C) * sgn * dp) / (1.0 + np.array(card.gamma) * dp)
                return abs(sig_new - a.sum()) - card.R(p + dp)

            if f(0.0) <= 0.0:
                dp = 0.0
            else:
                hi = 1.0e-6
                while f(hi) > 0.0:
                    hi *= 2.0
                dp = brentq(f, 0.0, hi, xtol=1.0e-18, rtol=1.0e-15)
            alpha = (alpha + np.array(card.C) * sgn * dp) / (1.0 + np.array(card.gamma) * dp)
            eps = eps + inc / E + sgn * dp
            sig = sig_new
        else:
            sig_tr = sig + E * inc
            shifted = sig_tr - alpha.sum()
            sgn = np.sign(shifted)

            def g(dp, sig_tr=sig_tr, sgn=sgn):
                a = (alpha + np.array(card.C) * sgn * dp) / (1.0 + np.array(card.gamma) * dp)
                return sgn * (sig_tr - E * sgn * dp - a.sum()) - card.R(p + dp)

            if g(0.0) <= 0.0:
                dp = 0.0
            else:
                hi = abs(shifted) / E + 1.0e-12
                dp = brentq(g, 0.0, hi, xtol=1.0e-18, rtol=1.0e-15)
            alpha = (alpha + np.array(card.C) * sgn * dp) / (1.0 + np.array(card.gamma) * dp)
            sig = sig_tr - E * sgn * dp
            eps = eps + inc
        p = p + dp
        hist["s"].append(sig)
        hist["e"].append(eps)
        hist["p"].append(p)
        hist["a"].append(alpha.copy())
    return (np.array(hist["s"]), np.array(hist["e"]), np.array(hist["p"]), np.array(hist["a"]))


def monotonic_stress(card, p):
    """Continuum uniaxial stress at accumulated plastic strain ``p`` (monotonic, virgin)."""
    return card.R(p) + sum(
        c / g * (1.0 - np.exp(-g * p)) for c, g in zip(card.C, card.gamma, strict=True)
    )
