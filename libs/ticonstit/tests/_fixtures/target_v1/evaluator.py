"""Reference evaluator for the example packages, numpy only.

It shares no code with the device files of the examples or with ``ticonstit``. The Swift
radius is written from its formula; the J2 update is a radial return with a safeguarded
Newton solve and the classical consistent tangent (Simo and Hughes, Computational
Inelasticity, box 3.2), not the tangent parts of the device class. The Chaboche update
solves the backward-Euler equations in every unknown (stress, backstresses, plastic
multiplier); its tangent comes from that system by implicit differentiation with a Jacobian
from complex steps, not from the reduced equations of the device classes. Element tables use the
closed-form shape functions of each cell, not the monomial basis.

Conventions: 6-vectors ``(xx, yy, zz, xy, xz, yz)`` with tensorial
shear, ``a : b = a^T M b`` with ``M = diag(1, 1, 1, 2, 2, 2)``.
"""

import math

import numpy as np

M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
ONE = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
P_DEV = np.eye(6) - np.outer(ONE, ONE) / 3.0


def swift(p, sigma0, K, n, p0):
    """Swift radius ``R = sigma0 + K ((p + p0)^n - p0^n)`` and its derivative."""
    p = np.asarray(p, dtype=float)
    R = sigma0 + K * ((p + p0) ** n - p0**n)
    dR = K * n * (p + p0) ** (n - 1.0)
    return R, dR


def elastic_moduli(E, nu):
    return E / (3.0 * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


def elastic_tangent(E, nu):
    bulk, shear = elastic_moduli(E, nu)
    return bulk * np.outer(ONE, ONE) + 2.0 * shear * P_DEV


def q_mises(a):
    s = P_DEV @ a
    return math.sqrt(1.5 * float(s @ M @ s))


def j2_swift_step(sigma_n, d_eps, p_n, E, nu, params):
    """One strain-driven step. Returns ``(sigma, p, C)``, ``C = d sigma / d d_eps``."""
    bulk, shear = elastic_moduli(E, nu)
    C_el = elastic_tangent(E, nu)
    sigma_tr = sigma_n + C_el @ d_eps
    q_tr = q_mises(sigma_tr)
    R_n, _ = swift(p_n, *params)
    if q_tr <= R_n:
        return sigma_tr, p_n, C_el

    # f(x) = q_tr - 3 G x - R(p_n + x) falls from f(0) > 0 to f(x_max) = -R < 0.
    x_max = q_tr / (3.0 * shear)
    lo, hi = 0.0, x_max
    x = 0.0
    for _ in range(200):
        R, dR = swift(p_n + x, *params)
        f = q_tr - 3.0 * shear * x - float(R)
        if f > 0.0:
            lo = x
        else:
            hi = x
        x_new = x + f / (3.0 * shear + float(dR))
        if not lo <= x_new <= hi:
            x_new = 0.5 * (lo + hi)
        done = abs(x_new - x) <= 4e-16 * x_max
        x = x_new
        if done:
            break
    else:
        raise RuntimeError("radial return did not converge")

    s_tr = P_DEV @ sigma_tr
    unit = s_tr / math.sqrt(float(s_tr @ M @ s_tr))
    sigma = sigma_tr - 3.0 * shear * x * s_tr / q_tr
    _, H = swift(p_n + x, *params)
    theta = 1.0 - 3.0 * shear * x / q_tr
    theta_bar = 3.0 * shear / (3.0 * shear + float(H)) - (1.0 - theta)
    C = (
        bulk * np.outer(ONE, ONE)
        + 2.0 * shear * theta * P_DEV
        - 2.0 * shear * theta_bar * np.outer(unit, unit) @ M
    )
    return sigma, p_n + x, C


def j2_swift_path(d_eps_steps, E, nu, params, p_initial=0.0):
    sigma = np.zeros(6)
    p = p_initial
    out_sigma, out_p, out_C = [], [], []
    for d_eps in d_eps_steps:
        sigma, p, C = j2_swift_step(sigma, np.asarray(d_eps, dtype=float), p, E, nu, params)
        out_sigma.append(sigma.copy())
        out_p.append(p)
        out_C.append(C.copy())
    return out_sigma, out_p, out_C


# Chaboche: Voce radius and Armstrong-Frederick backstresses, backward Euler.


def voce(p, sigma0, Q, b):
    """Voce radius ``R = sigma0 + Q (1 - exp(-b p))`` and its derivative; complex ``p``
    is allowed."""
    e = np.exp(-b * p)
    return sigma0 + Q * (1.0 - e), Q * b * e


def _q_any(a):
    """``q_mises`` that also takes complex values (no absolute value is formed)."""
    s = P_DEV @ a
    return np.sqrt(1.5 * (s @ M @ s))


def _chaboche_unpack(params):
    n = sum(1 for k in params if k.startswith("C"))
    radius = (params["sigma0"], params["Q"], params["b"])
    back = [(params[f"C{i + 1}"], params[f"gamma{i + 1}"]) for i in range(n)]
    return radius, back


def _chaboche_system(y, sigma_tr, p_n, X_n, shear, radius, back):
    """The backward-Euler equations in all unknowns ``(sigma, X_1.., dp)``, scaled to order
    one: stresses by ``sigma0``, ``dp`` by ``sigma0 / (3 G)``."""
    S = radius[0]
    n = len(back)
    sigma = S * y[:6]
    X = [S * y[6 + 6 * i : 12 + 6 * i] for i in range(n)]
    dp = y[-1] * S / (3.0 * shear)
    xi = P_DEV @ sigma - sum(X)
    q = _q_any(xi)
    N = 1.5 * xi / q
    out = [(sigma - sigma_tr + 2.0 * shear * dp * N) / S]
    for (C, gamma), X_i, X_ni in zip(back, X, X_n, strict=True):
        out.append((X_i - X_ni - 2.0 / 3.0 * C * dp * N + gamma * dp * X_i) / S)
    out.append(np.atleast_1d((q - voce(p_n + dp, *radius)[0]) / S))
    return np.concatenate(out)


def _complex_jacobian(f, y):
    """Jacobian of ``f`` by complex steps: exact to rounding for analytic ``f``."""
    h = 1e-30
    columns = []
    for j in range(y.size):
        step = np.zeros(y.size, dtype=complex)
        step[j] = 1j * h
        columns.append(np.imag(f(y + step)) / h)
    return np.stack(columns, axis=1)


def chaboche_step(sigma_n, d_eps, p_n, X_n, E, nu, params):
    """One strain-driven step. Returns ``(sigma, p, X, C)``, ``C = d sigma / d d_eps``.

    The scalar equation in ``dp`` is bracketed and bisected; the full system in every
    unknown is then solved by Newton from there, and ``C`` follows from that system by
    implicit differentiation, with its Jacobian from complex steps."""
    _bulk, shear = elastic_moduli(E, nu)
    C_el = elastic_tangent(E, nu)
    radius, back = _chaboche_unpack(params)
    sigma_tr = sigma_n + C_el @ d_eps
    s_tr = P_DEV @ sigma_tr
    X_n = [np.asarray(X, dtype=float) for X in X_n]
    if q_mises(s_tr - sum(X_n, np.zeros(6))) <= voce(p_n, *radius)[0]:
        return sigma_tr, p_n, X_n, C_el

    def scalar(x):
        a = [1.0 / (1.0 + gamma * x) for _, gamma in back]
        eta = s_tr - sum((a_i * X for a_i, X in zip(a, X_n, strict=True)), np.zeros(6))
        hardening = x * sum(C * a_i for (C, _), a_i in zip(back, a, strict=True))
        return q_mises(eta) - 3.0 * shear * x - hardening - voce(p_n + x, *radius)[0]

    lo, hi = 0.0, (q_mises(s_tr) + sum(q_mises(X) for X in X_n)) / (3.0 * shear)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if scalar(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    dp = 0.5 * (lo + hi)
    a = [1.0 / (1.0 + gamma * dp) for _, gamma in back]
    eta = s_tr - sum((a_i * X for a_i, X in zip(a, X_n, strict=True)), np.zeros(6))
    N = 1.5 * eta / q_mises(eta)
    X = [
        a_i * (X_ni + 2.0 / 3.0 * C * dp * N)
        for (C, _), a_i, X_ni in zip(back, a, X_n, strict=True)
    ]
    S = radius[0]
    y = np.concatenate(
        [(sigma_tr - 2.0 * shear * dp * N) / S, *(X_i / S for X_i in X), [dp * 3.0 * shear / S]]
    )

    def system(values):
        return _chaboche_system(values, sigma_tr, p_n, X_n, shear, radius, back)

    for _ in range(4):
        J = _complex_jacobian(system, y)
        y = y - np.linalg.solve(J, np.real(system(y)))
    J = _complex_jacobian(system, y)
    # Only the stress equations hold sigma_tr = sigma_n + C_el d_eps.
    F_eps = np.zeros((y.size, 6))
    F_eps[:6] = -C_el / S
    C = -S * np.linalg.solve(J, F_eps)[:6]
    n = len(back)
    sigma = S * y[:6]
    X = [S * y[6 + 6 * i : 12 + 6 * i] for i in range(n)]
    return sigma, p_n + y[-1] * S / (3.0 * shear), X, C


def chaboche_path(d_eps_steps, E, nu, params):
    """Stress, state ``(p, X_1, ..)`` and tangent after each step, from zero."""
    _, back = _chaboche_unpack(params)
    sigma, p, X = np.zeros(6), 0.0, [np.zeros(6) for _ in back]
    out_sigma, out_state, out_C = [], [], []
    for d_eps in d_eps_steps:
        sigma, p, X, C = chaboche_step(sigma, np.asarray(d_eps, float), p, X, E, nu, params)
        out_sigma.append(sigma.copy())
        out_state.append(np.concatenate([[p], *X]))
        out_C.append(C.copy())
    return out_sigma, out_state, out_C


# Element shape functions in closed form.

HEX8_NODES = np.array(
    [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ],
    dtype=float,
)
WEDGE6_NODES = np.array(
    [(0, 0, -1), (1, 0, -1), (0, 1, -1), (0, 0, 1), (1, 0, 1), (0, 1, 1)], dtype=float
)


def hex8_shape(point):
    xi = np.asarray(point, dtype=float)
    factors = 1.0 + HEX8_NODES * xi  # [a][k]
    N = factors.prod(axis=1) / 8.0
    dN = np.empty((8, 3))
    for k in range(3):
        others = [j for j in range(3) if j != k]
        dN[:, k] = HEX8_NODES[:, k] * factors[:, others].prod(axis=1) / 8.0
    return N, dN


def wedge6_shape(point):
    xi, eta, zeta = (float(v) for v in point)
    L = np.array([1.0 - xi - eta, xi, eta])
    dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    N = np.empty(6)
    dN = np.empty((6, 3))
    for half, sign in ((0, -1.0), (1, 1.0)):
        z = 0.5 * (1.0 + sign * zeta)
        for i in range(3):
            a = 3 * half + i
            N[a] = L[i] * z
            dN[a, 0] = dL[i, 0] * z
            dN[a, 1] = dL[i, 1] * z
            dN[a, 2] = L[i] * 0.5 * sign
    return N, dN


def gauss2():
    g = 1.0 / math.sqrt(3.0)
    return [-g, g], [1.0, 1.0]


def hex8_rule():
    x, w = gauss2()
    points, weights = [], []
    for k in range(2):
        for j in range(2):
            for i in range(2):
                points.append([x[i], x[j], x[k]])
                weights.append(w[i] * w[j] * w[k])
    return points, weights


def wedge6_rule():
    z, wz = gauss2()
    tri = [(1.0 / 6.0, 1.0 / 6.0), (2.0 / 3.0, 1.0 / 6.0), (1.0 / 6.0, 2.0 / 3.0)]
    points, weights = [], []
    for k in range(2):
        for a, b in tri:
            points.append([a, b, z[k]])
            weights.append(wz[k] / 6.0)
    return points, weights


def _rule_entry(shape, points, weights, exact_degree):
    values = [shape(p) for p in points]
    return {
        "points": [list(map(float, p)) for p in points],
        "weights": [float(w) for w in weights],
        "N": [N.tolist() for N, _ in values],
        "dN": [dN.tolist() for _, dN in values],
        "exact_degree": exact_degree,
    }


def hex8_table():
    points, weights = hex8_rule()
    rule = _rule_entry(hex8_shape, points, weights, 3)
    faces = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    edges = [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ]
    return {
        "cell": "hex",
        "node_coords": HEX8_NODES.tolist(),
        "basis": [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ],
        "rules": {"stiffness": rule, "mass": rule},
        "faces": [{"type": "quad4", "nodes": f} for f in faces],
        "edges": edges,
        "vtk": {"cell_type": 12, "permutation": list(range(8))},
        "abaqus": {"cell_type": "C3D8", "permutation": list(range(8))},
    }


def wedge6_table():
    points, weights = wedge6_rule()
    rule = _rule_entry(wedge6_shape, points, weights, 2)
    faces = [
        {"type": "tri3", "nodes": [0, 2, 1]},
        {"type": "tri3", "nodes": [3, 4, 5]},
        {"type": "quad4", "nodes": [0, 1, 4, 3]},
        {"type": "quad4", "nodes": [1, 2, 5, 4]},
        {"type": "quad4", "nodes": [2, 0, 3, 5]},
    ]
    edges = [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [1, 4], [2, 5]]
    return {
        "cell": "wedge",
        "node_coords": WEDGE6_NODES.tolist(),
        "basis": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
        "rules": {"stiffness": rule, "mass": rule},
        "faces": faces,
        "edges": edges,
        # The order of VTK 9.7, which is Abaqus's. Before 9.7 positions 1 and 2, 4 and 5 swap.
        "vtk": {"cell_type": 13, "permutation": [0, 1, 2, 3, 4, 5]},
        "abaqus": {"cell_type": "C3D6", "permutation": list(range(6))},
    }
