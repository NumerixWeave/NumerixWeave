"""NumPy + SymPy oracle for the generalized anisotropic GTN specification
(``docs/libs/ticonstit/generalized_anisotropic_gtn_spec.md``), importing no production code.

The tabulated transcription, the SymPy construction (``N`` as the symbolic gradient of
``Phi``) and central differences must agree, and every spec § 12 mutation must be
detected. Voigt order is raw tensorial ``(xx, yy, zz, xy, xz, yz)`` with metric
``G = diag(1, 1, 1, 2, 2, 2)``; ``p = tr(sigma)/3`` is tension positive.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest
import sympy as sp

# ---------------------------------------------------------------------------
# Conventions (spec § 2)
# ---------------------------------------------------------------------------
EPS = float(np.finfo(np.float64).eps)
G_DIAG = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
G = np.diag(G_DIAG)
DELTA = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
M_VEC = DELTA / 3.0
P_DEV = np.eye(6) - np.outer(DELTA, DELTA) / 3.0
_PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
SQRT_2PI = math.sqrt(2.0 * math.pi)


def to_tensor(v):
    """Raw tensorial Voigt six-vector to a symmetric 3x3 tensor."""
    return np.array(
        [[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]],
        dtype=float,
    )


def to_raw(t):
    """Symmetric 3x3 tensor to a raw tensorial Voigt six-vector."""
    return np.array([t[i, j] for i, j in _PAIRS], dtype=float)


def contract(a, b, metric=G):
    """``a : b`` in raw coordinates (spec § 2.1)."""
    return float(a @ metric @ b)


def rotation_matrix(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def raw_rotation(rot):
    """6x6 ``T`` with ``raw(Rot A Rot^T) = T raw(A)`` (stress and strain alike)."""
    out = np.zeros((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = 1.0
        out[:, j] = to_raw(rot @ to_tensor(e) @ rot.T)
    return out


# ---------------------------------------------------------------------------
# Fixtures: elastic operator, criterion, carrier, porous parameters
# ---------------------------------------------------------------------------
def _pattern1_stiffness():
    """Anisotropic SPD Pattern-1 (engineering-shear) stiffness in MPa."""
    e_mod, nu = 200.0e3, 0.3
    lam = e_mod * nu / ((1 + nu) * (1 - 2 * nu))
    mu = e_mod / (2 * (1 + nu))
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[[0, 1, 2], [0, 1, 2]] = lam + 2 * mu
    c[[3, 4, 5], [3, 4, 5]] = mu
    rng = np.random.default_rng(20261006)
    pert = rng.normal(size=(6, 6))
    c = c + 8.0e3 * (pert + pert.T) / 2.0
    assert np.all(np.linalg.eigvalsh(c) > 0.0)
    return c


def _isotropic_pattern1(e_mod=200.0e3, nu=0.3):
    lam = e_mod * nu / ((1 + nu) * (1 - 2 * nu))
    mu = e_mod / (2 * (1 + nu))
    c = np.zeros((6, 6))
    c[:3, :3] = lam
    c[[0, 1, 2], [0, 1, 2]] = lam + 2 * mu
    c[[3, 4, 5], [3, 4, 5]] = mu
    return c


C_VOIGT = _pattern1_stiffness()
C_RAW = C_VOIGT @ G  # spec § 2.3


def hill_matrix(f_c, g_c, h_c, l_c, m_c, n_c):
    """Raw-coordinate Hill48 form ``q^2 = sigma^T P sigma``.

    ``F(s22-s33)^2 + G(s33-s11)^2 + H(s11-s22)^2 + 2L s23^2 + 2M s13^2 + 2N s12^2``
    with tensor shear components; von Mises is ``F=G=H=1/2``, ``L=M=N=3/2``.
    """
    p = np.zeros((6, 6))
    p[0, 0] = g_c + h_c
    p[1, 1] = f_c + h_c
    p[2, 2] = f_c + g_c
    p[0, 1] = p[1, 0] = -h_c
    p[1, 2] = p[2, 1] = -f_c
    p[0, 2] = p[2, 0] = -g_c
    p[3, 3] = 2.0 * n_c
    p[4, 4] = 2.0 * m_c
    p[5, 5] = 2.0 * l_c
    return p


HILL_P0 = hill_matrix(0.40, 0.55, 0.50, 1.40, 1.60, 1.50)
HILL_P1 = hill_matrix(0.10, -0.05, 0.02, 0.10, -0.10, 0.05)
SD_B = np.array([1.0, -0.5, -0.5, 0.0, 0.0, 0.0])
VM_P = hill_matrix(0.5, 0.5, 0.5, 1.5, 1.5, 1.5)

CRIT_HILL = {"P0": HILL_P0, "P1": HILL_P1, "b": SD_B, "ksd": 0.08}
CRIT_VM = {"P0": VM_P, "P1": np.zeros((6, 6)), "b": SD_B, "ksd": 0.0}


def base_material(**overrides):
    mat = {
        "C": C_RAW,
        "crit": CRIT_HILL,
        "S0": 300.0,
        "h": 500.0,
        "m": 0.02,
        "edot0": 1.0e-3,
        "floor": 0.0,
        "ws": 0.9,
        "q1": 1.5,
        "q2": 1.0,
        "fc": 0.15,
        "ff": 0.25,
        "fNe": 0.04,
        "sNe": 0.1,
        "epsN": 0.3,
        "fNs": 0.004,
        "sNs": 80.0,
        "sigN": 950.0,
        "kw": 1.5,
    }
    mat.update(overrides)
    return mat


FSAFE = 0.9  # GTN_Uni default: fstar_fail = 0.9 / q1 (GTN_Uni.py:146, :593)


def fstar_fail_of(mat):
    """Configured ``fstar_fail`` (spec § 10.0); default ``0.9 / q1`` as in GTN_Uni."""
    return mat.get("fstar_fail", FSAFE / mat["q1"])


def xk_of(mat):
    return (1.0 / mat["q1"] - mat["fc"]) / (mat["ff"] - mat["fc"])


# ---------------------------------------------------------------------------
# Tabulated (spec) primitives
# ---------------------------------------------------------------------------
def criterion(sig, alpha, crit):
    """Hill48 + deviatoric linear SD term: returns ``(q, n, Hn, q_alpha, n_alpha)``.

    ``n`` is the tensor gradient (``dq = n^T G dsigma``); ``Hn[:, j] = dn/dsigma_j``.
    A card with ``crit["fn"]`` delegates to that callable ``fn(sig, alpha)``, which
    returns the same tuple (an independent criterion oracle, e.g. Yld2004-18p).
    """
    if callable(crit.get("fn")):
        return crit["fn"](sig, alpha)
    kappa, dkappa = crit["kappa"](alpha) if "kappa" in crit else (alpha, 1.0)
    pm = crit["P0"] + kappa * crit["P1"]
    ps = pm @ sig
    r = math.sqrt(float(sig @ ps))
    q = r + crit["ksd"] * float(crit["b"] @ sig)
    n = (ps / r + crit["ksd"] * crit["b"]) / G_DIAG
    hn = (pm / r - np.outer(ps, ps) / r**3) / G_DIAG[:, None]
    s1 = float(sig @ crit["P1"] @ sig)
    q_a = dkappa * s1 / (2.0 * r)
    n_a = dkappa * (crit["P1"] @ sig / r - ps * s1 / (2.0 * r**3)) / G_DIAG
    return q, n, hn, q_a, n_a


def fstar_of(f, mat, xk=None):
    xk = xk_of(mat) if xk is None else xk
    if f > mat["fc"]:
        return mat["fc"] + xk * (f - mat["fc"]), xk
    return f, 1.0


def phi_value(q, p, s, fs, q1, q2, q3):
    a = 1.5 * q2 * p / s
    return (q / s) ** 2 + 2.0 * q1 * fs * math.cosh(a) - (1.0 + q3 * fs**2)


def phi_partials(q, p, s, f, mat, *, pressure_sign=1.0):
    """Spec § 3.3 table. ``pressure_sign=-1`` is the *partial* p=-mean mutation."""
    q1, q2 = mat["q1"], mat["q2"]
    fs, dfs = fstar_of(f, mat)
    a = 1.5 * q2 * (pressure_sign * p) / s
    ch, sh = math.cosh(a), math.sinh(a)
    return {
        "Phi": (q / s) ** 2 + 2 * q1 * fs * ch - (1 + q1**2 * fs**2),
        "q": 2 * q / s**2,
        "p": 3 * q1 * q2 * fs * sh / s,
        "S": -2 * q**2 / s**3 - 2 * q1 * fs * a * sh / s,
        "f": (2 * q1 * ch - 2 * q1**2 * fs) * dfs,
        "qq": 2 / s**2,
        "qp": 0.0,
        "qS": -4 * q / s**3,
        "qf": 0.0,
        "pp": 4.5 * q1 * q2**2 * fs * ch / s**2,
        "pS": -3 * q1 * q2 * fs * (a * ch + sh) / s**2,
        "pf": 3 * q1 * q2 * dfs * sh / s,
        "SS": 6 * q**2 / s**4 + 2 * q1 * fs * (a**2 * ch + 2 * a * sh) / s**2,
        "Sf": -2 * q1 * dfs * a * sh / s,
        "ff": -2 * q1**2 * dfs**2,
        "a": a,
    }


def rate_factor(rate, mat):
    """``H = (1 + max(rate, floor)/edot0)^m`` and its derivative (zero below the floor, right
    derivative at it). With the default zero floor ``H(0) = 1``."""
    if mat["m"] == 0.0:
        return 1.0, 0.0
    base = 1.0 + max(rate, mat["floor"]) / mat["edot0"]
    hr = base ** mat["m"]
    if rate < mat["floor"]:
        return hr, 0.0
    return hr, mat["m"] * hr / (base * mat["edot0"])


def carrier_r(alpha, mat):
    """``R(alpha, w_s)`` and ``R_alpha`` (``w_s`` enters through ``yield_scale`` only)."""
    return mat["ws"] * (mat["S0"] + mat["h"] * alpha), mat["ws"] * mat["h"]


def carrier_q(_temperature):
    """Linear default carrier: ``Q = 1`` and ``Q_T = 0``."""
    return 1.0, 0.0


def temperature_of(mat):
    """Temperature the carrier is evaluated at: the step's start temperature ``T_n``."""
    return mat.get("T", 293.0)


def eval_components(alpha, rate, mat):
    """``eval_components``-style path: ``(R, H, Q, R_alpha, H_alphadot, Q_T)``.

    ``mat["hardening"]``, when present, is a callable ``(alpha, rate, T) -> (R, H, Q,
    R_alpha, H_rate, Q_T)`` without the strength scale; its own rate factor is evaluated at
    ``max(rate, floor)`` with zero slope below the floor (spec § 4.1). Without it the linear
    carrier ``R = S0 + h alpha`` with the power-law rate factor is used.
    """
    hardening = mat.get("hardening")
    if hardening is None:
        r_val, r_a = carrier_r(alpha, mat)
        hr, hr_d = rate_factor(rate, mat)
        q_val, q_t = carrier_q(temperature_of(mat))
        return r_val, hr, q_val, r_a, hr_d, q_t
    r0, hr, q_val, r0_a, hr_d, q_t = hardening(alpha, max(rate, mat["floor"]), temperature_of(mat))
    if rate < mat["floor"]:
        hr_d = 0.0
    return mat["ws"] * r0, hr, q_val, mat["ws"] * r0_a, hr_d, q_t


def strength(alpha, rate, mat):
    """``(S, S_alpha, S_r)`` with ``S = (R H) Q`` (spec § 4.1/4.2 product order)."""
    r_val, hr, q_val, r_a, hr_d, _ = eval_components(alpha, rate, mat)
    return (r_val * hr) * q_val, (r_a * hr) * q_val, (r_val * hr_d) * q_val


def static_yield(alpha, mat, *, reference_rate=False):
    """``static_yield``-style path (spec § 4.3): ``(R H(0)) Q`` with ``H(0)`` formed directly.

    ``reference_rate=True`` is the mutation ``R Q`` (rate factor omitted).
    """
    if mat.get("hardening") is not None:
        r_val, h0, q_val, _ra, _hr, _qt = eval_components(alpha, 0.0, mat)
        return r_val * q_val if reference_rate else (r_val * h0) * q_val
    r_val = carrier_r(alpha, mat)[0]
    q_val = carrier_q(temperature_of(mat))[0]
    if reference_rate:
        return r_val * q_val
    h0 = 1.0 if mat["m"] == 0.0 else (1.0 + mat["floor"] / mat["edot0"]) ** mat["m"]
    return (r_val * h0) * q_val


def committed_old_strength(alpha_n, alphadot_n, mat):
    """Spec § 4.3: ``S_n = static_yield`` whenever ``alphadot_n <= rate_floor``."""
    if alphadot_n <= mat["floor"]:
        return static_yield(alpha_n, mat)
    return strength(alpha_n, alphadot_n, mat)[0]


def gauss(x, amp, width, mean):
    val = amp / (width * SQRT_2PI) * math.exp(-0.5 * ((x - mean) / width) ** 2)
    return val, -(x - mean) / width**2 * val


def deviatoric_invariants(sig):
    s = P_DEV @ sig
    j2 = 0.5 * contract(s, s)
    qvm = math.sqrt(3.0 * j2)
    st = to_tensor(s)
    j3 = float(np.linalg.det(st))
    t = to_raw(st @ st) - (2.0 / 3.0) * j2 * DELTA
    return s, qvm, j3, t


def gtn_eval(z, mat, piece, mut=frozenset()):
    """Residual (§ 5.2), Jacobian (§ 6.2), dR/dS and dR/dalpha_0 (§ 6.3) and aux terms."""
    k_op = mat["C"]
    sig, lam, da, f = z[:6], z[6], z[7], z[8]
    dt = piece["dt"]
    alpha = piece["alpha0"] + da
    if "lagged_S" in mut:  # S frozen at the start-of-step static strength (forbidden)
        s_val, s_alpha, s_r = static_yield(piece["alpha0"], mat), 0.0, 0.0
    else:
        s_val, s_alpha, s_r = strength(alpha, da / dt, mat)
    s_tot = s_alpha + (0.0 if "missing_rate_derivative" in mut else s_r / dt)
    crit = CRIT_VM if "j2_replacement" in mut else mat["crit"]
    if "removed_strength_differential" in mut:
        crit = {**crit, "ksd": 0.0}  # q(sigma) and q(-sigma) averaged inside the criterion
    q, n, hn, q_a, n_a = criterion(sig, alpha, crit)
    if "hessian_symmetrization" in mut:
        hn = 0.5 * (hn + hn.T)
    if "half_shear" in mut:  # tensor gradient divided by G twice
        n, hn, n_a = n / G_DIAG, hn / G_DIAG[:, None], n_a / G_DIAG
    if "double_shear" in mut:  # raw gradient used as the tensor gradient
        n, hn, n_a = n * G_DIAG, hn * G_DIAG[:, None], n_a * G_DIAG
    gm = np.eye(6) if "omitted_G" in mut else G  # metric used by every contraction
    p = float(M_VEC @ sig)
    ph = phi_partials(q, p, s_val, f, mat)

    nvec = ph["q"] * n + ph["p"] * M_VEC
    n_sig = ph["q"] * hn + ph["qq"] * np.outer(n, gm @ n) + ph["pp"] * np.outer(M_VEC, M_VEC)
    n_a_vec = ph["q"] * n_a + ph["qq"] * q_a * n
    n_s = ph["qS"] * n + ph["pS"] * M_VEC
    n_f = ph["pf"] * M_VEC

    gs = gm @ sig
    psi = float(gs @ nvec)
    psi_sig = gm @ nvec + n_sig.T @ gs
    psi_a, psi_s, psi_f = float(gs @ n_a_vec), float(gs @ n_s), float(gs @ n_f)

    tau = float(DELTA @ nvec)
    tau_sig = n_sig.T @ DELTA
    tau_a, tau_s, tau_f = float(DELTA @ n_a_vec), float(DELTA @ n_s), float(DELTA @ n_f)

    s_dev, qvm, j3, t = deviatoric_invariants(sig)
    gsd = gm @ s_dev
    shear_on = mat["kw"] > 0.0 and qvm > 32.0 * EPS * s_val
    if shear_on:
        z_sh = float(gsd @ nvec)
        z_sig = P_DEV.T @ gm @ nvec + n_sig.T @ gsd
        z_a, z_s, z_f = float(gsd @ n_a_vec), float(gsd @ n_s), float(gsd @ n_f)
        qvm_sig = 1.5 / qvm * gsd
        xi = 13.5 * j3 / qvm**3
        xi_sig = 13.5 * (G @ t / qvm**3 - 3.0 * j3 * qvm_sig / qvm**4)
        w = 1.0 - xi**2
        w_sig = -2.0 * xi * xi_sig
        omega = w / qvm
        omega_sig = w_sig / qvm - w * qvm_sig / qvm**2
    else:
        z_sh = z_a = z_s = z_f = omega = 0.0
        z_sig = omega_sig = np.zeros(6)

    a_alpha = piece["alpha0"] if "lagged_strain_nucleation" in mut else alpha
    a_val, a_der = gauss(a_alpha, mat["fNe"], mat["sNe"], mat["epsN"])
    if "lagged_strain_nucleation" in mut:
        a_der = 0.0
    p_sign = -1.0 if "wrong_loading_S_minus_p" in mut else 1.0
    u = s_val + p_sign * p
    if "lagged_B" in mut:  # B frozen at the start-of-step chi_0 (forbidden)
        b_val, b_der = gauss(piece["chi0"], mat["fNs"], mat["sNs"], mat["sigN"])
        b_der = 0.0
    else:
        b_val, b_der = gauss(u, mat["fNs"], mat["sNs"], mat["sigN"])
    b_val, b_der = piece["isnuc"] * b_val, piece["isnuc"] * b_der
    d_load = u - piece["chi0"]
    # spec § 5.4: stress nucleation acts on D+ = max(D, 0); derivative zero for D <= 0
    if d_load > 0.0 or "signed_stress_nucleation" in mut:
        d_plus, bd = d_load, b_der * d_load + b_val
    else:
        d_plus, bd = 0.0, 0.0

    kw = mat["kw"]
    terms = {
        "growth": (1 - f) * lam * tau,
        "strain": a_val * da,
        "stress": b_val * d_plus,
        "shear": kw * f * lam * omega * z_sh,
    }
    res = np.empty(9)
    res[:6] = sig - piece["sig_trial"] + lam * (k_op @ nvec)
    res[6] = ph["Phi"]
    res[7] = (1 - f) * s_val * da - lam * psi
    res[8] = f - piece["f0"] - sum(terms.values())

    jac = np.zeros((9, 9))
    jac[:6, :6] = np.eye(6) + lam * k_op @ n_sig
    jac[:6, 6] = k_op @ nvec
    jac[:6, 7] = lam * k_op @ (n_a_vec + s_tot * n_s)
    jac[:6, 8] = lam * k_op @ n_f
    jac[6, :6] = gm @ nvec
    jac[6, 7] = ph["q"] * q_a + ph["S"] * s_tot
    jac[6, 8] = ph["f"]
    jac[7, :6] = -lam * psi_sig
    jac[7, 6] = -psi
    jac[7, 7] = (1 - f) * (s_val + da * s_tot) - lam * (psi_a + s_tot * psi_s)
    jac[7, 8] = -s_val * da - lam * psi_f
    jac[8, :6] = (
        -(1 - f) * lam * tau_sig
        - bd * p_sign * M_VEC
        - kw * f * lam * (z_sh * omega_sig + omega * z_sig)
    )
    jac[8, 6] = -(1 - f) * tau - kw * f * omega * z_sh
    jac[8, 7] = (
        -(1 - f) * lam * (tau_a + s_tot * tau_s)
        - (a_val + a_der * da)
        - bd * s_tot
        - kw * f * lam * omega * (z_a + s_tot * z_s)
    )
    jac[8, 8] = 1 + lam * tau - (1 - f) * lam * tau_f - kw * lam * omega * z_sh
    jac[8, 8] -= kw * f * lam * omega * z_f

    # spec § 6.3: explicit partials with respect to S and alpha_0 (Delta_alpha held)
    dr_ds = np.concatenate(
        [
            lam * k_op @ n_s,
            [ph["S"]],
            [(1 - f) * da - lam * psi_s],
            [-(1 - f) * lam * tau_s - bd - kw * f * lam * omega * z_s],
        ]
    )
    dr_da0 = np.concatenate(
        [
            lam * k_op @ (n_a_vec + s_alpha * n_s),
            [ph["q"] * q_a + ph["S"] * s_alpha],
            [(1 - f) * da * s_alpha - lam * (psi_a + s_alpha * psi_s)],
            [
                -(1 - f) * lam * (tau_a + s_alpha * tau_s)
                - a_der * da
                - bd * s_alpha
                - kw * f * lam * omega * (z_a + s_alpha * z_s)
            ],
        ]
    )
    dchi0 = b_val if d_plus > 0.0 else 0.0
    aux = {
        "dR_dchi0": dchi0,
        "dR_dS": dr_ds,
        "dR_dalpha0": dr_da0,
        "S": s_val,
        "S_alpha": s_alpha,
        "S_r": s_r,
        "q": q,
        "p": p,
        "n": n,
        "N": nvec,
        "psi": psi,
        "tau": tau,
        "ph": ph,
        "terms": terms,
        "B": b_val,
        "D": d_load,
    }
    return res, jac, aux


# ---------------------------------------------------------------------------
# Symbolic (independent) residual and Jacobian
# ---------------------------------------------------------------------------
_SYM_PARAMS = [
    *("q1", "q2", "fc", "Xk", "S0", "h", "m", "edot0", "floor", "ws"),
    *("fNe", "sNe", "epsN", "fNs", "sNs", "sigN", "kw", "ksd"),
]


def _scalar_select(condlist, choicelist, default=np.nan):
    """Scalar ``numpy.select`` for lambdified ``Piecewise`` (first true branch wins)."""
    for cond, choice in zip(condlist, choicelist):
        if bool(cond):
            return choice
    return default


@functools.lru_cache(maxsize=1)
def symbolic_system():
    """Lambdified ``(R(z), dR/dz)`` built from ``Phi`` alone (N = SymPy gradient)."""
    s = sp.symbols("s0:6", real=True)
    lam, da, f = sp.symbols("lam da f", real=True)
    st = sp.symbols("st0:6", real=True)
    a0, f0, chi0, dt, isnuc = sp.symbols("a0 f0 chi0 dt isnuc", real=True)
    prm = sp.symbols(" ".join(_SYM_PARAMS), real=True)
    q1, q2, fc, xk, s0, h, m, edot0, floor, ws, fne, sne, epsn, fns, sns, sign, kw, ksd = prm

    sig = sp.Matrix(s)
    alpha = a0 + da
    pm = sp.Matrix(HILL_P0.tolist()) + alpha * sp.Matrix(HILL_P1.tolist())
    q = sp.sqrt((sig.T * pm * sig)[0]) + ksd * (sp.Matrix(SD_B.tolist()).T * sig)[0]
    p = (s[0] + s[1] + s[2]) / 3
    rate = da / dt
    hr = sp.Piecewise(((1 + floor / edot0) ** m, rate < floor), ((1 + rate / edot0) ** m, True))
    s_val = ws * (s0 + h * alpha) * hr
    fstar = sp.Piecewise((fc + xk * (f - fc), f > fc), (f, True))
    a = 3 * q2 * p / (2 * s_val)
    phi = (q / s_val) ** 2 + 2 * q1 * fstar * sp.cosh(a) - 1 - q1**2 * fstar**2
    nvec = sp.Matrix([sp.diff(phi, s[i]) / float(G_DIAG[i]) for i in range(6)])
    gmat = sp.Matrix(G.tolist())
    kmat = sp.Matrix(C_RAW.tolist())
    delta = sp.Matrix(DELTA.tolist())
    sdev = sig - p * delta
    qvm = sp.sqrt(sp.Rational(3, 2) * (sdev.T * gmat * sdev)[0])
    j3 = sp.Matrix(
        [[sdev[0], sdev[3], sdev[4]], [sdev[3], sdev[1], sdev[5]], [sdev[4], sdev[5], sdev[2]]]
    ).det()
    w = 1 - (27 * j3 / (2 * qvm**3)) ** 2
    two_pi = sp.sqrt(2 * sp.pi)
    a_nuc = fne / (sne * two_pi) * sp.exp(-((alpha - epsn) ** 2) / (2 * sne**2))
    u = s_val + p
    b_nuc = isnuc * fns / (sns * two_pi) * sp.exp(-((u - sign) ** 2) / (2 * sns**2))
    r_sig = sig - sp.Matrix(st) + lam * (kmat * nvec)
    r_w = (1 - f) * s_val * da - lam * (sig.T * gmat * nvec)[0]
    r_f = (
        f
        - f0
        - (1 - f) * lam * (delta.T * nvec)[0]
        - a_nuc * da
        - b_nuc * sp.Piecewise((u - chi0, u - chi0 > 0), (0, True))  # D+, derivative 0 at D=0
        - kw * f * lam * w * (sdev.T * gmat * nvec)[0] / qvm
    )
    resid = sp.Matrix([*r_sig, phi, r_w, r_f])
    zsyms = [*s, lam, da, f]
    jac = resid.jacobian(zsyms)
    args = [*zsyms, *st, a0, f0, chi0, dt, isnuc, *prm]
    modules = [{"select": _scalar_select}, "numpy"]
    r_fn = sp.lambdify(args, list(resid), modules=modules, cse=True)
    j_fn = sp.lambdify(args, jac, modules=modules, cse=True)
    return r_fn, j_fn


def _sym_args(z, mat, piece):
    prm = {**mat, "Xk": xk_of(mat), "ksd": mat["crit"]["ksd"]}
    return [
        *map(float, z),
        *map(float, piece["sig_trial"]),
        piece["alpha0"],
        piece["f0"],
        piece["chi0"],
        piece["dt"],
        piece["isnuc"],
        *(float(prm[k]) for k in _SYM_PARAMS),
    ]


def sym_eval(z, mat, piece):
    assert mat["crit"] is CRIT_HILL and mat["C"] is C_RAW
    r_fn, j_fn = symbolic_system()
    args = [np.float64(v) for v in _sym_args(z, mat, piece)]
    with np.errstate(all="ignore"):  # numpy.select evaluates the inactive Piecewise branch
        return np.array(r_fn(*args), dtype=float), np.array(j_fn(*args), dtype=float)


# ---------------------------------------------------------------------------
# Newton return (§ 5.5) and step driver (§ 5.3, § 10)
# ---------------------------------------------------------------------------
def scaled_residual(res, z, piece):
    eps_ref = max(piece["deps_norm"], z[7], EPS)
    return np.array(
        [
            np.abs(res[:6]).max() / piece["sig_ref"],
            abs(res[6]),
            abs(res[7]) / (piece["sig_ref"] * eps_ref),
            abs(res[8]),
        ]
    )


NEWTON_CALLS: list[int] = []  # one entry per local return (tangent-replay detection)


def porosity_band(f0):
    """Spec § 5.5: porosity admissibility band ``64 eps max(1, f_0)``."""
    return 64.0 * EPS * max(1.0, f0)


def commit_porosity(f_conv, f0, *, mode="spec"):
    """Spec § 5.5 commit rule: returns ``(f_commit, porosity_projected, ok)``.

    ``mode="silent_clamp"`` clamps into ``[0, 1)`` without reporting and
    ``mode="wide_band"`` projects with a ``1e-10`` band; both are mutations.
    """
    if mode == "silent_clamp":
        return min(max(f_conv, 0.0), 1.0 - EPS), 0, True
    band = 1.0e-10 if mode == "wide_band" else porosity_band(f0)
    if 0.0 <= f_conv < 1.0:
        return f_conv, 0, True
    if -band <= f_conv < 0.0:
        return 0.0, 1, True
    return f_conv, 0, False


def newton(
    mat, piece, *, evaluator=None, mut=frozenset(), enforce_signs=True, max_iter=60, tol=None
):
    """Bounded Newton with Armijo backtracking on ``||r||^2`` (spec § 5.5)."""
    if evaluator is None:

        def evaluator(zz):
            return gtn_eval(zz, mat, piece, mut)[:2]

    NEWTON_CALLS.append(1)
    z = np.concatenate([piece["sig_trial"], [0.0, 0.0, piece["f0"]]])
    band = porosity_band(piece["f0"])

    def admissible(zz):
        if not np.all(np.isfinite(zz)) or not (-band <= zz[8] < 1.0):
            return False
        return not (enforce_signs and (zz[6] < 0.0 or zz[7] < 0.0))

    for it in range(max_iter):
        res, jac = evaluator(z)
        r = scaled_residual(res, z, piece)
        if r.max() <= (TOL_ORACLE if tol is None else tol):
            return z, jac, it, True
        dz = np.linalg.solve(jac, -res)
        merit0 = float(r @ r)
        step = 1.0
        for _ in range(31):
            zc = z + step * dz
            if admissible(zc):
                rc = scaled_residual(evaluator(zc)[0], zc, piece)
                if np.all(np.isfinite(rc)) and float(rc @ rc) <= (1 - 2e-4 * step) * merit0:
                    z = zc
                    break
            step *= 0.5
        else:
            return z, jac, it, False
    return z, jac, max_iter, False


def make_hist(sig=None, alpha=0.25, f=0.02, alphadot=1.0e-3, chi_max=-1.0e30, isnuc=1):
    return {
        "sig": np.zeros(6) if sig is None else np.asarray(sig, dtype=float),
        "alpha": alpha,
        "f": f,
        "alphadot": alphadot,
        "chi_max": chi_max,
        "isnuc": isnuc,
        "W": 0.0,
        "T": 293.0,
        "material_failed": 0,
    }


TOL_R = 1.0e-10  # spec default scaled residual tolerance (f64)
TOL_ORACLE = 1.0e-13  # tighter oracle convergence so central differences stay clean
DEPS_REF = np.array([4.0e-3, -1.0e-3, 1.5e-3, 1.2e-3, 0.6e-3, -0.8e-3])


def integrate_step(
    mat, hist, deps, dt, *, mut=frozenset(), max_iter=60, tol_phi=1.0e-10, newton_tol=None
):
    """One constitutive step from committed ``hist``; returns ``(new_hist, out)``.

    The carrier is evaluated at ``hist["T"]`` throughout. With ``mat["heat"] = QT/(rho cp)``
    a plastic commit raises ``T`` by ``heat S Delta_alpha`` (spec § 4.4: the matrix work over
    the matrix heat capacity, i.e. ``heat Delta W / (1 - f_(n+1))``).
    """
    mat = dict(mat, T=hist["T"])
    k_op = mat["C"]
    sig_tr = hist["sig"] + k_op @ deps
    s_trial = static_yield(hist["alpha"], mat, reference_rate="reference_rate_gate" in mut)
    q_tr = criterion(sig_tr, hist["alpha"], mat["crit"])[0]
    p_tr = float(M_VEC @ sig_tr)
    phi_tr = phi_partials(q_tr, p_tr, s_trial, hist["f"], mat)["Phi"]
    s_n = committed_old_strength(hist["alpha"], hist["alphadot"], mat)
    chi0 = s_n + float(M_VEC @ hist["sig"])
    failure = (
        dict(hist),
        {"converged": 0, "Cep": np.zeros((6, 6)), "status": "numerical", "tangent_ok": 0},
    )

    def gate(new, chi):
        new["isnuc"] = 1 if chi > hist["chi_max"] else 0
        new["chi_max"] = max(hist["chi_max"], chi)

    if phi_tr <= tol_phi and "omitted_kkt" not in mut:
        new = dict(hist, sig=sig_tr, alphadot=0.0)
        gate(new, s_trial + p_tr)
        out = {"converged": 1, "Cep": k_op.copy(), "status": "elastic", "phi_trial": phi_tr}
        out.update(S_trial=s_trial, chi=s_trial + p_tr, lam=0.0, dalpha=0.0, tangent_ok=1)
        out.update(porosity_projected=0)
        return new, out

    piece = {
        "sig_trial": sig_tr,
        "alpha0": hist["alpha"],
        "f0": hist["f"],
        "chi0": chi0,
        "dt": dt,
        "isnuc": hist["isnuc"],
        "sig_ref": max(np.abs(sig_tr).max(), s_trial),
        "deps_norm": float(np.abs(deps).max()),
    }
    enforce = "omitted_kkt" not in mut
    z, jac, iters, ok = newton(
        mat, piece, mut=mut, enforce_signs=enforce, max_iter=max_iter, tol=newton_tol
    )
    if ok and "same_step_peak_gate" in mut:
        aux = gtn_eval(z, mat, piece, mut)[2]
        if aux["S"] + aux["p"] > hist["chi_max"]:
            piece = dict(piece, isnuc=1)
            z, jac, iters, ok = newton(mat, piece, mut=mut, max_iter=max_iter)
    if not ok and "last_iterate_commit" not in mut:
        return failure
    if enforce and ok and (z[6] <= 0.0 or z[7] <= 0.0):
        return failure
    if "tangent_replay" in mut:  # a second return solely for the tangent (forbidden)
        _, jac, _, _ = newton(mat, piece, mut=mut, max_iter=max_iter)
    rhs = np.vstack([k_op, np.zeros((3, 6))])
    dz = np.linalg.solve(jac, rhs)
    _, _, aux = gtn_eval(z, mat, piece, mut)
    mode = "silent_clamp" if "silent_porosity_clamp" in mut else "spec"
    f_commit, projected, f_ok = commit_porosity(z[8], hist["f"], mode=mode)
    if not f_ok:
        return failure
    new = dict(hist, sig=z[:6].copy(), alpha=hist["alpha"] + z[7], f=f_commit)
    new["alphadot"] = z[7] / dt
    new["W"] = hist["W"] + (1 - f_commit) * aux["S"] * z[7]
    if mat.get("heat", 0.0) > 0.0:
        new["T"] = hist["T"] + mat["heat"] * aux["S"] * z[7]
    chi = committed_old_strength(new["alpha"], new["alphadot"], mat) + float(M_VEC @ z[:6])
    gate(new, chi)
    stress_kink = (
        hist["isnuc"] == 1 and mat["fNs"] > 0.0 and abs(aux["D"]) <= TOL_R * piece["sig_ref"]
    )
    out = {
        "converged": 1,
        "status": "plastic",
        "Cep": dz[:6].copy(),
        "dz": dz,
        "z": z,
        "piece": piece,
        "aux": aux,
        "iters": iters,
        "lam": z[6],
        "dalpha": z[7],
        "chi": chi,
        "phi_trial": phi_tr,
        "S_trial": s_trial,
        "porosity_projected": projected,
        "tangent_ok": 0 if stress_kink else 1,
    }
    return new, out


# ---------------------------------------------------------------------------
# Reference cases
# ---------------------------------------------------------------------------
CASES = {
    "growth": ({"fNe": 0.0, "fNs": 0.0, "kw": 0.0}, {"isnuc": 0}),
    "strain_nucleation": ({"fNs": 0.0, "kw": 0.0}, {"isnuc": 0}),
    "coupled": ({}, {"isnuc": 1}),
    "coupled_post_fc": ({}, {"isnuc": 1, "f": 0.17}),
}


@functools.cache
def reference(case):
    mat_over, hist_over = CASES[case]
    mat = base_material(**mat_over)
    hist = make_hist(**hist_over)
    new, out = integrate_step(mat, hist, DEPS_REF, 1.0)
    assert out["status"] == "plastic" and out["converged"] == 1, case
    return mat, hist, new, out


def _rel_err(a, b, floor=0.0):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), floor))


def _fd_jacobian(fun, z, steps):
    cols = []
    for j, hj in enumerate(steps):
        e = np.zeros_like(z)
        e[j] = hj
        cols.append((fun(z + e) - fun(z - e)) / (2 * hj))
    return np.column_stack(cols)


def _perturbed_states(case, count=3, seed=7):
    mat, _hist, _new, out = reference(case)
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(count):
        z = out["z"] * (1.0 + 0.05 * rng.uniform(-1, 1, size=9))
        states.append(z)
    return mat, out["piece"], states


def _z_steps(z):
    scale = np.array([*([300.0] * 6), 0.1, 1.0e-3, 1.0e-2])
    return 1.0e-6 * np.maximum(np.abs(z), scale)


# ===========================================================================
# 1. Potential and parameters (spec § 3)
# ===========================================================================
@functools.lru_cache(maxsize=1)
def _symbolic_potential():
    q, p, s, f, q1, q2, fc, xk = sp.symbols("q p S f q1 q2 fc Xk", real=True)
    out = {}
    for branch, fstar in (("pre", f), ("post", fc + xk * (f - fc))):
        a = 3 * q2 * p / (2 * s)
        phi = (q / s) ** 2 + 2 * q1 * fstar * sp.cosh(a) - (1 + q1**2 * fstar**2)
        vars_ = {"q": q, "p": p, "S": s, "f": f}
        exprs = {"Phi": phi}
        for k1, v1 in vars_.items():
            exprs[k1] = sp.diff(phi, v1)
            for k2, v2 in vars_.items():
                key = k1 + k2
                if key in {"qq", "qp", "qS", "qf", "pp", "pS", "pf", "SS", "Sf", "ff"}:
                    exprs[key] = sp.diff(phi, v1, v2)
        out[branch] = {
            k: sp.lambdify((q, p, s, f, q1, q2, fc, xk), e, "numpy") for k, e in exprs.items()
        }
    return out


POTENTIAL_POINTS = [
    (420.0, 180.0, 380.0, 0.03),
    (250.0, -320.0, 410.0, 0.08),
    (510.0, 450.0, 395.0, 0.19),
    (80.0, 600.0, 350.0, 0.22),
]
PARTIAL_KEYS = ["Phi", "q", "p", "S", "f", "qq", "qp", "qS", "qf", "pp", "pS", "pf", "SS", "Sf"]


@pytest.mark.parametrize("point", POTENTIAL_POINTS)
def test_potential_partials_match_sympy(point):
    mat = base_material()
    q, p, s, f = point
    branch = "post" if f > mat["fc"] else "pre"
    sym = _symbolic_potential()[branch]
    tab = phi_partials(q, p, s, f, mat)
    args = (q, p, s, f, mat["q1"], mat["q2"], mat["fc"], xk_of(mat))
    for key in [*PARTIAL_KEYS, "ff"]:
        ref = float(sym[key](*args))
        assert tab[key] == pytest.approx(ref, rel=1e-10, abs=1e-12 * max(1.0, abs(ref))), key


@pytest.mark.parametrize("point", POTENTIAL_POINTS)
def test_potential_partials_match_central_differences(point):
    mat = base_material()
    base = np.array(point, dtype=float)
    names = ["q", "p", "S", "f"]
    steps = np.array([1e-4 * base[0], 1e-4 * max(abs(base[1]), 1.0), 1e-4 * base[2], 1e-7])
    tab = phi_partials(*base, mat)

    def grad(x):
        d = phi_partials(*x, mat)
        return np.array([d["q"], d["p"], d["S"], d["f"]])

    for j, name in enumerate(names):
        e = np.zeros(4)
        e[j] = steps[j]
        dphi = (phi_partials(*(base + e), mat)["Phi"] - phi_partials(*(base - e), mat)["Phi"]) / (
            2 * steps[j]
        )
        assert tab[name] == pytest.approx(dphi, rel=1e-6, abs=1e-9)
        dgrad = (grad(base + e) - grad(base - e)) / (2 * steps[j])
        second = [tab[k] for k in ("qq", "qp", "qS", "qf")] if name == "q" else None
        if name == "p":
            second = [tab["qp"], tab["pp"], tab["pS"], tab["pf"]]
        if name == "S":
            second = [tab["qS"], tab["pS"], tab["SS"], tab["Sf"]]
        if name == "f":
            second = [tab["qf"], tab["pf"], tab["Sf"], tab["ff"]]
        np.testing.assert_allclose(second, dgrad, rtol=1e-6, atol=1e-9)


# ===========================================================================
# 2. Conventions: Pattern-1 lift, G metric, criterion gradient/Hessian (spec § 2)
# ===========================================================================
def _stiffness_tensor_from_pattern1(c_voigt):
    """Fourth-order tensor from a Pattern-1 matrix (engineering shear columns)."""
    c4 = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_PAIRS):
        for b, (k, l_) in enumerate(_PAIRS):
            for ii, jj in {(i, j), (j, i)}:
                for kk, ll in {(k, l_), (l_, k)}:
                    c4[ii, jj, kk, ll] = c_voigt[a, b]
    return c4


def test_pattern1_lift_and_metric_contraction():
    rng = np.random.default_rng(3)
    c4 = _stiffness_tensor_from_pattern1(C_VOIGT)
    for _ in range(3):
        eps_raw = rng.normal(size=6) * 1e-3
        sig_tensor = np.einsum("ijkl,kl->ij", c4, to_tensor(eps_raw))
        np.testing.assert_allclose(C_RAW @ eps_raw, to_raw(sig_tensor), rtol=1e-12)
        a, b = rng.normal(size=6), rng.normal(size=6)
        full = float(np.tensordot(to_tensor(a), to_tensor(b)))
        assert contract(a, b) == pytest.approx(full, rel=1e-13)
        # mutations
        direct = C_VOIGT @ eps_raw
        assert _rel_err(direct, to_raw(sig_tensor)) > 1e-3  # direct Pattern-1 contraction
        assert abs(contract(a, b, np.eye(6)) - full) > 1e-6 * abs(full) + 1e-9  # omitted G
        half = np.diag([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        double = np.diag([1.0, 1.0, 1.0, 4.0, 4.0, 4.0])
        assert abs(contract(a, b, half) - full) > 1e-6 * abs(full) + 1e-9
        assert abs(contract(a, b, double) - full) > 1e-6 * abs(full) + 1e-9
    # energy symmetry is a property of G C_raw, not of C_raw
    np.testing.assert_allclose(G @ C_RAW, (G @ C_RAW).T, rtol=1e-13)
    assert np.max(np.abs(C_RAW - C_RAW.T)) > 1e3
    # rotations preserve the G contraction
    t = raw_rotation(rotation_matrix([1, 2, 3], 0.7))
    np.testing.assert_allclose(t.T @ G @ t, G, atol=1e-13)


def test_criterion_tensor_gradient_and_raw_hessian_conventions():
    rng = np.random.default_rng(11)
    sig = rng.normal(size=6) * 200.0
    alpha = 0.2
    q, n, hn, q_a, n_a = criterion(sig, alpha, CRIT_HILL)
    h = 1e-4

    def qf(x, al=alpha):
        return criterion(x, al, CRIT_HILL)[0]

    grad_raw = np.array([(qf(sig + h * e) - qf(sig - h * e)) / (2 * h) for e in np.eye(6)])
    np.testing.assert_allclose(n, grad_raw / G_DIAG, rtol=1e-8)  # tensor gradient
    assert _rel_err(n, grad_raw) > 1e-2  # raw gradient != tensor gradient (half shear)
    hfd = np.column_stack(
        [
            (
                criterion(sig + h * e, alpha, CRIT_HILL)[1]
                - criterion(sig - h * e, alpha, CRIT_HILL)[1]
            )
            / (2 * h)
            for e in np.eye(6)
        ]
    )
    np.testing.assert_allclose(hn, hfd, rtol=1e-6, atol=1e-12)
    assert contract(sig, n) == pytest.approx(q, rel=1e-13)  # Euler
    assert abs(float(DELTA @ n)) < 1e-14  # pressure insensitive
    np.testing.assert_allclose(G @ hn, (G @ hn).T, atol=1e-15)
    hsym = 0.5 * (hn + hn.T)
    assert _rel_err(hsym, hfd) > 1e-3  # Hessian symmetrization detected
    ha = 1e-6
    np.testing.assert_allclose(
        q_a, (qf(sig, alpha + ha) - qf(sig, alpha - ha)) / (2 * ha), rtol=1e-7
    )
    na_fd = (
        criterion(sig, alpha + ha, CRIT_HILL)[1] - criterion(sig, alpha - ha, CRIT_HILL)[1]
    ) / (2 * ha)
    np.testing.assert_allclose(n_a, na_fd, rtol=1e-6, atol=1e-12)


def test_strength_differential_is_intrinsic_and_symmetrizing_removes_it():
    uni = np.array([1.0, 0, 0, 0, 0, 0])
    qt = criterion(uni, 0.0, CRIT_HILL)[0]
    qc = criterion(-uni, 0.0, CRIT_HILL)[0]
    r = math.sqrt(HILL_P0[0, 0])
    assert qt / qc == pytest.approx((r + 0.08) / (r - 0.08), rel=1e-12)
    sym = 0.5 * (qt + qc)
    assert abs(sym - qt) > 1e-3 * qt  # removed strength differential detected


# ===========================================================================
# 3. Residual and Jacobian (spec § 5.2, § 6)
# ===========================================================================
@pytest.mark.parametrize("case", ["coupled", "coupled_post_fc"])
def test_residual_and_jacobian_match_sympy(case):
    mat, piece, states = _perturbed_states(case)
    for z in states:
        r_tab, j_tab, _ = gtn_eval(z, mat, piece)
        r_sym, j_sym = sym_eval(z, mat, piece)
        scale_r = np.array([*([piece["sig_ref"]] * 6), 1.0, piece["sig_ref"] * 1e-3, 1.0])
        np.testing.assert_allclose(r_tab / scale_r, r_sym / scale_r, rtol=1e-10, atol=1e-12)
        row_scale = np.max(np.abs(j_sym), axis=1, keepdims=True)
        np.testing.assert_allclose(j_tab, j_sym, rtol=1e-10, atol=1e-10 * 1.0)
        assert np.max(np.abs(j_tab - j_sym) / row_scale) < 1e-10


@pytest.mark.parametrize("case", ["coupled", "coupled_post_fc"])
def test_jacobian_matches_central_differences_in_every_unknown(case):
    mat, piece, states = _perturbed_states(case, count=2, seed=13)
    for z in states:
        _, j_tab, _ = gtn_eval(z, mat, piece)
        j_fd = _fd_jacobian(lambda zz: gtn_eval(zz, mat, piece)[0], z, _z_steps(z))
        row_scale = np.max(np.abs(j_fd), axis=1, keepdims=True)
        err = np.abs(j_tab - j_fd) / row_scale
        assert err.max() < 1e-6, np.unravel_index(err.argmax(), err.shape)


@pytest.mark.parametrize(
    "mutation, column",
    [("missing_rate_derivative", 7), ("hessian_symmetrization", slice(0, 6))],
)
def test_jacobian_mutations_are_detected_by_finite_differences(mutation, column):
    mat, piece, states = _perturbed_states("coupled", count=1, seed=5)
    z = states[0]
    _, j_mut, _ = gtn_eval(z, mat, piece, frozenset({mutation}))
    _, j_ok, _ = gtn_eval(z, mat, piece)
    j_fd = _fd_jacobian(lambda zz: gtn_eval(zz, mat, piece)[0], z, _z_steps(z))
    row_scale = np.max(np.abs(j_fd), axis=1, keepdims=True)
    err_mut = (np.abs(j_mut - j_fd) / row_scale)[:, column].max()
    err_ok = (np.abs(j_ok - j_fd) / row_scale)[:, column].max()
    assert err_ok < 1e-6
    assert err_mut > 1e-5 and err_mut > 100 * err_ok


def test_partial_pressure_sign_substitution_is_detected():
    """``p_c = -p`` inside the partials but ``dp/dsigma = +m`` kept: N is no longer dPhi/dsigma."""
    mat, piece, states = _perturbed_states("coupled", count=1, seed=17)
    z = states[0]
    sig, f = z[:6], z[8]
    alpha = piece["alpha0"] + z[7]
    s_val = strength(alpha, z[7] / piece["dt"], mat)[0]

    def phi_of(x):
        q = criterion(x, alpha, mat["crit"])[0]
        return phi_partials(q, float(M_VEC @ x), s_val, f, mat)["Phi"]

    h = 1e-3
    grad_t = np.array([(phi_of(sig + h * e) - phi_of(sig - h * e)) / (2 * h) for e in np.eye(6)])
    q, n = criterion(sig, alpha, mat["crit"])[:2]
    p = float(M_VEC @ sig)
    for sign, expect_match in ((1.0, True), (-1.0, False)):
        ph = phi_partials(q, p, s_val, f, mat, pressure_sign=sign)
        n_vec = ph["q"] * n + ph["p"] * M_VEC
        assert (_rel_err(G @ n_vec, grad_t) < 1e-6) == expect_match


# ===========================================================================
# 4. Reference returns, KKT, identities (spec § 5)
# ===========================================================================
@pytest.mark.parametrize("case", ["growth", "strain_nucleation", "coupled", "coupled_post_fc"])
def test_reference_return_independent_roots_and_identities(case):
    mat, hist, new, out = reference(case)
    piece, z = out["piece"], out["z"]

    def sym_evaluator(zz):
        return sym_eval(zz, mat, piece)

    z_sym, _, _, ok = newton(mat, piece, evaluator=sym_evaluator)
    assert ok
    np.testing.assert_allclose(z_sym[:6], z[:6], rtol=1e-9, atol=1e-9 * piece["sig_ref"])
    np.testing.assert_allclose(z_sym[6:], z[6:], rtol=1e-9, atol=1e-14)
    r_sym, _ = sym_eval(z, mat, piece)
    assert scaled_residual(r_sym, z, piece).max() < 1e-11

    aux = out["aux"]
    lam, da, f = z[6], z[7], z[8]
    assert lam > 0 and da > 0  # KKT: plastic commit with positive multiplier
    assert abs(aux["ph"]["Phi"]) < 1e-12
    # work identity sigma:N = Phi_q q + Phi_p p, and the matrix work closure
    ph = aux["ph"]
    assert aux["psi"] == pytest.approx(ph["q"] * aux["q"] + ph["p"] * aux["p"], rel=1e-12)
    assert (1 - f) * aux["S"] * da == pytest.approx(lam * aux["psi"], rel=1e-11)
    assert new["W"] == pytest.approx(contract(z[:6], lam * aux["N"]), rel=1e-11)
    # hardening / rate closure: S = R H(alphadot) Q with alphadot = Delta alpha / dt
    assert new["alphadot"] == pytest.approx(da / 1.0, rel=1e-15)
    hr = (1.0 + new["alphadot"] / mat["edot0"]) ** mat["m"]
    assert aux["S"] == pytest.approx(
        mat["ws"] * (mat["S0"] + mat["h"] * new["alpha"]) * hr, rel=1e-13
    )
    # term-by-term porosity balance
    terms = aux["terms"]
    assert f - hist["f"] == pytest.approx(sum(terms.values()), rel=1e-11, abs=1e-15)
    assert aux["tau"] == pytest.approx(ph["p"], rel=1e-11)  # delta^T n = 0
    assert terms["growth"] == pytest.approx((1 - f) * lam * ph["p"], rel=1e-11)
    if case == "growth":
        assert terms["strain"] == terms["stress"] == terms["shear"] == 0.0
    if case == "strain_nucleation":
        assert terms["strain"] > 0 and terms["stress"] == 0.0 and terms["shear"] == 0.0
    if case.startswith("coupled"):
        assert all(abs(v) > 0 for v in terms.values())


@pytest.mark.parametrize("case", ["growth", "coupled"])
def test_cep_matches_central_differences_of_reintegrated_step(case):
    mat, hist, _new, out = reference(case)
    cep = out["Cep"]
    h = 1e-7
    fd = np.zeros((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        sp_ = integrate_step(mat, hist, DEPS_REF + e, 1.0)
        sm_ = integrate_step(mat, hist, DEPS_REF - e, 1.0)
        assert sp_[1]["status"] == sm_[1]["status"] == "plastic"
        fd[:, j] = (sp_[0]["sig"] - sm_[0]["sig"]) / (2 * h)
    scale = np.max(np.abs(fd))
    err_ok = np.max(np.abs(cep - fd)) / scale
    assert err_ok < 1e-6
    gc = G @ cep
    asym = np.max(np.abs(gc - gc.T)) / np.max(np.abs(gc))
    assert asym > 1e-4  # exact tangent is unsymmetric in the metric
    sym = np.linalg.solve(G, 0.5 * (gc + gc.T))
    err_sym = np.max(np.abs(sym - fd)) / scale
    assert err_sym > 100 * err_ok  # exact-tangent symmetrization detected


# ===========================================================================
# 5. Defect A: elastic-trial strength (spec § 4.3)
# ===========================================================================
@pytest.mark.parametrize(
    "card, expect_h0_gt_1",
    [
        ({"m": 0.05}, False),  # zero floor: H(0) = 1
        ({"m": 0.0}, False),  # H == 1
        ({"m": 0.05, "floor": 1.0e-3}, True),  # rate_floor = edot0, m > 0: H(0) = 2^m
    ],
)
def test_defect_a_trial_strength_equals_reconstructed_history(card, expect_h0_gt_1):
    mat = base_material(**card)
    h0 = rate_factor(0.0, mat)[0]
    assert (h0 > 1.0) == expect_h0_gt_1
    hist = make_hist(alpha=0.1, alphadot=5.0e-4, chi_max=-1e30)
    new, out = integrate_step(mat, hist, 0.05 * DEPS_REF, 1.0)
    assert out["status"] == "elastic" and new["alphadot"] == 0.0
    # eval_components-style path (R, H, Q formed separately, (R H) Q), not static_yield
    s_reconstructed = strength(new["alpha"], new["alphadot"], mat)[0]
    p_new = float(M_VEC @ new["sig"])
    # invariant: classification strength == strength reconstructed from history
    assert out["S_trial"] == s_reconstructed
    assert out["chi"] == s_reconstructed + p_new
    assert new["chi_max"] == out["chi"]
    # mutation: reference-rate gate R Q (H omitted)
    ref_rate = static_yield(hist["alpha"], mat, reference_rate=True)
    if expect_h0_gt_1:
        assert abs(ref_rate - s_reconstructed) > 1e-3 * s_reconstructed  # detected
    else:
        assert ref_rate == s_reconstructed  # H(0) = 1: both readings coincide


# ===========================================================================
# 6. Defect B: earliest-crossing failure localization (spec § 10.5)
# ===========================================================================
FAILURE_RESIDUAL_TOL = 10.0 * TOL_R  # config key failure_residual_tol (default)
FAILURE_FRACTION_TOL = 1.0e-8  # config key failure_fraction_tol (default)


def localize_failure(
    probe,
    f_n,
    ff,
    *,
    k_cells=8,
    partition=None,
    plain=False,
    best_anywhere=False,
    max_iter=64,
    failure_residual_tol=FAILURE_RESIDUAL_TOL,
    failure_fraction_tol=FAILURE_FRACTION_TOL,
    amplification=1.0,
):
    """Spec § 10.5 forward march + midpoint bisection.

    Returns ``(status, beta_best, f_best, info)``; ``info`` carries the ordered
    probe log, the selected cell and the bisection count. ``plain=True`` brackets
    ``[0, 1]`` directly and ``best_anywhere=True`` picks ``beta_best`` among all
    probes; both are mutations.
    """
    # spec § 10.5: the probe's f error (~ tol_R) is amplified by Xk on the
    # accelerated fstar branch, hence the max(1, Xk) factor
    tol_f = max(failure_residual_tol * max(1.0, amplification), 32 * EPS * max(1.0, ff))
    tol_beta = max(failure_fraction_tol, 32 * EPS)
    log = []

    def run(beta):
        log.append(beta)
        return probe(beta)

    info = {"log": log, "cell": None, "bisections": 0, "tol_f": tol_f}
    probes = [(0.0, f_n - ff)]
    if plain:
        ok, f1 = run(1.0)
        if not ok:
            return "numerical", None, None, info
        lo, glo, hi, ghi = 0.0, f_n - ff, 1.0, f1 - ff
        probes.append((1.0, ghi))
    else:
        betas = partition or [i / k_cells for i in range(k_cells + 1)]
        assert betas[0] == 0.0 and betas[-1] == 1.0 and all(np.diff(betas) > 0)
        lo, glo = 0.0, f_n - ff
        bracket = None
        for b in betas[1:]:
            ok, fb = run(b)
            if not ok:
                return "numerical", None, None, info
            probes.append((b, fb - ff))
            if glo < 0.0 <= fb - ff:
                bracket = (lo, glo, b, fb - ff)
                break
            lo, glo = b, fb - ff
        if bracket is None:
            return "not_triggered", None, None, info
        lo, glo, hi, ghi = bracket
        if best_anywhere:
            ok, f1 = run(1.0)
            probes.append((1.0, f1 - ff))
    info["cell"] = (lo, hi)
    cell = [(lo, glo), (hi, ghi)]
    for it in range(max_iter + 1):
        pool = probes if best_anywhere else cell
        b_best, g_best = min(pool, key=lambda t: abs(t[1]))
        if abs(g_best) <= tol_f and (hi - lo) <= tol_beta * max(1.0, abs(hi)):
            info["bisections"] = it
            return "physical_failure", b_best, g_best + ff, info
        if it == max_iter:
            break
        mid = lo + 0.5 * (hi - lo)
        ok, fm = run(mid)
        if not ok:
            return "numerical", None, None, info
        gm = fm - ff
        cell.append((mid, gm))
        probes.append((mid, gm))
        if gm < 0.0:
            lo, glo = mid, gm
        else:
            hi, ghi = mid, gm
    return "numerical", None, None, info


def step_with_failure(
    mat, hist, deps, dt, *, threshold=None, probe_max_iter=60, newton_tol=TOL_R, **loc_kw
):
    """Spec § 10.5 driver on ``g(beta) = fstar(beta) - fstar_fail``.

    Every return (full step and probes) is converged to ``newton_tol`` (default the
    spec's ``tol_R``). Localization is entered on a converged full step that reaches
    ``fstar_fail`` and on a full step that does not converge (deviation F).
    ``threshold`` overrides the configured ``fstar_fail`` with an undeclared value
    (the hidden-threshold mutation).
    """
    target = fstar_fail_of(mat) if threshold is None else threshold
    fs_n = fstar_of(hist["f"], mat)[0]
    if hist["material_failed"] == 0 and fs_n >= target:  # spec § 10.0 entry check
        return dict(hist), {"converged": 0, "status": "inadmissible_input"}
    kw = {"max_iter": probe_max_iter, "newton_tol": newton_tol}
    new, out = integrate_step(mat, hist, deps, dt, **kw)
    full_failed = out["converged"] == 0
    if not full_failed and fstar_of(new["f"], mat)[0] < target:
        return new, dict(out, material_failed=0)
    results = {}

    def probe(beta):
        res = integrate_step(mat, hist, beta * deps, beta * dt, **kw)
        results[beta] = res
        return res[1]["converged"] == 1, fstar_of(res[0]["f"], mat)[0]

    loc_kw.setdefault("amplification", xk_of(mat))
    status, beta, fs_best, info = localize_failure(probe, fs_n, target, **loc_kw)
    if status != "physical_failure":
        return dict(hist), {
            "converged": 0,
            "status": "numerical",
            "Cep": np.zeros((6, 6)),
            "full_failed": full_failed,
            "info": info,
        }
    b_new, b_out = results[beta]
    committed = dict(  # the probe's own converged f and heated T: no projection
        b_new,
        chi_max=hist["chi_max"],
        isnuc=hist["isnuc"],
        material_failed=1,
    )
    out_f = {
        "converged": 1,
        "status": "physical_failure",
        "material_failed": 1,
        "tangent_ok": 0,
        "Cep": np.zeros((6, 6)),
        "beta": beta,
        "fstar_probe": fs_best,
        "full_failed": full_failed,
        "probe_out": b_out,
        "info": info,
    }
    return committed, out_f


def _poly_probe(roots, ff=0.25, scale=1.0, fail_at=None):
    def probe(beta):
        if fail_at is not None and abs(beta - fail_at) < 1e-12:
            return False, None
        g = scale
        for r in roots:
            g *= beta - r
        return True, ff + g

    return probe


BETA_TOL = 2.0e-8  # |beta_best - root| bound implied by failure_fraction_tol / residual tol


def test_defect_b_forward_march_finds_earliest_crossing_plain_bracket_does_not():
    ff = 0.25
    probe = _poly_probe([0.2, 0.4, 0.8], ff=ff)
    f_n = probe(0.0)[1]
    assert f_n < ff and probe(1.0)[1] >= ff
    status, beta, f_star, info = localize_failure(probe, f_n, ff)
    assert status == "physical_failure" and info["bisections"] <= 64
    assert beta == pytest.approx(0.2, abs=BETA_TOL)
    assert abs(f_star - ff) <= FAILURE_RESIDUAL_TOL
    # no probe beyond the selected cell [0.125, 0.25]
    assert info["cell"] == (0.125, 0.25) and max(info["log"]) == 0.25
    status_p, beta_p, _, _ = localize_failure(probe, f_n, ff, plain=True)
    assert status_p == "physical_failure"
    assert abs(beta_p - beta) > 0.5  # plain bracket commits the later root 0.8: detected
    assert beta_p == pytest.approx(0.8, abs=BETA_TOL)


def test_defect_b_geometric_partition():
    ff = 0.25
    probe = _poly_probe([0.2, 0.4, 0.8], ff=ff)
    part = [0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0]
    status, beta, _, info = localize_failure(probe, probe(0.0)[1], ff, partition=part)
    assert status == "physical_failure" and beta == pytest.approx(0.2, abs=BETA_TOL)
    assert info["cell"] == (0.125, 0.25) and max(info["log"]) == 0.25
    assert info["log"][:5] == part[1:6]  # ordered march, stopped at the first crossing


def test_defect_b_beta_best_is_restricted_to_selected_cell():
    ff = 0.25
    probe = _poly_probe([0.2, 0.4, 1.0], ff=ff)  # later root exactly at the full step
    f_n = probe(0.0)[1]
    status, beta, _, _ = localize_failure(probe, f_n, ff)
    assert status == "physical_failure" and beta == pytest.approx(0.2, abs=BETA_TOL)
    _, beta_m, _, _ = localize_failure(probe, f_n, ff, best_anywhere=True)
    assert abs(beta_m - beta) > 0.5 and beta_m == 1.0  # later crossing committed: detected


def test_defect_b_documented_partition_limitation_is_bounded_by_k():
    ff = 0.25
    probe = _poly_probe([0.30, 0.32, 0.9], ff=ff)
    f_n = probe(0.0)[1]
    assert f_n < ff and probe(0.31)[1] > ff and probe(1.0)[1] > ff
    _, beta8, _, _ = localize_failure(probe, f_n, ff, k_cells=8)
    assert beta8 == pytest.approx(0.9, abs=BETA_TOL)  # sub-cell excursion missed (documented)
    _, beta64, _, _ = localize_failure(probe, f_n, ff, k_cells=64)
    assert beta64 == pytest.approx(0.30, abs=BETA_TOL)  # finer partition resolves it


def test_defect_b_nonconverged_probe_is_numerical_failure():
    ff = 0.25
    probe = _poly_probe([0.2, 0.4, 0.8], ff=ff, fail_at=0.125)
    status, _, _, _ = localize_failure(probe, probe(0.0)[1], ff)
    assert status == "numerical"


FAIL_MAT_OVER = {"fNe": 0.0, "fNs": 0.0, "kw": 0.0, "ff": 0.22}
FAIL_DEPS = 16.0e-3 * np.array([1.0, 1.0, 1.0, 0.2, 0.0, 0.0])


def test_physical_failure_localized_with_real_gtn_probe_and_commit_clause():
    mat = base_material(**FAIL_MAT_OVER)
    fsf = fstar_fail_of(mat)
    hist = make_hist(f=0.19, isnuc=0, chi_max=500.0, alphadot=2e-3)
    hist["W"] = 7.0
    full_new, full_out = integrate_step(mat, hist, FAIL_DEPS, 1.0)
    assert full_out["status"] == "plastic"
    assert fstar_of(hist["f"], mat)[0] < fsf <= fstar_of(full_new["f"], mat)[0]  # trigger
    # decided defaults; every return converged only to the spec's tol_R
    new, out = step_with_failure(mat, hist, FAIL_DEPS, 1.0)
    info = out["info"]
    assert info["tol_f"] == pytest.approx(FAILURE_RESIDUAL_TOL * xk_of(mat), rel=1e-15)
    assert out["status"] == "physical_failure" and info["bisections"] <= 64
    lo, hi = info["cell"]
    assert hi - lo <= 1.0 / 8 + 1e-15
    assert max(info["log"]) == hi  # no probe beyond the first crossing cell
    assert len(info["log"]) == round(hi * 8) + info["bisections"]
    assert abs(out["fstar_probe"] - fsf) <= info["tol_f"]
    assert lo <= out["beta"] <= hi
    probe_out = out["probe_out"]
    assert probe_out["iters"] <= 30  # finite lambda: ordinary convergence at the boundary
    assert np.abs(new["sig"]).max() > 1.0  # boundary state carries finite stress
    # commit clause (spec § 10.5): own converged f, frozen detector history
    assert new["f"] == probe_out["z"][8] and new["f"] < mat["ff"]
    assert new["material_failed"] == 1
    assert new["chi_max"] == hist["chi_max"] and new["isnuc"] == hist["isnuc"]
    assert new["T"] == hist["T"]
    w_probe = (1 - probe_out["z"][8]) * probe_out["aux"]["S"] * probe_out["dalpha"]
    assert new["W"] == pytest.approx(hist["W"] + w_probe, rel=1e-12)
    assert new["alphadot"] == pytest.approx(probe_out["dalpha"] / out["beta"], rel=1e-14)
    assert out["tangent_ok"] == 0 and not np.any(out["Cep"])
    assert _rel_err(new["sig"], full_new["sig"]) > 0.1  # overshooting candidate not committed


def test_nonconverged_full_step_still_localizes_physical_failure():
    """Deviation F: a step that jumps past coalescence fails as a whole yet localizes."""
    mat = base_material(**FAIL_MAT_OVER)
    hist = make_hist(f=0.19, isnuc=0, chi_max=500.0, alphadot=2e-3)
    deps, dt = 2.0 * FAIL_DEPS, 2.0
    _, full = integrate_step(mat, hist, deps, dt, newton_tol=TOL_R)
    assert full["converged"] == 0  # the full step cannot converge
    new, out = step_with_failure(mat, hist, deps, dt)
    info = out["info"]
    assert out["status"] == "physical_failure" and out["full_failed"]
    assert info["bisections"] <= 64 and max(info["log"]) == info["cell"][1] < 1.0
    assert abs(out["fstar_probe"] - fstar_fail_of(mat)) <= info["tol_f"]
    assert new["material_failed"] == 1 and np.abs(new["sig"]).max() > 1.0
    # a non-converging full step without any crossing remains a numerical failure (one
    # Newton iteration cannot converge this 10 % overstress)
    card = base_material(m=0.05, fNe=0.0, fNs=0.0, kw=0.0)
    h2 = make_hist(alpha=0.1, f=0.02)
    q_dir = criterion(C_RAW @ DEPS_REF, h2["alpha"], CRIT_HILL)[0]
    deps2 = DEPS_REF * 1.1 * static_yield(h2["alpha"], card) / q_dir
    _, out2 = step_with_failure(card, h2, deps2, 1.0, probe_max_iter=1)
    assert out2["status"] == "numerical" and out2["full_failed"]


def test_sympy_residual_and_jacobian_at_negative_stress_nucleation_driver():
    mat, start, deps = _unloading_case()
    _, out = integrate_step(mat, start, deps, 1.0)
    assert out["aux"]["D"] < -100.0 and out["aux"]["B"] > 1e-6
    piece = out["piece"]
    for z in (out["z"], out["z"] * (1.0 + 1e-3 * np.arange(1, 10))):
        r_tab, j_tab, aux = gtn_eval(z, mat, piece)
        assert aux["D"] < 0.0
        r_sym, j_sym = sym_eval(z, mat, piece)
        scale_r = np.array([*([piece["sig_ref"]] * 6), 1.0, piece["sig_ref"] * 1e-3, 1.0])
        np.testing.assert_allclose(r_tab / scale_r, r_sym / scale_r, rtol=1e-10, atol=1e-12)
        row_scale = np.max(np.abs(j_sym), axis=1, keepdims=True)
        assert np.max(np.abs(j_tab - j_sym) / row_scale) < 1e-10
        assert j_tab[8, 7] == pytest.approx(j_sym[8, 7], rel=1e-10)  # no B' D or B leak


def test_failure_probe_uses_fraction_scaled_time():
    mat, hist, _new, _out = reference("coupled")
    beta = 0.5
    new_b, out_b = integrate_step(mat, hist, beta * DEPS_REF, beta * 1.0)
    assert out_b["status"] == "plastic"
    rate = out_b["dalpha"] / (beta * 1.0)
    s_expected = strength(new_b["alpha"], rate, mat)[0]
    assert out_b["aux"]["S"] == pytest.approx(s_expected, rel=1e-13)
    _, out_m = integrate_step(mat, hist, beta * DEPS_REF, 1.0)  # full-step dt mutation
    assert abs(out_m["dalpha"] - out_b["dalpha"]) > 1e-6 * out_b["dalpha"]  # detected


# ===========================================================================
# 7. Nucleation history, lag, atomic failure (spec § 5.4, § 10)
# ===========================================================================


@pytest.mark.parametrize(
    "mutation",
    [
        "wrong_loading_S_minus_p",
        "lagged_strain_nucleation",
        "lagged_S",
        "lagged_B",
        "removed_strength_differential",
        "j2_replacement",
    ],
)
def test_solved_step_mutations_are_detected_with_margin(mutation):
    mat, hist, new, out = reference("coupled")
    new_m, out_m = integrate_step(mat, hist, DEPS_REF, 1.0, mut=frozenset({mutation}))
    assert out_m["status"] == "plastic"
    d_sig = _rel_err(new_m["sig"], new["sig"])
    d_f = abs(new_m["f"] - new["f"]) / new["f"]
    # oracle noise is ~1e-15; require a 1e6-fold margin over it in sigma or f
    assert max(d_sig, d_f) > 1e-6, (mutation, d_sig, d_f)
    r_true = gtn_eval(out_m["z"], mat, out["piece"])[0]
    assert scaled_residual(r_true, out_m["z"], out["piece"]).max() > 1e4 * TOL_ORACLE


@pytest.mark.parametrize("mutation", ["omitted_G", "half_shear", "double_shear"])
def test_metric_and_shear_factor_mutations_inside_the_return(mutation):
    mat, piece, states = _perturbed_states("coupled", count=1, seed=29)
    z = states[0]
    mut = frozenset({mutation})
    _, j_ok, aux_ok = gtn_eval(z, mat, piece)
    _, j_m, aux_m = gtn_eval(z, mat, piece, mut)
    # Phi_sigma row: tabulated N^T G against central differences of Phi itself
    fd = _fd_jacobian(lambda zz: gtn_eval(zz, mat, piece)[0], z, _z_steps(z))[6, :6]
    scale = np.max(np.abs(fd))
    err_ok = np.max(np.abs(j_ok[6, :6] - fd)) / scale
    err_m = np.max(np.abs(j_m[6, :6] - fd)) / scale
    assert err_ok < 1e-7 and err_m > 1e-2 and err_m > 1e4 * err_ok
    # the work contraction psi = sigma : N no longer matches Phi_q q + Phi_p p
    ph = aux_ok["ph"]
    ident = ph["q"] * aux_ok["q"] + ph["p"] * aux_ok["p"]
    assert abs(aux_ok["psi"] - ident) < 1e-12 * abs(ident)
    assert abs(aux_m["psi"] - ident) > 1e-3 * abs(ident)


def test_tangent_replay_and_last_iterate_commit_are_detected():
    mat, hist, _new, _out = reference("coupled")
    NEWTON_CALLS.clear()
    integrate_step(mat, hist, DEPS_REF, 1.0)
    assert len(NEWTON_CALLS) == 1  # tangent from the converged factorization
    NEWTON_CALLS.clear()
    integrate_step(mat, hist, DEPS_REF, 1.0, mut=frozenset({"tangent_replay"}))
    assert len(NEWTON_CALLS) == 2  # a second return for the tangent: detected
    _, fail = integrate_step(mat, hist, DEPS_REF, 1.0, max_iter=1)
    assert fail["converged"] == 0
    _, out_m = integrate_step(
        mat, hist, DEPS_REF, 1.0, max_iter=1, mut=frozenset({"last_iterate_commit"})
    )
    r = gtn_eval(out_m["z"], mat, out_m["piece"])[0]
    assert scaled_residual(r, out_m["z"], out_m["piece"]).max() > 1e3 * TOL_R  # detected


def test_porosity_commit_rejects_out_of_band_roots_and_detects_clamp_mutations():
    """In-band projection on a virgin step is covered against the device in the return tests."""
    f_bad, band = -5.0e-11, porosity_band(0.0)
    assert -f_bad > 1e3 * band
    assert commit_porosity(f_bad, 0.0)[2] is False
    f_c, flag, ok = commit_porosity(f_bad, 0.0, mode="silent_clamp")
    assert ok and flag == 0 and f_c == 0.0  # silently clamped: balance broken by 5e-11
    assert abs(f_c - f_bad) > 1e3 * band
    _, flag_w, ok_w = commit_porosity(f_bad, 0.0, mode="wide_band")
    assert ok_w and flag_w == 1  # a 1e-10 band accepts what the spec rejects: detected


def _unloading_case():
    """Plastic step with isnuc_n = 1 and a negative stress-nucleation driver D."""
    _, _, new, _ = reference("coupled")
    start = dict(new, f=0.0, isnuc=1)  # void-free point after a stress peak
    deps = np.array([-0.3e-3, -0.3e-3, -0.3e-3, 4.0e-3, 0.0, 0.0])
    return base_material(fNe=0.0), start, deps  # stress nucleation is the only source


def test_dissipation_sign_makes_delta_alpha_positive():
    mat = base_material()
    rng = np.random.default_rng(31)
    for _ in range(200):
        q, s_val = rng.uniform(0, 600), rng.uniform(100, 600)
        p, f = rng.uniform(-900, 900), rng.uniform(0, 0.24)
        ph = phi_partials(q, p, s_val, f, mat)
        assert ph["q"] * q >= 0.0 and ph["p"] * p >= 0.0  # sigma:N = Phi_q q + Phi_p p >= 0
    for case in ("growth", "coupled"):
        _, _, _, out = reference(case)
        assert out["aux"]["psi"] > 0.0 and out["dalpha"] > 0.0


def test_strong_rate_sensitivity_large_overstress_converges():
    """The rate factor (1 + x)^m has a finite slope at zero rate, so the return from a zero
    increment converges on this card (dt edot0 = 1e-3)."""
    mat = base_material(m=0.05, fNe=0.0, fNs=0.0, kw=0.0)
    hist = make_hist(alpha=0.1, f=0.02)
    s_zero = static_yield(hist["alpha"], mat)
    q_dir = criterion(C_RAW @ DEPS_REF, hist["alpha"], CRIT_HILL)[0]
    deps = DEPS_REF * 1.1 * s_zero / q_dir  # about 10 % overstress
    _, out = integrate_step(mat, hist, deps, 1.0)
    assert out["converged"] == 1 and out["status"] == "plastic"


# ===========================================================================
# 8. Knot policy primitives (spec § 8)
# ===========================================================================
KNOTS = [0.1, 0.2, 0.3]


def forward_ceiling(alpha, knots=KNOTS, *, left=False):
    """Segment index and ceiling for committed ``alpha`` (``left`` = mutation)."""
    if left:
        idx = sum(1 for k in knots if k < alpha)
    else:
        idx = sum(1 for k in knots if k <= alpha)
    ceiling = knots[idx] if idx < len(knots) else math.inf
    return idx, ceiling


def test_knot_segment_selection_uses_forward_ceiling():
    assert forward_ceiling(0.2) == (2, 0.3)  # exact-knot start uses the segment ahead
    assert forward_ceiling(0.2, left=True) == (1, 0.2)  # left-segment mutation detected
    assert forward_ceiling(0.15) == (1, 0.2)
    assert forward_ceiling(0.35) == (3, math.inf)  # post-final constant branch


def no_root_detected(residual, slope, width, w_hi, margin=16.0):
    return residual > margin * abs(slope) * width or width <= 16 * EPS * max(1.0, abs(w_hi))


KNOT_PROBE_BUDGET_F64 = 140  # knot_landing_probe_budget(ti.f64) of the existing block


def landing_search(
    dalpha, slope_fn, target, *, margin=16.0, report=True, budget=KNOT_PROBE_BUDGET_F64
):
    """Spec § 8 landing: bracket + safeguarded Newton on ``w`` with forced bisection.

    Returns diagnostics ``kind, w, knot_probes, knot_skips, tangent_ok, ratio`` where
    ``ratio`` is the largest ``residual / (|slope| width)`` seen by the detector.
    ``report=False`` (unreported skip) and ``margin=0`` (false skip) are mutations.
    """
    lo, hi = 0.0, 1.0  # dalpha(0) = 0 and the whole-remainder probe supplies g(hi) >= 0
    g_hi = dalpha(hi) - target
    probes, ratio, force_bisect = 1, 0.0, False
    while probes <= budget:
        diag = {"w": hi, "knot_probes": probes, "ratio": ratio}
        if abs(g_hi) <= 1e-12 * target:
            return {**diag, "kind": "landed", "knot_skips": 0, "tangent_ok": 1}
        width, sl = hi - lo, slope_fn(hi)
        ratio = max(ratio, abs(g_hi) / (abs(sl) * width) if sl else math.inf)
        if no_root_detected(abs(g_hi), sl, width, hi, margin):
            skips = 1 if report else 0
            return {
                **diag,
                "ratio": ratio,
                "kind": "skipped",
                "knot_skips": skips,
                "tangent_ok": 0 if report else 1,
            }
        cand = hi - g_hi / sl if sl > 0.0 else 0.5 * (lo + hi)
        if force_bisect or not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        g = dalpha(cand) - target
        probes += 1
        if g >= 0.0:
            hi, g_hi = cand, g
        else:
            lo = cand
        force_bisect = (hi - lo) > 0.5 * width
    return {
        "kind": "exhausted",
        "w": hi,
        "knot_probes": probes,
        "knot_skips": 0,
        "tangent_ok": 0,
        "ratio": ratio,
    }


def test_landing_reachable_no_root_false_and_unreported_skip():
    w_y, c, target = 0.3, 0.02, 0.004

    def cont(w):
        return max(0.0, c * (w - w_y)) + 0.01 * max(0.0, w - w_y) ** 2

    def jump(w):
        return 0.0 if w <= w_y else 0.006 + c * (w - w_y)

    def slope_c(w):
        return c + 0.02 * max(0.0, w - w_y) if w > w_y else 0.0

    def slope_j(w):
        return c if w > w_y else 0.0

    ok = landing_search(cont, slope_c, target)
    assert ok["kind"] == "landed" and abs(cont(ok["w"]) - target) <= 1e-12 * target
    assert ok["knot_skips"] == 0 and ok["tangent_ok"] == 1
    assert ok["knot_probes"] <= KNOT_PROBE_BUDGET_F64
    assert ok["ratio"] <= 16.0 / 10.0  # reachable root stays 10x inside the detector margin
    skip = landing_search(jump, slope_j, target)
    assert skip["kind"] == "skipped" and w_y < skip["w"] < w_y + 0.01
    assert skip["knot_skips"] == 1 and skip["tangent_ok"] == 0  # reported, tangent off
    assert jump(skip["w"]) - target >= 0.006 - target  # nothing committed at the jump
    false_skip = landing_search(cont, slope_c, target, margin=0.0)
    assert false_skip["kind"] == "skipped"  # false skip of a reachable root: detected
    unreported = landing_search(jump, slope_j, target, report=False)
    assert (unreported["knot_skips"], unreported["tangent_ok"]) != (1, 0)  # detected


# ===========================================================================
# 9. Degenerate limits, rotation, PF ordering (spec § 9, § 11)
# ===========================================================================
def ordinary_associative_return(mat, hist, deps, dt):
    """Independent 7-unknown associative return ``(sigma, Delta alpha)``."""
    k_op = mat["C"]
    sig_tr = hist["sig"] + k_op @ deps
    x = np.concatenate([sig_tr, [0.0]])
    for _ in range(60):
        sig, da = x[:6], x[6]
        alpha = hist["alpha"] + da
        q, n, hn, q_a, n_a = criterion(sig, alpha, mat["crit"])
        s_val, s_alpha, s_r = strength(alpha, da / dt, mat)
        res = np.concatenate([sig - sig_tr + da * k_op @ n, [q - s_val]])
        if np.abs(res[:6]).max() < 1e-13 * np.abs(sig_tr).max() and abs(res[6]) < 1e-13 * s_val:
            return x
        jac = np.zeros((7, 7))
        jac[:6, :6] = np.eye(6) + da * k_op @ hn
        jac[:6, 6] = k_op @ (n + da * n_a)
        jac[6, :6] = G @ n
        jac[6, 6] = q_a - (s_alpha + s_r / dt)
        dx = np.linalg.solve(jac, -res)
        x = x + dx
        x[6] = max(x[6], 1e-14)
    raise AssertionError("ordinary return did not converge")


def test_exact_channel_removal_q2_zero_and_pressure_sign():
    mat, hist, _new, out = reference("coupled")
    piece, z = out["piece"], out["z"]
    for over, key in (({"kw": 0.0}, "shear"), ({"fNe": 0.0}, "strain"), ({"fNs": 0.0}, "stress")):
        terms = gtn_eval(z, base_material(**over), piece)[2]["terms"]
        assert terms[key] == 0.0
    mat0 = base_material(q2=0.0, fNe=0.0, fNs=0.0, kw=0.0)
    new0, out0 = integrate_step(mat0, hist, DEPS_REF, 1.0)
    assert out0["status"] == "plastic" and abs(new0["f"] - hist["f"]) < 1e-15
    assert out0["aux"]["tau"] == pytest.approx(0.0, abs=1e-14)
    # paired +/- p with identical deviator
    sig = z[:6].copy()
    p = float(M_VEC @ sig)
    sig_c = sig - 2 * p * DELTA
    a_t = gtn_eval(np.concatenate([sig, z[6:]]), mat, piece)[2]
    a_c = gtn_eval(np.concatenate([sig_c, z[6:]]), mat, piece)[2]
    assert a_t["ph"]["Phi"] == pytest.approx(a_c["ph"]["Phi"], rel=1e-13)
    assert a_t["tau"] == pytest.approx(-a_c["tau"], rel=1e-12)
    assert p > 0 and a_t["terms"]["growth"] > 0 > a_c["terms"]["growth"]


def test_apex_squared_form_identity_and_limit():
    crit = {**CRIT_VM, "P0": HILL_P0, "P1": np.zeros((6, 6))}
    mat = base_material(crit=crit)
    sig = np.array([210.0, -40.0, 75.0, 30.0, -15.0, 22.0])
    q, n, hn, _, _ = criterion(sig, 0.0, crit)
    s_val = 380.0
    ph = phi_partials(q, float(M_VEC @ sig), s_val, 0.05, mat)
    g2 = 2.0 * q * n
    h2 = 2.0 * (np.outer(n, G @ n) + q * hn)
    np.testing.assert_allclose(g2, np.linalg.solve(G, 2.0 * HILL_P0 @ sig), rtol=1e-13)
    np.testing.assert_allclose(h2, np.linalg.solve(G, 2.0 * HILL_P0), rtol=1e-12, atol=1e-15)
    blk = ph["q"] * hn + ph["qq"] * np.outer(n, G @ n)
    np.testing.assert_allclose(blk, h2 / s_val**2, rtol=1e-12, atol=1e-18)
    hyd = 150.0 * DELTA
    for scale in (1e-3, 1e-6, 1e-9):
        x = hyd + scale * sig
        q_x, n_x = criterion(x, 0.0, crit)[:2]
        ph_x = phi_partials(q_x, float(M_VEC @ x), s_val, 0.05, mat)
        n_full = ph_x["q"] * n_x + ph_x["p"] * M_VEC
        ph_0 = phi_partials(0.0, float(M_VEC @ hyd), s_val, 0.05, mat)
        assert _rel_err(n_full, ph_0["p"] * M_VEC) < 100 * scale


def test_rotation_equivariance_and_double_rotation_mutation():
    rot = rotation_matrix([1.0, -2.0, 0.5], 0.9)
    t = raw_rotation(rot)
    t_inv = np.linalg.inv(t)
    mat, hist, new, _out = reference("coupled")
    crit_g = {
        "P0": t_inv.T @ HILL_P0 @ t_inv,
        "P1": t_inv.T @ HILL_P1 @ t_inv,
        "b": t_inv.T @ SD_B,
        "ksd": CRIT_HILL["ksd"],
    }
    mat_g = dict(mat, C=t @ C_RAW @ t_inv, crit=crit_g)
    hist_g = dict(hist, sig=t @ hist["sig"])
    new_g, _ = integrate_step(mat_g, hist_g, t @ DEPS_REF, 1.0)
    np.testing.assert_allclose(new_g["sig"], t @ new["sig"], rtol=1e-10, atol=1e-8)
    assert new_g["f"] == pytest.approx(new["f"], rel=1e-11)
    assert new_g["alpha"] == pytest.approx(new["alpha"], rel=1e-12)
    # mutation: pulling the global increment back twice
    new_d, _ = integrate_step(mat, hist, t_inv @ (t_inv @ (t @ DEPS_REF)), 1.0)
    assert _rel_err(t @ new_d["sig"], t @ new["sig"]) > 1e-2
    # mutation: rotation embedded in the core (pre-rotated C and criterion) while the
    # consumer still pulls the loading back to the material frame
    new_e, _ = integrate_step(mat_g, hist, DEPS_REF, 1.0)
    assert _rel_err(t @ new_e["sig"], t @ new["sig"]) > 1e-2


def degrade(sig, ws, wt):
    p = float(M_VEC @ sig)
    wh = wt if p >= 0.0 else 1.0
    return ws * (sig - p * DELTA) + wh * p * DELTA, wh


def test_pf_split_tangent_order_and_double_degradation():
    mat, hist, new, out = reference("coupled")
    ws, wt = 0.7, 0.4
    sig_out, wh = degrade(new["sig"], ws, wt)
    exact = (ws * np.eye(6) + (wh - ws) * np.outer(DELTA, DELTA) / 3.0) @ out["Cep"]
    h = 1e-7
    fd = np.zeros((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        sp_ = degrade(integrate_step(mat, hist, DEPS_REF + e, 1.0)[0]["sig"], ws, wt)[0]
        sm_ = degrade(integrate_step(mat, hist, DEPS_REF - e, 1.0)[0]["sig"], ws, wt)[0]
        fd[:, j] = (sp_ - sm_) / (2 * h)
    scale = np.max(np.abs(fd))
    err_ok = np.max(np.abs(exact - fd)) / scale
    assert err_ok < 1e-6
    # stated limitation: the K_el delta delta^T split is not exact here
    k_el = float(DELTA @ C_RAW @ DELTA) / 9.0
    c_vol = k_el * np.outer(DELTA, DELTA)
    approx = ws * (out["Cep"] - c_vol) + wh * c_vol
    assert np.max(np.abs(approx - fd)) / scale > 100 * err_ok
    # double degradation (split applied to an already split stress) is detected
    twice = degrade(sig_out, ws, wt)[0]
    assert _rel_err(twice, sig_out) > 0.2  # ws = 0.7: about 30 % per extra application
    # incorrect order: split after a PK2 pull-back (finite strain) does not commute
    f_def = np.eye(3) + np.array([[0.02, 0.05, 0.0], [-0.01, 0.03, 0.04], [0.0, 0.02, -0.01]])
    j_det = np.linalg.det(f_def)
    f_inv = np.linalg.inv(f_def)

    def pull(sig_raw):
        return to_raw(j_det * f_inv @ to_tensor(sig_raw) @ f_inv.T)

    right = pull(sig_out)  # split in the spatial frame, then pull back
    wrong = degrade(pull(new["sig"]), ws, wt)[0]
    assert _rel_err(wrong, right) > 1e-3
    # incorrect order: storing the split stress as the next step's history
    nxt, _ = integrate_step(mat, new, 0.3 * DEPS_REF, 1.0)
    nxt_w, _ = integrate_step(mat, dict(new, sig=sig_out), 0.3 * DEPS_REF, 1.0)
    assert _rel_err(nxt_w["sig"], nxt["sig"]) > 1e-2
    # rotation commutes with the split (frame-indifferent); p >= 0 is the tension branch
    t = raw_rotation(rotation_matrix([0.3, 1.0, -0.4], 1.1))
    np.testing.assert_allclose(degrade(t @ new["sig"], ws, wt)[0], t @ sig_out, rtol=1e-12)
    assert degrade(np.zeros(6) + np.array([1.0, -1.0, 0, 0, 0, 0]), ws, wt)[1] == wt


# ===========================================================================
# 10. Piece-data partials (spec § 6.3) and composed knot-split tangent (§ 7.2)
# ===========================================================================
def test_piece_data_partials_match_central_differences():
    mat, piece, states = _perturbed_states("coupled", count=1, seed=23)
    z = states[0]
    _, _, aux = gtn_eval(z, mat, piece)

    def res_with(**kw):
        return gtn_eval(z, mat, dict(piece, **kw))[0]

    def fd(key, h):
        return (res_with(**{key: piece[key] + h}) - res_with(**{key: piece[key] - h})) / (2 * h)

    row = np.array([*([piece["sig_ref"]] * 6), 1.0, piece["sig_ref"] * 1e-3, 1.0])
    s_dt = -aux["S_r"] * z[7] / piece["dt"] ** 2
    checks = {
        "alpha0": (aux["dR_dalpha0"], 1e-6),
        "dt": (aux["dR_dS"] * s_dt, 1e-6),
        "f0": (np.r_[np.zeros(8), -1.0], 1e-6),
        "chi0": (np.r_[np.zeros(8), aux["dR_dchi0"]], 1e-3),
    }
    for key, (analytic, h) in checks.items():
        num = fd(key, h)
        err = np.max(np.abs(analytic - num) / row) / max(np.max(np.abs(num) / row), 1e-30)
        assert err < 1e-6, key


KNOT_ALPHA = 0.26
KNOT_SLOPES = (0.5, -0.8)


def _segment_material(seg, **over):
    def kappa(alpha):
        if seg == 0:
            return KNOT_SLOPES[0] * alpha, KNOT_SLOPES[0]
        k0 = KNOT_SLOPES[0] * KNOT_ALPHA
        return k0 + KNOT_SLOPES[1] * (alpha - KNOT_ALPHA), KNOT_SLOPES[1]

    return base_material(crit={**CRIT_HILL, "kappa": kappa}, **over)


def _piece(mat, sig0, alpha0, f0, chi0, isnuc, deps_piece, dt_piece):
    sig_tr = sig0 + mat["C"] @ deps_piece
    return {
        "sig_trial": sig_tr,
        "alpha0": alpha0,
        "f0": f0,
        "chi0": chi0,
        "dt": dt_piece,
        "isnuc": isnuc,
        "sig_ref": max(np.abs(sig_tr).max(), static_yield(alpha0, mat)),
        "deps_norm": float(np.abs(deps_piece).max()),
    }


def knot_split_step(deps, hist, dt=1.0, *, skip_landing=False):
    """Two-piece knot-split step (landing + remainder) with the composed tangent."""
    mat0, mat1 = _segment_material(0), _segment_material(1)
    k_op = mat0["C"]
    chi_n = strength(hist["alpha"], hist["alphadot"], mat0)[0] + float(M_VEC @ hist["sig"])
    full = _piece(mat0, hist["sig"], hist["alpha"], hist["f"], chi_n, hist["isnuc"], deps, dt)
    z_full, j_full, _, ok = newton(mat0, full)
    assert ok
    if skip_landing:
        return z_full[:6], np.linalg.solve(j_full, np.vstack([k_op, np.zeros((3, 6))]))[:6]
    target = KNOT_ALPHA - hist["alpha"]
    assert 0.0 < target < z_full[7]  # the unsplit candidate crosses the knot

    def landing_eval(y):
        w = y[7]
        pc = _piece(
            mat0, hist["sig"], hist["alpha"], hist["f"], chi_n, hist["isnuc"], w * deps, w * dt
        )
        z = np.r_[y[:7], target, y[8]]
        res, jac, aux = gtn_eval(z, mat0, pc)
        s_dt = -aux["S_r"] * target / (w * dt) ** 2
        dr_dw = -np.r_[k_op @ deps, 0.0, 0.0, 0.0] + aux["dR_dS"] * s_dt * dt
        jh = jac.copy()
        jh[:, 7] = dr_dw
        return res, jh, pc

    w0 = target / z_full[7]
    y = np.r_[hist["sig"] + w0 * (z_full[:6] - hist["sig"]), w0 * z_full[6], w0, z_full[8]]
    y[8] = hist["f"] + w0 * (z_full[8] - hist["f"])
    for _ in range(60):
        res, jh, pc = landing_eval(y)
        r = scaled_residual(res, np.r_[y[:7], target, y[8]], pc)
        if r.max() <= TOL_ORACLE:
            break
        y = y + np.linalg.solve(jh, -res)
    else:
        raise AssertionError("landing did not converge")
    w1 = y[7]
    assert 0.0 < w1 < 1.0
    sig1, f1 = y[:6], y[8]
    s1, _, s1_r = strength(KNOT_ALPHA, target / (w1 * dt), mat0)
    chi1 = s1 + float(M_VEC @ sig1)
    pc2 = _piece(mat1, sig1, KNOT_ALPHA, f1, chi1, hist["isnuc"], (1 - w1) * deps, (1 - w1) * dt)
    z2, j2, _, ok = newton(mat1, pc2)
    assert ok and z2[7] > 0.0
    _, _, aux2 = gtn_eval(z2, mat1, pc2)

    # composed sensitivity (spec § 7.2); x = Delta eps
    kx = np.vstack([k_op, np.zeros((3, 6))])
    d1 = np.linalg.solve(jh, w1 * kx)  # landing: w_0 = 0 and y_0 fixed
    dsig1, dw1, df1 = d1[:6], d1[7], d1[8]
    dchi1 = -(s1_r / (w1 * dt)) * (target / w1) * dw1 + M_VEC @ dsig1  # d alpha_1 = 0
    s_dt2 = -aux2["S_r"] * z2[7] / ((1 - w1) * dt) ** 2
    dr_dw2 = -np.r_[k_op @ deps, 0.0, 0.0, 0.0] + aux2["dR_dS"] * s_dt2 * dt
    dr_dw1 = -dr_dw2
    rhs = (
        np.vstack([-dsig1, np.zeros((3, 6))])
        + np.outer(np.r_[np.zeros(8), -1.0], df1)
        + np.outer(np.r_[np.zeros(8), aux2["dR_dchi0"]], dchi1)
        + np.outer(dr_dw1, dw1)
        - (1 - w1) * kx
    )
    dz2 = np.linalg.solve(j2, -rhs)
    last_local = np.linalg.solve(j2, kx)[:6]
    info = {"w1": w1, "dalpha": target + z2[7], "last_local": last_local}
    return z2[:6], dz2[:6], info


def test_knot_split_composed_tangent_matches_reintegrated_step():
    hist = make_hist(alpha=0.258, isnuc=1)
    sig, cep, info = knot_split_step(DEPS_REF, hist)
    assert 0.0 < info["w1"] < 1.0
    h = 1e-7
    fd = np.zeros((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        fd[:, j] = (
            knot_split_step(DEPS_REF + e, hist)[0] - knot_split_step(DEPS_REF - e, hist)[0]
        ) / (2 * h)
    scale = np.max(np.abs(fd))
    assert np.max(np.abs(cep - fd)) / scale < 1e-6
    assert np.max(np.abs(info["last_local"] - fd)) / scale > 1e-4  # last-local tangent detected
    sig_skip, _ = knot_split_step(DEPS_REF, hist, skip_landing=True)
    assert _rel_err(sig_skip, sig) > 1e-5  # skipped knot landing detected


# ===========================================================================
# Separable hardening carriers, temperature and adiabatic heating (spec § 4.1, § 4.4)
# ===========================================================================
LAW_CARDS = {
    "VoceHardening": {
        "sigma0": 300.0,
        "Q_inf": 180.0,
        "b": 9.0,
        "edot0": 1.0e-3,
        "m": 0.03,
        "alpha": 1.5e-3,
        "T_ref": 293.0,
    },
    "PowerLawModel": {
        "sigma0": 320.0,
        "eps0": 0.01,
        "n": 0.18,
        "edot0": 2.0e-3,
        "m": 0.02,
        "k": 1.2,
        "T_melt": 1700.0,
    },
    "PowerLawSimp": {"sigma0": 290.0, "K": 260.0, "n": 0.45, "p0": 0.01},
    "JohnsonCook": {
        "A": 310.0,
        "B": 240.0,
        "n": 0.35,
        "C": 0.025,
        "edot0": 1.0e-3,
        "m": 1.05,
        "T_ref": 293.0,
        "T_melt": 1750.0,
    },
}


@pytest.mark.parametrize("law", sorted(LAW_CARDS))
def test_hardening_law_components_match_central_differences(law):
    from _helpers import hardening_laws

    components = hardening_laws.from_card(law, LAW_CARDS[law])
    alpha, rate, temperature = 0.07, 0.4, 520.0
    r, h, q, r_a, h_r, q_t = components(alpha, rate, temperature)
    assert min(r, h, q) > 0.0
    for value, slope, arg, step in (
        (lambda x: components(x, rate, temperature)[0], r_a, alpha, 1e-6),
        (lambda x: components(alpha, x, temperature)[1], h_r, rate, 1e-6),
        (lambda x: components(alpha, rate, x)[2], q_t, temperature, 1e-3),
    ):
        fd = (value(arg + step) - value(arg - step)) / (2 * step)
        assert slope == pytest.approx(fd, rel=1e-7, abs=1e-12)


def test_linear_carrier_as_a_callable_reproduces_the_default_return():
    mat = base_material(fNs=0.0, kw=0.0)

    def linear(alpha, rate, _temperature):
        h = (1.0 + rate / mat["edot0"]) ** mat["m"]
        h_r = mat["m"] * h / (mat["edot0"] + rate)
        return mat["S0"] + mat["h"] * alpha, h, 1.0, mat["h"], h_r, 0.0

    hist = make_hist(isnuc=0)
    a_new, a_out = integrate_step(mat, hist, DEPS_REF, 1.0)
    b_new, b_out = integrate_step(dict(mat, hardening=linear), hist, DEPS_REF, 1.0)
    assert a_out["status"] == b_out["status"] == "plastic"
    np.testing.assert_allclose(b_new["sig"], a_new["sig"], rtol=1e-13)
    for key in ("alpha", "f", "W", "chi_max", "T"):
        assert b_new[key] == pytest.approx(a_new[key], rel=1e-13)


def test_adiabatic_heating_raises_t_by_matrix_work_and_softens_the_next_step():
    from _helpers import hardening_laws

    card = LAW_CARDS["VoceHardening"]
    mat = base_material(
        C=_isotropic_pattern1(),
        crit={**CRIT_VM, "ksd": 0.0},
        hardening=hardening_laws.from_card("VoceHardening", card),
        floor=0.0,
        ws=1.0,
        fNs=0.0,
        kw=0.0,
        heat=0.9 / 0.35,
    )
    deps = 0.5 * DEPS_REF
    heated, isothermal = make_hist(alpha=0.0, alphadot=0.0, isnuc=0), None
    isothermal = dict(heated)
    for _ in range(3):
        new, out = integrate_step(mat, heated, deps, 0.01)
        cold, cold_out = integrate_step(dict(mat, heat=0.0), isothermal, deps, 0.01)
        assert out["status"] == cold_out["status"] == "plastic"
        s_val, da = out["aux"]["S"], out["dalpha"]
        assert new["T"] - heated["T"] == pytest.approx(mat["heat"] * s_val * da, rel=1e-14)
        work = new["W"] - heated["W"]
        assert new["T"] - heated["T"] == pytest.approx(
            mat["heat"] * work / (1.0 - new["f"]), rel=1e-12
        )
        assert cold["T"] == isothermal["T"] == 293.0
        heated, isothermal = new, cold
    # The rise feeds the next step's Q(T_n): the heated point carries less stress.
    assert heated["T"] > 293.0 + 1.0
    assert np.linalg.norm(heated["sig"]) < np.linalg.norm(isothermal["sig"])
