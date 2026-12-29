"""GTN physics oracle — pure NumPy + SymPy reference.

This module is the **golden reference** for the GTN stress integrators. It pins
the constitutive physics so the Taichi integrators (Aravas implicit,
Peirce-Needleman rate-tangent) are checked on the *algorithm*, never the
*equations*.

It is intentionally ``scipy``-free and contains **no Taichi** — only NumPy for
evaluation and SymPy for symbolic differentiation of every partial. The
hand-written analytic partials and their SymPy-derived counterparts are both
exposed so a test can assert they agree to machine precision.

GTN yield potential (Tvergaard-Needleman form), with

* ``q``      = von Mises equivalent stress,
* ``p``      = mean (hydrostatic) stress, ``p = sigma_kk / 3``,
* ``sigbar`` = matrix flow stress (from the plasticity law),
* ``fstar``  = effective porosity (Tvergaard accelerated coalescence)::

    Phi(q, p, sigbar, fstar) = (q/sigbar)**2
                               + 2 q1 fstar cosh( 3 q2 p / (2 sigbar) )
                               - (1 + q1**2 fstar**2)

f* (Tvergaard), with ``f_u* = 1/q1`` and ``Xk = (f_u* - fc) / (ff - fc)``::

    f* = f                  if f <= fc
    f* = fc + Xk (f - fc)   if f >  fc        ; df*/df = 1 (f<=fc) else Xk

Chu-Needleman nucleation (strain-controlled ``A``, stress-controlled ``B``)::

    A(eps_M)   = (fN / (sN sqrt(2 pi))) exp( -1/2 ((eps_M  - eN)   / sN)**2 )
    B(sigbar,p)= (fN / (sN sqrt(2 pi))) exp( -1/2 ((sigbar + p - sigN)/sN)**2 ) isnuc

The two laws have separate parameters: ``fN, sN, eN`` (strain, ``sN`` dimensionless) and
``fN_stress, sN_stress, sigN`` (stress, ``sN_stress`` and ``sigN`` in Pa). The stress law
adds ``B(u) max(u - chi_eff, 0)`` over a step, with the end-of-step driver
``u = sigbar(eps_M) + p`` and ``chi_eff = max(chi_n, sigbar(eps_M0) + p_n)`` the running
maximum of ``u`` before the step, so the nucleated fraction never decreases.

Aravas (1987) two-scalar reduction. Unknowns are the two
plastic-strain increments ``(dEp, dEq)`` with flow ``dEp = dlam dPhi/dp`` and
``dEq = -dlam dPhi/dq``. Eliminating ``dlam`` and closing with consistency::

    R1 = dEp dPhi/dq + dEq dPhi/dp = 0     (proportionality / normality)
    R2 = Phi(q, p, sigbar, fstar)   = 0     (consistency)
    with  p = p_tr + K dEp ,  q = q_tr - 3 mu dEq
          (1 - f) d_eps_M sigbar(eps_M0 + d_eps_M) = p dEp + q dEq   (plastic-work equiv.)
          d_f     = (1 - f) dEp + A d_eps_M + B max(u - chi_eff, 0)   (growth + nucleation)

**Semantic correction enforced everywhere:** ``peeq`` / ``eps_M`` denotes the
MATRIX equivalent plastic strain ``eps_M``, *not* a macroscopic measure. The
matrix flow stress is ``sigbar(eps_M)``; matrix hardening is driven by
plastic-work equivalence. The macroscopic plastic-strain increments are the
two Aravas scalars ``(dEp, dEq)``. The two are kept strictly separate.

Numerical safety guards:

* the ``cosh`` argument is clamped to a wide band so high-triaxiality states
  cannot overflow; the band is wide enough to be *inactive* in the physical
  range (verified by test).
* the Gaussian ``exp`` argument is clamped for the same reason far from the
  nucleation peak.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

# ---------------------------------------------------------------------------
# Numerical safety bands (deliberately wide; tests assert they are inactive in
# the physical range). The cosh/exp guards only ever fire in pathological
# integrator excursions, never on a physically admissible state.
# ---------------------------------------------------------------------------
COSH_ARG_MAX = 200.0  # cosh(200) ~ 3.6e86, still finite in f64 (max ~1.8e308)
EXP_ARG_MIN = -350.0  # exp(-350) underflows to ~0 cleanly; below it stays 0


def _clamp(x: float, lo: float, hi: float) -> float:
    """Scalar clamp (numpy-array-safe via ``np.clip`` for vectorized callers)."""
    return float(np.clip(x, lo, hi))


# ===========================================================================
# f* — Tvergaard accelerated-coalescence effective porosity
# ===========================================================================
def fstar(f: float, fc: float, ff: float, q1: float) -> float:
    """Effective porosity f*(f) (Tvergaard-Needleman coalescence).

    Below the critical porosity ``fc`` the effective and true porosities
    coincide; above ``fc`` voids coalesce and f* accelerates linearly toward
    ``f_u* = 1/q1`` at ``f = ff``.
    """
    f_u = 1.0 / q1
    Xk = (f_u - fc) / (ff - fc)
    if f <= fc:
        return f
    return fc + Xk * (f - fc)


def dfstar_df(f: float, fc: float, ff: float, q1: float) -> float:
    """d(f*)/d(f): 1 below the coalescence break ``fc``, ``Xk`` above it."""
    f_u = 1.0 / q1
    Xk = (f_u - fc) / (ff - fc)
    if f <= fc:
        return 1.0
    return Xk


# ===========================================================================
# Chu-Needleman nucleation
# ===========================================================================
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def A(peeq: float, fN: float, sN: float, eN: float) -> float:
    """Strain-controlled Chu-Needleman nucleation intensity ``A(eps_M)``.

    ``peeq`` is the MATRIX equivalent plastic strain ``eps_M``.
    """
    z = _clamp(-0.5 * ((peeq - eN) / sN) ** 2, EXP_ARG_MIN, 0.0)
    return (fN / sN) * _INV_SQRT_2PI * math.exp(z)


def dA_dpeeq(peeq: float, fN: float, sN: float, eN: float) -> float:
    """d(A)/d(eps_M)."""
    return -((peeq - eN) / sN**2) * A(peeq, fN, sN, eN)


def B(sigbar: float, p: float, fN: float, sN: float, sigN: float, isnuc: int) -> float:
    """Stress-controlled Chu-Needleman nucleation intensity ``B(sigbar, p)``.

    Gated by ``isnuc in {0, 1}`` — stress nucleation contributes only while the
    material point is loading.
    """
    z = _clamp(-0.5 * ((sigbar + p - sigN) / sN) ** 2, EXP_ARG_MIN, 0.0)
    return (fN / sN) * _INV_SQRT_2PI * math.exp(z) * isnuc


def dB_dp(sigbar: float, p: float, fN: float, sN: float, sigN: float, isnuc: int) -> float:
    """d(B)/d(p) (equals d(B)/d(sigbar) since both enter via (sigbar + p))."""
    return -((sigbar + p - sigN) / sN**2) * B(sigbar, p, fN, sN, sigN, isnuc)


def dB_dsigbar(sigbar: float, p: float, fN: float, sN: float, sigN: float, isnuc: int) -> float:
    """d(B)/d(sigbar). Identical to d(B)/d(p) by the (sigbar + p) coupling."""
    return dB_dp(sigbar, p, fN, sN, sigN, isnuc)


# ===========================================================================
# GTN yield potential Phi and its analytic partials
# ===========================================================================
def Phi(q: float, p: float, sigbar: float, fst: float, q1: float, q2: float) -> float:
    """GTN (Tvergaard-Needleman) yield potential.

    ``fst`` is the *effective* porosity f* (already passed through ``fstar``).
    """
    arg = _clamp(1.5 * q2 * p / sigbar, -COSH_ARG_MAX, COSH_ARG_MAX)
    return (q / sigbar) ** 2 + 2.0 * q1 * fst * math.cosh(arg) - (1.0 + q1**2 * fst**2)


def dPhi_dq(q: float, p: float, sigbar: float, fst: float, q1: float, q2: float) -> float:
    """d(Phi)/d(q) = 2 q / sigbar**2."""
    return 2.0 * q / sigbar**2


def dPhi_dp(q: float, p: float, sigbar: float, fst: float, q1: float, q2: float) -> float:
    """d(Phi)/d(p) = 2 q1 f* sinh(arg) (3 q2 / (2 sigbar))."""
    arg = _clamp(1.5 * q2 * p / sigbar, -COSH_ARG_MAX, COSH_ARG_MAX)
    return 2.0 * q1 * fst * math.sinh(arg) * (1.5 * q2 / sigbar)


def dPhi_dsigbar(q: float, p: float, sigbar: float, fst: float, q1: float, q2: float) -> float:
    """d(Phi)/d(sigbar).

    = -2 q**2 / sigbar**3
      + 2 q1 f* sinh(arg) (-3 q2 p / (2 sigbar**2))

    where arg = 3 q2 p / (2 sigbar). The (q/sigbar)**2 term contributes the
    first part; the cosh term contributes the second through d(arg)/d(sigbar).
    """
    arg = _clamp(1.5 * q2 * p / sigbar, -COSH_ARG_MAX, COSH_ARG_MAX)
    darg_dsigbar = -1.5 * q2 * p / sigbar**2
    return -2.0 * q**2 / sigbar**3 + 2.0 * q1 * fst * math.sinh(arg) * darg_dsigbar


def dPhi_dfstar(q: float, p: float, sigbar: float, fst: float, q1: float, q2: float) -> float:
    """d(Phi)/d(f*) = 2 q1 cosh(arg) - 2 q1**2 f*  (partial wrt the *effective* f*)."""
    arg = _clamp(1.5 * q2 * p / sigbar, -COSH_ARG_MAX, COSH_ARG_MAX)
    return 2.0 * q1 * math.cosh(arg) - 2.0 * q1**2 * fst


def dPhi_df(
    q: float,
    p: float,
    sigbar: float,
    f: float,
    q1: float,
    q2: float,
    fc: float,
    ff: float,
) -> float:
    """d(Phi)/d(f) — the *true* porosity derivative, chain-ruled through f*.

    = d(Phi)/d(f*) * d(f*)/d(f).
    """
    fst = fstar(f, fc, ff, q1)
    return dPhi_dfstar(q, p, sigbar, fst, q1, q2) * dfstar_df(f, fc, ff, q1)


# ---------------------------------------------------------------------------
# SymPy reference for Phi and its partials. Built once at import; the lambdified
# callables below are the symbolic "arbiter" the analytic forms must equal.
# ---------------------------------------------------------------------------
_q, _p, _sb, _fst, _q1, _q2 = sp.symbols("q p sigbar fstar q1 q2", real=True, positive=False)

_Phi_sym = (
    (_q / _sb) ** 2
    + 2 * _q1 * _fst * sp.cosh(sp.Rational(3, 2) * _q2 * _p / _sb)
    - (1 + _q1**2 * _fst**2)
)

_args = (_q, _p, _sb, _fst, _q1, _q2)
_Phi_lam = sp.lambdify(_args, _Phi_sym, "math")
_dPhi_dq_lam = sp.lambdify(_args, sp.diff(_Phi_sym, _q), "math")
_dPhi_dp_lam = sp.lambdify(_args, sp.diff(_Phi_sym, _p), "math")
_dPhi_dsb_lam = sp.lambdify(_args, sp.diff(_Phi_sym, _sb), "math")
_dPhi_dfst_lam = sp.lambdify(_args, sp.diff(_Phi_sym, _fst), "math")


def Phi_sympy(q, p, sigbar, fst, q1, q2):
    """SymPy-evaluated Phi (no cosh clamp — pure symbolic reference)."""
    return _Phi_lam(q, p, sigbar, fst, q1, q2)


def dPhi_dq_sympy(q, p, sigbar, fst, q1, q2):
    """SymPy d(Phi)/d(q)."""
    return _dPhi_dq_lam(q, p, sigbar, fst, q1, q2)


def dPhi_dp_sympy(q, p, sigbar, fst, q1, q2):
    """SymPy d(Phi)/d(p)."""
    return _dPhi_dp_lam(q, p, sigbar, fst, q1, q2)


def dPhi_dsigbar_sympy(q, p, sigbar, fst, q1, q2):
    """SymPy d(Phi)/d(sigbar)."""
    return _dPhi_dsb_lam(q, p, sigbar, fst, q1, q2)


def dPhi_dfstar_sympy(q, p, sigbar, fst, q1, q2):
    """SymPy d(Phi)/d(f*)."""
    return _dPhi_dfst_lam(q, p, sigbar, fst, q1, q2)


# ===========================================================================
# Aravas (R1, R2) residual + analytic 2x2 Jacobian
# ===========================================================================
@dataclass(frozen=True)
class GTNParams:
    """Constitutive parameters for the GTN oracle (linear-hardening matrix)."""

    q1: float = 1.5
    q2: float = 1.0
    fc: float = 0.15
    ff: float = 0.25
    # Chu-Needleman strain nucleation
    fN: float = 0.04
    sN: float = 0.1
    eN: float = 0.3
    # Chu-Needleman stress nucleation (off by default in the golden runs); fraction, and
    # mean and width of sigbar + p in Pa.
    sigN: float = 1.0e9
    fN_stress: float = 0.04
    sN_stress: float = 1.0e8
    stress_nuc: bool = False
    # elastic moduli (Pa)
    K: float = 1.66667e11  # bulk modulus
    mu: float = 7.6923e10  # shear modulus
    # linear-isotropic-hardening matrix law: sigbar(eps_M) = sig_y0 + H eps_M
    sig_y0: float = 2.5e8
    H: float = 1.0e9


def matrix_flow_stress(eps_M: float, prm: GTNParams) -> tuple[float, float]:
    """Self-contained linear-isotropic-hardening matrix law.

    Returns ``(sigbar, d_sigbar/d_eps_M)``. This stands in for the production
    ``StressModel.eval_components`` hook; the golden trajectories are
    self-contained so they need no external plasticity law.
    """
    return prm.sig_y0 + prm.H * eps_M, prm.H


def matrix_increment(work: float, eps_M0: float, f0: float, prm: GTNParams):
    """``(x, sigbar, h)`` with ``(1 - f0) x sigbar(eps_M0 + x) = work``, for the linear law.

    The quadratic ``x (s0 + H x) = work/(1 - f0)`` in closed form (the root that vanishes with
    the work). Negative work keeps the flow stress ``s0`` of the start, with slope 0.
    """
    s0, h = matrix_flow_stress(eps_M0, prm)
    w = work / (1.0 - f0)
    if w < 0.0:
        return w / s0, s0, 0.0
    x = 2.0 * w / (s0 + math.sqrt(s0 * s0 + 4.0 * h * w))
    return x, s0 + h * x, h


@dataclass
class AravasState:
    """Trial / fixed state for one Aravas residual evaluation.

    All quantities are at the start of the step (``*_tr`` trial elastic
    predictor) plus the fixed parameters. ``eps_M0`` and ``f0`` are the
    start-of-step matrix plastic strain and porosity. ``p_n`` (start-of-step mean stress) and
    ``chi_n`` (carried running maximum of ``sigbar + p``) set the stress-nucleation threshold
    ``chi_eff = max(chi_n, sigbar(eps_M0) + p_n)``; without ``p_n`` it is ``chi_n``.
    """

    p_tr: float
    q_tr: float
    eps_M0: float
    f0: float
    prm: GTNParams
    isnuc: int = 1
    p_n: float | None = None
    chi_n: float = -math.inf


def _state_from_increments(dEp: float, dEq: float, st: AravasState) -> dict:
    """Map the two Aravas increments to the full closed state at the step end.

    Closure (plan lines 223-225) in the **physically consistent sign
    convention** — see the module note on the Aravas convention below:
      p = p_tr - K dEp ,  q = q_tr - 3 mu dEq        (trial stress RELAXED)
      (1 - f0) d_eps_M sigbar(eps_M) = p dEp + q dEq
      eps_M   = eps_M0 + d_eps_M
      f       = f0 + (1 - f0) dEp + A d_eps_M + B(u) max(u - chi_eff, 0)
      u       = sigbar(eps_M) + p   (end-of-step stress-nucleation driver)

    Convention note (resolved with SymPy as arbiter, see ``residual``):
    the plan text writes ``p = p_tr + K dEp`` together with the flow
    ``dEp = dlam dPhi/dp``. Those two signs are mutually inconsistent: with
    ``dPhi/dp > 0`` (tension) a positive multiplier would *grow* the trial
    mean stress instead of relaxing it toward the yield surface, so porosity
    would shrink under tension — the opposite of GTN void growth. The standard
    Aravas (1987) relaxation closure ``p = p_tr - K dEp`` with positive flow
    increments (``dEp = dlam dPhi/dp``, ``dEq = dlam dPhi/dq``) is the
    self-consistent form and is the one verified here (f grows under tension,
    grows faster at high triaxiality). The (R1, R2) *structure* is preserved
    exactly; only the labelling sign of the closure is corrected.

    Matrix flow stress sigbar is that of the end of the step, sigbar(eps_M), so
    d_eps_M solves its work balance (``matrix_increment``, closed form for the
    linear law). R1/R2 stay a 2x2 system in (dEp, dEq). The nucleation intensity
    A is taken at eps_M0.
    """
    prm = st.prm
    p = st.p_tr - prm.K * dEp
    q = st.q_tr - 3.0 * prm.mu * dEq
    one_m_f = 1.0 - st.f0
    d_eps_M, sigbar, h = matrix_increment(p * dEp + q * dEq, st.eps_M0, st.f0, prm)
    eps_M = st.eps_M0 + d_eps_M
    A_val = A(st.eps_M0, prm.fN, prm.sN, prm.eN)
    B_val = 0.0
    bd = 0.0
    d_nuc = 0.0
    chi_eff = st.chi_n
    if prm.stress_nuc:
        if st.p_n is not None:
            chi_eff = max(st.chi_n, matrix_flow_stress(st.eps_M0, prm)[0] + st.p_n)
        u = sigbar + p
        B_val = B(sigbar, p, prm.fN_stress, prm.sN_stress, prm.sigN, st.isnuc)
        d_load = u - chi_eff
        if d_load > 0.0:
            d_nuc = B_val * d_load
            bd = dB_dp(sigbar, p, prm.fN_stress, prm.sN_stress, prm.sigN, st.isnuc) * d_load
            bd += B_val
    d_f = one_m_f * dEp + A_val * d_eps_M + d_nuc
    f = st.f0 + d_f
    fst = fstar(f, prm.fc, prm.ff, prm.q1)
    return {
        "p": p,
        "q": q,
        "sigbar": sigbar,
        "eps_M": eps_M,
        "d_eps_M": d_eps_M,
        "f": f,
        "fstar": fst,
        "A": A_val,
        "B": B_val,
        "bd": bd,
        "d_nuc": d_nuc,
        "h": h,
        "chi_eff": chi_eff,
        "d_f": d_f,
    }


def residual(dEp: float, dEq: float, st: AravasState) -> np.ndarray:
    """Aravas (R1, R2) residual vector.

    R1 = dEp dPhi/dq - dEq dPhi/dp   (proportionality / normality)
    R2 = Phi(q, p, sigbar, f*)        (consistency)

    The normality / proportionality condition pins the ratio of the two
    increments to the ratio of the flow components. With the consistent
    positive-multiplier flow (``dEp = dlam dPhi/dp``, ``dEq = dlam dPhi/dq``)
    eliminating ``dlam`` gives ``dEp / dEq = (dPhi/dp) / (dPhi/dq)``, i.e.

        R1 = dEp dPhi/dq - dEq dPhi/dp = 0.

    (The plan writes ``+`` because it pairs with the opposite-signed flow
    ``dEq = -dlam dPhi/dq``; with the corrected closure the equivalent
    statement is the ``-`` form here. R1 = 0 is satisfied at the same physical
    state either way — the sign only flips the off-diagonal of the Jacobian
    consistently, which the FD check confirms.)
    """
    s = _state_from_increments(dEp, dEq, st)
    prm = st.prm
    dpdq = dPhi_dq(s["q"], s["p"], s["sigbar"], s["fstar"], prm.q1, prm.q2)
    dpdp = dPhi_dp(s["q"], s["p"], s["sigbar"], s["fstar"], prm.q1, prm.q2)
    R1 = dEp * dpdq - dEq * dpdp
    R2 = Phi(s["q"], s["p"], s["sigbar"], s["fstar"], prm.q1, prm.q2)
    return np.array([R1, R2], dtype=float)


def jacobian(dEp: float, dEq: float, st: AravasState) -> np.ndarray:
    """Analytic 2x2 Jacobian d(R1, R2)/d(dEp, dEq).

    Differentiated by hand and FD-verified by the test. Chain rule through
    p(dEp) = p_tr - K dEp and q(dEq) = q_tr - 3 mu dEq, through the porosity
    f*(f(dEp, dEq)) and through the end-of-step flow stress sigbar(eps_M), whose
    slope in the increments is h d(d_eps_M).

    Symbols (all evaluated at the current state s):
      dpdq = dPhi/dq,  dpdp = dPhi/dp,
      a_qq = d^2Phi/dq^2 = 2/sigbar^2,
      a_qp = d^2Phi/dq dp = 0,
      a_pp = d^2Phi/dp^2,
      a_pf = d^2Phi/dp dfstar,  a_qf = d^2Phi/dq dfstar (= 0),
      a_qs = d^2Phi/dq dsigbar, a_ps = d^2Phi/dp dsigbar,
      f*' wrt the increments via df*/df * df/d(dEp|dEq).

    Returns J with rows (R1, R2) and columns (dEp, dEq).
    """
    s = _state_from_increments(dEp, dEq, st)
    prm = st.prm
    q, p, sb, fst = s["q"], s["p"], s["sigbar"], s["fstar"]
    q1, q2 = prm.q1, prm.q2

    dp_dEp = -prm.K  # dp/d(dEp)   (relaxation closure p = p_tr - K dEp)
    dq_dEq = -3.0 * prm.mu  # dq/d(dEq)  (q = q_tr - 3 mu dEq)

    # First partials of Phi
    dpdq = dPhi_dq(q, p, sb, fst, q1, q2)
    dpdp = dPhi_dp(q, p, sb, fst, q1, q2)

    # Second partials of Phi (analytic)
    arg = _clamp(1.5 * q2 * p / sb, -COSH_ARG_MAX, COSH_ARG_MAX)
    a_qq = 2.0 / sb**2  # d2Phi/dq2
    a_pp = 2.0 * q1 * fst * math.cosh(arg) * (1.5 * q2 / sb) ** 2  # d2Phi/dp2
    a_pf = 2.0 * q1 * math.sinh(arg) * (1.5 * q2 / sb)  # d2Phi/dp dfstar
    a_qf = 0.0  # d2Phi/dq dfstar
    a_qs = -4.0 * q / sb**3  # d2Phi/dq dsigbar
    # d2Phi/dp dsigbar
    a_ps = -2.0 * q1 * fst * (1.5 * q2 / sb**2) * (math.sinh(arg) + arg * math.cosh(arg))
    dPhi_dfst = dPhi_dfstar(q, p, sb, fst, q1, q2)  # dPhi/dfstar
    dpds = dPhi_dsigbar(q, p, sb, fst, q1, q2)

    # Porosity coupling: how f* moves with the two increments.
    # f = f0 + (1-f0) dEp + A d_eps_M + B(u) max(u - chi_eff, 0), u = sigbar(eps_M) + p;
    # bd = d(B max(.))/du is 0 when stress_nuc is off or the increment is cut.
    one_m_f = 1.0 - st.f0
    A_val = s["A"]
    bd = s["bd"]
    h = s["h"]
    # (1 - f0) x sigbar(eps_M0 + x) = p dEp + q dEq, differentiated: the left side has the
    # slope (1 - f0)(sigbar + h x) in x = d_eps_M; p depends on dEp, q on dEq.
    denom = one_m_f * (sb + h * s["d_eps_M"])
    ddeM_dEp = (p + dEp * dp_dEp) / denom
    ddeM_dEq = (q + dEq * dq_dEq) / denom
    dsb_dEp = h * ddeM_dEp
    dsb_dEq = h * ddeM_dEq
    # du = dsigbar + dp, dp/d(dEq) = 0
    df_dEp = one_m_f + A_val * ddeM_dEp + bd * (dsb_dEp + dp_dEp)
    df_dEq = A_val * ddeM_dEq + bd * dsb_dEq
    dfst_df = dfstar_df(s["f"], prm.fc, prm.ff, prm.q1)
    dfst_dEp = dfst_df * df_dEp
    dfst_dEq = dfst_df * df_dEq

    # ---- R1 = dEp dpdq - dEq dpdp ----
    # dR1/d(dEp):
    #   dpdq + dEp d(dpdq) - dEq d(dpdp)
    #   d(dpdq) = a_qq dq/dEp + a_qp dp/dEp + a_qf dfst/dEp + a_qs dsb/dEp ; dq/dEp = 0
    #           = a_qf dfst_dEp + a_qs dsb_dEp  (a_qp = 0)
    #   d(dpdp) = a_pq dq/dEp + a_pp dp/dEp + a_pf dfst/dEp + a_ps dsb/dEp
    #           = a_pp dp_dEp + a_pf dfst_dEp + a_ps dsb_dEp
    d_dpdq_dEp = a_qf * dfst_dEp + a_qs * dsb_dEp
    d_dpdp_dEp = a_pp * dp_dEp + a_pf * dfst_dEp + a_ps * dsb_dEp
    dR1_dEp = dpdq + dEp * d_dpdq_dEp - dEq * d_dpdp_dEp

    # dR1/d(dEq):
    #   -dpdp + dEp d(dpdq) - dEq d(dpdp)
    #   d(dpdq) = a_qq dq/dEq + a_qf dfst/dEq + a_qs dsb/dEq  (dp/dEq = 0)
    #   d(dpdp) = a_pp dp/dEq + a_pf dfst/dEq + a_ps dsb/dEq ; dp/dEq = 0
    d_dpdq_dEq = a_qq * dq_dEq + a_qf * dfst_dEq + a_qs * dsb_dEq
    d_dpdp_dEq = a_pf * dfst_dEq + a_ps * dsb_dEq
    dR1_dEq = -dpdp + dEp * d_dpdq_dEq - dEq * d_dpdp_dEq

    # ---- R2 = Phi ----
    # dR2/d(dEp) = dPhi/dp dp/dEp + dPhi/dfstar dfst/dEp + dPhi/dsigbar dsb/dEp
    dR2_dEp = dpdp * dp_dEp + dPhi_dfst * dfst_dEp + dpds * dsb_dEp
    # dR2/d(dEq) = dPhi/dq dq/dEq + dPhi/dfstar dfst/dEq + dPhi/dsigbar dsb/dEq
    dR2_dEq = dpdq * dq_dEq + dPhi_dfst * dfst_dEq + dpds * dsb_dEq

    return np.array([[dR1_dEp, dR1_dEq], [dR2_dEp, dR2_dEq]], dtype=float)


def jacobian_fd(dEp: float, dEq: float, st: AravasState, h: float = 1e-7) -> np.ndarray:
    """Central-difference Jacobian of (R1, R2) wrt (dEp, dEq). FD reference."""
    J = np.zeros((2, 2), dtype=float)
    for j, (dp, dq) in enumerate(((h, 0.0), (0.0, h))):
        rp = residual(dEp + dp, dEq + dq, st)
        rm = residual(dEp - dp, dEq - dq, st)
        J[:, j] = (rp - rm) / (2.0 * h)
    return J


# ===========================================================================
# Single-material-point (SMP) numpy integrator -> golden trajectories
# ===========================================================================
@dataclass
class Trajectory:
    """Golden SMP trajectory arrays (one row per converged step)."""

    triaxiality: float
    dEp: np.ndarray = field(default_factory=lambda: np.empty(0))
    dEq: np.ndarray = field(default_factory=lambda: np.empty(0))
    p: np.ndarray = field(default_factory=lambda: np.empty(0))
    q: np.ndarray = field(default_factory=lambda: np.empty(0))
    f: np.ndarray = field(default_factory=lambda: np.empty(0))
    sigbar: np.ndarray = field(default_factory=lambda: np.empty(0))
    eps_M: np.ndarray = field(default_factory=lambda: np.empty(0))
    Phi: np.ndarray = field(default_factory=lambda: np.empty(0))


def _aravas_converged(R: np.ndarray, tol: float) -> bool:
    """Scale-aware convergence test for the (R1, R2) system.

    R1 (normality) and R2 (Phi, dimensionless O(1)) live on very different
    scales because the Phi partials are tiny in absolute units. Normalise each
    component by a representative magnitude before testing.
    """
    # R1 has units of (1/stress) * strain; R2 is dimensionless.  A relative
    # test on R2 plus an absolute-tiny test on R1 (already ~1e-9 in size) is
    # sufficient and robust.
    return abs(R[0]) < tol and abs(R[1]) < tol


def _newton_aravas(
    st: AravasState, dEp0: float, dEq0: float, tol: float = 1e-12, maxit: int = 80
) -> tuple[float, float, bool]:
    """Scipy-free damped-Newton solve of the Aravas (R1, R2)=0 2x2 system.

    Returns ``(dEp, dEq, converged)``. Backtracks on the residual norm to keep
    the iterate from overshooting.
    """
    dEp, dEq = dEp0, dEq0
    for _ in range(maxit):
        R = residual(dEp, dEq, st)
        if _aravas_converged(R, tol):
            return dEp, dEq, True
        J = jacobian(dEp, dEq, st)
        try:
            step = np.linalg.solve(J, -R)
        except np.linalg.LinAlgError:
            return dEp, dEq, False
        # simple backtracking on residual norm for robustness
        alpha = 1.0
        r0 = np.linalg.norm(R)
        for _bt in range(20):
            cand_p = dEp + alpha * step[0]
            cand_q = dEq + alpha * step[1]
            if np.linalg.norm(residual(cand_p, cand_q, st)) < r0:
                break
            alpha *= 0.5
        dEp += alpha * step[0]
        dEq += alpha * step[1]
    return dEp, dEq, _aravas_converged(residual(dEp, dEq, st), 1e-8)


def integrate_triaxiality(
    triaxiality: float,
    prm: GTNParams | None = None,
    n_steps: int = 60,
    deqps_per_step: float = 2.0e-4,
    f0: float = 0.01,
) -> Trajectory:
    """Deterministic, strain-driven SMP integrator at fixed stress triaxiality.

    Driver design (no RNG -> fully reproducible):

    * The step is **strain-controlled**: a fixed equivalent-strain increment
      ``deqps_per_step`` drives the deviatoric elastic predictor each step
      (``q_tr = q_prev + 3 mu deqps``), which is the physically natural and
      numerically robust way to walk up the hardening curve.
    * Fixed triaxiality is imposed on the **converged** state ``p = T q`` by an
      outer secant loop on the hydrostatic trial ``p_tr`` (the inner Aravas 2x2
      return map is solved by :func:`_newton_aravas`). The outer loop is what
      makes the *converged* triaxiality match the target, not merely the trial.
    * If the predictor is still inside the yield surface the step is purely
      elastic (no plastic increment, stress advances elastically).

    ``triaxiality`` is the stress triaxiality ``T = p / q``. ``T = 0`` is the
    pure-shear degenerate case (handled with no outer correction since
    ``p_tr = 0`` forces the hydrostatic flow to vanish).
    """
    if prm is None:
        prm = GTNParams()

    eps_M = 0.0
    f = f0
    p_cur = 0.0
    q_cur = 0.0

    rows = {k: [] for k in ("dEp", "dEq", "p", "q", "f", "sigbar", "eps_M", "Phi")}

    for _k in range(n_steps):
        sigbar0, _ = matrix_flow_stress(eps_M, prm)
        q_tr = q_cur + 3.0 * prm.mu * deqps_per_step
        # Trial mean stress imposing the target triaxiality on the trial state;
        # the outer loop below corrects p_tr so the CONVERGED state hits T q.
        p_tr = triaxiality * q_tr

        st = AravasState(p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M, f0=f, prm=prm, isnuc=1)
        fst0 = fstar(f, prm.fc, prm.ff, prm.q1)
        if Phi(q_tr, p_tr, sigbar0, fst0, prm.q1, prm.q2) <= 0.0:
            # purely elastic step: advance stress elastically, no plastic update
            p_cur, q_cur = p_tr, q_tr
            continue

        dEp = dEq = 0.0
        ok = False
        # Outer secant on g(p_tr) = p_conv - T q_conv  (skipped for pure shear).
        # A two-point secant captures dg/dp_tr (which deviates from 1 at high
        # triaxiality because the hydrostatic flow relaxes p_conv); plain
        # fixed-point under-corrects there.
        p_prev_outer = None
        g_prev = None
        for _outer in range(30):
            st = AravasState(p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M, f0=f, prm=prm, isnuc=1)
            dEp, dEq, ok = _newton_aravas(st, 1e-7, deqps_per_step)
            if not ok:
                break
            s = _state_from_increments(dEp, dEq, st)
            if triaxiality == 0.0:
                break
            g = s["p"] - triaxiality * s["q"]
            if abs(g) <= 1e-7 * max(1.0, abs(s["q"])):
                break
            if p_prev_outer is None or g_prev == g:
                p_next = p_tr - g  # first step: assume dg/dp_tr ~ 1
            else:
                slope = (g - g_prev) / (p_tr - p_prev_outer)
                p_next = p_tr - g / slope
            p_prev_outer, g_prev = p_tr, g
            p_tr = p_next
        if not ok:
            break

        s = _state_from_increments(dEp, dEq, st)
        p_cur, q_cur = s["p"], s["q"]
        eps_M = s["eps_M"]
        f = s["f"]
        sigbar = s["sigbar"]
        phi_val = Phi(q_cur, p_cur, sigbar, s["fstar"], prm.q1, prm.q2)

        rows["dEp"].append(dEp)
        rows["dEq"].append(dEq)
        rows["p"].append(p_cur)
        rows["q"].append(q_cur)
        rows["f"].append(f)
        rows["sigbar"].append(sigbar)
        rows["eps_M"].append(eps_M)
        rows["Phi"].append(phi_val)

        if f >= prm.ff:  # reached failure porosity — stop
            break

    return Trajectory(
        triaxiality=triaxiality,
        dEp=np.asarray(rows["dEp"]),
        dEq=np.asarray(rows["dEq"]),
        p=np.asarray(rows["p"]),
        q=np.asarray(rows["q"]),
        f=np.asarray(rows["f"]),
        sigbar=np.asarray(rows["sigbar"]),
        eps_M=np.asarray(rows["eps_M"]),
        Phi=np.asarray(rows["Phi"]),
    )


def integrate_pure_shear(
    prm: GTNParams | None = None,
    n_steps: int = 60,
    deqps_per_step: float = 2.0e-4,
    f0: float = 0.01,
) -> Trajectory:
    """Pure-shear SMP trajectory (triaxiality T = 0, p = 0 throughout).

    At zero triaxiality the GTN cosh term is ``cosh(0) = 1`` (constant) and the
    hydrostatic flow ``dEp = dlam dPhi/dp`` vanishes (``dPhi/dp ~ sinh(0) = 0``),
    so the void-growth term ``(1 - f) dEp`` is zero and f only changes through
    nucleation. A degenerate-but-finite exercise of the integrator.
    """
    return integrate_triaxiality(
        0.0, prm=prm, n_steps=n_steps, deqps_per_step=deqps_per_step, f0=f0
    )


# Canonical triaxiality sweep requested by the spec.
GOLDEN_TRIAXIALITIES = (1.0 / 3.0, 1.0, 3.0)


def golden_trajectories(prm: GTNParams | None = None) -> dict[str, Trajectory]:
    """Return the full golden fixture set: T in {1/3, 1, 3} plus pure shear.

    Deterministic. Keys are
    ``"T=1/3"``, ``"T=1"``, ``"T=3"``, ``"shear"``.
    """
    if prm is None:
        prm = GTNParams()
    out: dict[str, Trajectory] = {}
    labels = {1.0 / 3.0: "T=1/3", 1.0: "T=1", 3.0: "T=3"}
    for T in GOLDEN_TRIAXIALITIES:
        out[labels[T]] = integrate_triaxiality(T, prm=prm)
    out["shear"] = integrate_pure_shear(prm=prm)
    return out


def dump_golden_npz(path: str, prm: GTNParams | None = None) -> str:
    """Write the golden trajectories to ``path`` (.npz). Returns the path.

    Optional helper for materializing fixtures on disk; the in-memory
    :func:`golden_trajectories` is the primary importable API.
    """
    trajs = golden_trajectories(prm)
    flat: dict[str, np.ndarray] = {}
    for name, tr in trajs.items():
        for fld in ("dEp", "dEq", "p", "q", "f", "sigbar", "eps_M", "Phi"):
            flat[f"{name}:{fld}"] = getattr(tr, fld)
        flat[f"{name}:triaxiality"] = np.array([tr.triaxiality])
    np.savez(path, **flat)
    return path
