"""Coupled multi-mechanism return ``multiflow_return`` and its assembler.

Flows share one von Mises stress, so the assembled Jacobian carries the shared
``-3 mu`` off-diagonal; the active set drops any flow driven to ``dlam < 0``.
Results are checked against independent NumPy oracles (KKT active-set Newton,
scalar-in-sigma_eq bisections) and against the single-flow J2 return.
"""

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.j2_small_strain import elastic_predictor, j2_newton_return
from ticonstit.bricks.multi_flow import (
    J2MisesFlow,
    NortonCreepFlow,
    assemble_multiflow_residual,
    multiflow_return,
)
from ticonstit.MechBase import MechBase
from ticonstit.Stress_models.PlasticityModels import PowerLawSimp


@ti.data_oriented
class _StrainScaledLinearFlow:
    """Test-only linear-hardening ``FlowLaw`` whose residual is scaled by a tiny ``k``.

    Consistency ``σeq = Y + h·Δλ`` (linear isotropic hardening: yield ``Y``, modulus
    ``h``), written as the residual ``f = k·(σeq − Y − h·Δλ)`` with a tiny multiplier
    ``k``. The root (``σeq = Y + h·Δλ``) is INDEPENDENT of ``k`` — and so is the
    Newton step ``dx = −J⁻¹·F`` (a per-row left-scaling of ``F``/``J`` cancels in
    ``J⁻¹·F``). But ``k`` scales this flow's whole Jacobian ROW by ``k`` while a
    sibling J2 flow's row stays ~1e11, so the assembled 2×2's column-Hadamard ratio
    ``|det J|/∏‖col_j‖`` collapses toward ``_SINGULAR_HADAMARD_RTOL = 1e-12``: the
    column-only singular-guard would spuriously bail on this well-conditioned system.
    The row-equilibrated guard sees the true (good) conditioning and converges.

    ``static_yield`` returns the PHYSICAL (unscaled) ``(Y, h)`` — the gate/seed are
    stress-unit quantities the ``k`` residual-scaling must not touch (the driver
    seeds ``Δλ ≈ (σeq_tr − Y)/(3μ + h)``, a strain).
    """

    def __init__(self, Y, h, k):
        self.Y = float(Y)
        self.h = float(h)
        self.k = float(k)

    @ti.func
    def yield_residual(self, sigma_eq, dlam, p_n, T, Dt):
        return self.k * (sigma_eq - self.Y - self.h * dlam)

    @ti.func
    def flow_direction(self, sigma_eq, dlam, p_n, T, Dt):
        return self.k

    @ti.func
    def hardening_rate(self, sigma_eq, dlam, p_n, T, Dt):
        return -self.k * self.h

    @ti.func
    def static_yield(self, p_n, T):
        return self.Y, self.h


# Elastic constants (steel-like).
_E = 210.0e9
_NU = 0.3
_MU = _E / (2.0 * (1.0 + _NU))

_RTOL_F64 = 1e-10
_TOL = 1.0e-4
_MAX_ITER = 50
_LS_MAX_ITER = 10
_LS_ALPHA = 1.0e-4
# j2_newton_return uses an Armijo backtracking with its own constant; the
# converged root is identical (both stop at residual < _TOL).
_ARMIJO_MAX_ITER = 10
_ARMIJO_ALPHA = 0.1

# One rate-independent power-law flow for the single-flow reduction (H≡1, Q≡1 ⇒
# f = σeq − R(p)). SAME law object feeds the J2 reference so the reduction is a
# like-for-like comparison.
_LAW_PARAMS = {"sigma0": 250.0e6, "K": 800.0e6, "n": 0.3, "p0": 1.0e-4}
_LAW = PowerLawSimp(_LAW_PARAMS)
_FLOWS1 = (J2MisesFlow(_LAW),)

# Two power-law flows with the SAME yield (250 MPa) but DIFFERENT hardening
# moduli — they compete through the shared σeq. Equal yield keeps BOTH genuinely
# active under one shared stress (they equalise at R_A(Δλ_A)=R_B(Δλ_B)=σeq with
# both Δλ>0); flows with DIFFERENT yields cannot both stay active with a single
# shared stress — the lower-yield flow pins σeq and the higher-yield one wants a
# negative Δλ, which is the active-set case.
_LAW_A_PARAMS = {"sigma0": 250.0e6, "K": 500.0e6, "n": 0.30, "p0": 1.0e-4}
_LAW_B_PARAMS = {"sigma0": 250.0e6, "K": 900.0e6, "n": 0.20, "p0": 1.0e-4}
_LAW_A = PowerLawSimp(_LAW_A_PARAMS)
_LAW_B = PowerLawSimp(_LAW_B_PARAMS)
_FLOWS2 = (J2MisesFlow(_LAW_A), J2MisesFlow(_LAW_B))

# Two power-law flows with DIFFERENT yields — the active-set case. LO yields
# at 250 MPa, HI at 400 MPa. At a trial state above BOTH yields both static gates
# trip (both START active), but a modest strain shrinks the shared σeq (once the
# low-yield flow relaxes it) below 400 MPa — so the high-yield flow can no longer
# stay active under the single shared stress and would want an unphysical Δλ < 0.
# The active-set must deactivate it (Δλ_HI → 0 exactly) and let the low-yield flow
# solve as if alone.
_LAW_LO_PARAMS = {"sigma0": 250.0e6, "K": 500.0e6, "n": 0.30, "p0": 1.0e-4}
_LAW_HI_PARAMS = {"sigma0": 400.0e6, "K": 900.0e6, "n": 0.20, "p0": 1.0e-4}
_LAW_LO = PowerLawSimp(_LAW_LO_PARAMS)
_LAW_HI = PowerLawSimp(_LAW_HI_PARAMS)
_FLOWS_MIXED = (J2MisesFlow(_LAW_LO), J2MisesFlow(_LAW_HI))

# THREE competing power-law (``ti.pow``) flows with DIFFERENT yields
# (250 / 350 / 410 MPa). At εxx≈2.6e-3 (σeq_tr≈420 MPa) all three
# static gates trip so ALL THREE start active, but once the lowest-yield flow
# relaxes the shared σeq (down to ≈275 MPa) the two higher-yield flows can no
# longer yield under the single shared stress and are driven Δλ<0 — both MUST
# deactivate, leaving flow-0 alone. This is the crossing case: WITHOUT the
# in-domain floor on the hardening argument, driving a flow Δλ<0 feeds a NEGATIVE
# peeq to ``PowerLawSimp.get_R``'s ``ti.pow(base<0, n<1)`` → NaN → the branchless
# deactivation over-kills EVERY flow → the brick silently returns the elastic
# dlam=[0,0,0]; this trio guards the in-domain floor.
_LAW_3A_PARAMS = {"sigma0": 250.0e6, "K": 500.0e6, "n": 0.30, "p0": 1.0e-4}
_LAW_3B_PARAMS = {"sigma0": 350.0e6, "K": 700.0e6, "n": 0.25, "p0": 1.0e-4}
_LAW_3C_PARAMS = {"sigma0": 410.0e6, "K": 900.0e6, "n": 0.20, "p0": 1.0e-4}
_LAW_3A = PowerLawSimp(_LAW_3A_PARAMS)
_LAW_3B = PowerLawSimp(_LAW_3B_PARAMS)
_LAW_3C = PowerLawSimp(_LAW_3C_PARAMS)
_FLOWS3 = (J2MisesFlow(_LAW_3A), J2MisesFlow(_LAW_3B), J2MisesFlow(_LAW_3C))

# Two-mechanism fixture: rate-INDEPENDENT J2 plasticity (yields at
# 250 MPa) + rate-DEPENDENT Norton creep ``ε̇ᵖ = A·σeq^n``, COMPETING through one
# shared von Mises stress. A (Norton coefficient) and n=3 are tuned so that at the
# relaxed σeq ≈ 300 MPa the creep multiplier Δλ_c is comparable to the plastic Δλ_p
# — both mechanisms are genuinely active (see test_two_flow_oracle).
_CREEP_PLASTIC_PARAMS = {"sigma0": 250.0e6, "K": 800.0e6, "n": 0.30, "p0": 1.0e-4}
_CREEP_PLASTIC_LAW = PowerLawSimp(_CREEP_PLASTIC_PARAMS)
_CREEP_A = 2.0e-29  # Norton coefficient (ε̇ = A·σeq^n, σeq in Pa)
_CREEP_N = 3.0  # Norton exponent
# Large seed slope ⇒ the driver seeds Δλ_c ≈ 0 (creep grown by the coupled Newton);
# ≫ 3μ ≈ 2.4e11 so the seed denominator 3μ + slope is slope-dominated.
_CREEP_SEED_SLOPE = 1.0e13
_CREEP_FLOW = NortonCreepFlow(_CREEP_A, _CREEP_N, _CREEP_SEED_SLOPE)
_FLOWS_CREEP = (J2MisesFlow(_CREEP_PLASTIC_LAW), _CREEP_FLOW)

# Row-scale fixture: a J2 power-law plastic flow (stress-scale residual
# row ~1e8) competing with a strain-scaled LINEAR flow whose residual — and whole
# Jacobian row — is multiplied by k=1e-14 (~1e-3-and-smaller row). Same 250 MPa
# yield so BOTH stay active; the coupled 2×2 is genuinely well-conditioned (the k
# left-scaling cancels in the Newton step) yet the column-only Hadamard guard would
# bail on it — the row-equilibrated guard is what makes it converge.
_ROWSCALE_PLASTIC_PARAMS = {"sigma0": 250.0e6, "K": 800.0e6, "n": 0.30, "p0": 1.0e-4}
_ROWSCALE_PLASTIC_LAW = PowerLawSimp(_ROWSCALE_PLASTIC_PARAMS)
_ROWSCALE_Y = 250.0e6  # linear-flow yield (matches the plastic flow ⇒ both active)
_ROWSCALE_H = 2.0e11  # linear-flow hardening modulus (comparable to 3μ)
_ROWSCALE_K = 1.0e-14  # residual row-scale multiplier (collapses the column-Hadamard ratio)
_ROWSCALE_FLOW = _StrainScaledLinearFlow(_ROWSCALE_Y, _ROWSCALE_H, _ROWSCALE_K)
_FLOWS_ROWSCALE = (J2MisesFlow(_ROWSCALE_PLASTIC_LAW), _ROWSCALE_FLOW)

_MECH = MechBase(is_eng=2, ti_type=ti.f64)


def _canonical_stiffness_np() -> np.ndarray:
    Lmat, _K, _shear, _lame = _MECH.Lmat_E_nu(float(_E), float(_NU))
    return Lmat.to_numpy().reshape(6, 6)


# NumPy oracles for the PowerLawSimp hardening (independent of the Taichi law).
def _plaw_R(params, p):
    return params["sigma0"] + params["K"] * (
        (p + params["p0"]) ** params["n"] - params["p0"] ** params["n"]
    )


def _plaw_dR(params, p):
    return params["K"] * params["n"] * (p + params["p0"]) ** (params["n"] - 1.0)


def _kkt_oracle_active_set(params_list, peeq0_list, sigma_eq_tr, mu):
    """Independent NumPy active-set KKT oracle for competing isotropic Mises flows.

    Solves the SHARED-σeq coupled return with a plain NumPy dense Newton on the
    reduced (active-only) system, dropping any flow whose Δλ goes negative, until
    the active set settles — the KKT closest-point projection, implemented
    entirely independently of the Taichi brick (does NOT call ``multiflow_return``).

    Each active flow ``a`` satisfies ``σeq − R_a(p_a + Δλ_a) = 0`` with the shared
    ``σeq = σeq_tr − 3μ·Σ_{b active} Δλ_b`` (rate-free / thermal-free power-law
    flows: ``H≡1``, ``Q≡1``). The reduced Jacobian is ``J[k,l] = −3μ − δ_kl·dR_k``
    — the same shared ``−3μ`` off-diagonal the brick assembles.

    Returns ``(dlam[nf], sigma_eq_star, active[nf])``.
    """
    nf = len(params_list)

    # Same in-domain floor the brick applies (peeq ≥ 0): keeps the reduced Newton
    # finite when a provisionally-active flow is driven Δλ<0 (the (peeq+p0)^n base
    # would otherwise go negative → NaN). A no-op once Δλ≥0, so it never touches
    # the settled single-flow answer. This is an independent NumPy re-derivation of
    # the KKT projection — it does NOT call the Taichi brick.
    def _R(i, dl):
        return _plaw_R(params_list[i], max(peeq0_list[i] + dl, 0.0))

    def _dR(i, dl):
        return _plaw_dR(params_list[i], max(peeq0_list[i] + dl, 0.0))

    # Initial active set: every flow whose rate-free static overstress trips.
    active = np.array([(sigma_eq_tr - _R(i, 0.0)) > 0.0 for i in range(nf)])
    dlam = np.zeros(nf)
    # ≤ nf+1 outer passes: each pass drops ≥1 flow, so the set settles.
    for _ in range(nf + 1):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        x = np.zeros(idx.size)
        for _it in range(200):  # dense reduced Newton (quadratic → fast)
            seq = sigma_eq_tr - 3.0 * mu * x.sum()
            F = np.array([seq - _R(i, x[k]) for k, i in enumerate(idx)])
            if np.linalg.norm(F) < 1e-7:
                break
            J = -3.0 * mu * np.ones((idx.size, idx.size))
            for k, i in enumerate(idx):
                J[k, k] += -_dR(i, x[k])
            x = x + np.linalg.solve(J, -F)
        dl_full = np.zeros(nf)
        dl_full[idx] = x
        # Drop any active flow driven Δλ<0 (or NaN): it cannot yield under the
        # shared σeq. NaN-robust: ``~(dl >= 0)`` is True for NaN too.
        drop = active & ~(dl_full >= 0.0)
        if drop.any():
            active[drop] = False
            continue
        dlam = dl_full
        break
    sigma_eq_star = sigma_eq_tr - 3.0 * mu * dlam.sum()
    return dlam, sigma_eq_star, active


def _two_mechanism_oracle(plastic_params, peeq_p0, A, n_creep, sigma_eq_tr, mu, Dt):
    """Independent NumPy oracle: J2 plasticity + Norton creep sharing one σeq.

    Solves the coupled MultiSurfJ2IsoFlow return for a rate-independent
    J2 plastic flow and a Norton creep flow (``test_two_flow_oracle``)
    WITHOUT calling the Taichi brick — and by a DIFFERENT formulation from the
    brick's 2×2 Newton, so it is a genuine oracle. The coupled 2-unknown
    ``[Δλ_p, Δλ_c]`` system is reduced to a SINGLE scalar equation in the shared
    equivalent stress ``σeq`` and bisected:

        Δλ_p(σeq) = R_p⁻¹(σeq) − p_n         (plastic consistency, inverted)
        Δλ_c(σeq) = Δt·A·σeq^n               (Norton creep, explicit)
        g(σeq)    = Δλ_p(σeq) + Δλ_c(σeq) − (σeq_tr − σeq)/(3μ) = 0

    Every term of ``g`` is strictly increasing in ``σeq`` (both multipliers grow
    with σeq and so does the ``+σeq/3μ`` relaxation term), so ``g`` is monotone and
    a bisection on ``σeq ∈ [R_p(p_n), σeq_tr]`` converges to the unique root.
    ``R_p⁻¹`` is the closed-form inverse of the ``PowerLawSimp`` hardening
    ``R_p(p) = σ0 + K[(p + p0)^m − p0^m]`` (``m`` = its exponent).

    Args mirror the brick's physics params. Returns ``(dlam_p, dlam_c,
    sigma_eq_star)``.
    """
    s0 = plastic_params["sigma0"]
    K = plastic_params["K"]
    m = plastic_params["n"]
    p0 = plastic_params["p0"]

    def dlam_p(seq):
        # Inverse of R_p: (p + p0)^m = (seq − s0)/K + p0^m.
        inner = (seq - s0) / K + p0**m
        return inner ** (1.0 / m) - p0 - peeq_p0

    def dlam_c(seq):
        return Dt * A * seq**n_creep

    def g(seq):
        return dlam_p(seq) + dlam_c(seq) - (sigma_eq_tr - seq) / (3.0 * mu)

    lo = _plaw_R(plastic_params, peeq_p0)  # plastic just active ⇒ Δλ_p = 0 ⇒ g < 0
    hi = sigma_eq_tr  # Δλ_p, Δλ_c > 0 and zero relaxation term ⇒ g > 0
    assert g(lo) < 0.0 < g(hi), "oracle bracket does not straddle the root"
    for _ in range(200):  # bisection — well past f64 precision for this bracket
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    seq_star = 0.5 * (lo + hi)
    return dlam_p(seq_star), dlam_c(seq_star), seq_star


def _rowscale_oracle(plastic_params, peeq_p0, Y_lin, h_lin, sigma_eq_tr, mu):
    """Independent NumPy solve: J2 power-law flow + linear-hardening flow, one σeq.

    Oracle for ``test_rowscale_mixed_conditioning``. Solves
    the coupled shared-σeq return for a rate-independent J2 power-law flow and a
    linear-hardening flow WITHOUT calling the Taichi brick, by reducing the 2-unknown
    ``[Δλ_p, Δλ_l]`` system to a SINGLE scalar in the shared equivalent stress
    ``σeq`` and bisecting (same formulation as :func:`_two_mechanism_oracle`, linear
    flow in place of Norton creep):

        Δλ_p(σeq) = R_p⁻¹(σeq) − p_n          (plastic consistency, inverted)
        Δλ_l(σeq) = (σeq − Y_lin)/h_lin        (linear hardening, explicit)
        g(σeq)    = Δλ_p + Δλ_l − (σeq_tr − σeq)/(3μ) = 0

    Every term is strictly increasing in ``σeq`` so ``g`` is monotone; bisect on
    ``σeq ∈ [max(R_p(p_n), Y_lin), σeq_tr]``. The linear flow's residual scale ``k``
    is IRRELEVANT to the root (it cancels), so the oracle never sees it. Returns
    ``(dlam_p, dlam_l, sigma_eq_star)``.
    """
    s0 = plastic_params["sigma0"]
    K = plastic_params["K"]
    m = plastic_params["n"]
    p0 = plastic_params["p0"]

    def dlam_p(seq):
        inner = (seq - s0) / K + p0**m
        return inner ** (1.0 / m) - p0 - peeq_p0

    def dlam_l(seq):
        return (seq - Y_lin) / h_lin

    def g(seq):
        return dlam_p(seq) + dlam_l(seq) - (sigma_eq_tr - seq) / (3.0 * mu)

    lo = max(_plaw_R(plastic_params, peeq_p0), Y_lin)  # both just active ⇒ g < 0
    hi = sigma_eq_tr  # both multipliers > 0, zero relaxation term ⇒ g > 0
    assert g(lo) < 0.0 < g(hi), "row-scale oracle bracket does not straddle the root"
    for _ in range(200):  # bisection — well past f64 precision for this bracket
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    seq_star = 0.5 * (lo + hi)
    return dlam_p(seq_star), dlam_l(seq_star), seq_star


# --------------------------------------------------------------------------- #
# Module-scope kernel drivers (compiled once, cached) + lazy fields
# --------------------------------------------------------------------------- #
@ti.kernel
def _drive_multiflow1(
    C: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    peeq0: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    peeq_vec = ti.Vector([peeq0], dt=ti.f64)
    sig, peeq_upd, dlam, conv = multiflow_return(
        sig_n[None],
        d_eps[None],
        peeq_vec,
        _FLOWS1,
        C[None],
        mu,
        Dt,
        T,
        tol,
        max_iter,
        ls_max_iter,
        ls_alpha,
    )
    sig_out[None] = sig
    out_scal[0] = 1.0 if conv else 0.0
    out_scal[1] = peeq_upd[0]
    out_scal[2] = dlam[0]


@ti.kernel
def _drive_multiflow2(
    C: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    p0a: ti.f64,
    p0b: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    peeq_vec = ti.Vector([p0a, p0b], dt=ti.f64)
    sig, peeq_upd, dlam, conv = multiflow_return(
        sig_n[None],
        d_eps[None],
        peeq_vec,
        _FLOWS2,
        C[None],
        mu,
        Dt,
        T,
        tol,
        max_iter,
        ls_max_iter,
        ls_alpha,
    )
    sig_out[None] = sig
    out_scal[0] = 1.0 if conv else 0.0
    out_scal[1] = dlam[0]
    out_scal[2] = dlam[1]
    out_scal[3] = peeq_upd[0]
    out_scal[4] = peeq_upd[1]


@ti.kernel
def _drive_multiflow_mixed(
    C: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    p0a: ti.f64,
    p0b: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    peeq_vec = ti.Vector([p0a, p0b], dt=ti.f64)
    sig, peeq_upd, dlam, conv = multiflow_return(
        sig_n[None],
        d_eps[None],
        peeq_vec,
        _FLOWS_MIXED,
        C[None],
        mu,
        Dt,
        T,
        tol,
        max_iter,
        ls_max_iter,
        ls_alpha,
    )
    sig_out[None] = sig
    out_scal[0] = 1.0 if conv else 0.0
    out_scal[1] = dlam[0]
    out_scal[2] = dlam[1]
    out_scal[3] = peeq_upd[0]
    out_scal[4] = peeq_upd[1]


@ti.kernel
def _drive_multiflow3(
    C: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    p0a: ti.f64,
    p0b: ti.f64,
    p0c: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    peeq_vec = ti.Vector([p0a, p0b, p0c], dt=ti.f64)
    sig, peeq_upd, dlam, conv = multiflow_return(
        sig_n[None],
        d_eps[None],
        peeq_vec,
        _FLOWS3,
        C[None],
        mu,
        Dt,
        T,
        tol,
        max_iter,
        ls_max_iter,
        ls_alpha,
    )
    sig_out[None] = sig
    out_scal[0] = 1.0 if conv else 0.0
    out_scal[1] = dlam[0]
    out_scal[2] = dlam[1]
    out_scal[3] = dlam[2]
    out_scal[4] = peeq_upd[0]
    out_scal[5] = peeq_upd[1]
    out_scal[6] = peeq_upd[2]


@ti.kernel
def _drive_multiflow_creep(
    C: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    p0a: ti.f64,
    p0b: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    # Flow 0 = rate-independent J2 plasticity; flow 1 = Norton creep, sharing σeq.
    peeq_vec = ti.Vector([p0a, p0b], dt=ti.f64)
    sig, peeq_upd, dlam, conv = multiflow_return(
        sig_n[None],
        d_eps[None],
        peeq_vec,
        _FLOWS_CREEP,
        C[None],
        mu,
        Dt,
        T,
        tol,
        max_iter,
        ls_max_iter,
        ls_alpha,
    )
    sig_out[None] = sig
    out_scal[0] = 1.0 if conv else 0.0
    out_scal[1] = dlam[0]
    out_scal[2] = dlam[1]
    out_scal[3] = peeq_upd[0]
    out_scal[4] = peeq_upd[1]


@ti.kernel
def _drive_multiflow_rowscale(
    C: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    p0a: ti.f64,
    p0b: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    tol: ti.f64,
    max_iter: ti.i32,
    ls_max_iter: ti.i32,
    ls_alpha: ti.f64,
):
    # Flow 0 = J2 power-law plasticity (stress-scale row); flow 1 = strain-scaled
    # linear flow (k-scaled row). Row-scale-mixed but well-conditioned — exercises
    # the row-equilibrated singular-Jacobian guard.
    peeq_vec = ti.Vector([p0a, p0b], dt=ti.f64)
    sig, peeq_upd, dlam, conv = multiflow_return(
        sig_n[None],
        d_eps[None],
        peeq_vec,
        _FLOWS_ROWSCALE,
        C[None],
        mu,
        Dt,
        T,
        tol,
        max_iter,
        ls_max_iter,
        ls_alpha,
    )
    sig_out[None] = sig
    out_scal[0] = 1.0 if conv else 0.0
    out_scal[1] = dlam[0]
    out_scal[2] = dlam[1]
    out_scal[3] = peeq_upd[0]
    out_scal[4] = peeq_upd[1]


@ti.kernel
def _drive_j2(
    C: ti.template(),
    law: ti.template(),
    sig_n: ti.template(),
    d_eps: ti.template(),
    sig_out: ti.template(),
    out_scal: ti.template(),
    mu: ti.f64,
    peeq_n: ti.f64,
    Dt: ti.f64,
    T: ti.f64,
    yield_scale: ti.f64,
    max_iter: ti.i32,
    tol: ti.f64,
    armijo_max_iter: ti.i32,
    armijo_alpha: ti.f64,
):
    sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sig_n[None], C[None], d_eps[None])
    dl, sig_upd, peeq_upd, conv = j2_newton_return(
        sigma_tr,
        sigma_eq_tr,
        s_tr,
        C[None],
        mu,
        peeq_n,
        Dt,
        T,
        yield_scale,
        law,
        max_iter,
        tol,
        armijo_max_iter,
        armijo_alpha,
    )
    sig_out[None] = sig_upd
    out_scal[0] = 1.0 if conv else 0.0
    out_scal[1] = peeq_upd
    out_scal[2] = dl


@ti.kernel
def _drive_assemble2(
    dY_in: ti.template(),
    peeq_in: ti.template(),
    F_out: ti.template(),
    J_out: ti.template(),
    sigma_eq_tr: ti.f64,
    mu: ti.f64,
    T: ti.f64,
    Dt: ti.f64,
):
    # All-ones active mask: the masked assembler is the plain coupled assembler.
    active = ti.Vector([1.0, 1.0], dt=ti.f64)
    F, J = assemble_multiflow_residual(
        dY_in[None], _FLOWS2, sigma_eq_tr, mu, peeq_in[None], T, Dt, active
    )
    F_out[None] = F
    J_out[None] = J


_FIELDS: dict = {}


def _fields():
    if not _FIELDS:
        C = ti.Matrix.field(6, 6, ti.f64, shape=())
        C.from_numpy(_canonical_stiffness_np())
        _FIELDS["C"] = C
        _FIELDS["sig_n"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["d_eps"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["sig_out"] = ti.Vector.field(6, ti.f64, shape=())
        _FIELDS["out_scal"] = ti.field(ti.f64, shape=8)
        _FIELDS["dY2"] = ti.Vector.field(2, ti.f64, shape=())
        _FIELDS["peeq2"] = ti.Vector.field(2, ti.f64, shape=())
        _FIELDS["F2"] = ti.Vector.field(2, ti.f64, shape=())
        _FIELDS["J2"] = ti.Matrix.field(2, 2, ti.f64, shape=())
    return _FIELDS


def _axial(axial: float) -> np.ndarray:
    de = np.zeros(6)
    de[0] = axial
    return de


def _sigma_eq_np(sig6: np.ndarray) -> float:
    """von Mises equivalent of a Voigt 6-vector (tensorial shear, canonical
    order) — an independent NumPy check of the stress the brick returns."""
    hydro = (sig6[0] + sig6[1] + sig6[2]) / 3.0
    s = sig6.copy()
    s[0] -= hydro
    s[1] -= hydro
    s[2] -= hydro
    # s:s with the tensorial-shear Voigt metric diag(1,1,1,2,2,2).
    ss = s[0] ** 2 + s[1] ** 2 + s[2] ** 2 + 2.0 * (s[3] ** 2 + s[4] ** 2 + s[5] ** 2)
    return float(np.sqrt(1.5 * ss))


def _trial_sigma_eq_np(sig_n_np: np.ndarray, d_eps_np: np.ndarray) -> float:
    C = _canonical_stiffness_np()
    return _sigma_eq_np(sig_n_np + C @ d_eps_np)


# --------------------------------------------------------------------------- #
# Python drive helpers
# --------------------------------------------------------------------------- #
def _drive_mf1(sig_n_np, d_eps_np, peeq0, Dt=1.0, tol=_TOL, max_iter=_MAX_ITER):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _drive_multiflow1(
        f["C"],
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq0),
        float(Dt),
        300.0,
        float(tol),
        int(max_iter),
        int(_LS_MAX_ITER),
        float(_LS_ALPHA),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "converged": bool(scal[0] > 0.5),
        "peeq_out": float(scal[1]),
        "dlam": float(scal[2]),
    }


def _drive_mf2(sig_n_np, d_eps_np, peeq0a, peeq0b, Dt=1.0, tol=_TOL):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _drive_multiflow2(
        f["C"],
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq0a),
        float(peeq0b),
        float(Dt),
        300.0,
        float(tol),
        int(_MAX_ITER),
        int(_LS_MAX_ITER),
        float(_LS_ALPHA),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "converged": bool(scal[0] > 0.5),
        "dlam": np.array([float(scal[1]), float(scal[2])]),
        "peeq_out": np.array([float(scal[3]), float(scal[4])]),
    }


def _drive_mf_mixed(sig_n_np, d_eps_np, peeq0a, peeq0b, Dt=1.0, tol=_TOL):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _drive_multiflow_mixed(
        f["C"],
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq0a),
        float(peeq0b),
        float(Dt),
        300.0,
        float(tol),
        int(_MAX_ITER),
        int(_LS_MAX_ITER),
        float(_LS_ALPHA),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "converged": bool(scal[0] > 0.5),
        "dlam": np.array([float(scal[1]), float(scal[2])]),
        "peeq_out": np.array([float(scal[3]), float(scal[4])]),
    }


def _drive_mf3(sig_n_np, d_eps_np, p0a, p0b, p0c, Dt=1.0, tol=_TOL):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _drive_multiflow3(
        f["C"],
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(p0a),
        float(p0b),
        float(p0c),
        float(Dt),
        300.0,
        float(tol),
        int(_MAX_ITER),
        int(_LS_MAX_ITER),
        float(_LS_ALPHA),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "converged": bool(scal[0] > 0.5),
        "dlam": np.array([float(scal[1]), float(scal[2]), float(scal[3])]),
        "peeq_out": np.array([float(scal[4]), float(scal[5]), float(scal[6])]),
    }


def _drive_mf_creep(sig_n_np, d_eps_np, peeq0a, peeq0b, Dt=1.0, T=300.0, tol=_TOL):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _drive_multiflow_creep(
        f["C"],
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq0a),
        float(peeq0b),
        float(Dt),
        float(T),
        float(tol),
        int(_MAX_ITER),
        int(_LS_MAX_ITER),
        float(_LS_ALPHA),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "converged": bool(scal[0] > 0.5),
        "dlam": np.array([float(scal[1]), float(scal[2])]),
        "peeq_out": np.array([float(scal[3]), float(scal[4])]),
    }


def _drive_mf_rowscale(sig_n_np, d_eps_np, peeq0a, peeq0b, Dt=1.0, T=300.0, tol=_TOL):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _drive_multiflow_rowscale(
        f["C"],
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq0a),
        float(peeq0b),
        float(Dt),
        float(T),
        float(tol),
        int(_MAX_ITER),
        int(_LS_MAX_ITER),
        float(_LS_ALPHA),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "converged": bool(scal[0] > 0.5),
        "dlam": np.array([float(scal[1]), float(scal[2])]),
        "peeq_out": np.array([float(scal[3]), float(scal[4])]),
    }


def _drive_j2_ref(law, sig_n_np, d_eps_np, peeq_n, Dt=1.0, tol=_TOL):
    f = _fields()
    f["sig_n"].from_numpy(np.ascontiguousarray(sig_n_np, dtype=np.float64).reshape(6))
    f["d_eps"].from_numpy(np.ascontiguousarray(d_eps_np, dtype=np.float64).reshape(6))
    _drive_j2(
        f["C"],
        law,
        f["sig_n"],
        f["d_eps"],
        f["sig_out"],
        f["out_scal"],
        float(_MU),
        float(peeq_n),
        float(Dt),
        300.0,
        1.0,
        int(_MAX_ITER),
        float(tol),
        int(_ARMIJO_MAX_ITER),
        float(_ARMIJO_ALPHA),
    )
    scal = f["out_scal"].to_numpy()
    return {
        "sigma_out": f["sig_out"].to_numpy().reshape(6),
        "converged": bool(scal[0] > 0.5),
        "peeq_out": float(scal[1]),
        "dlam": float(scal[2]),
    }


def _drive_assemble(dY_np, peeq_np, sigma_eq_tr, Dt=1.0, T=300.0):
    f = _fields()
    f["dY2"].from_numpy(np.ascontiguousarray(dY_np, dtype=np.float64).reshape(2))
    f["peeq2"].from_numpy(np.ascontiguousarray(peeq_np, dtype=np.float64).reshape(2))
    _drive_assemble2(
        f["dY2"],
        f["peeq2"],
        f["F2"],
        f["J2"],
        float(sigma_eq_tr),
        float(_MU),
        float(T),
        float(Dt),
    )
    return f["F2"].to_numpy().reshape(2), f["J2"].to_numpy().reshape(2, 2)


# ===========================================================================
# Tests
# ===========================================================================
class TestMultiFlowBrick:
    """``multiflow_return`` against single-flow J2 and independent oracles."""

    def test_two_flow_smoke_converges(self, skip_if_no_taichi):
        """Two equal-yield J2 flows both flow and the equivalent stress shrinks."""
        d = _axial(6.0e-3)
        r = _drive_mf2(np.zeros(6), d, 0.0, 0.0)
        assert r["converged"] is True
        assert r["dlam"][0] > 0.0 and r["dlam"][1] > 0.0
        np.testing.assert_allclose(r["peeq_out"], r["dlam"], rtol=_RTOL_F64)
        seq_tr = _trial_sigma_eq_np(np.zeros(6), d)
        assert _sigma_eq_np(r["sigma_out"]) < seq_tr

    def test_assembler_shared_stress_coupling(self, skip_if_no_taichi):
        """F and J match the oracle; the off-diagonal is the shared ``-3 mu``."""
        sigma_eq_tr = 4.0e8
        dY = np.array([1.0e-3, 2.0e-3])
        peeq = np.array([5.0e-4, 1.0e-3])
        F, J = _drive_assemble(dY, peeq, sigma_eq_tr)

        sigma_eq = sigma_eq_tr - 3.0 * _MU * (dY[0] + dY[1])
        R_a = _plaw_R(_LAW_A_PARAMS, peeq[0] + dY[0])
        R_b = _plaw_R(_LAW_B_PARAMS, peeq[1] + dY[1])
        dR_a = _plaw_dR(_LAW_A_PARAMS, peeq[0] + dY[0])
        dR_b = _plaw_dR(_LAW_B_PARAMS, peeq[1] + dY[1])
        F_exp = np.array([sigma_eq - R_a, sigma_eq - R_b])
        J_exp = np.array(
            [
                [-3.0 * _MU - dR_a, -3.0 * _MU],
                [-3.0 * _MU, -3.0 * _MU - dR_b],
            ]
        )
        np.testing.assert_allclose(F, F_exp, rtol=_RTOL_F64)
        np.testing.assert_allclose(J, J_exp, rtol=_RTOL_F64)
        assert abs(J[0, 1]) > 1e9, "off-diagonal coupling collapsed to ~0 (uncoupled)"

    def test_singleflow_reduces_to_j2(self, skip_if_no_taichi):
        """One J2 flow through ``multiflow_return`` reproduces ``j2_newton_return``."""
        d = _axial(5.0e-2)
        mf = _drive_mf1(np.zeros(6), d, 0.0)
        j2 = _drive_j2_ref(_LAW, np.zeros(6), d, 0.0)

        assert mf["converged"] is True and j2["converged"] is True
        assert mf["dlam"] > 0.0
        np.testing.assert_allclose(mf["sigma_out"], j2["sigma_out"], rtol=1e-5)
        assert mf["peeq_out"] == pytest.approx(j2["peeq_out"], rel=1e-5)
        assert mf["dlam"] == pytest.approx(j2["dlam"], rel=1e-5)

    def test_two_flow_elastic_gate(self, skip_if_no_taichi):
        """A sub-yield step returns the elastic trial with zero plastic flow."""
        d = _axial(1.0e-4)
        assert _trial_sigma_eq_np(np.zeros(6), d) < 250.0e6
        r = _drive_mf2(np.zeros(6), d, 0.0, 0.0)
        assert r["converged"] is True
        np.testing.assert_allclose(r["dlam"], np.zeros(2), atol=0.0)
        np.testing.assert_allclose(r["peeq_out"], np.zeros(2), atol=0.0)
        np.testing.assert_allclose(r["sigma_out"], _canonical_stiffness_np() @ d, rtol=_RTOL_F64)

    def test_mixed_yield_deactivation(self, skip_if_no_taichi):
        """The high-yield flow is deactivated (dlam == 0 exactly); the other matches J2 alone."""
        d = _axial(2.6e-3)
        seq_tr = _trial_sigma_eq_np(np.zeros(6), d)
        # Both static gates trip, so both flows start active.
        assert 400.0e6 < seq_tr < 500.0e6

        r = _drive_mf_mixed(np.zeros(6), d, 0.0, 0.0)
        assert r["converged"] is True
        assert r["dlam"][1] == 0.0
        assert r["dlam"][0] > 0.0
        assert r["peeq_out"][1] == 0.0

        j2 = _drive_j2_ref(_LAW_LO, np.zeros(6), d, 0.0)
        assert j2["converged"] is True and j2["dlam"] > 0.0
        np.testing.assert_allclose(r["sigma_out"], j2["sigma_out"], rtol=1e-5)
        assert r["dlam"][0] == pytest.approx(j2["dlam"], rel=1e-5)
        assert r["peeq_out"][0] == pytest.approx(j2["peeq_out"], rel=1e-5)

    def test_three_flow_kkt_oracle(self, skip_if_no_taichi):
        """Three ``ti.pow`` flows: the two higher-yield ones deactivate, matching the KKT oracle.

        Without the in-domain floor a negative-dlam iterate makes ``ti.pow`` return
        NaN and the brick silently returns an elastic step.
        """
        d = _axial(2.6e-3)
        seq_tr = _trial_sigma_eq_np(np.zeros(6), d)
        assert 410.0e6 < seq_tr < 500.0e6

        dlam_o, seq_star_o, active_o = _kkt_oracle_active_set(
            [_LAW_3A_PARAMS, _LAW_3B_PARAMS, _LAW_3C_PARAMS],
            [0.0, 0.0, 0.0],
            seq_tr,
            _MU,
        )
        np.testing.assert_array_equal(active_o, np.array([True, False, False]))
        assert dlam_o[0] > 0.0

        r = _drive_mf3(np.zeros(6), d, 0.0, 0.0, 0.0)
        assert r["converged"] is True
        assert r["dlam"][1] == 0.0 and r["dlam"][2] == 0.0
        assert r["dlam"][0] > 0.0
        assert r["peeq_out"][1] == 0.0 and r["peeq_out"][2] == 0.0
        np.testing.assert_allclose(r["dlam"][0], dlam_o[0], rtol=1e-5)
        np.testing.assert_allclose(r["peeq_out"][0], dlam_o[0], rtol=1e-5)

        seq_up = _sigma_eq_np(r["sigma_out"])
        np.testing.assert_allclose(seq_up, seq_star_o, rtol=1e-5)
        assert seq_up < seq_tr

        j2 = _drive_j2_ref(_LAW_3A, np.zeros(6), d, 0.0)
        assert j2["converged"] is True and j2["dlam"] > 0.0
        np.testing.assert_allclose(r["sigma_out"], j2["sigma_out"], rtol=1e-5)
        assert r["dlam"][0] == pytest.approx(j2["dlam"], rel=1e-5)

    def test_two_flow_oracle(self, skip_if_no_taichi):
        """J2 plasticity + Norton creep through one shared sigma_eq match the bisection oracle."""
        d = _axial(4.0e-3)
        sig_n = np.zeros(6)
        seq_tr = _trial_sigma_eq_np(sig_n, d)
        assert seq_tr > 250.0e6

        r = _drive_mf_creep(sig_n, d, 0.0, 0.0, Dt=1.0)
        assert r["converged"] is True

        dlam_p_o, dlam_c_o, seq_star_o = _two_mechanism_oracle(
            _CREEP_PLASTIC_PARAMS, 0.0, _CREEP_A, _CREEP_N, seq_tr, _MU, 1.0
        )
        assert dlam_p_o > 0.0 and dlam_c_o > 1.0e-5
        assert r["dlam"][0] > 0.0 and r["dlam"][1] > 0.0

        np.testing.assert_allclose(r["dlam"][0], dlam_p_o, rtol=1e-5)
        np.testing.assert_allclose(r["dlam"][1], dlam_c_o, rtol=1e-5)
        np.testing.assert_allclose(r["peeq_out"][0], dlam_p_o, rtol=1e-5)
        np.testing.assert_allclose(r["peeq_out"][1], dlam_c_o, rtol=1e-5)
        seq_up = _sigma_eq_np(r["sigma_out"])
        np.testing.assert_allclose(seq_up, seq_star_o, rtol=1e-5)
        assert seq_up < seq_tr

    def test_rowscale_mixed_conditioning(self, skip_if_no_taichi):
        """A row-scale-mixed but well-conditioned pair converges to the oracle.

        One flow's residual row is scaled by ``k = 1e-14``; a column-only Hadamard
        guard would call the 2x2 singular, the row-equilibrated guard does not.
        """
        d = _axial(6.0e-3)
        sig_n = np.zeros(6)
        seq_tr = _trial_sigma_eq_np(sig_n, d)
        assert seq_tr > 250.0e6

        r = _drive_mf_rowscale(sig_n, d, 0.0, 0.0)
        assert r["converged"] is True

        dlam_p_o, dlam_l_o, seq_star_o = _rowscale_oracle(
            _ROWSCALE_PLASTIC_PARAMS, 0.0, _ROWSCALE_Y, _ROWSCALE_H, seq_tr, _MU
        )
        assert dlam_p_o > 0.0 and dlam_l_o > 0.0
        assert r["dlam"][0] > 0.0 and r["dlam"][1] > 0.0

        np.testing.assert_allclose(r["dlam"][0], dlam_p_o, rtol=1e-5)
        np.testing.assert_allclose(r["dlam"][1], dlam_l_o, rtol=1e-5)
        np.testing.assert_allclose(r["peeq_out"][0], dlam_p_o, rtol=1e-5)
        np.testing.assert_allclose(r["peeq_out"][1], dlam_l_o, rtol=1e-5)
        seq_up = _sigma_eq_np(r["sigma_out"])
        np.testing.assert_allclose(seq_up, seq_star_o, rtol=1e-5)
        assert seq_up < seq_tr
