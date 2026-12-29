"""GTN ``Implicit`` (Aravas) return map and ``get_Cep_implicit`` on single material
points: oracle goldens for linear, Voce and Johnson-Cook matrix laws, the pure-shear
zero-growth limit, the FD-checked tangent, and the stress-nucleation coupling."""

import gc
import math

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o
from _helpers.gtn_uni_material_point import (
    G_METRIC,
    IV,
    LinearHardening,
    build_gtn_uni,
    oracle_elastic,
)

_IV, _G = IV, G_METRIC


def _sym_metric(M: np.ndarray) -> np.ndarray:
    """Metric-symmetric part of a 6x6 tangent: G^-1 * sym(G*M)."""
    GK = _G @ M
    GKs = 0.5 * (GK + GK.T)
    return np.linalg.solve(_G, GKs)


# ===========================================================================
# Production matrix-law numpy transcriptions (apples-to-apples flow stress).
#
# Each returns a closure ``flow_stress(eps_M) -> (sigbar, dsigbar)`` matching the
# corresponding Taichi ``eval_components`` EXACTLY for the configured (do_rate,
# thermal) factors, so the numpy golden and the Taichi production model share the
# same matrix flow stress. ``edot`` enters only through the rate factor H; the
# rate-INDEPENDENT golden (do_rate=0) uses sigbar = R(eps_M) and dsigbar = dR.
# ===========================================================================
# Voce hardening params (chosen so the yield scale ~2.5e8-5.5e8 Pa lands in the
# same plastic regime as the oracle's linear law -> the GTN Newton stays robust).
_VOCE_PARAMS = {
    "sigma0": 2.5e8,
    "Q_inf": 3.0e8,
    "b": 12.0,
    "edot0": 1.0,
    "m": 0.0,  # rate-independent baseline (H = (edot/edot0)^0 = 1)
    "alpha": 0.0,  # thermal-neutral baseline (Q = exp(0) = 1)
    "T_ref": 300.0,
}

# Johnson-Cook params (A + B peeq^n; rate/thermal off at the baseline).
_JC_PARAMS = {
    "A": 2.5e8,
    "B": 4.0e8,
    "n": 0.5,
    "C": 0.0,  # rate-independent baseline (H = 1 + C ln(...) = 1)
    "edot0": 1.0,
    "m": 1.0,
    "T_ref": 300.0,
    "T_melt": 1800.0,
}


def _voce_flow_stress(params=_VOCE_PARAMS):
    """NumPy transcription of ``VoceHardeningModel.eval_components`` (do_rate=0,
    thermal-neutral): sigbar = sigma0 + Q_inf*(1 - exp(-b*eps_M)), dsigbar wrt
    eps_M. Mirrors ``get_R`` / ``get_dR`` byte-for-byte (yield_scale = 1)."""
    s0 = params["sigma0"]
    Qi = params["Q_inf"]
    b = params["b"]

    def flow_stress(eps_M: float) -> tuple[float, float]:
        R = s0 + Qi * (1.0 - math.exp(-b * eps_M))
        dR = Qi * b * math.exp(-b * eps_M)
        return R, dR

    return flow_stress


def _jc_flow_stress(params=_JC_PARAMS):
    """NumPy transcription of ``JohnsonCook.eval_components`` (do_rate=0,
    thermal-neutral, at T = T_ref so Q = 1): sigbar = A + B*(max(eps_M,0)+1e-12)^n.
    Mirrors ``get_R`` / ``get_dR``, the 1e-12 shift of the base included."""
    A = params["A"]
    B = params["B"]
    n = params["n"]

    def flow_stress(eps_M: float) -> tuple[float, float]:
        base = max(eps_M, 0.0) + 1e-12
        return A + B * base**n, B * n * base**n / base

    return flow_stress


# ===========================================================================
# Pluggable numpy SMP driver — the oracle's machinery with a swappable flow law.
#
# Reuses the oracle's ``Phi`` / ``dPhi_dq`` / ``dPhi_dp`` / ``fstar`` / ``A`` /
# ``B`` (and the second-partial Jacobian assembly) VERBATIM; only the matrix flow
# stress is swapped for the pluggable callable. With the oracle's linear law it
# reproduces ``o.integrate_triaxiality`` to rtol=1e-10 (asserted in a test below),
# which is what makes the Voce / JohnsonCook goldens apples-to-apples.
# ===========================================================================
class _PluggableState:
    """Trial / fixed state for one pluggable-law Aravas residual evaluation."""

    def __init__(self, p_tr, q_tr, eps_M0, f0, prm, flow_stress, isnuc=1):
        self.p_tr = p_tr
        self.q_tr = q_tr
        self.eps_M0 = eps_M0
        self.f0 = f0
        self.prm = prm
        self.flow_stress = flow_stress
        self.isnuc = isnuc


def _matrix_increment(work, st):
    """``(x, sigbar, h)`` with ``(1 - f0) x sigbar(eps_M0 + x) = work``, by Newton to round-off.

    ``x sigbar`` is convex for the hardening laws here, so Newton from ``w / sigbar(eps_M0)``, above
    the root, runs down to it. Negative work keeps the flow stress of the start, with slope 0;
    at zero work the slope is that of the start.
    """
    s0, _ = st.flow_stress(st.eps_M0)
    w = work / (1.0 - st.f0)
    x = w / s0
    if w < 0.0:
        return x, s0, 0.0
    for _ in range(100):
        s, h = st.flow_stress(st.eps_M0 + x)
        step = (x * s - w) / (s + h * x)
        x -= step
        if abs(step) <= 1e-16 * x:
            break
    return (x, *st.flow_stress(st.eps_M0 + x))


def _state_from_increments_pluggable(dEp, dEq, st):
    """Oracle ``_state_from_increments`` with a pluggable flow stress.

    Identical closure to ``o._state_from_increments`` (relaxation sign
    convention p = p_tr - K dEp, q = q_tr - 3 mu dEq; sigbar at the end of the step;
    nucleation off unless ``prm.stress_nuc``) — only ``matrix_flow_stress`` is
    swapped for ``st.flow_stress``.
    """
    prm = st.prm
    p = st.p_tr - prm.K * dEp
    q = st.q_tr - 3.0 * prm.mu * dEq
    one_m_f = 1.0 - st.f0
    d_eps_M, sigbar, h = _matrix_increment(p * dEp + q * dEq, st)
    eps_M = st.eps_M0 + d_eps_M
    A_val = o.A(st.eps_M0, prm.fN, prm.sN, prm.eN)
    B_val = o.B(sigbar, p, prm.fN, prm.sN, prm.sigN, st.isnuc) if prm.stress_nuc else 0.0
    d_q = q - st.q_tr
    d_f = one_m_f * dEp + A_val * d_eps_M + B_val * d_q
    f = st.f0 + d_f
    fst = o.fstar(f, prm.fc, prm.ff, prm.q1)
    return {
        "p": p,
        "q": q,
        "sigbar": sigbar,
        "h": h,
        "eps_M": eps_M,
        "d_eps_M": d_eps_M,
        "f": f,
        "fstar": fst,
        "A": A_val,
        "B": B_val,
    }


def _residual_pluggable(dEp, dEq, st):
    """Oracle ``residual`` with the pluggable flow stress (R1, R2)."""
    s = _state_from_increments_pluggable(dEp, dEq, st)
    prm = st.prm
    dpdq = o.dPhi_dq(s["q"], s["p"], s["sigbar"], s["fstar"], prm.q1, prm.q2)
    dpdp = o.dPhi_dp(s["q"], s["p"], s["sigbar"], s["fstar"], prm.q1, prm.q2)
    R1 = dEp * dpdq - dEq * dpdp
    R2 = o.Phi(s["q"], s["p"], s["sigbar"], s["fstar"], prm.q1, prm.q2)
    return np.array([R1, R2], dtype=float)


def _jacobian_pluggable(dEp, dEq, st):
    """Oracle ``jacobian`` 2x2 with the pluggable flow stress."""
    s = _state_from_increments_pluggable(dEp, dEq, st)
    prm = st.prm
    q, p, sb, fst = s["q"], s["p"], s["sigbar"], s["fstar"]
    q1, q2 = prm.q1, prm.q2

    dp_dEp = -prm.K
    dq_dEq = -3.0 * prm.mu

    dpdq = o.dPhi_dq(q, p, sb, fst, q1, q2)
    dpdp = o.dPhi_dp(q, p, sb, fst, q1, q2)

    arg = float(np.clip(1.5 * q2 * p / sb, -o.COSH_ARG_MAX, o.COSH_ARG_MAX))
    a_qq = 2.0 / sb**2
    a_pp = 2.0 * q1 * fst * math.cosh(arg) * (1.5 * q2 / sb) ** 2
    a_pf = 2.0 * q1 * math.sinh(arg) * (1.5 * q2 / sb)
    a_qf = 0.0
    a_qs = -4.0 * q / sb**3
    a_ps = -2.0 * q1 * fst * (1.5 * q2 / sb**2) * (math.sinh(arg) + arg * math.cosh(arg))
    dPhi_dfst = o.dPhi_dfstar(q, p, sb, fst, q1, q2)
    dpds = o.dPhi_dsigbar(q, p, sb, fst, q1, q2)

    one_m_f = 1.0 - st.f0
    A_val = s["A"]
    B_val = s["B"]
    denom = one_m_f * (sb + s["h"] * s["d_eps_M"])
    ddeM_dEp = (p + dEp * dp_dEp) / denom
    ddeM_dEq = (q + dEq * dq_dEq) / denom
    dsb_dEp = s["h"] * ddeM_dEp
    dsb_dEq = s["h"] * ddeM_dEq
    df_dEp = one_m_f + A_val * ddeM_dEp + B_val * 0.0
    df_dEq = A_val * ddeM_dEq + B_val * dq_dEq
    dfst_df = o.dfstar_df(s["f"], prm.fc, prm.ff, prm.q1)
    dfst_dEp = dfst_df * df_dEp
    dfst_dEq = dfst_df * df_dEq

    d_dpdq_dEp = a_qf * dfst_dEp + a_qs * dsb_dEp
    d_dpdp_dEp = a_pp * dp_dEp + a_pf * dfst_dEp + a_ps * dsb_dEp
    dR1_dEp = dpdq + dEp * d_dpdq_dEp - dEq * d_dpdp_dEp

    d_dpdq_dEq = a_qq * dq_dEq + a_qf * dfst_dEq + a_qs * dsb_dEq
    d_dpdp_dEq = a_pf * dfst_dEq + a_ps * dsb_dEq
    dR1_dEq = -dpdp + dEp * d_dpdq_dEq - dEq * d_dpdp_dEq

    dR2_dEp = dpdp * dp_dEp + dPhi_dfst * dfst_dEp + dpds * dsb_dEp
    dR2_dEq = dpdq * dq_dEq + dPhi_dfst * dfst_dEq + dpds * dsb_dEq

    return np.array([[dR1_dEp, dR1_dEq], [dR2_dEp, dR2_dEq]], dtype=float)


def _newton_pluggable(st, dEp0, dEq0, tol=1e-13, maxit=200):
    """Damped-Newton solve of the pluggable (R1, R2)=0 2x2 system (mirrors
    ``o._newton_aravas``: backtracking on the residual norm)."""
    dEp, dEq = dEp0, dEq0
    for _ in range(maxit):
        R = _residual_pluggable(dEp, dEq, st)
        if abs(R[0]) < tol and abs(R[1]) < tol:
            return dEp, dEq, True
        J = _jacobian_pluggable(dEp, dEq, st)
        try:
            step = np.linalg.solve(J, -R)
        except np.linalg.LinAlgError:
            return dEp, dEq, False
        alpha = 1.0
        r0 = np.linalg.norm(R)
        for _bt in range(30):
            cand_p = dEp + alpha * step[0]
            cand_q = dEq + alpha * step[1]
            if np.linalg.norm(_residual_pluggable(cand_p, cand_q, st)) < r0:
                break
            alpha *= 0.5
        dEp += alpha * step[0]
        dEq += alpha * step[1]
    Rf = _residual_pluggable(dEp, dEq, st)
    return dEp, dEq, (abs(Rf[0]) < 1e-8 and abs(Rf[1]) < 1e-8)


def _integrate_triaxiality_pluggable(
    triaxiality,
    prm,
    flow_stress,
    n_steps=60,
    deqps_per_step=2.0e-4,
    f0=0.01,
):
    """Oracle ``integrate_triaxiality`` outer driver with a pluggable flow stress.

    Strain-controlled (q_tr = q_prev + 3 mu deqps), fixed CONVERGED triaxiality
    imposed by a secant loop on p_tr, inner 2x2 by ``_newton_pluggable``.
    Returns a dict of per-converged-step arrays (oracle ``Trajectory`` keys).
    """
    eps_M = 0.0
    f = f0
    p_cur = 0.0
    q_cur = 0.0
    rows = {k: [] for k in ("dEp", "dEq", "p", "q", "f", "sigbar", "eps_M")}

    for _k in range(n_steps):
        sigbar0, _ = flow_stress(eps_M)
        q_tr = q_cur + 3.0 * prm.mu * deqps_per_step
        p_tr = triaxiality * q_tr

        fst0 = o.fstar(f, prm.fc, prm.ff, prm.q1)
        if o.Phi(q_tr, p_tr, sigbar0, fst0, prm.q1, prm.q2) <= 0.0:
            p_cur, q_cur = p_tr, q_tr
            continue

        dEp = dEq = 0.0
        ok = False
        p_prev_outer = None
        g_prev = None
        st = None
        for _outer in range(30):
            st = _PluggableState(p_tr, q_tr, eps_M, f, prm, flow_stress, isnuc=1)
            dEp, dEq, ok = _newton_pluggable(st, 1e-7, deqps_per_step)
            if not ok:
                break
            s = _state_from_increments_pluggable(dEp, dEq, st)
            if triaxiality == 0.0:
                break
            g = s["p"] - triaxiality * s["q"]
            if abs(g) <= 1e-7 * max(1.0, abs(s["q"])):
                break
            if p_prev_outer is None or g_prev == g:
                p_next = p_tr - g
            else:
                slope = (g - g_prev) / (p_tr - p_prev_outer)
                p_next = p_tr - g / slope
            p_prev_outer, g_prev = p_tr, g
            p_tr = p_next
        if not ok:
            break

        s = _state_from_increments_pluggable(dEp, dEq, st)
        p_cur, q_cur = s["p"], s["q"]
        eps_M = s["eps_M"]
        f = s["f"]
        sigbar = s["sigbar"]

        rows["dEp"].append(dEp)
        rows["dEq"].append(dEq)
        rows["p"].append(p_cur)
        rows["q"].append(q_cur)
        rows["f"].append(f)
        rows["sigbar"].append(sigbar)
        rows["eps_M"].append(eps_M)

        if f >= prm.ff:
            break

    return {k: np.asarray(v) for k, v in rows.items()}


@pytest.fixture(scope="module")
def gtn_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit.GTN.nucleation_models import NucleationBundle
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook, VoceHardeningModel

    prm = o.GTNParams()
    elastic = oracle_elastic(prm)

    def _make_model(law, do_rate=0):
        # strain-only nucleation (B == 0), as in the oracle goldens
        nucleation = NucleationBundle.strain_only(prm.fN, prm.sN, prm.eN, ti_type=ti.f64)
        return build_gtn_uni(
            elastic,
            law,
            nucleation,
            flag="Implicit",
            do_rate=do_rate,
            q1=prm.q1,
            q2=prm.q2,
            fc=prm.fc,
            ff=prm.ff,
        )

    voce = VoceHardeningModel(_VOCE_PARAMS, ti_type=ti.f64)
    model_lin = _make_model(LinearHardening(prm.sig_y0, prm.H))
    model_voce = _make_model(voce)
    model_jc = _make_model(JohnsonCook(_JC_PARAMS, ti_type=ti.f64))
    model_voce_rate = _make_model(voce, do_rate=1)

    out_scalars = ti.field(dtype=ti.f64, shape=(9,))
    # tangent / FD scratch.
    stress_in = ti.Vector.field(6, ti.f64, shape=())
    deps_in = ti.Vector.field(6, ti.f64, shape=())
    scal_in = ti.field(ti.f64, shape=(4,))  # peeq0, f0, T, dt
    cep_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_exact_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    sigma_out = ti.Vector.field(6, ti.f64, shape=())
    elastic_C_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    probe_out = ti.field(ti.f64, shape=(4,))

    @ti.kernel
    def k_elastic_C():
        elastic_C_out[None] = model_lin.StressModel.elastic.get_Lmat(model_lin.is_eng)

    k_elastic_C()

    yield {
        "prm": prm,
        "model_lin": model_lin,
        "model_voce": model_voce,
        "model_jc": model_jc,
        "model_voce_rate": model_voce_rate,
        "out_scalars": out_scalars,
        "stress_in": stress_in,
        "deps_in": deps_in,
        "scal_in": scal_in,
        "cep_out": cep_out,
        "cep_exact_out": cep_exact_out,
        "sigma_out": sigma_out,
        "probe_out": probe_out,
        "elastic_C": elastic_C_out[None].to_numpy().astype(np.float64),
        "mu": prm.mu,
    }
    gc.collect()
    ti.reset()


# ===========================================================================
# Helper: drive the Taichi inner return map for a single (p_tr, q_tr, state).
# ===========================================================================
def _inner_kernel(model, out_scalars):
    """The return map kernel of ``model``, compiled once: the drivers below call it at every step."""

    @ti.kernel
    def run(
        s0: ti.types.vector(6, ti.f64),
        eps_M0: ti.f64,
        f0: ti.f64,
        T: ti.f64,
        dt: ti.f64,
        do_rate: ti.i32,
    ):
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        inp = model._make_input(D, s0, eps_M0, f0, T, dt)
        inp.do_rate = do_rate  # inert: the model's do_rate is resolved at compile time
        # Match the oracle's inner solve tolerance so the increments agree to
        # rtol=1e-10; inc-tol well below so the residual test governs.
        inp.tol_res = 1e-13
        inp.tol_inc = 1e-16
        inp.max_iter = 100
        inp.line_iter_max = 30
        out = model.Stress_Update(inp)
        out_scalars[0] = out.dEp
        out_scalars[1] = out.dEq
        out_scalars[2] = out.p
        out_scalars[3] = out.VM
        out_scalars[4] = out.f
        out_scalars[5] = out.peeq
        out_scalars[6] = ti.cast(out.converged, ti.f64)
        out_scalars[7] = out.edot
        # plastic volumetric strain increment trace = dEp (eye·(third·dEp·eye)).
        psi = out.plastic_strain_inc
        out_scalars[8] = psi[0] + psi[1] + psi[2]

    return run


def _run_inner(model, out_scalars, *, p_tr, q_tr, eps_M0, f0, dt, do_rate, T=300.0):
    """Solve one Aravas return map with the Taichi ``_Implicit_impl`` kernel and
    return the converged state dict mirroring the oracle's keys.

    The trial stress is built as a uniaxial-deviatoric + hydrostatic Voigt vector
    whose VM equals ``q_tr`` and whose mean equals ``p_tr`` (the deviator
    direction is irrelevant — the return map only sees q_tr / p_tr).
    """
    s11 = q_tr / 1.5
    dev = np.array([s11, -0.5 * s11, -0.5 * s11, 0.0, 0.0, 0.0])
    stress_tr = dev + p_tr * _IV
    if not hasattr(model, "_test_inner_kernel"):
        model._test_inner_kernel = _inner_kernel(model, out_scalars)
    model._test_inner_kernel(ti.Vector(stress_tr.tolist()), eps_M0, f0, T, dt, do_rate)
    s = out_scalars.to_numpy()
    return {
        "dEp": s[0],
        "dEq": s[1],
        "p": s[2],
        "q": s[3],
        "f": s[4],
        "eps_M": s[5],
        "converged": round(s[6]),
        "edot": s[7],
        "plastic_vol_inc": s[8],
    }


def _integrate_taichi(
    model,
    out_scalars,
    prm,
    triaxiality,
    flow_stress,
    *,
    do_rate=0,
    n_steps=60,
    deqps_per_step=2.0e-4,
    f0=0.01,
    dt=1.0,
    T=300.0,
):
    """Replicate the oracle outer driver but solve the inner 2x2 with the Taichi
    ``_Implicit_impl`` kernel. ``flow_stress`` supplies the elastic-branch gate
    (sigbar at eps_M) so the driver matches the corresponding golden's stepping.

    Returns per-converged-step arrays (oracle ``Trajectory`` keys) + conv flags +
    the per-step plastic-volumetric increment (for the zero-growth shear check).
    """
    eps_M = 0.0
    f = f0
    p_cur = 0.0
    q_cur = 0.0
    rows = {k: [] for k in ("dEp", "dEq", "p", "q", "f", "sigbar", "eps_M", "plastic_vol")}
    conv_flags = []

    for _k in range(n_steps):
        sigbar0, _ = flow_stress(eps_M)
        q_tr = q_cur + 3.0 * prm.mu * deqps_per_step
        p_tr = triaxiality * q_tr

        fst0 = o.fstar(f, prm.fc, prm.ff, prm.q1)
        if o.Phi(q_tr, p_tr, sigbar0, fst0, prm.q1, prm.q2) <= 0.0:
            p_cur, q_cur = p_tr, q_tr
            continue

        p_prev_outer = None
        g_prev = None
        res = None
        for _outer in range(30):
            res = _run_inner(
                model,
                out_scalars,
                p_tr=p_tr,
                q_tr=q_tr,
                eps_M0=eps_M,
                f0=f,
                dt=dt,
                do_rate=do_rate,
                T=T,
            )
            conv_flags.append(res["converged"])
            if triaxiality == 0.0:
                break
            g = res["p"] - triaxiality * res["q"]
            if abs(g) <= 1e-7 * max(1.0, abs(res["q"])):
                break
            if p_prev_outer is None or g_prev == g:
                p_next = p_tr - g
            else:
                slope = (g - g_prev) / (p_tr - p_prev_outer)
                p_next = p_tr - g / slope
            p_prev_outer, g_prev = p_tr, g
            p_tr = p_next

        p_cur, q_cur = res["p"], res["q"]
        eps_M = res["eps_M"]
        f = res["f"]
        sigbar, _ = flow_stress(eps_M)

        rows["dEp"].append(res["dEp"])
        rows["dEq"].append(res["dEq"])
        rows["p"].append(p_cur)
        rows["q"].append(q_cur)
        rows["f"].append(f)
        rows["sigbar"].append(sigbar)
        rows["eps_M"].append(eps_M)
        rows["plastic_vol"].append(res["plastic_vol_inc"])

        if f >= prm.ff:
            break

    out = {k: np.asarray(v) for k, v in rows.items()}
    out["conv_flags"] = conv_flags
    return out


# ---------------------------------------------------------------------------
# Build a converged plastic stress state at a target triaxiality
# using the pluggable driver, then return the (sigma_n, peeq0, f0) trial that
# lands the same void-active plastic step for the FD tangent check.
# ---------------------------------------------------------------------------
def _plastic_state(prm, T, flow_stress, n_steps=20):
    mu = prm.mu
    eps_M = 0.0
    f = 0.01
    q_cur = 0.0
    q_tr = 0.0
    p_tr = 0.0
    for _k in range(n_steps):
        sigbar0, _ = flow_stress(eps_M)
        q_tr = q_cur + 3.0 * mu * 2.0e-4
        p_tr = T * q_tr
        fst0 = o.fstar(f, prm.fc, prm.ff, prm.q1)
        if o.Phi(q_tr, p_tr, sigbar0, fst0, prm.q1, prm.q2) <= 0.0:
            q_cur = q_tr
            continue
        p_prev = None
        g_prev = None
        st = None
        dEp = dEq = 0.0
        for _outer in range(40):
            st = _PluggableState(p_tr, q_tr, eps_M, f, prm, flow_stress)
            dEp, dEq, _ok = _newton_pluggable(st, 1e-7, 2e-4)
            s = _state_from_increments_pluggable(dEp, dEq, st)
            g = s["p"] - T * s["q"]
            if abs(g) <= 1e-9 * max(1.0, abs(s["q"])):
                break
            if p_prev is None or g_prev == g:
                p_next = p_tr - g
            else:
                slope = (g - g_prev) / (p_tr - p_prev)
                p_next = p_tr - g / slope
            p_prev, g_prev = p_tr, g
            p_tr = p_next
        s = _state_from_increments_pluggable(dEp, dEq, st)
        q_cur = s["q"]
        eps_M = s["eps_M"]
        f = s["f"]
    s11 = q_tr / 1.5
    sigma = np.array([s11, -0.5 * s11, -0.5 * s11, 0.0, 0.0, 0.0]) + p_tr * _IV
    return sigma, eps_M, f


def _eval_cep(env, model, sigma_n, peeq0, f0, *, exact=False, T=300.0, dt=1.0):
    """Evaluate ``get_Cep_implicit`` (or its exact pre-symmetrization variant)
    about the converged state reached from the ``sigma_n`` trial."""
    env["stress_in"][None] = ti.Vector(sigma_n.tolist())
    env["scal_in"][0] = peeq0
    env["scal_in"][1] = f0
    env["scal_in"][2] = T
    env["scal_in"][3] = dt

    if exact:

        @ti.kernel
        def k():
            s0 = env["stress_in"][None]
            D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            env["cep_exact_out"][None] = model.get_Cep_implicit(
                D,
                s0,
                env["scal_in"][0],
                env["scal_in"][1],
                env["scal_in"][2],
                env["scal_in"][3],
                symmetrize=False,
            )

        k()
        return env["cep_exact_out"][None].to_numpy().astype(np.float64)

    @ti.kernel
    def k():
        s0 = env["stress_in"][None]
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        env["cep_out"][None] = model.get_Cep_implicit(
            D,
            s0,
            env["scal_in"][0],
            env["scal_in"][1],
            env["scal_in"][2],
            env["scal_in"][3],
        )

    k()
    return env["cep_out"][None].to_numpy().astype(np.float64)


def _run_sigma(env, model, sigma_n, deps, peeq0, f0, T=300.0, dt=1.0):
    """Run the return map on (sigma_n + C @ deps) as the trial and return the
    converged Cauchy stress (FD tangent column probe)."""
    env["stress_in"][None] = ti.Vector(sigma_n.tolist())
    env["deps_in"][None] = ti.Vector(deps.tolist())
    env["scal_in"][0] = peeq0
    env["scal_in"][1] = f0
    env["scal_in"][2] = T
    env["scal_in"][3] = dt

    @ti.kernel
    def k():
        s0 = env["stress_in"][None]
        dstrain = env["deps_in"][None]
        C = model.StressModel.elastic.get_Lmat(model.is_eng)
        trial = s0 + C @ dstrain
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        inp = model._make_input(
            D,
            trial,
            env["scal_in"][0],
            env["scal_in"][1],
            env["scal_in"][2],
            env["scal_in"][3],
        )
        inp.tol_res = 1e-13
        inp.tol_inc = 1e-16
        inp.max_iter = 100
        inp.line_iter_max = 30
        out = model.Stress_Update(inp)
        env["sigma_out"][None] = out.stress

    k()
    return env["sigma_out"][None].to_numpy().astype(np.float64)


def _fd_tangent(env, model, sigma_n, peeq0, f0, h=1e-9):
    """Central-difference dsigma/deps_trial by perturbing each tensorial-strain
    component, re-running the return map, and measuring dsigma."""
    FD = np.zeros((6, 6), dtype=np.float64)
    for j in range(6):
        ep = np.zeros(6)
        ep[j] = h
        sp = _run_sigma(env, model, sigma_n, ep, peeq0, f0)
        sm = _run_sigma(env, model, sigma_n, -ep, peeq0, f0)
        FD[:, j] = (sp - sm) / (2.0 * h)
    return FD


# Module-level on purpose: a kernel defined inside a test-class method is mistaken
# for a class kernel by Taichi (its first argument is treated as ``self``).
def _probe_eval_components(model, probe, eps_probe, edot_probe, T_hot):
    """Stage ``(R, rate, thermal, R*rate*thermal)`` from ``model.eval_components``."""

    @ti.kernel
    def run():
        R, rate, thermal, _dR, _dr, _dt = model.eval_components(eps_probe, edot_probe, T_hot, 1.0)
        probe[0] = R
        probe[1] = rate
        probe[2] = thermal
        probe[3] = R * rate * thermal

    run()


_KEYS = ("p", "q", "f", "eps_M", "dEp", "dEq")


def _linear_flow(prm):
    return lambda e: o.matrix_flow_stress(e, prm)


class TestGtnImplicitSmp:
    def test_triaxiality_sweep_matches_oracle_golden(self, gtn_env):
        prm = gtn_env["prm"]
        final_f = {}
        for T in o.GOLDEN_TRIAXIALITIES:
            gold = o.integrate_triaxiality(T, prm=prm)
            ours = _integrate_taichi(
                gtn_env["model_lin"], gtn_env["out_scalars"], prm, T, _linear_flow(prm)
            )
            assert all(c == 1 for c in ours["conv_flags"]), f"inner Newton diverged at T={T}"
            assert ours["f"].size == gold.f.size and ours["f"].size > 0
            for key in _KEYS:
                np.testing.assert_allclose(
                    ours[key], getattr(gold, key), rtol=1e-10, atol=1e-12, err_msg=f"T={T} {key}"
                )
            final_f[T] = ours["f"][-1]
        assert final_f[1.0 / 3.0] < final_f[1.0] < final_f[3.0]

    def test_pure_shear_has_zero_gurson_void_growth(self, gtn_env):
        """dEp vanishes identically under zero mean stress; porosity moves by nucleation only."""
        prm = gtn_env["prm"]
        gold = o.integrate_pure_shear(prm=prm)
        ours = _integrate_taichi(
            gtn_env["model_lin"], gtn_env["out_scalars"], prm, 0.0, _linear_flow(prm)
        )
        assert all(c == 1 for c in ours["conv_flags"]) and ours["f"].size > 0
        np.testing.assert_array_equal(ours["dEp"], 0.0)
        np.testing.assert_array_equal(ours["plastic_vol"], 0.0)
        np.testing.assert_allclose(ours["p"], 0.0, atol=1e-3)
        for key in ("q", "f", "eps_M", "dEq"):
            np.testing.assert_allclose(
                ours[key], getattr(gold, key), rtol=1e-10, atol=1e-12, err_msg=key
            )
        assert ours["f"][-1] != ours["f"][0]

    def test_rate_and_thermal_factors_enter_only_through_eval_components(self, gtn_env):
        """do_rate=1 with a unit rate factor reproduces do_rate=0; live factors match closed form."""
        prm = gtn_env["prm"]
        voce_flow = _voce_flow_stress()
        ours_ri = _integrate_taichi(
            gtn_env["model_voce"], gtn_env["out_scalars"], prm, 1.0, voce_flow, do_rate=0
        )
        ours_rd = _integrate_taichi(
            gtn_env["model_voce_rate"], gtn_env["out_scalars"], prm, 1.0, voce_flow, do_rate=1
        )
        assert all(c == 1 for c in ours_ri["conv_flags"] + ours_rd["conv_flags"])
        n = min(ours_rd["f"].size, ours_ri["f"].size)
        assert n > 0
        for key in ("q", "f", "eps_M", "dEq"):
            np.testing.assert_allclose(
                ours_rd[key][:n], ours_ri[key][:n], rtol=1e-9, atol=1e-10, err_msg=key
            )

        from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

        eps_probe, edot_probe, T_hot = 0.05, 10.0, 800.0
        base_R = _VOCE_PARAMS["sigma0"] + _VOCE_PARAMS["Q_inf"] * (
            1.0 - math.exp(-_VOCE_PARAMS["b"] * eps_probe)
        )
        m_rate, alpha_th = 0.02, 5.0e-4
        H_rate = (1.0 + edot_probe / _VOCE_PARAMS["edot0"]) ** m_rate  # > 1: rate hardening
        Q_th = math.exp(-alpha_th * (T_hot - _VOCE_PARAMS["T_ref"]))  # < 1: thermal softening
        probe = gtn_env["probe_out"]
        rate_model = VoceHardeningModel(dict(_VOCE_PARAMS, m=m_rate), ti_type=ti.f64)
        _probe_eval_components(rate_model, probe, eps_probe, edot_probe, T_hot)
        np.testing.assert_allclose(probe[1], H_rate, rtol=1e-10)
        np.testing.assert_allclose(probe[3], base_R * H_rate, rtol=1e-10)
        therm_model = VoceHardeningModel(dict(_VOCE_PARAMS, alpha=alpha_th), ti_type=ti.f64)
        _probe_eval_components(therm_model, probe, eps_probe, edot_probe, T_hot)
        np.testing.assert_allclose(probe[2], Q_th, rtol=1e-10)
        np.testing.assert_allclose(probe[3], base_R * Q_th, rtol=1e-10)

    def test_tangent_matches_fd_and_is_delivered_metric_symmetric(self, gtn_env):
        """Delivered tangent = metric-symmetric part of FD; ``symmetrize=False`` = full FD."""
        prm = gtn_env["prm"]
        model = gtn_env["model_lin"]
        C = gtn_env["elastic_C"]
        max_rel_asym = 0.0
        for T in (1.0 / 3.0, 1.0, 3.0):
            sigma_n, peeq0, f0 = _plastic_state(prm, T, _linear_flow(prm))
            assert f0 > 0.01, f"T={T}: state not void-active"
            Cep = _eval_cep(gtn_env, model, sigma_n, peeq0, f0)
            FD = _fd_tangent(gtn_env, model, sigma_n, peeq0, f0)
            FD_sym = _sym_metric(FD)
            assert np.linalg.norm(Cep - FD_sym) / np.linalg.norm(FD_sym) < 1e-6, f"T={T}"
            assert np.linalg.norm(Cep - C) / np.linalg.norm(C) > 1e-3, f"T={T}"
            Cep_exact = _eval_cep(gtn_env, model, sigma_n, peeq0, f0, exact=True)
            assert np.linalg.norm(Cep_exact - FD) / np.linalg.norm(FD) < 1e-6, f"T={T}"
            GK = _G @ Cep_exact
            max_rel_asym = max(max_rel_asym, np.linalg.norm(GK - GK.T) / np.linalg.norm(GK))
            GKs = _G @ Cep
            assert np.linalg.norm(GKs - GKs.T) / np.linalg.norm(GKs) < 1e-12, f"T={T}"
        assert max_rel_asym > 1e-6, "exact tangent symmetric across the whole sweep"

    def test_pluggable_numpy_driver_reproduces_the_oracle_with_its_linear_law(self, gtn_env):
        """Validates the Voce / Johnson-Cook goldens below: same driver, swappable flow law."""
        prm = gtn_env["prm"]
        for T in o.GOLDEN_TRIAXIALITIES:
            gold = o.integrate_triaxiality(T, prm=prm)
            ours = _integrate_triaxiality_pluggable(T, prm, _linear_flow(prm))
            assert ours["f"].size == gold.f.size and ours["f"].size > 0
            for key in _KEYS:
                # two independent NumPy Newton solves agree to f64 noise (~3e-12 rel)
                np.testing.assert_allclose(
                    ours[key], getattr(gold, key), rtol=1e-10, atol=1e-12, err_msg=f"T={T} {key}"
                )

    @pytest.mark.parametrize("law", ["voce", "jc"])
    def test_production_matrix_law_matches_its_numpy_golden(self, gtn_env, law):
        """No hardening math lives in the integrator: ``eval_components`` is the only hook."""
        prm = gtn_env["prm"]
        model = gtn_env["model_voce" if law == "voce" else "model_jc"]
        flow = _voce_flow_stress() if law == "voce" else _jc_flow_stress()
        for T in o.GOLDEN_TRIAXIALITIES:
            gold = _integrate_triaxiality_pluggable(T, prm, flow)
            ours = _integrate_taichi(model, gtn_env["out_scalars"], prm, T, flow, do_rate=0)
            assert all(c == 1 for c in ours["conv_flags"]), f"{law} diverged at T={T}"
            assert ours["f"].size == gold["f"].size and ours["f"].size > 0
            for key in _KEYS:
                np.testing.assert_allclose(
                    ours[key], gold[key], rtol=1e-10, atol=1e-12, err_msg=f"{law} T={T} {key}"
                )


# --------------------------------------------------------- stress nucleation

_SIG_Y0, _HARD = 250.0e6, 200.0e6
_FN, _SN, _EN = 0.04, 0.1, 0.3
# stress-nucleation Gaussian centred on the driving stress σ̄ + p of the states below
_SIG_N, _SN_STRESS = 3.8e8, 1.2e8
_PEEQ0, _F0, _TEMP, _DT = 0.0, 0.02, 293.0, 1.0e-3
_NUC_STATES = {
    "uniaxial": np.array([3.50e8, 0.0, 0.0, 0.0, 0.0, 0.0]),
    "tri_shear": np.array([3.20e8, 1.10e8, 0.60e8, 0.45e8, 0.0, 0.0]),
    "biaxial_shear": np.array([3.40e8, 1.20e8, 0.0, 0.60e8, 0.0, 0.0]),
}


@pytest.fixture(scope="module")
def nuc_env():
    """Implicit models with strain + stress nucleation (B ≠ 0) and strain-only (B ≡ 0)."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.GTN.nucleation_models import NucleationBundle
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": 206.4e9, "nu": 0.29, "rho": 7800.0}, ti_type=ti.f64)
    # stress Gaussian wide in stress units so dB/dp is non-degenerate
    both = NucleationBundle.both(
        _FN, _SN, _EN, _SIG_N, ti_type=ti.f64, f_N_stress=_FN, s_N_stress=_SN_STRESS
    )
    hooks = {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "flag": "Implicit"}
    models = (
        build_gtn_uni(elastic, LinearHardening(_SIG_Y0, _HARD), both, **hooks),
        build_gtn_uni(
            elastic,
            LinearHardening(_SIG_Y0, _HARD),
            NucleationBundle.strain_only(_FN, _SN, _EN, ti_type=ti.f64),
            **hooks,
        ),
    )
    model = models[0]

    stress = ti.Vector.field(6, ti.f64, shape=())
    d_in = ti.Vector.field(6, ti.f64, shape=())  # trial-increment perturbation (σ_n fixed)
    cep = ti.Matrix.field(6, 6, ti.f64, shape=())
    cmat = ti.Matrix.field(6, 6, ti.f64, shape=())
    out_stress = ti.Vector.field(6, ti.f64, shape=(2,))
    scal = ti.field(ti.f64, shape=(2, 8))

    @ti.kernel
    def k_cmat():
        cmat[None] = model.StressModel.elastic.get_Lmat(model.is_eng)

    @ti.kernel
    def k_cep():
        cep[None] = model.get_Cep_implicit(
            d_in[None], stress[None], _PEEQ0, _F0, _TEMP, _DT, 0.0, 0.0, 1.0, False
        )

    @ti.kernel
    def k_step():
        for m in ti.static(range(2)):
            inp = models[m]._make_input(d_in[None], stress[None], _PEEQ0, _F0, _TEMP, _DT)
            inp.isnuc = 1
            inp.tol_res = 1e-13
            inp.tol_inc = 1e-16
            inp.max_iter = 100
            inp.line_iter_max = 30
            res = models[m].Stress_Update(inp)
            out_stress[m] = res.stress
            s0 = stress[None]
            vals = ti.Vector(
                [
                    res.f,
                    res.p,
                    res.VM,
                    res.dEp,
                    res.dEq,
                    ti.cast(res.converged, ti.f64),
                    (s0[0] + s0[1] + s0[2]) / 3.0,
                    res.peeq,
                ]
            )
            for i in ti.static(range(8)):
                scal[m, i] = vals[i]

    k_cmat()

    def step(sigma, D=None):
        stress[None] = ti.Vector(sigma.tolist())
        d_in[None] = ti.Vector((np.zeros(6) if D is None else D).tolist())
        k_step()
        keys = ("f", "p", "VM", "dEp", "dEq", "converged", "p_n", "peeq")
        sc = scal.to_numpy()
        out = out_stress.to_numpy().astype(np.float64)
        return [dict(zip(keys, sc[m], strict=True), stress=out[m]) for m in range(2)]

    def eval_cep(sigma, D):
        stress[None] = ti.Vector(sigma.tolist())
        d_in[None] = ti.Vector(D.tolist())
        k_cep()
        return cep[None].to_numpy().astype(np.float64)

    yield {"step": step, "eval_cep": eval_cep, "C": cmat[None].to_numpy().astype(np.float64)}
    gc.collect()
    ti.reset()


def _a_np(peeq):
    return (_FN / _SN) / np.sqrt(2.0 * np.pi) * np.exp(-0.5 * ((peeq - _EN) / _SN) ** 2)


def _b_np(sigbar, p):
    z = -0.5 * ((sigbar + p - _SIG_N) / _SN_STRESS) ** 2
    return (_FN / _SN_STRESS) / np.sqrt(2.0 * np.pi) * np.exp(z)


def _loading_step(nuc_env, state):
    """Start state 0.6 of the listed trial stress and the strain rate that reaches it."""
    trial = _NUC_STATES[state]
    sigma_n = 0.6 * trial
    return sigma_n, np.linalg.solve(nuc_env["C"], trial - sigma_n) / _DT


@pytest.mark.parametrize("state", list(_NUC_STATES))
def test_implicit_tangent_matches_fd_with_stress_nucleation(nuc_env, state):
    sigma_n, D0 = _loading_step(nuc_env, state)
    cep = nuc_env["eval_cep"](sigma_n, D0)
    C = nuc_env["C"]
    assert np.linalg.norm(cep - C) / np.linalg.norm(C) > 1e-3, f"{state}: not plastic"
    both, strain_only = nuc_env["step"](sigma_n, D0)
    assert both["converged"] == 1
    rel_nuc = np.linalg.norm(both["stress"] - strain_only["stress"]) / np.linalg.norm(
        both["stress"]
    )
    assert rel_nuc > 1e-9, f"{state}: stress nucleation inactive"

    h = 1.0e-7
    fd = np.zeros((6, 6))
    for j in range(6):
        Dj = np.zeros(6)
        Dj[j] = h / _DT  # ε_trial = D·dt, σ_n (hence the threshold σ̄_n + p_n) held fixed
        fd[:, j] = (
            nuc_env["step"](sigma_n, D0 + Dj)[0]["stress"]
            - nuc_env["step"](sigma_n, D0 - Dj)[0]["stress"]
        ) / (2.0 * h)
    rel = np.linalg.norm(cep - fd) / np.linalg.norm(fd)
    assert rel < 1e-6, f"{state}: ||Cep - FD||/||FD|| = {rel:.3e}"


@pytest.mark.parametrize("state", list(_NUC_STATES))
def test_implicit_porosity_closure_drives_stress_nucleation_above_the_running_maximum(
    nuc_env, state
):
    """f = f0 + (1-f0)·dEp + A·Δε̄_M + B(u)·max(u − χ, 0), u = σ̄(ε̄_M) + p at the step end.

    With no carried history χ = σ̄(ε̄_M0) + p_n. Without B the B term is absent.
    """
    sigma_n, D0 = _loading_step(nuc_env, state)
    both, strain_only = nuc_env["step"](sigma_n, D0)
    assert both["converged"] == 1 and strain_only["converged"] == 1

    A = _a_np(_PEEQ0)
    base = _F0 + (1.0 - _F0) * both["dEp"] + A * (both["peeq"] - _PEEQ0)
    u_end = _SIG_Y0 + _HARD * both["peeq"] + both["p"]
    chi = _SIG_Y0 + _HARD * _PEEQ0 + both["p_n"]
    assert u_end > chi, f"{state}: the driver did not rise"
    f_cut = base + _b_np(u_end - both["p"], both["p"]) * (u_end - chi)
    np.testing.assert_allclose(both["f"], f_cut, rtol=1e-9, atol=1e-14)
    # The flow-stress increment counts: the pressure increment alone gives another porosity.
    f_dp = base + _b_np(u_end - both["p"], both["p"]) * (both["p"] - both["p_n"])
    assert abs(f_cut - f_dp) / abs(both["f"]) > 1e-9

    f_b0 = _F0 + (1.0 - _F0) * strain_only["dEp"] + A * (strain_only["peeq"] - _PEEQ0)
    np.testing.assert_allclose(strain_only["f"], f_b0, rtol=1e-10, atol=1e-14)
    assert np.linalg.norm(strain_only["stress"] - sigma_n) / np.linalg.norm(sigma_n) > 1e-6
