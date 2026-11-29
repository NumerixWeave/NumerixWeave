"""Implicit (Aravas) ``GTN_Uni`` return map and its consistent tangent at a material point.

The return map is checked against the rate-independent NumPy oracle; the tangent
against central differences of the executed step, with stress nucleation, PF
degradation and a rate-dependent matrix active, and through the quadratic
convergence of a Newton solve that uses it.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o
from _helpers.gtn_uni_material_point import (
    IV,
    G,
    LinearHardening,
    RateLinearHardening,
    StressModelStub,
    oracle_elastic_constants,
    stage,
    sym_metric,
)

# Stress-nucleation Gaussian of the PF-active model: mean and width of sigma_bar + p (Pa).
_SIG_N_PF, _SN_PF = 6.0e8, 3.0e8


def _degrade_once(C, p, ws, wt):
    """Apply the PF dev/vol degradation partition to a 6x6 tangent exactly once.

    The scalar-mean volumetric block ``(I.C.I)/9 (I x I)`` is degraded by ``wt``
    in tension (intact in compression) and the deviatoric remainder by ``ws``.
    """
    vv = np.outer(IV, IV)
    Cvol = (IV @ (C @ IV)) / 9.0 * vv
    Cdev = C - Cvol
    Ht = 1.0 if p >= 0.0 else 0.0
    return ws * Cdev + (wt * Ht + (1.0 - Ht)) * Cvol


@ti.data_oriented
class _StubPF:
    """PF sub-model exposing only ``drive_mode`` and ``degradation(d) = (1-d)^2``.

    ``GTN_Uni`` reads nothing else from a PF model on the implicit path.
    """

    def __init__(self, drive_mode, ti_type=ti.f64):
        self.float_ti = ti_type
        self.drive_mode = drive_mode

    @ti.func
    def degradation(self, d):
        omd = ti.cast(1.0, self.float_ti) - d
        return omd * omd


# ===========================================================================
# Oracle-wired environment: linear hardening, strain-only nucleation (B == 0).
# ===========================================================================
@pytest.fixture(scope="module")
def gtn_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import GTN_Uni as gtn_module
    from ticonstit.GTN import FStarTvergaard, GursonGrowth, GursonTvergaardNeedleman
    from ticonstit.GTN.nucleation_models import NucleationBundle
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    prm = o.GTNParams()
    E, nu = oracle_elastic_constants(prm)
    elastic = ElasticIsotropic({"E": E, "nu": nu, "rho": 7800.0}, ti_type=ti.f64)
    plastic = LinearHardening(prm.sig_y0, prm.H)
    stress_model = StressModelStub(elastic, plastic)

    fstar = FStarTvergaard(prm.q1, prm.fc, prm.ff, ti_type=ti.f64)
    porous = GursonTvergaardNeedleman(fstar, prm.q1, prm.q2, ti_type=ti.f64)
    nucleation = NucleationBundle.strain_only(prm.fN, prm.sN, prm.eN, ti_type=ti.f64)
    growth = GursonGrowth(ti_type=ti.f64)

    def make_model(do_rate=0, sm=stress_model, nuc=nucleation):
        return gtn_module.constitutive_model(
            sm,
            is_eng=2,
            GTN_Update_Flag="Implicit",
            Use_Is=False,
            do_rate=do_rate,
            ti_type=ti.f64,
            fstar=fstar,
            nucleation=nuc,
            porous_potential=porous,
            void_growth=growth,
            q1=prm.q1,
            q2=prm.q2,
            fc=prm.fc,
            ff=prm.ff,
        )

    model = make_model(0)

    # PF-active (ws from a "dev" driver, wt from a "vol+" driver) model with stress
    # nucleation on, and its PF-free twin. The stress Gaussian (Pa) spans the drivers
    # sigma_bar + p of the T in {1/3, 1, 3} states, so the term enters both tangents.
    nucleation_pf = NucleationBundle.both(
        prm.fN, prm.sN, prm.eN, _SIG_N_PF, ti_type=ti.f64, f_N_stress=prm.fN, s_N_stress=_SN_PF
    )
    stress_model_pf = StressModelStub(elastic, plastic, (_StubPF("dev"), _StubPF("vol+")))
    model_pf = make_model(0, sm=stress_model_pf, nuc=nucleation_pf)
    assert model_pf.has_asb and model_pf.has_spall, "PF model not wired active"
    model_nuc = make_model(0, nuc=nucleation_pf)
    assert model_pf.stress_nucleation and model_nuc.stress_nucleation

    # Scratch fields, allocated once.
    out_scalars = ti.field(dtype=ti.f64, shape=(8,))
    pin = ti.field(dtype=ti.f64, shape=(6,))  # p_tr, q_tr, eps_M0, f0, dEp, dEq
    probe = ti.field(dtype=ti.f64, shape=(6,))  # R1, R2, J00, J01, J10, J11
    stress_in = ti.Vector.field(6, ti.f64, shape=())
    deps_in = ti.Vector.field(6, ti.f64, shape=())
    rate_in = ti.Vector.field(6, ti.f64, shape=())  # strain rate of the PF / nucleation step
    scal_in = ti.field(ti.f64, shape=(4,))  # peeq0, f0, T, dt
    dsdt_in = ti.field(ti.f64, shape=(2,))  # d_s, d_t
    cep_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_exact_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_pf_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_nuc_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    sigma_out = ti.Vector.field(6, ti.f64, shape=())
    sigma_pf_out = ti.Vector.field(6, ti.f64, shape=())
    elastic_C_out = ti.Matrix.field(6, 6, ti.f64, shape=())

    # D = 0 throughout: the elastic predictor passes the staged stress through as
    # the trial, so the tangent is evaluated about that converged state.
    @ti.kernel
    def k_cep():
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        cep_out[None] = model.get_Cep_implicit(
            D, stress_in[None], scal_in[0], scal_in[1], scal_in[2], scal_in[3]
        )

    @ti.kernel
    def k_cep_exact():
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        cep_exact_out[None] = model.get_Cep_implicit(
            D,
            stress_in[None],
            scal_in[0],
            scal_in[1],
            scal_in[2],
            scal_in[3],
            symmetrize=False,
        )

    @ti.kernel
    def k_sigma():
        C = model.StressModel.elastic.get_Lmat(model.is_eng)
        trial = stress_in[None] + C @ deps_in[None]
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        inp = model._make_input(D, trial, scal_in[0], scal_in[1], scal_in[2], scal_in[3])
        inp.tol_res = 1e-13
        inp.tol_inc = 1e-16
        inp.max_iter = 100
        inp.line_iter_max = 30
        sigma_out[None] = model.Stress_Update(inp).stress

    @ti.kernel
    def k_elastic_C():
        elastic_C_out[None] = model.StressModel.elastic.get_Lmat(model.is_eng)

    # The PF / nucleation kernels take a loading strain rate from a fixed start stress, so
    # the stress-nucleation threshold sigma_bar_n + p_n is history held by the tangent.
    @ti.kernel
    def k_cep_pf():
        cep_pf_out[None] = model_pf.get_Cep_implicit(
            rate_in[None],
            stress_in[None],
            scal_in[0],
            scal_in[1],
            scal_in[2],
            scal_in[3],
            dsdt_in[0],
            dsdt_in[1],
        )

    @ti.kernel
    def k_cep_nuc():
        cep_nuc_out[None] = model_nuc.get_Cep_implicit(
            rate_in[None], stress_in[None], scal_in[0], scal_in[1], scal_in[2], scal_in[3]
        )

    @ti.kernel
    def k_sigma_pf():
        D = rate_in[None] + deps_in[None] / scal_in[3]
        inp = model_pf._make_input_pf(
            D,
            stress_in[None],
            scal_in[0],
            scal_in[1],
            scal_in[2],
            scal_in[3],
            dsdt_in[0],
            dsdt_in[1],
        )
        inp.tol_res = 1e-13
        inp.tol_inc = 1e-16
        inp.max_iter = 100
        inp.line_iter_max = 30
        sigma_pf_out[None] = model_pf.Stress_Update(inp).stress

    k_elastic_C()

    yield {
        "prm": prm,
        "make_model": make_model,
        "out_scalars": out_scalars,
        "pin": pin,
        "probe": probe,
        "stress_in": stress_in,
        "deps_in": deps_in,
        "scal_in": scal_in,
        "dsdt_in": dsdt_in,
        "cep_out": cep_out,
        "cep_exact_out": cep_exact_out,
        "cep_pf_out": cep_pf_out,
        "cep_nuc_out": cep_nuc_out,
        "rate_in": rate_in,
        "k_cep_nuc": k_cep_nuc,
        "sigma_out": sigma_out,
        "sigma_pf_out": sigma_pf_out,
        "k_cep": k_cep,
        "k_cep_exact": k_cep_exact,
        "k_sigma": k_sigma,
        "k_cep_pf": k_cep_pf,
        "k_sigma_pf": k_sigma_pf,
        "elastic_C": elastic_C_out[None].to_numpy().astype(np.float64),
    }
    gc.collect()
    ti.reset()


def _run_inner(model, out_scalars, *, p_tr, q_tr, eps_M0, f0, dt, do_rate):
    """One Aravas return map from a (p_tr, q_tr) trial; returns the oracle's keys."""
    stress_np = stage(q_tr, p_tr)

    @ti.kernel
    def run():
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        s0 = ti.Vector([stress_np[i] for i in ti.static(range(6))])
        inp = model._make_input(D, s0, eps_M0, f0, 300.0, dt)
        inp.do_rate = do_rate
        # Oracle inner tolerance (1e-12) so the increments agree to rtol 1e-10.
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

    run()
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
    }


def _integrate_taichi(
    model,
    out_scalars,
    prm,
    triaxiality,
    *,
    do_rate=0,
    n_steps=60,
    deqps_per_step=2.0e-4,
    f0=0.01,
    dt=1.0,
):
    """The oracle's ``integrate_triaxiality`` driver with the Taichi inner solve.

    An outer secant on the trial pressure imposes the converged triaxiality.
    """
    eps_M = 0.0
    f = f0
    p_cur = 0.0
    q_cur = 0.0
    rows = {k: [] for k in ("dEp", "dEq", "p", "q", "f", "sigbar", "eps_M")}
    conv_flags = []

    for _k in range(n_steps):
        sigbar0, _ = o.matrix_flow_stress(eps_M, prm)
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

        sigbar, _ = o.matrix_flow_stress(eps_M, prm)
        p_cur, q_cur = res["p"], res["q"]
        eps_M = res["eps_M"]
        f = res["f"]

        rows["dEp"].append(res["dEp"])
        rows["dEq"].append(res["dEq"])
        rows["p"].append(p_cur)
        rows["q"].append(q_cur)
        rows["f"].append(f)
        rows["sigbar"].append(sigbar)
        rows["eps_M"].append(eps_M)

        if f >= prm.ff:
            break

    out = {k: np.asarray(v) for k, v in rows.items()}
    out["conv_flags"] = conv_flags
    return out


def _plastic_state(prm, T, n_steps=20):
    """Walk the oracle to a void-active plastic state at triaxiality ``T``.

    Returns the trial Cauchy stress of the last step and its start-of-step
    (peeq, f); fed as the trial it lands the same converged plastic step.
    """
    mu = prm.mu
    eps_M = 0.0
    f = 0.01
    q_cur = 0.0
    for _k in range(n_steps):
        sigbar0, _ = o.matrix_flow_stress(eps_M, prm)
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
            st = o.AravasState(p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M, f0=f, prm=prm)
            dEp, dEq, _ok = o._newton_aravas(st, 1e-7, 2e-4, tol=1e-13, maxit=200)
            s = o._state_from_increments(dEp, dEq, st)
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
        s = o._state_from_increments(dEp, dEq, st)
        q_cur = s["q"]
        eps_M = s["eps_M"]
        f = s["f"]
    return stage(q_tr, p_tr), eps_M, f


def _stage_state(env, sigma_n, peeq0, f0, T=300.0, dt=1.0, deps=None, d_s=None, d_t=None):
    env["stress_in"][None] = ti.Vector(sigma_n.tolist())
    if deps is not None:
        env["deps_in"][None] = ti.Vector(deps.tolist())
    env["scal_in"][0] = peeq0
    env["scal_in"][1] = f0
    env["scal_in"][2] = T
    env["scal_in"][3] = dt
    if d_s is not None:
        env["dsdt_in"][0] = d_s
        env["dsdt_in"][1] = d_t


def _eval(env, kernel, out, sigma_n, peeq0, f0, **kw):
    _stage_state(env, sigma_n, peeq0, f0, **kw)
    env[kernel]()
    return env[out][None].to_numpy().astype(np.float64)


def _fd_tangent(env, sigma_n, peeq0, f0, h=1e-9, pf=None):
    """Central-difference d(sigma)/d(eps_trial) of the converged return map."""
    kernel, out = ("k_sigma_pf", "sigma_pf_out") if pf else ("k_sigma", "sigma_out")
    kw = {"d_s": pf[0], "d_t": pf[1]} if pf else {}
    FD = np.zeros((6, 6), dtype=np.float64)
    for j in range(6):
        ep = np.zeros(6)
        ep[j] = h
        sp = _eval(env, kernel, out, sigma_n, peeq0, f0, deps=ep, **kw)
        sm = _eval(env, kernel, out, sigma_n, peeq0, f0, deps=-ep, **kw)
        FD[:, j] = (sp - sm) / (2.0 * h)
    return FD


def _eval_cep(env, sigma_n, peeq0, f0):
    return _eval(env, "k_cep", "cep_out", sigma_n, peeq0, f0)


class TestImplicitReturn:
    def test_return_map_reproduces_oracle_trajectories(self, gtn_env):
        """do_rate=0 reproduces the golden trajectories (T in {1/3, 1, 3} and pure shear)."""
        prm = gtn_env["prm"]
        model = gtn_env["make_model"](do_rate=0)
        out_scalars = gtn_env["out_scalars"]

        gold_set = o.golden_trajectories(prm=prm)

        final_f = {}
        for T, label in ((1.0 / 3.0, "T=1/3"), (1.0, "T=1"), (3.0, "T=3")):
            gold = gold_set[label]
            ours = _integrate_taichi(model, out_scalars, prm, T, do_rate=0)
            assert all(c == 1 for c in ours["conv_flags"]), f"inner Newton diverged at {label}"
            assert ours["f"].size == gold.f.size and ours["f"].size > 0
            for key in ("p", "q", "f", "eps_M", "dEp", "dEq"):
                np.testing.assert_allclose(
                    ours[key],
                    getattr(gold, key),
                    rtol=1e-10,
                    atol=1e-12,
                    err_msg=f"{label} mismatch in {key}",
                )
            final_f[T] = ours["f"][-1]
        # Higher triaxiality grows voids faster.
        assert final_f[1.0 / 3.0] < final_f[1.0] < final_f[3.0]

        # Pure shear: dPhi/dp = 0 forces dEp = 0, so p = 0 exactly here; the
        # oracle's damped Newton leaves dEp ~ 1e-13 (p ~ 1e-6 on a 1e8 stress
        # scale), hence the absolute floors on p and dEp.
        gold_shear = gold_set["shear"]
        ours_shear = _integrate_taichi(model, out_scalars, prm, 0.0, do_rate=0)
        assert all(c == 1 for c in ours_shear["conv_flags"]), "inner Newton diverged in pure shear"
        for key in ("q", "f", "eps_M", "dEq"):
            np.testing.assert_allclose(
                ours_shear[key],
                getattr(gold_shear, key),
                rtol=1e-10,
                atol=1e-12,
                err_msg=f"pure-shear mismatch in {key}",
            )
        np.testing.assert_allclose(ours_shear["p"], 0.0, atol=1e-3)
        np.testing.assert_array_equal(ours_shear["dEp"], 0.0)

    def test_residual_jacobian_match_oracle(self, gtn_env):
        """In-kernel residual and analytic 2x2 Jacobian match the oracle at a non-converged iterate."""
        prm = gtn_env["prm"]
        model = gtn_env["make_model"](do_rate=0)
        pin = gtn_env["pin"]
        probe = gtn_env["probe"]

        @ti.kernel
        def probe_kernel():
            p_tr = pin[0]
            q_tr = pin[1]
            eps_M0 = pin[2]
            f0 = pin[3]
            dEp = pin[4]
            dEq = pin[5]
            mu = ti.cast(model.StressModel.elastic.mu, ti.f64)
            K_b = ti.cast(model.StressModel.elastic.K, ti.f64)
            p = p_tr - K_b * dEp
            q = q_tr - 3.0 * mu * dEq
            gp = model._gtn_params_scalar()
            sb, _sd = model._matrix_flow_stress(eps_M0, 0.0, 300.0, 1.0, gp)
            one_m_f = 1.0 - f0
            deM = (p * dEp + q * dEq) / (one_m_f * sb)
            A_val, _a = model.nucleation.strain_rate(eps_M0)
            B_val, _b = model.nucleation.stress_rate(sb, p, 1)
            dfg = model.void_growth.void_growth(
                f0,
                dEp,
                ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                q,
                ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            )
            f = f0 + dfg + A_val * deM + B_val * (q - q_tr)

            dpdq, dpdp, _c, _d = model.porous_potential.dPhi(q, p, sb, f)
            probe[0] = dEp * dpdq - dEq * dpdp
            probe[1] = model.porous_potential.Phi(q, p, sb, f)

            fst = model.fstar.value(f)
            dfst_df = model.fstar.deriv(f)
            _arg, cosh_arg, sinh_arg = model._gtn_cosh_sinh_arg(p, sb)
            sb2 = sb * sb
            darg_dp = 1.5 * ti.cast(model.q2, ti.f64) / sb
            dp_dEp = -K_b
            dq_dEq = -3.0 * mu
            a_qq = 2.0 / sb2
            a_pp = 2.0 * model.q1 * fst * cosh_arg * (darg_dp * darg_dp)
            a_pf = 2.0 * model.q1 * sinh_arg * darg_dp
            a_qf = 0.0
            dPhi_dfst = 2.0 * model.q1 * cosh_arg - 2.0 * model.q1 * model.q1 * fst
            denom_w = one_m_f * sb
            ddeM_dEp = (p + dEp * dp_dEp) / denom_w
            ddeM_dEq = (q + dEq * dq_dEq) / denom_w
            df_dEp = one_m_f + A_val * ddeM_dEp
            df_dEq = A_val * ddeM_dEq + B_val * dq_dEq
            dfst_dEp = dfst_df * df_dEp
            dfst_dEq = dfst_df * df_dEq
            d_dpdq_dEp = a_qf * dfst_dEp
            d_dpdp_dEp = a_pp * dp_dEp + a_pf * dfst_dEp
            d_dpdq_dEq = a_qq * dq_dEq + a_qf * dfst_dEq
            d_dpdp_dEq = a_pf * dfst_dEq
            probe[2] = dpdq + dEp * d_dpdq_dEp - dEq * d_dpdp_dEp
            probe[3] = -dpdp + dEp * d_dpdq_dEq - dEq * d_dpdp_dEq
            probe[4] = dpdp * dp_dEp + dPhi_dfst * dfst_dEp
            probe[5] = dpdq * dq_dEq + dPhi_dfst * dfst_dEq

        # A plastic state with (dEp, dEq) deliberately off the solution.
        eps_M0, f0 = 0.05, 0.05
        sigbar0, _ = o.matrix_flow_stress(eps_M0, prm)
        q_tr = 1.2 * sigbar0
        p_tr = 1.0 * q_tr
        dEp, dEq = 3.0e-4, 5.0e-4

        st = o.AravasState(p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M0, f0=f0, prm=prm, isnuc=1)
        R_ref = o.residual(dEp, dEq, st)
        J_ref = o.jacobian(dEp, dEq, st)
        J_fd = o.jacobian_fd(dEp, dEq, st)

        pin.from_numpy(np.array([p_tr, q_tr, eps_M0, f0, dEp, dEq], dtype=np.float64))
        probe_kernel()
        pv = probe.to_numpy()

        assert abs(R_ref[1]) > 1e-3, "probe state should be off the yield surface"
        np.testing.assert_allclose(pv[0], R_ref[0], rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(pv[1], R_ref[1], rtol=1e-10, atol=1e-14)
        J_ours = np.array([[pv[2], pv[3]], [pv[4], pv[5]]])
        np.testing.assert_allclose(J_ours, J_ref, rtol=1e-10, atol=1e-6)
        np.testing.assert_allclose(J_ours, J_fd, rtol=1e-5, atol=1e-3)

    def test_coalescence_cap_and_failure_flag(self, gtn_env):
        """Inside the failure band (f* >= 0.9/q1) flow freezes, f is capped at ff and the flag trips."""
        prm = gtn_env["prm"]
        model = gtn_env["make_model"](do_rate=0)

        f_u = 1.0 / prm.q1
        Xk = (f_u - prm.fc) / (prm.ff - prm.fc)
        f0 = prm.fc + (0.9 * f_u - prm.fc) / Xk + 1e-4  # just inside the band

        model.reset_failed_flag()
        sigbar0, _ = o.matrix_flow_stress(0.05, prm)
        q_tr = 1.3 * sigbar0
        res = _run_inner(
            model,
            gtn_env["out_scalars"],
            p_tr=q_tr,
            q_tr=q_tr,
            eps_M0=0.05,
            f0=f0,
            dt=1.0,
            do_rate=0,
        )
        assert res["dEp"] == 0.0 and res["dEq"] == 0.0
        assert res["f"] <= prm.ff + 1e-15
        assert model.simulation_failed_flag[None] == 1

    def test_elastic_step_passthrough(self, gtn_env):
        prm = gtn_env["prm"]
        model = gtn_env["make_model"](do_rate=0)

        model.reset_failed_flag()
        sigbar0, _ = o.matrix_flow_stress(0.0, prm)
        res = _run_inner(
            model,
            gtn_env["out_scalars"],
            p_tr=0.0,
            q_tr=0.1 * sigbar0,
            eps_M0=0.0,
            f0=0.01,
            dt=1.0,
            do_rate=0,
        )
        assert res["converged"] == 1
        assert res["dEp"] == 0.0 and res["dEq"] == 0.0
        assert res["f"] == 0.01
        assert res["eps_M"] == 0.0
        assert model.simulation_failed_flag[None] == 0

    def test_rate_dependent_converges(self, gtn_env):
        """The do_rate=1 inner Newton converges across the triaxiality sweep and grows voids."""
        prm = gtn_env["prm"]
        model = gtn_env["make_model"](do_rate=1)
        for T in o.GOLDEN_TRIAXIALITIES:
            ours = _integrate_taichi(
                model, gtn_env["out_scalars"], prm, T, do_rate=1, n_steps=20, dt=1.0
            )
            assert all(c == 1 for c in ours["conv_flags"]), f"diverged at T={T}"
            assert ours["f"][-1] > 0.01

    def test_cep_vs_fd_across_triaxiality(self, gtn_env):
        """The symmetrized tangent matches sym(FD) of the return map at void-active states."""
        prm = gtn_env["prm"]
        C = gtn_env["elastic_C"]
        for T in (1.0 / 3.0, 1.0, 3.0):
            sigma_n, peeq0, f0 = _plastic_state(prm, T)
            assert f0 > 0.01, f"T={T}: state not void-active"

            Cep = _eval_cep(gtn_env, sigma_n, peeq0, f0)
            FD_sym = sym_metric(_fd_tangent(gtn_env, sigma_n, peeq0, f0))
            rel = np.linalg.norm(Cep - FD_sym) / max(np.linalg.norm(FD_sym), 1e-30)
            assert rel < 1e-6, f"T={T}: ||Cep - sym(FD)||/||sym(FD)|| = {rel:.3e}"
            assert np.linalg.norm(Cep - C) / np.linalg.norm(C) > 1e-3, (
                f"T={T}: tangent equals the elastic stiffness"
            )

    def test_cep_exact_vs_full_fd(self, gtn_env):
        """symmetrize=False returns the unprojected tangent, matching the full FD (incl. antisymmetric part)."""
        prm = gtn_env["prm"]
        max_rel_asym = 0.0
        for T in (1.0 / 3.0, 1.0, 3.0):
            sigma_n, peeq0, f0 = _plastic_state(prm, T)
            assert f0 > 0.01, f"T={T}: state not void-active"

            Cep_exact = _eval(gtn_env, "k_cep_exact", "cep_exact_out", sigma_n, peeq0, f0)
            FD = _fd_tangent(gtn_env, sigma_n, peeq0, f0)
            rel = np.linalg.norm(Cep_exact - FD) / max(np.linalg.norm(FD), 1e-30)
            assert rel < 1e-6, f"T={T}: ||Cep_exact - FD||/||FD|| = {rel:.3e}"

            GK = G @ Cep_exact
            max_rel_asym = max(
                max_rel_asym, np.linalg.norm(GK - GK.T) / max(np.linalg.norm(GK), 1e-30)
            )
        # The non-associated map is genuinely unsymmetric somewhere on the sweep.
        assert max_rel_asym > 1e-6, (
            f"exact tangent symmetric on the whole sweep ({max_rel_asym:.3e})"
        )

    def test_cep_pf_active_vs_fd(self, gtn_env):
        """With PF degradation and stress nucleation active, degradation is applied once.

        Each state is reached by a loading step from 0.6 of the walked trial stress. The PF
        tangent equals the dev/vol partition applied once to the undegraded tangent of the
        same nucleating law (machine precision), and that law's nucleation term is active.
        Against the FD of the degraded return map it agrees only to ~5e-2: the scalar-mean
        volumetric partition is not the exact derivative of the ``ws S_dev + wt p I`` split;
        a double-``ws`` error is ~0.2-0.4.
        """
        prm = gtn_env["prm"]
        C = gtn_env["elastic_C"]
        d_s, d_t = 0.3, 0.2
        ws = (1.0 - d_s) ** 2
        wt = (1.0 - d_t) ** 2
        for T in (1.0 / 3.0, 1.0, 3.0):
            trial, peeq0, f0 = _plastic_state(prm, T)
            assert f0 > 0.01, f"T={T}: state not void-active"
            sigma_n = 0.6 * trial
            gtn_env["rate_in"][None] = ti.Vector(np.linalg.solve(C, trial - sigma_n).tolist())

            Cep_pf = _eval(gtn_env, "k_cep_pf", "cep_pf_out", sigma_n, peeq0, f0, d_s=d_s, d_t=d_t)
            Cep_nuc = _eval(gtn_env, "k_cep_nuc", "cep_nuc_out", sigma_n, peeq0, f0)
            Cep_bare = _eval_cep(gtn_env, trial, peeq0, f0)
            assert np.linalg.norm(Cep_nuc - C) / np.linalg.norm(C) > 1e-3, f"T={T}: not plastic"
            rel_nuc = np.linalg.norm(Cep_nuc - Cep_bare) / np.linalg.norm(Cep_bare)
            assert rel_nuc > 1e-4, f"T={T}: stress nucleation not exercised ({rel_nuc:.3e})"
            p_state = float(trial[0] + trial[1] + trial[2]) / 3.0

            # Default ("none") deviatoric spall closure: ws carries no wt.
            ws_eff = ws
            expect = _degrade_once(Cep_nuc, p_state, ws_eff, wt)
            rel_once = np.linalg.norm(Cep_pf - expect) / max(np.linalg.norm(expect), 1e-30)
            assert rel_once < 1e-12, f"T={T}: PF tangent is not degrade-once ({rel_once:.3e})"

            FD_sym = sym_metric(_fd_tangent(gtn_env, sigma_n, peeq0, f0, pf=(d_s, d_t)))
            rel_fd = np.linalg.norm(Cep_pf - FD_sym) / max(np.linalg.norm(FD_sym), 1e-30)
            assert rel_fd < 1e-1, f"T={T}: PF-active Cep vs sym(FD) rel={rel_fd:.3e}"
            rel_pf = np.linalg.norm(Cep_pf - Cep_nuc) / max(np.linalg.norm(Cep_nuc), 1e-30)
            assert rel_pf > 1e-3, f"T={T}: PF degradation not exercised (rel={rel_pf:.3e})"

    def test_metric_symmetry(self, gtn_env):
        """G.Cep is symmetric at plastic states; an elastic step returns C verbatim."""
        prm = gtn_env["prm"]
        for T in (1.0 / 3.0, 1.0, 3.0):
            sigma_n, peeq0, f0 = _plastic_state(prm, T)
            GK = G @ _eval_cep(gtn_env, sigma_n, peeq0, f0)
            rel = np.linalg.norm(GK - GK.T) / max(np.linalg.norm(GK), 1e-30)
            assert rel < 1e-12, f"T={T}: G.Cep not metric-symmetric ({rel:.3e})"

        Cep_el = _eval_cep(gtn_env, np.array([1.0e5, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.0, 0.01)
        np.testing.assert_allclose(Cep_el, gtn_env["elastic_C"], rtol=1e-12, atol=1e-6)


# ===========================================================================
# Stress nucleation and a rate-dependent matrix: element-aware tangent entry
# ``get_Cep_implicit_elem`` against history-fixed central differences.
# ===========================================================================
_E, _NU = 2.0e11, 0.3
_SIG_Y0, _HARD = 2.5e8, 1.0e9
_PEEQ0, _F0, _TEMP, _DT = 0.0, 0.02, 300.0, 1.0e-3
_SIGN_STRESS, _SN_STRESS, _FN_STRESS = 3.7e8, 2.0e8, 0.04

# Yielded trial states (q_tr, p_tr) with hydrostatic content; D = 0 makes the
# staged stress the elastic predictor.
_STATES = {
    "uniaxialish": (3.2e8, 1.0e8),
    "tri": (3.0e8, 1.4e8),
}


def _fd_tangent_hist_fixed(run_step_D, sigma_n, dt, D0, h=1.0e-7):
    """Central-difference tangent perturbing the strain rate about ``D0`` at fixed sigma_n.

    Holding sigma_n fixed keeps the stress-nucleation threshold ``sigma_bar_n + p_n``
    (history), as in an FE Newton step.
    """
    FD = np.zeros((6, 6), dtype=np.float64)
    for j in range(6):
        ej = np.zeros(6)
        ej[j] = h / dt
        sp = run_step_D(sigma_n, D0 + ej)
        sm = run_step_D(sigma_n, D0 - ej)
        FD[:, j] = (sp - sm) / (2.0 * h)
    return FD


def _stress_nucleation_model(gtn_module, sm, do_rate):
    """Implicit model with strain and stress nucleation; the stress Gaussian is on the sigbar+p scale."""
    from ticonstit.GTN import NucleationBundle

    nuc = NucleationBundle.both(
        _FN_STRESS,
        0.1,
        0.3,
        _SIGN_STRESS,
        ti_type=ti.f64,
        f_N_stress=_FN_STRESS,
        s_N_stress=_SN_STRESS,
    )
    return gtn_module.constitutive_model(
        sm,
        is_eng=2,
        GTN_Update_Flag="Implicit",
        Use_Is=False,
        do_rate=do_rate,
        ti_type=ti.f64,
        q1=1.5,
        q2=1.0,
        fc=0.15,
        ff=0.25,
        f_N=_FN_STRESS,
        s_N=_SN_STRESS,
        eps_N=0.3,
        sig_N=_SIGN_STRESS,
        f_N_stress=_FN_STRESS,
        s_N_stress=_SN_STRESS,
        nucleation=nuc,
    )


def _build_isnuc_env(rate):
    """Element-aware tangent kernels (isnuc in {0, 1}) and history-fixed step kernels."""
    from ticonstit import GTN_Uni as gtn_module
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": _E, "nu": _NU, "rho": 7800.0}, ti_type=ti.f64)
    plastic = (
        RateLinearHardening(_SIG_Y0, _HARD, m=0.02) if rate else LinearHardening(_SIG_Y0, _HARD)
    )
    model = _stress_nucleation_model(gtn_module, StressModelStub(elastic, plastic), int(rate))
    max_iter, line_iter = (200, 40) if rate else (100, 30)

    sig = ti.Vector.field(6, ti.f64, shape=())
    Dfld = ti.Vector.field(6, ti.f64, shape=())
    cep = ti.Matrix.field(6, 6, ti.f64, shape=())
    cmat = ti.Matrix.field(6, 6, ti.f64, shape=())
    out_stress = ti.Vector.field(6, ti.f64, shape=())

    @ti.kernel
    def k_cmat():
        cmat[None] = model.StressModel.elastic.get_Lmat(model.is_eng)

    def _cep_kernel(isnuc):
        @ti.kernel
        def k():
            cep[None] = model.get_Cep_implicit_elem(
                Dfld[None],
                sig[None],
                _PEEQ0,
                _F0,
                _TEMP,
                _DT,
                0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                False,
                isnuc,
            )

        return k

    def _step_kernel(isnuc):
        @ti.kernel
        def k():
            inp = model._make_input(Dfld[None], sig[None], _PEEQ0, _F0, _TEMP, _DT)
            inp.isnuc = isnuc
            inp.tol_res = 1e-13
            inp.tol_inc = 1e-16
            inp.max_iter = max_iter
            inp.line_iter_max = line_iter
            out_stress[None] = model.Stress_Update(inp).stress

        def _run(sigma_n, D):
            sig[None] = ti.Vector(sigma_n.tolist())
            Dfld[None] = ti.Vector(D.tolist())
            k()
            return out_stress[None].to_numpy().astype(np.float64)

        return _run

    cep_kernels = {1: _cep_kernel(1), 0: _cep_kernel(0)}
    step_D = {1: _step_kernel(1), 0: _step_kernel(0)}
    k_cmat()

    def eval_cep(gate, sigma, D):
        sig[None] = ti.Vector(sigma.tolist())
        Dfld[None] = ti.Vector(D.tolist())
        cep_kernels[gate]()
        return cep[None].to_numpy().astype(np.float64)

    return {"C": cmat[None].to_numpy().astype(np.float64), "eval_cep": eval_cep, "step_D": step_D}


@pytest.fixture(scope="module")
def isnuc_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield _build_isnuc_env(rate=False)
    gc.collect()
    ti.reset()


def _loading(env, state):
    """Start at 0.6 of the staged trial stress; the strain rate that reaches the trial."""
    trial = stage(*_STATES[state])
    sigma_n = 0.6 * trial
    return sigma_n, np.linalg.solve(env["C"], trial - sigma_n) / _DT


@pytest.mark.parametrize("state", list(_STATES))
def test_isnuc_gates_tangent(isnuc_env, state):
    """With stress nucleation active, isnuc=1 and isnuc=0 give different tangents."""
    sigma, D0 = _loading(isnuc_env, state)
    cep1 = isnuc_env["eval_cep"](1, sigma, D0)
    cep0 = isnuc_env["eval_cep"](0, sigma, D0)
    rel = np.linalg.norm(cep1 - cep0) / np.linalg.norm(cep0)
    assert rel > 1e-5, f"{state}: isnuc inert in implicit tangent ({rel:.2e})"


@pytest.mark.parametrize("state", list(_STATES))
@pytest.mark.parametrize("gate", [0, 1])
def test_isnuc_tangent_fd_matches_step(isnuc_env, gate, state):
    """The exact tangent matches the history-fixed FD of the executed step for both isnuc gates."""
    sigma, D0 = _loading(isnuc_env, state)
    Cep = isnuc_env["eval_cep"](gate, sigma, D0)
    C = isnuc_env["C"]
    assert np.linalg.norm(Cep - C) / np.linalg.norm(C) > 1e-3, f"{state}: not plastic"
    FD = _fd_tangent_hist_fixed(isnuc_env["step_D"][gate], sigma, _DT, D0)
    np.testing.assert_allclose(Cep, FD, rtol=1e-6, atol=1e-3 * np.abs(FD).max())


@pytest.fixture(scope="module")
def isnuc_rate_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield _build_isnuc_env(rate=True)
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("state", list(_STATES))
@pytest.mark.parametrize("gate", [0, 1])
def test_rate_dependent_tangent_fd_matches_step(isnuc_rate_env, gate, state):
    """do_rate=1: the tangent carries the rate-factor sigbar sensitivity and matches the FD.

    A frozen-sigbar tangent is ~0.8 % off for either isnuc gate.
    """
    sigma, D0 = _loading(isnuc_rate_env, state)
    Cep = isnuc_rate_env["eval_cep"](gate, sigma, D0)
    C = isnuc_rate_env["C"]
    assert np.linalg.norm(Cep - C) / np.linalg.norm(C) > 1e-3, f"{state}: not plastic"
    FD = _fd_tangent_hist_fixed(isnuc_rate_env["step_D"][gate], sigma, _DT, D0)
    np.testing.assert_allclose(Cep, FD, rtol=1e-6, atol=1e-3 * np.abs(FD).max())


# ---------------------------------------------------------------------------
# Newton convergence order. A single material-point Newton solves
# sigma(D) = sigma* with the consistent tangent as its Jacobian (the local
# proxy for an FE outer Newton): quadratic convergence. A frozen elastic
# predictor from the same start is only linear.
# ---------------------------------------------------------------------------
_NK_RTOL = 1.0e-9
_NK_EPS_STAR = np.array([6.0e-4, -2.0e-4, -2.0e-4, 1.5e-4, 1.0e-4, 5.0e-5])
_NK_DSTAR = _NK_EPS_STAR / _DT  # the root, as a strain rate (eps_trial = D dt)
_NK_START = 0.95 * _NK_DSTAR  # inside the quadratic basin


def _nk_residuals(run_step_D, sigma_n, sigma_star, x0, tangent_at_D=None, frozen_J=None, max_it=40):
    """Newton on sigma(D) = sigma_star; Jacobian = tangent(D) dt or a frozen one. Returns ||r_k||."""
    x = x0.copy()
    res = []
    scale = float(np.linalg.norm(sigma_star)) + 1.0
    for _ in range(max_it):
        r = run_step_D(sigma_n, x) - sigma_star
        nr = float(np.linalg.norm(r))
        res.append(nr)
        if nr <= _NK_RTOL * scale:
            break
        C = frozen_J if frozen_J is not None else tangent_at_D(x)
        x = x + np.linalg.solve(C * _DT, -r)
    return res, scale


def _nk_niter_to_rtol(res, scale, rtol=_NK_RTOL):
    tol = rtol * scale
    for i, v in enumerate(res):
        if v <= tol:
            return i
    return None


def _nk_max_digit_ratio(res, scale, floor_rel=1.0e-14):
    """Largest one-step gain ratio in correct digits d_k = -log10(r_k/scale) (quadratic: >~2)."""
    floor = floor_rel * scale
    d = [-np.log10(v / scale) for v in res if floor < v < scale]
    best = 0.0
    for k in range(len(d) - 1):
        if d[k] > 0.0 and d[k + 1] > d[k]:
            best = max(best, d[k + 1] / d[k])
    return best


@pytest.fixture(scope="module")
def nk_quad_env():
    """do_rate in {0, 1} models with stress nucleation; step and tangent evaluated at the iterate D."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import GTN_Uni as gtn_module
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": _E, "nu": _NU, "rho": 7800.0}, ti_type=ti.f64)
    models = {
        0: _stress_nucleation_model(
            gtn_module, StressModelStub(elastic, LinearHardening(_SIG_Y0, _HARD)), 0
        ),
        1: _stress_nucleation_model(
            gtn_module, StressModelStub(elastic, RateLinearHardening(_SIG_Y0, _HARD, m=0.02)), 1
        ),
    }

    sig = ti.Vector.field(6, ti.f64, shape=())
    Dfld = ti.Vector.field(6, ti.f64, shape=())
    cep = ti.Matrix.field(6, 6, ti.f64, shape=())
    cmat = ti.Matrix.field(6, 6, ti.f64, shape=())
    out_stress = ti.Vector.field(6, ti.f64, shape=())
    model0 = models[0]

    @ti.kernel
    def k_cmat():
        cmat[None] = model0.StressModel.elastic.get_Lmat(model0.is_eng)

    def _kernels(model):
        @ti.kernel
        def k_step():
            inp = model._make_input(Dfld[None], sig[None], _PEEQ0, _F0, _TEMP, _DT)
            inp.isnuc = 1
            inp.tol_res = 1e-13
            inp.tol_inc = 1e-16
            inp.max_iter = 200
            inp.line_iter_max = 40
            out_stress[None] = model.Stress_Update(inp).stress

        @ti.kernel
        def k_cep():
            cep[None] = model.get_Cep_implicit_elem(
                Dfld[None],
                sig[None],
                _PEEQ0,
                _F0,
                _TEMP,
                _DT,
                0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                False,
                1,
            )

        def step(sigma_n, D):
            sig[None] = ti.Vector(sigma_n.tolist())
            Dfld[None] = ti.Vector(D.tolist())
            k_step()
            return out_stress[None].to_numpy().astype(np.float64)

        def tangent(D):
            Dfld[None] = ti.Vector(D.tolist())
            k_cep()
            return cep[None].to_numpy().astype(np.float64)

        return {"step": step, "tangent": tangent}

    env = {do_rate: _kernels(model) for do_rate, model in models.items()}
    k_cmat()
    env["Ce"] = cmat[None].to_numpy().astype(np.float64)
    env["_sig"] = sig
    yield env
    gc.collect()
    ti.reset()


@pytest.mark.parametrize("state", list(_STATES))
@pytest.mark.parametrize("do_rate", [0, 1])
def test_newton_converges_quadratically_with_consistent_tangent(nk_quad_env, do_rate, state):
    sigma = stage(*_STATES[state])
    step_D, tangent_D = nk_quad_env[do_rate]["step"], nk_quad_env[do_rate]["tangent"]

    # The tangent kernel reads the staged start-of-step stress (frozen history).
    nk_quad_env["_sig"][None] = ti.Vector(sigma.tolist())
    sigma_star = step_D(sigma, _NK_DSTAR)

    res_c, scale = _nk_residuals(step_D, sigma, sigma_star, _NK_START, tangent_at_D=tangent_D)
    Ce = nk_quad_env["Ce"]
    assert np.linalg.norm(tangent_D(_NK_START) - Ce) > 1e-3 * np.linalg.norm(Ce), (
        f"{state}/do_rate={do_rate}: not plastic"
    )
    assert all(res_c[i + 1] < res_c[i] for i in range(len(res_c) - 1)), res_c
    n_c = _nk_niter_to_rtol(res_c, scale)
    assert n_c is not None and n_c <= 6, f"{state}/do_rate={do_rate}: n={n_c}: {res_c}"
    assert _nk_max_digit_ratio(res_c, scale) >= 1.6, res_c

    res_f, scale_f = _nk_residuals(step_D, sigma, sigma_star, _NK_START, frozen_J=Ce, max_it=20)
    assert _nk_niter_to_rtol(res_f, scale_f) is None, res_f
    assert _nk_max_digit_ratio(res_f, scale_f) < 1.6, res_f
