"""Forward-gradient ``Rate_Tangent`` GTN update and its consistent tangent at a material point.

The rate path has no oracle: it is cross-validated against the implicit return
map in the Delta-t -> 0 limit (a ~1e-3..2e-2 path floor remains: one large
implicit increment vs many small rate steps), driven to coalescence, and its
tangent checked against central differences of the executed step.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o
from _helpers.gtn_uni_material_point import (
    G,
    LinearHardening,
    StressModelStub,
    oracle_elastic_constants,
    stage,
    sym_metric,
)

# Rate/thermal-neutral Voce and Johnson-Cook laws (m=0 / C=0, alpha=0, T=T_ref).
_VOCE_PARAMS = {
    "sigma0": 2.5e8,
    "Q_inf": 3.0e8,
    "b": 12.0,
    "edot0": 1.0,
    "m": 0.0,
    "alpha": 0.0,
    "T_ref": 300.0,
}
_JC_PARAMS = {
    "A": 2.5e8,
    "B": 4.0e8,
    "n": 0.5,
    "C": 0.0,
    "edot0": 1.0,
    "m": 1.0,
    "T_ref": 300.0,
    "T_melt": 1800.0,
}


def _oracle_hooks(prm):
    from ticonstit.GTN import FStarTvergaard, GursonGrowth, GursonTvergaardNeedleman
    from ticonstit.GTN.nucleation_models import NucleationBundle

    fstar = FStarTvergaard(prm.q1, prm.fc, prm.ff, ti_type=ti.f64)
    return {
        "fstar": fstar,
        "porous_potential": GursonTvergaardNeedleman(fstar, prm.q1, prm.q2, ti_type=ti.f64),
        "nucleation": NucleationBundle.strain_only(prm.fN, prm.sN, prm.eN, ti_type=ti.f64),
        "void_growth": GursonGrowth(ti_type=ti.f64),
    }


def _gtn_model(prm, stress_model, flag, hooks, **overrides):
    from ticonstit import GTN_Uni as gtn_module

    kw = dict(hooks)
    kw.update(overrides)
    return gtn_module.constitutive_model(
        stress_model,
        is_eng=2,
        GTN_Update_Flag=flag,
        Use_Is=False,
        do_rate=0,
        ti_type=ti.f64,
        q1=prm.q1,
        q2=prm.q2,
        fc=prm.fc,
        ff=prm.ff,
        **kw,
    )


# ===========================================================================
# Update: oracle-wired linear hardening plus Voce / Johnson-Cook matrices.
# ===========================================================================
@pytest.fixture(scope="module")
def rt_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook, VoceHardeningModel

    prm = o.GTNParams()
    E, nu = oracle_elastic_constants(prm)
    elastic = ElasticIsotropic({"E": E, "nu": nu, "rho": 7800.0}, ti_type=ti.f64)
    hooks = _oracle_hooks(prm)

    sm_lin = StressModelStub(elastic, LinearHardening(prm.sig_y0, prm.H))
    sm_voce = StressModelStub(elastic, VoceHardeningModel(_VOCE_PARAMS, ti_type=ti.f64))
    sm_jc = StressModelStub(elastic, JohnsonCook(_JC_PARAMS, ti_type=ti.f64))

    models = {
        "model_impl": _gtn_model(prm, sm_lin, "Implicit", hooks),
        "model_rate": _gtn_model(prm, sm_lin, "Rate_Tangent", hooks),
        "model_rate_voce": _gtn_model(prm, sm_voce, "Rate_Tangent", hooks),
        "model_rate_jc": _gtn_model(prm, sm_jc, "Rate_Tangent", hooks),
    }

    # One compile-once kernel per model; per-call inputs flow through fields.
    inp_stress = ti.Vector.field(6, ti.f64, shape=())
    inp_scalars = ti.field(ti.f64, shape=(6,))  # peeq, f, T, dt, theta, (spare)
    out_scalars = ti.field(dtype=ti.f64, shape=(10,))
    stress_io = ti.Vector.field(6, ti.f64, shape=())
    sub_state = ti.field(dtype=ti.f64, shape=(4,))  # peeq, f, conv_all, (spare)

    def _build_step_kernel(model):
        @ti.kernel
        def run():
            D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            inp = model._make_input(
                D,
                inp_stress[None],
                inp_scalars[0],
                inp_scalars[1],
                inp_scalars[2],
                inp_scalars[3],
            )
            inp.theta = inp_scalars[4]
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
            out_scalars[8] = out.theta
            sf = out.stress
            out_scalars[9] = sf[0] + sf[1] + sf[2]

        return run

    yield {
        "prm": prm,
        **models,
        "kernels": {key: _build_step_kernel(m) for key, m in models.items()},
        "inp_stress": inp_stress,
        "inp_scalars": inp_scalars,
        "out_scalars": out_scalars,
        "stress_io": stress_io,
        "sub_state": sub_state,
        "mu": prm.mu,
        "K": prm.K,
    }
    gc.collect()
    ti.reset()


def _run_step(env, model_key, *, p_tr, q_tr, eps_M0, f0, dt, theta=1.0, T=300.0):
    """One stress update from a (p_tr, q_tr) trial through the precompiled kernel."""
    env["inp_stress"][None] = ti.Vector(stage(q_tr, p_tr).tolist())
    env["inp_scalars"][0] = eps_M0
    env["inp_scalars"][1] = f0
    env["inp_scalars"][2] = T
    env["inp_scalars"][3] = dt
    env["inp_scalars"][4] = theta

    env["kernels"][model_key]()
    s = env["out_scalars"].to_numpy()
    return {
        "dEp": s[0],
        "dEq": s[1],
        "p": s[2],
        "q": s[3],
        "f": s[4],
        "eps_M": s[5],
        "converged": round(s[6]),
        "edot": s[7],
        "theta": s[8],
        "stress_trace": s[9],
    }


def _run_rt_single(env, *, p_tr, q_tr, eps_M0, f0, dt, theta, T=300.0):
    """One rate-tangent step at the model's default tolerances."""
    model = env["model_rate"]
    out_scalars = env["out_scalars"]
    stress_np = stage(q_tr, p_tr)
    theta_v = float(theta)

    @ti.kernel
    def run():
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        s0 = ti.Vector([stress_np[i] for i in ti.static(range(6))])
        inp = model._make_input(D, s0, eps_M0, f0, T, dt)
        inp.theta = theta_v
        out = model.Stress_Update(inp)
        out_scalars[0] = out.dEp
        out_scalars[1] = out.dEq
        out_scalars[2] = out.p
        out_scalars[3] = out.VM
        out_scalars[4] = out.f
        out_scalars[6] = ti.cast(out.converged, ti.f64)
        out_scalars[8] = out.theta

    run()
    s = out_scalars.to_numpy()
    return {
        "dEp": s[0],
        "dEq": s[1],
        "p": s[2],
        "q": s[3],
        "f": s[4],
        "converged": round(s[6]),
        "theta": s[8],
    }


def _implicit_one_step(env, *, T_tri, q_tr, eps_M0, f0, dt):
    """One implicit step at converged triaxiality ``T_tri`` (outer secant on p_tr)."""
    p_tr = T_tri * q_tr
    res = None
    p_prev = None
    g_prev = None
    for _outer in range(40):
        res = _run_step(env, "model_impl", p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M0, f0=f0, dt=dt)
        if res["converged"] != 1 or T_tri == 0.0:
            break
        g = res["p"] - T_tri * res["q"]
        if abs(g) <= 1e-9 * max(1.0, abs(res["q"])):
            break
        if p_prev is None or g_prev == g:
            p_next = p_tr - g
        else:
            slope = (g - g_prev) / (p_tr - p_prev)
            p_next = p_tr - g / slope
        p_prev, g_prev = p_tr, g
        p_tr = p_next
    return res


def _rate_substep_path(env, mu, *, T_tri, q_tr_total, eps_M0, f0, dt_total, n_sub, theta=1.0):
    """The implicit step's deviatoric trial increment split into ``n_sub`` rate substeps.

    Each substep re-imposes the target triaxiality on its own trial.
    """
    deqps_sub = q_tr_total / (3.0 * mu) / n_sub
    dt_sub = dt_total / n_sub

    eps_M = eps_M0
    f = f0
    q_cur = 0.0
    res = None
    for _s in range(n_sub):
        q_tr = q_cur + 3.0 * mu * deqps_sub
        res = _run_step(
            env,
            "model_rate",
            p_tr=T_tri * q_tr,
            q_tr=q_tr,
            eps_M0=eps_M,
            f0=f,
            dt=dt_sub,
            theta=theta,
        )
        if res["converged"] != 1:
            break
        q_cur = res["q"]
        eps_M = res["eps_M"]
        f = res["f"]
    return res


def _rt_substep_endstate(env, *, sigma0, peeq0, f0, D6, n, theta, T=300.0):
    """Strain-controlled: total deformation ``D6`` (dt = 1) in ``n`` serial rate substeps."""
    model = env["model_rate"]
    stress_io = env["stress_io"]
    sub_state = env["sub_state"]
    theta_v = float(theta)
    D_np = np.asarray(D6, dtype=float)

    stress_io[None] = ti.Vector(sigma0.tolist())
    sub_state[0] = peeq0
    sub_state[1] = f0
    sub_state[2] = 1.0
    nsub = int(n)
    dt_sub = 1.0 / float(n)

    # nsub / dt_sub are closure constants: a typed i32 argument on a kernel
    # defined inside a helper trips Taichi's _inside_class heuristic.
    @ti.kernel
    def run():
        D = ti.Vector([D_np[i] for i in ti.static(range(6))])
        s = stress_io[None]
        peeq = sub_state[0]
        f = sub_state[1]
        conv_all = 1.0
        ti.loop_config(serialize=True)
        for _k in range(nsub):
            inp = model._make_input(D, s, peeq, f, T, dt_sub)
            inp.theta = theta_v
            out = model.Stress_Update(inp)
            s = out.stress
            peeq = out.peeq
            f = out.f
            if out.converged == 0:
                conv_all = 0.0
        stress_io[None] = s
        sub_state[0] = peeq
        sub_state[1] = f
        sub_state[2] = conv_all

    run()
    return {
        "peeq": float(sub_state[0]),
        "f": float(sub_state[1]),
        "conv_all": round(float(sub_state[2])),
    }


def _imp_onestep_endstate(env, *, sigma0, peeq0, f0, D6, T=300.0):
    """One implicit step over the same total deformation ``D6`` (dt = 1)."""
    model = env["model_impl"]
    out_scalars = env["out_scalars"]
    D_np = np.asarray(D6, dtype=float)

    @ti.kernel
    def run():
        D = ti.Vector([D_np[i] for i in ti.static(range(6))])
        s0 = ti.Vector([sigma0[i] for i in ti.static(range(6))])
        inp = model._make_input(D, s0, peeq0, f0, T, 1.0)
        inp.tol_res = 1e-13
        inp.tol_inc = 1e-16
        inp.max_iter = 100
        inp.line_iter_max = 30
        out = model.Stress_Update(inp)
        out_scalars[0] = out.peeq
        out_scalars[1] = out.f
        out_scalars[2] = ti.cast(out.converged, ti.f64)

    run()
    s = out_scalars.to_numpy()
    return {"peeq": s[0], "f": s[1], "converged": round(s[2])}


def _lagged_sigbar(prm, eps_M0):
    return prm.sig_y0 + prm.H * eps_M0


def _plastic_trial(prm, *, triax, eps_M0, over=1.05):
    """A just-past-yield trial relative to the lagged flow stress sigbar(eps_M0)."""
    q_tr = over * _lagged_sigbar(prm, eps_M0)
    return triax * q_tr, q_tr


def _yielded_state(prm, *, triax, eps_M0):
    sigbar0 = _lagged_sigbar(prm, eps_M0)
    return stage(sigbar0, triax * sigbar0)


class TestRateTangentUpdate:
    def test_single_step_relaxation_closure_and_void_growth(self, rt_env):
        """p = p_tr - K dEp and q = q_tr - 3 mu dEq; porosity grows, monotone in triaxiality."""
        prm = rt_env["prm"]
        K = rt_env["K"]
        mu = rt_env["mu"]
        f0 = 0.02
        eps_M0 = 0.05

        final_f = {}
        for triax in (1.0 / 3.0, 1.0, 3.0):
            p_tr, q_tr = _plastic_trial(prm, triax=triax, eps_M0=eps_M0)
            rt = _run_rt_single(
                rt_env, p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M0, f0=f0, dt=1.0e-3, theta=1.0
            )
            assert rt["converged"] == 1, f"T={triax}: step not well-posed"
            assert abs(rt["dEq"]) > 0.0, f"T={triax}: no plastic flow"
            np.testing.assert_allclose(rt["p"], p_tr - K * rt["dEp"], rtol=1e-10, atol=1e-2)
            np.testing.assert_allclose(rt["q"], q_tr - 3.0 * mu * rt["dEq"], rtol=1e-10, atol=1e-2)
            assert rt["f"] > f0, f"T={triax}: porosity did not grow under tension"
            final_f[triax] = rt["f"]

        assert final_f[1.0 / 3.0] < final_f[1.0] < final_f[3.0], final_f

    def test_theta_limits(self, rt_env):
        """theta in {0, 0.5, 1} gives finite plastic steps; |dEq|(0) > |dEq|(1); both endpoints reach the implicit limit.

        Interior theta runs a Picard iteration onto the surface, so its step is
        not bracketed by the one-shot endpoints.
        """
        prm = rt_env["prm"]
        f0 = 0.02
        eps_M0 = 0.05
        p_tr, q_tr = _plastic_trial(prm, triax=1.0, eps_M0=eps_M0)

        steps = {
            theta: _run_rt_single(
                rt_env, p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M0, f0=f0, dt=1.0e-3, theta=theta
            )
            for theta in (0.0, 0.5, 1.0)
        }
        for theta, r in steps.items():
            assert r["converged"] == 1, f"theta={theta}: step not well-posed"
            assert np.isfinite(r["dEq"]) and abs(r["dEq"]) > 0.0, f"theta={theta}: no flow"
        assert abs(steps[0.0]["dEq"]) > abs(steps[1.0]["dEq"]) > 0.0

        sigma0 = _yielded_state(prm, triax=1.0, eps_M0=eps_M0)
        eps_total = 0.01
        D6 = np.array([eps_total, -0.5 * eps_total, -0.5 * eps_total, 0.0, 0.0, 0.0])
        imp = _imp_onestep_endstate(rt_env, sigma0=sigma0, peeq0=eps_M0, f0=f0, D6=D6)
        assert imp["converged"] == 1, "implicit reference diverged"
        assert imp["peeq"] > eps_M0, "implicit reference did not flow"

        for theta in (0.0, 1.0):
            coarse, fine = (
                _rt_substep_endstate(
                    rt_env, sigma0=sigma0, peeq0=eps_M0, f0=f0, D6=D6, n=n, theta=theta
                )
                for n in (1, 64)
            )
            assert fine["conv_all"] == 1, f"theta={theta}: a fine substep failed"
            err_coarse = abs(coarse["peeq"] - imp["peeq"]) / imp["peeq"]
            err_fine = abs(fine["peeq"] - imp["peeq"]) / imp["peeq"]
            assert err_fine < 2e-3, f"theta={theta}: rel peeq err at N=64 = {err_fine:.3e}"
            assert err_fine < 0.02 * err_coarse, (theta, err_coarse, err_fine)

    def test_dt_refinement_agreement(self, rt_env):
        """Substepped Rate_Tangent converges toward one implicit step and stops at a path floor.

        Measured max(q, f) relative errors on this ladder::

            n_sub:      2       8       32      128
            T=1/3:   5.6e-1  8.3e-2  1.3e-2  9.2e-3
            T=1  :   4.9e-1  4.4e-2  5.9e-3  7.9e-3
            T=3  :   3.7e+0  7.9e-1  9.6e-2  1.7e-2
        """
        mu = rt_env["mu"]
        q_tr_total = 3.0 * mu * 4.0e-3
        eps_M0 = 0.05
        f0 = 0.02
        n_subs = [2, 8, 32, 128]
        PATH_FLOOR = 3e-2

        for T_tri in o.GOLDEN_TRIAXIALITIES:
            ref = _implicit_one_step(
                rt_env, T_tri=T_tri, q_tr=q_tr_total, eps_M0=eps_M0, f0=f0, dt=1.0
            )
            assert ref["converged"] == 1, f"implicit reference diverged at T={T_tri}"
            assert ref["f"] > f0, f"T={T_tri}: implicit reference did not yield"

            errs = []
            for n in n_subs:
                rate = _rate_substep_path(
                    rt_env,
                    mu,
                    T_tri=T_tri,
                    q_tr_total=q_tr_total,
                    eps_M0=eps_M0,
                    f0=f0,
                    dt_total=1.0,
                    n_sub=n,
                )
                assert rate["converged"] == 1, f"T={T_tri}, n_sub={n}: rate substep diverged"
                assert np.isfinite(rate["q"]) and np.isfinite(rate["f"])
                err_q = abs(rate["q"] - ref["q"]) / max(abs(ref["q"]), 1e-30)
                err_f = abs(rate["f"] - ref["f"]) / max(abs(ref["f"]), 1e-30)
                errs.append(max(err_q, err_f))

            errs = np.asarray(errs)
            for i in range(1, len(errs) - 1):
                assert errs[i] < errs[i - 1], f"T={T_tri}: not refining at n_sub={n_subs[i]}"
            assert errs[-1] <= errs[-2] * 1.5 + 1e-12, f"T={T_tri}: {errs}"
            assert errs[0] > errs[-1] * 10.0, f"T={T_tri}: {errs}"
            assert 1e-5 < errs[-1] < PATH_FLOOR, f"T={T_tri}: {errs}"

    def test_theta_sweep_bounded(self, rt_env):
        """Substepped theta=0.5 (Picard) and theta=1 paths stay within 5e-2 of each other."""
        mu = rt_env["mu"]
        eps_M0 = 0.05
        f0 = 0.02
        q_tr_total = 3.0 * mu * 4.0e-3
        THETA_BOUND = 5e-2

        for T_tri in o.GOLDEN_TRIAXIALITIES:
            res = {}
            for theta in (0.5, 1.0):
                rt_env["model_rate"].reset_rate_tangent_status()
                res[theta] = _rate_substep_path(
                    rt_env,
                    mu,
                    T_tri=T_tri,
                    q_tr_total=q_tr_total,
                    eps_M0=eps_M0,
                    f0=f0,
                    dt_total=1.0,
                    n_sub=32,
                    theta=theta,
                )
                r = res[theta]
                assert r["converged"] == 1, f"T={T_tri}, theta={theta} diverged"
                assert np.isfinite(r["q"]) and np.isfinite(r["f"])
                assert r["f"] > f0, f"T={T_tri}, theta={theta}: void did not grow"
                assert abs(r["theta"] - theta) < 1e-12
                if theta == 0.5:
                    assert rt_env["model_rate"].rate_tangent_nonconv_flag[None] == 0

            r05, r10 = res[0.5], res[1.0]
            gap_q = abs(r05["q"] - r10["q"]) / max(abs(r10["q"]), 1e-30)
            gap_f = abs(r05["f"] - r10["f"]) / max(abs(r10["f"]), 1e-30)
            assert max(gap_q, gap_f) < THETA_BOUND, (T_tri, gap_q, gap_f)

    def test_explicit_driver_to_failure(self, rt_env):
        """Time-stepped at T=3, the rate path runs stably until the coalescence flag (f* >= 0.9/q1) trips."""
        prm = rt_env["prm"]
        mu = rt_env["mu"]
        model = rt_env["model_rate"]
        model.reset_failed_flag()

        T_tri = 3.0
        deqps = 1.0e-3  # a larger increment over-relaxes p and grows f more slowly
        dt = 1.0e-3
        max_steps = 150

        eps_M = 0.0
        f = 0.20  # above fc = 0.15, so coalescence is reached in ~60 steps
        q_cur = 0.0
        f_hist = [f]
        failed = False
        ff = prm.ff

        for _k in range(max_steps):
            q_tr = q_cur + 3.0 * mu * deqps
            p_tr = T_tri * q_tr
            sigbar0 = prm.sig_y0 + prm.H * eps_M
            fst0 = o.fstar(f, prm.fc, prm.ff, prm.q1)
            if o.Phi(q_tr, p_tr, sigbar0, fst0, prm.q1, prm.q2) <= 0.0:
                q_cur = q_tr
                continue

            r = None
            p_prev = g_prev = None
            for _outer in range(40):
                r = _run_step(rt_env, "model_rate", p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M, f0=f, dt=dt)
                if r["converged"] != 1:
                    break
                g = r["p"] - T_tri * r["q"]
                if abs(g) <= 1e-9 * max(1.0, abs(r["q"])):
                    break
                if p_prev is None or g_prev == g:
                    p_next = p_tr - g
                else:
                    slope = (g - g_prev) / (p_tr - p_prev)
                    p_next = p_tr - g / slope
                p_prev, g_prev = p_tr, g
                p_tr = p_next

            assert r["converged"] == 1, f"step {_k}: rate step did not converge"
            for key in ("p", "q", "f", "eps_M", "dEp", "dEq"):
                assert np.isfinite(r[key]), f"step {_k}: non-finite {key}={r[key]}"
            assert 0.0 <= r["f"] <= ff + 1e-12, f"step {_k}: f={r['f']} out of [0,ff]"
            assert r["f"] >= f - 1e-12, f"step {_k}: void fraction decreased"

            q_cur = r["q"]
            eps_M = r["eps_M"]
            f = r["f"]
            f_hist.append(f)
            if model.simulation_failed_flag[None] == 1:
                failed = True
                break

        f_hist = np.asarray(f_hist)
        assert failed, f"no failure flag within {max_steps} steps (f={f:.4f})"
        assert f_hist[-1] > f_hist[0] + 1e-2, "void fraction barely moved"
        fst_final = o.fstar(f_hist[-1], prm.fc, prm.ff, prm.q1)
        assert prm.fc < fst_final <= 1.0 / prm.q1 + 1e-12

    def test_law_agnostic_voce_vs_johnsoncook(self, rt_env):
        """Voce and Johnson-Cook matrices both integrate to void growth, along different trajectories."""
        mu = rt_env["mu"]
        deqps = 1.0e-3
        T_tri = 1.0

        def _drive(model_key):
            eps_M = 0.0
            f = 0.02
            q_cur = 0.0
            qs, fs = [], []
            for _k in range(40):
                q_tr = q_cur + 3.0 * mu * deqps
                p_tr = T_tri * q_tr
                r = None
                p_prev = g_prev = None
                for _outer in range(40):
                    r = _run_step(
                        rt_env, model_key, p_tr=p_tr, q_tr=q_tr, eps_M0=eps_M, f0=f, dt=1.0e-3
                    )
                    if r["converged"] != 1:
                        break
                    g = r["p"] - T_tri * r["q"]
                    if abs(g) <= 1e-9 * max(1.0, abs(r["q"])):
                        break
                    if p_prev is None or g_prev == g:
                        p_next = p_tr - g
                    else:
                        slope = (g - g_prev) / (p_tr - p_prev)
                        p_next = p_tr - g / slope
                    p_prev, g_prev = p_tr, g
                    p_tr = p_next
                assert r["converged"] == 1, f"step {_k}: diverged"
                for key in ("p", "q", "f", "eps_M"):
                    assert np.isfinite(r[key]), f"step {_k}: non-finite {key}"
                q_cur = r["q"]
                eps_M = r["eps_M"]
                f = r["f"]
                qs.append(r["q"])
                fs.append(f)
            return np.asarray(qs), np.asarray(fs)

        q_voce, f_voce = _drive("model_rate_voce")
        q_jc, f_jc = _drive("model_rate_jc")

        assert f_voce[-1] > 0.02 and f_jc[-1] > 0.02, "void did not grow under tension"
        n = min(q_voce.size, q_jc.size)
        rel = np.linalg.norm(q_voce[:n] - q_jc[:n]) / max(np.linalg.norm(q_jc[:n]), 1e-30)
        assert rel > 1e-3, "Voce and Johnson-Cook trajectories coincide"


# ===========================================================================
# Consistent tangent ``get_Cep_rate_tangent``.
# ===========================================================================
_THETA_HALF = 0.5


@pytest.fixture(scope="module")
def rt_cep_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit.GTN.nucleation_models import NucleationBundle
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    prm = o.GTNParams()
    E, nu = oracle_elastic_constants(prm)
    elastic = ElasticIsotropic({"E": E, "nu": nu, "rho": 7800.0}, ti_type=ti.f64)
    stress_model = StressModelStub(elastic, LinearHardening(prm.sig_y0, prm.H))
    hooks = _oracle_hooks(prm)

    model = _gtn_model(prm, stress_model, "Rate_Tangent", hooks)
    # Stress-only nucleation centred at sigbar0 + p_tr ~ 615 MPa (triax 1,
    # eps_M0 0.05) with a 50 MPa std, so B is O(fN/sN) at the test point.
    nucleation_stress = NucleationBundle.stress_only(prm.fN, 50.0e6, 615.0e6, ti_type=ti.f64)
    model_stress_nuc = _gtn_model(
        prm, stress_model, "Rate_Tangent", hooks, nucleation=nucleation_stress
    )

    stress_in = ti.Vector.field(6, ti.f64, shape=())
    deps_in = ti.Vector.field(6, ti.f64, shape=())
    scal_in = ti.field(ti.f64, shape=(4,))  # peeq0, f0, T, dt
    cep_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    sigma_out = ti.Vector.field(6, ti.f64, shape=())
    elastic_C_out = ti.Matrix.field(6, 6, ti.f64, shape=())

    def _cep_kernels(m, theta):
        """Default and exact (``symmetrize=False``) tangents at ``theta``."""

        @ti.kernel
        def k_sym():
            D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            cep_out[None] = m.get_Cep_rate_tangent(
                D, stress_in[None], scal_in[0], scal_in[1], scal_in[2], scal_in[3], theta=theta
            )

        @ti.kernel
        def k_exact():
            D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            cep_out[None] = m.get_Cep_rate_tangent(
                D,
                stress_in[None],
                scal_in[0],
                scal_in[1],
                scal_in[2],
                scal_in[3],
                symmetrize=False,
                theta=theta,
            )

        return k_sym, k_exact

    def _isnuc_kernel(isnuc):
        # Loading step D = deps / dt from the staged start stress.
        @ti.kernel
        def k():
            D = deps_in[None] / scal_in[3]
            cep_out[None] = model_stress_nuc.get_Cep_rate_tangent(
                D, stress_in[None], scal_in[0], scal_in[1], scal_in[2], scal_in[3], isnuc=isnuc
            )

        return k

    @ti.kernel
    def k_sigma():
        C = model.StressModel.elastic.get_Lmat(model.is_eng)
        trial = stress_in[None] + C @ deps_in[None]
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        inp = model._make_input(D, trial, scal_in[0], scal_in[1], scal_in[2], scal_in[3])
        sigma_out[None] = model.Stress_Update(inp).stress

    @ti.kernel
    def k_sigma_half():
        C = model.StressModel.elastic.get_Lmat(model.is_eng)
        trial = stress_in[None] + C @ deps_in[None]
        D = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        inp = model._make_input(D, trial, scal_in[0], scal_in[1], scal_in[2], scal_in[3])
        inp.theta = ti.cast(_THETA_HALF, model.float_ti)
        # The tangent linearizes the single forward-gradient step, so the Picard
        # iteration run for 0 < theta < 1 is bypassed.
        inp.max_iter = 0
        sigma_out[None] = model.Stress_Update(inp).stress

    @ti.kernel
    def k_elastic_C():
        elastic_C_out[None] = model.StressModel.elastic.get_Lmat(model.is_eng)

    k_cep, k_cep_exact = _cep_kernels(model, 1.0)
    k_cep_half, k_cep_half_exact = _cep_kernels(model, _THETA_HALF)
    kernels = {
        "cep": k_cep,
        "cep_exact": k_cep_exact,
        "cep_half": k_cep_half,
        "cep_half_exact": k_cep_half_exact,
        "cep_isnuc1": _isnuc_kernel(1),
        "cep_isnuc0": _isnuc_kernel(0),
        "sigma": k_sigma,
        "sigma_half": k_sigma_half,
    }
    k_elastic_C()

    yield {
        "prm": prm,
        "stress_in": stress_in,
        "deps_in": deps_in,
        "scal_in": scal_in,
        "cep_out": cep_out,
        "sigma_out": sigma_out,
        "kernels": kernels,
        "elastic_C": elastic_C_out[None].to_numpy().astype(np.float64),
    }
    gc.collect()
    ti.reset()


def _plastic_trial_stress(prm, *, triax, eps_M0, over=1.05):
    p_tr, q_tr = _plastic_trial(prm, triax=triax, eps_M0=eps_M0, over=over)
    return stage(q_tr, p_tr)


def _stage_cep(env, sigma_n, peeq0, f0, T=300.0, dt=1.0e-3, deps=None):
    env["stress_in"][None] = ti.Vector(sigma_n.tolist())
    if deps is not None:
        env["deps_in"][None] = ti.Vector(deps.tolist())
    env["scal_in"][0] = peeq0
    env["scal_in"][1] = f0
    env["scal_in"][2] = T
    env["scal_in"][3] = dt


def _cep(env, key, sigma_n, peeq0, f0):
    _stage_cep(env, sigma_n, peeq0, f0)
    env["kernels"][key]()
    return env["cep_out"][None].to_numpy().astype(np.float64)


def _fd_tangent(env, sigma_n, peeq0, f0, key="sigma", h=1.0e-7):
    """Central-difference d(sigma)/d(eps_trial) of one forward-gradient step.

    dlambda = Phi_tr/H is strongly nonlinear in the trial invariants, so h must
    be small (1e-7) to stay in the quadratic-error regime.
    """
    FD = np.zeros((6, 6), dtype=np.float64)
    for j in range(6):
        ep = np.zeros(6)
        ep[j] = h
        cols = []
        for sign in (1.0, -1.0):
            _stage_cep(env, sigma_n, peeq0, f0, deps=sign * ep)
            env["kernels"][key]()
            cols.append(env["sigma_out"][None].to_numpy().astype(np.float64))
        FD[:, j] = (cols[0] - cols[1]) / (2.0 * h)
    return FD


def _rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30)


class TestRateConsistentTangent:
    def test_cep_matches_executed_step(self, rt_cep_env):
        """At theta=1 the exact tangent equals the full FD and the default one equals sym(FD)."""
        prm = rt_cep_env["prm"]
        C = rt_cep_env["elastic_C"]
        eps_M0 = 0.05
        f0 = 0.02
        any_asym = 0.0
        for T in (1.0 / 3.0, 1.0, 3.0):
            sigma_n = _plastic_trial_stress(prm, triax=T, eps_M0=eps_M0)
            Cep = _cep(rt_cep_env, "cep", sigma_n, eps_M0, f0)
            Cep_exact = _cep(rt_cep_env, "cep_exact", sigma_n, eps_M0, f0)
            FD = _fd_tangent(rt_cep_env, sigma_n, eps_M0, f0)

            assert _rel(Cep_exact, FD) < 1e-6, f"T={T}: exact Cep vs full FD"
            assert _rel(Cep, sym_metric(FD)) < 1e-6, f"T={T}: Cep vs sym(FD)"
            assert np.linalg.norm(Cep - C) / np.linalg.norm(C) > 1e-3, f"T={T}: elastic tangent"
            GKe = G @ Cep_exact
            any_asym = max(any_asym, np.linalg.norm(GKe - GKe.T) / max(np.linalg.norm(GKe), 1e-30))
        # Non-associated flow: the exact tangent is unsymmetric somewhere.
        assert any_asym > 1e-6, f"exact rate tangent symmetric on the whole sweep ({any_asym:.3e})"

    def test_cep_theta_half(self, rt_cep_env):
        """theta reaches the tangent: the theta=0.5 tangent matches the theta=0.5 step and differs from theta=1."""
        prm = rt_cep_env["prm"]
        eps_M0 = 0.05
        f0 = 0.02
        sigma_n = _plastic_trial_stress(prm, triax=1.0, eps_M0=eps_M0)

        Cep_half = _cep(rt_cep_env, "cep_half", sigma_n, eps_M0, f0)
        Cep_half_exact = _cep(rt_cep_env, "cep_half_exact", sigma_n, eps_M0, f0)
        FD_half = _fd_tangent(rt_cep_env, sigma_n, eps_M0, f0, key="sigma_half")

        assert _rel(Cep_half_exact, FD_half) < 1e-6
        assert _rel(Cep_half, sym_metric(FD_half)) < 1e-6
        Cep_one = _cep(rt_cep_env, "cep", sigma_n, eps_M0, f0)
        assert _rel(Cep_half, Cep_one) > 1e-6, "theta is inert in the tangent"

    def test_cep_isnuc_threading(self, rt_cep_env):
        """With stress nucleation active, isnuc=0 and isnuc=1 give different tangents.

        The plastic trial is reached by a loading step from 0.6 of it, so the driver
        sigma_bar + p rises above its start-of-step value and the increment is not cut.
        """
        prm = rt_cep_env["prm"]
        trial = _plastic_trial_stress(prm, triax=1.0, eps_M0=0.05)
        start = 0.6 * trial
        deps = np.linalg.solve(rt_cep_env["elastic_C"], trial - start)

        def cep(key):
            _stage_cep(rt_cep_env, start, 0.05, 0.02, deps=deps)
            rt_cep_env["kernels"][key]()
            return rt_cep_env["cep_out"][None].to_numpy().astype(np.float64)

        Cep1 = cep("cep_isnuc1")
        Cep0 = cep("cep_isnuc0")
        assert _rel(Cep0, Cep1) > 1e-8, "isnuc is inert in get_Cep_rate_tangent"

    def test_metric_symmetry(self, rt_cep_env):
        """G.Cep is symmetric at plastic states; an elastic step returns C verbatim."""
        prm = rt_cep_env["prm"]
        for T in (1.0 / 3.0, 1.0, 3.0):
            sigma_n = _plastic_trial_stress(prm, triax=T, eps_M0=0.05)
            GK = G @ _cep(rt_cep_env, "cep", sigma_n, 0.05, 0.02)
            assert np.linalg.norm(GK - GK.T) / max(np.linalg.norm(GK), 1e-30) < 1e-12, T

        sigma_el = np.array([1.0e5, 0.0, 0.0, 0.0, 0.0, 0.0])
        Cep_el = _cep(rt_cep_env, "cep", sigma_el, 0.0, 0.01)
        np.testing.assert_allclose(Cep_el, rt_cep_env["elastic_C"], rtol=1e-12, atol=1e-6)
