"""GTN ``Rate_Tangent`` stress update: the Picard and σ̄-Newton consistency correctors,
the non-convergence contract, and Taylor–Quinney self-heating (also on ``Implicit``)."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_oracle import gtn_oracle as o
from _helpers.gtn_uni_material_point import (
    LinearHardening,
    build_gtn_uni,
    oracle_elastic,
    trial_stress,
)

_PRM = o.GTNParams()
_CHI, _CP, _RHO = 0.9, 450.0, 7800.0  # Taylor–Quinney fraction, cₚ [J/(kg·K)], ρ [kg/m³]
_T0 = 300.0
_OUT = [
    "dEp",
    "dEq",
    "p",
    "q",
    "f",
    "eps_M",
    "converged",
    "edot",
    "theta",
    "Phi",
    "El_Temp",
    "dissipated",
    "stored",
    "sigbar",
]


def _sigbar(eps_M):
    return _PRM.sig_y0 + _PRM.H * eps_M


@pytest.fixture(scope="module")
def env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    from ticonstit.GTN.nucleation_models import NucleationBundle
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    elastic = oracle_elastic(_PRM, rho=_RHO)
    nucleation = NucleationBundle.strain_only(_PRM.fN, _PRM.sN, _PRM.eN, ti_type=ti.f64)
    thermal = ThermalIsotropic({"QT_factor": _CHI, "specific_heat": _CP}, ti_type=ti.f64)
    hooks = {"q1": _PRM.q1, "q2": _PRM.q2, "fc": _PRM.fc, "ff": _PRM.ff}

    def make(
        corrector="picard",
        rate_coeff=0.0,
        do_rate=0,
        flag="Rate_Tangent",
        thermal=None,
        nucleation=nucleation,
    ):
        law = LinearHardening(_PRM.sig_y0, _PRM.H, rate_coeff)
        return build_gtn_uni(
            elastic,
            law,
            nucleation,
            flag=flag,
            thermal=thermal,
            do_rate=do_rate,
            rate_tangent_corrector=corrector,
            **hooks,
        )

    tiny_cap = make("newton_sbar")
    tiny_cap._sbar_step_cap = 0.01  # compile-time constant: set before the first launch
    models = {
        "picard": make(),
        "newton_sbar": make("newton_sbar"),
        # rate coupling R·a/Δt ≈ 1.25e8 at Δt=1e-3 stays well below H, so the
        # approximate σ̄-Newton Jacobian (which omits it) still converges
        "newton_sbar_dr1": make("newton_sbar", rate_coeff=5.0e-4, do_rate=1),
        "newton_sbar_tinycap": tiny_cap,
        "heat": make(thermal=thermal),
        "heat_implicit": make(flag="Implicit", thermal=thermal),
        # No nucleation: under pure shear (p = 0) the porosity stays fixed.
        "heat_fixed_f": make(
            flag="Implicit",
            thermal=thermal,
            nucleation=NucleationBundle.strain_only(0.0, _PRM.sN, _PRM.eN, ti_type=ti.f64),
        ),
    }

    def build_kernel(model):
        stress = ti.Vector.field(6, ti.f64, shape=())
        scal = ti.field(ti.f64, shape=(7,))  # peeq, f, T, dt, theta, tol_res, max_iter
        out = ti.field(ti.f64, shape=(len(_OUT),))

        @ti.kernel
        def run():
            zero = ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            inp = model._make_input(zero, stress[None], scal[0], scal[1], scal[2], scal[3])
            inp.theta = scal[4]
            inp.tol_res = scal[5]
            inp.max_iter = ti.cast(scal[6], ti.i32)
            res = model.Stress_Update(inp)
            # committed Φ on the converged basis: σ̄ = R·rate·thermal at the updated state
            R, rate, therm, _a, _b, _c = model.StressModel.eval_components(
                res.peeq, res.edot, scal[2], 1.0
            )
            phi = model.porous_potential.Phi(res.VM, res.p, R * rate * therm, res.f)
            vals = ti.Vector(
                [
                    res.dEp,
                    res.dEq,
                    res.p,
                    res.VM,
                    res.f,
                    res.peeq,
                    ti.cast(res.converged, ti.f64),
                    res.edot,
                    res.theta,
                    phi,
                    res.El_Temp,
                    res.dissipated,
                    res.stored,
                    res.sigbar,
                ]
            )
            for i in ti.static(range(len(_OUT))):
                out[i] = vals[i]

        def step(*, p_tr, q_tr, eps_M0, f0, dt=1.0e-3, theta=1.0, tol_res=1e-6, max_iter=30, T=_T0):
            stress[None] = ti.Vector(trial_stress(p_tr, q_tr).tolist())
            for i, v in enumerate((eps_M0, f0, T, dt, theta, tol_res, float(max_iter))):
                scal[i] = v
            model.reset_rate_tangent_status()
            run()
            r = dict(zip(_OUT, out.to_numpy(), strict=True))
            r["converged"] = round(r["converged"])
            r["nonconv"] = int(model.rate_tangent_nonconv_flag[None])
            return r

        return step

    yield {"models": models, "make": make, **{k: build_kernel(m) for k, m in models.items()}}
    gc.collect()
    ti.reset()


# ------------------------------------------------------------------ Picard


def test_picard_substepping_satisfies_flow_potential_where_one_explicit_step_does_not(env):
    tol, eps_M0, f0, deqps_total = 1e-6, 0.05, 0.02, 4.0e-3
    n_sub_by_T = {1.0 / 3.0: 8, 1.0: 8, 3.0: 32}  # high triaxiality is stiffer
    for T_tri in o.GOLDEN_TRIAXIALITIES:
        n_sub = n_sub_by_T[T_tri]
        eps_M, f, q_cur = eps_M0, f0, 0.0
        for _ in range(n_sub):
            q_tr = q_cur + 3.0 * _PRM.mu * deqps_total / n_sub
            r = env["picard"](
                p_tr=T_tri * q_tr, q_tr=q_tr, eps_M0=eps_M, f0=f, dt=1.0 / n_sub, theta=0.5
            )
            assert r["converged"] == 1 and r["nonconv"] == 0, f"T={T_tri}"
            q_cur, eps_M, f = r["q"], r["eps_M"], r["f"]
        assert np.isfinite(r["Phi"]) and abs(r["Phi"]) <= tol, f"T={T_tri}: |Phi|={r['Phi']:.3e}"
        assert r["f"] > f0

        q_tr = 1.02 * _sigbar(eps_M0)
        expl = env["picard"](p_tr=T_tri * q_tr, q_tr=q_tr, eps_M0=eps_M0, f0=f0, theta=0.0)
        assert expl["converged"] == 1 and expl["nonconv"] == 0
        assert abs(expl["Phi"]) > tol, f"T={T_tri}: explicit step already on the surface"


def test_picard_nonconvergence_sets_numerical_flag_and_raises(env):
    model = env["models"]["picard"]
    q_tr = 1.05 * _sigbar(0.05)
    model.reset_failed_flag()
    r = env["picard"](p_tr=3.0 * q_tr, q_tr=q_tr, eps_M0=0.05, f0=0.02, theta=0.5, max_iter=1)
    assert r["nonconv"] == 1
    assert float(model.rate_tangent_worst_phi[None]) > 1e-6
    assert int(model.rate_tangent_nonconv_iters[None]) == 1
    np.testing.assert_allclose(float(model.rate_tangent_nonconv_theta[None]), 0.5, atol=1e-12)
    assert model.simulation_failed_flag[None] == 0  # distinct from physical coalescence
    assert np.isfinite(r["q"]) and np.isfinite(r["f"])

    with pytest.raises(RuntimeError) as excinfo:
        model.raise_on_rate_tangent_nonconvergence()
    msg = str(excinfo.value).lower()
    for word in ("theta", "phi", "tol", "max_iter", "implicit"):
        assert word in msg, f"message missing {word!r}: {msg}"
    model.reset_rate_tangent_status()
    model.raise_on_rate_tangent_nonconvergence()


def test_corrector_nonconvergence_reports_converged_zero(env):
    """A corrector stopped above tol_res returns ``converged = 0`` so a caller can reject the
    step; the coalescence flag stays clear (converged correctors report 1: see the Picard and
    newton_sbar tests above)."""
    model = env["models"]["picard"]
    q_tr = 1.05 * _sigbar(0.05)
    model.reset_failed_flag()
    r = env["picard"](p_tr=3.0 * q_tr, q_tr=q_tr, eps_M0=0.05, f0=0.02, theta=0.5, max_iter=1)
    assert r["nonconv"] == 1
    assert r["converged"] == 0
    assert model.simulation_failed_flag[None] == 0


def test_rate_tangent_theta_validation_rejects_one_and_out_of_range(env):
    model = env["models"]["picard"]
    with pytest.raises(ValueError) as excinfo:
        model.validate_rate_tangent_theta(1.0)
    msg = str(excinfo.value).lower()
    assert "theta=1" in msg.replace(" ", "") and "implicit" in msg and "aravas" in msg
    for bad in (1.5, -0.1):
        with pytest.raises(ValueError):
            model.validate_rate_tangent_theta(bad)
    for good in (0.0, 0.5, 0.999):
        assert model.validate_rate_tangent_theta(good) is None


def test_theta_zero_takes_one_explicit_solve_independent_of_iteration_budget(env):
    q_tr = 1.05 * _sigbar(0.05)
    kw = {"p_tr": q_tr, "q_tr": q_tr, "eps_M0": 0.05, "f0": 0.02}
    r_a = env["picard"](theta=0.0, max_iter=30, **kw)
    r_b = env["picard"](theta=0.0, max_iter=1, **kw)
    assert r_a["converged"] == 1 and r_a["nonconv"] == 0 and r_b["nonconv"] == 0
    for key in ("dEp", "dEq", "p", "q", "f", "eps_M"):
        assert r_a[key] == r_b[key], key
    assert r_a["theta"] == 0.0
    r_half = env["picard"](theta=0.5, max_iter=30, **kw)
    assert r_half["converged"] == 1
    assert abs(r_a["dEq"] - r_half["dEq"]) > 1e-12


# --------------------------------------------------------------- σ̄-Newton


def test_newton_sbar_closes_consistency_in_one_step_at_any_triaxiality_and_theta(env):
    tol, eps_M0, f0 = 1e-6, 0.05, 0.02
    sb0 = _sigbar(eps_M0)
    for T_tri in (1.0, 2.0, 3.0):
        q_tr = 1.5 * sb0
        r = env["newton_sbar"](p_tr=T_tri * q_tr, q_tr=q_tr, eps_M0=eps_M0, f0=f0, theta=0.5)
        assert r["nonconv"] == 0 and abs(r["Phi"]) <= tol, f"T={T_tri}: |Phi|={r['Phi']:.3e}"
        assert r["eps_M"] > eps_M0 and r["f"] >= f0
        assert np.isfinite(r["q"]) and np.isfinite(r["p"])
    q_tr = 1.3 * sb0
    for theta in (0.0, 0.5, 1.0):
        r = env["newton_sbar"](p_tr=2.0 * q_tr, q_tr=q_tr, eps_M0=eps_M0, f0=f0, theta=theta)
        assert r["nonconv"] == 0 and abs(r["Phi"]) <= tol, f"theta={theta}"


def test_newton_sbar_converges_a_step_the_picard_cannot(env):
    q_tr = 1.5 * _sigbar(0.05)
    kw = {"p_tr": 2.0 * q_tr, "q_tr": q_tr, "eps_M0": 0.05, "f0": 0.02, "theta": 0.5}
    rp = env["picard"](**kw)
    rs = env["newton_sbar"](**kw)
    assert rp["nonconv"] == 1 or abs(rp["Phi"]) > 1e-6
    assert rs["nonconv"] == 0 and abs(rs["Phi"]) <= 1e-6


def test_newton_sbar_freezes_the_relaxed_stress_and_hardens_sigbar(env):
    sb0 = _sigbar(0.05)
    q_tr = 1.2 * sb0
    kw = {"p_tr": q_tr, "q_tr": q_tr, "eps_M0": 0.05, "f0": 0.02, "theta": 0.5}
    rs = env["newton_sbar"](**kw)
    rp = env["picard"](**kw)
    np.testing.assert_allclose(rs["q"], q_tr - 3.0 * _PRM.mu * rs["dEq"], rtol=1e-9, atol=1e-6)
    assert _sigbar(rs["eps_M"]) > sb0 and abs(rs["Phi"]) <= 1e-6
    assert rp["nonconv"] == 0 and abs(rp["Phi"]) <= 1e-6
    assert abs(rs["eps_M"] - rp["eps_M"]) > 1e-4  # σ̄-adjust and q-relax land differently


def test_newton_sbar_converges_with_rate_dependent_hardening(env):
    q_tr = 1.2 * _sigbar(0.05)
    for T_tri in (1.0, 2.0):
        r = env["newton_sbar_dr1"](p_tr=T_tri * q_tr, q_tr=q_tr, eps_M0=0.05, f0=0.02, theta=0.5)
        assert r["nonconv"] == 0 and abs(r["Phi"]) <= 1e-6, f"T={T_tri}"
        assert r["eps_M"] > 0.05 and np.isfinite(r["q"]) and r["edot"] > 0.0


def test_newton_sbar_step_cap_changes_the_path_not_the_root(env):
    q_tr = 1.5 * _sigbar(0.05)
    kw = {"p_tr": 2.0 * q_tr, "q_tr": q_tr, "eps_M0": 0.05, "f0": 0.02, "theta": 0.5}
    r_def = env["newton_sbar"](**kw)
    r_tiny = env["newton_sbar_tinycap"](max_iter=200, **kw)
    assert r_def["nonconv"] == 0 and abs(r_def["Phi"]) <= 1e-6
    assert r_tiny["nonconv"] == 0 and abs(r_tiny["Phi"]) <= 1e-6
    np.testing.assert_allclose(r_tiny["eps_M"], r_def["eps_M"], rtol=1e-7, atol=0)
    np.testing.assert_allclose(r_tiny["q"], r_def["q"], rtol=1e-7, atol=1e-3)


def test_unknown_corrector_is_rejected(env):
    with pytest.raises(ValueError) as excinfo:
        env["make"]("bogus")
    msg = str(excinfo.value).lower()
    assert "picard" in msg and "newton_sbar" in msg


# --------------------------------------------------------------- heating


def _plastic_trial(eps_M0):
    q_tr = 1.3 * _sigbar(eps_M0)
    return {"p_tr": 2.0 * q_tr, "q_tr": q_tr}


@pytest.mark.parametrize("which", ["heat", "heat_implicit"])
def test_plastic_step_heats_by_taylor_quinney_plastic_work(env, which):
    r = env[which](eps_M0=0.05, f0=0.02, **_plastic_trial(0.05))
    assert r["converged"] == 1
    wp = r["p"] * r["dEp"] + r["q"] * r["dEq"]  # σ:Δεᵖ = (1 - f0) σ̄ Δε_M
    assert wp > 0.0
    # The porous point's heat capacity is (1 - f0) ρ cₚ: the rise is the matrix work over ρ cₚ.
    np.testing.assert_allclose(
        r["El_Temp"] - _T0, _CHI * wp / ((1.0 - 0.02) * _RHO * _CP), rtol=1e-12
    )
    assert r["dissipated"] == 0.0 and r["stored"] == 0.0  # EOS-path outputs only


@pytest.mark.parametrize("which", ["heat", "heat_implicit"])
def test_sigbar_is_matrix_flow_stress_and_elastic_step_does_not_heat(env, which):
    r = env[which](eps_M0=0.05, f0=0.02, **_plastic_trial(0.05))
    assert r["converged"] == 1 and r["eps_M"] > 0.05
    np.testing.assert_allclose(r["sigbar"], _sigbar(r["eps_M"]), rtol=1e-12)

    re = env[which](p_tr=0.0, q_tr=0.5 * _sigbar(0.05), eps_M0=0.05, f0=0.02)
    assert re["converged"] == 1 and re["dEp"] == 0.0 and re["dEq"] == 0.0
    np.testing.assert_allclose(re["sigbar"], _sigbar(0.05), rtol=1e-12)
    assert re["El_Temp"] == _T0


def test_adiabatic_temperature_history_at_fixed_porosity_is_the_matrix_work(env):
    # Pure shear (p = 0): no void growth and no nucleation, so f = f0 throughout. Each step
    # heats by chi Wp / ((1 - f0) rho c_p) = chi sigma_bar* d eps_M / (rho c_p), the matrix
    # work at a flow stress sigma_bar* between the step's end values of the linear
    # sigma_bar = sig_y0 + H eps_M, so the history brackets the closed-form integral.
    f0, eps, temperature = 0.05, 0.02, _T0
    history = [eps]
    scale = _CHI / (_RHO * _CP)
    for _ in range(5):
        r = env["heat_fixed_f"](p_tr=0.0, q_tr=1.2 * _sigbar(eps), eps_M0=eps, f0=f0, T=temperature)
        assert r["converged"] == 1 and r["f"] == pytest.approx(f0, abs=1e-15)
        d_eps = r["eps_M"] - eps
        assert d_eps > 0.0
        rise = r["El_Temp"] - temperature
        wp = r["p"] * r["dEp"] + r["q"] * r["dEq"]
        np.testing.assert_allclose(rise, scale * wp / (1.0 - f0), rtol=1e-12)
        assert scale * _sigbar(eps) * d_eps <= rise * (1 + 1e-12)
        assert rise <= scale * _sigbar(r["eps_M"]) * d_eps * (1 + 1e-12)
        eps, temperature = r["eps_M"], r["El_Temp"]
        history.append(eps)
    e = np.asarray(history)
    total = temperature - _T0
    integral = scale * (_PRM.sig_y0 * (e[-1] - e[0]) + 0.5 * _PRM.H * (e[-1] ** 2 - e[0] ** 2))
    assert abs(total - integral) <= 0.5 * scale * _PRM.H * np.sum(np.diff(e) ** 2) * (1 + 1e-9)
    # The macroscopic-work form (no 1/(1 - f)) under-heats by the factor 1 - f0.
    left = scale * np.sum((_PRM.sig_y0 + _PRM.H * e[:-1]) * np.diff(e))
    assert total * (1.0 - f0) < left


def test_no_thermal_model_disables_heating(env):
    r = env["picard"](eps_M0=0.05, f0=0.02, **_plastic_trial(0.05))
    assert r["converged"] == 1 and r["eps_M"] > 0.05
    assert r["El_Temp"] == _T0
