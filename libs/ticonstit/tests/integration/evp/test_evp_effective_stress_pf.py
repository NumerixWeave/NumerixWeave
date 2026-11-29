"""Effective-stress plasticity of the PF-degraded EVP_Uni return (Zhang 2023 Eqs. 24/28/32).

The return maps the effective stress against the undegraded yield and degrades the result once:
in steady flow at fixed damage the physical von Mises stress is ``ws sigma_y`` (not
``ws^2 sigma_y``), the plastic strain is damage-independent, ``stress_eff`` carries the state, and
the algorithmic tangent is the finite-difference derivative of the physical stress.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_OUT = ti.types.vector(15, ti.f64)
_M66 = ti.types.matrix(6, 6, ti.f64)

_SIGMA_Y = 400e6
_MATERIAL = {
    "id": 0,
    "type": "PowerLawSimp",
    "Elastic": {"E": 200e9, "nu": 0.3, "rho": 7800.0},
    "Plastic": {"sigma0": _SIGMA_Y, "K": 0.0, "n": 1.0},
    "Thermal": {"specific_heat": 477.0, "QT_factor": 0.0},
}
_PF_CZM = {
    "Gc": 2.7e3,
    "ell": 5.0e-4,
    "kappa": 1e-8,
    "xi": 2.0,
    "m": 2.5,
    "a1": 2.0,
    "a2": 0.1748,
    "a3": 0.0,
    "eta_d": 0.0,
    "c_alpha": np.pi,
    "dev_degradation_beta": 1.0,
}
_STEEL_EOS = {"rho0": 7800.0, "C0": 4570.0, "S1": 1.49, "Gamma0": 1.67, "a": 0.0}
_D_S = 0.3
# Strain increment per step (dt = 1): pure shear with a small dilatation.
_SHEAR_STEP = [1e-4, 1e-4, 1e-4, 8e-4, 0.0, 0.0]
_ZERO6 = [0.0] * 6


@pytest.fixture(scope="module")
def env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import EVP_Uni
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.PFF.decomposition_adapter import ASB
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    def make(with_eos):
        asb = UniPF_Frac(
            dict(_PF_CZM),
            ASB(StrainEnergyDecomposition(ti_type=ti.f64)),
            drive_mode="dev",
            ti_type=ti.f64,
        )
        eos = EOS_functions(dict(_STEEL_EOS), "Gruneisen", float_ti=ti.f64) if with_eos else None
        sm = SM_factory.StressModel(
            _MATERIAL,
            ElasticIsotropic,
            ThermalIsotropic,
            PowerLawSimp,
            PF_model=[asb],
            EOS=eos,
            ti_type=ti.f64,
        )
        return EVP_Uni.constitutive_model(sm, is_eng=2, ti_type=ti.f64, do_rate=0)

    models = {"plain": make(False), "eos": make(True)}
    yield models
    del models
    gc.collect()
    ti.reset()


_KERNELS: dict = {}


def _step(model, D, stress_eff, peeq, d_s):
    """One ``Stress_Update`` (dt = 1) -> ``(stress[6], stress_eff[6], peeq, VM, flow_eff)``."""
    key = ("step", id(model))
    if key not in _KERNELS:

        @ti.kernel
        def run(D: _V6, s_eff: _V6, peeq: ti.f64, d_s: ti.f64) -> _OUT:
            inp = model._make_input_eos(D, s_eff, peeq, 293.0, 1.0, d_s, 0.0, 1.0, 0.0, 0.0)
            inp.do_rate = 0
            out = model.Stress_Update(inp)
            r = ti.Vector.zero(ti.f64, 15)
            for i in ti.static(range(6)):
                r[i] = out.stress[i]
                r[6 + i] = out.stress_eff[i]
            r[12] = out.peeq
            r[13] = out.VM
            r[14] = model.effective_flow_stress(out.peeq, 0.0, 293.0)
            return r

        _KERNELS[key] = run
    r = _KERNELS[key](D, stress_eff, peeq, d_s).to_numpy()
    return r[:6], r[6:12], r[12], r[13], r[14]


def _ws(model, d_s):
    @ti.kernel
    def ws(d: ti.f64) -> ti.f64:
        return model.PF_ASB.degradation(d)

    return ws(d_s)


def _vm(s):
    s = np.asarray(s, dtype=float)
    dev = s - s[:3].mean() * np.array([1, 1, 1, 0, 0, 0.0])
    return np.sqrt(1.5 * (dev[:3] @ dev[:3] + 2.0 * dev[3:] @ dev[3:]))


def _flow(model, d_s, n_steps=20):
    stress_eff = list(_ZERO6)
    peeq = 0.0
    for _ in range(n_steps):
        s, stress_eff, peeq, vm, flow = _step(model, _SHEAR_STEP, stress_eff, peeq, d_s)
    return s, np.asarray(stress_eff), peeq, vm, flow


@pytest.mark.parametrize("kind", ["plain", "eos"])
def test_steady_flow_degrades_the_yield_once(env, kind):
    model = env[kind]
    ws = _ws(model, _D_S)
    assert 0.2 < ws < 0.9
    s, s_eff, peeq, vm, flow = _flow(model, _D_S)
    assert peeq > 0.0
    # Effective state sits on the undegraded yield; the physical stress is ws times it.
    assert _vm(s_eff) == pytest.approx(_SIGMA_Y, rel=1e-10)
    assert flow == pytest.approx(_SIGMA_Y, rel=1e-12)
    assert vm == pytest.approx(ws * _SIGMA_Y, rel=1e-10)
    assert _vm(s) == pytest.approx(ws * _SIGMA_Y, rel=1e-10)


@pytest.mark.parametrize("kind", ["plain", "eos"])
def test_plastic_strain_is_damage_independent(env, kind):
    model = env[kind]
    s0, s_eff0, peeq0, _vm0, _f0 = _flow(model, 0.0)
    s1, s_eff1, peeq1, _vm1, _f1 = _flow(model, _D_S)
    ws = _ws(model, _D_S)
    assert peeq1 == pytest.approx(peeq0, rel=1e-12)
    np.testing.assert_allclose(s_eff1, s_eff0, rtol=1e-12, atol=1e-3)
    h0 = s0[:3].mean()
    dev0 = s0 - h0 * np.array([1, 1, 1, 0, 0, 0.0])
    h1 = s1[:3].mean()
    dev1 = s1 - h1 * np.array([1, 1, 1, 0, 0, 0.0])
    np.testing.assert_allclose(dev1, ws * dev0, rtol=1e-12, atol=1e-3)
    assert h1 == pytest.approx(h0, rel=1e-12)  # no spall model: the mean stress is intact


def test_elastic_state_does_not_decay_under_fixed_damage(env):
    """Carrying stress_eff, a zero increment returns the same physical stress (no compounding)."""
    model = env["plain"]
    elastic = [1e-5, 0.0, 0.0, 2e-4, 0.0, 0.0]
    s1, s_eff1, peeq1, _vm, _f = _step(model, elastic, list(_ZERO6), 0.0, _D_S)
    assert peeq1 == 0.0
    s2, _s_eff2, _p2, _vm2, _f2 = _step(model, _ZERO6, s_eff1.tolist(), peeq1, _D_S)
    np.testing.assert_allclose(s2, s1, rtol=1e-14, atol=1e-6)


def _alg(model, D, stress_n, peeq_n, d_s):
    key = ("alg", id(model))
    if key not in _KERNELS:

        @ti.kernel
        def run(
            D: _V6, s_n: _V6, peeq: ti.f64, d_s: ti.f64, out: ti.types.ndarray(dtype=_M66, ndim=1)
        ):
            out[0] = model.get_Cep_cpp_alg(D, s_n, peeq, 293.0, 1.0, d_s=d_s, d_t=0.0)

        _KERNELS[key] = run
    out = ti.ndarray(dtype=_M66, shape=1)
    _KERNELS[key](D, stress_n, peeq_n, d_s, out)
    return out.to_numpy()[0]


def _phys(model, D, stress_n, peeq_n, d_s):
    key = ("phys", id(model))
    if key not in _KERNELS:

        @ti.kernel
        def run(D: _V6, s_n: _V6, peeq: ti.f64, d_s: ti.f64) -> _V6:
            s, _se, _p, _e, _t, _vm, _ep = model.Closest_Point_Projection_eff(
                D, s_n, peeq, 293.0, 1.0, d_s=d_s, d_t=0.0
            )
            return s

        _KERNELS[key] = run
    return _KERNELS[key](D, stress_n, peeq_n, d_s).to_numpy()


def test_algorithmic_tangent_matches_finite_differences_in_damaged_flow(env):
    model = env["plain"]
    # Start from an effective state on the yield surface (several flowing steps in).
    _s, s_eff_n, peeq_n, _vm, _f = _flow(model, _D_S, n_steps=5)
    s_eff_n = s_eff_n.tolist()
    D = [2e-5, -1e-5, 0.5e-5, 3e-4, 1e-4, -0.5e-4]
    alg = _alg(model, D, s_eff_n, peeq_n, _D_S)
    eps = 1e-9
    fd = np.zeros((6, 6))
    for j in range(6):
        dp = list(D)
        dm = list(D)
        dp[j] += eps
        dm[j] -= eps
        fd[:, j] = (
            _phys(model, dp, s_eff_n, peeq_n, _D_S) - _phys(model, dm, s_eff_n, peeq_n, _D_S)
        ) / (2.0 * eps)
    np.testing.assert_allclose(alg, fd, rtol=1e-5, atol=1e-5 * np.abs(fd).max())
    # The plastic correction is active: the deviatoric block is softer than ws * 2 mu.
    ws = _ws(model, _D_S)
    mu = 200e9 / (2.0 * 1.3)
    assert alg[3, 3] < 0.5 * ws * 2.0 * mu
