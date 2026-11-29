"""``EVP_Uni.CPP_EOS_eff``: the effective-stress EOS return the FE routes call (Zhang 2023 eqs. 29-32).

At a Gauss point in uniaxial strain the pressure is the Mie-Grueneisen pressure of the kinematic
``J`` (``chi = 1/J - 1``) and the end-of-step internal energy; the deviator is the effective
radial return; tension is degraded by the spall factor, compression is not. The internal energy
advances by ``chi_TQ J sigma_y,eff d eps_p`` per reference volume, the PF drive's convention.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_OUT = ti.types.vector(17, ti.f64)

_SIGMA_Y = 300e6
_E, _NU, _RHO = 183.04e9, 0.28, 7900.0
_G = _E / (2.0 * (1.0 + _NU))
_QT, _CP = 0.9, 477.0
_MATERIAL = {
    "id": 0,
    "type": "PowerLawSimp",
    "Elastic": {"E": _E, "nu": _NU, "rho": _RHO},
    "Plastic": {"sigma0": _SIGMA_Y, "K": 0.0, "n": 1.0},
    "Thermal": {"specific_heat": _CP, "QT_factor": _QT},
}
# SS304L, Zhang 2023 Table 1.
_EOS = {"rho0": _RHO, "C0": 4570.0, "S1": 1.48, "Gamma0": 1.75, "a": 0.0}
_PF_CZM = {
    "Gc": 1.0e3,
    "ell": 1.0e-5,
    "kappa": 0.0,
    "xi": 2.0,
    "m": 2.5,
    "a1": 5.0,
    "a2": 0.1748,
    "a3": 0.0,
    "eta_d": 0.0,
    "c_alpha": np.pi,
    "dev_degradation_beta": 1.0,
}


def _zhang_pressure(chi, energy):
    """Zhang 2023 eqs. 29-30 with alpha = 0."""
    p = _EOS
    beta = 1.0
    if chi > 0.0:
        beta = (1.0 + (1.0 - 0.5 * p["Gamma0"]) * chi) / (1.0 - (p["S1"] - 1.0) * chi) ** 2
    return beta * p["rho0"] * p["C0"] ** 2 * chi + p["Gamma0"] * energy


@pytest.fixture(scope="module")
def model():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import EVP_Uni
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.PFF.decomposition_adapter import SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    spall = UniPF_Frac(
        dict(_PF_CZM),
        SPALL(StrainEnergyDecomposition(ti_type=ti.f64)),
        drive_mode="vol+",
        ti_type=ti.f64,
    )
    sm = SM_factory.StressModel(
        _MATERIAL,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=[spall],
        EOS=EOS_functions(dict(_EOS), "Gruneisen", float_ti=ti.f64),
        ti_type=ti.f64,
    )
    m = EVP_Uni.constitutive_model(sm, is_eng=2, ti_type=ti.f64, do_rate=0)
    yield m
    del m, sm, spall
    gc.collect()
    ti.reset()


_KERNELS: dict = {}


def _eos_step(model, D, s_eff, peeq, J, E_n, d_t):
    """One ``CPP_EOS_eff`` call (dt = 1, T = 293 K) packed into a 17-vector."""
    if "run" not in _KERNELS:

        @ti.kernel
        def run(D: _V6, s_eff: _V6, peeq: ti.f64, J: ti.f64, E_n: ti.f64, d_t: ti.f64) -> _OUT:
            s, se, p_new, _edot, temp, _vm, _dep, p_eos, E_np1 = model.CPP_EOS_eff(
                D, s_eff, peeq, 293.0, 1.0, J, E_n, 0.0, d_t
            )
            r = ti.Vector.zero(ti.f64, 17)
            for i in ti.static(range(6)):
                r[i] = s[i]
                r[6 + i] = se[i]
            r[12] = p_new
            r[13] = temp
            r[14] = p_eos
            r[15] = E_np1
            r[16] = model.PF_Spall.degradation(d_t)
            return r

        _KERNELS["run"] = run
    r = _KERNELS["run"](D, s_eff, peeq, J, E_n, d_t).to_numpy()
    return {
        "stress": r[:6],
        "stress_eff": r[6:12],
        "peeq": r[12],
        "temp": r[13],
        "p_eos": r[14],
        "E": r[15],
        "wt": r[16],
    }


def _uniaxial(eps):
    """Uniaxial-strain increment along x and its kinematic volume ratio J = exp(eps)."""
    return [eps, 0.0, 0.0, 0.0, 0.0, 0.0], float(np.exp(eps))


@pytest.mark.parametrize("eps", [-4.0e-4, 4.0e-4], ids=["compression", "tension"])
def test_elastic_uniaxial_strain_matches_gruneisen(model, eps):
    """Elastic step: p = p_EOS(1/J - 1, E_n), deviator 2 G dev(eps), E unchanged."""
    D, J = _uniaxial(eps)
    E_n = 2.0e6
    out = _eos_step(model, D, [0.0] * 6, 0.0, J, E_n, 0.0)
    p_ref = _zhang_pressure(1.0 / J - 1.0, E_n)
    assert out["p_eos"] == pytest.approx(p_ref, rel=1e-12)
    dev_ref = 2.0 * _G * eps * np.array([2.0, -1.0, -1.0]) / 3.0
    np.testing.assert_allclose(out["stress"][:3] + p_ref, dev_ref, rtol=1e-10)
    np.testing.assert_allclose(out["stress"], out["stress_eff"], rtol=1e-12, atol=1e-6)
    assert out["E"] == E_n and out["peeq"] == 0.0


def test_tension_is_degraded_compression_is_not(model):
    """Eq. 32: the tensile pressure carries wt(d_t), the compressive one is undegraded."""
    d_t = 0.4
    for eps in (-4.0e-4, 4.0e-4):
        D, J = _uniaxial(eps)
        intact = _eos_step(model, D, [0.0] * 6, 0.0, J, 0.0, 0.0)
        damaged = _eos_step(model, D, [0.0] * 6, 0.0, J, 0.0, d_t)
        wt = damaged["wt"]
        assert 0.0 < wt < 1.0
        p = intact["p_eos"]
        h_damaged = damaged["stress"][:3].mean()
        expected = -(wt * p) if p < 0.0 else -p
        assert h_damaged == pytest.approx(expected, rel=1e-12)
        # Effective state is damage-free; the spall-only model leaves the deviator intact.
        np.testing.assert_allclose(damaged["stress_eff"], intact["stress_eff"], rtol=1e-12)
        dev = damaged["stress"][:3] - h_damaged
        np.testing.assert_allclose(dev, intact["stress"][:3] - intact["stress"][:3].mean())


def test_plastic_heating_feeds_the_internal_energy(model):
    """E_np1 = E_n + chi J sigma_y d eps_p (the PF drive's convention) and p_EOS reads E_np1."""
    from ticonstit.PFF.pf_drive import plastic_work_dev_increment

    eps = -6.0e-3  # far beyond the uniaxial-strain yield 3 sigma_y (1 - nu)/(2 E (1 - 2 nu))
    D, J = _uniaxial(eps)
    E_n = 1.0e6
    out = _eos_step(model, D, [0.0] * 6, 0.0, J, E_n, 0.0)
    dpeeq = out["peeq"]
    assert dpeeq > 0.0

    @ti.kernel
    def drive_increment(dp: ti.f64, flow: ti.f64, J_: ti.f64) -> ti.f64:
        return plastic_work_dev_increment(dp, flow, J_)

    dW = drive_increment(dpeeq, _SIGMA_Y, J)
    assert out["E"] - E_n == pytest.approx(_QT * dW, rel=1e-12)
    assert out["E"] - E_n == pytest.approx(_QT * J * _SIGMA_Y * dpeeq, rel=1e-12)
    assert out["p_eos"] == pytest.approx(_zhang_pressure(1.0 / J - 1.0, out["E"]), rel=1e-12)
    # Deviator at the yield surface, temperature heated by the same dissipated work.
    s = out["stress"]
    dev = s[:3] - s[:3].mean()
    assert np.sqrt(1.5 * dev @ dev) == pytest.approx(_SIGMA_Y, rel=1e-6)
    dT = _QT * _SIGMA_Y * dpeeq / (_CP * _RHO)
    assert out["temp"] - 293.0 == pytest.approx(dT, rel=1e-6)
