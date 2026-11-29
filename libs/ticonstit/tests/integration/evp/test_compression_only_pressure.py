"""``EVP_Uni.compression_only_pressure``: the pressure of a pressure-only (eroded) point.

With an EOS it is ``max(p_eos(1/J - 1, E), 0)`` (Zhang 2023 eqs. 29-30), without one
``max(-K ln J, 0)`` with the elastic bulk modulus. Zero in tension, continuous through ``p = 0``
(at ``J = 1`` when ``E = 0``; at the thermal expansion ``p_eos = 0`` when ``E > 0``).
"""

import gc

import numpy as np
import pytest
import taichi as ti

_E_MOD, _NU, _RHO = 183.04e9, 0.28, 7900.0
_K_EL = _E_MOD / (3.0 * (1.0 - 2.0 * _NU))
_MATERIAL = {
    "id": 0,
    "type": "PowerLawSimp",
    "Elastic": {"E": _E_MOD, "nu": _NU, "rho": _RHO},
    "Plastic": {"sigma0": 1.0e15, "K": 0.0, "n": 1.0},
    "Thermal": {"specific_heat": 477.0, "QT_factor": 0.9},
}
_SS304L = {"rho0": _RHO, "C0": 4570.0, "S1": 1.48, "Gamma0": 1.75, "a": 0.0}


@pytest.fixture(scope="module", autouse=True)
def _taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


def _model(eos_params):
    from ticonstit import EVP_Uni
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    eos = None
    if eos_params is not None:
        eos = EOS_functions(dict(eos_params), "Gruneisen", float_ti=ti.f64)
    sm = SM_factory.StressModel(
        _MATERIAL, ElasticIsotropic, ThermalIsotropic, PowerLawSimp, EOS=eos, ti_type=ti.f64
    )
    return EVP_Uni.constitutive_model(sm, is_eng=2, ti_type=ti.f64, do_rate=0)


def _evaluate(model, J, E):
    out = ti.field(ti.f64, shape=len(J))
    J_f = ti.field(ti.f64, shape=len(J))
    J_f.from_numpy(np.asarray(J, dtype=np.float64))

    @ti.kernel
    def run(E_n: ti.f64):
        for i in range(out.shape[0]):
            out[i] = model.compression_only_pressure(J_f[i], E_n)

    run(float(E))
    return out.to_numpy()


def _p_eos(J, E):
    chi = 1.0 / J - 1.0
    e = _SS304L
    beta = np.where(
        chi > 0.0,
        (1.0 + (1.0 - 0.5 * e["Gamma0"]) * chi) / (1.0 - (e["S1"] - 1.0) * chi) ** 2,
        1.0,
    )
    return beta * e["rho0"] * e["C0"] ** 2 * chi + e["Gamma0"] * E


J_GRID = np.array([0.6, 0.8, 0.95, 0.999, 1.0, 1.001, 1.05, 1.3])


def test_bulk_law_without_eos():
    p = _evaluate(_model(None), J_GRID, 0.0)
    np.testing.assert_allclose(p, np.maximum(-_K_EL * np.log(J_GRID), 0.0), rtol=1e-12, atol=0.0)
    assert np.all(p[J_GRID >= 1.0] == 0.0) and np.all(p[J_GRID < 1.0] > 0.0)


@pytest.mark.parametrize("E", [0.0, 2.0e8])
def test_eos_pressure_in_compression_only(E):
    p = _evaluate(_model(_SS304L), J_GRID, E)
    np.testing.assert_allclose(p, np.maximum(_p_eos(J_GRID, E), 0.0), rtol=1e-12, atol=1e-6)
    if E == 0.0:
        assert np.all(p[J_GRID >= 1.0] == 0.0)
    else:
        # The thermal pressure Gamma0 E holds until the expansion that cancels it.
        J_zero = 1.0 / (1.0 - _SS304L["Gamma0"] * E / (_RHO * 4570.0**2))
        assert p[J_GRID == 1.0][0] == pytest.approx(_SS304L["Gamma0"] * E, rel=1e-12)
        assert np.all(p[J_zero < J_GRID] == 0.0)
