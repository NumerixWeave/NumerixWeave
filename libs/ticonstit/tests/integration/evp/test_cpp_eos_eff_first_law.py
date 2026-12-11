"""``EVP_Uni.CPP_EOS_eff`` with shear (ASB) damage: the EOS internal energy obeys the first law.

The carried deviator is ``ws s_eff``, so the plastic work actually done is
``ws sigma_y,eff d eps_p``; ``E`` (per reference volume) gains its dissipated fraction
``chi J ws sigma_y,eff d eps_p``. The PF shear drive's history stays the undegraded work
``J sigma_y,eff d eps_p`` (``plastic_work_dev_increment``), which the shear damage must not change.

* one yielding step: ``E`` heats by ``chi J ws sigma_y d eps_p``, the drive increment is the same
  at ``d_s = 0`` and ``d_s = 0.99``, and an intact point matches a model without PF bit for bit;
* a closed strain cycle (compress, shear, expand, unshear) of a hot point: the mechanical work
  absorbed is non-negative at ``d_s = 0.99``, as for the intact point. Heating ``E`` by the
  undegraded work made the damaged cycle a net energy source (``W < 0``).
"""

import gc

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_OUT = ti.types.vector(16, ti.f64)

_SIGMA_Y = 300e6
_E, _NU, _RHO = 183.04e9, 0.28, 7900.0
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
_ASB = {
    "Gc": 7.6e3,
    "ell": 1.0e-5,
    "kappa": 0.0,
    "xi": 0.0,
    "m": 2.0,
    "a1": 0.8,
    "a2": -0.5,
    "a3": 0.0,
    "eta_d": 0.0,
    "c_alpha": 2.0,
    "dev_degradation_beta": 1.0,
}
_D_S = 0.99


def _build(with_pf):
    from ticonstit import EVP_Uni
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.PFF.decomposition_adapter import ASB
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    pf = None
    if with_pf:
        se = StrainEnergyDecomposition(ti_type=ti.f64)
        pf = [UniPF_Frac(dict(_ASB), ASB(se), drive_mode="dev", ti_type=ti.f64)]
    sm = SM_factory.StressModel(
        _MATERIAL,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=pf,
        EOS=EOS_functions(dict(_EOS), "Gruneisen", float_ti=ti.f64),
        ti_type=ti.f64,
    )
    return EVP_Uni.constitutive_model(sm, is_eng=2, ti_type=ti.f64, do_rate=0)


@pytest.fixture(scope="module")
def models(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, **bit_identity_init_kwargs)
    out = {"asb": _build(True), "plain": _build(False)}
    yield out
    out.clear()
    gc.collect()
    ti.reset()


_KERNELS: dict = {}


def _step(model, D, s_eff, peeq, E_n, J, d_s):
    """One ``CPP_EOS_eff`` call (dt = 1, T = 293 K); also the PF shear drive increment."""
    key = id(model)
    if key not in _KERNELS:
        from ticonstit.PFF.pf_drive import plastic_work_dev_increment

        has_asb = model.has_asb

        @ti.kernel
        def run(D: _V6, s_eff: _V6, peeq: ti.f64, E_n: ti.f64, J: ti.f64, d_s: ti.f64) -> _OUT:
            s, se, p_new, edot, _t, _vm, _dep, _p_eos, E_np1 = model.CPP_EOS_eff(
                D, s_eff, peeq, 293.0, 1.0, J, E_n, d_s, 0.0
            )
            flow = model.effective_flow_stress(p_new, edot, 293.0, 1.0)
            ws = 1.0
            if ti.static(has_asb):
                ws = model.PF_ASB.degradation(d_s)
            r = ti.Vector.zero(ti.f64, 16)
            for i in ti.static(range(6)):
                r[i] = s[i]
                r[6 + i] = se[i]
            r[12] = p_new
            r[13] = E_np1
            r[14] = plastic_work_dev_increment(p_new - peeq, flow, J)
            r[15] = ws
            return r

        _KERNELS[key] = run
    r = _KERNELS[key](D, s_eff, peeq, E_n, J, d_s).to_numpy()
    return {
        "stress": r[:6],
        "stress_eff": r[6:12],
        "peeq": r[12],
        "E": r[13],
        "dW_drive": r[14],
        "ws": r[15],
    }


def test_heating_is_the_degraded_work_and_the_drive_the_effective_work(models):
    eps = -6.0e-3  # uniaxial strain far beyond yield
    D, J = [eps, 0.0, 0.0, 0.0, 0.0, 0.0], float(np.exp(eps))
    E_n = 1.0e6
    intact = _step(models["asb"], D, [0.0] * 6, 0.0, E_n, J, 0.0)
    damaged = _step(models["asb"], D, [0.0] * 6, 0.0, E_n, J, _D_S)
    plain = _step(models["plain"], D, [0.0] * 6, 0.0, E_n, J, 0.0)

    dpeeq = damaged["peeq"]
    assert dpeeq > 0.0
    ws = damaged["ws"]
    assert 0.0 < ws < 1.0e-3
    # The return runs on the effective stress against the undegraded yield: same multiplier.
    assert dpeeq == intact["peeq"]
    # Drive history: the undegraded work, untouched by the shear damage.
    assert damaged["dW_drive"] == intact["dW_drive"]
    assert damaged["dW_drive"] == pytest.approx(J * _SIGMA_Y * dpeeq, rel=1e-12)
    # EOS energy: the dissipated part of the work the degraded deviator does.
    assert intact["E"] - E_n == pytest.approx(_QT * intact["dW_drive"], rel=1e-12)
    assert damaged["E"] - E_n == pytest.approx(_QT * ws * damaged["dW_drive"], rel=1e-10)
    # An intact point is bit-identical to the same material without a PF model.
    assert intact["E"] == plain["E"]
    np.testing.assert_array_equal(intact["stress"], plain["stress"])


def _closed_cycle(model, d_s, n=200):
    """Hot point: compress J 1.3 -> 1, shear gamma 0 -> 2, expand back, unshear.

    Returns the absorbed work ``sum J sigma : D`` per reference volume of the physical stress
    and the energies at both ends. A passive material absorbs ``W >= 0`` over a closed cycle.
    """
    J = 1.3
    E = 25.0e9
    peeq = 6.0
    s_eff = np.array([-2.0, 1.0, 1.0, 0.0, 0.0, 0.0]) * _SIGMA_Y / 3.0
    gamma = 2.0
    path = (
        [("vol", (1.0 / 1.3) ** (1.0 / n))] * n
        + [("shear", gamma / n)] * n
        + [("vol", 1.3 ** (1.0 / n))] * n
        + [("shear", -gamma / n)] * n
    )
    W = 0.0
    E0 = E
    for kind, a in path:
        D = np.zeros(6)
        if kind == "vol":
            D[0] = np.log(a)
            J = J * a
        else:
            D[3] = 0.5 * a  # tensorial D12 of a simple-shear increment
        out = _step(model, D, s_eff, peeq, E, J, d_s)
        s = out["stress"]
        W += J * (s[:3] @ D[:3] + 2.0 * (s[3:] @ D[3:]))
        s_eff, peeq, E = out["stress_eff"], out["peeq"], out["E"]
    assert abs(J - 1.3) < 1e-12
    return W, E0, E


def test_closed_cycle_dissipates_at_high_shear_damage(models):
    W_intact, E0, E_intact = _closed_cycle(models["asb"], 0.0)
    W_damaged, _E0, E_damaged = _closed_cycle(models["asb"], _D_S)
    # Intact: shear does plastic work, which heats E.
    assert W_intact > 0.5e9
    assert E_intact - E0 > 0.5e9
    # Sheared out: almost no deviatoric work, so almost no heating, and no energy is created.
    assert E_damaged - E0 < 1.0e-3 * (E_intact - E0)
    # (+0.048 GJ/m^3 here; heating by the undegraded work gave -0.144 GJ/m^3.)
    assert W_damaged > 0.0
