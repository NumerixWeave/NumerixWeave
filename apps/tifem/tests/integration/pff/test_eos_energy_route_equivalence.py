"""One first-law ``E_int_eos`` on both routes: the implicit drive's energy follows the EOS return.

On the implicit plastic PF route the mechanics does not carry the EOS, and
``PFDriveAccumulatorMixin`` builds the energy the spall drive reads. It must be the energy the
explicit route's EOS return (``CPP_EOS_eff``, ``EOS.energy: plastic_work``) gives for the same
strain and damage history: ``chi J ws sigma_y,eff d eps_p``, with ``ws`` the deviatoric weight
after the spall closure. A GP under small-strain uniaxial strain, a spall law with the
``mean_stress_unilateral`` closure at a fixed damage, loaded in tension (open crack: the deviator
carries ``wt``) and then in compression (closed crack: it carries 1):

* the accumulator's energy equals the EOS return's at every step, to round-off;
* in tension it is heated by ``wt`` times the intact work, in compression by the intact work;
* the binding refuses the energies the accumulator cannot build by that rule.
"""

import gc
from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_OUT = ti.types.vector(17, ti.f64)

_E_MOD, _NU, _RHO = 183.04e9, 0.28, 7900.0
_QT = 0.9
_MATERIAL = {
    "id": 0,
    "type": "PowerLawSimp",
    "Elastic": {"E": _E_MOD, "nu": _NU, "rho": _RHO},
    "Plastic": {"sigma0": 300e6, "K": 500e6, "n": 0.5},
    "Thermal": {"specific_heat": 477.0, "QT_factor": _QT},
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
_D = 0.5  # wt = 0.061 for this PF-CZM law


def _constit(energy="plastic_work"):
    from ticonstit import EVP_Uni
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.PFF.decomposition_adapter import SPALL
    from ticonstit.PFF.pf_drive import PFDrive, resolve_pf_drive_spec
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    eos = EOS_functions(dict(_EOS), "Gruneisen", float_ti=ti.f64, energy=energy)
    spall = UniPF_Frac(
        dict(_PF_CZM),
        SPALL(StrainEnergyDecomposition(ti_type=ti.f64), use_EOS=True),
        drive_mode="vol+",
        ti_type=ti.f64,
    )
    spec = resolve_pf_drive_spec(
        "spall", None, has_plasticity=True, pressure_dependent_plasticity=False, has_eos=True
    )
    assert spec.eos_energy == "full"
    spall.drive = PFDrive(spec, taylor_quinney=_QT, eos=eos)
    sm = SM_factory.StressModel(
        _MATERIAL,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=[spall],
        EOS=eos,
        ti_type=ti.f64,
    )
    return EVP_Uni.constitutive_model(
        sm,
        is_eng=2,
        ti_type=ti.f64,
        do_rate=0,
        deviatoric_spall_closure="mean_stress_unilateral",
    )


def _sim():
    def gp_field():
        return ti.field(ti.f64, shape=(1, 1))

    return SimpleNamespace(
        E_int_eos=gp_field(),
        E_int_eos0=gp_field(),
        psi_vol_eos_full=gp_field(),
        psi_vol_eos_full0=gp_field(),
    )


def _accumulator_cls():
    from tifem.FE_integrators._pf_drive_accumulation import PFDriveAccumulatorMixin

    @ti.data_oriented
    class _OneGP(PFDriveAccumulatorMixin):
        """One implicit-route GP: the return map state in, the drive state out."""

        def __init__(self, constit, sim, from_archive=True):
            self.Sim = sim
            self._bind_pf_drive_accumulators(sim, from_archive=from_archive, constitutive=constit)

    return _OneGP


@pytest.fixture(scope="module")
def route():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, offline_cache=False)
    constit = _constit()
    gp = _accumulator_cls()(constit, _sim())

    @ti.kernel
    def step(
        D: _V6,
        s_imp: _V6,
        s_exp: _V6,
        peeq: ti.f64,
        temp: ti.f64,
        E_exp: ti.f64,
        tr_n: ti.f64,
        tr_np1: ti.f64,
        d: ti.f64,
    ) -> _OUT:
        # Implicit route: the return without EOS, then the drive state from its archive.
        s, se, p_new, edot, t_new, _vm, dep = constit.Closest_Point_Projection_eff(
            D, s_imp, peeq, temp, 1.0, d, d
        )
        gp._accumulate_pf_drive(0, 0, peeq, p_new, edot, temp, 1.0, dep, s, d, d, 1.0, tr_n, tr_np1)
        # Explicit route: the EOS return on the same increment, J = exp(tr eps).
        _s, se_exp, p_exp, _e, _t, _vm2, _dep2, _p_eos, E_np1 = constit.CPP_EOS_eff(
            D, s_exp, peeq, temp, 1.0, ti.exp(tr_np1), E_exp, d, d
        )
        r = ti.Vector.zero(ti.f64, 17)
        for i in ti.static(range(6)):
            r[i] = se[i]
            r[6 + i] = se_exp[i]
        r[12] = p_new
        r[13] = t_new
        r[14] = gp.Sim.E_int_eos[0, 0]
        r[15] = E_np1
        r[16] = p_exp
        return r

    @ti.kernel
    def wt_of(d: ti.f64) -> ti.f64:
        return constit.PF_Spall.degradation(d)

    yield SimpleNamespace(constit=constit, gp=gp, step=step, wt_of=wt_of)
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _history(route, d):
    """Tension to eps = 1 %, then compression to -1 %; per-step implicit and explicit energies."""
    # The compression leg steps over eps = 0 instead of landing on it, where the EOS return's
    # closure (at the heated EOS pressure) and the implicit one (at K tr eps) differ in sign.
    eps = np.concatenate([np.linspace(0.0, 0.01, 51), np.linspace(0.01, -0.0099, 100)[1:]])
    s_imp = np.zeros(6)
    s_exp = np.zeros(6)
    peeq, temp, E_exp = 0.0, 293.0, 0.0
    route.gp.Sim.E_int_eos0[0, 0] = 0.0
    E_imp_path, E_exp_path, tension = [0.0], [0.0], []
    for eps_n, eps_np1 in pairwise(eps):
        D = [eps_np1 - eps_n, 0.0, 0.0, 0.0, 0.0, 0.0]
        r = route.step(D, s_imp, s_exp, peeq, temp, E_exp, eps_n, eps_np1, d).to_numpy()
        s_imp, s_exp, peeq, temp = r[:6], r[6:12], r[12], r[13]
        assert r[16] == pytest.approx(peeq, rel=1e-12)  # the same plastic state on both routes
        E_imp, E_exp = r[14], r[15]
        route.gp.Sim.E_int_eos0[0, 0] = E_imp  # the strategy archives the accepted increment
        E_imp_path.append(E_imp)
        E_exp_path.append(E_exp)
        tension.append(s_imp[:3].mean() > 0.0)
    return np.array(E_imp_path), np.array(E_exp_path), np.array(tension)


def test_implicit_energy_is_the_eos_return_energy(route):
    E_imp, E_exp, tension = _history(route, _D)
    assert tension.any() and (~tension).any()
    assert E_imp[-1] > 1.0e5
    np.testing.assert_allclose(E_imp, E_exp, rtol=1e-12, atol=1e-12 * E_imp[-1])


def test_open_crack_heats_by_wt_closed_crack_by_the_intact_work(route):
    E_dmg, _Ex, tension = _history(route, _D)
    E_int, _Ex0, tension0 = _history(route, 0.0)
    np.testing.assert_array_equal(tension, tension0)
    dE_dmg, dE_int = np.diff(E_dmg), np.diff(E_int)
    heated = dE_int > 0.0
    assert (heated & tension).sum() > 5 and (heated & ~tension).sum() > 5
    wt = route.wt_of(_D)
    assert 0.01 < wt < 0.1
    open_ = heated & tension
    np.testing.assert_allclose(dE_dmg[open_] / dE_int[open_], wt, rtol=1e-6)
    np.testing.assert_allclose(dE_dmg[~tension], dE_int[~tension], rtol=1e-12, atol=1e-9)


def test_binding_refuses_energies_outside_the_rule(route):
    cls = _accumulator_cls()
    with pytest.raises(NotImplementedError, match=r"EOS\.energy='full'"):
        cls(_constit("full"), _sim())
    with pytest.raises(RuntimeError, match="eos_stress"):
        cls(route.constit, _sim(), from_archive=False)
    porous = _constit()
    porous.pressure_dependent_plasticity = True
    with pytest.raises(NotImplementedError, match="volumetric part"):
        cls(porous, _sim())
