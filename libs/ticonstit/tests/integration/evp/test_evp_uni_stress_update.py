"""EVP_Uni single-point stress update across the hardening laws, damage and EOS couplings.

Rate hardening, thermal softening, work hardening, adiabatic heating, J2 flow
properties, the legacy tuple/shim surfaces and the per-element ``yield_scale``.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_OUT = ti.types.vector(12, ti.f64)
# Probe output layout.
_VM, _PEEQ, _TEMP, _CONV, _P_EOS, _TR_EPS_P = range(6)
_S = slice(6, 12)


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit import ElastoViscoPlastic_Single as legacy_module
    from ticonstit import EVP_Uni as evp_module
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.Mat_Obj_builder import build_material_objects
    from ticonstit.Stress_models import SM_factory as sm_module
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import (
        JohnsonCook,
        PowerLawModel,
        PowerLawSimp,
        VoceHardeningModel,
    )
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    yield {
        "EVP_Uni": evp_module,
        "Legacy": legacy_module,
        "EOS_functions": EOS_functions,
        "build_material_objects": build_material_objects,
        "SM_factory": sm_module,
        "ElasticIsotropic": ElasticIsotropic,
        "ThermalIsotropic": ThermalIsotropic,
        "JohnsonCook": JohnsonCook,
        "PowerLawModel": PowerLawModel,
        "PowerLawSimp": PowerLawSimp,
        "VoceHardeningModel": VoceHardeningModel,
    }
    gc.collect()
    ti.reset()


# Materials (SI units).
_STEEL_JC = {  # AISI 4340
    "id": "steel_jc",
    "type": "JohnsonCook",
    "Elastic": {"E": 210e9, "nu": 0.3, "rho": 7800},
    "Thermal": {
        "thermal_expansion": 12e-6,
        "specific_heat": 450.0,
        "QT_factor": 0.9,
        "thermal_conductivity": 50.0,
    },
    "Plastic": {
        "A": 792e6,
        "B": 510e6,
        "n": 0.26,
        "C": 0.014,
        "edot0": 1.0,
        "m": 1.03,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
}
_ALUMINUM_PL = {  # Al 2024-T351
    "id": "aluminum_pl",
    "type": "PowerLawModel",
    "Elastic": {"E": 73e9, "nu": 0.33, "rho": 2780},
    "Thermal": {
        "thermal_expansion": 23e-6,
        "specific_heat": 875.0,
        "QT_factor": 0.9,
        "thermal_conductivity": 121.0,
    },
    "Plastic": {
        "sigma0": 265e6,
        "eps0": 0.01,
        "n": 0.34,
        "edot0": 1.0,
        "m": 0.015,
        "k": 1.5,
        "T_melt": 775.0,
    },
}
_COPPER_PLS = {  # rate-independent power law
    "id": "copper_pls",
    "type": "PowerLawSimp",
    "Elastic": {"E": 130e9, "nu": 0.34, "rho": 8960},
    "Thermal": {
        "thermal_expansion": 17e-6,
        "specific_heat": 385.0,
        "QT_factor": 0.9,
        "thermal_conductivity": 401.0,
    },
    "Plastic": {"sigma0": 90e6, "K": 200e6, "n": 0.42},
}
_TITANIUM_VOCE = {  # Ti-6Al-4V
    "id": "titanium_voce",
    "type": "VoceHardeningModel",
    "Elastic": {"E": 114e9, "nu": 0.32, "rho": 4430},
    "Thermal": {
        "thermal_expansion": 8.6e-6,
        "specific_heat": 526.0,
        "QT_factor": 0.9,
        "thermal_conductivity": 6.7,
    },
    "Plastic": {
        "sigma0": 830e6,
        "Q_inf": 420e6,
        "b": 16.93,
        "edot0": 1.0,
        "m": 0.012,
        "alpha": 0.001,
        "T_ref": 293.0,
    },
}
_MILD_JC = {  # milder Johnson-Cook used for the explicit-flag and legacy-surface checks
    "id": 7,
    "type": "JohnsonCook",
    "Elastic": {"E": 210e9, "nu": 0.3, "rho": 7800.0},
    "Thermal": {
        "thermal_expansion": 12e-6,
        "specific_heat": 450.0,
        "QT_factor": 0.9,
        "k": 50.0,
    },
    "Plastic": {
        "A": 350e6,
        "B": 275e6,
        "n": 0.36,
        "C": 0.022,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
}
_PFF = {"Gc": 100000.0, "ell": 0.01, "a1": 1.0, "a2": 0.0, "xi": 0.5}
_GRUNEISEN = {
    "rho0": 7800.0,
    "C0": 4570.0,
    "S1": 1.49,
    "S2": 0.0,
    "S3": 0.0,
    "Gamma0": 1.69,
    "a": 0.0,
    "PSH": 0.0,
}


def _stress_model(env, material, plastic, *, pf_models=None, eos=None):
    return env["SM_factory"].StressModel(
        material,
        env["ElasticIsotropic"],
        env["ThermalIsotropic"],
        env[plastic],
        PF_model=pf_models,
        EOS=eos,
        ti_type=ti.f64,
    )


def _explicit(env, module, stress_model, flag):
    return env[module].constitutive_model(
        stress_model,
        is_eng=2,
        Stress_Update_Flag=flag,
        Use_Is=False,
        do_rate=1,
        ti_type=ti.f64,
    )


@pytest.fixture(scope="module")
def models(taichi_env):
    env = taichi_env
    evp = env["EVP_Uni"]
    out = {
        name: evp.constitutive_model(_stress_model(env, mat, plastic), ti_type=ti.f64)
        for name, mat, plastic in (
            ("jc", _STEEL_JC, "JohnsonCook"),
            ("powerlaw", _ALUMINUM_PL, "PowerLawModel"),
            ("powerlawsimp", _COPPER_PLS, "PowerLawSimp"),
            ("voce", _TITANIUM_VOCE, "VoceHardeningModel"),
        )
    }
    mild = _stress_model(env, _MILD_JC, "JohnsonCook")
    out["cpp"] = _explicit(env, "EVP_Uni", mild, "Closest_Point_Projection")
    out["cut_plane"] = _explicit(env, "EVP_Uni", mild, "Cut_Plane_Visco")

    from ticonstit.PFF.decomposition_adapter import ASB, SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac

    # PF_model is a list of UniPF_Frac; ASB drives on "dev", SPALL on "vol+".
    se = StrainEnergyDecomposition(Use_Is=True, ti_type=ti.f64)
    asb = UniPF_Frac(_PFF, ASB(se), drive_mode="dev", ti_type=ti.f64)
    spall = UniPF_Frac(_PFF, SPALL(se), drive_mode="vol+", ti_type=ti.f64)
    steel_pf = {**_STEEL_JC, "id": "steel_pf", "PFF": _PFF}
    out["asb"] = evp.constitutive_model(
        _stress_model(env, steel_pf, "JohnsonCook", pf_models=[asb]), ti_type=ti.f64
    )
    out["coupled"] = evp.constitutive_model(
        _stress_model(env, steel_pf, "JohnsonCook", pf_models=[asb, spall]), ti_type=ti.f64
    )

    steel_eos = {**_STEEL_JC, "id": "steel_eos", "EOS": _GRUNEISEN}
    eos = env["EOS_functions"](_GRUNEISEN, "Gruneisen", float_ti=ti.f64)
    out["eos"] = evp.constitutive_model(
        _stress_model(env, steel_eos, "JohnsonCook", eos=eos), ti_type=ti.f64
    )
    return out


_PROBES: dict = {}


def _update(env, model, D, stress, peeq=0.0, temp=293.0, dt=1.0, d_s=0.0, d_t=0.0, Jn=1.0, e=0.0):
    """One ``Stress_Update`` through the struct interface; returns the probe vector."""
    kernel = _PROBES.get(id(model))
    if kernel is None:
        evp = env["EVP_Uni"]

        @ti.kernel
        def kernel(
            D: _V6,
            stress: _V6,
            peeq: ti.f64,
            temp: ti.f64,
            dt: ti.f64,
            d_s: ti.f64,
            d_t: ti.f64,
            Jn: ti.f64,
            e: ti.f64,
        ) -> _OUT:
            inp = evp.make_stress_update_input_with_eos(
                D, stress, peeq, temp, dt, d_s, d_t, Jn, e, 0.0
            )
            res = model.Stress_Update(inp)
            r = ti.Vector.zero(ti.f64, 12)
            r[0] = res.VM
            r[1] = res.peeq
            r[2] = res.El_Temp
            r[3] = ti.cast(res.converged, ti.f64)
            r[4] = res.p_eos
            r[5] = res.plastic_strain_inc[0] + res.plastic_strain_inc[1] + res.plastic_strain_inc[2]
            for i in ti.static(range(6)):
                r[6 + i] = res.stress[i]
            return r

        _PROBES[id(model)] = kernel
    return kernel(D, stress, peeq, temp, dt, d_s, d_t, Jn, e).to_numpy()


def _uniaxial_rate(edot):
    return [edot, -0.3 * edot, -0.3 * edot, 0.0, 0.0, 0.0]


_ZERO = [0.0] * 6


# (model, D, stress, peeq, temp, dt)
_PHYSICAL_CASES = {
    "zero_rate": ("jc", _ZERO, [100e6, 50e6, 50e6, 0, 0, 0], 0.0, 293.0, 1e-3),
    "tiny_dt": (
        "jc",
        [0.001, -0.0003, -0.0003, 0, 0, 0],
        [100e6, 0, 0, 0, 0, 0],
        0.0,
        293.0,
        1e-12,
    ),
    "large_peeq": ("jc", [0.001, -0.0003, -0.0003, 0, 0, 0], _ZERO, 2.0, 293.0, 1e-3),
    "cold_start": (
        "jc",
        [0.001, -0.0003, -0.0003, 0, 0, 0],
        [100e6, 0, 0, 0, 0, 0],
        0.0,
        10.0,
        1e-3,
    ),
    "yielded": ("jc", [0.001, -0.0003, -0.0003, 0, 0, 0], [800e6, 0, 0, 0, 0, 0], 0.1, 293.0, 1e-3),
    "reloading": (
        "jc",
        [0.001, -0.0003, -0.0003, 0, 0, 0],
        [900e6, 0, 0, 0, 0, 0],
        0.05,
        293.0,
        1e-3,
    ),
    "cpp_plastic": (
        "cpp",
        [0.01, -0.005, -0.005, 0, 0, 0],
        [300e6, 0, 0, 0, 0, 0],
        0.01,
        293.0,
        1e-5,
    ),
    "cpp_moderate": (
        "cpp",
        [0.001, -0.0005, -0.0005, 0, 0, 0],
        [200e6, 0, 0, 0, 0, 0],
        0.001,
        293.0,
        1e-6,
    ),
    "cut_plane": (
        "cut_plane",
        [0.001, -0.0005, -0.0005, 0, 0, 0],
        [200e6, 0, 0, 0, 0, 0],
        0.001,
        293.0,
        1e-6,
    ),
}


@pytest.mark.parametrize("case", list(_PHYSICAL_CASES))
def test_update_outputs_are_physical(taichi_env, models, case):
    name, D, stress, peeq, temp, dt = _PHYSICAL_CASES[case]
    r = _update(taichi_env, models[name], D, stress, peeq, temp, dt)
    assert np.all(np.isfinite(r)), r
    assert r[_CONV] in (0.0, 1.0)
    assert r[_PEEQ] >= peeq
    assert r[_TEMP] >= 0.0
    assert 0.0 < r[_VM] < 5e9


@pytest.mark.parametrize(
    "name,window",
    [("jc", (1.05, 1.20)), ("powerlaw", None), ("voce", None)],
)
def test_rate_hardening_is_monotone(taichi_env, models, name, window):
    # Plastic rates ~0.8 x these, all above edot0 = 1: below it the overstress rate factor is 1
    # (EVP_Uni._rate_factor) and the flow stress is rate independent.
    rates = [2.0, 20.0, 2000.0, 2.0e5]
    vm = [
        _update(taichi_env, models[name], _uniaxial_rate(r), _ZERO, dt=0.01 / r)[_VM] for r in rates
    ]
    assert np.all(np.diff(vm) > 0), vm
    if window is not None:
        # JC: (1 + C ln 1600) / (1 + C ln 1.6) with C = 0.014 -> about 1.10 between edot = 2 and 2000.
        assert window[0] < vm[2] / vm[0] < window[1]


def test_sub_reference_rates_flow_just_above_the_static_stress(taichi_env, models):
    """Below edot0 = 1 the rate factor (1 + edot/edot0)^m lies between 1 and 2^m: the flow
    stress rises with the rate but never falls below the static stress (no rate softening),
    so the onset of the return map is continuous."""
    m = _ALUMINUM_PL["Plastic"]["m"]
    vm = [
        _update(taichi_env, models["powerlaw"], _uniaxial_rate(r), _ZERO, dt=0.01 / r)[_VM]
        for r in (1e-3, 1e-1, 0.5)
    ]
    assert vm[0] < vm[1] < vm[2]
    # The plastic rate is below the total rate r, so the rise is below ((1 + r)/(1 + 1e-3))^m.
    assert vm[2] / vm[0] < (1.5 / 1.001) ** m


def test_powerlawsimp_is_rate_independent(taichi_env, models):
    rates = [2.0, 200.0, 2.0e4]  # above edot0, where PowerLawModel is rate sensitive
    simp = [
        _update(taichi_env, models["powerlawsimp"], _uniaxial_rate(r), _ZERO, 0.01, dt=0.01 / r)[
            _VM
        ]
        for r in rates
    ]
    full = [
        _update(taichi_env, models["powerlaw"], _uniaxial_rate(r), _ZERO, dt=0.01 / r)[_VM]
        for r in rates
    ]
    assert (max(simp) - min(simp)) / simp[0] < 0.02
    assert (max(full) - min(full)) / full[0] > 0.05


def test_jc_thermal_softening_follows_homologous_temperature(taichi_env, models):
    temperatures = [293.0, 400.0, 600.0, 800.0, 1000.0, 1200.0]
    D = [0.01, -0.003, -0.003, 0, 0, 0]
    vm = [_update(taichi_env, models["jc"], D, _ZERO, 0.001, T)[_VM] for T in temperatures]
    assert np.all(np.diff(vm) < 0), vm
    # 1 - ((800 - 293) / (1793 - 293))^1.03 ~ 0.65
    assert 0.5 < vm[3] / vm[0] < 0.8
    assert vm[-1] / vm[0] < 0.5


@pytest.mark.parametrize(
    "name,D,index",
    [
        ("powerlaw", [0.01, -0.0003, -0.0003, 0, 0, 0], 6),
        ("voce", [0.01, -0.003, -0.003, 0, 0, 0], _VM),
    ],
)
def test_thermal_softening(taichi_env, models, name, D, index):
    cold = _update(taichi_env, models[name], D, _ZERO, temp=293.0)[index]
    hot = _update(taichi_env, models[name], D, _ZERO, temp=600.0)[index]
    assert hot < cold


def test_hardening_curves_are_monotone_and_voce_saturates(taichi_env, models):
    levels = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]
    D = [0.01, -0.003, -0.003, 0, 0, 0]
    curves = {
        name: [_update(taichi_env, models[name], D, _ZERO, p)[_VM] for p in levels]
        for name in ("jc", "powerlaw", "powerlawsimp", "voce")
    }
    # Saturating laws may plateau once the fixed trial stress falls below the yield stress.
    for name, curve in curves.items():
        assert np.all(np.diff(curve) >= -1e-6), name
        assert curve[-1] > curve[0], name
    slopes = np.diff(curves["voce"]) / np.diff(levels)
    assert np.all(np.diff(slopes) <= 1e-6)
    # JC: B * 0.1^n with B = 510 MPa, n = 0.26 -> about 230 MPa.
    assert curves["jc"][4] - curves["jc"][0] > 100e6


def test_plastic_work_heats_and_heat_softens(taichi_env, models):
    D = [1.0, -0.3, -0.3, 0, 0, 0]
    stress = [900e6, 0, 0, 0, 0, 0]
    cold = _update(taichi_env, models["jc"], D, stress, 0.05, 293.0, 0.01)
    hot = _update(taichi_env, models["jc"], D, stress, 0.05, 600.0, 0.01)
    assert 1.0 < cold[_TEMP] - 293.0 < 500.0
    assert hot[_TEMP] > 600.0
    assert hot[_VM] < cold[_VM]


def test_hydrostatic_loading_is_elastic(taichi_env, models):
    r = _update(taichi_env, models["jc"], [-0.001, -0.001, -0.001, 0, 0, 0], _ZERO)
    assert abs(r[_PEEQ]) < 1e-10


def test_pure_shear_yields(taichi_env, models):
    r = _update(taichi_env, models["jc"], [0, 0, 0, 0.005, 0, 0], [0, 0, 0, 500e6, 0, 0])
    assert np.isfinite(r[6 + 3])
    assert r[_PEEQ] > 1e-8


# (model, D, stress, dt, per-component sign, |sigma_11| bound)
_SIGN_CASES = {
    "uniaxial_tension": (
        "jc",
        [0.001, -0.0003, -0.0003, 0, 0, 0],
        [900e6, 0, 0, 0, 0, 0],
        1e-4,
        (1, None, None),
        1500e6,
    ),
    "uniaxial_compression": (
        "powerlaw",
        [-0.001, 0.0003, 0.0003, 0, 0, 0],
        _ZERO,
        1e-3,
        (-1, None, None),
        500e6,
    ),
    "biaxial_tension": ("jc", [0.001, 0.001, -0.002, 0, 0, 0], _ZERO, 1.0, (1, 1, -1), None),
    "triaxial_compression": (
        "voce",
        [-0.002, -0.001, -0.0005, 0, 0, 0],
        _ZERO,
        1e-3,
        (-1, -1, -1),
        None,
    ),
}


@pytest.mark.parametrize("case", list(_SIGN_CASES))
def test_normal_stress_signs_follow_loading(taichi_env, models, case):
    name, D, stress, dt, signs, bound = _SIGN_CASES[case]
    s = _update(taichi_env, models[name], D, stress, dt=dt)[_S]
    for component, sign in enumerate(signs):
        if sign is not None:
            assert np.sign(s[component]) == sign, s
    if bound is not None:
        assert abs(s[0]) < bound


def test_plastic_strain_increment_is_deviatoric(taichi_env, models):
    r = _update(
        taichi_env,
        models["cpp"],
        [0.01, -0.005, -0.005, 0, 0, 0],
        [350e6, 0, 0, 0, 0, 0],
        0.01,
        dt=1e-5,
    )
    assert abs(r[_TR_EPS_P]) < 1e-8


def test_tuple_interface_matches_struct_interface(taichi_env, models):
    model = models["cpp"]
    evp = taichi_env["EVP_Uni"]
    out = ti.field(ti.f64, shape=())

    @ti.kernel
    def run():
        D = ti.Vector([0.001, -0.0005, -0.0005, 0.0, 0.0, 0.0], ti.f64)
        stress = ti.Vector([200e6, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        s_leg, peeq_leg, _edot, _temp, _vm, _eps = model.Closest_Point_Projection(
            D, stress, 0.001, 293.0, 1e-6, 0.0, 0.0
        )
        res = model.Stress_Update(evp.make_stress_update_input(D, stress, 0.001, 293.0, 1e-6))
        diff = ti.abs(peeq_leg - res.peeq)
        for i in ti.static(range(6)):
            diff = ti.max(diff, ti.abs(s_leg[i] - res.stress[i]) / 1e6)
        out[None] = diff

    run()
    assert out[None] < 1e-10


@pytest.mark.parametrize(
    "flag,update,tangent,use_eos",
    [
        ("Closest_Point_Projection", "Closest_Point_Projection", "get_Cep_cpp", False),
        ("Cut_Plane_Visco", "Cut_Plane_Visco", "get_Cep_cut_plane", False),
        ("Closest_Point_Projection", "CPP_EOS", "get_Cep_cpp", True),
    ],
)
def test_legacy_module_binds_its_positional_aliases(taichi_env, flag, update, tangent, use_eos):
    material = {**_MILD_JC, "EOS": _GRUNEISEN} if use_eos else _MILD_JC
    eos = taichi_env["EOS_functions"](_GRUNEISEN, "Gruneisen", float_ti=ti.f64) if use_eos else None
    legacy = _explicit(
        taichi_env, "Legacy", _stress_model(taichi_env, material, "JohnsonCook", eos=eos), flag
    )
    assert legacy.Stress_Update.__func__ is getattr(legacy, update).__func__
    assert legacy.get_Cep.__func__ is getattr(legacy, tangent).__func__


def test_builder_routes_to_evp_uni_and_matches_direct_construction(taichi_env, models):
    built = taichi_env["build_material_objects"]([_MILD_JC])[7]
    assert built.__class__.__module__ == "ticonstit.EVP_Uni"
    direct = models["cpp"]
    out = ti.field(ti.f64, shape=())

    @ti.kernel
    def run():
        D = ti.Vector([0.001, -0.0005, -0.0005, 0.0, 0.0, 0.0], ti.f64)
        stress = ti.Vector([200e6, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        s_a, p_a, e_a, t_a, vm_a, eps_a = built.Closest_Point_Projection(
            D, stress, 0.001, 293.0, 1e-6, 0.0, 0.0
        )
        s_b, p_b, e_b, t_b, vm_b, eps_b = direct.Closest_Point_Projection(
            D, stress, 0.001, 293.0, 1e-6, 0.0, 0.0
        )
        diff = ti.max(ti.abs(p_a - p_b), ti.abs(e_a - e_b))
        diff = ti.max(diff, ti.max(ti.abs(t_a - t_b), ti.abs(vm_a - vm_b)))
        for i in ti.static(range(6)):
            diff = ti.max(diff, ti.max(ti.abs(s_a[i] - s_b[i]), ti.abs(eps_a[i] - eps_b[i])))
        out[None] = diff

    run()
    assert out[None] < 1e-12


# Rate-independent perfectly plastic JC (B = 0): the converged VM equals yield_scale * A.
_PERFECT_JC = {
    "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7800.0},
    "Plastic": {
        "A": 250.0e6,
        "B": 0.0,
        "n": 1.0,
        "C": 0.0,
        "edot0": 1.0,
        "m": 1.0,
        "T_ref": 293.0,
        "T_melt": 1800.0,
    },
    "Thermal": {"Cp": 450.0, "k": 50.0, "QT": 0.9, "alpha_T": 1.2e-5, "T_ref": 293.0},
}


@pytest.fixture(scope="module")
def perfect_model(taichi_env):
    return taichi_env["EVP_Uni"].constitutive_model(
        _stress_model(taichi_env, _PERFECT_JC, "JohnsonCook"),
        is_eng=2,
        Stress_Update_Flag="Closest_Point_Projection",
        Use_Is=False,
        do_rate=0,
        ti_type=ti.f64,
    )


def _perfect_vm(model, yield_scale):
    """Converged VM of one fully plastic uniaxial ``Closest_Point_Projection``."""
    out = ti.field(ti.f64, shape=())
    D = ti.Vector([0.05, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
    s0 = ti.Vector([0.0] * 6, ti.f64)

    if yield_scale is None:

        @ti.kernel
        def run():
            _stress, _peeq, _edot, _temp, vm, _dep = model.Closest_Point_Projection(
                D, s0, 0.0, 293.0, 1.0
            )
            out[None] = vm
    else:
        ys = float(yield_scale)

        @ti.kernel
        def run():
            _stress, _peeq, _edot, _temp, vm, _dep = model.Closest_Point_Projection(
                D, s0, 0.0, 293.0, 1.0, yield_scale=ys
            )
            out[None] = vm

    run()
    return float(out[None])


def test_yield_scale_default_is_noop(perfect_model):
    omitted = _perfect_vm(perfect_model, None)
    assert _perfect_vm(perfect_model, 1.0) == pytest.approx(omitted, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("ys", [0.5, 2.0])
def test_yield_scale_scales_yield_surface(perfect_model, ys):
    assert _perfect_vm(perfect_model, ys) == pytest.approx(ys * 250.0e6, rel=1e-8)


def _von_mises(s):
    dev = s[:3] - s[:3].sum() / 3.0
    return np.sqrt(1.5 * (np.sum(dev**2) + 2.0 * np.sum(s[3:] ** 2)))


def test_asb_damage_degrades_deviatoric_stress(taichi_env, models):
    D = [0.001, -0.0003, -0.0003, 0.002, 0, 0]
    stress = [500e6, 0, 0, 100e6, 0, 0]
    intact = _von_mises(_update(taichi_env, models["asb"], D, stress, 0.05, dt=1e-3)[_S])
    damaged = _von_mises(_update(taichi_env, models["asb"], D, stress, 0.05, dt=1e-3, d_s=0.5)[_S])
    assert (intact - damaged) / intact > 0.3


def test_asb_damage_is_monotone_and_full_damage_vanishes(taichi_env, models):
    model = models["asb"]
    D = [0.001, -0.0003, -0.0003, 0.001, 0, 0]
    stress = [700e6, 0, 0, 50e6, 0, 0]
    norms = [
        np.linalg.norm(_update(taichi_env, model, D, stress, 0.03, dt=1e-3, d_s=d)[_S])
        for d in (0.0, 0.2, 0.4, 0.6, 0.8)
    ]
    assert np.all(np.diff(norms) < 0), norms

    D = [0.001, -0.0003, -0.0003, 0, 0, 0]
    stress = [500e6, 0, 0, 0, 0, 0]
    vm0 = _update(taichi_env, model, D, stress, 0.01, dt=1e-3)[_VM]
    vm1 = _update(taichi_env, model, D, stress, 0.01, dt=1e-3, d_s=1.0)[_VM]
    assert np.isfinite(vm0) and np.isfinite(vm1)
    assert abs(vm1) < 0.1 * abs(vm0)


def test_coupled_damage_combines_shear_and_tensile_degradation(taichi_env, models):
    D = [0.001, -0.0003, -0.0003, 0.001, 0, 0]
    stress = [600e6, 0, 0, 50e6, 0, 0]

    def norm(d_s, d_t):
        r = _update(taichi_env, models["coupled"], D, stress, 0.02, dt=1e-3, d_s=d_s, d_t=d_t)
        return np.linalg.norm(r[_S])

    intact, asb, spall, both = norm(0, 0), norm(0.3, 0), norm(0, 0.3), norm(0.3, 0.3)
    assert asb < intact and spall < intact
    assert both < min(asb, spall)


def _eos_pressure(env, model, Jn, e, D=(-0.001, -0.001, -0.001, 0, 0, 0)):
    return _update(env, model, list(D), _ZERO, dt=1e-3, Jn=Jn, e=e)[_P_EOS]


def test_eos_pressure_rises_with_compression(taichi_env, models):
    model = models["eos"]
    p_tension = _eos_pressure(taichi_env, model, 1.05, 1000.0, D=(0.001, 0.001, 0.001, 0, 0, 0))
    p5 = _eos_pressure(taichi_env, model, 0.95, 1000.0)
    p10 = _eos_pressure(taichi_env, model, 0.90, 1000.0)
    p50 = _eos_pressure(taichi_env, model, 0.5, 10000.0)
    assert np.isfinite(p_tension) and np.isfinite(p50)
    assert p10 > p5
    assert p10 > 1e8
    assert p50 > 1e9


def test_eos_pressure_rises_with_internal_energy(taichi_env, models):
    p = [_eos_pressure(taichi_env, models["eos"], 0.95, e) for e in (1000.0, 10000.0, 50000.0)]
    assert p[2] > p[1] > p[0]


def test_eos_pressure_coexists_with_deviatoric_plasticity(taichi_env, models):
    r = _update(
        taichi_env,
        models["eos"],
        [-0.002, -0.002, -0.002, 0.02, 0, 0],
        [-100e6, -100e6, -100e6, 50e6, 0, 0],
        Jn=0.92,
        e=5000.0,
    )
    assert abs(r[_P_EOS]) > 1e7
    assert r[_PEEQ] > 1e-10
    assert np.isfinite(r[6])
