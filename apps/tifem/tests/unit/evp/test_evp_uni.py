"""EVP_Uni stress-update inputs and Johnson-Cook return mapping on a single point.

``make_stress_update_input*`` carry their arguments into the input struct;
``Stress_Update`` (closest-point projection and cut-plane) returns admissible
states and matches the legacy tuple interface.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


@pytest.fixture(scope="module")
def taichi_env():
    """Provide EVP_Uni module imports for a freshly initialized Taichi runtime."""
    from ticonstit import EVP_Uni as evp_module
    from ticonstit.Stress_models import SM_factory as sm_module

    yield {"EVP_Uni": evp_module, "SM_factory": sm_module}


@pytest.fixture
def simple_material_dict():
    """Create a simple Johnson-Cook material dictionary for testing."""
    return {
        "id": "test_material",
        "type": "JohnsonCook",
        "Elastic": {
            "E": 210e9,  # 210 GPa
            "nu": 0.3,
            "rho": 7800,  # kg/m^3
        },
        "Thermal": {
            "thermal_expansion": 12e-6,
            "specific_heat": 450.0,
            "QT_factor": 0.9,
            "k": 50.0,
        },
        "Plastic": {
            "A": 350e6,  # Pa
            "B": 275e6,  # Pa
            "n": 0.36,
            "C": 0.022,
            "edot0": 1.0,
            "m": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
    }


@pytest.fixture
def simple_stress_model(taichi_env, simple_material_dict):
    """Create a StressModel without EOS for testing."""
    SM_factory = taichi_env["SM_factory"]
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    return SM_factory.StressModel(
        simple_material_dict,
        ElasticIsotropic,
        ThermalIsotropic,
        JohnsonCook,
        PF_model=None,
        EOS=None,
        ti_type=ti.f64,
    )


@pytest.fixture
def cpp_constitutive(taichi_env, simple_stress_model):
    """Create a constitutive model with CPP stress update (no EOS)."""
    EVP_Uni = taichi_env["EVP_Uni"]
    return EVP_Uni.constitutive_model(
        simple_stress_model,
        is_eng=2,
        Stress_Update_Flag="Closest_Point_Projection",
        Use_Is=False,
        do_rate=1,
        ti_type=ti.f64,
    )


@pytest.fixture
def cut_plane_constitutive(taichi_env, simple_stress_model):
    """Create a constitutive model with Cut_Plane_Visco stress update."""
    EVP_Uni = taichi_env["EVP_Uni"]
    return EVP_Uni.constitutive_model(
        simple_stress_model,
        is_eng=2,
        Stress_Update_Flag="Cut_Plane_Visco",
        Use_Is=False,
        do_rate=1,
        ti_type=ti.f64,
    )


@ti.func
def _zero6():
    return ti.Vector([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)


def test_input_defaults_to_undamaged_volume_preserving_state(taichi_env):
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def read() -> ti.types.vector(2, ti.f64):
        inp = EVP_Uni.make_stress_update_input(_zero6(), _zero6(), 0.0, 293.0, 1e-6)
        return ti.Vector([inp.Jn, inp.d_s], ti.f64)

    jn, d_s = read().to_numpy()
    assert jn == pytest.approx(1.0, abs=1e-12)
    assert d_s == pytest.approx(0.0, abs=1e-12)


def test_input_with_pf_carries_damage_pair(taichi_env):
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def read(d_s: ti.f64, d_t: ti.f64) -> ti.types.vector(2, ti.f64):
        inp = EVP_Uni.make_stress_update_input_with_pf(
            _zero6(), _zero6(), 0.0, 293.0, 1e-6, d_s, d_t
        )
        return ti.Vector([inp.d_s, inp.d_t], ti.f64)

    np.testing.assert_allclose(read(0.3, 0.7).to_numpy(), [0.3, 0.7], atol=1e-12)


def test_input_with_eos_carries_volume_ratio_and_energy(taichi_env):
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def read(jn: ti.f64, energy: ti.f64) -> ti.types.vector(2, ti.f64):
        inp = EVP_Uni.make_stress_update_input_with_eos(
            _zero6(), _zero6(), 0.0, 293.0, 1e-6, 0.0, 0.0, jn, energy, 0.0
        )
        return ti.Vector([inp.Jn, inp.int_energy], ti.f64)

    np.testing.assert_allclose(read(0.95, 5000.0).to_numpy(), [0.95, 5000.0], atol=1e-12)


def test_closest_point_projection_plastic_step_is_admissible(taichi_env, cpp_constitutive):
    """Large deviatoric step: bounded von Mises, non-negative PEEQ and T, isochoric flow."""
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def run() -> ti.types.vector(4, ti.f64):
        D = ti.Vector([0.01, -0.005, -0.005, 0.0, 0.0, 0.0], ti.f64)
        stress = ti.Vector([350e6, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        inp = EVP_Uni.make_stress_update_input(D, stress, 0.01, 293.0, 1e-5)
        out = cpp_constitutive.Stress_Update(inp)
        eps_p = out.plastic_strain_inc
        return ti.Vector([out.VM, out.peeq, out.El_Temp, eps_p[0] + eps_p[1] + eps_p[2]], ti.f64)

    vm, peeq, temp, trace_eps_p = run().to_numpy()
    assert 0.0 < vm < 2e9
    assert peeq >= 0.0
    assert temp >= 0.0
    assert abs(trace_eps_p) < 1e-8


def test_cut_plane_returns_finite_stress(taichi_env, cut_plane_constitutive):
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def run() -> ti.types.vector(6, ti.f64):
        D = ti.Vector([0.001, -0.0005, -0.0005, 0.0, 0.0, 0.0], ti.f64)
        stress = ti.Vector([200e6, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        inp = EVP_Uni.make_stress_update_input(D, stress, 0.001, 293.0, 1e-6)
        return cut_plane_constitutive.Stress_Update(inp).stress

    assert np.all(np.isfinite(run().to_numpy()))


def test_legacy_tuple_interface_matches_stress_update(taichi_env, cpp_constitutive):
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def run() -> ti.types.vector(7, ti.f64):
        D = ti.Vector([0.001, -0.0005, -0.0005, 0.0, 0.0, 0.0], ti.f64)
        stress = ti.Vector([200e6, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        stress_leg, peeq_leg, _edot, _temp, _vm, _eps_p = cpp_constitutive.Closest_Point_Projection(
            D, stress, 0.001, 293.0, 1e-6, 0.0, 0.0
        )
        inp = EVP_Uni.make_stress_update_input(D, stress, 0.001, 293.0, 1e-6)
        out = cpp_constitutive.Stress_Update(inp)
        diff = stress_leg - out.stress
        return ti.Vector(
            [diff[0], diff[1], diff[2], diff[3], diff[4], diff[5], peeq_leg - out.peeq],
            ti.f64,
        )

    np.testing.assert_allclose(run().to_numpy(), 0.0, atol=1e-10)


def test_zero_strain_rate_keeps_stress_finite(taichi_env, cpp_constitutive):
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def run() -> ti.types.vector(6, ti.f64):
        stress = ti.Vector([100e6, 50e6, 50e6, 0.0, 0.0, 0.0], ti.f64)
        inp = EVP_Uni.make_stress_update_input(_zero6(), stress, 0.0, 293.0, 1e-6)
        return cpp_constitutive.Stress_Update(inp).stress

    assert np.all(np.isfinite(run().to_numpy()))


def test_pure_shear_keeps_shear_component(taichi_env, cpp_constitutive):
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def run() -> ti.types.vector(6, ti.f64):
        D = ti.Vector([0.0, 0.0, 0.0, 0.01, 0.0, 0.0], ti.f64)
        stress = ti.Vector([0.0, 0.0, 0.0, 100e6, 0.0, 0.0], ti.f64)
        inp = EVP_Uni.make_stress_update_input(D, stress, 0.001, 293.0, 1e-5)
        return cpp_constitutive.Stress_Update(inp).stress

    assert abs(run().to_numpy()[3]) > 0


def test_hydrostatic_compression_does_not_yield(taichi_env, cpp_constitutive):
    EVP_Uni = taichi_env["EVP_Uni"]

    @ti.kernel
    def run() -> ti.f64:
        D = ti.Vector([-0.001, -0.001, -0.001, 0.0, 0.0, 0.0], ti.f64)
        inp = EVP_Uni.make_stress_update_input(D, _zero6(), 0.0, 293.0, 1e-6)
        return cpp_constitutive.Stress_Update(inp).peeq

    assert run() < 1e-10
