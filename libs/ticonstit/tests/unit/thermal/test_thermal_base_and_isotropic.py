"""``ThermalBase`` (multi-phase thermal properties, setters, ``@ti.func`` getters,
per-material relaxation time) and ``ThermalIsotropic`` (single-material getters)."""

import gc

import numpy as np
import pytest
import taichi as ti


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic
    from ticonstit.Thermal.ThermalBase import ThermalBase

    yield {"ThermalBase": ThermalBase, "ThermalIsotropic": ThermalIsotropic}
    gc.collect()
    ti.reset()


# ---------------------------------------------------------------------------
# ThermalBase
# ---------------------------------------------------------------------------
def test_base_rejects_non_positive_nphases(taichi_env):
    ThermalBase = taichi_env["ThermalBase"]
    for n in (0, -1):
        with pytest.raises(ValueError, match="nphases must be positive"):
            ThermalBase(nphases=n)


def test_base_set_properties_updates_phase_and_heat_capacity(taichi_env):
    thermal = taichi_env["ThermalBase"](nphases=2)
    thermal.set_properties(mat_id=0, k=400.0, rho=8960.0, Cp=385.0)
    assert abs(thermal.conductivity[0] - 400.0) < 1e-10
    assert abs(thermal.density[0] - 8960.0) < 1e-10
    assert abs(thermal.specific_heat[0] - 385.0) < 1e-10
    assert abs(thermal.heat_capacity[0] - 8960.0 * 385.0) < 1e-10


def test_base_set_properties_rejects_bad_mat_id(taichi_env):
    thermal = taichi_env["ThermalBase"](nphases=2)
    for mat_id in (2, -1):
        with pytest.raises(IndexError):
            thermal.set_properties(mat_id=mat_id, k=50.0, rho=7800.0, Cp=500.0)


def test_base_set_properties_rejects_non_positive_values(taichi_env):
    thermal = taichi_env["ThermalBase"](nphases=1)
    with pytest.raises(ValueError, match="must be positive"):
        thermal.set_properties(mat_id=0, k=-50.0, rho=7800.0, Cp=500.0)
    with pytest.raises(ValueError, match="must be positive"):
        thermal.set_properties(mat_id=0, k=50.0, rho=0.0, Cp=500.0)


def test_base_set_properties_from_dict_including_tau(taichi_env):
    thermal = taichi_env["ThermalBase"](nphases=1)
    thermal.set_properties_from_dict(
        0, {"k": 200.0, "rho": 2700.0, "Cp": 900.0, "tau_relaxation": 3.0e-9}
    )
    assert abs(thermal.conductivity[0] - 200.0) < 1e-10
    assert abs(thermal.density[0] - 2700.0) < 1e-10
    assert abs(thermal.specific_heat[0] - 900.0) < 1e-10
    assert abs(float(thermal.tau_relaxation[0]) - 3.0e-9) < 1e-20


def test_base_set_properties_from_dict_accepts_long_key_names(taichi_env):
    thermal = taichi_env["ThermalBase"](nphases=1)
    thermal.set_properties_from_dict(
        0, {"conductivity": 200.0, "density": 2700.0, "specific_heat": 900.0}
    )
    assert abs(thermal.conductivity[0] - 200.0) < 1e-10
    assert abs(thermal.density[0] - 2700.0) < 1e-10


def test_base_set_properties_from_numpy_recomputes_heat_capacity(taichi_env):
    thermal = taichi_env["ThermalBase"](nphases=3)
    k_arr = np.array([400.0, 200.0, 50.0])
    rho_arr = np.array([8960.0, 2700.0, 7800.0])
    Cp_arr = np.array([385.0, 900.0, 500.0])
    thermal.set_properties_from_numpy(conductivity=k_arr, density=rho_arr, specific_heat=Cp_arr)
    np.testing.assert_allclose(thermal.conductivity.to_numpy(), k_arr, rtol=1e-10)
    np.testing.assert_allclose(thermal.density.to_numpy(), rho_arr, rtol=1e-10)
    np.testing.assert_allclose(thermal.specific_heat.to_numpy(), Cp_arr, rtol=1e-10)
    np.testing.assert_allclose(thermal.heat_capacity.to_numpy(), rho_arr * Cp_arr, rtol=1e-10)


def test_base_device_getters_are_per_phase_and_temperature_independent(taichi_env):
    thermal = taichi_env["ThermalBase"](nphases=2)
    thermal.set_properties(0, k=400.0, rho=8960.0, Cp=385.0)
    thermal.set_properties(1, k=50.0, rho=7800.0, Cp=500.0)
    out = ti.field(ti.f64, shape=(2, 5))
    out_T = ti.field(ti.f64, shape=3)

    @ti.kernel
    def read():
        for m in ti.static(range(2)):
            out[m, 0] = thermal.get_conductivity(m, 300.0)
            out[m, 1] = thermal.get_density(m, 300.0)
            out[m, 2] = thermal.get_specific_heat(m, 300.0)
            out[m, 3] = thermal.get_heat_capacity(m, 300.0)
            out[m, 4] = thermal.get_thermal_diffusivity(m, 300.0)
        out_T[0] = thermal.get_conductivity(1, 100.0)
        out_T[1] = thermal.get_conductivity(1, 500.0)
        out_T[2] = thermal.get_conductivity(1, 1000.0)

    read()
    got = out.to_numpy()
    for m, (k, rho, Cp) in enumerate(((400.0, 8960.0, 385.0), (50.0, 7800.0, 500.0))):
        np.testing.assert_allclose(got[m], [k, rho, Cp, rho * Cp, k / (rho * Cp)], rtol=1e-10)
    np.testing.assert_allclose(out_T.to_numpy(), 50.0, rtol=0, atol=1e-10)


def test_base_get_properties_numpy(taichi_env):
    thermal = taichi_env["ThermalBase"](nphases=2)
    thermal.set_properties(0, k=400.0, rho=8960.0, Cp=385.0)
    thermal.set_properties(1, k=50.0, rho=7800.0, Cp=500.0)
    props = thermal.get_properties_numpy()
    assert {"conductivity", "density", "specific_heat", "heat_capacity"} <= set(props)
    np.testing.assert_allclose(props["conductivity"], [400.0, 50.0])
    np.testing.assert_allclose(props["density"], [8960.0, 7800.0])


def test_base_tau_relaxation_is_per_material(taichi_env):
    """A single global tau (ignoring mat_id) would collapse the distinct values."""
    thermal = taichi_env["ThermalBase"](nphases=3)
    thermal.tau_relaxation[0] = 1.0e-9
    thermal.tau_relaxation[1] = 2.0e-8
    thermal.tau_relaxation[2] = 0.0
    out = ti.field(ti.f64, shape=3)

    @ti.kernel
    def read():
        for i in range(3):
            out[i] = thermal.get_tau_relaxation(i)

    read()
    vals = out.to_numpy()
    assert abs(vals[0] - 1.0e-9) < 1e-20
    assert abs(vals[1] - 2.0e-8) < 1e-20
    assert vals[2] == 0.0


# ---------------------------------------------------------------------------
# ThermalIsotropic
# ---------------------------------------------------------------------------
def test_isotropic_reads_params_and_alternate_k_key(taichi_env):
    ThermalIsotropic = taichi_env["ThermalIsotropic"]
    thermal = ThermalIsotropic(
        {
            "thermal_expansion": 1.2e-5,
            "specific_heat": 500.0,
            "QT_factor": 0.9,
            "thermal_conductivity": 50.0,
        }
    )
    assert abs(thermal.alpha_T - 1.2e-5) < 1e-15
    assert abs(thermal.Cp - 500.0) < 1e-10
    assert abs(thermal.QT - 0.9) < 1e-10
    assert abs(thermal.k - 50.0) < 1e-10
    assert abs(ThermalIsotropic({"k": 100.0}).k - 100.0) < 1e-10


def test_isotropic_device_getters(taichi_env):
    thermal = taichi_env["ThermalIsotropic"](
        {
            "thermal_expansion": 1.2e-5,
            "specific_heat": 500.0,
            "QT_factor": 0.9,
            "thermal_conductivity": 50.0,
        }
    )
    out = ti.field(ti.f64, shape=4)

    @ti.kernel
    def read():
        out[0] = thermal.get_conductivity(300.0)
        out[1] = thermal.get_specific_heat(300.0)
        out[2] = thermal.get_alpha_T()
        out[3] = thermal.get_QT()

    read()
    np.testing.assert_allclose(out.to_numpy(), [50.0, 500.0, 1.2e-5, 0.9], rtol=1e-12)
