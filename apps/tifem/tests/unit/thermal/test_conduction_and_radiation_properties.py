"""FourierConduction tabulated k(T) and RadiationProperties flux / linearised coefficient."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.Thermal import FourierConduction, RadiationProperties
from tifem.bc_loads.radiation import STEFAN_BOLTZMANN

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_SIGMA_CODATA_2018 = 5.670374419e-8


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)


def _conductivity_probe(thermal):
    @ti.kernel
    def get_k(T: ti.f64) -> ti.f64:
        return thermal.get_conductivity(0, T)

    return get_k


def test_tabulated_conductivity_interpolates_linearly():
    thermal = FourierConduction(nphases=1, max_table_entries=10)
    T_vals = np.linspace(200, 800, 10)
    thermal.set_conductivity_table(0, T_vals, 100 - 0.05 * T_vals)
    get_k = _conductivity_probe(thermal)

    for T in [200.0, 250.0, 450.0, 750.0, 800.0]:
        assert get_k(T) == pytest.approx(100 - 0.05 * T, rel=1e-6)


def test_properties_from_dict_constant_and_tabulated():
    thermal = FourierConduction(nphases=1)
    thermal.set_properties_from_dict(0, {"k": 45.0, "rho": 8000.0, "Cp": 450.0})
    assert thermal.conductivity[0] == pytest.approx(45.0, abs=1e-10)
    assert _conductivity_probe(thermal)(500.0) == pytest.approx(45.0, abs=1e-10)

    thermal.set_properties_from_dict(
        0,
        {"k": {"T": [200, 400, 600], "values": [50, 48, 45]}, "rho": 8000.0, "Cp": 450.0},
    )
    get_k = _conductivity_probe(thermal)
    assert get_k(200.0) == pytest.approx(50.0, abs=0.1)
    assert get_k(300.0) == pytest.approx(49.0, abs=0.1)


def test_stefan_boltzmann_constant_is_codata_2018():
    assert abs(STEFAN_BOLTZMANN - _SIGMA_CODATA_2018) < 1e-15


def test_radiation_flux_is_stefan_boltzmann_law():
    rad = RadiationProperties(n_faces=1)
    rad.set_uniform_properties(emissivity=0.8, T_ambient=300.0, view_factor=1.0)

    @ti.kernel
    def flux(T: ti.f64) -> ti.f64:
        return rad.radiation_flux(0, T)

    assert abs(flux(300.0)) < 1e-6
    expected = 0.8 * _SIGMA_CODATA_2018 * (500.0**4 - 300.0**4)
    assert flux(500.0) == pytest.approx(expected, rel=1e-6)


def test_radiation_linearised_coefficient():
    rad = RadiationProperties(n_faces=1)
    rad.set_uniform_properties(emissivity=0.8, T_ambient=300.0, view_factor=1.0)

    @ti.kernel
    def h_rad(T: ti.f64) -> ti.f64:
        return rad.radiation_linearized_coeff(0, T)

    assert h_rad(400.0) == pytest.approx(4.0 * 0.8 * _SIGMA_CODATA_2018 * 400.0**3, rel=1e-6)
