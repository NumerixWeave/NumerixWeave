"""Gruneisen ``EOS_functions``: pressure sign, monotonicity, energy term and
finiteness, plus the reference volumetric tangent rho0 C0^2."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.EOS.EOS_functions import EOS_functions

_STEEL = {
    "rho0": 7800.0,  # kg/m^3
    "C0": 4570.0,  # m/s bulk sound speed
    "S1": 1.49,
    "S2": 0.0,
    "S3": 0.0,
    "Gamma0": 1.67,
    "a": 0.0,
    "PSH": 0.0,
}


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


@pytest.fixture
def eos_model():
    return EOS_functions(_STEEL, "Gruneisen", float_ti=ti.f64)


def _pressures(eos, cases):
    """Evaluate ``get_pressure(vol_strain, energy)`` for each case in one kernel."""
    n = len(cases)
    vs = ti.field(ti.f64, shape=n)
    en = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=n)
    vs.from_numpy(np.array([c[0] for c in cases], dtype=float))
    en.from_numpy(np.array([c[1] for c in cases], dtype=float))

    @ti.kernel
    def compute():
        for i in range(n):
            out[i] = eos.get_pressure(vs[i], en[i])

    compute()
    return out.to_numpy()


def test_invalid_eos_type_raises():
    with pytest.raises(ValueError, match="not recognized"):
        EOS_functions({}, "InvalidType")


def test_pressure_sign_and_monotonic_in_compression(eos_model):
    """Vol_strain = rho/rho0 - 1: zero at reference, > 0 compresses, < 0 is tension."""
    strains = [0.0, -0.05, 0.02, 0.04, 0.06, 0.08, 0.10]
    p = _pressures(eos_model, [(s, 0.0) for s in strains])
    assert abs(p[0]) < 1e-6
    assert p[1] < 0
    assert p[2] > 0
    assert np.all(np.diff(p[2:]) > 0)


def test_internal_energy_raises_pressure(eos_model):
    p = _pressures(eos_model, [(0.1, 0.0), (0.1, 1e6)])
    assert p[1] > p[0]


def test_small_compression_pressure_scales_with_rho0_C0_squared(eos_model):
    """P ~ rho0 C0^2 mu for small mu, within the nonlinearity of a 10% compression."""
    mu = 0.1
    (p,) = _pressures(eos_model, [(mu, 0.0)])
    ratio = p / (_STEEL["rho0"] * _STEEL["C0"] ** 2 * mu)
    assert 0.5 < ratio < 2.0


def test_pressure_is_finite_at_extremes(eos_model):
    p = _pressures(eos_model, [(1e-10, 0.0), (-0.3, 0.0), (0.0, 1e12)])
    assert np.all(np.isfinite(p))
    assert p[2] > 0  # high internal energy


@pytest.mark.parametrize(
    "params",
    [_STEEL, {"rho0": 8960.0, "C0": 3940.0, "S1": 1.489, "Gamma0": 1.99, "a": 0.47}],
    ids=["steel", "copper"],
)
def test_volumetric_tangent_reference_is_rho0_C0_squared(params):
    eos = EOS_functions(params, "Gruneisen", float_ti=ti.f64)
    result = eos.volumetric_tangent_reference()
    assert isinstance(result, float)
    assert np.isclose(result, params["rho0"] * params["C0"] ** 2, rtol=1e-12)


def _zhang_pressure(params, chi, energy):
    """Zhang 2023 eqs. 29-30 (LS-DYNA form, with the S2/S3 terms), written out independently."""
    rho0, c0, s1 = params["rho0"], params["C0"], params["S1"]
    s2, s3 = params.get("S2", 0.0), params.get("S3", 0.0)
    g0, a = params["Gamma0"], params.get("a", 0.0)
    if chi > 0.0:
        num = 1.0 + (1.0 - 0.5 * g0) * chi - 0.5 * a * chi * chi
        den = 1.0 - (s1 - 1.0) * chi - s2 * chi**2 / (chi + 1.0) - s3 * chi**3 / (chi + 1.0) ** 2
        beta = num / den**2
    else:
        beta = 1.0
    return beta * rho0 * c0 * c0 * chi + (g0 + a * chi) * energy


@pytest.mark.parametrize(
    "params",
    [
        {"rho0": 7900.0, "C0": 4570.0, "S1": 1.48, "Gamma0": 1.75, "a": 0.0},  # SS304L, Table 1
        {"rho0": 8960.0, "C0": 3940.0, "S1": 1.489, "Gamma0": 1.99, "a": 0.47},
        {"rho0": 2700.0, "C0": 5330.0, "S1": 1.34, "S2": 0.2, "S3": 0.05, "Gamma0": 2.0, "a": 0.4},
    ],
    ids=["ss304l", "copper_a", "s2_s3"],
)
def test_pressure_matches_zhang_eqs_29_30(params):
    """Closed form in tension and compression, with and without internal energy (rtol 1e-12)."""
    eos = EOS_functions(params, "Gruneisen", float_ti=ti.f64)
    cases = [(chi, e) for chi in (-0.04, -0.005, 0.0, 0.003, 0.03, 0.12) for e in (0.0, 3.0e8)]
    p = _pressures(eos, cases)
    ref = np.array([_zhang_pressure(params, chi, e) for chi, e in cases])
    np.testing.assert_allclose(p, ref, rtol=1e-12, atol=1e-6)


def test_tension_does_not_evaluate_inactive_compression_pole():
    params = {**_STEEL, "S1": -3.0}
    eos = EOS_functions(params, "Gruneisen", float_ti=ti.f64)
    cases = [(-0.25, 0.0), (-0.25, 1.0e6)]
    expected = [_zhang_pressure(params, chi, energy) for chi, energy in cases]
    np.testing.assert_allclose(_pressures(eos, cases), expected, rtol=1e-12, atol=1e-6)


@pytest.mark.parametrize(
    ("overrides", "cases", "expected"),
    [
        (
            {"S1": 300.0},
            [(1.0, 0.996), (0.996, 0.998), (1.0, 0.998), (1.0, 1.02)],
            [0, 0, 1, 1],
        ),
        ({"Gamma0": 600.0}, [(1.0, 0.996), (1.0, 0.998)], [0, 1]),
        ({"S1": 2.0}, [(1.0, 0.5)], [0]),
        ({"Gamma0": 4.0}, [(1.0, 0.5)], [0]),
        ({}, [(0.0, 1.0), (1.0, -1.0), (np.inf, 1.0), (1.0, np.nan)], [0, 0, 0, 0]),
        ({"S2": 0.2, "S3": 0.05}, [(1.0, 1.0)], [0]),
    ],
    ids=[
        "crossed_cold",
        "crossed_energy",
        "zero_cold",
        "zero_energy",
        "bad_volume",
        "higher_order",
    ],
)
def test_checked_full_energy_hugoniot(overrides, cases, expected):
    eos = EOS_functions({**_STEEL, **overrides}, "Gruneisen", energy="full", float_ti=ti.f64)

    @ti.kernel
    def check(old_J: ti.f64, J: ti.f64) -> ti.i32:
        return ti.cast(eos.full_energy_step_is_valid(old_J, J), ti.i32)

    assert [check(*case) for case in cases] == expected


def test_f64_pressure_with_f32_runtime_default():
    params = {**_STEEL, "rho0": 1024.0, "C0": 4096.0, "S1": 1.5, "Gamma0": 1.75, "a": 0.25}
    cases = [(0.125, 0.0), (0.125, 1.0e6), (-0.125, 1.0e6)]
    expected = [_zhang_pressure(params, chi, energy) for chi, energy in cases]
    gc.collect()
    ti.init(default_fp=ti.f32, arch=ti.cpu)
    try:
        eos = EOS_functions(params, "Gruneisen", float_ti=ti.f64)
        np.testing.assert_allclose(_pressures(eos, cases), expected, rtol=1e-12, atol=1e-6)
    finally:
        gc.collect()
        ti.init(default_fp=ti.f64, arch=ti.cpu)
