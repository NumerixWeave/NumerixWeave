"""Porous hardening adapters at component level: the carrier-contract adapter (Johnson-Cook
with its reference-rate floor) against closed forms, and the factory's carrier dispatch."""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers import hardening_laws as laws

from ticonstit.bricks.behaviour_factory import spatial_porous_hardening
from ticonstit.GTN.generalized_palette import (
    GeneralizedCarrierHardening,
    GeneralizedPowerLawHardening,
)
from ticonstit.Stress_models.PlasticityModels import (
    JohnsonCook,
    PowerLawModel,
    PowerLawSimp,
    PureElastic,
    VoceHardeningModel,
)

JC = {
    "A": 300.0,
    "B": 250.0,
    "n": 0.4,
    "C": 0.03,
    "edot0": 1.0e-3,
    "m": 1.1,
    "T_ref": 293.0,
    "T_melt": 1700.0,
}
VOCE = {
    "sigma0": 300.0,
    "Q_inf": 150.0,
    "b": 8.0,
    "edot0": 1.0e-3,
    "m": 0.03,
    "alpha": 5.0e-4,
    "T_ref": 293.0,
}


@pytest.fixture(autouse=True)
def runtime():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False)
    yield
    gc.collect()
    ti.reset()


@ti.kernel
def evaluate(
    hardening: ti.template(),
    points: ti.types.ndarray(dtype=ti.f64, ndim=2),
    out: ti.types.ndarray(dtype=ti.f64, ndim=2),
):
    for k in range(points.shape[0]):
        a, rate, temperature, scale = points[k, 0], points[k, 1], points[k, 2], points[k, 3]
        R, H, Q, Ra, Hr, Qt = hardening.eval_components(a, rate, temperature, scale)
        S0, S0a = hardening.static_yield(a, temperature, scale)
        out[k, 0], out[k, 1], out[k, 2] = R, H, Q
        out[k, 3], out[k, 4], out[k, 5] = Ra, Hr, Qt
        out[k, 6], out[k, 7], out[k, 8] = S0, S0a, (R * H) * Q


def _run(hardening, points):
    points = np.asarray(points, dtype=np.float64)
    out = np.zeros((len(points), 9))
    evaluate(hardening, points, out)
    return out


def test_johnson_cook_adapter_uses_its_own_log_rate_with_the_reference_rate_floor():
    adapter = spatial_porous_hardening(JohnsonCook(JC))
    assert isinstance(adapter, GeneralizedCarrierHardening)
    assert adapter.rate_floor == JC["edot0"] and adapter.static_rate_factor == 1.0
    closed = laws.johnson_cook(**JC)
    edot0 = JC["edot0"]
    rates = (0.0, 0.3 * edot0, edot0, 7.0 * edot0, 2.5e2 * edot0)
    points = [(0.12, rate, 650.0, 0.9) for rate in rates]
    out = _run(adapter, points)
    for (a, rate, temperature, scale), row in zip(points, out, strict=True):
        R, H, Q, Ra, Hr, Qt = closed(a, max(rate, edot0), temperature)
        if rate < edot0:
            Hr = 0.0
        expected = [scale * R, H, Q, scale * Ra, Hr, Qt]
        np.testing.assert_allclose(row[:6], expected, rtol=1e-13, atol=1e-15)
        # Below the reference rate the factor is exactly one: no rate effect, never below.
        assert row[1] >= 1.0
        if rate <= edot0:
            assert row[1] == 1.0
        # The static strength is the eval_components product at zero rate, bit for bit.
        assert row[6] == out[0, 8]
    # The right derivative at the floor, zero just below it.
    assert out[2, 4] == pytest.approx(JC["C"] / edot0, rel=1e-14) and out[1, 4] == 0.0


def test_generic_adapter_tracks_the_power_law_adapter_for_a_voce_carrier():
    floor = 1.0e-7
    generic = GeneralizedCarrierHardening(VoceHardeningModel(VOCE), floor)
    power = GeneralizedPowerLawHardening(VoceHardeningModel(VOCE), rate_floor=floor)
    points = [(0.05, rate, 400.0, 1.0) for rate in (0.0, 0.5 * floor, floor, 3e-4, 2e-1)]
    a, b = _run(generic, points), _run(power, points)
    # Same law, different rounding of the rate factor's slope; the power-law adapter stays
    # in use for its three carriers so their results do not drift.
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def test_generic_adapter_refuses_a_vanishing_static_rate_factor_and_bad_floors():
    with pytest.raises(ValueError, match="finite and positive"):
        # 1 + C ln(floor/edot0) < 0: the static strength would be negative.
        GeneralizedCarrierHardening(JohnsonCook(dict(JC, C=0.5)), 1.0e-3 * JC["edot0"])
    for floor in (-1.0, float("nan"), True):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            GeneralizedCarrierHardening(JohnsonCook(JC), floor)
    with pytest.raises(TypeError, match="eval_components"):
        GeneralizedCarrierHardening(object(), 0.0)


def test_factory_dispatch_keeps_power_law_carriers_and_refuses_unknown_ones():
    power = {
        "sigma0": 300.0,
        "eps0": 0.02,
        "n": 0.2,
        "edot0": 0.002,
        "m": 0.04,
        "k": 1.5,
        "T_melt": 1200.0,
    }
    simp = {"sigma0": 320.0, "K": 200.0, "n": 0.5, "p0": 0.01}
    for carrier in (VoceHardeningModel(VOCE), PowerLawModel(power), PowerLawSimp(simp)):
        assert type(spatial_porous_hardening(carrier)) is GeneralizedPowerLawHardening
    assert spatial_porous_hardening(JohnsonCook(JC), JC["edot0"]).rate_floor == JC["edot0"]
    with pytest.raises(ValueError, match="reference rate edot0"):
        spatial_porous_hardening(JohnsonCook(JC), 1.0e-9)
    with pytest.raises(TypeError, match="JohnsonCook carriers"):
        spatial_porous_hardening(PureElastic({}))
