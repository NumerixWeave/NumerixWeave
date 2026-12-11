"""Porous hardening adapters at component level: the carrier-contract adapter (Johnson-Cook)
and the power-law adapter against closed forms and finite differences, and the factory's
carrier dispatch."""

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


def test_johnson_cook_adapter_uses_its_own_smooth_rate_factor_without_a_floor():
    adapter = spatial_porous_hardening(JohnsonCook(JC))
    assert isinstance(adapter, GeneralizedCarrierHardening)
    assert adapter.rate_floor == 0.0 and adapter.static_rate_factor == 1.0
    closed = laws.johnson_cook(**JC)
    edot0 = JC["edot0"]
    rates = (0.0, 0.3 * edot0, edot0, 7.0 * edot0, 2.5e2 * edot0)
    points = [(0.12, rate, 650.0, 0.9) for rate in rates]
    out = _run(adapter, points)
    for (a, rate, temperature, scale), row in zip(points, out, strict=True):
        R, H, Q, Ra, Hr, Qt = closed(a, rate, temperature)
        expected = [scale * R, H, Q, scale * Ra, Hr, Qt]
        np.testing.assert_allclose(row[:6], expected, rtol=1e-13, atol=1e-15)
        assert row[1] >= 1.0
        # The static strength is the eval_components product at zero rate, bit for bit.
        assert row[6] == out[0, 8]
    # Zero rate: factor exactly one, slope C / edot0 (finite, no floor needed).
    assert out[0, 1] == 1.0
    assert out[0, 4] == pytest.approx(JC["C"] / edot0, rel=1e-14)


@pytest.mark.parametrize("which", ["johnson_cook", "voce_power_law"])
def test_adapter_rate_factor_and_slope_match_finite_differences(which):
    """``H`` against its closed form and ``dH/drate`` against central differences of ``H`` at
    ``x = rate/edot0`` in {0, 1e-3, 1, 10, 1e4} (one-sided at zero)."""
    if which == "johnson_cook":
        adapter, edot0 = spatial_porous_hardening(JohnsonCook(JC)), JC["edot0"]
        closed = laws.johnson_cook(**JC)
    else:
        adapter, edot0 = spatial_porous_hardening(VoceHardeningModel(VOCE)), VOCE["edot0"]
        closed = laws.voce(**VOCE)
    xs = (0.0, 1e-3, 1.0, 10.0, 1e4)
    hs = [max(x, 1.0) * edot0 * 1e-6 for x in xs]
    points = []
    for x, h in zip(xs, hs, strict=True):
        rate = x * edot0
        points += [(0.05, rate, 400.0, 1.0), (0.05, rate + h, 400.0, 1.0)]
        points.append((0.05, rate - h if rate > 0.0 else rate, 400.0, 1.0))
    out = _run(adapter, points)
    for k, (x, h) in enumerate(zip(xs, hs, strict=True)):
        at, hi, lo = out[3 * k], out[3 * k + 1], out[3 * k + 2]
        rate = x * edot0
        assert at[1] == pytest.approx(closed(0.05, rate, 400.0)[1], rel=1e-14)
        assert at[4] == pytest.approx(closed(0.05, rate, 400.0)[4], rel=1e-13)
        width = h + (h if rate > 0.0 else 0.0)
        assert at[4] == pytest.approx((hi[1] - lo[1]) / width, rel=2e-6), x


def test_generic_adapter_tracks_the_power_law_adapter_for_a_voce_carrier():
    floor = 1.0e-7
    generic = GeneralizedCarrierHardening(VoceHardeningModel(VOCE), floor)
    power = GeneralizedPowerLawHardening(VoceHardeningModel(VOCE), rate_floor=floor)
    points = [(0.05, rate, 400.0, 1.0) for rate in (0.0, 0.5 * floor, floor, 3e-4, 2e-1)]
    a, b = _run(generic, points), _run(power, points)
    # Same law, different rounding of the rate factor's slope; the power-law adapter stays
    # in use for its three carriers so their results do not drift.
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


@ti.data_oriented
class _NegativeRateFactor:
    """A carrier whose rate factor is negative: the static strength would be negative."""

    float_ti = ti.f64

    @ti.func
    def eval_components(self, alpha, rate, temperature, yield_scale):
        one = ti.cast(1.0, ti.f64)
        return one, -one, one, ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)


def test_generic_adapter_refuses_a_vanishing_static_rate_factor_and_bad_floors():
    with pytest.raises(ValueError, match="finite and positive"):
        GeneralizedCarrierHardening(_NegativeRateFactor(), 0.0)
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
    assert spatial_porous_hardening(JohnsonCook(JC)).rate_floor == 0.0
    assert spatial_porous_hardening(JohnsonCook(JC), 1.0e-9).rate_floor == 1.0e-9
    with pytest.raises(TypeError, match="JohnsonCook carriers"):
        spatial_porous_hardening(PureElastic({}))
