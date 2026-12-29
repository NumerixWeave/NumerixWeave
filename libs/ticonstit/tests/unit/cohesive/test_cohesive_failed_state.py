"""``CohesiveLaw.update`` at a point that starts failed (``damage_in = 1``).

Damage is the law's state, so committed damage 1 is all a pre-existing crack needs: at every
mode mix and opening the point carries no shear and no tension and keeps the normal penalty in
compression, with the matching tangent. With ``eta_visc > 0`` the backward-Euler step from
``d_n = 1`` stays at 1 and its tangent is the failed one, for any time increment. The opening
history ``delta_max_in`` plays no part; it is only carried to ``delta_max_out``.
"""

import gc
import math

import pytest
import taichi as ti

# K_n != K_s and G_Ic != G_IIc in every set; the last two reach their largest final opening at
# a pure mode.
_PARAMS = {
    "general": {
        "sigma_n": 30.0e6,
        "sigma_s": 60.0e6,
        "G_Ic": 280.0,
        "G_IIc": 800.0,
        "K_n": 1.0e14,
        "K_s": 4.0e13,
    },
    "largest_at_mode_I": {
        "sigma_n": 30.0e6,
        "sigma_s": 90.0e6,
        "G_Ic": 800.0,
        "G_IIc": 280.0,
        "K_n": 5.0e13,
        "K_s": 1.0e14,
    },
    "largest_at_mode_II": {
        "sigma_n": 60.0e6,
        "sigma_s": 20.0e6,
        "G_Ic": 280.0,
        "G_IIc": 800.0,
        "K_n": 1.0e14,
        "K_s": 5.0e13,
    },
}
_BK_ETA = 1.45
_MODE_MIXES = (0.0, 0.25, 0.5, 0.75, 1.0)
_CASES = [(name, law_kind) for name in _PARAMS for law_kind in ("bk", "bilinear")]

# Output slots of the driver.
_TN, _TS, _DAMAGE, _DELTA_MAX, _DTN_DN, _DTN_DS, _DTS_DN, _DTS_DS = range(8)


def _law(name, law_kind, *, eta_visc=0.0, ti_type=ti.f64):
    from ticonstit.Cohesive import CohesiveLaw

    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    params = {**_PARAMS[name], "bk_eta": _BK_ETA, "eta_visc": eta_visc}
    return CohesiveLaw(params=params, law_kind=law_kind, ti_type=ti_type), params


def _driver(law):
    """``run(delta_n, delta_s, delta_max_in, damage_in, dt)`` returns the eight outputs."""
    from ticonstit.Cohesive import CohesiveInput

    out = ti.field(ti.f64, shape=(8,))

    @ti.kernel
    def launch(
        delta_n: ti.f64, delta_s: ti.f64, delta_max_in: ti.f64, damage_in: ti.f64, dt: ti.f64
    ):
        inp = CohesiveInput(
            delta_n=delta_n,
            delta_s=delta_s,
            delta_max_in=delta_max_in,
            damage_in=damage_in,
            dt=dt,
            eta=0.0,
        )
        res = law.update(inp)
        out[_TN] = res.T_n
        out[_TS] = res.T_s
        out[_DAMAGE] = res.damage_out
        out[_DELTA_MAX] = res.delta_max_out
        out[_DTN_DN] = res.dTn_dn
        out[_DTN_DS] = res.dTn_ds
        out[_DTS_DN] = res.dTs_dn
        out[_DTS_DS] = res.dTs_ds

    def run(delta_n, delta_s, delta_max_in, damage_in, dt=0.0):
        launch(delta_n, delta_s, delta_max_in, damage_in, dt)
        return out.to_numpy()

    return run


def _onset_opening(p, B):
    delta_n0 = p["sigma_n"] / p["K_n"]
    delta_s0 = p["sigma_s"] / p["K_s"]
    return math.sqrt(1.0 / ((1.0 - B) / delta_n0**2 + B / delta_s0**2))


def _assert_failed_in_opening(out, opening_n, where):
    assert out[_DAMAGE] == 1.0, where
    assert out[_TN] == 0.0, where
    assert out[_TS] == 0.0, where
    # No stiffness is left in shear, nor in tension where the point is open.
    assert out[_DTS_DS] == 0.0, where
    assert out[_DTN_DS] == 0.0, where
    assert out[_DTS_DN] == 0.0, where
    if opening_n > 0.0:
        assert out[_DTN_DN] == 0.0, where


@pytest.mark.parametrize(("name", "law_kind"), _CASES)
def test_failed_point_is_traction_free_in_opening_at_every_mode_mix(name, law_kind):
    """Opening along a fixed mode mix, from below onset to far past the final opening."""
    law, p = _law(name, law_kind)
    run = _driver(law)

    for B in _MODE_MIXES:
        un, us = math.sqrt(1.0 - B), math.sqrt(B)
        onset = _onset_opening(p, B)
        for opening in (0.1 * onset, onset, 10.0 * onset, 1.0e4 * onset):
            out = run(opening * un, opening * us, 0.0, 1.0)
            where = f"B={B}, opening={opening}"
            _assert_failed_in_opening(out, opening * un, where)
            assert out[_DELTA_MAX] == pytest.approx(opening, rel=1.0e-10), where


@pytest.mark.parametrize(("name", "law_kind"), _CASES)
def test_failed_point_keeps_the_normal_penalty_in_compression(name, law_kind):
    law, p = _law(name, law_kind)
    run = _driver(law)
    closing = -2.0 * p["sigma_n"] / p["K_n"]

    for slip in (0.0, 0.5 * p["sigma_s"] / p["K_s"], 1.0e3 * p["sigma_s"] / p["K_s"]):
        out = run(closing, slip, 0.0, 1.0)
        assert out[_DAMAGE] == 1.0, slip
        assert out[_TN] == pytest.approx(p["K_n"] * closing, rel=1.0e-10), slip
        assert out[_TS] == 0.0, slip
        assert out[_DTN_DN] == pytest.approx(p["K_n"], rel=1.0e-10), slip
        assert out[_DTS_DS] == 0.0, slip
        assert out[_DTN_DS] == 0.0, slip
        assert out[_DTS_DN] == 0.0, slip


@pytest.mark.parametrize(("name", "law_kind"), _CASES)
def test_opening_history_does_not_decide_the_failed_state(name, law_kind):
    """``delta_max_in`` is an output only: it neither fails an intact point nor heals one."""
    law, p = _law(name, law_kind)
    run = _driver(law)
    huge_history = 1.0e6 * max(_onset_opening(p, B) for B in _MODE_MIXES)

    for B in _MODE_MIXES:
        un, us = math.sqrt(1.0 - B), math.sqrt(B)
        opening = 0.5 * _onset_opening(p, B)
        intact = run(opening * un, opening * us, huge_history, 0.0)
        assert intact[_DAMAGE] == 0.0, B
        assert intact[_DELTA_MAX] == huge_history, B
        failed = run(opening * un, opening * us, 0.0, 1.0)
        _assert_failed_in_opening(failed, opening * un, f"B={B}")


@pytest.mark.parametrize(("name", "law_kind"), _CASES)
def test_single_precision_law_keeps_a_failed_point_failed(name, law_kind):
    law, p = _law(name, law_kind, ti_type=ti.f32)
    run = _driver(law)

    for B in _MODE_MIXES:
        un, us = math.sqrt(1.0 - B), math.sqrt(B)
        opening = 0.5 * _onset_opening(p, B)
        _assert_failed_in_opening(run(opening * un, opening * us, 0.0, 1.0), opening * un, B)
    closing = -2.0 * p["sigma_n"] / p["K_n"]
    out = run(closing, 0.0, 0.0, 1.0)
    assert out[_DAMAGE] == 1.0
    assert out[_TN] == pytest.approx(p["K_n"] * closing, rel=1.0e-5)
    assert out[_DTN_DN] == pytest.approx(p["K_n"], rel=1.0e-5)


@pytest.mark.parametrize("law_kind", ["bk", "bilinear"])
@pytest.mark.parametrize("eta_visc", [1.0e-30, 1.0e-3])
@pytest.mark.parametrize("dt", [0.0, 1.0e-3, 1.0])
def test_viscous_law_gives_a_failed_point_the_failed_state_and_tangent(law_kind, eta_visc, dt):
    """The backward-Euler step from ``d_n = 1`` stays at 1, and its tangent blends the
    rate-independent tangent with the secant at ``d_n = 1``, which are both the failed one."""
    law, p = _law("general", law_kind, eta_visc=eta_visc)
    run = _driver(law)
    onset_n, onset_s = p["sigma_n"] / p["K_n"], p["sigma_s"] / p["K_s"]

    states = {
        "opening": (0.5 * onset_n, 0.0),
        "opening past the final opening": (1.0e3 * onset_n, 0.0),
        "opening and sliding": (0.5 * onset_n, 0.25 * onset_s),
        "sliding": (0.0, 0.25 * onset_s),
        "compression": (-2.0 * onset_n, 0.0),
        "compression and sliding": (-2.0 * onset_n, 0.25 * onset_s),
    }
    for where, (delta_n, delta_s) in states.items():
        out = run(delta_n, delta_s, 0.0, 1.0, dt)
        if delta_n > 0.0:
            _assert_failed_in_opening(out, delta_n, where)
            continue
        assert out[_DAMAGE] == 1.0, where
        assert out[_TS] == 0.0, where
        assert out[_DTS_DS] == 0.0, where
        assert out[_DTN_DS] == 0.0, where
        assert out[_DTS_DN] == 0.0, where
        # Zero opening counts as closed: the contact penalty and its stiffness.
        assert out[_TN] == pytest.approx(p["K_n"] * delta_n, rel=1.0e-10, abs=0.0), where
        assert out[_DTN_DN] == pytest.approx(p["K_n"], rel=1.0e-10), where
