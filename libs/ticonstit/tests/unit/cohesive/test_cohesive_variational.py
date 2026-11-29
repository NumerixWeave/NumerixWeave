"""Variational Chen-type interface: energy, traction, tangent, damage KKT and increment algebra."""

import gc
import os

import mpmath as mp
import numpy as np
import pytest
import taichi as ti

from ticonstit.CohesiveChen2021 import Chen2021Law
from ticonstit.CohesiveVariational import (
    VariationalInterfaceInput,
    VariationalInterfaceLaw,
    evaluate_variational_interface,
    interface_energy_remainder,
    resolve_variational_interface_params,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _chen_params():
    return resolve_variational_interface_params(
        {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.99}
    )


def _params():
    return resolve_variational_interface_params(
        {"t0n": 180.0, "t0t": 140.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.99}
    )


def test_unequal_toughness_is_rejected() -> None:
    with pytest.raises(ValueError, match="GIc == GIIc"):
        resolve_variational_interface_params(
            {"t0n": 180.0, "t0t": 140.0, "GIc": 0.5, "GIIc": 0.9, "eta": 0.99}
        )


@pytest.mark.parametrize(
    "card",
    [
        {"t0n": 180.0, "t0t": 140.0, "GIc": 0.5, "eta": 0.99},
    ],
)
def test_both_toughnesses_must_be_explicit(card) -> None:
    with pytest.raises(ValueError, match="requires an explicit"):
        resolve_variational_interface_params(card)


def test_elementary_device_callback_rejects_unimplemented_f32_path() -> None:
    with pytest.raises(ValueError, match="f64-only"):
        VariationalInterfaceLaw(_params(), ti_type=ti.f32)


@pytest.mark.parametrize(
    "separation",
    [
        np.array((0.001, 0.0, 0.0)),
        np.array((0.0, 0.001, 0.0)),
        np.array((0.001, 0.0005, -0.0003)),
        np.array((-0.001, 0.0005, 0.0002)),
    ],
)
def test_traction_is_gradient_and_condensed_tangent_is_symmetric(separation) -> None:
    params = _params()
    state = evaluate_variational_interface(separation, 0.1, params)
    direction = np.array((0.2, -0.1, 0.05))
    if separation[0] == 0.0:
        direction[0] = 0.0
    h = 1.0e-7
    ep = evaluate_variational_interface(separation + h * direction, 0.1, params)
    em = evaluate_variational_interface(separation - h * direction, 0.1, params)
    derivative = (ep.total_energy - em.total_energy) / (2.0 * h)
    assert derivative == pytest.approx(state.traction @ direction, rel=3.0e-6, abs=2.0e-7)
    np.testing.assert_allclose(state.tangent, state.tangent.T, rtol=0.0, atol=1.0e-10)


def test_condensed_tangent_matches_traction_directional_derivative() -> None:
    params = _params()
    separation = np.array((8.0e-5, 2.0e-5, -1.0e-5))
    direction = np.array((0.2, -0.1, 0.05))
    state = evaluate_variational_interface(separation, 0.0, params)
    assert state.branch_signature == "evolving:opening"
    h = 2.0e-8
    tp = evaluate_variational_interface(separation + h * direction, 0.0, params).traction
    tm = evaluate_variational_interface(separation - h * direction, 0.0, params).traction
    np.testing.assert_allclose(
        (tp - tm) / (2.0 * h),
        state.tangent @ direction,
        rtol=2.0e-6,
        atol=2.0e-5,
    )


def test_irreversibility_unload_and_pure_mode_work() -> None:
    params = _params()
    loaded = evaluate_variational_interface(np.array((0.02, 0.0, 0.0)), 0.0, params)
    unloaded = evaluate_variational_interface(np.zeros(3), loaded.z, params)
    assert unloaded.z == pytest.approx(loaded.z)
    assert unloaded.z >= 0.0
    saturated = evaluate_variational_interface(np.array((1.0, 0.0, 0.0)), 0.0, params)
    assert saturated.z == pytest.approx(1.0)
    assert saturated.incremental_dissipation == pytest.approx(params.Gc, rel=1.0e-12)


def test_damage_kkt_signs_hold_at_onset_bounds_and_saturation() -> None:
    params = _params()
    onset = evaluate_variational_interface(np.array((params.s0n, 0.0, 0.0)), 0.0, params)
    lower = evaluate_variational_interface(np.array((0.25 * params.s0n, 0.0, 0.0)), 0.2, params)
    evolving = evaluate_variational_interface(np.array((2.0 * params.s0n, 0.0, 0.0)), 0.0, params)
    saturated = evaluate_variational_interface(
        np.array((1.1 * params.s0n / (1.0 - params.eta), 0.0, 0.0)),
        0.0,
        params,
    )
    assert (
        onset.branch_signature
        == "accepted_lower_bound:opening:generalized_envelope_accepted_lower_bound"
    )
    assert onset.derivative_kind == "generalized_envelope"
    assert abs(onset.z_gradient) <= 2.0e-13 * params.Gc
    assert lower.branch_signature == "accepted_lower_bound:opening"
    assert lower.z_gradient > 0.0
    assert evolving.branch_signature == "evolving:opening"
    assert abs(evolving.z_gradient) <= 2.0e-12 * params.Gc
    assert saturated.branch_signature == "saturated:opening"
    assert saturated.z_gradient < 0.0


@pytest.mark.parametrize("axis, scale_name", [(0, "s0n"), (1, "s0t")])
def test_integrated_pure_mode_traction_work_equals_gc(axis: int, scale_name: str) -> None:
    params = _params()
    separation_scale = getattr(params, scale_name)
    terminal = separation_scale / (1.0 - params.eta)
    path = np.linspace(0.0, terminal, 10001)
    traction = np.empty_like(path)
    for index, amplitude in enumerate(path):
        separation = np.zeros(3)
        separation[axis] = amplitude
        traction[index] = evaluate_variational_interface(separation, 0.0, params).traction[axis]
    work = np.trapezoid(traction, path)
    assert work == pytest.approx(params.Gc, rel=3.0e-6, abs=3.0e-8)


def test_tangential_rotation_is_invariant() -> None:
    params = _params()
    a = evaluate_variational_interface(np.array((0.001, 0.002, 0.0)), 0.0, params)
    b = evaluate_variational_interface(np.array((0.001, 0.0, 0.002)), 0.0, params)
    assert a.total_energy == pytest.approx(b.total_energy, rel=1.0e-13)
    assert a.z == pytest.approx(b.z, rel=1.0e-13)


def test_device_twin_matches_host() -> None:
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    params = _params()
    law = VariationalInterfaceLaw(params)
    out_t = ti.Vector.field(3, dtype=ti.f64, shape=())
    out_C = ti.Matrix.field(3, 3, dtype=ti.f64, shape=())
    out_z = ti.Vector.field(4, dtype=ti.f64, shape=())

    @ti.kernel
    def probe():
        out = law.update(VariationalInterfaceInput(s_n=0.006, s_t1=0.002, s_t2=-0.001, z_n=0.2))
        out_t[None] = ti.Vector([out.t_n, out.t_t1, out.t_t2])
        out_C[None] = ti.Matrix(
            [
                [out.dtn_dsn, out.dtn_dst1, out.dtn_dst2],
                [out.dtt1_dsn, out.dtt1_dst1, out.dtt1_dst2],
                [out.dtt2_dsn, out.dtt2_dst1, out.dtt2_dst2],
            ]
        )
        out_z[None] = ti.Vector([out.z, out.q, out.recoverable, out.dissipation])

    probe()
    host = evaluate_variational_interface(np.array((0.006, 0.002, -0.001)), 0.2, params)
    np.testing.assert_allclose(out_t[None], host.traction, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(out_C[None], host.tangent, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(
        out_z[None],
        (host.z, host.q, host.recoverable_energy, host.incremental_dissipation),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_equal_gc_response_matches_established_chen21_callback() -> None:
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    params = _params()
    legacy = Chen2021Law(
        {
            "t0n": params.t0n,
            "t0t": params.t0t,
            "GIc": params.Gc,
            "GIIc": params.Gc,
            "eta": params.eta,
        }
    )
    fixtures = (
        (np.array((0.25 * params.s0n, 0.0, 0.0)), 0.0),
        (np.array((2.0 * params.s0n, 0.3 * params.s0t, 0.0)), 0.0),
        (np.array((-0.2 * params.s0n, 0.4 * params.s0t, -0.1 * params.s0t)), 0.15),
    )
    for separation, z_n in fixtures:
        state = evaluate_variational_interface(separation, z_n, params)
        reference = legacy.eval(*separation, z_n)
        np.testing.assert_allclose(state.traction, reference["t"], rtol=2.0e-13, atol=2.0e-13)
        np.testing.assert_allclose(
            state.tangent,
            reference["tangent"],
            rtol=2.0e-13,
            atol=2.0e-13,
        )
        assert state.z == pytest.approx(reference["z"], rel=2.0e-13, abs=2.0e-13)
        assert state.q == pytest.approx(reference["q"], rel=2.0e-13, abs=2.0e-13)
        assert state.recoverable_energy == pytest.approx(
            reference["psi"],
            rel=2.0e-13,
            abs=2.0e-13,
        )


def test_contact_branch_identity_and_selected_opening_tangent_at_degraded_tie():
    params = _params()
    z_n = 0.3
    tie = evaluate_variational_interface(np.zeros(3), z_n, params)
    h = params.s0n * 1.0e-6
    opening = evaluate_variational_interface(np.array((h, 0.0, 0.0)), z_n, params)
    compression = evaluate_variational_interface(np.array((-h, 0.0, 0.0)), z_n, params)
    assert len({tie.branch_signature, opening.branch_signature, compression.branch_signature}) == 3
    assert tie.tangent[0, 0] == pytest.approx((1.0 - z_n) * params.K_n)
    assert opening.traction[0] / h == pytest.approx(tie.tangent[0, 0])
    assert compression.traction[0] / -h == pytest.approx(params.K_n)
    assert abs(compression.tangent[0, 0] - tie.tangent[0, 0]) > 0.2 * params.K_n


# ---------------------------------------------------------------------------
# Increment algebra against an 80-digit oracle
# ---------------------------------------------------------------------------
def _potential(s, history, p):
    sn, st1, st2 = s
    eta, gc = mp.mpf(p.eta), mp.mpf(p.Gc)
    q = mp.sqrt((max(sn, 0) / mp.mpf(p.s0n)) ** 2 + (st1**2 + st2**2) / mp.mpf(p.s0t) ** 2)
    z = max(mp.mpf(history), 0 if q <= 1 else min(1, (q - 1) / (eta * q)))
    energy = mp.mpf("0.5") * mp.mpf(p.K_n) * min(sn, 0) ** 2
    energy += (
        mp.mpf("0.5")
        * (1 - z)
        * (mp.mpf(p.K_n) * max(sn, 0) ** 2 + mp.mpf(p.K_t) * (st1**2 + st2**2))
    )
    return energy + gc * (1 - eta) * (z - history) / ((1 - eta * z) * (1 - eta * history))


@pytest.mark.parametrize(
    "start,step,history",
    [
        ((0.2, 0.1, 0.0), (1.8, 0.9, 0.2), 0.0),
        ((1.4, 0.5, -0.2), (-1.8, 0.7, 0.4), 0.0),
        ((-0.5, 1.2, 0.3), (1.5, -0.2, -0.6), 0.2),
        ((80.0, 10.0, 2.0), (30.0, 5.0, -1.0), 0.0),
        ((110.0, 10.0, 2.0), (-109.8, -9.9, -2.1), 0.1),
        ((1.2, 0.6, 0.4), (2e-9, -3e-9, 4e-9), 0.0),
        ((0.0, 0.0, 0.0), (0.3, -0.2, 0.1), 0.2),
    ],
)
def test_interface_increment_against_80_digit_oracle(start, step, history):
    p = _chen_params()
    scales = np.array((p.s0n, p.s0t, p.s0t))
    s, ds = np.asarray(start) * scales, np.asarray(step) * scales
    base = evaluate_variational_interface(s, history, p)
    remainder = interface_energy_remainder(base, ds, history, p)
    with mp.workdps(80):
        a = list(map(mp.mpf, s))
        delta = list(map(mp.mpf, ds))
        exact = _potential(
            [x + y for x, y in zip(a, delta, strict=True)], mp.mpf(history), p
        ) - _potential(a, mp.mpf(history), p)
        work = sum(mp.mpf(t) * v for t, v in zip(base.traction, delta, strict=True))
        expected = float(exact - work)
    assert remainder == pytest.approx(
        expected,
        rel=3e-6,
        abs=3e-15 * float(np.linalg.norm(ds / scales)) ** 2
        + 3e-17 * float(np.linalg.norm(ds / scales)),
    )


def test_mixed_mode_remainder_is_not_unchecked_trapezoidal_work():
    p = _chen_params()
    s = np.array((1.2 * p.s0n, 0.5 * p.s0t, 0.0))
    ds = np.array((-0.8 * p.s0n, 0.9 * p.s0t, 0.3 * p.s0t))
    a = evaluate_variational_interface(s, 0, p)
    b = evaluate_variational_interface(s + ds, 0, p)
    exact = float(a.traction @ ds) + interface_energy_remainder(a, ds, 0, p)
    assert exact == pytest.approx(b.total_energy - a.total_energy, abs=1e-16)
    assert abs(exact - 0.5 * float((a.traction + b.traction) @ ds)) > 1e-5


@pytest.mark.parametrize("history,saturation", [(0.0, False), (0.3, False), (0.3, True)])
def test_envelope_ties_have_continuous_first_derivative_and_both_limiting_tangents(
    history, saturation
):
    p = _chen_params()
    radius = 1 / (1 - p.eta) if saturation else 1 / (1 - p.eta * history)
    direction = np.array((0.6, 0.8, 0.0))
    scales = np.array((p.s0n, p.s0t, p.s0t))
    s = radius * direction * scales
    tie = evaluate_variational_interface(s, history, p)
    assert "envelope" in tie.derivative_kind
    assert "generalized_envelope" in tie.branch_signature
    h = 1e-7
    for side in (-1, 1):
        step = side * h * direction * scales
        neighbor = evaluate_variational_interface(s + step, history, p)
        np.testing.assert_allclose(neighbor.traction, tie.traction, atol=2e-5, rtol=0)
        secant = (neighbor.traction - tie.traction) / (side * h)
        expected = min(
            tie.generalized_tangents,
            key=lambda t: np.linalg.norm(t @ (direction * scales) - secant),
        ) @ (direction * scales)
        np.testing.assert_allclose(secant, expected, atol=3e-5, rtol=3e-5)
        first_order = float(tie.traction @ step)
        assert neighbor.total_energy - tie.total_energy == pytest.approx(first_order, abs=2e-13)


def test_advanced_history_uses_guard_damage_distance_for_envelope_tie():
    p = _chen_params()
    history = 0.6721786610149317
    lower = 1 / (1 - p.eta * history)
    radius = lower + 5e-10
    state = evaluate_variational_interface(np.array((radius * p.s0n, 0.0, 0.0)), history, p)
    assert abs(state.q - lower) > 1e-10
    assert abs((state.q - 1) / (p.eta * state.q) - history) < 1e-10
    assert state.derivative_kind == "generalized_envelope"


@pytest.mark.parametrize("history,radius", [(0.2, 0.8), (0.0, 1.2)])
def test_contact_tie_energy_gradient_and_both_normal_derivatives(history, radius):
    p = _chen_params()
    s = np.array((0.0, radius * p.s0t, 0.0))
    tie = evaluate_variational_interface(s, history, p)
    assert tie.derivative_kind == "generalized_contact"
    assert tie.contact_side == "opening"
    h = 1e-7 * p.s0n
    limits = []
    for sign in (-1, 1):
        ds = np.array((sign * h, 0.0, 0.0))
        neighbor = evaluate_variational_interface(s + ds, history, p)
        column = (neighbor.traction - tie.traction) / (sign * h)
        limits.append(column)
        assert min(np.linalg.norm(t[:, 0] - column) for t in tie.generalized_tangents) < 0.1
        np.testing.assert_allclose(neighbor.traction, tie.traction, atol=1e-5, rtol=0)
        assert neighbor.total_energy - tie.total_energy == pytest.approx(
            float(tie.traction @ ds), abs=2e-13
        )
    assert limits[0][0] == pytest.approx(p.K_n, rel=1e-10)
    assert limits[1][0] == pytest.approx((1 - tie.z) * p.K_n, rel=1e-10)


@ti.kernel
def _remainders(law: ti.template(), s: ti.template(), ds: ti.template(), out: ti.template()):
    for i in s:
        out[i] = law.energy_remainder(s[i], ds[i], 0.2)


def test_device_interface_remainders_match_host_at_switches_and_tiny_steps():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    params = resolve_variational_interface_params(
        {"t0n": 3.0, "t0t": 2.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.8}
    )
    law = VariationalInterfaceLaw(params)
    rng = np.random.default_rng(702)
    scales = np.array([params.s0n, params.s0t, params.s0t])
    s = rng.normal(size=(90, 3)) * scales * 3
    ds = rng.normal(size=(90, 3)) * scales * 4
    ds[30:60] *= 1e-7
    ds[60:] *= 1e-12
    s = np.concatenate((s, np.zeros((1, 3))))
    ds = np.concatenate((ds, np.array([[params.s0n * 8, 0, 0]])))
    sf, df = ti.Vector.field(3, ti.f64, shape=len(s)), ti.Vector.field(3, ti.f64, shape=len(s))
    out = ti.field(ti.f64, shape=len(s))
    sf.from_numpy(s)
    df.from_numpy(ds)
    _remainders(law, sf, df, out)
    expected = np.array(
        [
            interface_energy_remainder(
                evaluate_variational_interface(a, 0.2, params), b, 0.2, params
            )
            for a, b in zip(s, ds, strict=True)
        ]
    )
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-10, atol=1e-28)
