"""``CohesiveLaw`` with Duvaut-Lions viscosity (``eta_visc > 0``).

One backward-Euler step gives ``d = (eta d_n + dt d_ri) / (eta + dt)`` with ``d_ri`` the
rate-independent damage of the same input. The oracles are independent of the viscous branch:
the closed form evaluated on the host from ``d_ri`` of a law built with ``eta_visc = 0``, the
analytic recurrence of a relaxation at fixed opening, and central differences of the returned
tractions. ``TI_ARCH`` selects the backend; unset means the CPU. Taichi itself reads it in
``ti.init`` and accepts only its own lower-case arch names (``x64``, ``arm64``, ``cuda``,
...): ``TI_ARCH=cpu`` aborts the process, so leave it unset for the CPU. Laws are f64
except in the tests about f32.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

# Unit material: onset opening 1 in both modes, mode-I final opening 3, so the mode-I damage
# is 1.5 (1 - 1/dn) between them (0.5 at dn = 1.5, 0.75 at dn = 2).
UNIT = {
    "sigma_n": 1.0,
    "sigma_s": 1.0,
    "G_Ic": 1.5,
    "G_IIc": 2.0,
    "K_n": 1.0,
    "K_s": 1.0,
    "bk_eta": 1.45,
}
# Unequal stiffnesses and strengths, for the mixed-mode tangent.
MIXED = {
    "sigma_n": 1.0,
    "sigma_s": 1.5,
    "G_Ic": 2.0,
    "G_IIc": 4.0,
    "K_n": 1.0,
    "K_s": 0.7,
    "bk_eta": 1.45,
}
ETA = 1.0e-3


@pytest.fixture(autouse=True)
def _taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=getattr(ti, os.environ.get("TI_ARCH", "cpu")))
    yield
    gc.collect()


class _Point:
    """One material point of a law; ``eval`` returns ``(T, d, J)`` with ``J`` the 2x2 tangent."""

    def __init__(self, params, eta_visc, law_kind="bilinear", ti_type=ti.f64):
        from ticonstit.Cohesive import CohesiveInput, CohesiveLaw

        law = CohesiveLaw(
            params=dict(params, eta_visc=eta_visc), law_kind=law_kind, ti_type=ti_type
        )
        self.out = out = ti.field(ti.f64, shape=(8,))

        @ti.kernel
        def run(dn: ti.f64, ds: ti.f64, damage_in: ti.f64, dt: ti.f64, eta: ti.f64):
            res = law.update(
                CohesiveInput(
                    delta_n=dn, delta_s=ds, delta_max_in=0.0, damage_in=damage_in, dt=dt, eta=eta
                )
            )
            out[0] = res.T_n
            out[1] = res.T_s
            out[2] = res.damage_out
            out[3] = res.delta_max_out
            out[4] = res.dTn_dn
            out[5] = res.dTn_ds
            out[6] = res.dTs_dn
            out[7] = res.dTs_ds

        self._run = run

    def eval(self, dn, ds, damage_in, dt, eta=0.0):
        self._run(dn, ds, damage_in, dt, eta)
        o = self.out.to_numpy()
        return np.array([o[0], o[1]]), o[2], np.array([[o[4], o[5]], [o[6], o[7]]])

    def central(self, dn, ds, damage_in, dt, h):
        """Central-difference tangent of the returned tractions at fixed ``damage_in`` and ``dt``."""
        col_n = (
            self.eval(dn + h, ds, damage_in, dt)[0] - self.eval(dn - h, ds, damage_in, dt)[0]
        ) / (2.0 * h)
        col_s = (
            self.eval(dn, ds + h, damage_in, dt)[0] - self.eval(dn, ds - h, damage_in, dt)[0]
        ) / (2.0 * h)
        return np.column_stack([col_n, col_s])


def _backward_euler(d_n, d_ri, eta, dt):
    return (eta * d_n + dt * d_ri) / (eta + dt)


def _tractions(params, dn, ds, d):
    return np.array(
        [
            (1.0 - d) * params["K_n"] * max(dn, 0.0) + params["K_n"] * min(dn, 0.0),
            (1.0 - d) * params["K_s"] * ds,
        ]
    )


# ------------------------------------------------------------------------------------------
# Closed form of one step
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ratio, expected", [(0.1, 0.5 / 11.0), (1.0, 0.25), (10.0, 5.0 / 11.0)])
def test_one_step_is_backward_euler(ratio, expected):
    """At target 0.5 from d_n = 0 the step relaxes more for longer steps (issue table)."""
    ri = _Point(UNIT, 0.0)
    visc = _Point(UNIT, ETA)
    dt = ratio * ETA
    _, d_ri, _ = ri.eval(1.5, 0.0, 0.0, dt)
    T, d, _ = visc.eval(1.5, 0.0, 0.0, dt)
    np.testing.assert_allclose(d_ri, 0.5, rtol=1e-12)
    np.testing.assert_allclose(d, _backward_euler(0.0, d_ri, ETA, dt), rtol=1e-12)
    np.testing.assert_allclose(d, expected, rtol=1e-12)
    np.testing.assert_allclose(T, _tractions(UNIT, 1.5, 0.0, d), rtol=1e-12)


@pytest.mark.parametrize("law_kind", ["bilinear", "bk"])
@pytest.mark.parametrize("dn, ds, d_n", [(1.5, 0.0, 0.2), (1.1, 0.8, 0.1), (-0.3, 2.6, 0.05)])
def test_one_step_from_committed_damage(law_kind, dn, ds, d_n):
    """Mode I, mixed mode and shear in contact, from a nonzero committed damage."""
    ri = _Point(MIXED, 0.0, law_kind)
    visc = _Point(MIXED, ETA, law_kind)
    dt = 0.7 * ETA
    _, d_ri, _ = ri.eval(dn, ds, d_n, dt)
    assert d_ri > d_n
    T, d, _ = visc.eval(dn, ds, d_n, dt)
    np.testing.assert_allclose(d, _backward_euler(d_n, d_ri, ETA, dt), rtol=1e-12)
    np.testing.assert_allclose(T, _tractions(MIXED, dn, ds, d), rtol=1e-12, atol=1e-15)


def test_eta_of_the_call_overrides_the_law():
    visc = _Point(UNIT, ETA)
    _, d, _ = visc.eval(1.5, 0.0, 0.0, 1.0e-3, eta=1.0e-2)
    np.testing.assert_allclose(d, _backward_euler(0.0, 0.5, 1.0e-2, 1.0e-3), rtol=1e-12)


# ------------------------------------------------------------------------------------------
# Limits
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dn, ds", [(1.5, 0.0), (1.1, 0.8), (-0.3, 2.6)])
def test_zero_step_does_not_evolve(dn, ds):
    """dt = 0: the committed damage is returned exactly, with its secant tangent."""
    visc = _Point(MIXED, ETA, "bk")
    d_n = 0.3
    T, d, J = visc.eval(dn, ds, d_n, 0.0)
    assert d == d_n
    np.testing.assert_allclose(T, _tractions(MIXED, dn, ds, d_n), rtol=1e-15)
    K_nn = MIXED["K_n"] * ((1.0 - d_n) if dn > 0.0 else 1.0)
    # Device and host may round the secant differently (contraction), hence no bitwise check.
    np.testing.assert_allclose(J, np.diag([K_nn, (1.0 - d_n) * MIXED["K_s"]]), rtol=1e-15)


@pytest.mark.parametrize("dn, ds, d_n", [(1.5, 0.0, 0.0), (1.1, 0.8, 0.1), (2.0, 0.0, 0.9)])
def test_long_step_is_rate_independent(dn, ds, d_n):
    """dt / eta -> infinity: traction, damage and tangent of the rate-independent law."""
    ri = _Point(MIXED, 0.0, "bk")
    visc = _Point(MIXED, ETA, "bk")
    T0, d0, J0 = ri.eval(dn, ds, d_n, 0.0)
    T, d, J = visc.eval(dn, ds, d_n, 1.0e20 * ETA)
    np.testing.assert_allclose(d, d0, rtol=1e-12)
    np.testing.assert_allclose(T, T0, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(J, J0, rtol=1e-12, atol=1e-12)


def test_small_viscosity_converges_to_rate_independent():
    """|d - d_ri| = eta / (eta + dt) |d_ri - d_n| falls with eta at a fixed step."""
    _, d_ri, _ = _Point(UNIT, 0.0).eval(2.0, 0.0, 0.0, 0.0)
    errors = []
    for eta in (1.0e-1, 1.0e-3, 1.0e-5):
        _, d, _ = _Point(UNIT, eta).eval(2.0, 0.0, 0.0, 1.0)
        errors.append(abs(d - d_ri))
        np.testing.assert_allclose(errors[-1], eta / (eta + 1.0) * d_ri, rtol=1e-9)
    assert errors[0] > errors[1] > errors[2]


def test_zero_viscosity_ignores_dt():
    """eta_visc = 0 compiles the viscous branch away: dt has no effect, bit for bit."""
    ri = _Point(MIXED, 0.0, "bk")
    for dn, ds, d_n in [(1.5, 0.0, 0.0), (1.1, 0.8, 0.1), (-0.3, 2.6, 0.05), (0.5, 0.2, 0.4)]:
        ref = ri.eval(dn, ds, d_n, 0.0)
        for dt in (1.0e-9, 1.0, 1.0e9):
            res = ri.eval(dn, ds, d_n, dt, eta=1.0)
            np.testing.assert_array_equal(res[0], ref[0])
            assert res[1] == ref[1]
            np.testing.assert_array_equal(res[2], ref[2])


# ------------------------------------------------------------------------------------------
# Relaxation at fixed opening
# ------------------------------------------------------------------------------------------
def test_relaxation_at_fixed_opening_follows_the_recurrence():
    """Held at d_ri = 0.75: d_k = d_ri (1 - prod_j eta / (eta + dt_j)), also for unequal steps."""
    visc = _Point(UNIT, ETA)
    d_ri = 0.75
    d = 0.0
    keep = 1.0
    steps = [0.3 * ETA] * 10 + [2.0 * ETA] * 5 + [0.05 * ETA] * 5
    for dt in steps:
        _, d, _ = visc.eval(2.0, 0.0, d, dt)
        keep *= ETA / (ETA + dt)
        np.testing.assert_allclose(d, d_ri * (1.0 - keep), rtol=1e-12)
    assert d < d_ri


# ------------------------------------------------------------------------------------------
# Tangent
# ------------------------------------------------------------------------------------------
# (law, params, dn, ds, d_n): loading in mode I, unloading below the committed damage, loading in
# mixed mode with K_n != K_s, shear loading in contact, and past the rate-independent final
# opening (d_ri = 1). None of them sits on a switch.
TANGENT_CASES = [
    ("bilinear", UNIT, 1.5, 0.0, 0.1),
    ("bilinear", UNIT, 1.2, 0.0, 0.6),
    ("bk", MIXED, 1.1, 0.8, 0.1),
    ("bilinear", MIXED, 1.1, 0.8, 0.1),
    ("bk", MIXED, 0.6, 0.3, 0.5),
    ("bk", MIXED, -0.3, 2.6, 0.05),
    ("bilinear", UNIT, 3.5, 0.0, 0.2),
]


@pytest.mark.parametrize("law_kind, params, dn, ds, d_n", TANGENT_CASES)
@pytest.mark.parametrize("ratio", [0.2, 1.0, 5.0])
def test_tangent_matches_central_differences(law_kind, params, dn, ds, d_n, ratio):
    visc = _Point(params, ETA, law_kind)
    dt = ratio * ETA
    _, _, J = visc.eval(dn, ds, d_n, dt)
    J_fd = visc.central(dn, ds, d_n, dt, h=1.0e-6)
    np.testing.assert_allclose(J, J_fd, rtol=0.0, atol=1.0e-7)


def test_tangent_with_undamaged_old_state_is_detected():
    """The blend that weights the undamaged stiffness K (instead of (1 - d_n) K) is far off.

    At dt = eta, d_n = 0.5 and an opening at half the one that damaged it, central differences
    give 0.5 K_n; weighting K_n by 1 - w instead of (1 - d_n) K_n returns 0.75 K_n.
    """
    visc = _Point(UNIT, ETA)
    dn = 0.5 * 1.5
    _, _, J = visc.eval(dn, 0.0, 0.5, ETA)
    J_fd = visc.central(dn, 0.0, 0.5, ETA, h=1.0e-6)
    w = 0.5
    wrong = w * (1.0 - 0.5) * UNIT["K_n"] + (1.0 - w) * UNIT["K_n"]
    np.testing.assert_allclose(J[0, 0], J_fd[0, 0], rtol=0.0, atol=1.0e-7)
    np.testing.assert_allclose(J_fd[0, 0], 0.5, rtol=1e-9)
    assert abs(wrong - J_fd[0, 0]) > 1.0e5 * 1.0e-7


def test_swapped_time_weights_are_detected():
    """Weighting the target by eta / (eta + dt) misses the closed form by far."""
    visc = _Point(UNIT, ETA)
    _, d, _ = visc.eval(1.5, 0.0, 0.0, 0.1 * ETA)
    swapped = (0.1 * ETA * 0.0 + ETA * 0.5) / (ETA + 0.1 * ETA)
    np.testing.assert_allclose(d, _backward_euler(0.0, 0.5, ETA, 0.1 * ETA), rtol=1e-12)
    assert abs(swapped - d) / d > 1.0


# ------------------------------------------------------------------------------------------
# Dissipation
# ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("law_kind", ["bilinear", "bk"])
def test_cyclic_mixed_path_follows_the_closed_form(law_kind):
    """Along loading, unloading, contact and reloading with unequal steps, every step is the
    backward-Euler step toward the damage of the rate-independent law at the same input."""
    ri = _Point(MIXED, 0.0, law_kind)
    visc = _Point(MIXED, ETA, law_kind)
    t = np.linspace(0.0, 1.0, 241)
    dn_path = 2.5 * np.sin(5.0 * np.pi * t) * t
    ds_path = 1.8 * np.abs(np.sin(3.0 * np.pi * t)) * t
    dt_path = ETA * (0.1 + 3.0 * t)
    d = 0.0
    unloading_steps = 0
    for dn, ds, dt in zip(dn_path, ds_path, dt_path, strict=True):
        _, d_ri, _ = ri.eval(dn, ds, d, dt)
        T, d_new, _ = visc.eval(dn, ds, d, dt)
        np.testing.assert_allclose(d_new, _backward_euler(d, d_ri, ETA, dt), rtol=1e-12)
        np.testing.assert_allclose(T, _tractions(MIXED, dn, ds, d_new), rtol=1e-12, atol=1e-15)
        assert d_new >= d
        unloading_steps += d_ri == d
        d = d_new
    assert d > 0.0
    assert unloading_steps > 0


def test_unloading_holds_the_viscous_damage():
    """The stored viscous damage is the threshold: no relaxation toward an earlier peak target.

    dt = eta toward d_trial = 0.8 from 0 stores 0.4; unloading to d_trial = 0.3 holds 0.4;
    reloading to d_trial = 0.5 resumes from it, to 0.45.
    """
    visc = _Point(UNIT, ETA)
    opening = {0.8: 1.0 / (1.0 - 0.8 / 1.5), 0.3: 1.0 / (1.0 - 0.3 / 1.5), 0.5: 1.5}
    _, d, _ = visc.eval(opening[0.8], 0.0, 0.0, ETA)
    np.testing.assert_allclose(d, 0.4, rtol=1e-12)
    _, d, _ = visc.eval(opening[0.3], 0.0, d, ETA)
    np.testing.assert_allclose(d, 0.4, rtol=1e-12)
    _, d, _ = visc.eval(opening[0.5], 0.0, d, ETA)
    np.testing.assert_allclose(d, 0.45, rtol=1e-12)


# ------------------------------------------------------------------------------------------
# f32 and range
# ------------------------------------------------------------------------------------------
def test_weight_does_not_overflow():
    """dt = eta near the top of the range (f32 and f64): w = 1/2, not eta + dt = inf, w = 0."""
    visc = _Point(UNIT, 2.0e38, ti_type=ti.f32)
    _, d, _ = visc.eval(1.5, 0.0, 0.0, 2.0e38)
    np.testing.assert_allclose(d, 0.25, rtol=1e-6)
    visc64 = _Point(UNIT, 1.0e308)
    _, d, _ = visc64.eval(1.5, 0.0, 0.0, 1.0e308)
    np.testing.assert_allclose(d, 0.25, rtol=1e-12)


@pytest.mark.parametrize("eta_visc", [1.0e-50, 1.0e40])
def test_f32_law_refuses_a_viscosity_it_cannot_store(eta_visc):
    from ticonstit.Cohesive import CohesiveLaw

    with pytest.raises(ValueError, match="f32"):
        CohesiveLaw(params=dict(UNIT, eta_visc=eta_visc), ti_type=ti.f32)
    CohesiveLaw(params=dict(UNIT, eta_visc=eta_visc), ti_type=ti.f64)


def test_f32_repeated_small_steps_follow_the_recurrence():
    """1000 steps of dt = 1e-3 eta held at d_ri = 0.75 stay within 1000 f32 roundings (about
    6e-8 each) of d_k = d_ri (1 - (eta / (eta + dt))^k) = 0.474."""
    visc = _Point(UNIT, ETA, ti_type=ti.f32)
    dt = 1.0e-3 * ETA
    d = 0.0
    for _ in range(1000):
        _, d, _ = visc.eval(2.0, 0.0, d, dt)
    expected = 0.75 * (1.0 - (ETA / (ETA + dt)) ** 1000)
    np.testing.assert_allclose(d, expected, rtol=2e-4)


def test_f32_steps_below_the_damage_spacing_are_lost():
    """The stated limit: in f32, at d_n = 0.5 with target 1 and dt / eta = 1e-8, the increment
    5e-9 is below half the spacing of 0.5 and no number of such steps changes the damage."""
    visc = _Point(UNIT, ETA, ti_type=ti.f32)
    d = 0.5
    for _ in range(100):
        _, d, _ = visc.eval(3.5, 0.0, d, 1.0e-8 * ETA)
    assert d == 0.5


def test_tiny_positive_mixity_preserves_the_bk_power_in_both_tangents():
    params = dict(MIXED, bk_eta=0.6)
    for eta in (0.0, 1.0):
        point = _Point(params, eta, law_kind="bk")
        # The dominant cross slope scales as shear^(2 bk_eta - 1).
        slopes = [point.eval(2.0, ds, 0.0, 1.0)[2][0, 1] for ds in (2e-16, 2e-20, 0)]
        assert slopes[2] == 0
        assert slopes[0] / slopes[1] == pytest.approx(1e4**0.2, rel=1e-6)
        if eta == 0:
            reference = slopes[0]
        else:
            assert slopes[0] == pytest.approx(0.5 * reference, rel=1e-12)
