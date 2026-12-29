"""``CohesiveLaw``: damage as the irreversible state, its tangent, and its parameter domain.

``d = max(damage_in, d_trial(delta_m, B))``, so a point below onset at every mixity it has
seen is never damaged and damage never decreases; pure-mode paths follow the bilinear law;
one comparison (``d_trial > damage_in``) selects traction and tangent. The tangent is checked
by differences on both sides of that switch and one-sided at it, and the whole update against
a plain NumPy transcription. A mixity without softening branch is brittle, with a warning at
construction. ``TI_ARCH`` selects the backend; unset means the CPU. Taichi itself reads it
in ``ti.init`` and accepts only its own lower-case arch names (``x64``, ``arm64``, ``cuda``,
...): ``TI_ARCH=cpu`` aborts the process, so leave it unset for the CPU. Everything runs in
f64 except the tests that are about f32.
"""

import gc
import math
import os
import warnings

import numpy as np
import pytest
import taichi as ti

LAW_KINDS = ["bilinear", "bk"]

# delta_s0 / delta_n0 = 2: shear history stored at the shear onset would sit at twice the
# mode-I onset opening.
PARAMS = {
    "sigma_n": 30.0e6,  # Pa
    "sigma_s": 60.0e6,  # Pa
    "G_Ic": 280.0,  # J/m^2
    "G_IIc": 800.0,  # J/m^2
    "K_n": 1.0e14,  # Pa/m
    "K_s": 1.0e14,  # Pa/m
    "bk_eta": 1.45,
    "eta_visc": 0.0,
}
DELTA_N0 = PARAMS["sigma_n"] / PARAMS["K_n"]
DELTA_S0 = PARAMS["sigma_s"] / PARAMS["K_s"]

# Unit material: onset 1 in both modes, mode-I damage 0.75 at opening 2.
UNIT = {
    "sigma_n": 1.0,
    "sigma_s": 1.0,
    "G_Ic": 1.5,
    "G_IIc": 0.6,
    "K_n": 1.0,
    "K_s": 1.0,
    "bk_eta": 1.45,
}


def _init(default_fp=ti.f64):
    gc.collect()
    arch = getattr(ti, os.environ.get("TI_ARCH", "cpu"))
    ti.init(default_fp=default_fp, arch=arch)


def _scaled_params(delta_n0):
    """PARAMS with onset ``delta_n0`` (``delta_s0 = 2 delta_n0``) and final openings 60x onset."""
    sigma_n, sigma_s = PARAMS["sigma_n"], PARAMS["sigma_s"]
    return dict(
        PARAMS,
        K_n=sigma_n / delta_n0,
        K_s=sigma_s / (2.0 * delta_n0),
        G_Ic=0.5 * sigma_n * 60.0 * delta_n0,
        G_IIc=0.5 * sigma_s * 120.0 * delta_n0,
    )


class _Point:
    """One material point: ``eval`` reads the law, ``step`` also keeps damage and history."""

    def __init__(self, law_kind, params=PARAMS, ti_type=ti.f64):
        from ticonstit.Cohesive import CohesiveInput, CohesiveLaw

        law = CohesiveLaw(params=params, law_kind=law_kind, ti_type=ti_type)
        self.out = out = ti.field(ti.f64, shape=(8,))

        @ti.kernel
        def run(dn: ti.f64, ds: ti.f64, delta_max_in: ti.f64, damage_in: ti.f64):
            res = law.update(
                CohesiveInput(
                    delta_n=dn,
                    delta_s=ds,
                    delta_max_in=delta_max_in,
                    damage_in=damage_in,
                    dt=0.0,
                    eta=0.0,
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
        self.delta_max = 0.0
        self.damage = 0.0

    def eval(self, dn, ds, damage_in=None):
        """Return ``(T_n, T_s, d, delta_max_out, J)`` with ``J`` the 2x2 tangent."""
        dmg = self.damage if damage_in is None else damage_in
        self._run(dn, ds, self.delta_max, dmg)
        o = self.out.to_numpy()
        return o[0], o[1], o[2], o[3], np.array([[o[4], o[5]], [o[6], o[7]]])

    def T(self, dn, ds, damage_in=None):
        res = self.eval(dn, ds, damage_in)
        return np.array([res[0], res[1]])

    def step(self, dn, ds):
        res = self.eval(dn, ds)
        self.damage = res[2]
        self.delta_max = res[3]
        return res


def _central(pt, dn, ds, h, damage_in=None):
    """Central-difference 2x2 tangent at fixed committed damage."""
    col_n = (pt.T(dn + h, ds, damage_in) - pt.T(dn - h, ds, damage_in)) / (2.0 * h)
    col_s = (pt.T(dn, ds + h, damage_in) - pt.T(dn, ds - h, damage_in)) / (2.0 * h)
    return np.column_stack([col_n, col_s])


def _assert_tangent(J, J_ref, rtol=1e-5):
    np.testing.assert_allclose(J, J_ref, rtol=rtol, atol=rtol * np.abs(J).max())


def _delta_m0(B):
    inv = (1.0 - B) / DELTA_N0**2 + B / DELTA_S0**2
    return math.sqrt(1.0 / inv)


def _delta_mf(B, law_kind):
    if law_kind == "bk":
        G_c = PARAMS["G_Ic"] + (PARAMS["G_IIc"] - PARAMS["G_Ic"]) * B ** PARAMS["bk_eta"]
    else:
        G_c = (1.0 - B) * PARAMS["G_Ic"] + B * PARAMS["G_IIc"]
    K_eff = (1.0 - B) * PARAMS["K_n"] + B * PARAMS["K_s"]
    return 2.0 * G_c / (K_eff * _delta_m0(B))


def _bilinear_damage(delta_max, B, law_kind):
    d0, df = _delta_m0(B), _delta_mf(B, law_kind)
    if delta_max <= d0:
        return 0.0
    if delta_max >= df:
        return 1.0
    return df * (delta_max - d0) / (delta_max * (df - d0))


# ==============================================================================
# Irreversibility under changing mixity
# ==============================================================================


@pytest.mark.parametrize("law_kind", LAW_KINDS)
def test_shear_round_off_in_compression_does_not_damage_mode_i(law_kind):
    """Compression with round-off shear, then a small mode-I opening: no damage in either call."""
    _init()
    pt = _Point(law_kind)

    _, _, d1, _, _ = pt.step(-1.0e-9, 1.0e-12)
    assert d1 == 0.0

    T_n, _, d2, _, J = pt.step(1.0e-9, 0.0)
    assert d2 == 0.0
    assert T_n == pytest.approx(PARAMS["K_n"] * 1.0e-9, rel=1e-12)
    assert J[0, 0] == pytest.approx(PARAMS["K_n"], rel=1e-12)


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize(
    "prior",
    [(-1.0e-9, 1.0e-12), (-2.0 * DELTA_N0, 0.3 * DELTA_S0), (0.0, 0.9 * DELTA_S0)],
    ids=["compression_shear_noise", "compression_shear", "shear_below_onset"],
)
def test_mode_i_below_onset_after_sub_onset_history_is_elastic(law_kind, prior):
    """Any sub-onset prior path, then mode I up to just below onset: d = 0 and stiffness K_n."""
    _init()
    pt = _Point(law_kind)
    pt.step(*prior)
    assert pt.damage == 0.0

    K_n = PARAMS["K_n"]
    for dn in np.linspace(0.05, 0.999, 12) * DELTA_N0:
        T_n, T_s, d, _, J = pt.step(dn, 0.0)
        assert d == 0.0, f"damage {d} at delta_n = {dn / DELTA_N0:.3f} delta_n0"
        assert T_n == pytest.approx(K_n * dn, rel=1e-12)
        assert T_s == 0.0
        assert J[0, 0] == pytest.approx(K_n, rel=1e-12)
        assert J[0, 1] == 0.0 and J[1, 0] == 0.0


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("first", ["mode_i", "mode_ii"])
def test_damage_never_decreases_when_mixity_changes(law_kind, first):
    """Damage in one pure mode, unload, then load in the other mode: d is non-decreasing."""
    _init()
    pt = _Point(law_kind)

    if first == "mode_i":
        path = [(s * DELTA_N0, 0.0) for s in np.linspace(0.5, 3.0, 6)]
        path += [(s * DELTA_N0, 0.0) for s in np.linspace(2.5, 0.0, 6)]
        path += [(0.0, s * DELTA_S0) for s in np.linspace(0.1, 6.0, 60)]
    else:
        path = [(0.0, s * DELTA_S0) for s in np.linspace(0.5, 3.0, 6)]
        path += [(0.0, s * DELTA_S0) for s in np.linspace(2.5, 0.0, 6)]
        path += [(s * DELTA_N0, 0.0) for s in np.linspace(0.1, 6.0, 60)]

    damages = np.array([pt.step(dn, ds)[2] for dn, ds in path])
    assert damages[5] > 0.0, "the first leg did not damage the point"
    assert damages[-1] > damages[5], "the second leg never advanced the damage"
    steps = np.diff(damages)
    assert steps.min() >= 0.0, f"damage fell by {-steps.min():.3e} along the path"


@pytest.mark.parametrize("law_kind", LAW_KINDS)
def test_zero_opening_keeps_committed_damage(law_kind):
    """Closing a sheared crack to zero opening, or into contact, leaves the damage as it was."""
    _init()
    params = dict(PARAMS, G_IIc=5000.0)
    pt = _Point(law_kind, params)
    for s in np.linspace(0.5, 3.0, 6):
        pt.step(0.0, s * DELTA_S0)
    d_sheared = pt.damage
    assert 0.0 < d_sheared < 1.0

    for dn in (0.0, -DELTA_N0):
        T_n, T_s, d, _, J = pt.eval(dn, 0.0)
        assert d == d_sheared
        assert T_n == pytest.approx(PARAMS["K_n"] * dn, rel=1e-12, abs=0.0)
        assert T_s == 0.0
        assert J[0, 0] == pytest.approx(PARAMS["K_n"], rel=1e-12)


@pytest.mark.parametrize("law_kind", LAW_KINDS)
def test_damaged_contact_shear_unload_through_tiny_slip_and_reload(law_kind):
    """A sheared crack in contact, unloaded through round-off slip, keeps its damage.

    These slips are far below every onset, so the trial damage is 0 whatever the mixity
    and the committed damage holds; an opening history read at the mixity of the round-off
    slip would change it (with this large ``G_IIc``, to full damage). The reload is on the
    secant.
    """
    _init()
    params = dict(PARAMS, G_IIc=5000.0)
    pt = _Point(law_kind, params)
    dn = -DELTA_N0
    for s in np.linspace(5.0, 70.0, 14):
        pt.step(dn, s * DELTA_S0)
    d_c = pt.damage
    assert 0.5 < d_c < 1.0

    for ds in (1.0e-12, 1.0e-18, 0.0, 1.0e-18):
        assert pt.step(dn, ds)[2] == d_c, f"damage changed at slip {ds}"
    for s in (10.0, 50.0):
        T_n, T_s, d, _, J = pt.step(dn, s * DELTA_S0)
        assert d == d_c
        assert T_s == pytest.approx((1.0 - d_c) * params["K_s"] * s * DELTA_S0, rel=1e-12)
        assert T_n == pytest.approx(params["K_n"] * dn, rel=1e-12)
        np.testing.assert_array_equal(J, np.diag([params["K_n"], (1.0 - d_c) * params["K_s"]]))


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("slip", [0.0, 1.0e-12, 1.0e-6, 0.3])
def test_mode_i_crack_closed_then_slipped_keeps_damage_and_tangent(law_kind, slip):
    """Mode-I damage 0.75, then penetration with zero or small slip: d and tangent unchanged.

    Below the mode-II onset the trial damage is 0, so the committed damage holds and the
    shear slope is ``(1 - d) K_s`` from zero slip on. The slip is never negative: at zero
    and round-off slip the slip column is checked by a forward difference.
    """
    _init()
    pt = _Point(law_kind, UNIT)
    pt.step(2.0, 0.0)
    assert pt.damage == pytest.approx(0.75, rel=1e-14)
    d_c = pt.damage

    T_n, T_s, d, _, J = pt.eval(-0.5, slip)
    assert d == d_c
    assert T_n == -0.5
    assert T_s == pytest.approx((1.0 - d_c) * slip, rel=1e-14, abs=0.0)
    np.testing.assert_array_equal(J, np.diag([1.0, 1.0 - d_c]))
    h = 1.0e-7
    J_fd = _central(pt, -0.5, max(slip, h), h)
    if slip < h:
        J_fd[:, 1] = (pt.T(-0.5, slip + h) - pt.T(-0.5, slip)) / h
    _assert_tangent(J, J_fd, rtol=1e-6)


# ==============================================================================
# Tangent
# ==============================================================================


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize(
    "state",
    [
        (2.0 * DELTA_N0, 0.0),
        (5.0 * DELTA_N0, 0.0),
        (0.0, 2.0 * DELTA_S0),
        (0.0, 5.0 * DELTA_S0),
        (2.0 * DELTA_N0, 1.5 * DELTA_S0),
        (4.0 * DELTA_N0, 1.2 * DELTA_S0),
        (1.0 * DELTA_N0, 3.0 * DELTA_S0),
    ],
    ids=["I_2", "I_5", "II_2", "II_5", "mixed_a", "mixed_b", "mixed_c"],
)
def test_loading_tangent_matches_central_difference(law_kind, state):
    """On a virgin point past onset the tangent equals a central difference (f64).

    In pure mode II ``delta_n = 0`` sits on the Macaulay kink: the law returns the contact
    side ``dTn/d delta_n = K_n``, so that column is checked by a backward difference; on the
    mode-I axis the slip column is checked by a forward difference.
    """
    _init()
    pt = _Point(law_kind)
    dn, ds = state
    _, _, d, _, J = pt.eval(dn, ds, 0.0)
    assert 0.0 < d < 1.0, f"state not on the softening branch (d = {d})"

    h = 1.0e-10
    J_fd = _central(pt, dn, ds, h, 0.0)
    if dn == 0.0:
        J_fd[:, 0] = (pt.T(dn, ds, 0.0) - pt.T(dn - h, ds, 0.0)) / h
    if ds == 0.0:
        # The effective slip is >= 0: a central difference would sample negative slip. The
        # forward difference has an O(h) error from the B ~ ds^2 curvature, so h is smaller.
        h_s = 1.0e-13
        J_fd[:, 1] = (pt.T(dn, ds + h_s, 0.0) - pt.T(dn, ds, 0.0)) / h_s
    _assert_tangent(J, J_fd)


@pytest.mark.parametrize("law_kind", LAW_KINDS)
def test_loading_tangent_at_a_nanometre_onset(law_kind):
    """The mixity derivative is exact at openings of a few nanometres (no absolute guard)."""
    _init()
    delta_n0 = 1.0e-9
    pt = _Point(law_kind, _scaled_params(delta_n0))
    dn, ds = 2.0 * delta_n0, 3.0 * delta_n0
    _, _, d, _, J = pt.eval(dn, ds, 0.0)
    assert 0.0 < d < 1.0
    _assert_tangent(J, _central(pt, dn, ds, 1.0e-5 * math.hypot(dn, ds), 0.0))


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("s", [3.0, 4.0, 6.0, 8.0])
def test_tangent_on_both_sides_of_the_loading_switch(law_kind, s):
    """Mode-I damage at 3 delta_n0, then openings s delta_n0 at B = 0.8.

    For s = 3, 4 the trial damage is below the committed one (secant); for s = 6, 8 it is
    above (loading at the new mixity). Both match central differences at fixed damage_in.
    """
    _init()
    pt = _Point(law_kind)
    pt.step(3.0 * DELTA_N0, 0.0)
    d_c = pt.damage
    B = 0.8
    dn, ds = s * DELTA_N0 * math.sqrt(1.0 - B), s * DELTA_N0 * math.sqrt(B)
    _, _, d, _, J = pt.eval(dn, ds)
    if s < 5.0:
        assert d == d_c
        np.testing.assert_array_equal(J, (1.0 - d_c) * PARAMS["K_n"] * np.eye(2))
    else:
        assert d > d_c + 1e-3
        assert abs(J[0, 1]) > 1e-3 * abs(J[0, 0]), "the mixity coupling is missing"
    _assert_tangent(J, _central(pt, dn, ds, 1.0e-12))


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.6, 0.8), (0.0, 1.0)])
def test_tangent_at_the_loading_switch_is_one_sided(law_kind, direction):
    """Re-evaluating the committed point: d_trial equals damage_in, so the secant is returned.

    It must equal the backward difference along the ray (unloading side); the forward
    difference is the loading tangent of a virgin point at the same opening.
    """
    _init()
    pt = _Point(law_kind)
    un, us = direction
    s = 3.0 * DELTA_S0
    pt.step(s * un, s * us)
    d_c = pt.damage
    assert 0.0 < d_c < 1.0

    _, _, d, _, J = pt.eval(s * un, s * us)
    assert d == d_c
    J_load = pt.eval(s * un, s * us, 0.0)[4]

    h = 1.0e-12
    u = np.array([un, us])
    base = pt.T(s * un, s * us)
    backward = (base - pt.T(s * un - h * un, s * us - h * us)) / h
    forward = (pt.T(s * un + h * un, s * us + h * us) - base) / h
    scale = np.abs(J_load).max()
    np.testing.assert_allclose(backward, J @ u, rtol=1e-5, atol=1e-5 * scale)
    np.testing.assert_allclose(forward, J_load @ u, rtol=1e-4, atol=1e-4 * scale)
    assert np.abs(forward - backward).max() > 1e-3 * scale


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("direction", [(1.0, 0.0), (0.6, 0.8), (0.0, 1.0)])
def test_unloading_on_a_ray_is_the_exact_secant(law_kind, direction):
    """Below the committed point on its ray: secant, zero cross terms, no tolerance."""
    _init()
    pt = _Point(law_kind)
    un, us = direction
    s_load = 3.0 * DELTA_S0
    pt.step(s_load * un, s_load * us)
    d_c = pt.damage

    for frac in (0.999999, 0.7, 0.3, 0.01):
        dn, ds = frac * s_load * un, frac * s_load * us
        _, T_s, d, _, J = pt.eval(dn, ds)
        assert d == d_c
        assert J[0, 1] == 0.0 and J[1, 0] == 0.0
        assert J[1, 1] == (1.0 - d_c) * PARAMS["K_s"]
        assert T_s == pytest.approx((1.0 - d_c) * PARAMS["K_s"] * ds, rel=1e-14, abs=0.0)
        if dn > 0.0:
            assert J[0, 0] == (1.0 - d_c) * PARAMS["K_n"]
            if frac < 0.999:
                _assert_tangent(J, _central(pt, dn, ds, 1.0e-12))


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("mode", ["I", "II"])
def test_pure_mode_load_unload_reload_follows_bilinear_law(law_kind, mode):
    """Load, unload, reload and unload again in one pure mode against the closed form."""
    _init()
    pt = _Point(law_kind)
    B = 0.0 if mode == "I" else 1.0
    d0, df = _delta_m0(B), _delta_mf(B, law_kind)
    K = PARAMS["K_n"] if mode == "I" else PARAMS["K_s"]

    openings = np.concatenate(
        [
            np.linspace(0.0, 0.3 * df, 40),
            np.linspace(0.3 * df, 0.1 * d0, 20),
            np.linspace(0.1 * d0, 0.7 * df, 40),
            np.linspace(0.7 * df, 0.0, 20),
            np.linspace(0.0, 1.2 * df, 40),
        ]
    )
    running_max = 0.0
    for x in openings:
        running_max = max(running_max, x)
        d_ref = _bilinear_damage(running_max, B, law_kind)
        dn, ds = (x, 0.0) if mode == "I" else (0.0, x)
        T_n, T_s, d, delta_max_out, _ = pt.step(dn, ds)
        T = T_n if mode == "I" else T_s
        assert d == pytest.approx(d_ref, rel=1e-12, abs=1e-14)
        assert pytest.approx((1.0 - d_ref) * K * x, rel=1e-10, abs=1e-12 * K * d0) == T
        assert delta_max_out == pytest.approx(running_max, rel=1e-14, abs=0.0)


# Unequal stiffnesses in both orders, and the tougher mode I; all soften at every mixity.
TANGENT_MATERIALS = {
    "stiff_shear": dict(PARAMS, K_s=1.0e15),
    "soft_shear": dict(PARAMS, K_s=1.0e13, G_IIc=8000.0),
    "tough_mode_i": dict(PARAMS, G_Ic=800.0, G_IIc=280.0),
    "stiff_shear_tough_mode_i": dict(PARAMS, K_s=1.0e15, G_Ic=800.0, G_IIc=280.0),
}


def _onset_and_ratio(params, law_kind, B):
    """``delta_m0(B)`` and ``delta_mf(B) / delta_m0(B)`` from the formulas in openings."""
    n0 = params["sigma_n"] / params["K_n"]
    s0 = params["sigma_s"] / params["K_s"]
    m0 = 1.0 / math.sqrt((1.0 - B) / n0**2 + B / s0**2)
    weight = B ** params["bk_eta"] if law_kind == "bk" else B
    G_c = params["G_Ic"] + (params["G_IIc"] - params["G_Ic"]) * weight
    K_eff = (1.0 - B) * params["K_n"] + B * params["K_s"]
    return m0, 2.0 * G_c / (K_eff * m0 * m0), G_c, K_eff


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("material", list(TANGENT_MATERIALS))
@pytest.mark.parametrize("angle_deg", [10.0, 30.0, 45.0, 60.0, 80.0])
def test_loading_tangent_with_unequal_stiffness_and_toughness(law_kind, material, angle_deg):
    """Central differences at mixed-mode loading states, early and late on the softening
    branch, for K_n != K_s in both orders and for G_Ic > G_IIc."""
    _init()
    params = TANGENT_MATERIALS[material]
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="CohesiveLaw")
        pt = _Point(law_kind, params)
    phi = math.radians(angle_deg)
    B = math.sin(phi) ** 2
    m0, ratio, _, _ = _onset_and_ratio(params, law_kind, B)
    assert ratio > 2.0
    for x in (1.0 + 0.1 * (ratio - 1.0), 1.0 + 0.7 * (ratio - 1.0)):
        dn, ds = x * m0 * math.cos(phi), x * m0 * math.sin(phi)
        _, _, d, _, J = pt.eval(dn, ds, 0.0)
        assert 0.0 < d < 1.0
        assert abs(J[0, 1]) > 0.0 and abs(J[1, 0]) > 0.0
        _assert_tangent(J, _central(pt, dn, ds, 1.0e-6 * x * m0, 0.0), rtol=1e-6)


# ==============================================================================
# Energy and units
# ==============================================================================


def _path_work(pt, un, us, nodes):
    """Trapezoid integral of ``T . d delta`` along the ray ``(un, us)`` with threaded damage."""
    work = 0.0
    t_prev = np.zeros(2)
    x_prev = 0.0
    for x in nodes:
        T_n, T_s, *_ = pt.step(x * un, x * us)
        t = np.array([T_n, T_s])
        work += 0.5 * (t + t_prev) @ np.array([un, us]) * (x - x_prev)
        t_prev, x_prev = t, x
    return work


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("material", ["stiff_shear", "soft_shear", "tough_mode_i"])
@pytest.mark.parametrize("angle_deg", [0.0, 25.0, 50.0, 75.0, 90.0])
def test_proportional_path_dissipates_the_mixed_mode_toughness(law_kind, material, angle_deg):
    """The work of the returned tractions along a ray to full separation is ``G_c(B)``."""
    _init()
    params = TANGENT_MATERIALS[material]
    pt = _Point(law_kind, params)
    phi = math.radians(angle_deg)
    un, us = math.cos(phi), math.sin(phi)
    B = us * us
    m0, ratio, G_c, _ = _onset_and_ratio(params, law_kind, B)
    # The traction is piecewise linear along the ray with kinks at onset and final opening.
    nodes = np.concatenate(
        [np.linspace(0.0, m0, 20)[1:], np.linspace(m0, ratio * m0, 200)[1:], [1.1 * ratio * m0]]
    )
    assert _path_work(pt, un, us, nodes) == pytest.approx(G_c, rel=1e-9)
    assert pt.damage == 1.0


@pytest.mark.parametrize("law_kind", LAW_KINDS)
def test_brittle_proportional_path_dissipates_the_onset_elastic_energy(law_kind):
    """At a mixity without softening branch the work to failure is ``1/2 K_eff delta_m0^2``,
    which exceeds ``G_c(B)``."""
    _init()
    with pytest.warns(UserWarning, match="no softening branch"):
        pt = _Point(law_kind, BRITTLE_MIXED)
    u = math.sqrt(0.5)
    m0, ratio, G_c, K_eff = _onset_and_ratio(BRITTLE_MIXED, law_kind, 0.5)
    assert ratio < 1.0
    tiny = 1.0e-12
    nodes = np.concatenate([np.linspace(0.0, m0 * (1.0 - tiny), 20)[1:], [m0 * (1.0 + tiny), 2.0]])
    work = _path_work(pt, u, u, nodes)
    assert work == pytest.approx(0.5 * K_eff * m0 * m0, rel=1e-9)
    assert work == pytest.approx(G_c / ratio, rel=1e-9)
    assert work > G_c
    assert pt.damage == 1.0


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("law_dtype", [ti.f64, ti.f32], ids=["f64", "f32"])
def test_results_do_not_depend_on_the_unit_system(law_kind, law_dtype):
    """The same interface in SI (m, Pa, Pa/m, J/m^2) and in mm-N-MPa (mm, MPa, N/mm^3,
    N/mm) gives the same damage, traction and tangent after conversion."""
    _init(law_dtype)
    si = dict(PARAMS, K_s=3.0e14)
    mm = dict(
        si,
        sigma_n=si["sigma_n"] * 1e-6,
        sigma_s=si["sigma_s"] * 1e-6,
        K_n=si["K_n"] * 1e-9,
        K_s=si["K_s"] * 1e-9,
        G_Ic=si["G_Ic"] * 1e-3,
        G_IIc=si["G_IIc"] * 1e-3,
    )
    pt_si = _Point(law_kind, si, ti_type=law_dtype)
    pt_mm = _Point(law_kind, mm, ti_type=law_dtype)
    rtol = 1e-12 if law_dtype == ti.f64 else 2e-5
    n_loading = 0
    for dn, ds, damage_in in [
        (2.0, 0.0, 0.0),
        (0.0, 3.0, 0.0),
        (4.0, 1.0, 0.0),
        (1.5, 2.5, 0.0),
        (8.0, 6.0, 0.0),
        (-1.0, 2.0, 0.0),
        (3.0, 2.0, 0.9),
        (0.5, 0.2, 0.0),
    ]:
        dn_si, ds_si = dn * DELTA_N0, ds * DELTA_N0
        T_n, T_s, d, _, J = pt_si.eval(dn_si, ds_si, damage_in)
        T_n2, T_s2, d2, _, J2 = pt_mm.eval(dn_si * 1e3, ds_si * 1e3, damage_in)
        n_loading += 0.0 < d < 1.0 and damage_in == 0.0
        assert d2 == pytest.approx(d, rel=rtol, abs=0.0)
        np.testing.assert_allclose(
            np.array([T_n2, T_s2]) * 1e6, [T_n, T_s], rtol=rtol, atol=rtol * si["sigma_n"]
        )
        np.testing.assert_allclose(J2 * 1e9, J, rtol=10.0 * rtol, atol=10.0 * rtol * si["K_n"])
    assert n_loading >= 4


# ==============================================================================
# Precision
# ==============================================================================


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("delta_n0", [1.0e-9, 1.0e-6, 1.0e-3])
def test_f32_damage_round_trip(law_kind, delta_n0):
    """Damage stored in an f32 field and read back drives the next updates (f32 law).

    Load a mixed point past onset, keep the damage in an f32 field as tifem does, then
    probe unloading on the same ray, a point at another mixity that stays below the stored
    damage, and one that loads past it. The loading tangent matches the f64 law's.
    """
    _init(ti.f32)
    from ticonstit.Cohesive import CohesiveInput, CohesiveLaw

    params = _scaled_params(delta_n0)
    law32 = CohesiveLaw(params=params, law_kind=law_kind, ti_type=ti.f32)
    law64 = CohesiveLaw(params=params, law_kind=law_kind, ti_type=ti.f64)
    dmg = ti.field(ti.f32, shape=())
    out = ti.field(ti.f64, shape=(2, 7))

    @ti.func
    def _store(k, res):
        out[k, 0] = res.T_n
        out[k, 1] = res.T_s
        out[k, 2] = res.damage_out
        out[k, 3] = res.dTn_dn
        out[k, 4] = res.dTn_ds
        out[k, 5] = res.dTs_dn
        out[k, 6] = res.dTs_ds

    @ti.kernel
    def step(dn: ti.f32, ds: ti.f32, commit: ti.i32):
        inp = CohesiveInput(
            delta_n=dn, delta_s=ds, delta_max_in=0.0, damage_in=dmg[None], dt=0.0, eta=0.0
        )
        _store(0, law32.update(inp))
        _store(1, law64.update(inp))
        if commit:
            dmg[None] = out[0, 2]

    un, us = 0.6, 0.8
    s_load = 5.0 * delta_n0
    step(s_load * un, s_load * us, 1)
    d_load = float(dmg[None])
    assert 0.0 < d_load < 1.0

    K_n = params["K_n"]
    for frac in (0.999, 0.5, 0.01):
        step(frac * s_load * un, frac * s_load * us, 0)
        o = out.to_numpy()
        assert o[0, 2] == d_load
        assert o[0, 0] == pytest.approx((1.0 - d_load) * K_n * frac * s_load * un, rel=1e-5)
        assert o[0, 4] == 0.0 and o[0, 5] == 0.0

    # Another mixity, still below the stored damage: the stored value holds.
    step(1.5 * delta_n0 * 0.8, 1.5 * delta_n0 * 0.6, 0)
    assert out.to_numpy()[0, 2] == d_load

    # Another mixity past it: both laws load, with matching damage and tangent.
    step(8.0 * delta_n0 * 0.8, 8.0 * delta_n0 * 0.6, 0)
    o = out.to_numpy()
    assert o[0, 2] > d_load
    assert o[0, 2] == pytest.approx(o[1, 2], rel=1e-5)
    J32, J64 = o[0, 3:].reshape(2, 2), o[1, 3:].reshape(2, 2)
    np.testing.assert_allclose(J32, J64, rtol=1e-4, atol=1e-4 * np.abs(J64).max())


@pytest.mark.parametrize("law_kind", LAW_KINDS)
def test_f32_damage_never_exceeds_one(law_kind):
    """Just below the final opening the f32 quotient can round above 1; the damage may not.
    Where the damage is 1, traction and tangent are exactly zero."""
    _init(ti.f32)
    params = {
        "sigma_n": 0.6,
        "sigma_s": 0.6,
        "G_Ic": 0.9,
        "G_IIc": 0.9,
        "K_n": 1.0,
        "K_s": 1.0,
        "bk_eta": 1.45,
    }
    pt = _Point(law_kind, params, ti_type=ti.f32)
    n_failed = 0
    for x in (2.99999, 2.999999523162842, 2.9999997, 2.9999999, 3.0, 3.5):
        T_n, _, d, _, J = pt.eval(x, 0.0, 0.0)
        assert 0.0 <= d <= 1.0, f"damage {d!r} at opening {x!r}"
        assert T_n >= 0.0
        assert np.all(np.isfinite(J))
        if d == 1.0:
            n_failed += 1
            assert T_n == 0.0
            np.testing.assert_array_equal(J, np.zeros((2, 2)))
        else:
            assert J[0, 0] < 0.0
    assert n_failed >= 1


def _dtype_probe(default_fp, law_dtype, law_kind):
    """Outputs of one law at fixed states; identical whatever Taichi's default_fp."""
    _init(default_fp)
    pt = _Point(law_kind, ti_type=law_dtype)
    rng = np.random.default_rng(1418)
    rows = []
    for _ in range(64):
        s = rng.uniform(0.2, 8.0) * DELTA_N0
        phi = rng.uniform(0.0, 0.5 * math.pi)
        dn, ds = s * math.cos(phi), s * math.sin(phi)
        pt.delta_max = rng.uniform(0.0, 2.0) * s
        for damage_in in (0.0, 0.3, 0.9):
            T_n, T_s, d, delta_max_out, J = pt.eval(dn, ds, damage_in)
            rows.append([T_n, T_s, d, delta_max_out, *J.ravel()])
    return np.array(rows, dtype=np.float64)


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize("law_dtype", [ti.f32, ti.f64], ids=["f32_law", "f64_law"])
def test_law_results_do_not_depend_on_default_fp(law_kind, law_dtype):
    """The update computes in the law's dtype: an f64 law under default_fp=f32 does not round
    its openings to f32, and an f32 law under default_fp=f64 gives the same bits as under
    f32 (compared as integers, so signed zeros count)."""
    other = ti.f64 if law_dtype == ti.f32 else ti.f32
    same = _dtype_probe(law_dtype, law_dtype, law_kind)
    mixed = _dtype_probe(other, law_dtype, law_kind)
    np.testing.assert_array_equal(mixed.view(np.int64), same.view(np.int64))


# ==============================================================================
# Parameters
# ==============================================================================

# Both pure modes soften (delta_mf / delta_m0 = 1.2 and 1.05), B = 0.5 does not (0.794).
BRITTLE_MIXED = {
    "K_n": 1.0,
    "K_s": 16.0,
    "sigma_n": 1.0,
    "sigma_s": 8.0,
    "G_Ic": 0.6,
    "G_IIc": 2.1,
    "bk_eta": 1.0,
}


@pytest.mark.parametrize(
    "change, match",
    [
        ({"sigma_n": 0.0}, "sigma_n must be positive"),
        ({"K_s": -1.0e14}, "K_s must be positive"),
        ({"G_IIc": float("nan")}, "G_IIc must be positive"),
        ({"bk_eta": 0.0}, "bk_eta must be positive"),
        ({"eta_visc": -1.0}, "eta_visc must be non-negative"),
    ],
)
def test_construction_refuses_parameters_the_update_divides_by(change, match):
    _init()
    from ticonstit.Cohesive import CohesiveLaw

    with pytest.raises(ValueError, match=match):
        CohesiveLaw(params=dict(PARAMS, **change), law_kind="bk")


@pytest.mark.parametrize(
    "law_kind, params, B, ratio",
    [
        ("bilinear", dict(PARAMS, G_Ic=4.0), 0.0, 0.888889),
        ("bilinear", dict(PARAMS, K_s=1.0e10), 1.0, 0.00444444),
        ("bilinear", BRITTLE_MIXED, 0.5, 0.794118),
        ("bk", dict(BRITTLE_MIXED, bk_eta=2.0), 0.5, 0.573529),
    ],
    ids=["mode_i", "mode_ii", "mixed_only", "bk_mixed_only"],
)
def test_construction_warns_where_there_is_no_softening_branch(law_kind, params, B, ratio):
    """``delta_mf <= delta_m0`` at a sampled mixity: a warning names it, the law is built."""
    _init()
    from ticonstit.Cohesive import CohesiveLaw

    with pytest.warns(UserWarning, match="no softening branch") as record:
        law = CohesiveLaw(params=params, law_kind=law_kind)
    assert law.softening_ratio(B) == pytest.approx(ratio, rel=1e-5)
    assert law.softening_ratio(B) <= 1.0
    message = str(record[0].message)
    B_named = float(message.split("B = ")[1].split(",")[0])
    assert law.softening_ratio(B_named) <= 1.0


@pytest.mark.parametrize("law_dtype", [ti.f64, ti.f32], ids=["f64", "f32"])
@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize(
    "params",
    [
        PARAMS,
        # delta_mf / delta_m0 >= 20 at every mixity.
        dict(PARAMS, K_s=1.0e15, sigma_n=100.0e6, sigma_s=20.0e6, G_Ic=1.0e3, G_IIc=1.0e4),
        dict(PARAMS, bk_eta=0.5),
    ],
    ids=["demo", "stiff_shear", "bk_eta_half"],
)
def test_construction_gives_no_brittle_warning_for_softening_interfaces(
    params, law_kind, law_dtype
):
    _init()
    from ticonstit.Cohesive import CohesiveLaw

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*no softening branch")
        CohesiveLaw(params=params, law_kind=law_kind, ti_type=law_dtype)


def test_bk_exponent_is_checked_only_for_the_bk_blend():
    _init()
    from ticonstit.Cohesive import CohesiveLaw

    CohesiveLaw(params=dict(PARAMS, bk_eta=0.0), law_kind="bilinear")
    with pytest.raises(ValueError, match="bk_eta must be positive"):
        CohesiveLaw(params=dict(PARAMS, bk_eta=0.0), law_kind="bk")


@pytest.mark.parametrize(
    "law_dtype, K, warns",
    [(ti.f32, 1.0e16, True), (ti.f64, 1.0e16, False), (ti.f32, 1.0e14, False)],
    ids=["f32_stiff", "f64_stiff", "f32_ordinary"],
)
def test_construction_warns_when_the_softening_ratio_is_too_large_for_the_dtype(
    law_dtype, K, warns
):
    """10 MPa, 1000 J/m^2: delta_mf / delta_m0 is 2e5 at 1e16 Pa/m and 2e3 at 1e14 Pa/m. An
    f32 law keeps three digits of the traction up to about 1e4, an f64 law up to about 4e12."""
    _init()
    from ticonstit.Cohesive import CohesiveLaw

    params = dict(PARAMS, sigma_n=10.0e6, sigma_s=10.0e6, G_Ic=1.0e3, G_IIc=1.0e3, K_n=K, K_s=K)
    if warns:
        with pytest.warns(UserWarning, match="loses more than three digits"):
            law = CohesiveLaw(params=params, law_kind="bilinear", ti_type=law_dtype)
        assert law.softening_ratio(0.0) == pytest.approx(2.0e5, rel=1e-12)
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="CohesiveLaw")
            CohesiveLaw(params=params, law_kind="bilinear", ti_type=law_dtype)


@pytest.mark.parametrize("law_kind", LAW_KINDS)
def test_mixity_without_softening_branch_is_brittle(law_kind):
    """Elastic up to onset, fully damaged past it, at the mixity where delta_mf < delta_m0;
    the pure modes of the same material soften."""
    _init()
    with pytest.warns(UserWarning, match="no softening branch"):
        pt = _Point(law_kind, BRITTLE_MIXED)
    K = np.array([BRITTLE_MIXED["K_n"], BRITTLE_MIXED["K_s"]])
    # B = 0.5: onset 1 / sqrt(0.5 / 1 + 0.5 / 0.25).
    onset = 1.0 / math.sqrt(2.5)
    u = math.sqrt(0.5)

    for x in (0.2, 0.9, 0.999999):
        dn = ds = x * onset * u
        T_n, T_s, d, _, J = pt.eval(dn, ds)
        assert d == 0.0
        np.testing.assert_allclose([T_n, T_s], K * dn, rtol=1e-14)
        np.testing.assert_array_equal(J, np.diag(K))
    for x in (1.000001, 1.5, 10.0):
        dn = ds = x * onset * u
        T_n, T_s, d, _, J = pt.eval(dn, ds)
        assert d == 1.0
        assert T_n == 0.0 and T_s == 0.0
        np.testing.assert_array_equal(J, np.zeros((2, 2)))

    # Pure modes: a softening branch between onset and final opening.
    assert 0.0 < pt.eval(1.1, 0.0)[2] < 1.0
    assert 0.0 < pt.eval(0.0, 0.51)[2] < 1.0

    # Failure at the brittle mixity is kept.
    pt.step(1.5 * onset * u, 1.5 * onset * u)
    assert pt.eval(0.5, 0.0)[2] == 1.0


# ==============================================================================
# Benzeggagh-Kenane exponent
# ==============================================================================


@pytest.mark.parametrize("bk_eta", [1.0, 1.45, 3.0])
def test_bk_tangent_on_the_mode_i_axis_is_one_sided(bk_eta):
    """On the mode-I axis the slip column equals the forward (positive-slip) difference.

    The mixity gradient vanishes there, so this does not see the size of the B-K slope;
    the mixed-mode difference tests do.
    """
    _init()
    pt = _Point("bk", dict(PARAMS, bk_eta=bk_eta))
    dn = 2.0 * DELTA_N0
    _, _, d, _, J = pt.eval(dn, 0.0, 0.0)
    assert 0.0 < d < 1.0
    h = 1.0e-13
    forward = (pt.T(dn, h, 0.0) - pt.T(dn, 0.0, 0.0)) / h
    np.testing.assert_allclose(J[:, 1], forward, rtol=1e-5, atol=1e-5 * np.abs(J).max())


@pytest.mark.parametrize("bk_eta", [0.3, 0.5, 0.8])
def test_bk_exponent_below_one_gives_finite_results_at_pure_mode_i(bk_eta):
    """Below 1 the toughness slope is infinite at B = 0: the law still returns the bilinear
    mode-I traction and a finite tangent there, and the traction is continuous in the slip."""
    _init()
    pt = _Point("bk", dict(PARAMS, bk_eta=bk_eta))
    dn = 2.0 * DELTA_N0
    T_n, _, d, _, J = pt.eval(dn, 0.0, 0.0)
    assert d == pytest.approx(_bilinear_damage(dn, 0.0, "bk"), rel=1e-12)
    assert np.all(np.isfinite(J))
    assert J[0, 0] < 0.0
    for slip in (1.0e-16, 1.0e-12):
        T_n2, _, _, _, J2 = pt.eval(dn, slip, 0.0)
        assert np.all(np.isfinite(J2))
        assert T_n2 == pytest.approx(T_n, rel=1e-3)


# ==============================================================================
# Reference transcription
# ==============================================================================


def _reference_law(dn, ds, damage_in, law_kind, p=PARAMS):
    """Traction, damage and tangent from the textbook formulas in openings (NumPy, f64)."""
    Kn, Ks = p["K_n"], p["K_s"]
    dp = max(dn, 0.0)
    dm2 = dp * dp + ds * ds
    dm = math.sqrt(dm2)
    B = ds * ds / dm2 if dm2 > 0.0 else 0.0
    n0, s0 = p["sigma_n"] / Kn, p["sigma_s"] / Ks
    m0 = math.sqrt(1.0 / ((1.0 - B) / n0**2 + B / s0**2))
    GI, GII, eta = p["G_Ic"], p["G_IIc"], p["bk_eta"]
    if law_kind == "bk":
        Gc = GI + (GII - GI) * B**eta
        dG = (GII - GI) * eta * B ** (eta - 1.0)
    else:
        Gc = (1.0 - B) * GI + B * GII
        dG = GII - GI
    Ke = (1.0 - B) * Kn + B * Ks
    mf = 2.0 * Gc / (Ke * m0)
    dt = 0.0
    if dm >= mf:
        dt = 1.0
    elif dm > m0:
        dt = mf * (dm - m0) / (dm * (mf - m0))
    loading = dt > damage_in
    d = dt if loading else damage_in
    T = np.array([(1.0 - d) * Kn * dp + Kn * min(dn, 0.0), (1.0 - d) * Ks * ds])
    J = np.array([[Kn * ((1.0 - d) if dn > 0.0 else 1.0), 0.0], [0.0, (1.0 - d) * Ks]])
    if loading and dt < 1.0:
        h = mf - m0
        dd_dm = mf * m0 / (dm * dm * h)
        ratio = 1.0 - m0 / dm
        dd_dm0 = ratio * mf / h**2 - mf / (h * dm)
        dd_dmf = -ratio * m0 / h**2
        dB_dn = -2.0 * dp * ds * ds / dm2**2
        dB_ds = 2.0 * ds * dp * dp / dm2**2
        dm0_dB = -0.5 * m0**3 * (1.0 / s0**2 - 1.0 / n0**2)
        dmf_dB = mf * (dG / Gc - (Ks - Kn) / Ke - dm0_dB / m0)
        dd_dB = dd_dm0 * dm0_dB + dd_dmf * dmf_dB
        dd = np.array([dd_dm * dp / dm + dd_dB * dB_dn, dd_dm * ds / dm + dd_dB * dB_ds])
        J -= np.outer([Kn * dp, Ks * ds], dd)
    return T, d, J


@pytest.mark.parametrize("law_kind", LAW_KINDS)
@pytest.mark.parametrize(
    "params",
    [PARAMS, dict(PARAMS, K_s=1.0e15, G_IIc=2000.0), dict(PARAMS, K_n=1.0e16, K_s=3.0e15)],
    ids=["equal_K", "stiff_shear", "nanometre_onsets"],
)
def test_law_equals_the_reference_transcription(law_kind, params):
    """SI interface parameters, f64: traction, damage and tangent equal the formulas written
    in openings to 1e-10 relative, on loading and holding states away from any switch,
    in opening and in contact with slip."""
    _init()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*no softening branch")
        pt = _Point(law_kind, params)
    delta_n0 = params["sigma_n"] / params["K_n"]
    rng = np.random.default_rng(24)
    n_loading = n_holding = 0
    for _ in range(300):
        s = rng.uniform(1.05, 40.0) * delta_n0
        phi = rng.uniform(0.0, 0.5 * math.pi)
        dn, ds = s * math.cos(phi), s * math.sin(phi)
        if rng.uniform() < 0.3:
            dn = -dn  # contact with slip
        _, d_virgin, _ = _reference_law(dn, ds, 0.0, law_kind, params)
        if not 1e-6 < d_virgin < 1.0 - 1e-6:
            continue
        for damage_in in (0.0, min(d_virgin + 0.05, 0.999)):
            T_ref, d_ref, J_ref = _reference_law(dn, ds, damage_in, law_kind, params)
            T_n, T_s, d, _, J = pt.eval(dn, ds, damage_in)
            assert d == pytest.approx(d_ref, rel=1e-10)
            np.testing.assert_allclose(
                [T_n, T_s], T_ref, rtol=1e-10, atol=1e-10 * params["sigma_n"]
            )
            np.testing.assert_allclose(J, J_ref, rtol=1e-10, atol=1e-10 * params["K_n"])
            if damage_in == 0.0:
                n_loading += 1
            else:
                n_holding += 1
    assert n_loading > 50 and n_holding > 50
