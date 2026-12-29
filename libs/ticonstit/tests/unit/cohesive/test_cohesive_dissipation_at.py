"""``CohesiveLaw.dissipation_at``: the incremental dissipation at the parameters of one point.

At the law's own parameters it is ``dissipation`` to the last bit; at other parameters it is
the dissipation of the law built with them, and a region whose toughnesses are scaled by
``f`` dissipates ``f G_c`` on full separation.
"""

import numpy as np
import pytest
import taichi as ti

from ticonstit.Cohesive import CohesiveInput, CohesiveLaw

PARAMS = {
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e14,
    "K_s": 4.0e13,
    "bk_eta": 1.45,
}


@pytest.fixture(autouse=True)
def _taichi(bit_identity_init_kwargs):
    ti.init(arch=ti.cpu, default_fp=ti.f64, **bit_identity_init_kwargs)
    yield
    ti.reset()


def _law(kind="bk", **over):
    return CohesiveLaw({**PARAMS, **over}, law_kind=kind, ti_type=ti.f64)


def _openings():
    rng = np.random.default_rng(11)
    dn = np.concatenate([rng.uniform(-2e-6, 2e-5, 300), [0.0, 4e-7, 2e-6, -1e-6]])
    ds = np.concatenate([rng.uniform(0.0, 3e-5, 300), [2e-6, 0.0, 0.0, 3e-6]])
    d0 = np.where(np.arange(dn.size) % 3 == 0, 0.4, 0.0)
    return dn, ds, d0


def _evaluate(law, dn_np, ds_np, d0_np, point=None, serial=False):
    """Return dissipation, its slopes, both damages, traction, history and tangent.

    A serial walk threads the damage from one opening to the next.
    """
    n = dn_np.size
    f_in = ti.Vector.field(3, ti.f64, shape=n)
    f_in.from_numpy(np.stack([dn_np, ds_np, d0_np], 1))
    out = ti.Vector.field(12, ti.f64, shape=n)
    p = ti.Vector.field(len(CohesiveLaw.POINT_PARAMS), ti.f64, shape=())
    regional = point is not None
    if regional:
        p[None] = ti.Vector(list(point))

    @ti.func
    def outputs(r, u):
        return ti.Vector(
            [
                r.m,
                r.dm_dn,
                r.dm_ds,
                r.damage_out,
                u.damage_out,
                u.T_n,
                u.T_s,
                u.delta_max_out,
                u.dTn_dn,
                u.dTn_ds,
                u.dTs_dn,
                u.dTs_ds,
            ]
        )

    @ti.func
    def one(i, d0):
        inp = CohesiveInput(
            delta_n=f_in[i][0], delta_s=f_in[i][1], delta_max_in=0.0, damage_in=d0, dt=1.0, eta=0.0
        )
        if ti.static(regional):
            r = law.dissipation_at(inp, 0.0, 0.0, p[None])
            u = law.update_at(inp, p[None])
            out[i] = outputs(r, u)
        else:
            r = law.dissipation(inp, 0.0, 0.0)
            u = law.update(inp)
            out[i] = outputs(r, u)
        return out[i][3]

    @ti.kernel
    def batch():
        for i in range(n):
            one(i, f_in[i][2])

    @ti.kernel
    def walk():
        ti.loop_config(serialize=True)
        d = ti.f64(0.0)
        for i in range(n):
            d = one(i, d)

    walk() if serial else batch()
    return out.to_numpy()


@pytest.mark.parametrize("kind", ["bk", "bilinear"])
def test_dissipation_at_the_laws_own_parameters_is_dissipation_bit_for_bit(kind):
    law = _law(kind)
    args = _openings()
    own = _evaluate(law, *args)
    at = _evaluate(law, *args, point=law.point_params())
    assert np.array_equal(own, at)
    assert np.array_equal(at[:, 3], at[:, 4])  # trial damage is the one of update_at
    assert (own[:, 0] > 0).sum() > 50  # the sample dissipates


@pytest.mark.parametrize("kind", ["bk", "bilinear"])
@pytest.mark.parametrize("eta_visc", [0.0, 0.3])
def test_dissipation_at_other_parameters_is_the_law_built_with_them(kind, eta_visc):
    other = {"sigma_n": 15.0e6, "G_Ic": 560.0, "G_IIc": 400.0, "K_s": 1.2e14, "bk_eta": 2.0}
    law = _law(kind, eta_visc=eta_visc)
    args = _openings()
    at = _evaluate(law, *args, point=law.point_params(**other))
    built = _evaluate(_law(kind, eta_visc=eta_visc, **other), *args)
    assert np.array_equal(at[:, 3], at[:, 4])
    assert np.all(at[:, 0] >= 0)
    assert np.array_equal(at, built)


@pytest.mark.parametrize(("mode", "angle"), [("I", 0.0), ("II", 0.5 * np.pi), ("mixed", 0.6)])
def test_a_region_with_scaled_toughness_dissipates_its_scaled_toughness(mode, angle):
    """Strengths and toughnesses scaled by f = 0.999 (a 0.1 % weaker region) and by 2: a
    monotone separation at fixed mixity to past the final opening dissipates f G_c(B)."""
    law = _law()
    B = np.sin(angle) ** 2 / (np.cos(angle) ** 2 + np.sin(angle) ** 2)
    t = np.linspace(0.0, 2.0e-4, 801)[1:]
    dn, ds = t * np.cos(angle), t * np.sin(angle)
    zeros = np.zeros_like(t)
    base = _evaluate(law, dn, ds, zeros, serial=True)
    w = B ** PARAMS["bk_eta"]
    gc = PARAMS["G_Ic"] * (1 - w) + PARAMS["G_IIc"] * w
    assert base[:, 0].sum() == pytest.approx(gc, rel=1e-12)
    assert base[-1, 3] == 1.0
    for f in (0.999, 2.0):
        point = law.point_params(
            sigma_n=f * PARAMS["sigma_n"],
            sigma_s=f * PARAMS["sigma_s"],
            G_Ic=f * PARAMS["G_Ic"],
            G_IIc=f * PARAMS["G_IIc"],
        )
        scaled = _evaluate(law, dn, ds, zeros, point=point, serial=True)
        assert scaled[-1, 3] == 1.0
        assert scaled[:, 0].sum() == pytest.approx(f * gc, rel=1e-12)


@pytest.mark.parametrize("path", ["global", "regional"])
def test_bk_eta_below_half_with_equal_toughnesses_is_finite_at_zero_shear(path):
    """G_Ic == G_IIc makes G_c independent of the mixity, so its derivative is exactly zero;
    with bk_eta = 0.25 the power ``a_s^(2 eta - 1)`` is infinite at zero shear and must not be
    formed (0 * inf = NaN). Softening and saturated points, pure opening, exactly zero shear."""
    equal = {"G_Ic": 500.0, "G_IIc": 500.0, "bk_eta": 0.25}
    dn = np.array([4.0e-6, 1.0e-5, 4.0e-6, 1.0e-4])
    ds = np.zeros_like(dn)
    d0 = np.array([0.0, 0.0, 0.5, 0.0])
    if path == "global":
        law = _law(**equal)
        r = _evaluate(law, dn, ds, d0)
    else:
        law = _law()  # global bk_eta 1.45, unequal toughnesses; the point carries the case
        r = _evaluate(law, dn, ds, d0, point=law.point_params(**equal))
    assert np.isfinite(r).all(), r
    assert (r[:3, 0] > 0.0).all()  # softening: the points dissipate
    assert np.array_equal(r[:, 2], np.zeros(4))  # no shear slope at zero shear
    # The normal slope is that of the law with the mixity term absent: bk_eta does not matter.
    ref = _evaluate(_law(**{**equal, "bk_eta": 1.0}), dn, ds, d0)
    assert np.array_equal(r[:, :2], ref[:, :2])
