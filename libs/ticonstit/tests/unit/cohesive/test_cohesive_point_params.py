"""``CohesiveLaw.update_at``: the law evaluated with the parameters of one point.

A law with parameters ``p`` and any law of the same kind evaluated at ``p`` are the same
computation: tractions, damage and tangent agree to the last bit, and so does the secant.
``point_params`` builds the vector and checks it as the constructor checks a card.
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
OTHER = {
    "sigma_n": 15.0e6,
    "sigma_s": 48.0e6,
    "G_Ic": 560.0,
    "G_IIc": 400.0,
    "K_n": 2.0e14,
    "K_s": 1.2e14,
    "bk_eta": 2.0,
}
FLOOR = 1.0e-3


@pytest.fixture(scope="module", autouse=True)
def _taichi():
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _openings():
    """Openings from elastic through softening to fully open, in mode I, II, mixed and contact,
    each from an intact point and from a damaged one."""
    rng = np.random.default_rng(7)
    dn = np.concatenate([rng.uniform(-2e-6, 2e-5, 60), [0.0, 1e-7, 4e-7, -1e-6]])
    ds = np.concatenate([rng.uniform(0.0, 3e-5, 60), [2e-6, 0.0, 0.0, 3e-6]])
    damage = np.where(np.arange(dn.size) % 3 == 0, 0.4, 0.0)
    return dn, ds, damage


def _evaluate(law, point=None):
    """``(T_n, T_s, damage, dTn_dn, dTn_ds, dTs_dn, dTs_ds, k_n, k_s)`` per opening."""
    dn_np, ds_np, d_np = _openings()
    n = dn_np.size
    dn, ds, d0 = (ti.field(ti.f64, shape=n) for _ in range(3))
    dn.from_numpy(dn_np)
    ds.from_numpy(ds_np)
    d0.from_numpy(d_np)
    out = ti.Vector.field(9, ti.f64, shape=n)
    p = ti.Vector.field(len(CohesiveLaw.POINT_PARAMS), ti.f64, shape=())
    regional = point is not None
    if regional:
        p[None] = ti.Vector(list(point))

    @ti.kernel
    def run():
        for i in range(n):
            inp = CohesiveInput(
                delta_n=dn[i], delta_s=ds[i], delta_max_in=0.0, damage_in=d0[i], dt=1.0, eta=0.0
            )
            res = law.update(inp)
            k_n, k_s = law.secant_stiffness(res.damage_out, dn[i], FLOOR)
            if ti.static(regional):
                res = law.update_at(inp, p[None])
                k_n, k_s = law.secant_stiffness_at(res.damage_out, dn[i], FLOOR, p[None])
            out[i] = ti.Vector(
                [
                    res.T_n,
                    res.T_s,
                    res.damage_out,
                    res.dTn_dn,
                    res.dTn_ds,
                    res.dTs_dn,
                    res.dTs_ds,
                    k_n,
                    k_s,
                ]
            )

    run()
    return out.to_numpy()


@pytest.mark.parametrize("law_kind", ["bk", "bilinear"])
@pytest.mark.parametrize("eta_visc", [0.0, 0.5], ids=["rate_independent", "viscous"])
def test_update_at_a_point_equals_the_law_built_with_its_parameters(law_kind, eta_visc):
    base = CohesiveLaw(params={**PARAMS, "eta_visc": eta_visc}, law_kind=law_kind)
    other = CohesiveLaw(params={**OTHER, "eta_visc": eta_visc}, law_kind=law_kind)

    at_point = _evaluate(base, point=base.point_params(**OTHER))
    own = _evaluate(other)
    np.testing.assert_array_equal(at_point, own)
    # Different parameters give a different answer: the comparison is not vacuous.
    assert not np.array_equal(own, _evaluate(base))


def test_update_at_the_laws_own_parameters_equals_update():
    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    np.testing.assert_array_equal(_evaluate(law, point=law.point_params()), _evaluate(law))


def test_point_params_orders_changes_and_keeps_the_rest():
    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    vector = law.point_params(sigma_n=1.0e6, K_s=5.0e13)
    expected = {**PARAMS, "sigma_n": 1.0e6, "K_s": 5.0e13}
    np.testing.assert_array_equal(vector, [expected[name] for name in CohesiveLaw.POINT_PARAMS])
    assert law.host_params == {**PARAMS, "eta_visc": 0.0}


def test_point_params_refuses_unknown_and_invalid_values():
    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    with pytest.raises(ValueError, match=r"unknown parameter\(s\) \['eta_visc'\]"):
        law.point_params(eta_visc=1.0)
    with pytest.raises(ValueError, match="G_Ic must be positive and finite"):
        law.point_params(G_Ic=-1.0)
    with pytest.raises(ValueError, match="K_n must be positive and finite"):
        law.point_params(K_n=float("inf"))


def test_point_params_warns_like_the_constructor():
    """A stiffness too low for the strength leaves no softening branch, as for a card."""
    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    with pytest.warns(UserWarning, match="no softening branch"):
        law.point_params(K_n=1.0e10, K_s=1.0e10)
