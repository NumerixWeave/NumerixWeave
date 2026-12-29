"""``CohesiveLaw.secant_stiffness``: the positive unloading stiffness used by preconditioners."""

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
    "K_s": 2.0e14,
    "bk_eta": 1.45,
}
FLOOR = 1.0e-3


@pytest.fixture(scope="module", autouse=True)
def _taichi():
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _evaluate(law, openings):
    """``(damage, k_n, k_s, dTn_dn, dTs_ds)`` per ``(delta_n, delta_s)`` from an intact point."""
    n = len(openings)
    dn = ti.field(ti.f64, shape=n)
    ds = ti.field(ti.f64, shape=n)
    out = ti.Vector.field(5, ti.f64, shape=n)
    dn.from_numpy(np.array([o[0] for o in openings]))
    ds.from_numpy(np.array([o[1] for o in openings]))

    @ti.kernel
    def run():
        for i in range(n):
            res = law.update(
                CohesiveInput(
                    delta_n=dn[i], delta_s=ds[i], delta_max_in=0.0, damage_in=0.0, dt=0.0, eta=0.0
                )
            )
            k_n, k_s = law.secant_stiffness(res.damage_out, dn[i], FLOOR)
            out[i] = ti.Vector([res.damage_out, k_n, k_s, res.dTn_dn, res.dTs_ds])

    run()
    return out.to_numpy()


def test_secant_is_positive_where_the_consistent_tangent_softens():
    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    d0 = PARAMS["sigma_n"] / PARAMS["K_n"]
    s0 = PARAMS["sigma_s"] / PARAMS["K_s"]
    openings = [
        (0.5 * d0, 0.0),  # elastic
        (2.0 * d0, 0.0),  # softening, mode I
        (0.0, 3.0 * s0),  # softening, mode II
        (1.0e-3, 1.0e-3),  # past the final opening
        (-1.0e-6, 2.0 * s0),  # contact with sliding
    ]
    res = _evaluate(law, openings)
    damage, k_n, k_s, dTn_dn, dTs_ds = res.T
    K_n, K_s = PARAMS["K_n"], PARAMS["K_s"]
    keep = np.maximum(1.0 - damage, FLOOR)
    np.testing.assert_allclose(k_s, keep * K_s, rtol=1e-14)
    opening = [0, 1, 3]
    np.testing.assert_allclose(k_n[opening], keep[opening] * K_n, rtol=1e-14)
    # delta_n <= 0 is contact, as in the law's tangent: the full penalty stays.
    assert k_n[2] == K_n and k_n[4] == K_n
    assert np.all(k_n > 0.0) and np.all(k_s > 0.0)

    np.testing.assert_allclose(k_n[0], K_n, rtol=1e-14)  # elastic: secant is the tangent
    assert dTn_dn[1] < 0.0 < k_n[1]  # softening: tangent negative, secant positive
    assert dTs_ds[2] < 0.0 < k_s[2]
    assert damage[3] == 1.0
    np.testing.assert_allclose([k_n[3], k_s[3]], [FLOOR * K_n, FLOOR * K_s], rtol=1e-14)
