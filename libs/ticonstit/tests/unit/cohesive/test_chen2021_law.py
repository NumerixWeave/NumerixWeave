"""Frictionless Chen-2021 interface: parameter mapping, validation and device evaluation."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.CohesiveChen2021 import Chen2021Law, resolve_chen2021_params

P0_RAW = {
    "t0n": 53.0,
    "t0t": 105.0,
    "GIc": 0.5,
    "GIIc": 0.9,
    "eta": 0.99,
    "mu_interface": 0.0,
}


@pytest.fixture
def _ti_f64():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def test_mapping_matches_the_paper_formula():
    p = resolve_chen2021_params(P0_RAW)
    # 280900 / 612500 are the decimal roundings of the mapping; ``1-0.99`` is not
    # binary-exact, so the table values hold at 1e-14 and the formula exactly.
    assert p.K_n == pytest.approx(280900.0, rel=1e-14)
    assert p.K_t == pytest.approx(612500.0, rel=1e-14)
    eta = P0_RAW["eta"]
    assert p.K_n == P0_RAW["t0n"] ** 2 / (2.0 * (1.0 - eta) * P0_RAW["GIc"])
    assert p.K_t == P0_RAW["t0t"] ** 2 / (2.0 * (1.0 - eta) * P0_RAW["GIIc"])
    assert p.s0n == P0_RAW["t0n"] / p.K_n
    assert p.s0t == P0_RAW["t0t"] / p.K_t
    assert p.scn == 2.0 * P0_RAW["GIc"] / P0_RAW["t0n"]
    assert p.sct == 2.0 * P0_RAW["GIIc"] / P0_RAW["t0t"]
    assert p.mu_interface == 0.0


def test_rejects_nonzero_friction_and_overdetermined_stiffness():
    with pytest.raises(ValueError, match="frictionless"):
        resolve_chen2021_params({**P0_RAW, "mu_interface": 0.1})
    with pytest.raises(ValueError, match="overdetermined"):
        resolve_chen2021_params({**P0_RAW, "K_n": 1.0})


def test_device_onset_and_virgin_elastic_branch(_ti_f64):
    p = resolve_chen2021_params(P0_RAW)
    law = Chen2021Law(params=p)
    elastic = law.eval(0.5 * p.s0n, 0.0, 0.0, 0.0)
    assert elastic["q"] == pytest.approx(0.5, rel=0, abs=1e-14)
    assert elastic["z"] == pytest.approx(0.0, abs=1e-15)
    assert elastic["t"][0] == pytest.approx(0.5 * p.t0n, rel=1e-14)
    onset = law.eval(p.s0n, 0.0, 0.0, 0.0)
    assert onset["q"] == pytest.approx(1.0, rel=0, abs=1e-14)
    assert onset["z"] == pytest.approx(0.0, abs=1e-15)
    assert onset["t"][0] == pytest.approx(p.t0n, rel=1e-14)
    abandoned = np.array([0.2])
    trial = law.eval(5.0 * p.s0n, 0.0, 0.0, float(abandoned[0]))
    assert trial["z"] > abandoned[0]
    assert abandoned[0] == 0.2


def test_unequal_toughness_tangent_has_the_gc_ratio_reciprocity_mismatch(_ti_f64):
    law = Chen2021Law({"t0n": 180.0, "t0t": 140.0, "GIc": 0.5, "GIIc": 0.9, "eta": 0.9})
    p = law._host
    result = law.eval(2.0 * p.s0n, 2.0 * p.s0t, 0.0, 0.0)
    C = result["tangent"]
    assert C[0, 1] != pytest.approx(C[1, 0])
    assert C[0, 1] / C[1, 0] == pytest.approx(p.GIc / p.GIIc, rel=2.0e-13)
