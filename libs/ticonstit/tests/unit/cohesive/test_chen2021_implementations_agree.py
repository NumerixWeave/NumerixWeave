"""The Chen-2021 device trial, its ``Chen2021Law`` wrapper and the NumPy batch oracle agree.

Grid: opening, compression, softening, fully failed, unloading below accepted damage and
the history boundary ``z_n == zhat``, for a demo-scale, a unit-scale and a tiny-``s0``
parameter set (CPU, f64).
"""

import gc
import itertools

import numpy as np
import pytest
import taichi as ti

from ticonstit.CohesiveChen2021 import Chen2021Law, chen2021_trial, resolve_chen2021_params
from ticonstit.CompositeLocalCZM import _chen2021_host_batch

pytestmark = pytest.mark.taichi

PARAM_SETS = {
    "demo": {"t0n": 30.0e6, "t0t": 40.0e6, "GIc": 100.0, "GIIc": 150.0, "eta": 0.99},
    "unit": {"t0n": 180.0, "t0t": 140.0, "GIc": 0.5, "GIIc": 0.9, "eta": 0.9},
    "tiny_s0": {"t0n": 1.0e9, "t0t": 1.0e9, "GIc": 1.0e-3, "GIIc": 1.0e-3, "eta": 0.5},
}
_SN = (-2.0, -0.5, 0.0, 0.3, 0.999, 1.0, 1.0001, 1.5, 3.0, 10.0, 1e3)
_ST1 = (-3.0, -1.0, 0.0, 0.5, 1.0, 1.2, 5.0)
_ST2 = (0.0, 0.7, -2.0)
_ZN = (0.0, 0.2, 0.9, 1.0, "zhat")


@pytest.fixture
def _ti_f64():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False)
    yield
    gc.collect()
    ti.reset()


def _grid(p):
    rows = []
    for a, b, c, zn in itertools.product(_SN, _ST1, _ST2, _ZN):
        s = (a * p.s0n, b * p.s0t, c * p.s0t)
        if zn == "zhat":
            zn = float(_chen2021_host_batch(np.array([s]), np.array([0.0]), p)[3][0])
        rows.append((*s, zn))
    return np.array(rows, dtype=np.float64)


def _device_trial(pts, p):
    n = pts.shape[0]
    inp = ti.Vector.field(4, ti.f64, shape=n)
    par = ti.field(ti.f64, shape=5)
    t_out = ti.Vector.field(3, ti.f64, shape=n)
    c_out = ti.Matrix.field(3, 3, ti.f64, shape=n)
    s_out = ti.Vector.field(3, ti.f64, shape=n)
    inp.from_numpy(pts)
    par.from_numpy(np.array([p.K_n, p.K_t, p.s0n, p.s0t, p.eta]))

    @ti.kernel
    def run():
        for i in range(n):
            t, c, z, zhat, q = chen2021_trial(
                inp[i][0], inp[i][1], inp[i][2], inp[i][3], par[0], par[1], par[2], par[3], par[4]
            )
            t_out[i] = t
            c_out[i] = c
            s_out[i] = ti.Vector([z, zhat, q])

    run()
    return t_out.to_numpy(), c_out.to_numpy(), s_out.to_numpy()


@pytest.mark.parametrize("name", sorted(PARAM_SETS))
def test_device_trial_matches_the_numpy_oracle(_ti_f64, name):
    p = resolve_chen2021_params(PARAM_SETS[name])
    pts = _grid(p)
    t_d, c_d, s_d = _device_trial(pts, p)
    t_h, c_h, z_h, zhat_h, q_h = _chen2021_host_batch(pts[:, :3].copy(), pts[:, 3].copy(), p)

    # Device and host floating-point results may differ in the last bits.
    for device, host in ((t_d, t_h), (s_d[:, 0], z_h), (s_d[:, 1], zhat_h), (s_d[:, 2], q_h)):
        rtol = 8 * np.finfo(host.dtype).eps
        np.testing.assert_allclose(device, host, rtol=rtol, atol=rtol * np.max(np.abs(host)))
    eps = np.finfo(np.float64).eps
    atol = 8 * eps * max(p.K_n, p.K_t)
    z_n = pts[:, 3]
    # The tangent is discontinuous at the loading/unloading boundary zhat == z_n.
    near_history = (q_h > 1.0) & (zhat_h < 1.0) & (np.abs(zhat_h - z_n) <= 8 * eps)
    other_side = near_history & ~np.isclose(c_d, c_h, rtol=0.0, atol=atol).all(axis=(1, 2))
    np.testing.assert_allclose(c_d[~other_side], c_h[~other_side], rtol=0.0, atol=atol)
    assert np.count_nonzero(other_side) <= 0.01 * len(pts)
    if np.any(other_side):
        h = zhat_h[other_side]
        opposite_history = np.where(h >= z_n[other_side], np.nextafter(h, 1.0), h)
        _, c_other, *_ = _chen2021_host_batch(pts[other_side, :3], opposite_history, p)
        np.testing.assert_allclose(c_d[other_side], c_other, rtol=0.0, atol=atol)


@pytest.mark.parametrize("name", sorted(PARAM_SETS))
def test_law_wrapper_is_the_device_trial(_ti_f64, name):
    p = resolve_chen2021_params(PARAM_SETS[name])
    pts = _grid(p)
    t_d, c_d, s_d = _device_trial(pts, p)
    law = Chen2021Law(params=p)
    for i, row in enumerate(pts):
        r = law.eval(*row)
        np.testing.assert_array_equal(r["t"], t_d[i])
        np.testing.assert_array_equal(r["tangent"], c_d[i])
        assert (r["z"], r["zhat"], r["q"]) == tuple(s_d[i])
