"""Field axpy / dot_into: reference against NumPy, path selection, and a device-only CG step."""

import sys
import types

import numpy as np
import pytest
import taichi as ti

from tisolvers import _nw_engine
from tisolvers.utils import native_field
from tisolvers.utils.transfer_guard import TransferGuard


def _soa_vector(n, length, dtype):
    v = ti.Vector.field(n, dtype)
    for k in range(n):
        ti.root.dense(ti.i, length).place(v.get_scalar_field(k))
    return v


def _pair(layout, dtype):
    if layout == "scalar":
        return ti.field(dtype, shape=(13, 4)), ti.field(dtype, shape=(13, 4))
    if layout == "vector":
        return ti.Vector.field(3, dtype, shape=31), ti.Vector.field(3, dtype, shape=31)
    if layout == "soa":
        return _soa_vector(3, 31, dtype), _soa_vector(3, 31, dtype)
    return ti.Matrix.field(3, 3, dtype, shape=7), ti.Matrix.field(3, 3, dtype, shape=7)


def _paths():
    paths = [_nw_engine.REFERENCE]
    if _nw_engine.supports(native_field.AXPY, arch=_nw_engine.current_arch_name()):
        paths.append(_nw_engine.NATIVE)
    return paths


@pytest.mark.parametrize("layout", ["scalar", "vector", "soa", "matrix"])
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_axpy_and_dot_into_match_numpy(layout, dtype):
    np_dtype = np.float64 if dtype == ti.f64 else np.float32
    rng = np.random.default_rng(5)
    for path in _paths():
        x, y = _pair(layout, dtype)
        xv = rng.standard_normal(x.to_numpy().shape).astype(np_dtype)
        yv = rng.standard_normal(y.to_numpy().shape).astype(np_dtype)
        x.from_numpy(xv)
        y.from_numpy(yv)
        alpha = ti.field(ti.f64, shape=())
        alpha[None] = 0.625
        out = ti.field(ti.f64, shape=())
        previous = _nw_engine.set_path_override(path)
        try:
            native_field.axpy(alpha, x, y, scale=-1.0)
            native_field.dot_into(out, x, y)
        finally:
            _nw_engine.set_path_override(previous)
        expected = (yv.astype(np.float64) - 0.625 * xv.astype(np.float64)).astype(np_dtype)
        eps = np.finfo(np_dtype).eps
        np.testing.assert_allclose(
            y.to_numpy(), expected, rtol=0, atol=4 * eps * (np.abs(xv) + np.abs(yv)).max()
        )
        products = xv.astype(np.float64) * y.to_numpy().astype(np.float64)
        # Products are exact in f64 for f32 data; n u sum|p| bounds the f64 summation error.
        assert (
            abs(out[None] - products.sum())
            <= products.size * np.finfo(np.float64).eps * np.abs(products).sum()
        )


def test_guarded_update_and_number_coefficient():
    x = ti.field(ti.f64, shape=9)
    x.from_numpy(np.arange(9.0))
    valid = ti.field(ti.i32, shape=())
    native_field.axpy(2.0, x, x, valid=valid)
    np.testing.assert_array_equal(x.to_numpy(), np.arange(9.0))
    valid[None] = 1
    native_field.axpy(2.0, x, x, valid=valid)
    np.testing.assert_array_equal(x.to_numpy(), 3 * np.arange(9.0))


def test_cg_step_has_no_host_transfer():
    n = 128
    rng = np.random.default_rng(6)
    d = rng.uniform(1.0, 3.0, n)
    pv = rng.standard_normal(n)
    p, Ap, r, x = (ti.field(ti.f64, shape=n) for _ in range(4))
    rr, pAp, alpha = (ti.field(ti.f64, shape=()) for _ in range(3))
    ok = ti.field(ti.i32, shape=())
    p.from_numpy(pv)
    Ap.from_numpy(d * pv)
    r.from_numpy(pv)

    @ti.kernel
    def coefficient():
        ok[None] = 0
        alpha[None] = 0.0
        if pAp[None] > 0.0:
            alpha[None] = rr[None] / pAp[None]
            ok[None] = 1

    for path in _paths():
        x.fill(0.0)
        r.from_numpy(pv)
        previous = _nw_engine.set_path_override(path)
        try:
            with TransferGuard() as guard:
                native_field.dot_into(rr, r, r)
                native_field.dot_into(pAp, p, Ap)
                coefficient()
                native_field.axpy(alpha, p, x, valid=ok)
                native_field.axpy(alpha, Ap, r, scale=-1.0, valid=ok)
        finally:
            _nw_engine.set_path_override(previous)
        guard.assert_at_most()
        a = (pv @ pv) / (pv @ (d * pv))
        np.testing.assert_allclose(x.to_numpy(), a * pv, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(r.to_numpy(), pv - a * d * pv, rtol=1e-12, atol=1e-12)


def test_reference_is_selected_unless_engine_and_qualification_agree(monkeypatch):
    arch = _nw_engine.current_arch_name()
    if _nw_engine.engine() is None:
        assert native_field.selected_path(native_field.AXPY, ti.f64) == _nw_engine.REFERENCE
        previous = _nw_engine.set_path_override(_nw_engine.NATIVE)
        try:
            with pytest.raises(RuntimeError, match="was requested"):
                native_field.selected_path(native_field.AXPY, ti.f64)
        finally:
            _nw_engine.set_path_override(previous)

    fake = types.SimpleNamespace(CAPABILITIES_VERSION=1, supports=lambda operation, **query: True)
    monkeypatch.setattr(ti, "nw", fake, raising=False)
    assert native_field.selected_path(native_field.AXPY, ti.f64) == _nw_engine.REFERENCE
    monkeypatch.setattr(native_field, "QUALIFIED", frozenset({(native_field.AXPY, "f64", arch)}))
    assert native_field.selected_path(native_field.AXPY, ti.f64) == _nw_engine.NATIVE
    assert native_field.selected_path(native_field.AXPY, ti.f32) == _nw_engine.REFERENCE
    monkeypatch.setattr(fake, "CAPABILITIES_VERSION", 0)
    assert native_field.selected_path(native_field.AXPY, ti.f64) == _nw_engine.REFERENCE
    previous = _nw_engine.set_path_override(_nw_engine.REFERENCE)
    try:
        monkeypatch.setattr(fake, "CAPABILITIES_VERSION", 1)
        assert native_field.selected_path(native_field.AXPY, ti.f64) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)
    assert "taichi" in sys.modules
