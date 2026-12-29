"""Field copy / fill / scale / axpy / dot_into: reference against NumPy, native against
reference, path selection, and a device-only CG step."""

import sys
import types

import numpy as np
import pytest
import taichi as ti

from tisolvers import _nw_engine
from tisolvers.utils import native_field
from tisolvers.utils.backend import resolve_reduce_dtype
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
    monkeypatch.setattr(native_field, "QUALIFIED", frozenset())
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


_ALL_OPERATIONS = (
    native_field.COPY,
    native_field.FILL,
    native_field.SCALE,
    native_field.AXPY,
    native_field.DOT_INTO,
)


@pytest.mark.parametrize(
    "arch", ["x64", "arm64", "cuda", "metal", "vulkan"], ids=lambda a: f"on_{a}"
)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
@pytest.mark.parametrize("operation", _ALL_OPERATIONS)
def test_default_selection_per_dtype_and_arch(monkeypatch, arch, dtype, operation):
    """On an engine that provides the operations the default is native in f32 and f64 on
    x64, arm64 and CUDA and the reference elsewhere; the reference override always gives the
    reference."""
    fake = types.SimpleNamespace(CAPABILITIES_VERSION=1, supports=lambda operation, **query: True)
    monkeypatch.setattr(ti, "nw", fake, raising=False)
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert native_field.selected_path(operation, dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert native_field.selected_path(operation, dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


def test_qualified_operation_missing_from_the_engine_takes_the_reference(monkeypatch):
    fake = types.SimpleNamespace(CAPABILITIES_VERSION=1, supports=lambda operation, **query: False)
    monkeypatch.setattr(ti, "nw", fake, raising=False)
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: "cuda")
    for operation in _ALL_OPERATIONS:
        assert native_field.selected_path(operation, ti.f64) == _nw_engine.REFERENCE
    previous = _nw_engine.set_path_override(_nw_engine.NATIVE)
    try:
        for operation in _ALL_OPERATIONS:
            with pytest.raises(RuntimeError, match="was requested"):
                native_field.selected_path(operation, ti.f64)
    finally:
        _nw_engine.set_path_override(previous)


_WHOLE_FIELD_OPERATIONS = (native_field.COPY, native_field.FILL, native_field.SCALE)


def _np_dtype(dtype):
    return np.float64 if dtype == ti.f64 else np.float32


def _assert_same_bits(actual, expected):
    """Equal shape and identical bit patterns (signed zeros included)."""
    actual = np.ascontiguousarray(actual)
    expected = np.ascontiguousarray(expected, dtype=actual.dtype)
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def _with_path(path, call):
    previous = _nw_engine.set_path_override(path)
    try:
        call()
    finally:
        _nw_engine.set_path_override(previous)


def _backend_has_f64():
    return resolve_reduce_dtype(ti.f32) == ti.f64


def _backend_has_sparse():
    from taichi._lib import core as _ti_core

    arch = ti.lang.impl.current_cfg().arch
    return bool(_ti_core.is_extension_supported(arch, _ti_core.Extension.sparse))


def _skip_f64_fields_without_f64(dtype):
    if dtype == ti.f64 and not _backend_has_f64():
        pytest.skip("this backend has no f64")


@pytest.mark.bit_identity
@pytest.mark.parametrize("layout", ["scalar", "vector", "soa", "matrix"])
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_copy_fill_scale_reference_is_exact(layout, dtype):
    _skip_f64_fields_without_f64(dtype)
    np_dtype = _np_dtype(dtype)
    rng = np.random.default_rng(7)
    src, dst = _pair(layout, dtype)
    filled, filled_from_field = _pair(layout, dtype)
    scaled, _ = _pair(layout, dtype)
    # Coefficient fields of the operand dtype, so the f32 case needs no f64 on the device.
    alpha = ti.field(dtype, shape=())
    value = ti.field(dtype, shape=())
    xv = rng.standard_normal(src.to_numpy().shape).astype(np_dtype)
    xv.flat[0] = -0.0
    src.from_numpy(xv)
    scaled.from_numpy(xv)
    alpha[None] = -1.25
    value[None] = -2.5

    def run():
        native_field.copy(dst, src)
        native_field.fill(filled, 0.1)
        native_field.fill(filled_from_field, value)
        native_field.scale(0.3, scaled)
        native_field.scale(alpha, scaled)

    _with_path(_nw_engine.REFERENCE, run)
    _assert_same_bits(dst.to_numpy(), xv)
    _assert_same_bits(src.to_numpy(), xv)
    _assert_same_bits(filled.to_numpy(), np.full(xv.shape, np_dtype(0.1), dtype=np_dtype))
    _assert_same_bits(filled_from_field.to_numpy(), np.full(xv.shape, -2.5, dtype=np_dtype))
    # One rounding of each coefficient to the field dtype, one product per step.
    _assert_same_bits(scaled.to_numpy(), np_dtype(-1.25) * (np_dtype(0.3) * xv))


def _run_whole_field(operation, a, b, src, coefficient):
    """The calls of one operation: copy into a; fill a by a number and b by a field; scale a
    by a number, then by a field."""
    if operation == native_field.COPY:
        native_field.copy(a, src)
    elif operation == native_field.FILL:
        native_field.fill(a, 0.1)
        native_field.fill(b, coefficient)
    else:
        native_field.scale(-1.5, a)
        native_field.scale(coefficient, a)


@pytest.mark.bit_identity
@pytest.mark.parametrize("operation", _WHOLE_FIELD_OPERATIONS)
@pytest.mark.parametrize("layout", ["scalar", "vector", "soa", "matrix"])
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_native_copy_fill_scale_match_reference_bitwise(operation, layout, dtype):
    arch = _nw_engine.current_arch_name()
    if not _backend_has_f64():
        pytest.skip("the engine passes update coefficients as f64 kernel arguments")
    if not _nw_engine.supports(operation, dtype=str(dtype), arch=arch):
        pytest.skip(f"this Taichi has no native {operation} for {dtype} on {arch}")
    np_dtype = _np_dtype(dtype)
    rng = np.random.default_rng(8)
    paths = (_nw_engine.REFERENCE, _nw_engine.NATIVE)
    fields = {}
    for path in paths:
        src, a = _pair(layout, dtype)
        b, _ = _pair(layout, dtype)
        fields[path] = (src, a, b)
    coefficient = ti.field(dtype, shape=())
    xv = rng.standard_normal(fields[_nw_engine.REFERENCE][0].to_numpy().shape).astype(np_dtype)
    xv.flat[0] = -0.0
    coefficient[None] = 0.7
    # A copy destination starts with other bits than the source, so a copy that writes
    # nothing fails.
    other = np.full(xv.shape, 3.5, dtype=np_dtype)
    assert other.tobytes() != xv.tobytes()

    results = {}
    for path in paths:
        src, a, b = fields[path]
        src.from_numpy(xv)
        a.from_numpy(other if operation == native_field.COPY else xv)
        b.from_numpy(xv)
        previous = _nw_engine.set_path_override(path)
        try:
            _run_whole_field(operation, a, b, src, coefficient)
        finally:
            _nw_engine.set_path_override(previous)
        results[path] = [field.to_numpy() for field in (a, b)]
        if operation == native_field.COPY:
            _assert_same_bits(results[path][0], xv)

    for reference, native in zip(results[_nw_engine.REFERENCE], results[_nw_engine.NATIVE]):
        _assert_same_bits(native, reference)


@pytest.mark.bit_identity
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_fill_and_scale_pick_the_kernel_by_field_dtype(dtype, monkeypatch):
    # An f32 field takes the f32-argument kernels (the only ones Metal and Vulkan compile);
    # an f64 field the f64 ones. The selection itself is not replaced.
    _skip_f64_fields_without_f64(dtype)

    def not_this_kernel(*args):
        raise AssertionError(f"wrong coefficient kernel for a {dtype} field")

    unused = ("_fill_reference", "_scale_reference")
    if dtype == ti.f64:
        unused = ("_fill_reference_f32", "_scale_reference_f32")
    for name in unused:
        monkeypatch.setattr(native_field, name, not_this_kernel)
    np_dtype = _np_dtype(dtype)
    rng = np.random.default_rng(9)
    x = ti.Vector.field(2, dtype, shape=5)
    filled = ti.Matrix.field(2, 2, dtype, shape=3)
    alpha = ti.field(dtype, shape=())
    value = ti.field(dtype, shape=())
    xv = rng.standard_normal((5, 2)).astype(np_dtype)
    x.from_numpy(xv)
    alpha[None] = 0.7
    value[None] = 0.2

    def run():
        native_field.scale(0.3, x)
        native_field.scale(alpha, x)
        native_field.fill(filled, 0.1)

    _with_path(_nw_engine.REFERENCE, run)
    _assert_same_bits(x.to_numpy(), np_dtype(0.7) * (np_dtype(0.3) * xv))
    _assert_same_bits(filled.to_numpy(), np.full((3, 2, 2), 0.1, dtype=np_dtype))
    native_field.fill(filled, value)
    _assert_same_bits(filled.to_numpy(), np.full((3, 2, 2), 0.2, dtype=np_dtype))


def test_fill_and_scale_of_an_integer_field_follow_the_backend(monkeypatch):
    # An i32 field takes the f64-argument kernels where the backend has f64 and the
    # f32-argument ones where it has not, so it works on Metal and Vulkan too.
    def not_this_kernel(*args):
        raise AssertionError("wrong coefficient kernel for an i32 field on this backend")

    unused = ("_fill_reference_f32", "_scale_reference_f32")
    if not _backend_has_f64():
        unused = ("_fill_reference", "_scale_reference")
    for name in unused:
        monkeypatch.setattr(native_field, name, not_this_kernel)
    x = ti.field(ti.i32, shape=6)
    _with_path(_nw_engine.REFERENCE, lambda: native_field.fill(x, 3))
    np.testing.assert_array_equal(x.to_numpy(), np.full(6, 3, dtype=np.int32))
    _with_path(_nw_engine.REFERENCE, lambda: native_field.scale(2, x))
    np.testing.assert_array_equal(x.to_numpy(), np.full(6, 6, dtype=np.int32))


def test_fill_and_scale_of_float_fields_do_not_look_up_the_backend(monkeypatch):
    def no_lookup(dtype):
        raise AssertionError("the backend was looked up for an f32 or f64 field")

    monkeypatch.setattr(native_field, "resolve_reduce_dtype", no_lookup)
    dtypes = [ti.f32] + ([ti.f64] if _backend_has_f64() else [])
    fields = [ti.field(dtype, shape=4) for dtype in dtypes]
    for field in fields:
        native_field.fill(field, 2.0)
        native_field.scale(0.5, field)
        np.testing.assert_array_equal(field.to_numpy(), np.ones(4))


@pytest.mark.bit_identity
def test_f32_coefficient_kernels_match_the_f64_route_bitwise():
    # The f32-argument kernels give an f32 field the bits the f64-argument kernels give it,
    # for numbers and for f64 coefficient fields that are not representable in f32.
    if not _backend_has_f64():
        pytest.skip("this backend has no f64")
    rng = np.random.default_rng(10)
    narrow, wide = _pair("matrix", ti.f32)
    filled_narrow, filled_wide = _pair("vector", ti.f32)
    coefficient = ti.field(ti.f64, shape=())
    xv = rng.standard_normal(narrow.to_numpy().shape).astype(np.float32)
    narrow.from_numpy(xv)
    wide.from_numpy(xv)
    coefficient[None] = 1.0 / 3.0
    for kernel, field in (
        (native_field._scale_reference_f32, narrow),
        (native_field._scale_reference, wide),
    ):
        kernel(None, 0.3, field)
        kernel(coefficient, 0.0, field)
    _assert_same_bits(narrow.to_numpy(), wide.to_numpy())
    for kernel, field in (
        (native_field._fill_reference_f32, filled_narrow),
        (native_field._fill_reference, filled_wide),
    ):
        kernel(None, 0.1, field)
    _assert_same_bits(filled_narrow.to_numpy(), filled_wide.to_numpy())
    for kernel, field in (
        (native_field._fill_reference_f32, filled_narrow),
        (native_field._fill_reference, filled_wide),
    ):
        kernel(coefficient, 0.0, field)
    _assert_same_bits(filled_narrow.to_numpy(), filled_wide.to_numpy())


@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_copy_from_a_sparse_source_leaves_the_rest_of_dst(dtype):
    # Checked before any SNode is built: Taichi rejects a bitmasked SNode where the backend
    # has no sparse support (Metal and Vulkan), at construction.
    if not _backend_has_sparse():
        pytest.skip("this backend has no sparse SNodes")
    _skip_f64_fields_without_f64(dtype)
    np_dtype = _np_dtype(dtype)
    src = ti.field(dtype)
    ti.root.bitmasked(ti.i, 16).place(src)
    dst = ti.field(dtype, shape=16)
    dst.fill(-7.0)
    active = [1, 4, 5, 11]
    for i in active:
        src[i] = 0.5 * i + 0.25
    expected = np.full(16, -7.0, dtype=np_dtype)
    expected[active] = [0.5 * i + 0.25 for i in active]

    _with_path(_nw_engine.REFERENCE, lambda: native_field.copy(dst, src))
    _assert_same_bits(dst.to_numpy(), expected)

    # The engine takes dense fields only: the native path refuses a sparse source before
    # writing anything, and the adapter does not fall back to the reference.
    arch = _nw_engine.current_arch_name()
    if _backend_has_f64() and _nw_engine.supports(native_field.COPY, dtype=str(dtype), arch=arch):
        dst.fill(-7.0)
        with pytest.raises(ti.nw.linalg.FieldLayoutError):
            _with_path(_nw_engine.NATIVE, lambda: native_field.copy(dst, src))
        _assert_same_bits(dst.to_numpy(), np.full(16, -7.0, dtype=np_dtype))


def test_copy_fill_scale_take_the_reference_path_until_qualified(monkeypatch):
    arch = _nw_engine.current_arch_name()
    monkeypatch.setattr(_nw_engine, "supports", lambda operation, **query: True)
    monkeypatch.setattr(native_field, "QUALIFIED", frozenset())
    for operation in _WHOLE_FIELD_OPERATIONS:
        assert native_field.selected_path(operation, ti.f64) == _nw_engine.REFERENCE
    monkeypatch.setattr(
        native_field,
        "QUALIFIED",
        frozenset((operation, "f64", arch) for operation in _WHOLE_FIELD_OPERATIONS),
    )
    for operation in _WHOLE_FIELD_OPERATIONS:
        assert native_field.selected_path(operation, ti.f64) == _nw_engine.NATIVE
        assert native_field.selected_path(operation, ti.f32) == _nw_engine.REFERENCE
    monkeypatch.setattr(native_field, "QUALIFIED", frozenset())
    monkeypatch.setattr(_nw_engine, "supports", lambda operation, **query: False)
    previous = _nw_engine.set_path_override(_nw_engine.NATIVE)
    try:
        for operation in _WHOLE_FIELD_OPERATIONS:
            with pytest.raises(RuntimeError, match="was requested"):
                native_field.selected_path(operation, ti.f64)
    finally:
        _nw_engine.set_path_override(previous)
