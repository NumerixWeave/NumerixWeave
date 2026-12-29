"""3x3 inverse/determinant adapter: selection, reference behaviour, native parity (caps 43)."""

import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.utils import native_inverse3

_DTYPES = {"f32": (ti.f32, np.float32), "f64": (ti.f64, np.float64)}


@pytest.fixture(autouse=True)
def _taichi():
    arch = ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu
    ti.init(arch=arch, default_fp=ti.f64, offline_cache=False)
    yield
    ti.reset()


def _run(path, dtype, A):
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, dtype, shape=n)
    inv = ti.Matrix.field(3, 3, dtype, shape=n)
    inv_only = ti.Matrix.field(3, 3, dtype, shape=n)
    det = ti.field(dtype, shape=n)
    status = ti.field(ti.i32, shape=n)
    Af.from_numpy(A)

    # One kernel per function: in one kernel the compiler may share the determinant's terms
    # between the two calls and round the inverse differently.
    @ti.kernel
    def run():
        for i in Af:
            a, d, s = native_inverse3.inverse3_det(Af[i])
            inv[i] = a
            det[i] = d
            status[i] = s

    @ti.kernel
    def run_inverse_only():
        for i in Af:
            inv_only[i] = native_inverse3.inverse3(Af[i])

    previous = _nw_engine.set_path_override(path)
    try:
        run()
        run_inverse_only()
    finally:
        _nw_engine.set_path_override(previous)
    return inv.to_numpy(), det.to_numpy(), status.to_numpy(), inv_only.to_numpy()


def _reference_kernel(dtype, A):
    """``A.inverse()`` with ``A.determinant()``, and ``A.inverse()`` alone, as the call sites
    wrote them before routing (separate kernels: the two shapes round differently)."""
    n = A.shape[0]
    Af = ti.Matrix.field(3, 3, dtype, shape=n)
    inv = ti.Matrix.field(3, 3, dtype, shape=n)
    inv_only = ti.Matrix.field(3, 3, dtype, shape=n)
    det = ti.field(dtype, shape=n)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for i in Af:
            inv[i] = Af[i].inverse()
            det[i] = Af[i].determinant()

    @ti.kernel
    def run_inverse_only():
        for i in Af:
            inv_only[i] = Af[i].inverse()

    run()
    run_inverse_only()
    return inv.to_numpy(), det.to_numpy(), inv_only.to_numpy()


def _matrices(np_dtype, n=64):
    rng = np.random.default_rng(20261220)
    return (np.eye(3) + 0.3 * rng.standard_normal((n, 3, 3))).astype(np_dtype)


@pytest.mark.parametrize("dtype_name", list(_DTYPES))
def test_reference_path_matches_the_previous_code(dtype_name):
    """The dispatching ``inverse3_det`` / ``inverse3`` on the reference path against the
    expressions the sites wrote before routing.

    Bitwise on CPU. On CUDA the inverse may differ by one rounding: measured on GB10, entry
    [0, 1] only, in 9 (f32) and 7 (f64) of 576 entries. That cofactor
    (``a21 a02 - a01 a22``) holds the products of the determinant's middle term in reverse
    order. CUDA contracts each difference of products into one FMA, and which product is
    fused depends on how the compiler shares them between ``inverse()`` and
    ``determinant()``. The source does not show which difference between the two kernels
    changes that sharing. The bound is two roundings of one cofactor product, over |det|. The
    routed sites do not go through this helper: their reference branch is their previous
    code.
    """
    dtype, np_dtype = _DTYPES[dtype_name]
    A = _matrices(np_dtype)
    inv, det, status, inv_only = _run(_nw_engine.REFERENCE, dtype, A)
    ref_inv, ref_det, ref_inv_only = _reference_kernel(dtype, A)
    np.testing.assert_array_equal(det, ref_det)
    assert (status == native_inverse3.STATUS_OK).all()
    if _nw_engine.current_arch_name() != "cuda":
        np.testing.assert_array_equal(inv, ref_inv)
        np.testing.assert_array_equal(inv_only, ref_inv_only)
        return
    eps = float(np.finfo(np_dtype).eps)
    A64 = A.astype(np.float64)
    bound = 2 * eps * np.abs(A64).max(axis=(1, 2)) ** 2 / np.abs(np.linalg.det(A64))
    for k in range(A.shape[0]):
        assert np.abs(inv[k] - ref_inv[k]).max() <= bound[k], k
        assert np.abs(inv_only[k] - ref_inv_only[k]).max() <= bound[k], k


def test_reference_status_reports_singular_and_nonfinite():
    A = np.stack([np.eye(3), np.zeros((3, 3)), np.eye(3)])
    A[2, 0, 0] = np.inf
    _inv, _det, status, _ = _run(_nw_engine.REFERENCE, ti.f64, A)
    assert list(status) == [
        native_inverse3.STATUS_OK,
        native_inverse3.STATUS_SINGULAR,
        native_inverse3.STATUS_NONFINITE,
    ]


def _native_available(dtype_name):
    nw = _nw_engine.engine()
    if nw is None or nw.CAPABILITIES_VERSION < native_inverse3.MIN_CAPABILITIES_VERSION:
        return False
    arch = _nw_engine.current_arch_name()
    return _nw_engine.supports(native_inverse3.OPERATION, dtype=dtype_name, arch=arch)


# Cofactor and determinant: a few roundings each, amplified by the condition number. For
# I + 0.3 N(0, 1) matrices kappa stays below about 30 on this seed; 64 eps covers two
# terms of 3 roundings each times kappa with margin.
@pytest.mark.parametrize("dtype_name", list(_DTYPES))
def test_native_matches_reference(dtype_name):
    if not _native_available(dtype_name):
        pytest.skip(
            f"needs NW_Engine capabilities >= {native_inverse3.MIN_CAPABILITIES_VERSION} "
            f"with {native_inverse3.OPERATION} for {dtype_name} on this backend"
        )
    dtype, np_dtype = _DTYPES[dtype_name]
    eps = float(np.finfo(np_dtype).eps)
    A = _matrices(np_dtype)
    kappa = np.linalg.cond(A.astype(np.float64))
    ref_inv, ref_det, ref_status, _ = _run(_nw_engine.REFERENCE, dtype, A)
    nat_inv, nat_det, nat_status, nat_only = _run(_nw_engine.NATIVE, dtype, A)
    np.testing.assert_array_equal(nat_status, ref_status)
    for k in range(A.shape[0]):
        bound = 64 * eps * kappa[k] * np.abs(ref_inv[k]).max()
        assert np.abs(nat_inv[k] - ref_inv[k]).max() <= bound, k
        assert np.abs(nat_only[k] - ref_inv[k]).max() <= bound, k
        assert abs(nat_det[k] - ref_det[k]) <= 64 * eps * np.abs(A[k]).max() ** 3, k


def test_native_failure_is_loud():
    """Real engine. Capabilities >= 45: NaN inverse. 43 and 44: ``A.inverse()``'s values
    (the recompute branch). Status 19 for a zero matrix, 2 for an inf entry."""
    if not _native_available("f64"):
        pytest.skip("needs NW_Engine capabilities >= 43 with tensors.inverse3_det for f64")
    A = np.stack([np.zeros((3, 3)), np.eye(3)])
    A[1, 0, 0] = np.inf
    nat_inv, nat_det, nat_status, nat_only = _run(_nw_engine.NATIVE, ti.f64, A)
    ref_inv, ref_det, ref_only = _reference_kernel(ti.f64, A)
    assert list(nat_status) == [native_inverse3.STATUS_SINGULAR, native_inverse3.STATUS_NONFINITE]
    if native_inverse3.nan_on_failure():
        assert np.isnan(nat_inv).all() and np.isnan(nat_only).all()
    else:
        np.testing.assert_array_equal(nat_inv, ref_inv)
        np.testing.assert_array_equal(nat_only, ref_only)
        np.testing.assert_array_equal(nat_det, ref_det)


class _FakeEngine:
    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_default_selection_per_dtype_and_arch(monkeypatch, arch, dtype):
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(43))
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert native_inverse3.selected_path(dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert native_inverse3.selected_path(dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(42))
        assert native_inverse3.selected_path(dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        with pytest.raises(RuntimeError, match="capabilities version"):
            native_inverse3.selected_path(dtype)
    finally:
        _nw_engine.set_path_override(previous)


class _FakeTensors:
    """``ti.nw.tensors.inverse3_det`` with the engine's failure contract, for engines that
    cannot run it: status 19 for det == 0, 2 for a non-finite determinant; on failure a zero
    inverse (``on_failure="zero"``) or NaN (``"nan"``). Records the mode of every call."""

    def __init__(self):
        self.modes = []

    def inverse3_det(self, A, *, require_positive=False, on_failure="zero"):
        self.modes.append(on_failure)
        if on_failure == "nan":
            return _fake_inverse3_det_nan(A)
        return _fake_inverse3_det_zero(A)


@ti.func
def _fake_status(det):
    status = 0
    if ti.math.isnan(det) or ti.math.isinf(det):
        status = 2
    elif det == 0:
        status = 19
    return status


@ti.func
def _fake_inverse3_det_zero(A):
    det = A.determinant()
    status = _fake_status(det)
    inverse = A * 0
    if status == 0:
        inverse = A.inverse()
    return inverse, det, status


@ti.func
def _fake_inverse3_det_nan(A):
    det = A.determinant()
    status = _fake_status(det)
    inverse = A * 0 + ti.math.nan
    if status == 0:
        inverse = A.inverse()
    return inverse, det, status


def _tier_matrices():
    """A valid matrix, a singular one (det 0) and one with an inf entry."""
    A = np.stack([np.eye(3) + 0.1 * np.arange(9.0).reshape(3, 3), np.ones((3, 3)), np.eye(3)])
    A[2, 1, 1] = np.inf
    return A


def _assert_same_inverse(actual, reference):
    """The same bits on the CPU. The CUDA compiler may contract the same expression differently
    in two kernels, so there the entries agree to a few units of the largest one."""
    if ti.lang.impl.current_cfg().arch != ti.cuda or not np.isfinite(reference).all():
        np.testing.assert_array_equal(actual, reference)
        return
    bound = 4.0 * np.finfo(np.float64).eps * np.abs(reference).max()
    np.testing.assert_allclose(actual, reference, rtol=0.0, atol=bound)


@pytest.mark.parametrize("version", [42, 43, 44, 45])
def test_capability_tiers_with_a_mocked_engine(monkeypatch, version):
    """42: reference. 43 and 44: engine call without the keyword and the recompute branch
    (failures give ``A.inverse()``'s inf/NaN). 45: ``on_failure="nan"`` and no recompute
    branch (failures give NaN). Never a finite inverse of a singular or non-finite matrix."""
    tensors = _FakeTensors()
    nw = getattr(ti, "nw", None)
    if nw is None:
        pytest.skip("needs NW_Engine's ti.nw namespace to attach the mocked operation")
    monkeypatch.setattr(nw, "tensors", tensors, raising=False)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(version))
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: "x64")
    A = _tier_matrices()
    inv, det, status, inv_only = _run(None, ti.f64, A)
    ref_inv, ref_det, ref_inv_only = _reference_kernel(ti.f64, A)

    assert native_inverse3.nan_on_failure() is (version >= 45)
    if version < native_inverse3.MIN_CAPABILITIES_VERSION:
        assert tensors.modes == []
    else:
        expected_mode = "nan" if version >= 45 else "zero"
        assert tensors.modes and set(tensors.modes) == {expected_mode}
    assert list(status) == [
        native_inverse3.STATUS_OK,
        native_inverse3.STATUS_SINGULAR,
        native_inverse3.STATUS_NONFINITE,
    ]
    # Valid input: the fake returns A.inverse(), so every tier gives the reference values.
    _assert_same_inverse(inv[0], ref_inv[0])
    _assert_same_inverse(inv_only[0], ref_inv_only[0])
    for k in (1, 2):
        assert not np.isfinite(inv[k]).all(), (version, k)
        assert not np.isfinite(inv_only[k]).all(), (version, k)
        if version >= 45:
            assert np.isnan(inv[k]).all() and np.isnan(inv_only[k]).all(), (version, k)
        else:
            # 42 (reference) and the 43/44 recompute branch: A.inverse()'s values.
            _assert_same_inverse(inv[k], ref_inv[k])
            _assert_same_inverse(inv_only[k], ref_inv_only[k])
            np.testing.assert_array_equal(det[k], ref_det[k])
