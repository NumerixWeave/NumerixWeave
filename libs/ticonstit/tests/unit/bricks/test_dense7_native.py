"""Native LU path of ``solve7``/``solve7_multi6``: parity with the Taichi reference.

Tolerance: the two paths run the same equilibrated elimination in a different operation
order (the engine may fuse multiply-adds), so solutions agree to
``64 * n * eps * kappa`` in the infinity norm, ``kappa`` being the condition number of the
two-sided equilibrated matrix. Success flags must be equal.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.bricks import dense7

_N = 7
_DTYPES = {"f64": (ti.f64, np.float64), "f32": (ti.f32, np.float32)}


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu,
        default_fp=ti.f64,
        unrolling_limit=0,
        offline_cache=False,
    )
    yield
    gc.collect()
    ti.reset()


def _require_native(dtype_name):
    nw = _nw_engine.engine()
    if nw is None:
        pytest.skip("this Taichi has no ti.nw")
    if nw.CAPABILITIES_VERSION < 7:
        pytest.skip("this ti.nw has no LU of order 7 or matrix right-hand sides")
    arch = _nw_engine.current_arch_name()
    for operation in (dense7.FACTOR_OPERATION, dense7.SOLVE_OPERATION):
        if not _nw_engine.supports(operation, dtype=dtype_name, arch=arch):
            pytest.skip(f"this ti.nw has no {operation} for {dtype_name} on {arch}")


def _solve(path, ti_dtype, matrices, rhs, multi):
    n = matrices.shape[0]
    a = ti.Matrix.field(_N, _N, ti_dtype, shape=n)
    if multi:
        b = ti.Matrix.field(_N, 6, ti_dtype, shape=n)
        x = ti.Matrix.field(_N, 6, ti_dtype, shape=n)
    else:
        b = ti.Vector.field(_N, ti_dtype, shape=n)
        x = ti.Vector.field(_N, ti_dtype, shape=n)
    ok = ti.field(ti.i32, shape=n)
    pivot = ti.field(ti_dtype, shape=n)
    a.from_numpy(matrices)
    b.from_numpy(rhs)
    func = dense7.solve7_multi6 if multi else dense7.solve7

    # A new kernel per call: the path is fixed when a kernel is compiled.
    @ti.kernel
    def run():
        for i in a:
            solution, success, min_pivot = func(a[i], b[i])
            x[i] = solution
            ok[i] = success
            pivot[i] = min_pivot

    previous = _nw_engine.set_path_override(path)
    try:
        run()
    finally:
        _nw_engine.set_path_override(previous)
    return x.to_numpy(), ok.to_numpy(), pivot.to_numpy()


def _equilibrated_condition(matrix):
    row = np.max(np.abs(matrix), axis=1)
    row = np.where(row > 0.0, row, 1.0)
    col = np.max(np.abs(matrix) / row[:, None], axis=0)
    col = np.where(col > 0.0, col, 1.0)
    return float(np.linalg.cond(matrix / (row[:, None] * col[None, :])))


def _well_conditioned(rng, count):
    matrices = []
    for k in range(count):
        left, _ = np.linalg.qr(rng.normal(size=(_N, _N)))
        right, _ = np.linalg.qr(rng.normal(size=(_N, _N)))
        base = left @ np.diag(rng.uniform(0.7, 1.3, size=_N)) @ right.T
        # Unit-mixed rows and columns, as in a coupled stress/multiplier system.
        rows = 10.0 ** rng.uniform(-4, 4, size=_N) if k % 2 else np.ones(_N)
        cols = 10.0 ** rng.uniform(-4, 4, size=_N) if k % 3 == 0 else np.ones(_N)
        matrices.append(rows[:, None] * base * cols[None, :])
    return np.array(matrices)


def _failing():
    duplicate = np.eye(_N)
    duplicate[6] = duplicate[5]
    zero_row = np.eye(_N)
    zero_row[3] = 0.0
    zero_column = np.eye(_N)
    zero_column[:, 2] = 0.0
    # Exact in both dtypes, so no rounding difference can move a pivot across the tolerance.
    row_sum = np.eye(_N) + np.diag(np.ones(_N - 1), 1)
    row_sum[6] = row_sum[4] + row_sum[5]
    nan_pivot = np.eye(_N)
    nan_pivot[6, 5] = 1.0
    nan_pivot[6, 6] = np.nan
    return np.array([duplicate, zero_row, zero_column, row_sum, nan_pivot])


@pytest.mark.parametrize("multi", [False, True], ids=["solve7", "solve7_multi6"])
@pytest.mark.parametrize("dtype_name", ["f64", "f32"])
def test_native_matches_reference(dtype_name, multi):
    _require_native(dtype_name)
    ti_dtype, np_dtype = _DTYPES[dtype_name]
    eps = float(np.finfo(np_dtype).eps)
    rng = np.random.default_rng(20261206)
    good = _well_conditioned(rng, 12)
    bad = _failing()
    matrices = np.concatenate([good, bad]).astype(np_dtype)
    shape = (matrices.shape[0], _N, 6) if multi else (matrices.shape[0], _N)
    rhs = rng.normal(size=shape).astype(np_dtype)

    x_ref, ok_ref, piv_ref = _solve(_nw_engine.REFERENCE, ti_dtype, matrices, rhs, multi)
    x_nat, ok_nat, piv_nat = _solve(_nw_engine.NATIVE, ti_dtype, matrices, rhs, multi)

    np.testing.assert_array_equal(ok_nat, ok_ref)
    assert ok_ref[: len(good)].all()
    assert not ok_ref[len(good) :].any()
    for k in range(len(good)):
        bound = 64 * _N * eps * _equilibrated_condition(matrices[k].astype(np.float64))
        scale = np.max(np.abs(x_ref[k]))
        assert np.max(np.abs(x_nat[k] - x_ref[k])) <= bound * scale
        assert piv_nat[k] == pytest.approx(piv_ref[k], rel=bound)
    # Failed solves: the smallest pivot keeps its meaning (at or below 16 eps) on finite input.
    for k in range(len(good), len(good) + len(bad) - 1):
        assert np.isfinite(piv_nat[k]) and piv_nat[k] <= 16 * eps
        assert np.isfinite(x_nat[k]).all()


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype_name", list(_DTYPES))
def test_default_selection_per_dtype_and_arch(monkeypatch, arch, dtype_name):
    """On an engine that provides the LU pair the default is native in f32 and f64 on x64,
    arm64 and CUDA and the reference elsewhere; the reference override and upstream Taichi
    always give the reference."""
    dtype = _DTYPES[dtype_name][0]
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(dense7.MIN_CAPABILITIES_VERSION))
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert dense7.selected_path(dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert dense7.selected_path(dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert dense7.selected_path(dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


class _FakeEngine:
    """An engine that claims every operation, with a chosen capabilities version."""

    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


@pytest.mark.parametrize("version", [7, 8])
def test_native_needs_capabilities_version_8(monkeypatch, version):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(version))
    arch = _nw_engine.current_arch_name()
    triples = {(op, "f64", arch) for op in (dense7.FACTOR_OPERATION, dense7.SOLVE_OPERATION)}
    monkeypatch.setattr(dense7, "QUALIFIED", frozenset(triples))
    previous = _nw_engine.set_path_override(None)
    try:
        expected = _nw_engine.NATIVE if version >= 8 else _nw_engine.REFERENCE
        assert dense7.selected_path(ti.f64) == expected
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        if version >= 8:
            assert dense7.selected_path(ti.f64) == _nw_engine.NATIVE
        else:
            with pytest.raises(RuntimeError, match="capabilities version"):
                dense7.selected_path(ti.f64)
    finally:
        _nw_engine.set_path_override(previous)
