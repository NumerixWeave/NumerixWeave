"""Native LU path of ``lu9_factor``/``lu9_solve``: parity with the Taichi reference.

Tolerance: both paths run the same equilibrated elimination in a different operation order
(the engine may fuse multiply-adds), so solutions agree to ``64 * n * eps * kappa`` in the
infinity norm, ``kappa`` being the condition number of the two-sided equilibrated matrix.
Success flags must be equal; the factor members keep their layout on both paths.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.GTN import generalized_stress_return as gsr
from ticonstit.GTN.generalized_stress_return import (
    _LU_FACTOR_OPERATION,
    _LU_SOLVE_OPERATION,
    _lu9_path,
    lu9_factor,
    lu9_solve,
)

_N = 9
_DTYPES = {"f64": (ti.f64, np.float64), "f32": (ti.f32, np.float32)}
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
    )
    yield
    gc.collect()
    ti.reset()


def _require_native(dtype_name):
    nw = _nw_engine.engine()
    if nw is None:
        pytest.skip("this Taichi has no ti.nw")
    if nw.CAPABILITIES_VERSION < 7:
        pytest.skip("this ti.nw has no LU of order 9")
    arch = _nw_engine.current_arch_name()
    for operation in (_LU_FACTOR_OPERATION, _LU_SOLVE_OPERATION):
        if not _nw_engine.supports(operation, dtype=dtype_name, arch=arch):
            pytest.skip(f"this ti.nw has no {operation} for {dtype_name} on {arch}")


def _run(path, ti_dtype, np_dtype, matrices, rhs):
    n = matrices.shape[0]
    tol = 16.0 * float(np.finfo(np_dtype).eps)
    a = ti.Matrix.field(_N, _N, ti_dtype, shape=n)
    b = ti.Vector.field(_N, ti_dtype, shape=n)
    x = ti.Vector.field(_N, ti_dtype, shape=n)
    lu_out = ti.Matrix.field(_N, _N, ti_dtype, shape=n)
    perm_out = ti.Vector.field(_N, ti.i32, shape=n)
    ok = ti.field(ti.i32, shape=n)
    pivot = ti.field(ti_dtype, shape=n)
    a.from_numpy(matrices)
    b.from_numpy(rhs)

    # A new kernel per call: the path is fixed when a kernel is compiled.
    @ti.kernel
    def run():
        for i in a:
            lu, perm, rs, cs, success, min_pivot = lu9_factor(a[i], ti.cast(tol, ti_dtype))
            ok[i] = success
            pivot[i] = min_pivot
            lu_out[i] = lu
            perm_out[i] = perm
            if success == 1:
                x[i] = lu9_solve(lu, perm, rs, cs, b[i])

    previous = _nw_engine.set_path_override(path)
    try:
        run()
    finally:
        _nw_engine.set_path_override(previous)
    return x.to_numpy(), ok.to_numpy(), pivot.to_numpy(), lu_out.to_numpy(), perm_out.to_numpy()


def _equilibrated_condition(matrix):
    row = np.max(np.abs(matrix), axis=1)
    row = np.where(row > 0.0, row, 1.0)
    col = np.max(np.abs(matrix) / row[:, None], axis=0)
    col = np.where(col > 0.0, col, 1.0)
    return float(np.linalg.cond(matrix / (row[:, None] * col[None, :])))


def _inputs(rng):
    good = []
    for k in range(12):
        base = np.eye(_N) * 10.0 + rng.normal(size=(_N, _N))
        base = base[rng.permutation(_N)]  # row exchanges are required
        rows = 10.0 ** rng.uniform(-4, 4, size=_N) if k % 2 else np.ones(_N)
        good.append(rows[:, None] * base)
    # Exact in both dtypes, so no rounding difference can move a pivot across the tolerance.
    duplicate = np.eye(_N)
    duplicate[7] = duplicate[3]
    zero_column = rng.normal(size=(_N, _N))
    zero_column[:, 0] = 0.0
    nan_entry = np.eye(_N)
    nan_entry[2, 6] = np.nan
    return np.array(good), np.array([duplicate, zero_column, nan_entry])


@pytest.mark.parametrize("dtype_name", ["f64", "f32"])
def test_native_matches_reference(dtype_name):
    _require_native(dtype_name)
    ti_dtype, np_dtype = _DTYPES[dtype_name]
    eps = float(np.finfo(np_dtype).eps)
    rng = np.random.default_rng(20261206)
    good, bad = _inputs(rng)
    matrices = np.concatenate([good, bad]).astype(np_dtype)
    rhs = rng.normal(size=(matrices.shape[0], _N)).astype(np_dtype)

    x_ref, ok_ref, piv_ref, lu_ref, perm_ref = _run(
        _nw_engine.REFERENCE, ti_dtype, np_dtype, matrices, rhs
    )
    x_nat, ok_nat, piv_nat, lu_nat, perm_nat = _run(
        _nw_engine.NATIVE, ti_dtype, np_dtype, matrices, rhs
    )

    np.testing.assert_array_equal(ok_nat, ok_ref)
    assert ok_ref[: len(good)].all()
    assert not ok_ref[len(good) :].any()
    for k in range(len(good)):
        bound = 64 * _N * eps * _equilibrated_condition(matrices[k].astype(np.float64))
        assert np.max(np.abs(x_nat[k] - x_ref[k])) <= bound * np.max(np.abs(x_ref[k]))
        assert piv_nat[k] == pytest.approx(piv_ref[k], rel=bound)
        # Same pivot order and packed L\U layout on both paths.
        np.testing.assert_array_equal(perm_nat[k], perm_ref[k])
        np.testing.assert_allclose(lu_nat[k], lu_ref[k], rtol=0, atol=bound)
    # Failed factors on finite input: the smallest pivot is at or below the tolerance.
    for k in range(len(good), len(good) + len(bad) - 1):
        assert np.isfinite(piv_nat[k]) and piv_nat[k] <= 16 * eps


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype_name", list(_DTYPES))
def test_default_selection_per_dtype_and_arch(monkeypatch, arch, dtype_name):
    """On an engine that provides the LU pair the default is native in f32 and f64 on x64,
    arm64 and CUDA and the reference elsewhere; the reference override and upstream Taichi
    always give the reference."""
    dtype = _DTYPES[dtype_name][0]
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(gsr._LU_MIN_CAPABILITIES_VERSION))
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert gsr._lu9_selected_path(dtype) == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert gsr._lu9_selected_path(dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert gsr._lu9_selected_path(dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


def test_default_kernel_compiles_the_selected_path():
    """With no override a compiled kernel records the path the selection picks for the
    factor/solve pair; with the reference override it records the reference."""
    paths = ti.field(ti.i32, shape=1)

    @ti.kernel
    def probe():
        matrix = ti.Matrix.zero(ti.f64, _N, _N)
        paths[0] = 1 if ti.static(_lu9_path(matrix) == "native") else 0

    previous = _nw_engine.set_path_override(None)
    try:
        expected = 1 if gsr._lu9_selected_path(ti.f64) == _nw_engine.NATIVE else 0
        probe()
    finally:
        _nw_engine.set_path_override(previous)
    assert paths.to_numpy()[0] == expected


class _FakeEngine:
    """An engine that claims every operation, with a chosen capabilities version."""

    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


def _qualify(monkeypatch, *operations):
    arch = _nw_engine.current_arch_name()
    triples = frozenset((operation, "f64", arch) for operation in operations)
    monkeypatch.setattr(gsr, "_LU_QUALIFIED", triples)


def test_factor_and_solve_never_mix_paths(monkeypatch):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(8))
    previous = _nw_engine.set_path_override(None)
    try:
        _qualify(monkeypatch, _LU_FACTOR_OPERATION)
        assert gsr._lu9_selected_path(ti.f64) == _nw_engine.REFERENCE
        _qualify(monkeypatch, _LU_SOLVE_OPERATION)
        assert gsr._lu9_selected_path(ti.f64) == _nw_engine.REFERENCE
        _qualify(monkeypatch, _LU_FACTOR_OPERATION, _LU_SOLVE_OPERATION)
        assert gsr._lu9_selected_path(ti.f64) == _nw_engine.NATIVE
    finally:
        _nw_engine.set_path_override(previous)


def test_opt_in_selects_the_native_pair_without_qualification(monkeypatch):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(8))
    monkeypatch.setattr(gsr, "_LU_QUALIFIED", frozenset())
    previous = _nw_engine.set_path_override(None)
    try:
        assert gsr._lu9_selected_path(ti.f64) == _nw_engine.REFERENCE
        assert gsr._lu9_selected_path(ti.f64, True) == _nw_engine.NATIVE
        # The global override takes precedence over the opt-in.
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert gsr._lu9_selected_path(ti.f64, True) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


def test_opt_in_falls_back_without_the_engine_capability(monkeypatch):
    previous = _nw_engine.set_path_override(None)
    try:
        monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(7))
        assert gsr._lu9_selected_path(ti.f64, True) == _nw_engine.REFERENCE
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert gsr._lu9_selected_path(ti.f64, True) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


def test_native_lu9_must_be_a_bool():
    with pytest.raises(TypeError, match="native_lu9"):
        gsr.GeneralizedGTNReturn(None, None, None, native_lu9=1)


def test_engine_before_version_8_takes_the_reference(monkeypatch):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(7))
    _qualify(monkeypatch, _LU_FACTOR_OPERATION, _LU_SOLVE_OPERATION)
    previous = _nw_engine.set_path_override(None)
    try:
        assert gsr._lu9_selected_path(ti.f64) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        with pytest.raises(RuntimeError, match="capabilities version"):
            gsr._lu9_selected_path(ti.f64)
    finally:
        _nw_engine.set_path_override(previous)
