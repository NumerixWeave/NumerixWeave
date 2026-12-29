"""Native LU path of the local CZM 6x6 solve ``_gauss_solve6``: parity with the reference.

Tolerance: both paths run unscaled partial pivoting in a different operation order (the
engine may fuse multiply-adds), so solutions agree to ``64 * n * eps * kappa`` in the
infinity norm, ``kappa`` being the condition number of the matrix. ``sing`` must be equal.
f64 only, as the solver is.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import CompositeLocalCZM_ti as czm
from ticonstit import _nw_engine
from ticonstit.CompositeLocalCZM_ti import (
    _LU_FACTOR_OPERATION,
    _LU_QUALIFIED,
    _LU_SOLVE_OPERATION,
    _gauss_solve6,
    _gauss_solve6_path,
)

_EPS = float(np.finfo(np.float64).eps)


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu_runtime():
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu,
        default_fp=ti.f64,
        offline_cache=False,
    )
    yield
    gc.collect()
    ti.reset()


def _require_native():
    nw = _nw_engine.engine()
    if nw is None:
        pytest.skip("this Taichi has no ti.nw")
    if nw.CAPABILITIES_VERSION < 7:
        pytest.skip("this ti.nw has no unscaled LU or matrix right-hand sides")
    arch = _nw_engine.current_arch_name()
    for operation in (_LU_FACTOR_OPERATION, _LU_SOLVE_OPERATION):
        if not _nw_engine.supports(operation, dtype="f64", arch=arch):
            pytest.skip(f"this ti.nw has no {operation} for f64 on {arch}")


def _solve(path, matrices, rhs):
    n, columns = matrices.shape[0], rhs.shape[2]
    a = ti.Matrix.field(6, 6, ti.f64, shape=n)
    b = ti.Matrix.field(6, columns, ti.f64, shape=n)
    x = ti.Matrix.field(6, columns, ti.f64, shape=n)
    sing = ti.field(ti.i32, shape=n)
    a.from_numpy(matrices)
    b.from_numpy(rhs)

    # A new kernel per call: the path is fixed when a kernel is compiled.
    @ti.kernel
    def run():
        for i in a:
            solution, singular = _gauss_solve6(a[i], b[i])
            x[i] = solution
            sing[i] = singular

    previous = _nw_engine.set_path_override(path)
    try:
        run()
    finally:
        _nw_engine.set_path_override(previous)
    return x.to_numpy(), sing.to_numpy()


def _inputs(rng):
    good = []
    for _ in range(12):
        left, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        right, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        good.append(left @ np.diag(rng.uniform(0.5, 2.0, size=6)) @ right.T)
    # Zero pivots that are exact in any operation order.
    zero_column = rng.normal(size=(6, 6))
    zero_column[:, 3] = 0.0
    zero_row = rng.normal(size=(6, 6))
    zero_row[2] = 0.0
    duplicate = np.eye(6)
    duplicate[5] = duplicate[4]
    singular = [zero_column, zero_row, duplicate]
    return np.array(good), np.array(singular)


@pytest.mark.parametrize("columns", [1, 6])
def test_native_matches_reference(columns):
    _require_native()
    rng = np.random.default_rng(20261206 + columns)
    good, singular = _inputs(rng)
    matrices = np.concatenate([good, singular])
    rhs = rng.normal(size=(matrices.shape[0], 6, columns))

    x_ref, sing_ref = _solve(_nw_engine.REFERENCE, matrices, rhs)
    x_nat, sing_nat = _solve(_nw_engine.NATIVE, matrices, rhs)

    np.testing.assert_array_equal(sing_nat, sing_ref)
    assert not sing_ref[: len(good)].any()
    assert sing_ref[len(good) :].all()
    for k in range(len(good)):
        bound = 64 * 6 * _EPS * np.linalg.cond(matrices[k])
        assert np.max(np.abs(x_nat[k] - x_ref[k])) <= bound * np.max(np.abs(x_ref[k]))
    # A singular native solve returns zeros.
    assert not x_nat[len(good) :].any()


def test_nonfinite_matrix_propagates_without_singular_flag():
    """The reference reports no singular pivot for a NaN entry and returns NaN; so does native."""
    _require_native()
    matrix = np.eye(6)
    matrix[4, 4] = np.nan
    matrices = matrix[None]
    rhs = np.ones((1, 6, 1))

    x_ref, sing_ref = _solve(_nw_engine.REFERENCE, matrices, rhs)
    x_nat, sing_nat = _solve(_nw_engine.NATIVE, matrices, rhs)

    np.testing.assert_array_equal(sing_nat, sing_ref)
    assert not np.isfinite(x_ref).all()
    assert not np.isfinite(x_nat).all()


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
def test_default_selection_per_arch(monkeypatch, arch):
    """On an engine that provides the LU pair the default is native in f64 on x64, arm64 and
    CUDA and the reference elsewhere; the reference override and upstream Taichi always give
    the reference."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(czm._LU_MIN_CAPABILITIES_VERSION))
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        for operation in (_LU_FACTOR_OPERATION, _LU_SOLVE_OPERATION):
            path = _nw_engine.select_path(operation, _LU_QUALIFIED, dtype="f32", arch=arch)
            assert path == _nw_engine.REFERENCE
        assert _gauss_solve6_path() == expected
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert _gauss_solve6_path() == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert _gauss_solve6_path() == _nw_engine.REFERENCE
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
    triples = {(op, "f64", arch) for op in (_LU_FACTOR_OPERATION, _LU_SOLVE_OPERATION)}
    monkeypatch.setattr(czm, "_LU_QUALIFIED", frozenset(triples))
    previous = _nw_engine.set_path_override(None)
    try:
        expected = _nw_engine.NATIVE if version >= 8 else _nw_engine.REFERENCE
        assert _gauss_solve6_path() == expected
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        if version >= 8:
            assert _gauss_solve6_path() == _nw_engine.NATIVE
        else:
            with pytest.raises(RuntimeError, match="capabilities version"):
                _gauss_solve6_path()
    finally:
        _nw_engine.set_path_override(previous)
