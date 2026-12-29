"""``EngineSpGEMMNumericRefresh``: the NW Engine fixed-pattern SpGEMM refresh reproduces
``TaichiRAPNumericRefresh`` level by level, reuses its plan across value changes, adopts in
place on the preconditioner, raises on a nonzero engine status, and is chosen by
``refresh_path`` only when the engine describes the operation for a qualified dtype and
backend.

The engine tests run only on Taichi builds that provide ``taichi.nw.sparse``; the
selection tests use a stand-in for the engine's capability description.
"""

import logging
import types

import numpy as np
import pytest
import taichi as ti

from tisolvers import _nw_engine
from tisolvers.linear import TaichiRAPNumericRefresh
from tisolvers.linear.engine_rap import EngineSpGEMMNumericRefresh, engine_spgemm_available

from .test_smoothed_aggregation_amg import (
    _hex8_block,
    _hex8_ke,
    _hex8_tangent,
    _vector_amg,
)

needs_engine = pytest.mark.skipif(
    not engine_spgemm_available(), reason="needs taichi.nw.sparse (NW Engine build)"
)


def _problem(ne=4, seed=0):
    conn, X, fixed = _hex8_block(ne)
    Ke = _hex8_ke()
    rng = np.random.default_rng(seed)

    def tangent():
        return _hex8_tangent(conn, len(X), rng.uniform(0.5, 1.5, len(conn)), Ke, fixed)

    return X, fixed, tangent


def _built(holder, X, fixed):
    prec, _sel = _vector_amg(holder, X, fixed)
    prec.assemble()
    assert len(prec.levels) >= 3, "the fixture should coarsen at least twice"
    return prec


def _assert_levels_equal(got, want):
    assert len(got) == len(want)
    for g, w in zip(got, want, strict=True):
        assert g.A_csr.shape == w.A_csr.shape
        np.testing.assert_array_equal(g.A_csr.indptr, w.A_csr.indptr)
        np.testing.assert_array_equal(g.A_csr.indices, w.A_csr.indices)
        np.testing.assert_allclose(g.A_csr.data, w.A_csr.data, rtol=1e-12, atol=0.0)
        assert (g.P_csr is None) == (w.P_csr is None)
        if g.P_csr is not None:
            np.testing.assert_array_equal(g.R_csr.indptr, w.R_csr.indptr)
            np.testing.assert_array_equal(g.R_csr.indices, w.R_csr.indices)
            np.testing.assert_array_equal(g.R_csr.data, w.R_csr.data)


@needs_engine
def test_engine_refresh_matches_host_refresh_after_value_change():
    """Two refreshes with the same pattern and new values equal the host path to rtol 1e-12."""
    X, fixed, tangent = _problem()
    holder = {"rev": 0, "K": tangent()}
    prec = _built(holder, X, fixed)
    cached_P = prec._cached_P
    engine = EngineSpGEMMNumericRefresh()
    host = TaichiRAPNumericRefresh()

    for _ in range(2):
        K = tangent()
        got = engine.refresh(K, cached_P, ti.f64)
        assert engine.last_fallback_reason is None
        _assert_levels_equal(got, host.refresh(K, cached_P, ti.f64))
        for old, new in zip(prec.levels, got, strict=True):
            assert old.same_pattern(new.A_csr)
    assert engine.n_plan_builds == 1
    assert engine.n_device_refreshes == 2
    assert [t["level"] for t in engine.last_timings] == list(range(len(cached_P)))
    for t in engine.last_timings:
        assert min(t["ap_s"], t["rap_s"], t["post_s"]) >= 0.0
        assert t["nnz_AP"] > 0 and t["nnz_Ac"] > 0


@needs_engine
def test_engine_refresh_rebuilds_plan_when_prolongator_changes():
    """New prolongator values force a new plan; the result still matches the host path."""
    X, fixed, tangent = _problem()
    holder = {"rev": 0, "K": tangent()}
    prec = _built(holder, X, fixed)
    engine = EngineSpGEMMNumericRefresh()
    K = tangent()
    engine.refresh(K, prec._cached_P, ti.f64)
    changed = [P.copy() for P in prec._cached_P]
    changed[0].data = changed[0].data * 1.25
    got = engine.refresh(K, changed, ti.f64)
    assert engine.n_plan_builds == 2
    _assert_levels_equal(got, TaichiRAPNumericRefresh().refresh(K, changed, ti.f64))


@needs_engine
def test_engine_backend_on_preconditioner_refreshes_in_place():
    """Selected through set_numeric_backend, a same-pattern refresh keeps the V-cycle."""
    X, fixed, tangent = _problem()
    holder = {"rev": 0, "K": tangent()}
    prec = _built(holder, X, fixed)
    engine = EngineSpGEMMNumericRefresh()
    prec.set_numeric_backend(engine)
    old_levels = list(prec.levels)
    holder["rev"], holder["K"] = 1, tangent()
    prec.assemble()
    assert prec.n_refreshes == 1 and engine.n_device_refreshes == 1
    assert all(a is b for a, b in zip(prec.levels, old_levels, strict=True))
    want = TaichiRAPNumericRefresh().refresh(holder["K"], prec._cached_P, prec.dtype)
    _assert_levels_equal(prec.levels, want)


@needs_engine
def test_engine_status_22_raises_and_rebuilds_the_plan():
    """A corrupted product pattern gives status 22: the call raises instead of returning
    other numbers, and the next call rebuilds the plan."""
    X, fixed, tangent = _problem()
    holder = {"rev": 0, "K": tangent()}
    prec = _built(holder, X, fixed)
    cached_P = prec._cached_P
    engine = EngineSpGEMMNumericRefresh()
    engine.refresh(tangent(), cached_P, ti.f64)

    # Columns that are not strictly increasing make every slot lookup invalid.
    engine._plan.levels[0].ap_col.fill(0)
    with pytest.raises(RuntimeError, match="status 22"):
        engine.refresh(tangent(), cached_P, ti.f64)
    assert engine.n_fallbacks == 0

    K = tangent()
    got = engine.refresh(K, cached_P, ti.f64)
    assert engine.last_fallback_reason is None
    assert engine.n_plan_builds == 2
    _assert_levels_equal(got, TaichiRAPNumericRefresh().refresh(K, cached_P, ti.f64))


def _status_spgemm(code):
    def spgemm(out, *args, a_shape, b_shape, chain=False, **kwargs):
        args[-1][None] = code

    return types.SimpleNamespace(spgemm_values_into=spgemm)


@pytest.mark.parametrize("code", [2, 22])
@pytest.mark.parametrize("device", [False, True])
def test_engine_status_raises_on_stand_in(monkeypatch, code, device):
    """A nonzero status raises from both entry points: 2 as NonfiniteOperator (a failed solve
    Newton may retry) keeping the plan, 22 as RuntimeError (fatal) dropping it."""
    from tisolvers.linear import NonfiniteOperator, engine_rap

    X, fixed, tangent = _problem()
    prec = _built({"rev": 0, "K": tangent()}, X, fixed)
    monkeypatch.setattr(engine_rap, "_engine_sparse", lambda: _status_spgemm(code))
    engine = EngineSpGEMMNumericRefresh()
    K = tangent()
    error = NonfiniteOperator if code == 2 else RuntimeError
    with pytest.raises(error, match=f"status {code}"):
        if device:
            from tisolvers.linear._csr import as_npcsr

            A = as_npcsr(K).copy()
            A.sort_indices()
            values = ti.ndarray(ti.f64, shape=(A.nnz,))
            values.from_numpy(A.data)
            engine.refresh_device(values, A, prec._cached_P, ti.f64)
        else:
            engine.refresh(K, prec._cached_P, ti.f64)
    assert engine.n_fallbacks == 0 and engine.last_fallback_reason is None
    assert (engine._plan is not None) == (code == 2)


def test_refused_plan_uses_host_reference_and_logs_once(monkeypatch, caplog):
    """A topology the engine cannot take is computed on the host; the reason is kept and
    logged once, not per refresh."""
    from tisolvers.linear import engine_rap

    X, fixed, tangent = _problem()
    prec = _built({"rev": 0, "K": tangent()}, X, fixed)
    monkeypatch.setattr(engine_rap, "_engine_sparse", lambda: _status_spgemm(0))
    engine = EngineSpGEMMNumericRefresh()

    def refuse(*args):
        raise ValueError("a level has an empty operand")

    monkeypatch.setattr(engine, "_build_plan", refuse)
    with caplog.at_level(logging.WARNING, logger="tisolvers.linear.engine_rap"):
        for _ in range(3):
            K = tangent()
            got = engine.refresh(K, prec._cached_P, ti.f64)
            _assert_levels_equal(got, TaichiRAPNumericRefresh().refresh(K, prec._cached_P, ti.f64))
    assert "empty operand" in engine.last_fallback_reason
    assert engine.n_fallbacks == 3
    assert len([r for r in caplog.records if "host reference used" in r.message]) == 1


class _Capabilities:
    """Stand-in for ``taichi.nw``: describes the given operations for f32/f64 on x64 and cuda."""

    CAPABILITIES_VERSION = 1

    def __init__(self, operations):
        self.operations = set(operations)

    def supports(self, operation, *, dtype=None, arch=None, **query):
        return (
            operation in self.operations
            and dtype in (None, "f32", "f64")
            and arch in (None, "x64", "cuda")
        )


@pytest.fixture
def capabilities(monkeypatch):
    """Set the stand-in engine (``None``: no ``taichi.nw``) and the backend name."""
    from tisolvers.linear import engine_rap

    previous = _nw_engine.set_path_override(None)

    def use(operations=(engine_rap.SPGEMM_OPERATION,), arch="cuda", importable=True):
        nw = None if operations is None else _Capabilities(operations)
        monkeypatch.setattr(_nw_engine, "engine", lambda: nw)
        monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
        monkeypatch.setattr(engine_rap, "engine_spgemm_available", lambda: importable)

    yield use
    _nw_engine.set_path_override(previous)


def test_refresh_path_native_when_engine_describes_the_qualified_triple(capabilities):
    from tisolvers.linear.engine_rap import refresh_path

    capabilities()
    assert refresh_path(ti.f64) == ("native", None)


@pytest.mark.parametrize(
    ("setup", "dtype", "reason"),
    [
        ({"operations": None}, ti.f64, "not an NW Engine build"),
        ({"operations": ()}, ti.f64, "does not provide sparse.spgemm_values_into"),
        ({"arch": "arm64"}, ti.f64, "for f64 on arm64"),
        ({"arch": "x64"}, ti.f64, "not qualified for f64 on x64"),
        ({}, ti.f32, "not qualified for f32 on cuda"),
        ({"importable": False}, ti.f64, "taichi.nw.sparse cannot provide"),
    ],
)
def test_refresh_path_reference_with_reason(capabilities, setup, dtype, reason):
    from tisolvers.linear.engine_rap import refresh_path

    capabilities(**setup)
    path, why = refresh_path(dtype)
    assert path == "reference"
    assert reason in why


def test_refresh_path_follows_the_path_override(capabilities):
    from tisolvers.linear.engine_rap import refresh_path

    capabilities()
    _nw_engine.set_path_override("reference")
    assert refresh_path(ti.f64) == (
        "reference",
        "the tisolvers._nw_engine path override is 'reference'",
    )
    capabilities(arch="x64")
    _nw_engine.set_path_override("native")
    assert refresh_path(ti.f64) == ("native", None)
    capabilities(operations=())
    with pytest.raises(RuntimeError, match=r"native sparse\.spgemm_values_into was requested"):
        refresh_path(ti.f64)


def test_engine_backend_refused_without_engine(monkeypatch):
    """Without taichi.nw.sparse the backend cannot be constructed."""
    from tisolvers.linear import engine_rap

    monkeypatch.setattr(engine_rap, "_engine_sparse", lambda: None)
    with pytest.raises(RuntimeError, match=r"taichi\.nw\.sparse"):
        EngineSpGEMMNumericRefresh()
