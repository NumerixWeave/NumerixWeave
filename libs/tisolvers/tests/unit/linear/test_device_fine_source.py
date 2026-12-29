"""``SmoothedAggregationAMGPreconditioner.set_device_fine_source``: a fine operator whose values
are already on the device refreshes the hierarchy and the V-cycle to the same numbers as the
host ``csr_provider`` path.

Each test runs with the default host backend, with ``EngineSpGEMMNumericRefresh`` on a numpy
stand-in for ``taichi.nw.sparse`` (the device path logic on any Taichi build), and, on NW Engine
builds, with the real engine op.
"""

import types

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tisolvers.linear import TaichiRAPNumericRefresh
from tisolvers.linear.bsr import scalar_csr_to_bsr_arrays
from tisolvers.linear.device_fine import DeviceBackedCSR
from tisolvers.linear.engine_rap import EngineSpGEMMNumericRefresh, engine_spgemm_available

from .test_smoothed_aggregation_amg import _hex8_block, _hex8_ke, _hex8_tangent, _vector_amg


def _fake_spgemm(
    out, a_ptr, a_col, a, b_ptr, b_col, b, c_ptr, c_col, status, *, a_shape, b_shape,
    a_slot=None, row_mask=None, chain=False,
):  # fmt: skip
    """numpy stand-in for ``spgemm_values_into`` (no slots or masks)."""
    if chain and int(status[None]) != 0:
        return
    A = sp.csr_matrix((a.to_numpy(), a_col.to_numpy(), a_ptr.to_numpy()), shape=a_shape)
    B = sp.csr_matrix((b.to_numpy(), b_col.to_numpy(), b_ptr.to_numpy()), shape=b_shape)
    C = (A @ B).toarray()
    cp = c_ptr.to_numpy().astype(np.int64)
    rows = np.repeat(np.arange(cp.shape[0] - 1), np.diff(cp))
    out.from_numpy(np.ascontiguousarray(C[rows, c_col.to_numpy()]))
    status[None] = 0


FAKE_ENGINE = types.SimpleNamespace(spgemm_values_into=_fake_spgemm)


@pytest.fixture(params=["host", "fake_engine", "engine"])
def backend(request, monkeypatch):
    """A factory of the numeric backend under test."""
    if request.param == "host":
        return TaichiRAPNumericRefresh
    if request.param == "engine":
        if not engine_spgemm_available():
            pytest.skip("needs taichi.nw.sparse (NW Engine build)")
        return EngineSpGEMMNumericRefresh
    from tisolvers.linear import engine_rap

    monkeypatch.setattr(engine_rap, "_engine_sparse", lambda: FAKE_ENGINE)
    return EngineSpGEMMNumericRefresh


class _Source:
    """Device fine source backed by a host CSR: uploads values and BSR blocks on refresh."""

    def __init__(self, K, block_size=3):
        self.K = K
        self.shape = K.shape
        self.indptr = np.ascontiguousarray(K.indptr, dtype=np.int32)
        self.indices = np.ascontiguousarray(K.indices, dtype=np.int32)
        self.values = ti.ndarray(ti.f64, shape=(K.nnz,))
        bi, bx, bd = scalar_csr_to_bsr_arrays(K, block_size)
        self.block_size = block_size
        self.block_indptr, self.block_indices = bi, bx
        self.block_data = ti.ndarray(ti.f64, shape=bd.shape)
        self.pattern_revision = 0
        self.n_refreshes = 0
        self.last_timings = {}

    def refresh(self):
        self.values.from_numpy(np.ascontiguousarray(self.K.data, dtype=np.float64))
        self.block_data.from_numpy(scalar_csr_to_bsr_arrays(self.K, self.block_size)[2])
        self.n_refreshes += 1
        self.last_timings = {"assemble_s": 0.0}


def _problem(seed=0):
    conn, X, fixed = _hex8_block(4)
    Ke = _hex8_ke()
    rng = np.random.default_rng(seed)

    def tangent():
        return _hex8_tangent(conn, len(X), rng.uniform(0.5, 1.5, len(conn)), Ke, fixed)

    return X, fixed, tangent


def _apply(prec, r):
    n = r.shape[0]
    rf = ti.Vector.field(3, ti.f64, shape=(n,))
    zf = ti.Vector.field(3, ti.f64, shape=(n,))
    rf.from_numpy(r)
    prec.apply(zf, rf)
    return zf.to_numpy()


def test_device_source_matches_host_path(backend):
    """Setup, then two in-place refreshes: levels and V-cycle output equal the host path."""
    X, fixed, tangent = _problem()
    Ks = [tangent() for _ in range(3)]
    r = np.random.default_rng(1).standard_normal((len(X), 3))

    host_holder = {"rev": 0, "K": Ks[0]}
    host, _ = _vector_amg(host_holder, X, fixed)
    host.set_numeric_backend(backend())

    dev_holder = {"rev": 0}
    dev, _ = _vector_amg(dev_holder, X, fixed)
    engine = backend()
    dev.set_numeric_backend(engine)
    source = _Source(Ks[0])
    dev.set_device_fine_source(source)

    for rev, K in enumerate(Ks):
        host_holder["rev"], host_holder["K"] = rev, K
        dev_holder["rev"], source.K = rev, K
        host.assemble()
        dev.assemble()
        if rev == 0:
            assert dev.last_device_timings["path"] == "setup"
        assert len(dev.levels) == len(host.levels) >= 3
        for a, b in zip(dev.levels, host.levels, strict=True):
            np.testing.assert_array_equal(a.A_csr.indptr, b.A_csr.indptr)
            np.testing.assert_array_equal(a.A_csr.indices, b.A_csr.indices)
            np.testing.assert_allclose(a.A_csr.data, b.A_csr.data, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(_apply(dev, r), _apply(host, r), rtol=1e-10, atol=1e-12)

    assert source.n_refreshes == 3
    assert dev.n_builds == 1 and dev.n_refreshes == 2 and dev.n_vcycle_builds == 1
    assert isinstance(dev.levels[0].A_csr, DeviceBackedCSR)
    t = dev.last_device_timings
    assert t["in_place"] is True
    for key in ("assemble_s", "refresh_s", "vcycle_refresh_s", "host_copies_s", "total_s"):
        assert t[key] >= 0.0
    if isinstance(engine, EngineSpGEMMNumericRefresh):
        assert t["path"] == "device"
        assert engine.n_device_refreshes == 2 and engine.n_plan_builds == 1
        # The device path never needs the fine values on the host once the plan exists.
        assert t["fine_host_copies_s"] == 0.0
    else:
        assert t["path"] == "host_backend"


def test_device_vcycle_refresh_skips_host_bsr_conversion(monkeypatch):
    """With block data from the source, the fine BSR operator is not converted on the host."""
    from tisolvers.linear import bsr as bsr_mod

    X, fixed, tangent = _problem()
    holder = {"rev": 0}
    prec, _ = _vector_amg(holder, X, fixed)
    source = _Source(tangent())
    prec.set_device_fine_source(source)
    prec.assemble()
    r = np.random.default_rng(2).standard_normal((len(X), 3))
    _apply(prec, r)

    calls = []
    real = bsr_mod.scalar_csr_to_bsr_arrays
    monkeypatch.setattr(
        bsr_mod, "scalar_csr_to_bsr_arrays", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    holder["rev"], source.K = 1, tangent()
    source.refresh = types.MethodType(
        lambda self: (
            self.values.from_numpy(self.K.data),
            self.block_data.from_numpy(real(self.K, 3)[2]),
        ),
        source,
    )
    prec.assemble()
    assert calls == []
    got = prec._bsr_fine._block_data.to_numpy()
    np.testing.assert_array_equal(got, real(source.K, 3)[2])
    np.testing.assert_array_equal(prec._vcycle._diag_fields[0].to_numpy(), source.K.diagonal())


def test_changed_source_pattern_rebuilds(backend):
    """A source with another pattern revision and pattern triggers a full setup."""
    X, fixed, tangent = _problem()
    holder = {"rev": 0}
    prec, _ = _vector_amg(holder, X, fixed)
    prec.set_numeric_backend(backend())
    source = _Source(tangent())
    prec.set_device_fine_source(source)
    prec.assemble()
    assert prec.n_builds == 1

    K = tangent()
    n = K.shape[0]
    i, j = n - 1, n // 2  # free DOFs of nodes that share no element
    assert not fixed[i] and not fixed[j] and K[i, j] == 0.0
    K = (K + sp.csr_matrix(([1e-6, 1e-6], ([i, j], [j, i])), shape=K.shape)).tocsr()
    K.sort_indices()
    other = _Source(K)
    other.pattern_revision = 1
    prec.set_device_fine_source(other)
    holder["rev"] = 1
    prec.assemble()
    assert prec.n_builds == 2
    assert prec.last_device_timings["path"] == "setup"


def test_exactly_zero_coarse_entries_keep_the_setup_patterns(backend):
    """A refresh whose coarse values cancel to exact zeros is still adopted in place.

    Only the constrained identity survives in the fine values, so most coarse entries are
    exactly zero; the levels keep the patterns build_hierarchy made.
    """
    X, fixed, tangent = _problem()
    holder = {"rev": 0}
    prec, _ = _vector_amg(holder, X, fixed)
    prec.set_numeric_backend(backend())
    source = _Source(tangent())
    prec.set_device_fine_source(source)
    prec.assemble()
    setup = [(lvl.A_csr.indptr.copy(), lvl.A_csr.indices.copy()) for lvl in prec.levels]
    K = source.K.copy()
    rows = np.repeat(np.arange(K.shape[0]), np.diff(K.indptr))
    K.data[~(fixed[rows] & (rows == K.indices))] = 0.0
    source.K, holder["rev"] = K, 1
    prec.assemble()
    assert prec.last_device_timings["in_place"] is True
    assert any(np.count_nonzero(lvl.A_csr.data == 0.0) for lvl in prec.levels[1:])
    for lvl, (indptr, indices) in zip(prec.levels, setup, strict=True):
        np.testing.assert_array_equal(lvl.A_csr.indptr, indptr)
        np.testing.assert_array_equal(lvl.A_csr.indices, indices)


def test_device_backed_csr_copies_only_on_data_read():
    """Pattern and shape reads do not copy; a data read after mark_stale copies once."""
    K = sp.random(12, 12, density=0.3, random_state=0, format="csr") + sp.eye(12)
    K = K.tocsr()
    K.sort_indices()
    source = _Source(K, block_size=3)
    source.refresh()
    lazy = DeviceBackedCSR(source)
    assert lazy.shape == (12, 12) and lazy.nnz == K.nnz
    assert lazy.n_syncs == 0
    np.testing.assert_array_equal(lazy.data, K.data)
    np.testing.assert_array_equal(lazy.diagonal(), K.diagonal())
    assert lazy.n_syncs == 1
    lazy.mark_stale()
    np.testing.assert_array_equal(lazy.copy().data, K.data)
    assert lazy.n_syncs == 2
