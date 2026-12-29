"""``DeviceTangentAssembly``: the device-assembled hp_multigrid tangent equals the host
``assemble_global_tangent_csr`` (values and pattern), its packed BSR blocks equal
``BSR3Operator``'s, and the AMG preconditioner fed from it matches the host-fed one.

The mesh is a HEX8 block split into two materials, so the domain permutation is not the
identity, with a Dirichlet face, one partially held node, an interface element set and an
extra bulk term. Each test runs on a numpy stand-in for ``taichi.nw.sparse`` and, on NW Engine
builds that have the assembly ops, on the engine itself.
"""

import types

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import taichi as ti

from tifem.fe_operators import tangent_device
from tifem.fe_operators.tangent_csr import assemble_global_tangent_csr
from tifem.fe_operators.tangent_device import (
    DeviceTangentAssembly,
    device_tangent_assembly_available,
    device_tangent_assembly_for,
)
from tifem.Mesh.DomainManager import DomainManager


def _fake_scatter(out, values, slots, held, status, add, chain):
    if chain and int(status[None]) != 0:
        return
    status[None] = 0
    shape = out.to_numpy().shape  # an AoS matrix field reads as (n, B, B)
    acc = out.to_numpy().reshape(-1) if add else np.zeros(int(np.prod(shape)))
    s = slots.to_numpy().astype(np.int64)
    keep = s >= 0
    np.add.at(acc, s[keep], values.to_numpy().reshape(-1)[keep])  # fields read in C order
    if held is not None:
        acc[held.to_numpy().astype(np.int64)] = 1.0
    out.from_numpy(acc.reshape(shape))


def _fake_assemble(
    out, tangent, dst, held_diag, status, *, local_shape, row_mask=None, slot_row=None,
    add=False, chain=False,
):  # fmt: skip
    _fake_scatter(out, tangent, dst, held_diag, status, add, chain)


def _fake_pack(
    out, values, slot, status, *, local_shape, row_mask=None, slot_row=None, chain=False
):
    _fake_scatter(out, values, slot, None, status, False, chain)


def _fake_spgemm(
    out, a_ptr, a_col, a, b_ptr, b_col, b, c_ptr, c_col, status, *, a_shape, b_shape,
    a_slot=None, row_mask=None, chain=False,
):  # fmt: skip
    if chain and int(status[None]) != 0:
        return
    A = sp.csr_matrix((a.to_numpy(), a_col.to_numpy(), a_ptr.to_numpy()), shape=a_shape)
    B = sp.csr_matrix((b.to_numpy(), b_col.to_numpy(), b_ptr.to_numpy()), shape=b_shape)
    C = (A @ B).toarray()
    cp = c_ptr.to_numpy().astype(np.int64)
    rows = np.repeat(np.arange(cp.shape[0] - 1), np.diff(cp))
    out.from_numpy(np.ascontiguousarray(C[rows, c_col.to_numpy()]))
    status[None] = 0


FAKE_ENGINE = types.SimpleNamespace(
    assemble_csr_values_into=_fake_assemble,
    csr_to_bsr_values_into=_fake_pack,
    spgemm_values_into=_fake_spgemm,
)


@pytest.fixture(params=["fake_engine", "engine"])
def engine(request, monkeypatch):
    """Selects the sparse ops: the numpy stand-in, or the NW Engine (skipped without it)."""
    if request.param == "engine":
        if not device_tangent_assembly_available():
            pytest.skip("needs taichi.nw.sparse assembly ops (NW Engine build)")
        return request.param
    from tisolvers.linear import engine_rap

    monkeypatch.setattr(tangent_device, "_engine_sparse", lambda: FAKE_ENGINE)
    monkeypatch.setattr(engine_rap, "_engine_sparse", lambda: FAKE_ENGINE)
    return request.param


def _mesh(ne=3, seed=0):
    """HEX8 block, two materials in a checkerboard, a z = 0 Dirichlet face plus one held DOF."""
    nn = ne + 1
    I, J, K = np.meshgrid(np.arange(ne), np.arange(ne), np.arange(ne), indexing="ij")
    base = ((I * nn + J) * nn + K).ravel()
    off = np.array([0, nn * nn, nn * nn + nn, nn, 1, nn * nn + 1, nn * nn + nn + 1, nn + 1])
    conn = (base[:, None] + off[None, :]).astype(np.int32)
    X = np.stack(np.meshgrid(*(np.arange(nn),) * 3, indexing="ij"), -1).reshape(-1, 3)
    nelm, nnodes = conn.shape[0], X.shape[0]
    mat = (np.arange(nelm) % 2).astype(np.int32)
    dm = DomainManager(
        conn_per_type={0: conn},
        etype_id=np.zeros(nelm, dtype=np.int32),
        mat_id=mat,
        phys_id=np.zeros(nelm, dtype=np.int32),
        centroids=None,
        enable_permutation=True,
        enable_morton_sort=False,
        min_domain_size=1,
        nnodes=nnodes,
    )
    dm.build_domains()
    assert not np.array_equal(dm.perm2orig, np.arange(nelm)), "the fixture should permute"
    mask = np.zeros((nnodes, 3), dtype=np.int8)
    mask[X[:, 2] == 0] = 1
    mask[nnodes - 1, 1] = 1  # a partially held node
    # Interface elements: pairs of x = 0 face nodes glued to their x = 1 neighbours.
    face = np.flatnonzero(X[:, 0] == 0)[:8]
    iconn = np.stack([face, face + nn * nn], axis=1).reshape(-1, 8)
    rng = np.random.default_rng(seed)
    return dm, conn, X, mask, iconn, rng


def _sym(rng, n, nd):
    a = rng.standard_normal((n, nd, nd))
    return a + a.transpose(0, 2, 1) + 2 * nd * np.eye(nd)[None]


def _hex8_ke(nu=0.3):
    """Unit-cube HEX8 isotropic-elasticity stiffness (E = 1, 2x2x2 Gauss)."""
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1.0 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = mu * np.eye(3)
    xi = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)  # fmt: skip
    Ke = np.zeros((24, 24))
    for gp in xi / np.sqrt(3.0):
        dN = (
            0.25
            * xi
            * np.prod(1 + xi[:, None, :] * gp[None, None, :] * (1 - np.eye(3))[None], axis=2)
        )
        Bm = np.zeros((6, 24))
        for a, (dx, dy, dz) in enumerate(dN):
            Bm[[0, 3, 5], 3 * a] = dx, dy, dz
            Bm[[1, 3, 4], 3 * a + 1] = dy, dx, dz
            Bm[[2, 4, 5], 3 * a + 2] = dz, dy, dx
        Ke += Bm.T @ D @ Bm / 8.0
    return Ke


def _springs(n_if, k=0.5):
    """Interface blocks tying node 2m to node 2m + 1 of each element with stiffness k."""
    pair = np.kron(np.array([[1.0, -1.0], [-1.0, 1.0]]), np.eye(3))
    return k * np.broadcast_to(np.kron(np.eye(4), pair), (n_if, 24, 24)).copy()


def _field(host):
    f = ti.field(ti.f64, shape=host.shape)
    f.from_numpy(np.ascontiguousarray(host))
    return f


def _host_reference(Kb, extra, Ki, iconn, dm, nnodes, mask):
    A = assemble_global_tangent_csr(
        Kb + (extra if extra is not None else 0.0),
        dm,
        nnodes,
        3,
        dirichlet_mask=mask,
        interface=(Ki, iconn),
    )
    A.sort_indices()
    return A


@pytest.mark.parametrize("interface_on_host", [False, True])
def test_device_assembly_matches_host(engine, interface_on_host):
    """Values to rtol 1e-12 and the exact pattern of the host path; BSR blocks of BSR3Operator."""
    from tisolvers.linear.bsr import BSR3Operator

    dm, conn, X, mask, iconn, rng = _mesh()
    nnodes = X.shape[0]
    Kb = _sym(rng, conn.shape[0], 24)
    Ki = _sym(rng, iconn.shape[0], 24)
    extra = {"K": 0.1 * _sym(rng, conn.shape[0], 24)}
    bulk = _field(Kb)
    iface = Ki if interface_on_host else _field(Ki)
    plan = DeviceTangentAssembly(
        bulk,
        dm,
        nnodes,
        3,
        dirichlet_mask=mask,
        interface_tangent=lambda: iface,
        interface_connectivity=iconn,
        extra_bulk=lambda: extra["K"],
    )
    for step in range(2):
        if step == 1:
            Kb = _sym(rng, conn.shape[0], 24)
            Ki = _sym(rng, iconn.shape[0], 24)
            extra["K"] = None
            bulk.from_numpy(Kb)
            if interface_on_host:
                iface = Ki
            else:
                iface.from_numpy(Ki)
        plan.refresh()
        assert plan.direct_fields is True and plan.block_output is None
        A = _host_reference(Kb, extra["K"], Ki, iconn, dm, nnodes, mask)
        np.testing.assert_array_equal(plan.indptr, A.indptr)
        np.testing.assert_array_equal(plan.indices, A.indices)
        np.testing.assert_allclose(plan.values.to_numpy(), A.data, rtol=1e-12, atol=1e-13)
        bsr = BSR3Operator(A, block_size=3)
        np.testing.assert_array_equal(plan.block_indptr, bsr._ref_block_indptr)
        np.testing.assert_array_equal(plan.block_indices, bsr._ref_block_indices)
        np.testing.assert_allclose(
            plan.block_data.to_numpy(), bsr._block_data.to_numpy(), rtol=1e-12, atol=1e-13
        )
        bsr.release()
    assert plan.n_refreshes == 2
    assert set(plan.last_timings) >= {"tangents_s", "assemble_s", "pack_s"}


def test_packs_into_handed_over_bsr_storage(engine):
    """set_block_output: the blocks land in a BSR3Operator's matrix field, no own buffer."""
    from tisolvers.linear.bsr import BSR3Operator

    dm, conn, X, mask, _iconn, rng = _mesh()
    Kb = _sym(rng, conn.shape[0], 24)
    bulk = _field(Kb)
    plan = DeviceTangentAssembly(bulk, dm, X.shape[0], 3, dirichlet_mask=mask)
    A = assemble_global_tangent_csr(Kb, dm, X.shape[0], 3, dirichlet_mask=mask)
    bsr = BSR3Operator(A, block_size=3)
    want = bsr._block_data.to_numpy()
    bsr._block_data.fill(0.0)
    plan.set_block_output(bsr.block_storage)
    plan.refresh()
    assert plan.block_output is bsr.block_storage and plan.block_data is None
    np.testing.assert_allclose(bsr._block_data.to_numpy(), want, rtol=1e-12, atol=1e-13)


def test_copy_route_when_the_engine_refuses_fields(engine, monkeypatch):
    """An engine that cannot read a field operand gets flat ndarray copies instead."""
    if engine == "engine":
        pytest.skip("checks the fallback with a stand-in that refuses fields")

    class Refused(Exception):
        pass

    def refuse_fields(op):
        def call(out, values, *args, **kw):
            if not isinstance(values, ti.lang._ndarray.Ndarray) or not isinstance(
                out, ti.lang._ndarray.Ndarray
            ):
                raise Refused("field operand")
            return op(out, values, *args, **kw)

        return call

    strict = types.SimpleNamespace(
        assemble_csr_values_into=refuse_fields(_fake_assemble),
        csr_to_bsr_values_into=refuse_fields(_fake_pack),
    )
    monkeypatch.setattr(tangent_device, "_engine_sparse", lambda: strict)
    monkeypatch.setattr(tangent_device, "_field_errors", lambda: (Refused,))
    from tisolvers.linear.bsr import BSR3Operator

    dm, conn, X, mask, _iconn, rng = _mesh()
    Kb = _sym(rng, conn.shape[0], 24)
    plan = DeviceTangentAssembly(_field(Kb), dm, X.shape[0], 3, dirichlet_mask=mask)
    A = assemble_global_tangent_csr(Kb, dm, X.shape[0], 3, dirichlet_mask=mask)
    A.sort_indices()
    bsr = BSR3Operator(A, block_size=3)
    plan.set_block_output(bsr.block_storage)
    plan.refresh()
    assert plan.direct_fields is False and plan.block_output is None
    np.testing.assert_allclose(plan.values.to_numpy(), A.data, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        plan.block_data.to_numpy(), bsr._block_data.to_numpy(), rtol=1e-12, atol=1e-13
    )


def test_device_assembly_reports_nonfinite_tangent(engine):
    """A NaN element tangent gives engine status 2, raised as NonfiniteOperator."""
    dm, conn, X, mask, _iconn, rng = _mesh()
    Kb = _sym(rng, conn.shape[0], 24)
    # The NaN must sit on a free row and column: entries of constrained DOFs are skipped
    # before their value is read.
    free = mask[conn].reshape(conn.shape[0], -1) == 0
    e, a = np.argwhere(free)[0]
    Kb[e, a, a] = np.nan
    plan = DeviceTangentAssembly(_field(Kb), dm, X.shape[0], 3, dirichlet_mask=mask)
    if engine == "fake_engine":
        pytest.skip("the numpy stand-in does not check finiteness")
    from tisolvers.linear import NonfiniteOperator

    with pytest.raises(NonfiniteOperator, match="status 2"):
        plan.refresh()


def test_assembly_for_adds_factored_hourglass(engine):
    """device_tangent_assembly_for adds the integrator's hourglass stiffness when it is factored."""
    dm, conn, X, mask, _iconn, rng = _mesh()
    Kb = _sym(rng, conn.shape[0], 24)
    Kh = 0.01 * _sym(rng, conn.shape[0], 24)
    integrator = types.SimpleNamespace(
        _hg_factored_tangent=True, hourglass_element_stiffness=lambda: Kh
    )
    sim = types.SimpleNamespace(Ktangent=_field(Kb))
    mech_op = types.SimpleNamespace(integrator=integrator)
    plan = device_tangent_assembly_for(sim, mech_op, dm, X.shape[0], 3, dirichlet_mask=mask)
    plan.refresh()
    A = assemble_global_tangent_csr(Kb + Kh, dm, X.shape[0], 3, dirichlet_mask=mask)
    A.sort_indices()
    np.testing.assert_allclose(plan.values.to_numpy(), A.data, rtol=1e-12, atol=1e-13)


def test_preconditioner_fed_from_device_matches_host(engine):
    """Same levels and V-cycle output as the csr_provider path after two value changes."""
    from tisolvers.linear import LayoutSpec, SmoothedAggregationAMGPreconditioner
    from tisolvers.linear.engine_rap import EngineSpGEMMNumericRefresh

    dm, conn, X, mask, iconn, rng = _mesh(ne=4)
    nnodes = X.shape[0]
    Kb = rng.uniform(0.5, 1.5, (conn.shape[0], 1, 1)) * _hex8_ke()[None]
    Ki = _springs(iconn.shape[0])
    bulk, iface = _field(Kb), _field(Ki)
    state = {"rev": 0}

    def make():
        sel = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        sel.from_numpy((1.0 - mask).astype(np.float64))
        prec = SmoothedAggregationAMGPreconditioner(
            LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=3), num_levels=25,
            smoother_steps=2, max_coarse=16, block_size=3, use_bsr_fine=True,
            use_block_smoother=True, coords=X.astype(np.float64), selection=sel,
            csr_provider=lambda: _host_reference(
                bulk.to_numpy(), None, iface.to_numpy(), iconn, dm, nnodes, mask
            ),
            revision_provider=lambda: state["rev"],
        )  # fmt: skip
        prec.set_numeric_backend(EngineSpGEMMNumericRefresh())
        return prec

    host, dev = make(), make()
    plan = DeviceTangentAssembly(
        bulk,
        dm,
        nnodes,
        3,
        dirichlet_mask=mask,
        interface_tangent=lambda: iface,
        interface_connectivity=iconn,
    )
    dev.set_device_fine_source(plan)
    r = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    r.from_numpy(rng.standard_normal((nnodes, 3)))
    z_host = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    z_dev = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    for rev in range(3):
        if rev:
            # Scale the elements differently, keeping the tangents symmetric positive definite.
            bulk.from_numpy(Kb * rng.uniform(0.5, 1.5, (conn.shape[0], 1, 1)))
            iface.from_numpy(Ki * rng.uniform(0.0, 1.0, (iconn.shape[0], 1, 1)))
        state["rev"] = rev
        host.assemble()
        dev.assemble()
        assert len(dev.levels) == len(host.levels) >= 2
        for a, b in zip(dev.levels, host.levels, strict=True):
            np.testing.assert_array_equal(a.A_csr.indices, b.A_csr.indices)
            np.testing.assert_allclose(a.A_csr.data, b.A_csr.data, rtol=1e-10, atol=1e-12)
        host.apply(z_host, r)
        dev.apply(z_dev, r)
        np.testing.assert_allclose(z_dev.to_numpy(), z_host.to_numpy(), rtol=1e-10, atol=1e-12)
    t = dev.last_device_timings
    assert t["path"] == "device" and t["in_place"] is True
    # The blocks were packed straight into the fine BSR operator's storage.
    assert t["fine_bsr_in_place"] is True
    assert plan.block_output is dev._bsr_fine.block_storage
    assert plan.direct_fields is True
    for key in ("tangents_s", "assemble_s", "pack_s", "refresh_products_s", "vcycle_refresh_s"):
        assert t[key] >= 0.0


# ---------------------------------------------------------------- route selection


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


_ALL_OPS = (
    "sparse.spgemm_values_into",
    "sparse.assemble_csr_values_into",
    "sparse.csr_to_bsr_values_into",
)


@pytest.fixture
def described(monkeypatch):
    """Describe engine operations (``None``: no ``taichi.nw``) on a backend, with the numpy
    stand-ins as the importable ops. Restores the tisolvers path override."""
    from tisolvers import _nw_engine
    from tisolvers.linear import engine_rap

    previous = _nw_engine.set_path_override(None)

    def use(operations=_ALL_OPS, arch="cuda", importable=True):
        nw = None if operations is None else _Capabilities(operations)
        monkeypatch.setattr(_nw_engine, "engine", lambda: nw)
        monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
        ops = FAKE_ENGINE if importable else None
        monkeypatch.setattr(tangent_device, "_engine_sparse", lambda: ops)
        monkeypatch.setattr(engine_rap, "_engine_sparse", lambda: ops)

    yield use
    _nw_engine.set_path_override(previous)


def _sim(Kb):
    return types.SimpleNamespace(Ktangent=_field(Kb))


def test_assembly_path_native_for_a_supported_model(described):
    described()
    dm, conn, _X, _mask, _iconn, rng = _mesh()
    sim = _sim(_sym(rng, conn.shape[0], 24))
    assert tangent_device.device_tangent_assembly_path(sim, None, dm) == ("native", None)


def _two_type_mesh():
    """Two HEX8 elements under two element-type ids."""
    conn = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9, 10, 11]], dtype=np.int32)
    dm = DomainManager(
        conn_per_type={0: conn[:1], 1: conn[1:]},
        etype_id=np.array([0, 1], dtype=np.int32),
        mat_id=np.zeros(2, dtype=np.int32),
        phys_id=np.zeros(2, dtype=np.int32),
        centroids=None,
        enable_permutation=True,
        enable_morton_sort=False,
        min_domain_size=1,
        nnodes=12,
    )
    dm.build_domains()
    return dm


@pytest.mark.parametrize(
    "case",
    ["no_engine", "no_ops", "not_importable", "backend", "operator", "element", "layout", "dtype"],
)
def test_assembly_path_reference_with_reason(described, case):
    """Each unsupported case is refused before a plan is built, with its reason."""
    from tifem.fe_operators.switchable import SwitchableFEOperator

    dm, conn, _X, _mask, _iconn, rng = _mesh()
    Kb = _sym(rng, conn.shape[0], 24)
    sim, mech_op = _sim(Kb), None
    described(
        operations={"no_engine": None, "no_ops": ("sparse.spgemm_values_into",)}.get(
            case, _ALL_OPS
        ),
        arch="arm64" if case == "backend" else "cuda",
        importable=case != "not_importable",
    )
    if case == "operator":
        mech_op = SwitchableFEOperator.__new__(SwitchableFEOperator)
    elif case == "element":
        dm = _two_type_mesh()
    elif case == "layout":
        sim = types.SimpleNamespace(Ktangent=ti.Matrix.field(24, 24, ti.f64, shape=(2,)))
    elif case == "dtype":
        sim = types.SimpleNamespace(Ktangent=ti.field(ti.f32, shape=(2, 24, 24)))
    path, reason = tangent_device.device_tangent_assembly_path(sim, mech_op, dm)
    expected = {
        "no_engine": "not an NW Engine build",
        "no_ops": "does not provide sparse.assemble_csr_values_into",
        "not_importable": "taichi.nw.sparse cannot provide",
        "backend": "for f64 on arm64",
        "operator": "switches tangent backends",
        "element": "2 element types",
        "layout": "not a (NELM, nd, nd) scalar field",
        "dtype": "Sim.Ktangent is f32",
    }[case]
    assert path == "reference" and expected in reason


def _route_problem(seed=0):
    from tisolvers.linear import LayoutSpec, SmoothedAggregationAMGPreconditioner

    dm, conn, X, mask, _iconn, rng = _mesh(ne=4, seed=seed)
    nnodes = X.shape[0]
    Kb = rng.uniform(0.5, 1.5, (conn.shape[0], 1, 1)) * _hex8_ke()[None]
    sim = _sim(Kb)
    state = {"rev": 0}

    def make():
        sel = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        sel.from_numpy((1.0 - mask).astype(np.float64))
        return SmoothedAggregationAMGPreconditioner(
            LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=3), num_levels=25,
            smoother_steps=2, max_coarse=16, block_size=3, use_bsr_fine=True,
            use_block_smoother=True, coords=X.astype(np.float64), selection=sel,
            csr_provider=lambda: assemble_global_tangent_csr(
                sim.Ktangent.to_numpy(), dm, nnodes, 3, dirichlet_mask=mask
            ),
            revision_provider=lambda: state["rev"],
        )  # fmt: skip

    def select(prec, route="auto"):
        from tifem.Sim_managers.factories.component_factory import (
            _select_hp_multigrid_refresh_route,
        )

        return _select_hp_multigrid_refresh_route(
            prec, route, sim=sim, mech_op=None, domain_manager=dm, nnodes=nnodes, dim=3,
            dirichlet_mask=mask,
        )  # fmt: skip

    def step(rev):
        state["rev"] = rev
        if rev:
            sim.Ktangent.from_numpy(Kb * rng.uniform(0.5, 1.5, (conn.shape[0], 1, 1)))

    return make, select, step, nnodes, rng


def _apply(prec, r, nnodes):
    z = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    prec.apply(z, r)
    return z.to_numpy()


@pytest.mark.parametrize("ops", ["stand_in", "engine"])
def test_auto_route_takes_both_device_routes_and_matches_host(described, ops):
    """With the engine ops, 'auto' sets the device source and the engine SpGEMM backend before
    the first solve, and the levels and V-cycle output equal the host route's."""
    from tisolvers import _nw_engine
    from tisolvers.linear import EngineSpGEMMNumericRefresh, TaichiRAPNumericRefresh
    from tisolvers.linear.engine_rap import engine_spgemm_available

    if ops == "engine":
        if not (device_tangent_assembly_available() and engine_spgemm_available()):
            pytest.skip("the installed Taichi has no taichi.nw.sparse assembly and SpGEMM ops")
        # The real ops, chosen on any backend the engine describes them for.
        _nw_engine.set_path_override("native")
    else:
        described()
    make, select, step, nnodes, rng = _route_problem()
    dev, host = make(), make()
    assert select(dev) == "device"
    assert select(host, "host") == "host"
    assert isinstance(dev.numeric_backend, EngineSpGEMMNumericRefresh)
    assert isinstance(dev.device_fine_source, DeviceTangentAssembly)
    assert type(host.numeric_backend) is TaichiRAPNumericRefresh
    assert host.device_fine_source is None
    r = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    r.from_numpy(rng.standard_normal((nnodes, 3)))
    for rev in range(3):
        step(rev)
        dev.assemble()
        host.assemble()
        assert len(dev.levels) == len(host.levels) >= 2
        for a, b in zip(dev.levels, host.levels, strict=True):
            np.testing.assert_array_equal(a.A_csr.indices, b.A_csr.indices)
            np.testing.assert_allclose(a.A_csr.data, b.A_csr.data, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(
            _apply(dev, r, nnodes), _apply(host, r, nnodes), rtol=1e-10, atol=1e-12
        )
    assert dev.last_device_timings["path"] == "device"
    assert dev.numeric_backend.last_fallback_reason is None


@pytest.mark.parametrize("case", ["no_engine", "forced_host", "plan_refused"])
def test_host_route_records_the_reason_and_logs_once(described, monkeypatch, caplog, case):
    """Without the ops, with refresh_route 'host', or with a plan the assembly refuses, the
    host route stays; the reason is on the backend and logged once, not per refresh."""
    import logging

    from tisolvers.linear import TaichiRAPNumericRefresh

    described(operations=None if case == "no_engine" else _ALL_OPS)
    if case == "plan_refused":

        def refuse(*args, **kwargs):
            raise ValueError("needs a non-empty mesh")

        monkeypatch.setattr(tangent_device, "device_tangent_assembly_for", refuse)
    make, select, step, _nnodes, _rng = _route_problem()
    prec = make()
    logger = "tifem.Sim_managers.factories.component_factory"
    with caplog.at_level(logging.INFO, logger=logger):
        assert select(prec, "host" if case == "forced_host" else "auto") == "host"
        for rev in range(3):
            step(rev)
            prec.assemble()
    reason = prec.numeric_backend.last_fallback_reason
    assert type(prec.numeric_backend) is TaichiRAPNumericRefresh
    assert prec.device_fine_source is None and prec.last_device_timings == {}
    assert {
        "no_engine": "not an NW Engine build",
        "forced_host": "refresh_route is 'host'",
        "plan_refused": "refused this model: needs a non-empty mesh",
    }[case] in reason
    logged = [r for r in caplog.records if r.name == logger and "refresh route" in r.message]
    assert len(logged) == 1 and reason in logged[0].getMessage()
    assert prec.n_builds == 1 and prec.n_refreshes == 2


def test_forced_host_route_is_the_unselected_preconditioner(described):
    """refresh_route 'host' leaves the hierarchy and the V-cycle output bit for bit those of a
    preconditioner the selection never touched, even with the engine ops present."""
    described()
    make, select, step, nnodes, rng = _route_problem()
    forced, plain = make(), make()
    select(forced, "host")
    r = ti.Vector.field(3, ti.f64, shape=(nnodes,))
    r.from_numpy(rng.standard_normal((nnodes, 3)))
    for rev in range(3):
        step(rev)
        forced.assemble()
        plain.assemble()
        for a, b in zip(forced.levels, plain.levels, strict=True):
            np.testing.assert_array_equal(a.A_csr.indptr, b.A_csr.indptr)
            np.testing.assert_array_equal(a.A_csr.data, b.A_csr.data)
        np.testing.assert_array_equal(_apply(forced, r, nnodes), _apply(plain, r, nnodes))
    assert (forced.n_builds, forced.n_refreshes) == (plain.n_builds, plain.n_refreshes)


@pytest.mark.parametrize("code", [2, 22])
def test_device_route_error_raises_and_keeps_the_route(described, monkeypatch, code):
    """A nonzero engine status on the device route raises from assemble(): status 2 (a
    nonfinite tangent) as NonfiniteOperator, which NewtonKrylov reports as a failed solve,
    status 22 (an invalid slot) as a fatal RuntimeError. The route does not switch."""
    from tisolvers.linear import EngineSpGEMMNumericRefresh, NonfiniteOperator

    described()
    make, select, step, _nnodes, _rng = _route_problem()
    prec = make()
    assert select(prec) == "device"
    step(0)
    prec.assemble()

    def nonfinite(out, tangent, dst, held_diag, status, **kwargs):
        status[None] = code

    monkeypatch.setattr(
        tangent_device,
        "_engine_sparse",
        lambda: types.SimpleNamespace(
            assemble_csr_values_into=nonfinite, csr_to_bsr_values_into=_fake_pack
        ),
    )
    prec.device_fine_source._sparse = tangent_device._engine_sparse()
    step(1)
    if code == 2:
        with pytest.raises(NonfiniteOperator, match="nonfinite entry or sum"):
            prec.assemble()
    else:
        with pytest.raises(RuntimeError, match="status 22") as raised:
            prec.assemble()
        assert not isinstance(raised.value, NonfiniteOperator)
    assert isinstance(prec.numeric_backend, EngineSpGEMMNumericRefresh)
    assert prec.device_fine_source is not None


def test_nonfinite_tangent_is_a_retryable_failed_step_with_a_clear_stop_message():
    """The 'failed' Newton status NewtonKrylov gives a NonfiniteOperator is a failed step
    (solver_failed, which the cut-back retries); without cut-back the run stops with a
    message that names the nonfinite tangent."""
    from tifem.Sim_managers.strategies._inner_solve_report import newton_summary
    from tifem.Sim_managers.strategies.base import SolveStrategyBase, StepResult, newton_failed

    reason = (
        "nonfinite operator: device tangent assembly: engine status 2, the tangent has a "
        "nonfinite entry or sum"
    )
    assert newton_failed(False, "failed")
    result = StepResult(
        step=3,
        time=1.0,
        dt=0.1,
        converged=False,
        iterations=1,
        residual_norm=2.0,
        metadata={
            "newton": newton_summary(
                status="failed", reason=reason, iterations=1, residual_norm=2.0, tol=1e-8
            )
        },
        solver_failed=True,
    )
    with pytest.raises(RuntimeError, match="the tangent has a nonfinite entry or sum") as stop:
        SolveStrategyBase._stop_on_failed_step(types.SimpleNamespace(_step_count=2), result)
    assert "failed at step 2 " in str(stop.value)
    assert "cutback.enabled: true" in str(stop.value)


def _cohesive_stand_in(Ki, iconn):
    """A dense-tangent cohesive element as ``_resolve_cohesive_element`` accepts it."""
    conn = ti.field(ti.i32, shape=iconn.shape)
    conn.from_numpy(iconn.astype(np.int32))
    noop = lambda *a, **k: None  # noqa: E731
    return types.SimpleNamespace(
        Ktangent=_field(Ki), connectivity=conn, nnodes=int(iconn.max()) + 1,
        Calc_Inner_Force_Cohesive=noop, Calc_Element_Stiffness_Cohesive=noop,
    )  # fmt: skip


def test_cohesive_presence_matches_the_tangent_call_without_making_it(engine, monkeypatch):
    """_has_cohesive_tangents(op) == (op.cohesive_element_tangents() is not None) for the
    partial operator, the switchable wrapper and any other operator, and
    device_tangent_assembly_for does not call cohesive_element_tangents on the first two."""
    from tifem.fe_operators.adapters import MechanicalOperatorPartial
    from tifem.fe_operators.switchable import SwitchableFEOperator

    dm, conn, X, mask, iconn, rng = _mesh()
    coh = _cohesive_stand_in(_springs(iconn.shape[0]), iconn)

    def partial(element):
        op = MechanicalOperatorPartial.__new__(MechanicalOperatorPartial)
        op._cohesive = element
        return op

    def switchable(active, other, mode="partial"):
        op = SwitchableFEOperator.__new__(SwitchableFEOperator)
        op.partial_op, op.mf_op = (active, other) if mode == "partial" else (other, active)
        op.mode = mode
        return op

    bare = types.SimpleNamespace()  # an active backend without the method
    cases = [
        partial(None),
        partial(coh),
        switchable(partial(coh), partial(None)),
        switchable(partial(None), partial(coh)),
        switchable(partial(coh), bare, mode="mf"),
        switchable(bare, partial(coh), mode="mf"),
        types.SimpleNamespace(cohesive_element_tangents=lambda: None),
        types.SimpleNamespace(cohesive_element_tangents=lambda: (np.zeros(1), iconn)),
    ]
    want = [False, True, True, False, True, False, False, True]
    for op, expected in zip(cases, want, strict=True):
        assert tangent_device._has_cohesive_tangents(op) is expected
        assert (op.cohesive_element_tangents() is not None) is expected

    def no_call(self):
        raise AssertionError("cohesive_element_tangents was called")

    monkeypatch.setattr(MechanicalOperatorPartial, "cohesive_element_tangents", no_call)
    Kb = _sym(rng, conn.shape[0], 24)
    sim = types.SimpleNamespace(Ktangent=_field(Kb), cohesive_element=coh)
    for op, expected in ((partial(coh), True), (switchable(partial(None), partial(coh)), False)):
        plan = tangent_device.device_tangent_assembly_for(
            sim, op, dm, X.shape[0], 3, dirichlet_mask=mask
        )
        assert (plan._dst_interface is not None) is expected
    plan.refresh()
    want_csr = assemble_global_tangent_csr(Kb, dm, X.shape[0], 3, dirichlet_mask=mask)
    want_csr.sort_indices()
    np.testing.assert_allclose(plan.values.to_numpy(), want_csr.data, rtol=1e-12, atol=1e-13)


# --------------------------------------------------------------------------- rollers
#
# Two rollers on the HEX8 block (axis y, radius 1): a nose above the z = 3 face and a support
# below the z = 0 face. The nose's candidates are the 16 top nodes, one of them the partially
# held node; the support's are the 16 bottom nodes, all held (their entries must vanish as on
# the host). Displacements put the nose in contact with the x = 1 top row, lift it off, then
# move the contact to the x = 2 row and the held node.

_ROLLER_R = 1.0
_ROLLER_K = 5.0


def _roller_model(X, dtype=ti.f64):
    from tifem.bc_loads.roller import RollerContact

    nnodes = X.shape[0]
    top = np.flatnonzero(X[:, 2] == 3)
    bottom = np.flatnonzero(X[:, 2] == 0)
    np_f = np.float64 if dtype == ti.f64 else np.float32
    position = ti.Vector.field(3, dtype, shape=nnodes)
    position.from_numpy(X.astype(np_f))
    displacement = ti.Vector.field(3, dtype, shape=nnodes)
    depth = 0.05
    nodes = np.concatenate([top, bottom])
    rollers = RollerContact(
        position=position,
        displacement=displacement,
        names=["nose", "support"],
        axis=np.tile([0.0, 1.0, 0.0], (2, 1)),
        radius=np.full(2, _ROLLER_R),
        center0=np.array([[1.0, 0.0, 3.0 + _ROLLER_R - depth], [2.0, 0.0, -_ROLLER_R + depth]]),
        travel=np.zeros((2, 3)),
        cand_node=nodes,
        cand_roller=np.concatenate([np.zeros(top.size), np.ones(bottom.size)]).astype(np.int32),
        cand_k=np.full(nodes.size, _ROLLER_K),
        amplitudes=[None, None],
        dtype=dtype,
    )
    return rollers, displacement, top, bottom


def _set_contact(state, X, displacement, top, bottom, held_node):
    """Displacements of the three contact states; returns the expected nose contact nodes."""
    u = np.zeros((X.shape[0], 3))
    if state == "lifted_off":
        u[top, 2] = -0.5
        u[bottom, 2] = 0.5
    elif state == "contact_change":
        u[top[X[top, 0] == 1], 2] = -0.2  # the old contact row lifts off
        row2 = top[X[top, 0] == 2]
        u[row2, 0] = -0.1  # the x = 2 row enters, inside the band
        u[row2, 2] = 0.95
        u[held_node, 0] = -1.15  # and so does the partially held node
        u[held_node, 2] = 0.95
    np_f = displacement.to_numpy().dtype
    displacement.from_numpy(u.astype(np_f))


def _host_with_rollers(Kb, dm, nnodes, mask, rollers, positive_only=False):
    blocks, nodes = rollers.tangent_node_blocks(positive_only=positive_only)
    A = assemble_global_tangent_csr(
        np.asarray(Kb, dtype=np.float64), dm, nnodes, 3, dirichlet_mask=mask,
        interface=[(blocks, nodes.reshape(-1, 1))],
    )  # fmt: skip
    A.sort_indices()
    return A


def _roller_op(rollers, positive=False):
    """The parts of a mechanical operator the device assembly reads: tangent loads only."""
    return types.SimpleNamespace(
        _tangent_loads=lambda: [rollers], _positive_preconditioner=positive
    )


@pytest.mark.parametrize("positive", [False, True], ids=["consistent", "secant"])
def test_device_assembly_with_rollers_matches_host(engine, positive):
    """In contact, lifted off and after a contact-node change, the device matrix built by
    device_tangent_assembly_for (rollers from their device K_c field) equals the host
    csr_provider's (rollers from tangent_node_blocks), entrywise to round-off, pattern
    exactly; secant takes k n n^T on both routes."""
    dm, conn, X, mask, _iconn, rng = _mesh()
    nnodes = X.shape[0]
    Kb = _sym(rng, conn.shape[0], 24)
    sim = _sim(Kb)
    rollers, disp, top, bottom = _roller_model(X)
    plan = device_tangent_assembly_for(
        sim, _roller_op(rollers, positive), dm, nnodes, 3, dirichlet_mask=mask
    )
    held_node = nnodes - 1
    assert held_node in top and mask[held_node].tolist() == [0, 1, 0]
    for state in ("in_contact", "lifted_off", "contact_change"):
        _set_contact(state, X, disp, top, bottom, held_node)
        rollers.update_tangent(None)
        Kc = rollers.Kc.to_numpy()
        active = np.flatnonzero(np.abs(Kc).reshape(Kc.shape[0], -1).max(axis=1) > 0)
        if state == "lifted_off":
            assert active.size == 0
        else:
            assert active.size > 0
        plan.refresh()
        A = _host_with_rollers(Kb, dm, nnodes, mask, rollers, positive_only=positive)
        np.testing.assert_array_equal(plan.indptr, A.indptr)
        np.testing.assert_array_equal(plan.indices, A.indices)
        np.testing.assert_allclose(plan.values.to_numpy(), A.data, rtol=1e-12, atol=1e-13)
    # The pattern did not change with the contact set; the held support nodes add nothing.
    no_rollers = DeviceTangentAssembly(_field(Kb), dm, nnodes, 3, dirichlet_mask=mask)
    np.testing.assert_array_equal(plan.indices, no_rollers.indices)
    assert plan.n_refreshes == 3


def test_device_assembly_with_rollers_f32(engine):
    """f32 tangents, roller field and plan: the same matrix as the host (f64 sums of the same
    f32 inputs) to f32 round-off."""
    dm, conn, X, mask, _iconn, rng = _mesh()
    nnodes = X.shape[0]
    Kb = _sym(rng, conn.shape[0], 24).astype(np.float32)
    bulk = ti.field(ti.f32, shape=Kb.shape)
    bulk.from_numpy(Kb)
    rollers, disp, top, bottom = _roller_model(X, dtype=ti.f32)
    plan = DeviceTangentAssembly(
        bulk, dm, nnodes, 3, dirichlet_mask=mask, dtype=ti.f32,
        node_blocks=[(rollers.tangent_block_nodes(), rollers.tangent_block_field)],
    )  # fmt: skip
    for state in ("in_contact", "contact_change"):
        _set_contact(state, X, disp, top, bottom, nnodes - 1)
        rollers.update_tangent(None)
        plan.refresh()
        A = _host_with_rollers(Kb, dm, nnodes, mask, rollers)
        np.testing.assert_array_equal(plan.indices, A.indices)
        scale = np.abs(A.data).max()
        np.testing.assert_allclose(plan.values.to_numpy(), A.data, rtol=1e-5, atol=1e-6 * scale)


def test_node_blocks_refuse_a_wrong_shape(engine):
    dm, conn, X, mask, _iconn, rng = _mesh()
    nnodes = X.shape[0]
    wrong = ti.Matrix.field(3, 3, ti.f64, shape=(5,))
    plan = DeviceTangentAssembly(
        _field(_sym(rng, conn.shape[0], 24)), dm, nnodes, 3, dirichlet_mask=mask,
        node_blocks=[(np.arange(4), lambda: wrong)],
    )  # fmt: skip
    with pytest.raises(ValueError, match="node blocks must be"):
        plan.refresh()


def test_assembly_path_native_with_rollers(described):
    """A roller model is no longer refused: rollers are assembled on the device."""
    described()
    dm, conn, X, _mask, _iconn, rng = _mesh()
    sim = _sim(_sym(rng, conn.shape[0], 24))
    rollers, *_ = _roller_model(X)
    for positive in (False, True):
        path = tangent_device.device_tangent_assembly_path(sim, _roller_op(rollers, positive), dm)
        assert path == ("native", None)


@pytest.mark.parametrize("case", ["load_without_device_blocks", "secant_beside_cohesive"])
def test_assembly_path_refuses_by_name(described, case):
    """The two configurations still assembled on the host only are refused by name."""
    described()
    dm, conn, _X, _mask, _iconn, rng = _mesh()
    sim = _sim(_sym(rng, conn.shape[0], 24))
    if case == "load_without_device_blocks":
        load = types.SimpleNamespace(name="radiation")
        op = types.SimpleNamespace(_tangent_loads=lambda: [load], _positive_preconditioner=False)
        expected = "'radiation' has no device nodal blocks"
    else:
        op = types.SimpleNamespace(
            _tangent_loads=lambda: [],
            _positive_preconditioner=True,
            cohesive_element_tangents=lambda: (np.zeros((1, 24, 24)), np.zeros((1, 8), int)),
        )
        expected = "secant beside a cohesive interface"
    path, reason = tangent_device.device_tangent_assembly_path(sim, op, dm)
    assert path == "reference" and expected in reason


@pytest.mark.parametrize("ops", ["stand_in", "engine"])
def test_roller_model_solves_alike_on_both_hp_multigrid_routes(described, ops):
    """One small roller model, hp_multigrid on the device route and on the host route: the
    same hierarchy, and GMRES on K u = f preconditioned by each gives the same residual history
    and solution to round-off in contact, lifted off and after a contact-node change."""
    from tifem.Sim_managers.factories.component_factory import _select_hp_multigrid_refresh_route
    from tisolvers import _nw_engine
    from tisolvers.linear import LayoutSpec, SmoothedAggregationAMGPreconditioner
    from tisolvers.linear.engine_rap import engine_spgemm_available

    if ops == "engine":
        if not (device_tangent_assembly_available() and engine_spgemm_available()):
            pytest.skip("the installed Taichi has no taichi.nw.sparse assembly and SpGEMM ops")
        _nw_engine.set_path_override("native")
    else:
        described()
    dm, conn, X, mask, _iconn, rng = _mesh()
    nnodes = X.shape[0]
    # A bulk modulus of 100 keeps K positive definite: the rollers' negative sliding term
    # k p / rho (about 0.26 here) exceeds the smallest eigenvalue of a unit-modulus block.
    Kb = 100.0 * rng.uniform(0.5, 1.5, (conn.shape[0], 1, 1)) * _hex8_ke()[None]
    sim = _sim(Kb)
    rollers, disp, top, bottom = _roller_model(X)
    op = _roller_op(rollers)
    state = {"rev": 0}

    def make():
        sel = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        sel.from_numpy((1.0 - mask).astype(np.float64))
        return SmoothedAggregationAMGPreconditioner(
            LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=3), num_levels=25,
            smoother_steps=2, max_coarse=16, block_size=3, use_bsr_fine=True,
            use_block_smoother=True, coords=X.astype(np.float64), selection=sel,
            csr_provider=lambda: _host_with_rollers(sim.Ktangent.to_numpy(), dm, nnodes, mask,
                                                    rollers),
            revision_provider=lambda: state["rev"],
        )  # fmt: skip

    def select(prec, route):
        return _select_hp_multigrid_refresh_route(
            prec, route, sim=sim, mech_op=op, domain_manager=dm, nnodes=nnodes, dim=3,
            dirichlet_mask=mask,
        )  # fmt: skip

    dev, host = make(), make()
    assert select(dev, "auto") == "device"
    assert select(host, "host") == "host"
    assert isinstance(dev.device_fine_source, DeviceTangentAssembly)
    f = rng.standard_normal((nnodes, 3)) * (1.0 - mask)
    for rev, contact in enumerate(("in_contact", "lifted_off", "contact_change")):
        state["rev"] = rev
        _set_contact(contact, X, disp, top, bottom, nnodes - 1)
        rollers.update_tangent(None)
        dev.assemble()
        host.assemble()
        assert len(dev.levels) == len(host.levels) >= 2
        for a, b in zip(dev.levels, host.levels, strict=True):
            np.testing.assert_array_equal(a.A_csr.indices, b.A_csr.indices)
            np.testing.assert_allclose(a.A_csr.data, b.A_csr.data, rtol=1e-10, atol=1e-12)
        K = _host_with_rollers(Kb, dm, nnodes, mask, rollers)
        runs = []
        for prec in (dev, host):

            def vcycle(v, prec=prec):
                r = ti.Vector.field(3, ti.f64, shape=(nnodes,))
                r.from_numpy(np.asarray(v, dtype=np.float64).reshape(nnodes, 3))
                return _apply(prec, r, nnodes).reshape(-1)

            M = spla.LinearOperator(K.shape, matvec=vcycle, dtype=np.float64)
            history = []
            u, info = spla.gmres(
                K, f.reshape(-1), M=M, rtol=1e-8, atol=0.0, restart=40, maxiter=1,
                callback=history.append, callback_type="pr_norm",
            )  # fmt: skip
            runs.append((u, np.array(history), info))
        (u_dev, h_dev, info_dev), (u_host, h_host, info_host) = runs
        assert info_dev == info_host == 0
        assert h_dev.shape == h_host.shape
        np.testing.assert_allclose(h_dev, h_host, rtol=1e-8, atol=0.0)
        np.testing.assert_allclose(u_dev, u_host, rtol=1e-8, atol=1e-12 * np.abs(u_host).max())
        assert np.linalg.norm(f.reshape(-1) - K @ u_dev) <= 1e-7 * np.linalg.norm(f)
    assert dev.last_device_timings["path"] == "device"


# ----------------------------------------------------------------------- sparse direct solve
#
# The direct solve's plan: CSR values only (bsr=False) of the consistent tangent
# (consistent=True), whatever preconditioner_matrix says.


def _no_pack(*_a, **_k):
    raise AssertionError("a CSR-only plan packed BSR blocks")


@pytest.fixture
def csr_only_engine(request, monkeypatch):
    """The numpy stand-in without the BSR packing op, or the NW Engine (skipped without it)."""
    if getattr(request, "param", "fake_engine") == "engine":
        if not device_tangent_assembly_available(bsr=False):
            pytest.skip("needs taichi.nw.sparse.assemble_csr_values_into (NW Engine build)")
        return "engine"
    ops = types.SimpleNamespace(assemble_csr_values_into=_fake_assemble)
    monkeypatch.setattr(tangent_device, "_engine_sparse", lambda: ops)
    return "fake_engine"


@pytest.mark.parametrize("csr_only_engine", ["fake_engine", "engine"], indirect=True)
def test_direct_plan_with_rollers_is_the_consistent_tangent(csr_only_engine):
    """Under preconditioner_matrix: secant the direct plan still takes the full K_c blocks:
    its values equal the consistent host CSR (rtol 1e-12) in contact, lifted off and after a
    contact-node change, on the pattern of the hp_multigrid plan; no BSR view is built."""
    dm, conn, X, mask, _iconn, rng = _mesh()
    nnodes = X.shape[0]
    Kb = _sym(rng, conn.shape[0], 24)
    sim = _sim(Kb)
    rollers, disp, top, bottom = _roller_model(X)
    plan = device_tangent_assembly_for(
        sim, _roller_op(rollers, positive=True), dm, nnodes, 3, dirichlet_mask=mask,
        consistent=True, bsr=False,
    )  # fmt: skip
    assert plan.bsr is False and plan.block_indptr is None and plan._pack is None
    for state in ("in_contact", "lifted_off", "contact_change"):
        _set_contact(state, X, disp, top, bottom, nnodes - 1)
        rollers.update_tangent(None)
        Kb = _sym(rng, conn.shape[0], 24)
        sim.Ktangent.from_numpy(Kb)
        plan.refresh()
        A = _host_with_rollers(Kb, dm, nnodes, mask, rollers, positive_only=False)
        np.testing.assert_array_equal(plan.indptr, A.indptr)
        np.testing.assert_array_equal(plan.indices, A.indices)
        np.testing.assert_allclose(plan.values.to_numpy(), A.data, rtol=1e-12, atol=1e-13)
        assert plan.block_output is None and plan.block_data is None
    if state == "contact_change":
        secant = _host_with_rollers(Kb, dm, nnodes, mask, rollers, positive_only=True)
        assert np.abs(secant.data - A.data).max() > 0.0  # the two forms differ here
    assert plan.pattern_revision == 0 and plan.n_refreshes == 3


@pytest.mark.parametrize("csr_only_engine", ["fake_engine", "engine"], indirect=True)
def test_direct_plan_with_a_cohesive_interface_follows_its_tangent(csr_only_engine):
    """A dense cohesive element beside a secant preconditioner setting: the plan reads the
    consistent cohesive Ktangent field in place, refresh after refresh, as the host
    consistent_tangent_csr_provider assembles it."""
    from tifem.fe_operators.adapters import MechanicalOperatorPartial

    dm, conn, X, mask, iconn, rng = _mesh()
    nnodes = X.shape[0]
    Ki = _sym(rng, iconn.shape[0], 24)
    coh = _cohesive_stand_in(Ki, iconn)
    op = MechanicalOperatorPartial.__new__(MechanicalOperatorPartial)
    op._cohesive = coh
    op.preconditioner_matrix = "secant"
    sim = types.SimpleNamespace(Ktangent=_field(_sym(rng, conn.shape[0], 24)), cohesive_element=coh)
    assert tangent_device.device_tangent_assembly_path(sim, op, dm)[0] == "reference"
    plan = device_tangent_assembly_for(
        sim, op, dm, nnodes, 3, dirichlet_mask=mask, consistent=True, bsr=False
    )
    for _ in range(3):
        Kb = _sym(rng, conn.shape[0], 24)
        Ki = _sym(rng, iconn.shape[0], 24)  # opening, damage: new interface tangents
        sim.Ktangent.from_numpy(Kb)
        coh.Ktangent.from_numpy(Ki)
        plan.refresh()
        A = _host_reference(Kb, None, Ki, iconn, dm, nnodes, mask)
        np.testing.assert_array_equal(plan.indices, A.indices)
        np.testing.assert_allclose(plan.values.to_numpy(), A.data, rtol=1e-12, atol=1e-13)


def test_with_own_values_keeps_each_plans_values(engine):
    """Two plans over one pattern: refreshing one leaves the other's values as they were."""
    dm, conn, X, mask, _iconn, rng = _mesh()
    nnodes = X.shape[0]
    K1 = _sym(rng, conn.shape[0], 24)
    bulk = _field(K1)
    plan = DeviceTangentAssembly(bulk, dm, nnodes, 3, dirichlet_mask=mask, bsr=False)
    twin = plan.with_own_values()
    assert twin.values is not plan.values and twin._dst_bulk is plan._dst_bulk
    plan.refresh()
    first = plan.values.to_numpy().copy()
    K2 = _sym(rng, conn.shape[0], 24)
    bulk.from_numpy(K2)
    twin.refresh()
    np.testing.assert_array_equal(plan.values.to_numpy(), first)
    want = assemble_global_tangent_csr(K2, dm, nnodes, 3, dirichlet_mask=mask)
    want.sort_indices()
    np.testing.assert_allclose(twin.values.to_numpy(), want.data, rtol=1e-12, atol=1e-13)
    assert plan.n_refreshes == twin.n_refreshes == 1


def test_csr_only_path_needs_only_the_assembly_op(described):
    """An engine with assemble_csr_values_into alone: native for the direct plan, reference
    (naming the packing op) for hp_multigrid; secant beside a cohesive interface is refused
    for hp_multigrid only."""
    described(operations=("sparse.assemble_csr_values_into",))
    dm, conn, _X, _mask, _iconn, rng = _mesh()
    sim = _sim(_sym(rng, conn.shape[0], 24))
    op = types.SimpleNamespace(
        _tangent_loads=lambda: [],
        _positive_preconditioner=True,
        cohesive_element_tangents=lambda: (np.zeros((1, 24, 24)), np.zeros((1, 8), int)),
    )
    path = tangent_device.device_tangent_assembly_path
    assert path(sim, op, dm, bsr=False, consistent=True) == ("native", None)
    reason = path(sim, op, dm)[1]
    assert "does not provide sparse.csr_to_bsr_values_into" in reason
    described()
    assert "secant beside a cohesive interface" in path(sim, op, dm)[1]
    assert path(sim, op, dm, consistent=True) == ("native", None)


def test_csr_only_plan_refuses_without_the_assembly_op(monkeypatch):
    monkeypatch.setattr(tangent_device, "_engine_sparse", lambda: None)
    dm, conn, X, _mask, _iconn, rng = _mesh()
    with pytest.raises(RuntimeError, match=r"taichi\.nw\.sparse\.assemble_csr_values_into,"):
        DeviceTangentAssembly(_field(_sym(rng, conn.shape[0], 24)), dm, X.shape[0], 3, bsr=False)
