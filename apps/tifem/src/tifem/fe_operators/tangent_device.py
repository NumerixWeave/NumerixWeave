"""Device assembly of the global mechanical tangent for the hp_multigrid preconditioner.

:class:`DeviceTangentAssembly` produces, on the device and once per Newton update, the same
constrained global tangent as :func:`~tifem.fe_operators.tangent_csr.assemble_global_tangent_csr`
(CSR values over a fixed pattern) and the block data of its ``dim x dim`` BSR view. It is a
device fine source for
:meth:`tisolvers.linear.SmoothedAggregationAMGPreconditioner.set_device_fine_source`.

Everything symbolic is computed once per (connectivity, interface connectivity, Dirichlet
mask): the CSR pattern (taken from ``assemble_global_tangent_csr`` itself), the CSR slot of
every element-tangent entry (``-1`` in a constrained row or column), the diagonal slots of the
constrained DOFs, and the BSR slot of every CSR entry. A refresh then sums the element
tangents with ``taichi.nw.sparse.assemble_csr_values_into`` and packs the BSR blocks with
``taichi.nw.sparse.csr_to_bsr_values_into``; the engine status is read once at the end.

The ops read ``Sim.Ktangent`` and the cohesive ``Ktangent`` fields directly, in their original
element order (the slot map already accounts for the domain permutation), and the blocks are
packed straight into the fine BSR operator's storage when the preconditioner hands it over
(:meth:`DeviceTangentAssembly.set_block_output`). An engine that cannot read a field (an older
build, a field in another precision or without a contiguous view) gets a device copy into a
flat ndarray instead, decided once at the first refresh. Host arrays (the hourglass term, the
matrix-free cohesive tangent) are uploaded into ndarrays. Node-diagonal blocks of tangent
loads (the roller contact ``K_c`` fields, one ``dim x dim`` block per candidate node) are
copied on the device into a flat buffer by a kernel and scattered over their own slot map.

The same plan serves the sparse direct solve on CUDA (``linear_solver: direct``): built with
``bsr=False`` and ``consistent=True`` it fills only the CSR values of the consistent tangent
(full roller blocks ``K_c`` and the consistent cohesive tangent whatever
``preconditioner_matrix`` says), the matrix of ``consistent_tangent_csr_provider``, and the
engine factorises :attr:`DeviceTangentAssembly.values` in place
(:meth:`tisolvers.linear.SparseDirectSolver.set_device_source`). That route needs only
``assemble_csr_values_into``.

The two engine ops exist only in NW Engine builds; without them the class refuses to be
constructed and the host path stays the only one. :func:`device_tangent_assembly_path`
says whether a model can use this assembly; the hp_multigrid and direct-solve wiring of the
component factory make the choice.
"""

import copy
import time

import numpy as np
import taichi as ti

from .tangent_csr import _block_dofs, _flatten_mask, assemble_global_tangent_csr

__all__ = [
    "ASSEMBLY_OPERATIONS",
    "CSR_ASSEMBLY_OPERATIONS",
    "QUALIFIED",
    "DeviceTangentAssembly",
    "device_tangent_assembly_available",
    "device_tangent_assembly_for",
    "device_tangent_assembly_path",
]

ASSEMBLY_OPERATIONS = ("sparse.assemble_csr_values_into", "sparse.csr_to_bsr_values_into")
# The CSR values alone (no BSR view), as the sparse direct solve takes them.
CSR_ASSEMBLY_OPERATIONS = ("sparse.assemble_csr_values_into",)

# (operation, dtype, backend) triples with native qualification evidence: CUDA f64, measured
# together with the engine SpGEMM refresh of tisolvers on one GB10.
QUALIFIED = frozenset((operation, "f64", "cuda") for operation in ASSEMBLY_OPERATIONS)

# Element-tangent entries handled per chunk while the slot map is built (host memory bound).
_CHUNK_ENTRIES = 1 << 24


def _field_errors() -> tuple:
    """Exceptions an engine op raises, before any device work, for an operand it cannot read."""
    try:
        from taichi.nw.linalg import FieldLayoutError
    except ImportError:
        return ()
    return (FieldLayoutError,)


def _engine_sparse():
    """``taichi.nw.sparse`` when it has the CSR assembly op, else ``None``.

    The BSR packing op is checked where it is needed (:func:`_has_ops`).
    """
    try:
        from taichi.nw import sparse
    except ImportError:
        return None
    if not hasattr(sparse, "assemble_csr_values_into"):
        return None
    return sparse


def _has_ops(sparse, bsr: bool) -> bool:
    return sparse is not None and (not bsr or hasattr(sparse, "csr_to_bsr_values_into"))


def device_tangent_assembly_available(bsr: bool = True) -> bool:
    """True when the engine assembly op (and, with ``bsr``, the BSR packing op) can be imported."""
    return _has_ops(_engine_sparse(), bsr)


def device_tangent_assembly_path(
    sim, mech_op, domain_manager, dtype=ti.f64, *, bsr: bool = True, consistent: bool = False
):
    """``("native", None)`` when :func:`device_tangent_assembly_for` can serve this model,
    else ``("reference", reason)``.

    The engine ops (:data:`ASSEMBLY_OPERATIONS`, or :data:`CSR_ASSEMBLY_OPERATIONS` without
    ``bsr``) are looked up with :func:`tisolvers.linear.engine_rap.engine_path`, so the
    ``tisolvers._nw_engine`` path override governs them together with the engine SpGEMM
    refresh. The model is refused when its mechanical operator can switch tangent backends
    (the plan is fixed), when a tangent load has no device nodal blocks, under
    ``preconditioner_matrix: secant`` beside a cohesive interface (unless ``consistent``: the
    consistent tangent takes the consistent cohesive tangent the device reads), when the mesh
    has more than one element type, or when ``sim.Ktangent`` is not a ``(NELM, nd, nd)``
    scalar field in ``dtype``. Rollers are assembled on the device. Only what can be
    checked before the plan is built is checked here; :class:`DeviceTangentAssembly` raises
    ``ValueError`` for the rest.
    """
    from tisolvers.linear.engine_rap import engine_path

    from .switchable import SwitchableFEOperator

    operations = ASSEMBLY_OPERATIONS if bsr else CSR_ASSEMBLY_OPERATIONS
    path, reason = engine_path(
        operations, QUALIFIED, dtype, device_tangent_assembly_available(bsr=bsr)
    )
    if reason is not None:
        return path, reason
    if isinstance(mech_op, SwitchableFEOperator):
        return "reference", (
            "the mechanical operator switches tangent backends, which a fixed device plan "
            "does not follow"
        )
    for load in _tangent_loads(mech_op):
        if not callable(getattr(load, "tangent_block_field", None)):
            return "reference", (
                f"the tangent load {getattr(load, 'name', type(load).__name__)!r} has no "
                "device nodal blocks (tangent_block_field)"
            )
    if (
        not consistent
        and getattr(mech_op, "_positive_preconditioner", False) is True
        and _has_cohesive(mech_op)
    ):
        return "reference", (
            "preconditioner_matrix: secant beside a cohesive interface: the secant cohesive "
            "moduli are expanded to element matrices on the host only"
        )
    etypes = {d.etype for d in domain_manager.domains if d.nelem > 0}
    if len(etypes) > 1:
        return "reference", f"the mesh has {len(etypes)} element types; the plan takes one"
    bulk = getattr(sim, "Ktangent", None)
    if not isinstance(bulk, ti.ScalarField) or len(bulk.shape) != 3:
        return "reference", "Sim.Ktangent is not a (NELM, nd, nd) scalar field"
    if bulk.dtype != dtype:
        return "reference", f"Sim.Ktangent is {bulk.dtype}; the device route takes {dtype}"
    return "native", None


@ti.kernel
def _flatten_tangent(dst: ti.types.ndarray(ndim=1), src: ti.template()):
    """``dst[(e * n1 + i) * n2 + j] = src[e, i, j]`` for a scalar 3-D field."""
    for e, i, j in src:
        dst[(e * src.shape[1] + i) * src.shape[2] + j] = src[e, i, j]


@ti.kernel
def _flatten_blocks(dst: ti.types.ndarray(ndim=1), src: ti.template()):
    """``dst[(i * n + a) * m + b] = src[i][a, b]`` for a 1-D ``n x m`` matrix field."""
    for i in src:
        for a in ti.static(range(src.n)):
            for b in ti.static(range(src.m)):
                dst[(i * src.n + a) * src.m + b] = src[i][a, b]


def _index_dtype(top: int):
    return (ti.i32, np.int32) if top < 2**31 - 1 else (ti.i64, np.int64)


def _device_array(host, ti_dtype):
    arr = ti.ndarray(ti_dtype, shape=tuple(host.shape))
    arr.from_numpy(np.ascontiguousarray(host))
    return arr


def _orig_order_connectivity(domain_manager) -> np.ndarray:
    """Element connectivity in original element order (the order of ``Sim.Ktangent``)."""
    perm2orig, _ = domain_manager.get_perm_maps()
    conn = None
    for d in domain_manager.domains:
        if d.nelem == 0:
            continue
        dconn = np.asarray(domain_manager.get_domain_conn(d.did))
        if conn is None:
            conn = np.empty((int(perm2orig.shape[0]), dconn.shape[1]), dtype=np.int64)
        conn[perm2orig[d.start : d.end]] = dconn
    if conn is None:
        return np.empty((0, 0), dtype=np.int64)
    return conn


class DeviceTangentAssembly:
    """Constrained global tangent assembled on the device over a fixed pattern.

    Args:
        bulk_tangent: the scalar Taichi field ``(NELM, nd, nd)`` of element tangents in
            original element order (``Sim.Ktangent``), or a zero-argument callable
            returning it (read at every refresh, so a rebound field is followed).
        domain_manager: a built ``DomainManager``; single element type only.
        nnodes, dim: mesh size; DOFs are node-major ``n * dim + c``.
        dirichlet_mask: optional ``(nnodes, dim)`` or flat mask, 1 = constrained; those DOFs
            become identity rows and columns.
        interface_tangent: optional zero-argument callable returning the interface element
            tangents ``(n_if, nloc * dim, nloc * dim)``: a scalar Taichi field (read in
            place) or a host array (uploaded).
        interface_connectivity: ``(n_if, nloc)`` node indices of the interface elements.
        extra_bulk: optional zero-argument callable returning a host array of the bulk
            shape to add to the bulk tangents, or ``None`` to add nothing this refresh.
        node_blocks: optional sequence of ``(nodes, blocks)`` pairs of node-diagonal terms
            (tangent loads such as rollers): ``nodes`` an ``(n,)`` array of node indices
            and ``blocks`` a zero-argument callable returning the current ``dim x dim``
            blocks as a 1-D ``ti.Matrix.field`` of length ``n`` (copied on the device each
            refresh) or an ``(n, dim, dim)`` host array (uploaded). Every listed node keeps
            its pattern entries whatever the values, so a change of the contact set
            refreshes values only.
        block_size: BSR block size, ``dim`` by default.
        dtype: value precision (``ti.f64`` by default).
        bsr: build the BSR view and pack it at every refresh (the hp_multigrid fine
            operator). ``False`` fills the CSR values only and needs only
            ``assemble_csr_values_into``; the block attributes are then ``None``.

    Attributes:
        shape, indptr, indices, values, block_size, block_indptr, block_indices,
        block_data, block_output, pattern_revision: the device fine source protocol of
            :mod:`tisolvers.linear.device_fine`. ``block_data`` is ``None`` until blocks are
            packed into this object's own buffer.
        direct_fields: whether the ops read the tangent fields directly (``None`` before
            the first refresh).
        last_timings: wall times of the last :meth:`refresh` in seconds, each after a
            device sync: ``tangents_s`` (host uploads, and field copies on the copy route),
            ``assemble_s``, ``pack_s``, ``status_s`` (the one status read).
        plan_s: time spent building the symbolic plan.
        n_refreshes: refreshes done.

    Raises:
        RuntimeError: on construction without the engine ops.
    """

    #: Kept constant: every slot map is built against one pattern, fixed by construction
    #: (every cohesive element and every tangent-load node keeps its entries whatever its
    #: values). A consumer re-analyses when it changes.
    pattern_revision = 0

    def __init__(
        self,
        bulk_tangent,
        domain_manager,
        nnodes: int,
        dim: int,
        *,
        dirichlet_mask=None,
        interface_tangent=None,
        interface_connectivity=None,
        extra_bulk=None,
        node_blocks=None,
        block_size: int | None = None,
        dtype=ti.f64,
        bsr: bool = True,
    ):
        sparse = _engine_sparse()
        if not _has_ops(sparse, bsr):
            ops = "assemble_csr_values_into"
            if bsr:
                ops += " and csr_to_bsr_values_into"
            raise RuntimeError(
                f"DeviceTangentAssembly needs taichi.nw.sparse.{ops}, which only recent NW "
                "Engine builds provide; use the host assembly (assemble_global_tangent_csr) "
                "instead."
            )
        if (interface_tangent is None) != (interface_connectivity is None):
            raise ValueError("interface_tangent and interface_connectivity go together")
        self._sparse = sparse
        self._bulk = bulk_tangent if callable(bulk_tangent) else (lambda: bulk_tangent)
        self._interface = interface_tangent
        self._extra = extra_bulk
        self._node_sources = [
            (np.asarray(nodes, dtype=np.int64).reshape(-1), get)
            for nodes, get in (node_blocks or ())
        ]
        self.dtype = dtype
        self.dim = int(dim)
        self.nnodes = int(nnodes)
        self.bsr = bool(bsr)
        self.block_size = int(block_size) if block_size is not None else self.dim
        self.n_refreshes = 0
        self.last_timings: dict = {}

        t0 = time.perf_counter()
        self._build(domain_manager, dirichlet_mask, interface_connectivity)
        ti.sync()
        self.plan_s = time.perf_counter() - t0

    # ------------------------------------------------------------------ plan

    def _build(self, domain_manager, dirichlet_mask, interface_connectivity) -> None:
        from tisolvers.linear.bsr import scalar_csr_to_bsr_arrays

        dim = self.dim
        ndof = self.nnodes * dim
        if self.bsr and ndof % self.block_size:
            raise ValueError(f"{ndof} DOFs are not a multiple of block_size {self.block_size}")
        bulk = self._bulk()
        if len(bulk.shape) != 3 or bulk.shape[1] != bulk.shape[2]:
            raise ValueError(f"bulk tangent must be (NELM, nd, nd); got {tuple(bulk.shape)}")
        nelm, nd = int(bulk.shape[0]), int(bulk.shape[1])
        conn = _orig_order_connectivity(domain_manager)
        if conn.shape[0] != nelm or (nelm and conn.shape[1] * dim != nd):
            raise ValueError(
                f"bulk tangent {tuple(bulk.shape)} does not fit the connectivity {conn.shape} "
                f"with dim={dim}"
            )

        iconn = None
        if interface_connectivity is not None:
            iconn = np.asarray(interface_connectivity, dtype=np.int64)
        if dirichlet_mask is None:
            flat = np.zeros(ndof, dtype=bool)
        else:
            flat = _flatten_mask(dirichlet_mask, dim)
            if flat.shape[0] != ndof:
                raise ValueError(f"dirichlet_mask has {flat.shape[0]} DOFs, expected {ndof}")

        # The pattern is the host path's own; it does not depend on the values.
        interface = []
        if iconn is not None:
            ind = iconn.shape[1] * dim
            interface.append((np.zeros((iconn.shape[0], ind, ind)), iconn))
        for nodes, _get in self._node_sources:
            interface.append((np.zeros((nodes.shape[0], dim, dim)), nodes.reshape(-1, 1)))
        A = assemble_global_tangent_csr(
            np.zeros((nelm, nd, nd)),
            domain_manager,
            self.nnodes,
            dim,
            dirichlet_mask=dirichlet_mask,
            interface=interface or None,
        )
        A.sort_indices()
        self.shape = (ndof, ndof)
        self.indptr = np.ascontiguousarray(A.indptr, dtype=np.int32)
        self.indices = np.ascontiguousarray(A.indices, dtype=np.int32)
        nnz = int(self.indices.shape[0])
        if nnz == 0 or nelm == 0:
            raise ValueError("the device tangent assembly needs a non-empty mesh")
        rows = np.repeat(np.arange(ndof, dtype=np.int64), np.diff(self.indptr.astype(np.int64)))
        keys = rows * np.int64(ndof) + self.indices.astype(np.int64)

        ti_slot, np_slot = _index_dtype(nnz)
        self._dst_bulk = self._slot_map(conn, keys, flat, np_slot, ti_slot)
        self._dst_interface = None
        if iconn is not None and iconn.shape[0] > 0:
            self._dst_interface = self._slot_map(iconn, keys, flat, np_slot, ti_slot)
        # One slot map per node-block source; an empty source has nothing to scatter.
        self._dst_nodes = [
            (self._slot_map(nodes.reshape(-1, 1), keys, flat, np_slot, ti_slot), get)
            for nodes, get in self._node_sources
            if nodes.shape[0] > 0
        ]

        held = np.flatnonzero(flat).astype(np.int64)
        self._held = None
        if held.size:
            self._held = _device_array(self._find(keys, held * np.int64(ndof) + held), ti_slot)

        self.block_indptr = self.block_indices = self._pack = None
        self.n_blocks = 0
        if self.bsr:
            # Pack map: CSR entry (r, c) -> flat scalar slot of block (r // B, c // B), C order.
            B = self.block_size
            nb = ndof // B
            self.block_indptr, self.block_indices, _ = scalar_csr_to_bsr_arrays(A, block_size=B)
            self.block_indptr = np.ascontiguousarray(self.block_indptr, dtype=np.int32)
            self.block_indices = np.ascontiguousarray(self.block_indices, dtype=np.int32)
            n_blocks = int(self.block_indices.shape[0])
            brow = np.repeat(
                np.arange(nb, dtype=np.int64), np.diff(self.block_indptr.astype(np.int64))
            )
            block_keys = brow * np.int64(nb) + self.block_indices.astype(np.int64)
            cols = self.indices.astype(np.int64)
            block = self._find(block_keys, (rows // B) * np.int64(nb) + cols // B)
            pack = block * np.int64(B * B) + (rows % B) * np.int64(B) + cols % B
            ti_pack, np_pack = _index_dtype(n_blocks * B * B)
            self._pack = _device_array(pack.astype(np_pack), ti_pack)
            self.n_blocks = n_blocks

        self.values = ti.ndarray(self.dtype, shape=(nnz,))
        self._status = ti.ndarray(ti.i32, shape=())
        # Flat tangent buffers, made on first use: only host arrays and the copy route need them.
        self._bulk_size = nelm * nd * nd
        self._buffers: dict = {}
        self.block_data = None
        self.block_output = None
        self._block_target = None
        self._refused_target = None
        self.direct_fields = None

    @staticmethod
    def _find(sorted_keys, want) -> np.ndarray:
        """Positions of ``want`` in ``sorted_keys``; every key must be present."""
        pos = np.searchsorted(sorted_keys, want)
        ok = pos < sorted_keys.shape[0]
        ok[ok] = sorted_keys[pos[ok]] == want[ok]
        if not np.all(ok):
            raise RuntimeError("an element-tangent entry has no slot in the assembled pattern")
        return pos.astype(np.int64)

    def _slot_map(self, conn, keys, flat, np_slot, ti_slot):
        """Device CSR slot of every tangent entry of ``conn`` elements, ``-1`` if constrained."""
        nelem, nloc = conn.shape
        nd = nloc * self.dim
        ndof = self.shape[0]
        dst = np.empty(nelem * nd * nd, dtype=np_slot)
        per = max(1, _CHUNK_ENTRIES // (nd * nd))
        for e0 in range(0, nelem, per):
            e1 = min(nelem, e0 + per)
            r, c = _block_dofs(conn[e0:e1], self.dim)
            r = r.astype(np.int64)
            c = c.astype(np.int64)
            free = ~(flat[r] | flat[c])
            slots = np.full(r.shape[0], -1, dtype=np.int64)
            slots[free] = self._find(keys, r[free] * np.int64(ndof) + c[free])
            dst[e0 * nd * nd : e1 * nd * nd] = slots
        return _device_array(dst, ti_slot)

    # ------------------------------------------------------------------ refresh

    def set_block_output(self, target) -> None:
        """Pack the BSR blocks into ``target`` (a ``ti.Matrix.field(B, B)`` or scalar
        ``(n_blocks, B, B)`` storage in this plan's block pattern) from the next refresh on;
        ``None`` packs into :attr:`block_data`. The caller keeps ``target`` alive while it is
        set and resets it before destroying it. A target the engine refused once is not
        tried again.
        """
        self._block_target = None if target is self._refused_target else target

    def _buffer(self, name, size):
        buf = self._buffers.get(name)
        if buf is None:
            buf = ti.ndarray(self.dtype, shape=(size,))
            self._buffers[name] = buf
        return buf

    def _operand(self, name, src, size, direct):
        """The tangent operand for ``src``: the field itself, or a flat ndarray copy/upload."""
        if isinstance(src, np.ndarray):
            buf = self._buffer(name, size)
            buf.from_numpy(np.ascontiguousarray(src.reshape(-1), dtype=np.float64))
            return buf
        if direct and src.dtype == self.dtype:
            return src
        buf = self._buffer(name, size)
        _flatten_tangent(buf, src)
        return buf

    def _node_operand(self, k, src, size):
        """Flat device buffer of node-block source ``k``: a matrix field copied by a kernel,
        or a host array uploaded."""
        buf = self._buffer(f"nodes_{k}", size)
        if isinstance(src, np.ndarray):
            buf.from_numpy(np.ascontiguousarray(src.reshape(-1), dtype=np.float64))
        else:
            if tuple(src.shape) != (size // (self.dim * self.dim),) or (src.n, src.m) != (
                self.dim,
                self.dim,
            ):
                raise ValueError(
                    f"node blocks must be a ({size // (self.dim * self.dim)},) "
                    f"{self.dim}x{self.dim} matrix field; got shape {tuple(src.shape)}"
                )
            _flatten_blocks(buf, src)
        return buf

    def _assemble(self, direct):
        sp = self._sparse
        n = self.shape
        t0 = time.perf_counter()
        bulk = self._operand("bulk", self._bulk(), self._bulk_size, direct)
        iface = None
        if self._dst_interface is not None:
            iface = self._operand(
                "interface", self._interface(), int(self._dst_interface.shape[0]), direct
            )
        extra = self._extra() if self._extra is not None else None
        if extra is not None:
            extra = self._operand("extra", np.asarray(extra), self._bulk_size, direct)
        nodal = [
            (self._node_operand(k, get(), int(dst.shape[0])), dst)
            for k, (dst, get) in enumerate(self._dst_nodes)
        ]
        ti.sync()
        t1 = time.perf_counter()
        sp.assemble_csr_values_into(
            self.values, bulk, self._dst_bulk, self._held, self._status, local_shape=n
        )
        if extra is not None:
            sp.assemble_csr_values_into(
                self.values, extra, self._dst_bulk, None, self._status,
                local_shape=n, add=True, chain=True,
            )  # fmt: skip
        if iface is not None:
            sp.assemble_csr_values_into(
                self.values, iface, self._dst_interface, None, self._status,
                local_shape=n, add=True, chain=True,
            )  # fmt: skip
        for blocks, dst in nodal:
            sp.assemble_csr_values_into(
                self.values, blocks, dst, None, self._status,
                local_shape=n, add=True, chain=True,
            )  # fmt: skip
        ti.sync()
        return t1 - t0, time.perf_counter() - t1

    def _pack_blocks(self):
        """Pack into the handed-over storage, or into :attr:`block_data`; returns the output."""
        sp = self._sparse
        target = self._block_target
        if target is not None:
            try:
                sp.csr_to_bsr_values_into(
                    target, self.values, self._pack, self._status, local_shape=self.shape,
                    chain=True,
                )  # fmt: skip
                return target
            except _field_errors():
                # This engine cannot write that storage: use the own buffer from now on.
                self._refused_target = target
                self._block_target = None
        if self.block_data is None:
            B = self.block_size
            self.block_data = ti.ndarray(self.dtype, shape=(self.n_blocks, B, B))
        sp.csr_to_bsr_values_into(
            self.block_data, self.values, self._pack, self._status, local_shape=self.shape,
            chain=True,
        )  # fmt: skip
        return None

    def with_own_values(self) -> "DeviceTangentAssembly":
        """A plan over the same pattern, slot maps and tangent sources with its own
        :attr:`values` and status, so two consumers can each keep their values unchanged
        between their own refreshes (two direct solvers each holding a factorisation).

        The device slot maps and scratch buffers are shared, not copied; the two plans must
        not refresh concurrently. Counters and timings start over.
        """
        twin = copy.copy(self)
        twin.values = ti.ndarray(self.dtype, shape=tuple(self.values.shape))
        twin._status = ti.ndarray(ti.i32, shape=())
        twin.block_data = None
        twin.block_output = None
        twin._block_target = None
        twin._refused_target = None
        twin.n_refreshes = 0
        twin.last_timings = {}
        return twin

    def refresh(self) -> None:
        """Assemble the current element tangents into :attr:`values` and pack the BSR blocks.

        The blocks go to the storage given to :meth:`set_block_output`, else to
        :attr:`block_data`; :attr:`block_output` says which (``None`` for ``block_data``).
        Without ``bsr`` only :attr:`values` is filled.

        Raises:
            NonfiniteOperator: engine status 2, a nonfinite tangent entry or sum. The
                Newton solve that asked for it fails and may be retried with a smaller step.
            RuntimeError: any other nonzero engine status (22: an invalid slot, which means
                this plan no longer fits the mesh).
            In both cases the outputs are not valid.
        """
        if self.direct_fields is None:
            try:
                tangents_s, assemble_s = self._assemble(direct=True)
                self.direct_fields = True
            except _field_errors():
                # Raised before any device work; the copy route recomputes everything.
                self.direct_fields = False
                tangents_s, assemble_s = self._assemble(direct=False)
        else:
            tangents_s, assemble_s = self._assemble(direct=self.direct_fields)
        t2 = time.perf_counter()
        if self.bsr:
            self.block_output = self._pack_blocks()
        ti.sync()
        t3 = time.perf_counter()
        status = int(self._status[None])
        t4 = time.perf_counter()
        self.last_timings = {
            "tangents_s": tangents_s,
            "assemble_s": assemble_s,
            "pack_s": t3 - t2,
            "status_s": t4 - t3,
        }
        if status == 2:
            from tisolvers.linear import NonfiniteOperator

            raise NonfiniteOperator(
                "device tangent assembly: engine status 2, the tangent has a nonfinite entry or sum"
            )
        if status != 0:
            reason = "an invalid slot" if status == 22 else "an engine error"
            raise RuntimeError(
                f"device tangent assembly failed with engine status {status} ({reason}); "
                "the assembled values are not valid"
            )
        self.n_refreshes += 1

    def host_csr(self):
        """The current values as a scipy CSR (one device-to-host copy), for checks."""
        import scipy.sparse as sp

        return sp.csr_matrix(
            (self.values.to_numpy().astype(np.float64), self.indices, self.indptr),
            shape=self.shape,
        )


def _tangent_loads(op) -> list:
    """The operator's tangent loads (rollers), or ``[]`` (no operator, or none declared)."""
    get = getattr(op, "_tangent_loads", None)
    return list(get()) if callable(get) else []


def _has_cohesive(op) -> bool:
    """Whether ``op`` has a cohesive interface, read without computing its tangents."""
    if op is None or not callable(getattr(op, "cohesive_element_tangents", None)):
        return False
    return _has_cohesive_tangents(op)


def _has_cohesive_tangents(op) -> bool:
    """Whether ``op.cohesive_element_tangents()`` returns tangents, without computing them.

    ``MechanicalOperatorPartial.cohesive_element_tangents`` returns ``None`` exactly when its
    ``_cohesive`` element is ``None`` and a tuple otherwise; ``SwitchableFEOperator``'s returns
    its active backend's, or ``None`` when that backend has no such method. Both are read
    without the device-to-host copy or matrix-free expansion of every element tangent the
    call makes. Any other operator is asked through the call.
    """
    from .adapters import MechanicalOperatorPartial
    from .switchable import SwitchableFEOperator

    if isinstance(op, SwitchableFEOperator):
        active = op._active()
        return callable(getattr(active, "cohesive_element_tangents", None)) and (
            _has_cohesive_tangents(active)
        )
    if isinstance(op, MechanicalOperatorPartial):
        return op._cohesive is not None
    return op.cohesive_element_tangents() is not None


def device_tangent_assembly_for(
    sim,
    mech_op,
    domain_manager,
    nnodes: int,
    dim: int,
    *,
    dirichlet_mask=None,
    consistent: bool = False,
    bsr: bool = True,
) -> DeviceTangentAssembly:
    """The device assembly of the tangent the hp_multigrid ``csr_provider`` assembles on the host.

    Bulk: ``sim.Ktangent`` (device copy), plus the hourglass stiffness when the integrator
    keeps it out of that field (host, uploaded each refresh, as on the host path). Cohesive
    elements: their ``Ktangent`` field is copied on the device; the matrix-free form expands
    its element matrices on the host and uploads them. Tangent loads (rollers): each load's
    candidate-node blocks, ``K_c`` (or ``k n n^T`` under ``preconditioner_matrix: secant``),
    copied on the device from the field ``update_tangent`` fills.

    With ``consistent`` the rollers always give ``K_c``: the matrix of
    ``consistent_tangent_csr_provider`` (the sparse direct solve's). ``bsr`` is passed to
    :class:`DeviceTangentAssembly`.
    """
    from .adapters import _cohesive_is_matrix_free, _resolve_cohesive_element

    integrator = getattr(mech_op, "integrator", None)

    def extra_bulk():
        if getattr(integrator, "_hg_factored_tangent", False) is True:
            return integrator.hourglass_element_stiffness()
        return None

    interface_tangent = None
    interface_connectivity = None
    get = getattr(mech_op, "cohesive_element_tangents", None)
    coh = _resolve_cohesive_element(sim) if callable(get) else None
    if coh is not None and _has_cohesive_tangents(mech_op):
        interface_connectivity = coh.connectivity.to_numpy()
        if _cohesive_is_matrix_free(coh):

            def interface_tangent():
                return coh.tangent_element_matrices()
        else:

            def interface_tangent():
                return coh.Ktangent

    node_blocks = []
    for load in _tangent_loads(mech_op):
        if not callable(getattr(load, "tangent_block_field", None)):
            raise ValueError(
                f"the tangent load {getattr(load, 'name', type(load).__name__)!r} has no device "
                "nodal blocks (tangent_block_field)"
            )

        def blocks(load=load):
            positive = (
                not consistent and getattr(mech_op, "_positive_preconditioner", False) is True
            )
            return load.tangent_block_field(positive_only=positive)

        node_blocks.append((load.tangent_block_nodes(), blocks))

    return DeviceTangentAssembly(
        lambda: sim.Ktangent,
        domain_manager,
        nnodes,
        dim,
        dirichlet_mask=dirichlet_mask,
        interface_tangent=interface_tangent,
        interface_connectivity=interface_connectivity,
        extra_bulk=extra_bulk,
        node_blocks=node_blocks,
        bsr=bsr,
    )
