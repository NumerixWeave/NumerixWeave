"""Compact FD gradient operator on a lattice subset with natural (no-flux) walls.

``(K_grad phi)_I = sum_{a,+-} W_s (phi_I - phi_J) / h_a^2`` with ``W_s = chi_I chi_J (q_I + q_J)/2``:
pointwise (per unit volume), SPSD, row sums zero, periodic wraps only active-to-active.
Isolated active voxels are rejected unless ``isolated_voxels="local_only"``.

On x slabs every rank holds the rows of its own active voxels and vectors without ghost entries. The
operator keeps the values of the neighbours' facing voxels in fields of its own: once per matvec it
fetches those of the unknown, and after each change of ``q`` those of the coefficient. Only voxels
at both ends of an active edge across a cut travel, from device to device where the transport can.
"""

# no ``from __future__ import annotations``: Taichi kernels below.

from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti

__all__ = [
    "CompactFDNeumann",
    "CoverageReport",
    "build_compact_fd_neumann",
    "connected_components",
    "edge_masks",
]


@dataclass(frozen=True)
class CoverageReport:
    """Build-time coverage diagnostic of one subset channel."""

    n_active: int
    n_active_stencils: int  # each edge counted once
    n_isolated: int  # active voxels with no active edge
    isolated_flat_indices: tuple[int, ...]
    policy: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_active": self.n_active,
            "n_active_stencils": self.n_active_stencils,
            "n_isolated": self.n_isolated,
            "isolated_voxels": self.policy,
        }


def _coverage(
    n_active: int, n_edges: int, isolated_flat: tuple[int, ...], policy: str
) -> CoverageReport:
    """The report of the whole subset; raises where it cannot carry the operator."""
    if n_active == 0:
        raise ValueError("compact_fd_neumann: the active set is empty")
    if isolated_flat and policy == "reject":
        raise ValueError(
            f"compact_fd_neumann: {len(isolated_flat)} active voxel(s) are incident to no "
            "active stencil (isolated); the gradient term vanishes there and the length "
            "scale is undefined. Set isolated_voxels='local_only' to run the local law "
            f"unregularized on them (flat indices {isolated_flat[:8]}...)."
        )
    return CoverageReport(
        n_active=n_active,
        n_active_stencils=n_edges,
        n_isolated=len(isolated_flat),
        isolated_flat_indices=isolated_flat,
        policy=policy,
    )


def edge_masks(active: np.ndarray, periodic: tuple[bool, bool, bool]) -> list[np.ndarray]:
    """Per axis, mask of edges ``(I, I + e_a)`` with both ends active, stored at ``I``; wraps only on periodic axes."""
    act = np.asarray(active, dtype=bool)
    if act.ndim != 3:
        raise ValueError(f"active mask must be 3-D; got shape {act.shape}")
    masks = []
    for a in range(3):
        nxt = np.roll(act, -1, axis=a)
        m = act & nxt
        if not periodic[a]:
            idx = [slice(None)] * 3
            idx[a] = act.shape[a] - 1
            m[tuple(idx)] = False
        masks.append(m)
    return masks


def connected_components(active: np.ndarray, periodic: tuple[bool, bool, bool]) -> np.ndarray:
    """Label connected components over active edges (``int32``, ``-1`` on inactive voxels); host-side."""
    act = np.asarray(active, dtype=bool)
    n = act.size
    parent = np.arange(n, dtype=np.int64)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    flat = np.arange(n).reshape(act.shape)
    for a, m in enumerate(edge_masks(act, periodic)):
        src = flat[m]
        dst = np.roll(flat, -1, axis=a)[m]
        for i, j in zip(src.tolist(), dst.tolist(), strict=True):
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
    labels = np.full(n, -1, dtype=np.int32)
    roots = {}
    for i in flat[act].tolist():
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        labels[i] = roots[r]
    return labels.reshape(act.shape)


@ti.data_oriented
class CompactFDNeumann:
    """``y = K_grad x`` on the compact dof vector of one subset channel.

    ``voxel_to_dof`` maps a voxel to its compact dof or ``-1``; ``dof_to_flat`` is the inverse
    (C-order flat index); ``q`` is per-dof and refreshed once per stagger, never in a matvec.

    On x slabs ``dims``, ``voxel_to_dof`` and ``dof_to_flat`` are those of the rank's slab, and
    :meth:`apply`, :meth:`apply_add`, :meth:`row_sum_bound` and the two ``refresh`` methods are
    collectives. A rank without an active voxel has ``ndof == 0``; its vectors hold one unused
    entry, because a Taichi field cannot be empty.
    """

    def __init__(
        self,
        dims: tuple[int, int, int],
        spacing: tuple[float, float, float],
        periodic: tuple[bool, bool, bool],
        voxel_to_dof: Any,
        dof_to_flat: Any,
        q: Any,
        coverage: CoverageReport,
        *,
        ndof: int | None = None,
        first_dof: int = 0,
        slab: Any = None,
        halo: Any = None,
    ) -> None:
        self.dims = tuple(int(v) for v in dims)
        self.spacing = tuple(float(v) for v in spacing)
        self.periodic = tuple(bool(v) for v in periodic)
        self.voxel_to_dof = voxel_to_dof
        self.dof_to_flat = dof_to_flat
        self.q = q
        self.coverage = coverage
        self.ndof = int(dof_to_flat.shape[0]) if ndof is None else int(ndof)
        #: The index of the first dof of this process in the dof vector of the whole grid.
        self.first_dof = int(first_dof)
        self.slab = slab
        # The axis whose faces lead to another rank; -1 where the operator holds the whole grid.
        self._cut_axis = -1 if halo is None else 0
        self._halo = halo
        if halo is not None:
            self._halo_dof, self._halo_sent = halo.dof, halo.sent
            self._halo_x, self._halo_q = halo.unknown, halo.coefficient
        self._nx, self._ny, self._nz = self.dims
        self._inv_h2 = tuple(1.0 / (h * h) for h in self.spacing)
        self._per = tuple(1 if p else 0 for p in self.periodic)

    @ti.func
    def _neighbor_dof(self, i, j, k, a: ti.template(), step: ti.template()):
        """Compact dof of ``I + step e_a`` with periodic wrap, ``-1`` if inactive / off-grid.

        ``ndof + row`` across a cut; read its values with :meth:`_unknown_at` and
        :meth:`_coefficient_at`.
        """
        n = ti.static(self.dims[a])
        c = ti.Vector([i, j, k])
        v = c[a] + step
        out = -1
        if v < 0 or v >= n:
            if ti.static(self._cut_axis == a):
                out = self._halo_dof[(step + 1) // 2, j, k]
            else:
                if ti.static(self._per[a] == 1):
                    v = (v + n) % n
                    c[a] = v
                    out = self.voxel_to_dof[c[0], c[1], c[2]]
        else:
            c[a] = v
            out = self.voxel_to_dof[c[0], c[1], c[2]]
        return out

    @ti.func
    def _unknown_at(self, x: ti.template(), dof):
        """``x`` at a dof that :meth:`_neighbor_dof` returned."""
        value = ti.cast(0.0, x.dtype)
        if ti.static(self._cut_axis < 0):
            value = x[dof]
        else:
            if dof < self.ndof:
                value = x[dof]
            else:
                value = self._halo_x[dof - self.ndof]
        return value

    @ti.func
    def _coefficient_at(self, dof):
        """``q`` at a dof that :meth:`_neighbor_dof` returned."""
        value = ti.cast(0.0, self.q.dtype)
        if ti.static(self._cut_axis < 0):
            value = self.q[dof]
        else:
            if dof < self.ndof:
                value = self.q[dof]
            else:
                value = self._halo_q[dof - self.ndof]
        return value

    @ti.kernel
    def _pack(self, rows: ti.template(), x: ti.template(), count: ti.i32):
        for r in range(count):
            rows[r] = x[self._halo_sent[r]]

    def refresh(self, x: Any) -> None:
        """Fetch the neighbours' entries of ``x``; every product needs it. Collective on slabs."""
        if self._halo is not None:
            self._pack(self._halo_x, x, self._halo.n_sent)
            self._halo.schedule.refresh(self._halo_x)

    def refresh_coefficient(self) -> None:
        """Fetch the neighbours' ``q``; call it after every change of ``q``. Collective on slabs."""
        if self._halo is not None:
            self._pack(self._halo_q, self.q, self._halo.n_sent)
            self._halo.schedule.refresh(self._halo_q)

    def apply(self, y: Any, x: Any) -> None:
        """``y[d] = sum_{a,+-} [dof_J >= 0] (q_d + q_J)/2 (x_d - x_J) / h_a^2``."""
        self.refresh(x)
        self._apply(y, x)
        if self.ndof == 0:
            y.fill(0.0)

    def apply_add(self, y: Any, x: Any) -> None:
        """``y += K_grad x`` (same stencil; lets a caller accumulate onto a mass term)."""
        self.refresh(x)
        self._apply_add(y, x)

    def row_sum_bound(self) -> float:
        """Gershgorin bound ``max_d sum_{J~d} 2 <q>_s / h_a^2`` on ``lambda_max(K_grad)``."""
        bound = self._row_sum_bound()
        return bound if self.slab is None else self.slab.max(bound)[0]

    @ti.kernel
    def _apply(self, y: ti.template(), x: ti.template()):
        """``y[d] = sum_{a,+-} [dof_J >= 0] (q_d + q_J)/2 (x_d - x_J) / h_a^2``."""
        ny = ti.static(self._ny)
        nz = ti.static(self._nz)
        for d in range(self.ndof):
            f = self.dof_to_flat[d]
            i = f // (ny * nz)
            j = (f // nz) % ny
            k = f % nz
            acc = 0.0
            for a in ti.static(range(3)):
                for step in ti.static((-1, 1)):
                    dj = self._neighbor_dof(i, j, k, a, step)
                    if dj >= 0:
                        w = 0.5 * (self.q[d] + self._coefficient_at(dj))
                        acc += w * (x[d] - self._unknown_at(x, dj)) * ti.static(self._inv_h2[a])
            y[d] = acc

    @ti.kernel
    def _apply_add(self, y: ti.template(), x: ti.template()):
        ny = ti.static(self._ny)
        nz = ti.static(self._nz)
        for d in range(self.ndof):
            f = self.dof_to_flat[d]
            i = f // (ny * nz)
            j = (f // nz) % ny
            k = f % nz
            acc = 0.0
            for a in ti.static(range(3)):
                for step in ti.static((-1, 1)):
                    dj = self._neighbor_dof(i, j, k, a, step)
                    if dj >= 0:
                        w = 0.5 * (self.q[d] + self._coefficient_at(dj))
                        acc += w * (x[d] - self._unknown_at(x, dj)) * ti.static(self._inv_h2[a])
            y[d] += acc

    @ti.func
    def row_sum(self, d):
        """The Gershgorin row sum ``sum_{J~d} 2 <q>_s / h_a^2`` of dof ``d``."""
        ny = ti.static(self._ny)
        nz = ti.static(self._nz)
        f = self.dof_to_flat[d]
        i = f // (ny * nz)
        j = (f // nz) % ny
        k = f % nz
        acc = 0.0
        for a in ti.static(range(3)):
            for step in ti.static((-1, 1)):
                dj = self._neighbor_dof(i, j, k, a, step)
                if dj >= 0:
                    acc += (self.q[d] + self._coefficient_at(dj)) * ti.static(self._inv_h2[a])
        return acc

    @ti.kernel
    def _row_sum_bound(self) -> ti.f64:
        bound = 0.0
        for d in range(self.ndof):
            ti.atomic_max(bound, self.row_sum(d))
        return bound

    def dense(self) -> np.ndarray:
        """Host assembly of ``K_grad`` ``(ndof, ndof)`` for tests; whole grid only."""
        if self._halo is not None:
            raise NotImplementedError("the dense matrix is not available on x slabs")
        ndof = self.ndof
        v2d = self.voxel_to_dof.to_numpy().reshape(-1)
        flat = self.dof_to_flat.to_numpy()
        q = self.q.to_numpy()
        nx, ny, nz = self.dims
        K = np.zeros((ndof, ndof), dtype=np.float64)
        for d in range(ndof):
            i, j, k = np.unravel_index(int(flat[d]), (nx, ny, nz))
            for a in range(3):
                for step in (-1, 1):
                    c = [i, j, k]
                    c[a] += step
                    if c[a] < 0 or c[a] >= self.dims[a]:
                        if not self.periodic[a]:
                            continue
                        c[a] %= self.dims[a]
                    dj = int(v2d[np.ravel_multi_index(tuple(c), (nx, ny, nz))])
                    if dj < 0:
                        continue
                    w = 0.5 * (q[d] + q[dj]) / self.spacing[a] ** 2
                    K[d, d] += w
                    K[d, dj] -= w
        return K


@dataclass(frozen=True)
class _Halo:
    """What an operator on x slabs exchanges with the two neighbour slabs.

    The rows of the exchange are the ``n_sent`` own dofs that a neighbour needs, then the
    neighbours' dofs that this rank needs.
    """

    dof: Any  # (2, ny, nz): ``ndof + row`` of the neighbour's voxel below and above, or -1
    sent: Any  # own dof of each sent row
    n_sent: int
    unknown: Any
    coefficient: Any
    schedule: Any  # tidist row schedule


def _checked_mask(active: np.ndarray, isolated_voxels: str) -> np.ndarray:
    act = np.asarray(active, dtype=bool)
    if act.ndim != 3:
        raise ValueError(f"active mask must be 3-D; got shape {act.shape}")
    if isolated_voxels not in ("reject", "local_only"):
        raise ValueError(
            f"isolated_voxels must be 'reject' or 'local_only'; got {isolated_voxels!r}"
        )
    return act


def _checked_coefficient(q: np.ndarray | float, ndof: int) -> np.ndarray:
    q_arr = np.broadcast_to(np.asarray(q, dtype=np.float64), (ndof,)).copy()
    if not np.all(np.isfinite(q_arr)) or np.any(q_arr < 0.0):
        raise ValueError("q must be finite and >= 0 per dof")
    return q_arr


def _place_dof_maps(act: np.ndarray, q_arr: np.ndarray, dtype) -> tuple[Any, Any, Any]:
    """``(voxel_to_dof, dof_to_flat, q)``; one unused compact entry where nothing is active."""
    flat_active = np.flatnonzero(act.reshape(-1)).astype(np.int32)
    ndof = int(flat_active.shape[0])
    v2d_np = np.full(act.size, -1, dtype=np.int32)
    v2d_np[flat_active] = np.arange(ndof, dtype=np.int32)
    voxel_to_dof = ti.field(ti.i32)
    dof_to_flat = ti.field(ti.i32)
    q_f = ti.field(dtype)
    builder = ti.FieldsBuilder()
    builder.dense(ti.ijk, act.shape).place(voxel_to_dof)
    builder.dense(ti.i, max(ndof, 1)).place(dof_to_flat, q_f)
    builder.finalize()
    voxel_to_dof.from_numpy(v2d_np.reshape(act.shape))
    if ndof:
        dof_to_flat.from_numpy(flat_active)
        q_f.from_numpy(q_arr.astype(np.float32 if dtype == ti.f32 else np.float64, copy=False))
    return voxel_to_dof, dof_to_flat, q_f


def build_compact_fd_neumann(
    active: np.ndarray,
    *,
    spacing: tuple[float, float, float],
    periodic: tuple[bool, bool, bool] = (True, True, True),
    q: np.ndarray | float,
    isolated_voxels: str = "reject",
    dtype=ti.f64,
    slab: Any = None,
) -> CompactFDNeumann:
    """Build the operator and its dof map from a full-lattice active mask.

    ``q`` is per-dof (C-order over active voxels) or a scalar. Raises ``ValueError`` on an
    isolated active voxel unless ``isolated_voxels="local_only"``.

    ``slab`` is the :class:`~tifft.domains.slab_state.SlabState` of a run on x slabs; ``active`` and
    ``q`` are then those of this rank's planes and the call is a collective. The coverage counts
    the whole grid, and whatever is refused on one rank raises on every rank.
    """
    if slab is not None:
        return _build_on_slab(
            active, spacing, periodic, q, isolated_voxels=isolated_voxels, dtype=dtype, slab=slab
        )
    act = _checked_mask(active, isolated_voxels)
    dims = tuple(int(v) for v in act.shape)
    masks = edge_masks(act, periodic)
    incident = np.zeros(dims, dtype=np.int32)
    for a, m in enumerate(masks):
        incident += m.astype(np.int32)
        incident += np.roll(m, 1, axis=a).astype(np.int32)
    isolated = act & (incident == 0)
    report = _coverage(
        int(act.sum()),
        int(sum(int(m.sum()) for m in masks)),
        tuple(int(v) for v in np.flatnonzero(isolated.reshape(-1))),
        isolated_voxels,
    )
    fields = _place_dof_maps(act, _checked_coefficient(q, report.n_active), dtype)
    return CompactFDNeumann(dims, spacing, periodic, *fields, report)


def _build_on_slab(
    active, spacing, periodic, q, *, isolated_voxels: str, dtype, slab: Any
) -> CompactFDNeumann:
    """The operator of one rank: its own rows, and the two layers that face it across the cuts.

    Whatever a rank computes or allocates by itself happens inside ``slab.gather`` or ``slab.build``:
    a rank that fails there makes the others raise too, instead of waiting in the next collective.
    """
    what = "compact_fd_neumann"

    def own_layers() -> tuple[bytes, bytes]:
        act = _checked_mask(active, isolated_voxels)
        if act.shape != tuple(slab.local_dims):
            raise ValueError(f"the active mask has the shape {act.shape}, not {slab.local_dims}")
        return np.packbits(act[0]).tobytes(), np.packbits(act[-1]).tobytes()

    def options():
        lengths = tuple(map(float, spacing))
        if len(lengths) != 3 or not all(np.isfinite(h) and h > 0.0 for h in lengths):
            raise ValueError(f"spacing must be three positive numbers; got {spacing!r}")
        return lengths, tuple(map(bool, periodic)), isolated_voxels, str(dtype)

    # Every rank's first and last layer, one bit per voxel, once.
    layers = slab.gather(what, own_layers, same=options)
    edges: list[_SlabEdges] = []

    def count() -> tuple[int, int, list[int]]:
        found = _slab_edges(np.asarray(active, dtype=bool), layers, periodic, slab)
        edges.append(found)
        return found.ndof, found.n_edges, found.isolated.tolist()

    totals = slab.gather(what, count)
    report = _coverage(
        sum(t[0] for t in totals),
        sum(t[1] for t in totals),
        tuple(int(v) for t in totals for v in t[2]),
        isolated_voxels,
    )
    [own] = edges
    act = own.active
    counts = {"ndof": own.ndof, "first_dof": sum(t[0] for t in totals[: slab.rank])}
    if slab.size == 1:
        fields = slab.build(
            what, lambda: _place_dof_maps(act, _checked_coefficient(q, own.ndof), dtype)
        )
        return CompactFDNeumann(act.shape, spacing, periodic, *fields, report, **counts, slab=slab)

    def place() -> tuple[Any, ...]:
        rows = _exchanged_rows(own, slab)
        fields = _place_dof_maps(act, _checked_coefficient(q, own.ndof), dtype)
        dof, sent_f = ti.field(ti.i32), ti.field(ti.i32)
        unknown, coefficient = ti.field(dtype), ti.field(dtype)
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, rows.halo_dof.shape).place(dof)
        builder.dense(ti.i, max(len(rows.sent), 1)).place(sent_f)
        builder.dense(ti.i, len(rows.global_ids)).place(unknown, coefficient)
        builder.finalize()
        dof.from_numpy(rows.halo_dof)
        if len(rows.sent):
            sent_f.from_numpy(rows.sent.astype(np.int32))
        return fields, dof, sent_f, unknown, coefficient, rows

    fields, dof, sent_f, unknown, coefficient, rows = slab.build(what, place)
    schedule = slab.context.schedules.rows(
        len(rows.global_ids),
        rows.send,
        rows.receive,
        global_ids=rows.global_ids,
        dtype=np.float32 if dtype == ti.f32 else np.float64,
        check=slab.check,
        label=what,
    )
    # Binding uploads the row maps. A rank without room for them must not leave the others waiting
    # in the first exchange.
    slab.build("the row maps of compact_fd_neumann", lambda: schedule.bind_field(unknown))
    halo = _Halo(dof, sent_f, len(rows.sent), unknown, coefficient, schedule)
    operator = CompactFDNeumann(
        act.shape, spacing, periodic, *fields, report, **counts, slab=slab, halo=halo
    )
    operator.refresh_coefficient()
    return operator


@dataclass(frozen=True)
class _SlabEdges:
    """The active edges that touch the voxels of one slab."""

    active: np.ndarray
    across: tuple[np.ndarray, np.ndarray]  # (ny, nz) each: the edges to the slab below and above
    neighbours: tuple[int | None, int | None]  # their ranks; None at an end of the grid
    ndof: int
    n_edges: int  # an edge counts where its lower voxel is
    isolated: np.ndarray  # flat indices in the whole grid


def _slab_edges(act: np.ndarray, layers, periodic, slab: Any) -> _SlabEdges:
    """``layers`` holds the first and the last layer of every rank, packed."""
    _, ny, nz = slab.dims
    ranks = slab.size
    if ranks == 1:
        faces = (act[-1:], act[:1]) if periodic[0] else (np.zeros((1, ny, nz), dtype=bool),) * 2
        neighbours: tuple[int | None, int | None] = (None, None)
    else:
        below = (slab.rank - 1) % ranks if slab.rank > 0 or periodic[0] else None
        above = (slab.rank + 1) % ranks if slab.rank < ranks - 1 or periodic[0] else None
        neighbours = (below, above)
        faces = tuple(
            np.zeros((1, ny, nz), dtype=bool)
            if r is None
            else np.unpackbits(np.frombuffer(layers[r][1 - side], dtype=np.uint8), count=ny * nz)
            .astype(bool)
            .reshape(1, ny, nz)
            for side, r in enumerate(neighbours)
        )
    # Entry i is the edge from plane i - 1 to plane i, plane -1 and the last one being the faces.
    padded = np.concatenate((faces[0], act, faces[1]))
    x_edges = padded[:-1] & padded[1:]
    _, y_edges, z_edges = edge_masks(act, (False, periodic[1], periodic[2]))
    incident = x_edges[:-1].astype(np.int32) + x_edges[1:]
    for a, m in ((1, y_edges), (2, z_edges)):
        incident += m
        incident += np.roll(m, 1, axis=a)
    return _SlabEdges(
        active=act,
        across=(x_edges[0], x_edges[-1]),
        neighbours=neighbours,
        ndof=int(act.sum()),
        n_edges=int(x_edges[1:].sum() + y_edges.sum() + z_edges.sum()),
        isolated=np.flatnonzero((act & (incident == 0)).reshape(-1))
        + slab.geometry.x_range[0] * ny * nz,
    )


@dataclass(frozen=True)
class _ExchangedRows:
    """The rows of :class:`_Halo` and which of them each peer sends and receives."""

    sent: np.ndarray
    halo_dof: np.ndarray
    global_ids: np.ndarray
    send: dict[int, np.ndarray]
    receive: dict[int, np.ndarray]


def _exchanged_rows(edges: _SlabEdges, slab: Any) -> _ExchangedRows:
    # Of each peer: my dofs that it needs, and its voxels that I need, both in ascending order of
    # the flat index in the whole grid. A peer on both sides (two ranks) is asked once per voxel.
    act, ndof = edges.active, edges.ndof
    nx, ny, nz = slab.dims
    begin = slab.geometry.x_range[0]
    dof_of = np.full(act.shape, -1, dtype=np.int64)
    dof_of[act] = np.arange(ndof)
    sent_to: dict[int, np.ndarray] = {}
    needed_of: dict[int, np.ndarray] = {}
    plane_ids = np.arange(ny * nz, dtype=np.int64)
    halo_ids = np.full((2, ny * nz), -1, dtype=np.int64)
    for side, peer in enumerate(edges.neighbours):
        if peer is None:
            continue
        cells = edges.across[side].reshape(-1)
        plane = (begin - 1 if side == 0 else begin + act.shape[0]) % nx
        halo_ids[side, cells] = plane * ny * nz + plane_ids[cells]
        for lists, ids in (
            (sent_to, dof_of[-side].reshape(-1)[cells]),
            (needed_of, halo_ids[side, cells]),
        ):
            lists[peer] = np.union1d(lists.get(peer, np.empty(0, dtype=np.int64)), ids)
    sent = np.unique(np.concatenate([np.empty(0, dtype=np.int64), *sent_to.values()]))
    needed = np.unique(np.concatenate([np.empty(0, dtype=np.int64), *needed_of.values()]))
    own_flat = np.flatnonzero(act.reshape(-1)).astype(np.int64) + begin * ny * nz
    global_ids = np.zeros(max(len(sent) + len(needed), 1), dtype=np.int64)
    global_ids[: len(sent)] = own_flat[sent]
    global_ids[len(sent) : len(sent) + len(needed)] = needed
    halo_dof = np.full(halo_ids.shape, -1, dtype=np.int32)
    known = halo_ids >= 0
    halo_dof[known] = ndof + len(sent) + np.searchsorted(needed, halo_ids[known])
    return _ExchangedRows(
        sent=sent,
        halo_dof=halo_dof.reshape(2, ny, nz),
        global_ids=global_ids,
        send={p: np.searchsorted(sent, dofs) for p, dofs in sent_to.items() if len(dofs)},
        receive={
            p: len(sent) + np.searchsorted(needed, ids) for p, ids in needed_of.items() if len(ids)
        },
    )
