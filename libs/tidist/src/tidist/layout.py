"""Field layouts: which storage entries of one rank's field it owns, which are ghosts or padding,
and which global entity each one holds.

A layout describes one field on one rank: the entity a row stands for, the per-row component
shape, the dtype, the storage shape and the topology the field's ghosts follow. It is plain
NumPy bookkeeping, like the partitions it comes from (:meth:`SlabPartition.layout
<tidist.partition.SlabPartition.layout>`, :meth:`NodePartition.layout
<tidist.partition.NodePartition.layout>`): no Taichi, no transport, no allocation.

Two kinds exist:

- :class:`SlabLayout` (``kind="planes"``) describes a structured grid cut along one axis. Its
  owned part is a box: storage planes ``[halo, halo + n)`` along the cut axis, holding global
  planes ``[start, stop)``. Ghost planes sit on both sides and padding fills the storage up
  to the uniform slab length. Trailing axes past the grid's (for example one per phase) are
  never cut. Global IDs are computed from offsets and strides, only for the points asked for;
  no global ID array exists.
- :class:`NodeLayout` (``kind="rows"``) describes one mesh piece. Local row ``i`` holds
  global node ``node_ids[i]`` (int64). A node replicated on several pieces has exactly one
  owner, so the owned rows of all pieces cover every node once.

Limits
    The pack kernels and the solvers index a field and its staging buffers with int32. A
    layout is refused with :class:`LayoutLimitError` when one of these would exceed
    ``2**31 - 1``: the storage points of the field including halo and padding
    (``storage_points``), the local rows of a mesh piece (``local_rows``), the flat element
    count points times components (``flat_elements``), or the elements one pass sends or
    receives in total (``staging``, per pass and direction, without the debug sequence word;
    :meth:`FieldLayout.check_limits` with ``check=True`` counts the words as well). Global IDs
    are int64: a slab whose global points times components exceed ``2**63 - 1`` is refused
    (``global_ids``); node IDs are checked when the piece is built. The check runs when the
    layout is made, before any field, staging buffer or schedule exists. An operator that
    keeps a neighbour map of ``width`` entries per storage point checks it with
    :meth:`FieldLayout.check_stencil_map` (``stencil_map``).

Keys and signatures
    :attr:`FieldLayout.key` is structural and the same on every rank for the same field
    layout: a slab names its partition, a mesh piece its label and a digest of its node IDs,
    owners and exchange rows, so a piece rebuilt as a new object keeps its key.
    :meth:`FieldLayout.transfer_signature` lists the messages a schedule of the layout carries,
    to check that an existing schedule really moves this layout.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .partition import NodePartition, SlabPartition
from .schedule import SchedulePlan, _check_layout, _digest, plan_nodes, plan_slab

__all__ = [
    "INT32_MAX",
    "INT64_MAX",
    "NODE_ENTITIES",
    "SLAB_ENTITIES",
    "SLAB_TOPOLOGIES",
    "FieldLayout",
    "LayoutLimitError",
    "NodeLayout",
    "SlabLayout",
    "plan_signature",
]

INT32_MAX = int(np.iinfo(np.int32).max)
"""The largest index or length the int32 kernels accept."""

INT64_MAX = int(np.iinfo(np.int64).max)
"""The largest global ID."""

SLAB_ENTITIES = ("point",)
"""What a storage point of a slab layout stands for: a grid point."""

NODE_ENTITIES = ("node",)
"""What a row of a node layout stands for: a mesh node."""

SLAB_TOPOLOGIES = ("bounded", "periodic")
"""Topologies of the cut axis of a slab layout; ``None`` at :meth:`SlabPartition.layout`
takes the partition's own."""

PASSES = ("refresh", "assemble")
DIRECTIONS = ("send", "receive")


class LayoutLimitError(ValueError):
    """A layout would exceed an int32 index or buffer limit.

    Attributes:
        limit: which limit: ``storage_points``, ``local_rows``, ``flat_elements``,
            ``staging``, ``global_ids`` or ``stencil_map``.
        value: the count that exceeded it.
    """

    def __init__(self, limit: str, value: int, detail: str, bound: int = INT32_MAX) -> None:
        self.limit = limit
        self.value = int(value)
        kind = {INT32_MAX: "int32 ", INT64_MAX: "int64 "}.get(bound, "")
        super().__init__(f"{detail}: {value} exceeds the {kind}limit {bound} ({limit})")


@dataclass(frozen=True, eq=False)
class FieldLayout:
    """What every layout exposes; see :class:`SlabLayout` and :class:`NodeLayout`.

    Attributes:
        entity: what a row or point stands for.
        components: per-row component shape, ``()``, ``(n,)`` or ``(n, m)``.
        dtype: the element dtype, one of :data:`tidist.schedule.FIELD_DTYPES`.
        topology: the topology the field's ghosts follow.
    """

    entity: str
    components: tuple[int, ...]
    dtype: np.dtype
    topology: str

    kind = ""

    @property
    def field_shape(self) -> tuple[int, ...]:
        """The storage shape of the field, without the component axes."""
        raise NotImplementedError

    @property
    def row_size(self) -> int:
        """Elements per storage point or row: the product of the components."""
        return math.prod(self.components)

    @property
    def num_points(self) -> int:
        """Storage points (slabs) or rows (nodes) of the field, ghosts and padding included."""
        return math.prod(self.field_shape)

    @property
    def num_elements(self) -> int:
        """Flat elements of the field: points times components."""
        return self.num_points * self.row_size

    @property
    def key(self) -> tuple[Any, ...]:
        """A hashable description that is the same on every rank for the same field layout.

        Schedules are pooled by it. It names the partition, the storage and trailing
        axes, the topology, the entity, the dtype and the component shape, not the rank.
        """
        raise NotImplementedError

    def global_ids(self, rows: Any) -> np.ndarray:
        """int64 global IDs of the given storage points or rows; ``-1`` where none."""
        raise NotImplementedError

    def staging_elements(self, *, check: bool = False) -> dict[tuple[str, str], int]:
        """Elements every pass sends and receives on this rank, keyed ``(pass, direction)``.

        With ``check=True`` each message also carries its sequence word.
        """
        raise NotImplementedError

    def plan(
        self,
        schedule_id: int,
        *,
        rank: int,
        size: int,
        rank_of_label: Mapping[int, int] | None = None,
        check: bool = False,
    ) -> SchedulePlan:
        """This rank's :class:`~tidist.schedule.SchedulePlan` of a schedule moving this layout.

        Node layouts need ``rank_of_label``; slab layouts refuse a ``rank`` other than their
        own.
        """
        raise NotImplementedError

    def transfer_signature(
        self, *, check: bool = False, rank_of_label: Mapping[int, int] | None = None
    ) -> dict[str, Any]:
        """The messages a schedule of this layout carries on this rank, independent of the
        schedule's number: per message the peer rank, the count, the payload length, the
        global IDs in wire order and, for node layouts, the local rows they come from or go
        to.

        Node layouts address peers by label and need ``rank_of_label`` to name the peer
        ranks. Compare the result with :func:`plan_signature` of an existing schedule's plan.
        """
        raise NotImplementedError

    def check_stencil_map(self, width: int) -> None:
        """Refuse a neighbour map of ``width`` int32 entries per storage point that would
        leave the int32 range.

        Raises:
            LayoutLimitError: ``num_points * width`` exceeds ``2**31 - 1`` (``stencil_map``).
        """
        width = _positive_int(width, "stencil width")
        total = self.num_points * width
        if total > INT32_MAX:
            raise LayoutLimitError(
                "stencil_map", total, f"{self.num_points} points times stencil width {width}"
            )

    def check_limits(self, *, check: bool = False) -> None:
        """Refuse the layout if an index or buffer would leave the int32 range.

        Raises:
            LayoutLimitError: see "Limits" in the module docstring.
        """
        self._check_local_limits()
        if self.num_elements > INT32_MAX:
            raise LayoutLimitError(
                "flat_elements",
                self.num_elements,
                f"{self.num_points} points of components {self.components}",
            )
        for (name, direction), count in self.staging_elements(check=check).items():
            if count > INT32_MAX:
                raise LayoutLimitError("staging", count, f"the {name} pass would {direction}")

    def _check_local_limits(self) -> None:
        raise NotImplementedError

    def _validate(self) -> None:
        dtype, components, _ = _check_layout(self.dtype, self.components)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "components", components)


@dataclass(frozen=True, eq=False)
class SlabLayout(FieldLayout):
    """One rank's slab of a structured grid; build it with :meth:`SlabPartition.layout`.

    Attributes:
        partition: the partition the schedules of this field are planned on: the grid's
            partition with the trailing axes appended and the field's topology applied.
        rank: the rank whose slab this is.
        trailing: the trailing axes, never cut, also counted in :attr:`partition`'s shape.
    """

    partition: SlabPartition = field(default=None)  # type: ignore[assignment]
    rank: int = 0
    trailing: tuple[int, ...] = ()

    kind = "planes"

    def __post_init__(self) -> None:
        self._validate()
        if self.entity not in SLAB_ENTITIES:
            raise ValueError(f"a slab layout holds {SLAB_ENTITIES}, not {self.entity!r}")
        if self.topology not in SLAB_TOPOLOGIES:
            raise ValueError(
                f"slab topology must be one of {SLAB_TOPOLOGIES}, got {self.topology!r}"
            )
        if not 0 <= self.rank < self.partition.size:
            raise ValueError(f"rank {self.rank} is outside [0, {self.partition.size})")
        self.check_limits()

    # -- description ------------------------------------------------------------------------

    @property
    def axis(self) -> int:
        """The cut axis."""
        return self.partition.axis

    @property
    def halo(self) -> int:
        return self.partition.halo

    @property
    def field_shape(self) -> tuple[int, ...]:
        return self.partition.storage_shape

    @property
    def global_shape(self) -> tuple[int, ...]:
        """The global grid shape, trailing axes included."""
        return self.partition.shape

    @property
    def owned_range(self) -> tuple[int, int]:
        """Global planes ``[start, stop)`` this rank owns along the cut axis."""
        return self.partition.owned_range(self.rank)

    @property
    def owned_storage(self) -> tuple[int, int]:
        """Storage planes ``[halo, halo + n)`` holding the owned planes."""
        start, stop = self.owned_range
        return self.halo, self.halo + stop - start

    @property
    def ghost_extents(self) -> tuple[int, int]:
        """Ghost planes on the lower and upper side, filled by a refresh or the boundary."""
        return self.halo, self.halo

    @property
    def padding(self) -> int:
        """Unused storage planes past the upper ghosts; no exchange writes them."""
        start, stop = self.owned_range
        return self.partition.storage_extent - (stop - start) - 2 * self.halo

    @property
    def owned_mask(self) -> np.ndarray:
        """Boolean mask over the storage planes of the cut axis: True on the owned planes."""
        lo, hi = self.owned_storage
        mask = np.zeros(self.partition.storage_extent, dtype=bool)
        mask[lo:hi] = True
        return mask

    @property
    def key(self) -> tuple[Any, ...]:
        p = self.partition
        return (
            self.kind,
            p.shape,
            p.size,
            p.axis,
            p.halo,
            self.topology,
            self.entity,
            self.dtype.str,
            self.components,
        )

    def owned_points(self) -> np.ndarray:
        """Flat storage indices (C order over :attr:`field_shape`) of the owned points."""
        lo, hi = self.owned_storage
        index = np.arange(self.num_points, dtype=np.int64).reshape(self.field_shape)
        return np.take(index, np.arange(lo, hi), axis=self.axis).reshape(-1)

    def global_ids(self, rows: Any) -> np.ndarray:
        """Global flat indices (C order over :attr:`global_shape`) of flat storage indices.

        A ghost plane maps to the plane it mirrors, wrapped on a periodic axis; a ghost plane
        beyond a bounded domain edge and a padding plane map to ``-1``.

        Raises:
            ValueError: an index is outside the storage.
        """
        flat = _index_vector(rows, self.num_points, "storage indices")
        shape, axis, p = self.field_shape, self.axis, self.partition
        strides = _strides(shape)
        global_strides = _strides(self.global_shape)
        start, stop = self.owned_range
        span = stop - start + 2 * p.halo
        out = np.zeros(flat.shape, dtype=np.int64)
        valid = np.ones(flat.shape, dtype=bool)
        for dim, (extent, stride) in enumerate(zip(shape, strides, strict=True)):
            coord = (flat // stride) % extent
            if dim == axis:
                valid &= coord < span
                coord = coord - p.halo + start
                if self.topology == "periodic":
                    coord %= p.extent
                else:
                    valid &= (coord >= 0) & (coord < p.extent)
            out += coord * global_strides[dim]
        out[~valid] = -1
        return out

    def staging_elements(self, *, check: bool = False) -> dict[tuple[str, str], int]:
        p = self.partition
        neighbours = sum(peer is not None for peer in p.neighbors(self.rank)) if p.halo else 0
        plane = math.prod(self.field_shape) // self.field_shape[self.axis]
        per_message = p.halo * plane * self.row_size + (1 if check else 0)
        total = neighbours * per_message
        return {("refresh", "send"): total, ("refresh", "receive"): total}

    def plan(
        self,
        schedule_id: int,
        *,
        rank: int,
        size: int,
        rank_of_label: Mapping[int, int] | None = None,
        check: bool = False,
    ) -> SchedulePlan:
        del rank_of_label
        if rank != self.rank or size != self.partition.size:
            raise ValueError(
                f"layout of rank {self.rank} of {self.partition.size} used on rank {rank} of {size}"
            )
        return plan_slab(
            self.partition,
            rank,
            schedule_id,
            components=self.components,
            dtype=self.dtype,
            check=check,
        )

    def _check_local_limits(self) -> None:
        if self.num_points > INT32_MAX:
            raise LayoutLimitError(
                "storage_points", self.num_points, f"slab storage {self.field_shape}"
            )
        total = math.prod(self.global_shape) * self.row_size
        if total > INT64_MAX:
            raise LayoutLimitError(
                "global_ids", total, f"global grid {self.global_shape}", bound=INT64_MAX
            )

    def transfer_signature(
        self, *, check: bool = False, rank_of_label: Mapping[int, int] | None = None
    ) -> dict[str, Any]:
        plan = plan_slab(
            self.partition,
            self.rank,
            0,
            components=self.components,
            dtype=self.dtype,
            check=check,
        )
        return plan_signature(plan)


@dataclass(frozen=True, eq=False)
class NodeLayout(FieldLayout):
    """One mesh piece; build it with :meth:`NodePartition.layout`.

    The piece is keyed by its logical label, not by a rank; a schedule maps labels to ranks
    when it is built.

    Attributes:
        piece: the :class:`~tidist.partition.NodePartition` piece.
    """

    piece: NodePartition = field(default=None)  # type: ignore[assignment]

    kind = "rows"

    def __post_init__(self) -> None:
        self._validate()
        if self.entity not in NODE_ENTITIES:
            raise ValueError(f"a node layout holds {NODE_ENTITIES}, not {self.entity!r}")
        if self.topology != "mesh":
            raise ValueError(f"a node layout has the mesh topology only, got {self.topology!r}")
        self.check_limits()

    @property
    def label(self) -> int:
        return self.piece.label

    @property
    def field_shape(self) -> tuple[int, ...]:
        return (self.piece.num_nodes,)

    @property
    def owned_mask(self) -> np.ndarray:
        """Boolean mask over the rows: True where this piece is the node's one owner."""
        return self.piece.owned_mask

    @property
    def owned_rows(self) -> np.ndarray:
        return np.flatnonzero(self.piece.owned_mask)

    @property
    def ghost_rows(self) -> np.ndarray:
        return np.flatnonzero(~self.piece.owned_mask)

    @property
    def key(self) -> tuple[Any, ...]:
        return (
            self.kind,
            self.piece.label,
            self.structure_digest(),
            self.topology,
            self.entity,
            self.dtype.str,
            self.components,
        )

    def structure_digest(self) -> str:
        """A hash of the piece's label, node IDs, owners and exchange rows.

        Every section is length-prefixed, so two different pieces cannot produce the same
        bytes. It is computed on every call: the piece's arrays stay writable, and a cached
        value would go stale if they changed.
        """
        piece = self.piece
        h = hashlib.blake2b(digest_size=16)

        def section(tag: str, values: Any) -> None:
            array = np.ascontiguousarray(values, dtype="<i8")
            h.update(f"{tag}[{array.size}]".encode())
            h.update(array.tobytes())

        section("label", [int(piece.label)])
        section("ids", piece.node_ids)
        section("owners", piece.node_owners)
        for tag, lists in (
            ("owned", piece.owned_rows_by_peer),
            ("ghost", piece.ghost_rows_by_owner),
        ):
            h.update(f"{tag}-lists[{len(lists)}]".encode())
            for peer, rows in sorted(lists.items()):
                section(f"{tag}-peer", [int(peer)])
                section(f"{tag}-rows", rows)
        return h.hexdigest()

    def transfer_signature(
        self, *, check: bool = False, rank_of_label: Mapping[int, int] | None = None
    ) -> dict[str, Any]:
        """See :meth:`FieldLayout.transfer_signature`.

        Raises:
            ValueError: ``rank_of_label`` is missing, or does not map this piece's peers to
                distinct ranks.
        """
        if rank_of_label is None:
            raise ValueError("a node layout needs the label-to-rank map to name its peers")
        piece, width = self.piece, self.row_size
        owned_by_rank, ghosts_by_rank = piece.rows_by_rank(rank_of_label)

        def transfers(lists: Mapping[int, np.ndarray]) -> list[tuple[Any, ...]]:
            return sorted(
                (
                    int(peer),
                    len(rows),
                    len(rows) * width,
                    _digest(piece.node_ids[rows]),
                    _digest(np.asarray(rows, dtype=np.int64)),
                )
                for peer, rows in lists.items()
            )

        owned = transfers(owned_by_rank)
        ghosts = transfers(ghosts_by_rank)
        return {
            "kind": self.kind,
            "dtype": self.dtype.str,
            "components": self.components,
            "field_shape": self.field_shape,
            "axis": 0,
            "check": bool(check),
            "extra": 1 if check else 0,
            "passes": {"refresh": (owned, ghosts), "assemble": (ghosts, owned)},
        }

    def owned_points(self) -> np.ndarray:
        """The owned rows (same as :attr:`owned_rows`)."""
        return self.owned_rows

    def global_ids(self, rows: Any) -> np.ndarray:
        """The global node IDs of local rows, int64.

        Raises:
            ValueError: a row is outside the piece.
        """
        index = _index_vector(rows, self.piece.num_nodes, "rows")
        return self.piece.node_ids[index]

    def staging_elements(self, *, check: bool = False) -> dict[tuple[str, str], int]:
        extra = 1 if check else 0
        width = self.row_size

        def total(lists: Mapping[int, np.ndarray]) -> int:
            return sum(len(rows) * width + extra for rows in lists.values())

        owned = total(self.piece.owned_rows_by_peer)
        ghosts = total(self.piece.ghost_rows_by_owner)
        return {
            ("refresh", "send"): owned,
            ("refresh", "receive"): ghosts,
            ("assemble", "send"): ghosts,
            ("assemble", "receive"): owned,
        }

    def plan(
        self,
        schedule_id: int,
        *,
        rank: int,
        size: int,
        rank_of_label: Mapping[int, int] | None = None,
        check: bool = False,
    ) -> SchedulePlan:
        if rank_of_label is None:
            raise ValueError("a node layout needs the label-to-rank map to plan a schedule")
        return plan_nodes(
            self.piece,
            rank,
            size,
            schedule_id,
            rank_of_label,
            components=self.components,
            dtype=self.dtype,
            check=check,
        )

    def _check_local_limits(self) -> None:
        if self.piece.num_nodes > INT32_MAX:
            raise LayoutLimitError("local_rows", self.piece.num_nodes, "local rows of the piece")


def slab_layout(
    partition: SlabPartition,
    entity: str,
    components: Sequence[int],
    dtype: Any,
    *,
    topology: str | None,
    rank: int,
    trailing: Sequence[int] = (),
) -> SlabLayout:
    """The implementation of :meth:`SlabPartition.layout`."""
    trailing = tuple(_positive_int(n, "trailing axis") for n in trailing)
    rank = _nonnegative_int(rank, "rank")
    if topology is None:
        topology = "periodic" if partition.periodic else "bounded"
    if topology not in SLAB_TOPOLOGIES:
        raise ValueError(f"slab topology must be one of {SLAB_TOPOLOGIES}, got {topology!r}")
    effective = SlabPartition(
        (*partition.shape, *trailing),
        partition.size,
        axis=partition.axis,
        halo=partition.halo,
        periodic=topology == "periodic",
    )
    return SlabLayout(
        entity=entity,
        components=tuple(components),
        dtype=dtype,
        topology=topology,
        partition=effective,
        rank=rank,
        trailing=trailing,
    )


def node_layout(
    piece: NodePartition,
    entity: str,
    components: Sequence[int],
    dtype: Any,
    *,
    topology: str | None,
) -> NodeLayout:
    """The implementation of :meth:`NodePartition.layout`."""
    return NodeLayout(
        entity=entity,
        components=tuple(components),
        dtype=dtype,
        topology="mesh" if topology is None else topology,
        piece=piece,
    )


def plan_signature(plan: SchedulePlan) -> dict[str, Any]:
    """What :meth:`FieldLayout.transfer_signature` gives for the layout ``plan`` was made for.

    Every message names its peer rank, count, payload length and the hash of its global IDs
    in wire order; slab messages add their channel, row messages the hash of their local
    rows, so a schedule that sends the same node IDs from other rows, or to other ranks, does
    not match.
    """
    extra = 1 if plan.check else 0

    def transfers(items: Sequence[Any]) -> list[tuple[Any, ...]]:
        if plan.kind == "planes":
            return sorted((t.peer, t.channel, t.count, t.elements, t.digest) for t in items)
        return sorted(
            (t.peer, t.count, t.elements, t.digest, _digest(np.asarray(t.rows, dtype=np.int64)))
            for t in items
        )

    return {
        "kind": plan.kind,
        "dtype": plan.dtype.str,
        "components": plan.components,
        "field_shape": plan.field_shape,
        "axis": plan.axis,
        "check": plan.check,
        "extra": extra,
        "passes": {
            name: (transfers(p.sends), transfers(p.recvs)) for name, p in plan.passes.items()
        },
    }


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return int(value)


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return int(value)


def _strides(shape: Sequence[int]) -> list[int]:
    """C-order strides of ``shape``, in elements."""
    strides, step = [], 1
    for extent in reversed(shape):
        strides.append(step)
        step *= extent
    return strides[::-1]


def _index_vector(values: Any, count: int, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not (array.size == 0 or np.issubdtype(array.dtype, np.integer)):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    array = array.astype(np.int64, copy=False)
    if array.size and (array.min() < 0 or array.max() >= count):
        raise ValueError(f"{name} fall outside [0, {count})")
    return array
