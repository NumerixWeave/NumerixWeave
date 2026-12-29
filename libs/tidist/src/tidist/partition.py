"""Host-side partitions: contiguous slabs of a structured grid and node pieces of a mesh.

Both classes are plain NumPy bookkeeping. They hold no Taichi fields and talk to no transport,
so every rank can build them before anything is initialised, and tests can build every rank's
view in one process.

Both give the :mod:`tidist.layout` of a field through ``layout(...)``.

Conventions shared by both:

- A *rank* is a position in the communicator, ``0 <= rank < size``.
- Rows exchanged between two ranks are listed in ascending global ID on both sides, so the
  n-th row one side sends is the n-th row the other side receives. No index map travels with
  the data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .layout import NodeLayout, SlabLayout

__all__ = ["LOWER", "UPPER", "NodePartition", "SlabPartition", "rank_of_labels"]

LOWER = -1
"""Side of a slab facing lower global indices along the cut axis."""
UPPER = 1
"""Side of a slab facing higher global indices along the cut axis."""


@dataclass(frozen=True)
class SlabPartition:
    """Contiguous slabs of a structured grid, cut along one axis into ``size`` pieces.

    Rank ``r`` owns the global planes ``[start, stop)`` along ``axis`` with
    ``start = r*(N//R) + min(r, N%R)``: the first ``N % R`` ranks hold one extra plane.

    Every rank stores its slab in the same padded length, ``ceil(N/R) + 2*halo``, laid out as
    ``halo`` lower ghost planes, the owned planes, ``halo`` upper ghost planes, then unused
    padding on the ranks that own fewer than ``ceil(N/R)`` planes. Taichi compiles a kernel per
    field shape, so a uniform storage shape lets every rank compile the same kernel set; the
    owned bounds go to the kernels as runtime arguments instead.

    Storage plane ``s`` of rank ``r`` holds global plane ``s - halo + start`` for the owned
    planes. Ghost planes hold the neighbour's planes, wrapped modulo ``N`` when ``periodic``.

    Parameters
    ----------
    shape:
        Global grid shape; every extent must be positive.
    size:
        Number of ranks R.
    axis:
        The cut axis; negative values count from the end.
    halo:
        Ghost planes per side, h. It may not exceed the smallest owned extent ``N // R``, so
        each ghost region comes from a single neighbour.
    periodic:
        Whether the cut axis wraps. At R = 1 a periodic axis wraps locally (the rank is its own
        neighbour); at R = 2 both neighbours of a rank are the same peer.

    Raises
    ------
    ValueError
        On a non-positive extent or rank count, an axis out of range, a negative halo, a halo
        wider than ``N // R``, or ``N < R``, which would leave a rank with no planes.
    """

    shape: tuple[int, ...]
    size: int
    axis: int = 0
    halo: int = 1
    periodic: bool = False

    def __post_init__(self) -> None:
        shape = tuple(int(n) for n in self.shape)
        if not shape or any(n <= 0 for n in shape):
            raise ValueError(f"shape must have positive extents, got {self.shape!r}")
        if not -len(shape) <= self.axis < len(shape):
            raise ValueError(f"axis {self.axis} is out of range for a {len(shape)}-D shape")
        size, halo = int(self.size), int(self.halo)
        if size < 1:
            raise ValueError(f"size must be at least 1, got {self.size}")
        if halo < 0:
            raise ValueError(f"halo must be non-negative, got {self.halo}")
        axis = self.axis % len(shape)
        extent = shape[axis]
        if extent < size:
            raise ValueError(
                f"cannot cut {extent} planes into {size} slabs: some ranks would own none"
            )
        if halo > extent // size:
            raise ValueError(
                f"halo {halo} is wider than the smallest slab ({extent // size} planes); "
                "a ghost region must come from a single neighbour"
            )
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "halo", halo)
        object.__setattr__(self, "periodic", bool(self.periodic))

    @property
    def extent(self) -> int:
        """Global number of planes N along the cut axis."""
        return self.shape[self.axis]

    @property
    def storage_extent(self) -> int:
        """Padded storage length along the cut axis, ``ceil(N/R) + 2h``, the same on every rank."""
        return -(-self.extent // self.size) + 2 * self.halo

    @property
    def storage_shape(self) -> tuple[int, ...]:
        """The global shape with the cut axis replaced by :attr:`storage_extent`."""
        shape = list(self.shape)
        shape[self.axis] = self.storage_extent
        return tuple(shape)

    def owned_range(self, rank: int) -> tuple[int, int]:
        """Global planes ``[start, stop)`` owned by ``rank``."""
        rank = self._check_rank(rank)
        base, extra = divmod(self.extent, self.size)
        start = rank * base + min(rank, extra)
        return start, start + base + (rank < extra)

    def owned_extent(self, rank: int) -> int:
        """Number of planes owned by ``rank``."""
        start, stop = self.owned_range(rank)
        return stop - start

    def owner(self, plane: int) -> int:
        """The rank owning global plane ``plane`` (``0 <= plane < N``)."""
        if not 0 <= plane < self.extent:
            raise ValueError(f"plane {plane} is outside [0, {self.extent})")
        base, extra = divmod(self.extent, self.size)
        split = extra * (base + 1)
        if plane < split:
            return plane // (base + 1)
        return extra + (plane - split) // base

    def neighbors(self, rank: int) -> tuple[int | None, int | None]:
        """The ``(lower, upper)`` neighbour ranks of ``rank``.

        ``None`` marks a domain edge on a non-periodic axis. On a periodic axis the first and
        last ranks are each other's neighbours; at R = 1 the rank is its own neighbour on both
        sides (local wrap), and at R = 2 the same peer appears on both sides, so callers must
        key messages by side, not by peer alone.
        """
        rank = self._check_rank(rank)
        lower, upper = rank - 1, rank + 1
        if self.periodic:
            return lower % self.size, upper % self.size
        return (lower if lower >= 0 else None), (upper if upper < self.size else None)

    def neighbor(self, rank: int, side: int) -> int | None:
        """The neighbour of ``rank`` on ``side`` (:data:`LOWER` or :data:`UPPER`)."""
        lower, upper = self.neighbors(rank)
        return lower if self._check_side(side) == LOWER else upper

    def halo_ranges(self, rank: int, side: int) -> tuple[tuple[int, int], tuple[int, int]]:
        """Storage plane ranges ``(send, recv)`` of ``rank`` on ``side``.

        ``send`` holds the owned planes the neighbour on that side needs as ghosts; ``recv`` is
        the ghost region that neighbour fills. Both are ``[begin, end)`` storage indices of
        length ``halo``. The ranges exist on every side; on a non-periodic domain edge there is
        no neighbour and the ghost region is the boundary condition's to fill.
        """
        h = self.halo
        n = self.owned_extent(rank)
        if self._check_side(side) == LOWER:
            return (h, 2 * h), (0, h)
        return (n, n + h), (n + h, n + 2 * h)

    def layout(
        self,
        entity: str,
        components: Sequence[int],
        dtype: Any,
        *,
        topology: str | None = None,
        rank: int,
        trailing: Sequence[int] = (),
    ) -> SlabLayout:
        """The :class:`~tidist.layout.SlabLayout` of one field on ``rank``'s slab.

        Args:
            entity: what a storage point holds; ``"point"``.
            components: per-point component shape, ``()``, ``(n,)`` or ``(n, m)``.
            dtype: element dtype, one of :data:`tidist.schedule.FIELD_DTYPES`.
            topology: ``"periodic"`` or ``"bounded"`` along the cut axis for this field;
                ``None`` takes this partition's :attr:`periodic`.
            rank: the rank whose slab it is. A partition describes every rank, so the rank
                is named here; a mesh piece already is one rank's.
            trailing: extents of axes appended after the grid's, never cut (for example one
                per phase).

        Raises:
            ValueError: an unknown entity or topology, a bad component shape or dtype, a rank
                out of range, or a non-positive trailing extent.
            tidist.layout.LayoutLimitError: an index or buffer would leave the int32 range.
        """
        from .layout import slab_layout

        return slab_layout(
            self, entity, components, dtype, topology=topology, rank=rank, trailing=trailing
        )

    def _check_rank(self, rank: int) -> int:
        if not 0 <= rank < self.size:
            raise ValueError(f"rank {rank} is outside [0, {self.size})")
        return int(rank)

    @staticmethod
    def _check_side(side: int) -> int:
        if side not in (LOWER, UPPER):
            raise ValueError(f"side must be LOWER (-1) or UPPER (+1), got {side!r}")
        return side


def rank_of_labels(labels: Sequence[int]) -> dict[int, int]:
    """Map logical partition labels to ranks, given each rank's label in rank order.

    ``labels[r]`` is the label rank ``r`` holds, typically gathered from every rank. Labels are
    names, not positions: label 17 on rank 0 and label 3 on rank 1 is valid, and the label
    order decides node ownership independently of the rank order.

    Raises
    ------
    ValueError
        If two ranks hold the same label.
    """
    ranks = {int(label): rank for rank, label in enumerate(labels)}
    if len(ranks) != len(labels):
        raise ValueError(f"each rank must hold a distinct partition label, got {list(labels)}")
    return ranks


@dataclass(frozen=True, eq=False)
class NodePartition:
    """One piece of a node-based mesh partition, keyed by logical labels.

    Local row ``i`` is global node ``node_ids[i]``; ``node_ids`` is strictly increasing, so local
    rows follow global order. A node is owned by exactly one piece and ghosted by every other
    piece that touches it.

    Attributes
    ----------
    label:
        The logical label of this piece. Peers below are keyed by label, not by rank; use
        :meth:`rows_by_rank` with :func:`rank_of_labels` to address ranks.
    node_ids:
        Global node IDs of the local nodes, strictly increasing, int64.
    node_owners:
        Owner label of every local node, int64.
    owned_rows_by_peer:
        For each peer label, the local rows of owned nodes that peer ghosts, in ascending
        global ID. These are the rows sent on a ghost refresh and summed into on an assembly.
    ghost_rows_by_owner:
        For each owner label, the local rows of ghost nodes that owner holds, in ascending
        global ID. These are overwritten on a refresh and sent on an assembly.
    element_ids:
        Global IDs of this piece's elements in input order, or ``None`` when the piece was not
        built from elements.
    connectivity:
        Element connectivity in local rows, or ``None``.

    Raises
    ------
    ValueError
        When the arrays are inconsistent: unsorted or repeated node IDs, owner or row arrays
        of the wrong length, rows out of range, unsorted rows, owned rows that are not owned
        here, or ghost rows whose owner differs from their key.
    """

    label: int
    node_ids: np.ndarray
    node_owners: np.ndarray
    owned_rows_by_peer: dict[int, np.ndarray] = field(default_factory=dict)
    ghost_rows_by_owner: dict[int, np.ndarray] = field(default_factory=dict)
    element_ids: np.ndarray | None = None
    connectivity: np.ndarray | None = None

    def __post_init__(self) -> None:
        label = int(self.label)
        node_ids = _int64_vector(self.node_ids, "node_ids")
        owners = _int64_vector(self.node_owners, "node_owners")
        if node_ids.size and np.any(np.diff(node_ids) <= 0):
            raise ValueError("node_ids must be strictly increasing")
        if owners.shape != node_ids.shape:
            raise ValueError("node_owners must hold one owner label per local node")
        count = len(node_ids)
        owned = {
            int(peer): _row_vector(rows, count, f"owned rows for peer {peer}")
            for peer, rows in self.owned_rows_by_peer.items()
        }
        ghosts = {
            int(peer): _row_vector(rows, count, f"ghost rows of owner {peer}")
            for peer, rows in self.ghost_rows_by_owner.items()
        }
        if label in owned or label in ghosts:
            raise ValueError(f"piece {label} lists itself as a peer")
        for peer, rows in owned.items():
            if np.any(owners[rows] != label):
                raise ValueError(
                    f"rows sent to peer {peer} include nodes piece {label} does not own"
                )
        for peer, rows in ghosts.items():
            if np.any(owners[rows] != peer):
                raise ValueError(f"ghost rows keyed by owner {peer} include nodes it does not own")
        foreign = np.flatnonzero(owners != label)
        listed = np.concatenate([np.empty(0, np.int64), *ghosts.values()])
        if not np.array_equal(np.sort(listed), foreign):
            raise ValueError("every node owned elsewhere must appear in exactly one ghost list")
        if self.connectivity is not None:
            conn = np.asarray(self.connectivity)
            if conn.size and (conn.min() < 0 or conn.max() >= count):
                raise ValueError("local connectivity refers to rows outside the piece")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "node_ids", node_ids)
        object.__setattr__(self, "node_owners", owners)
        object.__setattr__(self, "owned_rows_by_peer", dict(sorted(owned.items())))
        object.__setattr__(self, "ghost_rows_by_owner", dict(sorted(ghosts.items())))

    @property
    def num_nodes(self) -> int:
        """Number of local nodes, owned and ghost."""
        return len(self.node_ids)

    @property
    def owned_mask(self) -> np.ndarray:
        """Boolean mask of the local nodes this piece owns."""
        return self.node_owners == self.label

    @property
    def peers(self) -> tuple[int, ...]:
        """Labels of every piece this one exchanges with, ascending."""
        return tuple(sorted(self.owned_rows_by_peer.keys() | self.ghost_rows_by_owner.keys()))

    def layout(
        self,
        entity: str,
        components: Sequence[int],
        dtype: Any,
        *,
        topology: str | None = None,
    ) -> NodeLayout:
        """The :class:`~tidist.layout.NodeLayout` of one nodal field on this piece.

        Args:
            entity: what a row holds; ``"node"``.
            components: per-row component shape, ``()``, ``(n,)`` or ``(n, m)``.
            dtype: element dtype, one of :data:`tidist.schedule.FIELD_DTYPES`.
            topology: ``None`` or ``"mesh"``; a node piece has the one topology of its mesh.

        Raises:
            ValueError: an unknown entity or topology, or a bad component shape or dtype.
            tidist.layout.LayoutLimitError: an index or buffer would leave the int32 range.
        """
        from .layout import node_layout

        return node_layout(self, entity, components, dtype, topology=topology)

    def rows_by_rank(
        self, rank_of_label: Mapping[int, int]
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Re-key the exchange rows from peer labels to ranks.

        Returns ``(owned_rows_by_rank, ghost_rows_by_rank)``, each sorted by rank. The rows are
        the same arrays; only the keys change.

        Raises
        ------
        ValueError
            If a peer label has no rank, or two peers map to one rank.
        """
        missing = [peer for peer in self.peers if peer not in rank_of_label]
        if missing:
            raise ValueError(f"piece {self.label} has peers {missing} with no rank")
        ranks = [rank_of_label[peer] for peer in self.peers]
        if len(set(ranks)) != len(ranks):
            raise ValueError(f"peers {list(self.peers)} of piece {self.label} share a rank")
        owned = {rank_of_label[peer]: rows for peer, rows in self.owned_rows_by_peer.items()}
        ghosts = {rank_of_label[peer]: rows for peer, rows in self.ghost_rows_by_owner.items()}
        return dict(sorted(owned.items())), dict(sorted(ghosts.items()))

    @classmethod
    def from_element_labels(
        cls,
        connectivity: np.ndarray,
        labels: np.ndarray,
        *,
        num_nodes: int | None = None,
    ) -> dict[int, NodePartition]:
        """Build one piece per distinct element label.

        Each node is owned by the lowest label among the elements touching it. Nodes no element
        touches belong to no piece. Labels are logical names: they need not be contiguous, and
        their order need not match the rank order (see :func:`rank_of_labels`).

        Parameters
        ----------
        connectivity:
            ``(elements, nodes_per_element)`` integer array of global node IDs, any element
            type; at least one element.
        labels:
            One non-negative integer label per element, in element order.
        num_nodes:
            Global node count, when known; node IDs are then checked against it.

        Returns
        -------
        dict
            Pieces keyed by label, in ascending label order. Each piece lists its elements in
            input order and its nodes in ascending global ID.
        """
        conn = np.asarray(connectivity)
        if (
            conn.ndim != 2
            or conn.shape[0] == 0
            or conn.shape[1] == 0
            or not np.issubdtype(conn.dtype, np.integer)
        ):
            raise ValueError("connectivity must be a non-empty (elements, nodes) integer array")
        _check_int64_range(conn.reshape(-1), "connectivity node IDs")
        conn = conn.astype(np.int64, copy=False)
        if conn.min() < 0:
            raise ValueError("connectivity contains negative node IDs")
        if num_nodes is not None and conn.max() >= num_nodes:
            raise ValueError(f"connectivity refers to node IDs at or above num_nodes={num_nodes}")
        labels = np.asarray(labels)
        if labels.shape != (len(conn),) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("expected one integer label per element")
        if labels.min() < 0:
            raise ValueError("element labels must be non-negative")
        labels = labels.astype(np.int64, copy=False)

        owner = np.full(int(conn.max()) + 1, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(owner, conn, labels[:, None])

        order = np.argsort(labels, kind="stable")
        piece_labels, starts = np.unique(labels[order], return_index=True)
        groups = np.split(order, starts[1:])

        parts: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        ghosts_by_piece: dict[int, dict[int, np.ndarray]] = {}
        for label, element_ids in zip(piece_labels.tolist(), groups, strict=True):
            node_ids, local = np.unique(conn[element_ids], return_inverse=True)
            node_owners = owner[node_ids]
            parts[label] = (element_ids, node_ids, node_owners, local.reshape(-1, conn.shape[1]))
            ghosts_by_piece[label] = {
                peer: np.flatnonzero(node_owners == peer)
                for peer in np.unique(node_owners).tolist()
                if peer != label
            }

        owned_by_piece: dict[int, dict[int, np.ndarray]] = {label: {} for label in parts}
        for sharer, ghosts in ghosts_by_piece.items():
            sharer_nodes = parts[sharer][1]
            for peer, rows in ghosts.items():
                owned_by_piece[peer][sharer] = np.searchsorted(parts[peer][1], sharer_nodes[rows])

        return {
            label: cls(
                label=label,
                node_ids=node_ids,
                node_owners=node_owners,
                owned_rows_by_peer=owned_by_piece[label],
                ghost_rows_by_owner=ghosts_by_piece[label],
                element_ids=element_ids,
                connectivity=local,
            )
            for label, (element_ids, node_ids, node_owners, local) in parts.items()
        }


def _int64_vector(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1 or not (array.size == 0 or np.issubdtype(array.dtype, np.integer)):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    _check_int64_range(array, name)
    return array.astype(np.int64, copy=False)


def _check_int64_range(array: np.ndarray, name: str) -> None:
    """Refuse unsigned values that the conversion to int64 would wrap to negatives."""
    if array.size and array.dtype.kind == "u" and int(array.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} hold values beyond the int64 range")


def _row_vector(rows: np.ndarray, count: int, name: str) -> np.ndarray:
    rows = _int64_vector(rows, name)
    if rows.size and (rows.min() < 0 or rows.max() >= count):
        raise ValueError(f"{name} fall outside the {count} local rows")
    if rows.size and np.any(np.diff(rows) <= 0):
        raise ValueError(f"{name} must be strictly increasing (ascending global ID)")
    return rows
