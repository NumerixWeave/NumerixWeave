"""Decompositions of a conforming mesh into one node piece per rank, by element centroid.

Rank 0 reads the global mesh and calls :func:`centroid_slab` or :func:`recursive_bisection`.
Both give rank ``r`` ``E // size`` elements, plus one for the first ``E % size`` ranks:

- ``centroid_slab`` sorts the elements by centroid along one axis and cuts the order into
  ``size`` groups. Each of the ``size - 1`` cuts crosses the whole mesh.
- ``recursive_bisection`` halves the group of ranks and the elements with it, each time across
  the longest extent of the group's centroids, until one rank is left. The pieces stay compact
  in three dimensions, so many ranks share fewer nodes than with slabs, but a rank has more
  neighbours.

The pieces are :class:`tidist.partition.NodePartition` objects built by
:func:`tifem.Mesh.partition.partition_mesh` with label ``r`` for rank ``r``, so a node on a
cut (a mid-side node of a quadratic element included) is owned by the lowest rank that touches
it and ghosted by the others, and the exchange rows are listed in ascending global node ID on
both sides. The mesh is one element family, HEX8 unless ``nodes_per_element`` says otherwise;
a centroid is the mean of all of an element's nodes.

Determinism: elements are sorted by the centroid coordinate along the axis, then the two other
centroid coordinates, then the element ID, so equal centroids never leave the order to the
sort algorithm. The same mesh and rank count always give the same pieces. Elements whose
centroids agree in all three coordinates keep the order of the input; a cut between them
depends on that order.

Element IDs and node IDs are row numbers of the input arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tidist.partition import NodePartition
from tifem.Mesh.partition import HEX8_NODES, check_mesh, partition_mesh

AXES = {"x": 0, "y": 1, "z": 2}
"""Config axis names and their coordinate columns."""


def resolve_axis(points: np.ndarray, axis: str | int = "auto") -> int:
    """The coordinate column of ``axis``: ``"x"``, ``"y"``, ``"z"``, 0-2, or ``"auto"``.

    ``"auto"`` takes the longest extent of the bounding box of ``points``; of equal extents
    the first (x before y before z).
    """
    if isinstance(axis, str):
        if axis == "auto":
            points = np.asarray(points, dtype=np.float64)
            return int(np.argmax(points.max(axis=0) - points.min(axis=0)))
        if axis not in AXES:
            raise ValueError(f"axis must be 'auto', 'x', 'y' or 'z', got {axis!r}")
        return AXES[axis]
    if axis not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2, got {axis!r}")
    return int(axis)


def element_centroids(points: np.ndarray, connectivity: np.ndarray) -> np.ndarray:
    """``(elements, 3)`` arithmetic mean of the coordinates of each element's nodes."""
    return np.asarray(points, dtype=np.float64)[np.asarray(connectivity)].mean(axis=1)


def _rank_counts(count: int, size: int) -> np.ndarray:
    """Elements of each rank: ``count // size``, one more on the first ``count % size``."""
    if isinstance(size, bool) or int(size) != size or size < 1:
        raise ValueError(f"size must be a positive integer, got {size!r}")
    if size > count:
        raise ValueError(
            f"cannot cut {count} elements into {size} pieces: some ranks would hold none"
        )
    base, extra = divmod(count, int(size))
    counts = np.full(int(size), base, dtype=np.int64)
    counts[:extra] += 1
    return counts


def _centroid_order(centroids: np.ndarray, ids: np.ndarray, column: int) -> np.ndarray:
    """The order of the rows by centroid along ``column``, the other two columns, then ID."""
    first, second = (c for c in range(3) if c != column)
    # np.lexsort sorts by the last key first.
    return np.lexsort((ids, centroids[:, second], centroids[:, first], centroids[:, column]))


def centroid_slab_labels(
    points: np.ndarray,
    connectivity: np.ndarray,
    size: int,
    axis: str | int = "auto",
    *,
    nodes_per_element: int = HEX8_NODES,
) -> tuple[np.ndarray, int]:
    """The rank of every element and the axis column used.

    Returns ``(labels, axis)``: ``labels[e]`` is the rank of element ``e`` (int64). Rank ``r``
    gets the ``r``-th group of the centroid order, ``E // size`` elements plus one for the
    first ``E % size`` ranks.

    Raises:
        ValueError: ``size`` is below 1 or above the element count (a rank would hold no
            element), or the mesh fails :func:`~tifem.Mesh.partition.check_mesh` for
            ``nodes_per_element``.
    """
    points, connectivity = check_mesh(points, connectivity, nodes_per_element)
    counts = _rank_counts(len(connectivity), size)
    column = resolve_axis(points, axis)
    centroids = element_centroids(points, connectivity)
    order = _centroid_order(centroids, np.arange(len(connectivity)), column)
    labels = np.empty(len(connectivity), dtype=np.int64)
    labels[order] = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    return labels, column


def recursive_bisection_labels(
    points: np.ndarray,
    connectivity: np.ndarray,
    size: int,
    *,
    nodes_per_element: int = HEX8_NODES,
) -> np.ndarray:
    """The rank of every element (int64) under recursive coordinate bisection.

    A group of ``n`` consecutive ranks is split into its first ``(n + 1) // 2`` and the rest.
    Its elements are sorted by centroid along the longest extent of their centroids (of equal
    extents the first), and the lower ranks take as many of them as their element counts add
    up to, so any rank count works and every rank has the count it has under ``centroid_slab``.

    Raises:
        ValueError: as :func:`centroid_slab_labels`.
    """
    points, connectivity = check_mesh(points, connectivity, nodes_per_element)
    counts = _rank_counts(len(connectivity), size)
    centroids = element_centroids(points, connectivity)
    labels = np.empty(len(connectivity), dtype=np.int64)
    groups = [(np.arange(len(connectivity)), 0, len(counts))]
    while groups:
        elements, first, ranks = groups.pop()
        if ranks == 1:
            labels[elements] = first
            continue
        own = centroids[elements]
        ordered = elements[_centroid_order(own, elements, resolve_axis(own))]
        lower = (ranks + 1) // 2
        cut = int(counts[first : first + lower].sum())
        groups.append((ordered[:cut], first, lower))
        groups.append((ordered[cut:], first + lower, ranks - lower))
    return labels


@dataclass(frozen=True, eq=False)
class Decomposition:
    """Each element's rank and the piece of each rank.

    ``axis`` is the coordinate column the slabs are cut along, ``None`` for a recursive
    bisection, which cuts along several. ``pieces[r]`` is rank ``r``'s
    :class:`~tidist.partition.NodePartition`; its ``element_ids`` are in global (input) order
    and its ``node_ids`` ascending, which is the local order every rank builds its mesh in.
    """

    axis: int | None
    labels: np.ndarray
    pieces: dict[int, NodePartition]

    @property
    def size(self) -> int:
        """Number of ranks."""
        return len(self.pieces)


def check_unique_element_ownership(pieces: dict[int, NodePartition], num_elements: int) -> None:
    """Raise ``ValueError`` unless every element ``0..num_elements-1`` is in exactly one piece."""
    listed = [piece.element_ids for piece in pieces.values() if piece.element_ids is not None]
    ids = np.sort(np.concatenate([np.empty(0, np.int64), *listed]))
    if len(ids) != num_elements or not np.array_equal(ids, np.arange(num_elements)):
        repeated = np.unique(ids[1:][ids[1:] == ids[:-1]]) if len(ids) > 1 else ids[:0]
        missing = np.setdiff1d(np.arange(num_elements), ids)
        raise ValueError(
            "element ownership is not unique: "
            f"{len(repeated)} element(s) in more than one piece, {len(missing)} in none"
        )


def _decomposition(
    points: np.ndarray,
    connectivity: np.ndarray,
    size: int,
    labels: np.ndarray,
    axis: int | None,
    nodes_per_element: int,
) -> Decomposition:
    pieces = partition_mesh(points, connectivity, labels, nodes_per_element)
    if sorted(pieces) != list(range(int(size))):
        raise ValueError(f"expected one piece per rank 0..{size - 1}, got labels {sorted(pieces)}")
    check_unique_element_ownership(pieces, len(connectivity))
    return Decomposition(axis=axis, labels=labels, pieces=pieces)


def centroid_slab(
    points: np.ndarray,
    connectivity: np.ndarray,
    size: int,
    axis: str | int = "auto",
    *,
    nodes_per_element: int = HEX8_NODES,
) -> Decomposition:
    """Decompose a mesh of ``nodes_per_element``-node elements into ``size`` centroid slabs;
    see the module docstring.

    Raises:
        ValueError: as :func:`centroid_slab_labels`, or when element ownership is not unique.
    """
    labels, column = centroid_slab_labels(
        points, connectivity, size, axis, nodes_per_element=nodes_per_element
    )
    return _decomposition(points, connectivity, size, labels, column, nodes_per_element)


def recursive_bisection(
    points: np.ndarray,
    connectivity: np.ndarray,
    size: int,
    *,
    nodes_per_element: int = HEX8_NODES,
) -> Decomposition:
    """Decompose a mesh of ``nodes_per_element``-node elements into ``size`` pieces by recursive
    coordinate bisection (:func:`recursive_bisection_labels`).

    Raises:
        ValueError: as :func:`centroid_slab`.
    """
    labels = recursive_bisection_labels(
        points, connectivity, size, nodes_per_element=nodes_per_element
    )
    return _decomposition(points, connectivity, size, labels, None, nodes_per_element)


__all__ = [
    "AXES",
    "Decomposition",
    "centroid_slab",
    "centroid_slab_labels",
    "check_unique_element_ownership",
    "element_centroids",
    "recursive_bisection",
    "recursive_bisection_labels",
    "resolve_axis",
]
