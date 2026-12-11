"""Centroid-slab decomposition of a conforming HEX8 mesh into one node piece per rank.

Rank 0 reads the global mesh and calls :func:`centroid_slab`. The elements are sorted by
centroid along one axis and cut into ``size`` groups of equal count (the first
``E % size`` groups hold one element more), group ``r`` going to rank ``r``. The pieces are
:class:`tidist.partition.NodePartition` objects built by
:func:`tifem.Mesh.partition.partition_hex8_mesh` with label ``r`` for rank ``r``, so a node on
a cut is owned by the lower rank and ghosted by the others that touch it, and the exchange
rows are listed in ascending global node ID on both sides.

Determinism: the sort key is the centroid coordinate along the axis, then the two other
centroid coordinates, then the element ID, so equal centroids never leave the order to the
sort algorithm. The same mesh and rank count always give the same pieces.

Element IDs and node IDs are row numbers of the input arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tidist.partition import NodePartition
from tifem.Mesh.partition import check_hex8_mesh, partition_hex8_mesh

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
    """``(elements, 3)`` arithmetic mean of each element's corner coordinates."""
    return np.asarray(points, dtype=np.float64)[np.asarray(connectivity)].mean(axis=1)


def centroid_slab_labels(
    points: np.ndarray, connectivity: np.ndarray, size: int, axis: str | int = "auto"
) -> tuple[np.ndarray, int]:
    """The rank of every element and the axis column used.

    Returns ``(labels, axis)``: ``labels[e]`` is the rank of element ``e`` (int64). Rank ``r``
    gets the ``r``-th group of the centroid order, ``E // size`` elements plus one for the
    first ``E % size`` ranks.

    Raises:
        ValueError: ``size`` is below 1 or above the element count (a rank would hold no
            element), or the mesh fails :func:`check_hex8_mesh`.
    """
    points, connectivity = check_hex8_mesh(points, connectivity)
    if isinstance(size, bool) or int(size) != size or size < 1:
        raise ValueError(f"size must be a positive integer, got {size!r}")
    count = len(connectivity)
    if size > count:
        raise ValueError(
            f"cannot cut {count} elements into {size} pieces: some ranks would hold none"
        )
    column = resolve_axis(points, axis)
    centroids = element_centroids(points, connectivity)
    others = [c for c in range(3) if c != column]
    # np.lexsort sorts by the last key first.
    order = np.lexsort(
        (
            np.arange(count),
            centroids[:, others[1]],
            centroids[:, others[0]],
            centroids[:, column],
        )
    )
    base, extra = divmod(count, int(size))
    counts = np.full(int(size), base, dtype=np.int64)
    counts[:extra] += 1
    labels = np.empty(count, dtype=np.int64)
    labels[order] = np.repeat(np.arange(int(size), dtype=np.int64), counts)
    return labels, column


@dataclass(frozen=True, eq=False)
class CentroidSlab:
    """A centroid-slab decomposition: the axis, each element's rank, and the piece of each rank.

    ``pieces[r]`` is rank ``r``'s :class:`~tidist.partition.NodePartition`; its
    ``element_ids`` are in global (input) order and its ``node_ids`` ascending, which is the
    local order every rank builds its mesh in.
    """

    axis: int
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


def centroid_slab(
    points: np.ndarray, connectivity: np.ndarray, size: int, axis: str | int = "auto"
) -> CentroidSlab:
    """Decompose a HEX8 mesh into ``size`` centroid slabs; see the module docstring.

    Raises:
        ValueError: as :func:`centroid_slab_labels`, or when element ownership is not unique.
    """
    points, connectivity = check_hex8_mesh(points, connectivity)
    labels, column = centroid_slab_labels(points, connectivity, size, axis)
    pieces = partition_hex8_mesh(points, connectivity, labels)
    if sorted(pieces) != list(range(int(size))):
        raise ValueError(f"expected one piece per rank 0..{size - 1}, got labels {sorted(pieces)}")
    check_unique_element_ownership(pieces, len(connectivity))
    return CentroidSlab(axis=column, labels=labels, pieces=pieces)


__all__ = [
    "AXES",
    "CentroidSlab",
    "centroid_slab",
    "centroid_slab_labels",
    "check_unique_element_ownership",
    "element_centroids",
    "resolve_axis",
]
