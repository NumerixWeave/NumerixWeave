"""Host-side partitioning of a conforming HEX8 mesh, over ``tidist.partition.NodePartition``.

This module only checks that the arrays describe a HEX8 mesh and hands the pieces to
:meth:`tidist.partition.NodePartition.from_element_labels`: each node is owned by the lowest
label among the elements touching it, and the rows two pieces exchange are listed in ascending
global node ID on both sides. Element and node IDs are row numbers of the input arrays.

:func:`hex8_exterior_faces` marks the faces of the global mesh that lie on its boundary. A
piece cannot tell them apart from the faces on a cut by looking at its own connectivity, so
face loads on a piece use these global flags.
"""

from __future__ import annotations

import numpy as np

from tidist.partition import NodePartition

HEX8_NODES = 8


def check_hex8_mesh(points: np.ndarray, connectivity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(points, connectivity)`` as float64 and int64 arrays after checking their shape.

    Raises:
        ValueError: ``points`` is not ``(nodes, 3)``, ``connectivity`` is not a non-empty
            ``(elements, 8)`` integer array, or it refers to a node outside ``points``.
    """
    points = np.asarray(points)
    connectivity = np.asarray(connectivity)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (nodes, 3)")
    if (
        connectivity.ndim != 2
        or connectivity.shape[1] != HEX8_NODES
        or len(connectivity) == 0
        or not np.issubdtype(connectivity.dtype, np.integer)
    ):
        raise ValueError("connectivity must contain at least one row of eight integer node IDs")
    if connectivity.min() < 0 or connectivity.max() >= len(points):
        raise ValueError("connectivity contains out-of-range node IDs")
    return points.astype(np.float64, copy=False), connectivity.astype(np.int64, copy=False)


def partition_hex8_mesh(
    points: np.ndarray,
    connectivity: np.ndarray,
    element_partition_ids: np.ndarray,
) -> dict[int, NodePartition]:
    """Build one piece per logical partition ID, given the ID of every element in mesh order.

    Returns the pieces keyed by ID in ascending order; each lists its elements in ascending
    global ID and its nodes in ascending global ID (its local order).

    Raises:
        ValueError: the mesh fails :func:`check_hex8_mesh`, or the IDs are not one
            non-negative integer per element.
    """
    points, connectivity = check_hex8_mesh(points, connectivity)
    ids = np.asarray(element_partition_ids)
    if (
        ids.shape != (len(connectivity),)
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.min() < 0
    ):
        raise ValueError("expected one nonnegative integer logical partition ID per element")
    return NodePartition.from_element_labels(
        connectivity, ids.astype(np.int64, copy=False), num_nodes=len(points)
    )


def hex8_face_table() -> np.ndarray:
    """``(6, 4)`` corner indices of the HEX8 faces, in the order the pressure load uses."""
    from tifem.bc_loads.pressure import HEX8_FACES

    return HEX8_FACES


def hex8_exterior_faces(connectivity: np.ndarray) -> np.ndarray:
    """``(elements, 6)`` flags: face ``f`` of element ``e`` lies on the mesh boundary.

    A face is exterior when no other element has a face on the same four nodes, as in
    ``tifem.bc_loads.pressure.hex8_region_faces``; each exterior face belongs to one element.
    Face ``f`` is row ``f`` of :func:`hex8_face_table`.
    """
    connectivity = np.asarray(connectivity, dtype=np.int64)
    faces = connectivity[:, hex8_face_table()].reshape(-1, 4)
    _, inverse, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    return (counts[inverse.reshape(-1)] == 1).reshape(len(connectivity), 6)


__all__ = [
    "check_hex8_mesh",
    "hex8_exterior_faces",
    "hex8_face_table",
    "partition_hex8_mesh",
]
