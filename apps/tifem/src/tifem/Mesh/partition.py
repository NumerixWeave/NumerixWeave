"""Host-side partitioning of a conforming single-family mesh, over ``tidist.partition.NodePartition``.

This module only checks that the arrays describe a mesh of one element family (HEX8, HEX20,
TET4, TET10 or the 6-node wedge, told apart by the node count of a row) and hands the pieces to
:meth:`tidist.partition.NodePartition.from_element_labels`: each node, mid-side nodes
included, is owned by the lowest label among the elements touching it, and the rows two
pieces exchange are listed in ascending global node ID on both sides. Nothing here depends on
the element family: ownership and exchange rows follow from which elements list a node.
Element and node IDs are row numbers of the input arrays.

:func:`element_faces` lists the faces of each family, and :func:`exterior_faces` marks those
that lie on the boundary of a mesh. A piece cannot tell them apart from the faces on a cut by
looking at its own connectivity, so face loads on a piece use these global flags.
"""

from __future__ import annotations

import numpy as np

from tidist.partition import NodePartition

HEX8_NODES = 8

ELEMENT_NODES = {"hex8": 8, "hex20": 20, "tet4": 4, "tet10": 10, "wedge6": 6}
"""Nodes per element of each ``mesh.element_type`` a partitioned mesh may have."""

CELL_TYPES = {
    8: "hexahedron",
    20: "hexahedron20",
    4: "tetrahedron",
    10: "tetrahedron10",
    6: "wedge",
}
"""tifem's canonical cell type (``tifem.Mesh.Mesh_base``) of each node count."""

FACE_TYPES = {3: "tri3", 4: "quad4", 6: "tri6", 8: "quad8"}
"""The face type of each face node count."""

_NODE_COUNT_WORDS = {8: "eight", 20: "twenty", 4: "four", 10: "ten", 6: "six"}

# The faces of each family but HEX8 (whose table is the pressure load's), as positions in an
# element row of a mesh file: corners counter-clockwise seen from outside, then the mid-side
# nodes, the first one between the first two corners. HEX20 has the row order of HEX8, TET4 the
# corners of TET10. The wedge's base triangle is counter-clockwise seen from its top one.
_HEX20_FACES = (
    (0, 3, 2, 1, 11, 10, 9, 8),
    (4, 5, 6, 7, 12, 13, 14, 15),
    (0, 1, 5, 4, 8, 17, 12, 16),
    (1, 2, 6, 5, 9, 18, 13, 17),
    (2, 3, 7, 6, 10, 19, 14, 18),
    (3, 0, 4, 7, 11, 16, 15, 19),
)
_TET10_FACES = (
    (0, 2, 1, 6, 5, 4),
    (0, 1, 3, 4, 8, 7),
    (1, 2, 3, 5, 9, 8),
    (0, 3, 2, 7, 9, 6),
)
_WEDGE6_FACES = ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5))


def _hex20_centre_gradients() -> np.ndarray:
    x, y, z = (-1, 1, 1, -1) * 2, (-1, -1, 1, 1) * 2, (-1,) * 4 + (1,) * 4
    corners = np.array([x, y, z], dtype=np.float64).T
    middles = (corners[[*range(8), *range(4)]] + corners[[1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7]]) / 2
    return np.vstack((-corners / 8, middles / 4))


# Shape function gradients (nodes, 3) at the centroid of the reference element, node order as above.
_CENTRE_GRADIENTS = {
    20: _hex20_centre_gradients(),
    4: np.array([(-1, -1, -1), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.float64),
    10: np.array(
        [
            *[(0, 0, 0)] * 4,
            *[(0, -1, -1), (1, 1, 0), (-1, 0, -1), (-1, -1, 0), (1, 0, 1), (0, 1, 1)],
        ],
        dtype=np.float64,
    ),
    6: np.array([(-3, -3, -1), (3, 0, -1), (0, 3, -1), (-3, -3, 1), (3, 0, 1), (0, 3, 1)]) / 6,
}


def check_mesh(
    points: np.ndarray, connectivity: np.ndarray, nodes_per_element: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(points, connectivity)`` as float64 and int64 arrays after checking their shape.

    ``nodes_per_element`` fixes the row width; ``None`` accepts any width of
    :data:`CELL_TYPES` (4, 6, 8, 10 or 20).

    Raises:
        ValueError: ``points`` is not ``(nodes, 3)``, ``connectivity`` is not a non-empty
            integer array of rows of that width, or it refers to a node outside ``points``.
    """
    points = np.asarray(points)
    connectivity = np.asarray(connectivity)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (nodes, 3)")
    widths = tuple(CELL_TYPES) if nodes_per_element is None else (nodes_per_element,)
    if (
        connectivity.ndim != 2
        or connectivity.shape[1] not in widths
        or len(connectivity) == 0
        or not np.issubdtype(connectivity.dtype, np.integer)
    ):
        if nodes_per_element is None:
            what = "4, 6, 8, 10 or 20"
        else:
            what = _NODE_COUNT_WORDS.get(nodes_per_element, str(nodes_per_element))
        raise ValueError(f"connectivity must contain at least one row of {what} integer node IDs")
    if connectivity.min() < 0 or connectivity.max() >= len(points):
        raise ValueError("connectivity contains out-of-range node IDs")
    return points.astype(np.float64, copy=False), connectivity.astype(np.int64, copy=False)


def check_hex8_mesh(points: np.ndarray, connectivity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """:func:`check_mesh` with eight nodes per element."""
    return check_mesh(points, connectivity, HEX8_NODES)


def partition_hex8_mesh(
    points: np.ndarray,
    connectivity: np.ndarray,
    element_partition_ids: np.ndarray,
) -> dict[int, NodePartition]:
    """:func:`partition_mesh` of a HEX8 mesh."""
    return partition_mesh(points, connectivity, element_partition_ids, HEX8_NODES)


def partition_mesh(
    points: np.ndarray,
    connectivity: np.ndarray,
    element_partition_ids: np.ndarray,
    nodes_per_element: int | None = None,
) -> dict[int, NodePartition]:
    """Build one piece per logical partition ID, given the ID of every element in mesh order.

    Returns the pieces keyed by ID in ascending order; each lists its elements in ascending
    global ID and its nodes in ascending global ID (its local order).

    Raises:
        ValueError: the mesh fails :func:`check_mesh` for ``nodes_per_element``, or the IDs
            are not one non-negative integer per element.
    """
    points, connectivity = check_mesh(points, connectivity, nodes_per_element)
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


def element_faces(nodes_per_element: int) -> tuple[tuple[int, ...], ...]:
    """The faces of the element family with that node count, face ``f`` being entry ``f``.

    Each face lists positions in an element row: its corners counter-clockwise seen from
    outside a positively oriented element, then its mid-side nodes, mid-side node ``i``
    between corners ``i`` and ``i + 1`` (the order of ``tifem.Ref_elements.face_elements``).
    The wedge has two triangles and three quadrilaterals.
    """
    if nodes_per_element == HEX8_NODES:
        return tuple(tuple(row) for row in hex8_face_table().tolist())
    if nodes_per_element == 4:
        return tuple(face[:3] for face in _TET10_FACES)
    return {20: _HEX20_FACES, 10: _TET10_FACES, 6: _WEDGE6_FACES}[nodes_per_element]


def face_corners(face_nodes: int) -> int:
    """The number of corners of a face with ``face_nodes`` nodes."""
    return 3 if face_nodes in (3, 6) else 4


def inverted_elements(points: np.ndarray, connectivity: np.ndarray) -> np.ndarray:
    """``(elements,)`` flags: the Jacobian determinant at the element's centre is negative.

    The faces of :func:`element_faces` then point inwards. The sign at one point decides for a
    valid element however curved it is, because the determinant keeps its sign over the
    element. For HEX20, TET4, TET10 and the wedge; HEX8 faces are checked as in
    ``tifem.bc_loads.pressure.hex8_boundary_faces``.
    """
    gradients = _CENTRE_GRADIENTS[connectivity.shape[1]]
    return np.linalg.det(np.einsum("eai,ak->eik", points[connectivity], gradients)) < 0.0


def exterior_faces(connectivity: np.ndarray) -> np.ndarray:
    """``(elements, faces)`` flags: face ``f`` of element ``e`` lies on the mesh boundary.

    Face ``f`` is entry ``f`` of :func:`element_faces`. A face is exterior when no other
    element has a face on the same corners, as in
    ``tifem.bc_loads.pressure.hex8_region_faces``; each exterior face belongs to one element.
    """
    connectivity = np.asarray(connectivity, dtype=np.int64)
    corners = [face[: face_corners(len(face))] for face in element_faces(connectivity.shape[1])]
    exterior = np.zeros((len(connectivity), len(corners)), dtype=bool)
    for count in sorted({len(face) for face in corners}):
        slots = [f for f, face in enumerate(corners) if len(face) == count]
        faces = connectivity[:, np.array([corners[f] for f in slots])].reshape(-1, count)
        _, inverse, uses = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        exterior[:, slots] = (uses[inverse.reshape(-1)] == 1).reshape(-1, len(slots))
    return exterior


__all__ = [
    "CELL_TYPES",
    "ELEMENT_NODES",
    "FACE_TYPES",
    "check_hex8_mesh",
    "check_mesh",
    "element_faces",
    "exterior_faces",
    "face_corners",
    "hex8_face_table",
    "inverted_elements",
    "partition_hex8_mesh",
    "partition_mesh",
]
