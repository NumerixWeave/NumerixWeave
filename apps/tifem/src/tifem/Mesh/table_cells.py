"""Cells of a mesh file in the node order of an element table, and the check of their shape.

A mesh file hands every cell over with its nodes in an order of its own. For the 6-node wedge
that order is the one of Abaqus (``C3D6``) and Gmsh (prism): the base triangle
counter-clockwise seen from the top triangle, then the top triangle in the same order. Both
formats tifem reads wedges from deliver it: Abaqus ``.inp``, read by ``tifem.Mesh.abaqus``,
which keeps the order of the file, and Gmsh ``.msh`` (2.2 and 4.1), read by meshio. The tests
of this module pin that order per format with files of known geometry, so a reader that
changes it fails there. VTK ``.vtk`` and ``.vtu`` files are refused: they carry no
element sets, and a Law card names the regions it holds. A file of any other format is
refused, since the order of its wedges is not established.

A table lists its nodes in its own order. :func:`table_order` maps meshio's positions to the
table's nodes by their reference coordinates, so any order a table chooses works; only the
columns of each row move, so element numbers, node numbers and every node, element and face
set stay as they are.

:func:`shape_problems` refuses inverted and degenerate elements by their number, from the exact
smallest Jacobian determinant of each element (:func:`smallest_determinants`). Nothing here
imports Taichi.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

#: meshio's name of each cell a table element runs on.
MESHIO_CELL = {("wedge", 6): "wedge"}

#: File suffixes whose wedges are delivered in the order of ``_meshio_coordinates``, with the
#: format of each.
WEDGE_FILE_FORMATS = {".inp": "abaqus", ".msh": "gmsh"}

#: File suffixes without element sets: a Law card on the wedge needs a region.
NO_ELEMENT_SETS = (".vtk", ".vtu")

#: An element whose smallest Jacobian determinant lies below this share of the cube of its
#: longest edge is degenerate.
DEGENERATE = 1.0e-10


def _meshio_coordinates(cell: str, n_nodes: int) -> np.ndarray:
    """Reference coordinates of meshio's node positions of the cell, ``[i][3]``."""
    from ticonstit.user_law.element_table import CELL_TYPES

    if (cell, n_nodes) not in MESHIO_CELL:
        raise ValueError(f"no meshio node order is established for a {n_nodes}-node {cell}")
    # meshio uses the Abaqus and Gmsh order for the wedge, see the module docstring.
    return np.asarray(CELL_TYPES[(cell, n_nodes)].abaqus_nodes, dtype=float)


def file_format_problem(path: str | Path, cell: str = "wedge") -> str | None:
    """Why the cells of ``path`` cannot be read in a known node order; None when they can."""
    suffix = Path(path).suffix.lower()
    if suffix in WEDGE_FILE_FORMATS:
        return None
    if suffix in NO_ELEMENT_SETS:
        return (
            f"mesh.file {str(path)!r}: a {suffix} file carries no element sets, and the "
            f"materials of a run on {cell} cells name their regions (a Law card needs a "
            f"region); write the mesh as {' or '.join(WEDGE_FILE_FORMATS)} with an element "
            "set per region"
        )
    return (
        f"mesh.file {str(path)!r}: the node order of {cell} cells is established for "
        f"{', '.join(WEDGE_FILE_FORMATS)} files only (got {suffix or 'no suffix'!r})"
    )


def table_order(table: Any) -> np.ndarray:
    """``order[a]``: meshio's position of the table's local node ``a``.

    ``connectivity[:, order]`` gives the nodes of each element in the table's order.
    """
    meshio_xi = _meshio_coordinates(table.cell, table.n_nodes)
    nodes = np.asarray(table.node_coords, dtype=float)
    distance = np.abs(nodes[:, None, :] - meshio_xi[None, :, :]).max(axis=2)
    order = distance.argmin(axis=1)
    if not np.all(distance.min(axis=1) <= 1e-12) or len(set(order.tolist())) != len(order):
        raise ValueError(
            f"element {table.name!r}: its nodes are not the corners of the reference {table.cell}"
        )
    return order.astype(np.int64)


def to_table_order(connectivity: np.ndarray, table: Any) -> np.ndarray:
    """``connectivity`` ``[e][i]`` in meshio's order, as ``[e][a]`` in the table's order."""
    connectivity = np.asarray(connectivity)
    if connectivity.ndim != 2 or connectivity.shape[1] != table.n_nodes:
        raise ValueError(
            f"element {table.name!r} has {table.n_nodes} nodes; the mesh cells have "
            f"{connectivity.shape[1] if connectivity.ndim == 2 else '?'}"
        )
    return np.ascontiguousarray(connectivity[:, table_order(table)], dtype=np.int32)


def _check_points(table: Any) -> np.ndarray:
    """Reference points at which the shape is checked: the corners and both rules' points."""
    return np.vstack([table.node_coords, table.stiffness.points, table.mass.points])


def jacobian_determinants(
    coordinates: np.ndarray, connectivity: np.ndarray, table: Any
) -> np.ndarray:
    """``det J`` ``[e][p]`` of every element at the corners and rule points of the table."""
    _, dN = table.shape_functions(_check_points(table))
    x = np.asarray(coordinates, dtype=float)[np.asarray(connectivity)]
    return np.linalg.det(np.einsum("eai,pak->epik", x, dN))


def smallest_determinants(
    coordinates: np.ndarray, connectivity: np.ndarray, table: Any
) -> np.ndarray:
    """The smallest ``det J`` of every element over the whole reference wedge, ``[e]``, exactly.

    The shape functions of the 6-node wedge span ``1, xi, eta, zeta, xi zeta, eta zeta``, so

    * ``dx/dxi`` and ``dx/deta`` do not depend on ``(xi, eta)`` and are linear in ``zeta``;
    * ``dx/dzeta`` does not depend on ``zeta`` and is linear in ``(xi, eta)``.

    ``det J = (dx/dxi x dx/deta) . dx/dzeta`` is therefore linear in ``(xi, eta)`` at a fixed
    ``zeta``, and a linear function on the triangle takes its minimum at a corner: at every
    height the smallest value lies on one of the three vertical edges. Along such an edge
    ``det J`` is a quadratic in ``zeta``, fixed by its values at the two ends and the middle;
    its minimum over the edge is at an end or at the stationary point inside it. The smallest
    of the three edge minima is the minimum over the element, which values at corners and
    integration points only bound from above: the determinant can be negative between them.
    """
    from ticonstit.user_law.element_table import CELL_TYPES

    if (table.cell, table.n_nodes) != ("wedge", 6) or set(map(tuple, table.basis)) != set(
        CELL_TYPES[("wedge", 6)].basis
    ):
        raise ValueError(
            f"element {table.name!r}: the exact smallest det J is established for the 6-node "
            "wedge with its linear basis only"
        )
    ends = np.asarray(table.node_coords, dtype=float)[:, 2]
    low, high = float(ends.min()), float(ends.max())
    middle = 0.5 * (low + high)
    corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    points = np.array([(a, b, z) for a, b in corners for z in (low, middle, high)])
    _, dN = table.shape_functions(points)
    x = np.asarray(coordinates, dtype=float)[np.asarray(connectivity)]
    det = np.linalg.det(np.einsum("eai,pak->epik", x, dN)).reshape(len(x), 3, 3)
    # q(t) = d0 + c1 t + c2 t^2 on t in [-1, 1], from the values at t = -1, 0, 1
    d_low, d_mid, d_high = det[..., 0], det[..., 1], det[..., 2]
    c1 = 0.5 * (d_high - d_low)
    c2 = 0.5 * (d_high + d_low) - d_mid
    smallest = np.minimum(d_low, d_high)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(c2 > 0.0, -c1 / (2.0 * c2), 2.0)
    inside = np.abs(t) < 1.0
    stationary = d_mid + c1 * t + c2 * t * t
    smallest = np.where(inside, np.minimum(smallest, stationary), smallest)
    return smallest.min(axis=1)


def shape_problems(
    coordinates: np.ndarray, connectivity: np.ndarray, table: Any, *, listed: int = 5
) -> list[str]:
    """Inverted and degenerate elements, by number; empty when every element is valid.

    ``connectivity`` is in the table's order. An element is inverted where ``det J`` is
    negative anywhere in it, degenerate where its smallest value is below ``DEGENERATE`` times
    the cube of the element's longest edge (:func:`smallest_determinants`). Numbers count
    from 0 in the order of the mesh file, as in every other message about an element.
    """
    x = np.asarray(coordinates, dtype=float)
    conn = np.asarray(connectivity)
    edges = np.asarray(table.edges)
    length = np.linalg.norm(x[conn[:, edges[:, 0]]] - x[conn[:, edges[:, 1]]], axis=2).max(axis=1)
    smallest = smallest_determinants(x, conn, table)
    inverted = np.flatnonzero(smallest < 0.0)
    degenerate = np.flatnonzero(~(smallest < 0.0) & ~(smallest > DEGENERATE * length**3))
    problems = []
    for kind, numbers in (("inverted", inverted), ("degenerate", degenerate)):
        if numbers.size == 0:
            continue
        shown = ", ".join(str(int(e)) for e in numbers[:listed])
        more = f" and {numbers.size - listed} more" if numbers.size > listed else ""
        reason = (
            "det J < 0 somewhere in it: its nodes are numbered the other way round or it is "
            "turned inside out"
            if kind == "inverted"
            else f"det J <= {DEGENERATE:g} times the cube of its longest edge somewhere"
        )
        problems.append(
            f"{numbers.size} {kind} {table.cell} element(s) for the table {table.name!r}, "
            f"numbered from 0 in mesh file order: {shown}{more} ({reason})"
        )
    return problems
