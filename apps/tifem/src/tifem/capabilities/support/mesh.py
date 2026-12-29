"""Mesh file facts: element type, volume tags and node-set names for capability dropdowns.

Entry point: :func:`probe`. No taichi on the import path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from tifem.Mesh.mesh_files import read_mesh_file

#: The volume cells of the built-in elements, as ``MeshClass_base`` names them.
_SOLVER_VOLUME_TYPES = {"hexahedron", "hexahedron20", "tetrahedron", "tetrahedron10"}

_MESHIO_TO_SCHEMA: dict[str, str] = {
    "hexahedron": "hex8",
    "hexahedron20": "hex20",
    "tetra": "tet4",
    "tetra10": "tet10",
    # The 6-node wedge runs as an installed table element only (mesh.table_element).
    "wedge": "wedge6",
}

# Cell types that carry the structural (volumetric) elements, not surface patches.
_VOLUME_CELL_TYPES = frozenset(_MESHIO_TO_SCHEMA.keys())

_MSH_POINT_SETS_WARNING = (
    "gmsh .msh format does not preserve point_sets on roundtrip — use .inp for production"
)

ElementTypeLiteral = Literal["hex8", "hex20", "tet4", "tet10", "wedge6"]


Bounds = tuple[tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class NodeSetFacts:
    """How many nodes a set has and the box around them, in the units of the file."""

    name: str
    nodes: int
    bounds: Bounds | None


@dataclass
class MeshFacts:
    """Mesh metadata returned by :func:`probe`."""

    path: Path
    element_type: ElementTypeLiteral
    volume_tags: list[int]
    node_sets: list[str]
    warnings: list[str] = field(default_factory=list)
    nodes: int = 0
    elements: dict[str, int] = field(default_factory=dict)
    bounds: Bounds | None = None
    node_set_facts: list[NodeSetFacts] = field(default_factory=list)


def _bounds(points: np.ndarray) -> Bounds | None:
    """The box around ``points``; a mesh in a plane gets a third coordinate of zero."""
    if not len(points):
        return None
    low, high = np.zeros(3), np.zeros(3)
    count = min(points.shape[1], 3)
    low[:count], high[:count] = points.min(axis=0)[:count], points.max(axis=0)[:count]
    return tuple(map(float, low)), tuple(map(float, high))  # type: ignore[return-value]


def probe(path: str | Path) -> MeshFacts:
    """Read *path* (``.inp`` / ``.msh`` / ``.vtu``, ``read_mesh_file``) and return its structural metadata.

    ``volume_tags`` are the region IDs the solver gives the element sets that hold volume
    cells (``tifem.Mesh.Mesh_base.resolve_regions``); a Gmsh file without such sets falls back
    to its physical volume groups.

    Raises:
        ValueError: the dominant volumetric cell type is not hex8/hex20/tet4/tet10/wedge6, or
            two element sets map to one region ID.
    """
    path = Path(path)
    mesh = read_mesh_file(path)
    warnings: list[str] = []

    # Dominant volumetric cell block = highest node count.
    dominant_type: str | None = None
    dominant_count = 0
    elements: dict[str, int] = {}
    for cell_block in mesh.cells:
        if cell_block.type in _VOLUME_CELL_TYPES:
            n = cell_block.data.shape[0]
            name = _MESHIO_TO_SCHEMA[cell_block.type]
            elements[name] = elements.get(name, 0) + n
            if n > dominant_count:
                dominant_count = n
                dominant_type = cell_block.type

    if dominant_type is None:
        first = mesh.cells[0].type if mesh.cells else "<empty>"
        raise ValueError(
            f"Unsupported meshio cell type '{first}': no hex8/hex20/tet4/tet10/wedge6 elements "
            "found"
        )

    element_type = _MESHIO_TO_SCHEMA[dominant_type]

    # Volume tags: the region IDs the solver gives the cell sets (resolve_regions), then, for a
    # file without such sets, the Gmsh field_data [tag, dim] with dim == 3.
    from tifem.Mesh.Mesh_base import GMSH_BOUNDARY_TAGS, resolve_regions, table_cell_sets

    mesh.cell_sets.pop(GMSH_BOUNDARY_TAGS, None)
    volume_tags: list[int] = []
    if dominant_type == "wedge":
        # A wedge mesh is read for a table element: the region IDs that reader gives.
        volume_tags = list(resolve_regions(table_cell_sets(mesh, path), {"wedge"}).values())
    elif mesh.cell_sets:
        volume_tags = list(resolve_regions(mesh.cell_sets_dict, _SOLVER_VOLUME_TYPES).values())

    if not volume_tags and mesh.field_data and dominant_type != "wedge":
        for _name, info in mesh.field_data.items():
            # info is typically a 1-D array [physical_tag, geometric_dim].
            if hasattr(info, "__len__") and len(info) >= 2 and int(info[1]) == 3:
                volume_tags.append(int(info[0]))

    volume_tags = sorted(set(volume_tags))

    node_sets: list[str] = sorted(mesh.point_sets.keys())

    if path.suffix.lower() == ".msh":
        warnings.append(_MSH_POINT_SETS_WARNING)

    return MeshFacts(
        path=path,
        element_type=element_type,  # type: ignore[arg-type]
        volume_tags=volume_tags,
        node_sets=node_sets,
        warnings=warnings,
        nodes=len(mesh.points),
        elements=elements,
        bounds=_bounds(mesh.points),
        node_set_facts=[
            NodeSetFacts(name, len(mesh.point_sets[name]), _bounds(mesh.points[ids]))
            for name in node_sets
            for ids in (np.asarray(mesh.point_sets[name], dtype=np.int64),)
        ],
    )
