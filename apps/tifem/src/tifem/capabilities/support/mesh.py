"""Thin meshio adapter: element type, volume tags and node-set names for capability dropdowns.

Entry point: :func:`probe`. No taichi on the import path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import meshio

_MESHIO_TO_SCHEMA: dict[str, str] = {
    "hexahedron": "hex8",
    "hexahedron20": "hex20",
    "tetra": "tet4",
    "tetra10": "tet10",
}

# Cell types that carry the structural (volumetric) elements, not surface patches.
_VOLUME_CELL_TYPES = frozenset(_MESHIO_TO_SCHEMA.keys())

_MSH_POINT_SETS_WARNING = (
    "gmsh .msh format does not preserve point_sets on roundtrip — use .inp for production"
)

ElementTypeLiteral = Literal["hex8", "hex20", "tet4", "tet10"]


@dataclass
class MeshFacts:
    """Mesh metadata returned by :func:`probe`."""

    path: Path
    element_type: ElementTypeLiteral
    volume_tags: list[int]
    node_sets: list[str]
    warnings: list[str] = field(default_factory=list)


def probe(path: str | Path) -> MeshFacts:
    """Read *path* (``.inp`` / ``.msh`` / ``.vtu``) with meshio and return its structural metadata.

    Raises:
        ValueError: the dominant volumetric cell type is not hex8/hex20/tet4/tet10.
    """
    path = Path(path)
    mesh = meshio.read(str(path))
    warnings: list[str] = []

    # Dominant volumetric cell block = highest node count.
    dominant_type: str | None = None
    dominant_count = 0
    for cell_block in mesh.cells:
        if cell_block.type in _VOLUME_CELL_TYPES:
            n = cell_block.data.shape[0]
            if n > dominant_count:
                dominant_count = n
                dominant_type = cell_block.type

    if dominant_type is None:
        first = mesh.cells[0].type if mesh.cells else "<empty>"
        raise ValueError(
            f"Unsupported meshio cell type '{first}': no hex8/hex20/tet4/tet10 elements found"
        )

    element_type = _MESHIO_TO_SCHEMA[dominant_type]

    # Volume tags: Abaqus integer-named cell_sets first, then Gmsh field_data [tag, dim] with dim == 3.
    volume_tags: list[int] = []

    if mesh.cell_sets:
        for name in mesh.cell_sets:
            try:
                tag = int(name)
                volume_tags.append(tag)
            except ValueError:
                pass  # Surface/BC sets; skip.

    if not volume_tags and mesh.field_data:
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
    )
