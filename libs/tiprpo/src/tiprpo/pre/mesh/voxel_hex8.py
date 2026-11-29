"""Voxel-conforming HEX8 mesh from a 3-D label image: :func:`voxel_hex8_mesh`.

Every voxel ``(ix, iy, iz)`` of an xyz-indexed label array becomes one HEX8
element with id ``e = ix + nx * (iy + ny * iz)`` (x fastest), so a per-element
array is ``grid_xyz.ravel(order="F")``. Nodes are numbered the same way on the
``(nx + 1, ny + 1, nz + 1)`` lattice. Connectivity is the standard HEX8 order
(bottom face counter-clockwise seen from +z, then the top face), which gives a
positive Jacobian for positive spacings.

The element label becomes the material region: tifem's mesh reader maps a cell
set named with a plain integer to that region id, and the config's
``materials[].regions`` select it. Boundary node sets use the names tifem's
RVE reader expects: ``left``/``right`` (x min/max), ``front``/``back``
(y min/max), ``bottom``/``top`` (z min/max). The same six names are available
as outward-oriented quad face sets.

Coordinates are written as given; tifem scales them by ``mesh.scale_factor``
(default ``1e-3``, mm to m), so pass ``scale_factor: 1.0`` for a mesh built in
metres.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "BOUNDARY_SET_AXES",
    "VoxelHexMesh",
    "voxel_hex8_mesh",
    "write_voxel_hex8_mesh",
]

#: Boundary set name -> (axis, side) with side 0 = min face, 1 = max face.
BOUNDARY_SET_AXES: dict[str, tuple[int, int]] = {
    "left": (0, 0),
    "right": (0, 1),
    "front": (1, 0),
    "back": (1, 1),
    "bottom": (2, 0),
    "top": (2, 1),
}

# Local HEX8 corner offsets (di, dj, dk) in connectivity order.
_HEX8_CORNERS = np.array(
    [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ],
    dtype=np.int64,
)

# Local corner indices of each boundary face, ordered so the right-hand normal points outward.
_FACE_CORNERS: dict[str, tuple[int, int, int, int]] = {
    "left": (0, 4, 7, 3),
    "right": (1, 2, 6, 5),
    "front": (0, 1, 5, 4),
    "back": (3, 7, 6, 2),
    "bottom": (0, 3, 2, 1),
    "top": (4, 5, 6, 7),
}


@dataclass(frozen=True)
class VoxelHexMesh:
    """Arrays of a voxel HEX8 mesh; see the module docstring for the numbering."""

    points: np.ndarray  # (n_nodes, 3) float64
    cells: np.ndarray  # (n_elem, 8) int64
    mat_id: np.ndarray  # (n_elem,) int32
    point_sets: dict[str, np.ndarray]  # name -> sorted node ids
    face_sets: dict[str, np.ndarray]  # name -> (n_faces, 4) node ids, outward normal
    face_elements: dict[str, np.ndarray]  # name -> (n_faces,) owning element id
    shape_xyz: tuple[int, int, int]
    spacing_xyz: tuple[float, float, float]
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def n_elem(self) -> int:
        return int(self.cells.shape[0])

    @property
    def n_nodes(self) -> int:
        return int(self.points.shape[0])

    def to_meshio(self, *, face_cells: bool = False):
        """Return a ``meshio.Mesh`` with integer-named region cell sets and the node sets.

        ``face_cells=True`` also writes the boundary quads as a second cell block with
        one cell set per face name (tifem exposes those as ``mesh.surfaces``).
        """
        try:
            import meshio
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "VoxelHexMesh.to_meshio needs meshio (the tiprpo 'mesh' extra)."
            ) from exc
        cells = [("hexahedron", self.cells)]
        empty = np.zeros(0, dtype=np.int64)
        region_ids = np.unique(self.mat_id)
        n_blocks = 2 if face_cells else 1
        cell_sets: dict[str, list[np.ndarray]] = {}
        for rid in region_ids:
            sel = np.flatnonzero(self.mat_id == rid).astype(np.int64)
            cell_sets[str(int(rid))] = [sel] + [empty] * (n_blocks - 1)
        if face_cells:
            quads = []
            offset = 0
            for name in BOUNDARY_SET_AXES:
                faces = self.face_sets[name]
                quads.append(faces)
                ids = np.arange(offset, offset + faces.shape[0], dtype=np.int64)
                cell_sets[name] = [empty, ids]
                offset += faces.shape[0]
            cells.append(("quad", np.concatenate(quads, axis=0)))
        return meshio.Mesh(
            points=self.points,
            cells=cells,
            point_sets={k: v.astype(np.int64) for k, v in self.point_sets.items()},
            cell_sets=cell_sets,
        )


def _as_spacing(spacing: float | Sequence[float]) -> tuple[float, float, float]:
    h = np.asarray(spacing, dtype=np.float64).reshape(-1)
    if h.shape == (1,):
        h = np.repeat(h, 3)
    if h.shape != (3,) or not np.all(np.isfinite(h)) or np.any(h <= 0.0):
        raise ValueError(f"spacing must be a positive scalar or (hx, hy, hz); got {spacing!r}")
    return float(h[0]), float(h[1]), float(h[2])


def voxel_hex8_mesh(
    labels_xyz: np.ndarray,
    spacing: float | Sequence[float] = 1.0,
    *,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> VoxelHexMesh:
    """Build the HEX8 mesh of an xyz-indexed integer label array (one element per voxel).

    ``spacing`` is the element edge ``(hx, hy, hz)`` (a scalar for cubes). Labels must
    be non-negative integers; each distinct label becomes one region cell set.
    """
    labels = np.asarray(labels_xyz)
    if labels.ndim != 3 or min(labels.shape) < 1:
        raise ValueError(f"labels_xyz must be a non-empty 3-D array; got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        if not np.all(np.equal(np.mod(labels, 1), 0)):
            raise ValueError("labels_xyz must hold integer region ids")
        labels = labels.astype(np.int64)
    if labels.min() < 0:
        raise ValueError("labels_xyz must be non-negative (they become region ids)")
    h = _as_spacing(spacing)
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    nx, ny, nz = (int(s) for s in labels.shape)
    px, py, pz = nx + 1, ny + 1, nz + 1

    # Node lattice, x fastest: nid(i, j, k) = i + px * (j + py * k).
    ii, jj, kk = np.meshgrid(np.arange(px), np.arange(py), np.arange(pz), indexing="ij")
    ii, jj, kk = (a.ravel(order="F") for a in (ii, jj, kk))
    points = np.stack([o[0] + ii * h[0], o[1] + jj * h[1], o[2] + kk * h[2]], axis=1)

    ei, ej, ek = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    ei, ej, ek = (a.ravel(order="F").astype(np.int64) for a in (ei, ej, ek))
    cells = np.empty((ei.size, 8), dtype=np.int64)
    for a, (di, dj, dk) in enumerate(_HEX8_CORNERS):
        cells[:, a] = (ei + di) + px * ((ej + dj) + py * (ek + dk))

    mat_id = labels.ravel(order="F").astype(np.int32)

    point_sets: dict[str, np.ndarray] = {}
    lattice = (ii, jj, kk)
    extent = (nx, ny, nz)
    for name, (axis, side) in BOUNDARY_SET_AXES.items():
        target = 0 if side == 0 else extent[axis]
        point_sets[name] = np.flatnonzero(lattice[axis] == target).astype(np.int64)

    face_sets: dict[str, np.ndarray] = {}
    face_elements: dict[str, np.ndarray] = {}
    elem_index = (ei, ej, ek)
    for name, (axis, side) in BOUNDARY_SET_AXES.items():
        target = 0 if side == 0 else extent[axis] - 1
        owners = np.flatnonzero(elem_index[axis] == target).astype(np.int64)
        face_elements[name] = owners
        face_sets[name] = cells[owners][:, list(_FACE_CORNERS[name])]

    return VoxelHexMesh(
        points=points,
        cells=cells,
        mat_id=mat_id,
        point_sets=point_sets,
        face_sets=face_sets,
        face_elements=face_elements,
        shape_xyz=(nx, ny, nz),
        spacing_xyz=h,
        origin_xyz=(float(o[0]), float(o[1]), float(o[2])),
    )


def write_voxel_hex8_mesh(
    path: str | Path,
    mesh: VoxelHexMesh,
    *,
    file_format: str | None = None,
    face_cells: bool = False,
) -> Path:
    """Write ``mesh`` with meshio; an ``.inp`` path writes Abaqus (keeps the node sets).

    Formats without node sets (VTU, XDMF) drop the boundary sets that tifem's BCs read,
    so ``.inp`` is the format to hand to tifem.
    """
    try:
        import meshio
    except ImportError as exc:  # pragma: no cover
        raise ImportError("write_voxel_hex8_mesh needs meshio (the tiprpo 'mesh' extra).") from exc
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = file_format
    if fmt is None and out.suffix == ".inp":
        fmt = "abaqus"
    meshio.write(str(out), mesh.to_meshio(face_cells=face_cells), file_format=fmt)
    return out
