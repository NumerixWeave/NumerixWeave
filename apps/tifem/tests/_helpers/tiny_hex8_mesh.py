"""In-memory structured HEX8 box meshes for demo regressions.

``hex8_box`` builds an ``nx x ny x nz`` HEX8 block and names node sets on its
faces; the returned object exposes the mesh surface ``UnifiedSimManager`` reads,
so a test can monkeypatch it into ``MeshFactory.create`` and skip mesh I/O.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_AXIS = {"x": 0, "y": 1, "z": 2}


class InMemoryHex8Mesh:
    """Single-block HEX8 mesh (material region 0) with named node sets."""

    def __init__(
        self, points: np.ndarray, conn: np.ndarray, point_sets: dict[str, np.ndarray]
    ) -> None:
        self.XYZnp = np.ascontiguousarray(points, dtype=np.float64)
        conn = np.ascontiguousarray(conn, dtype=np.int32)
        self.NELM = int(conn.shape[0])
        self.Nnodes = int(self.XYZnp.shape[0])
        self.el_type_names = ["hexahedron"]
        self.N_el_types = 1
        self.El_dict = {
            "hexahedron": {
                "connectivity": conn,
                "num_els": self.NELM,
                "el_nverts": 8,
                "global_offset": 0,
                "cell_sets": {0: np.arange(self.NELM, dtype=np.int32)},
            }
        }
        self.surfaces: dict[str, np.ndarray] = {}
        self.point_sets = {k: np.asarray(v, dtype=np.int32) for k, v in point_sets.items()}

    def get_nodes_by_region(self, name: str) -> np.ndarray | None:
        return self.point_sets.get(name)

    def get_region_names(self) -> list[str]:
        return sorted(self.point_sets)

    def get_connectivity_per_type(self) -> dict[int, np.ndarray]:
        return {0: self.El_dict["hexahedron"]["connectivity"]}

    def get_etype_id_array(self) -> np.ndarray:
        return np.zeros(self.NELM, dtype=np.int32)

    def compute_centroids(self) -> np.ndarray:
        conn = self.El_dict["hexahedron"]["connectivity"]
        return self.XYZnp[conn].mean(axis=1)

    def build_domain_manager(
        self, mat_id_array: np.ndarray, phys_id_array: np.ndarray, **kwargs: Any
    ) -> Any:
        from tifem.Mesh.DomainManager import DomainManager

        self.domain_manager = DomainManager(
            conn_per_type=self.get_connectivity_per_type(),
            etype_id=self.get_etype_id_array(),
            mat_id=mat_id_array,
            phys_id=phys_id_array,
            centroids=self.compute_centroids(),
            nnodes=self.Nnodes,
            **kwargs,
        )
        self.domain_manager.build_domains()
        self.domain_manager.validate_all()
        return self.domain_manager


def hex8_box(
    shape: tuple[int, int, int],
    lengths: tuple[float, float, float],
    faces: dict[str, str],
) -> InMemoryHex8Mesh:
    """Structured HEX8 box on ``[0, lx] x [0, ly] x [0, lz]``.

    ``faces`` maps a node-set name to a face spec ``"<axis><-|+>"``, e.g.
    ``{"bottom": "z-", "top": "z+"}``.
    """
    nx, ny, nz = shape
    xs, ys, zs = (np.linspace(0.0, length, n + 1) for length, n in zip(lengths, shape))
    points = np.array([[x, y, z] for z in zs for y in ys for x in xs], dtype=np.float64)

    hexes = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                n0 = i + j * (nx + 1) + k * (nx + 1) * (ny + 1)
                n3 = n0 + (nx + 1)
                n4 = n0 + (nx + 1) * (ny + 1)
                n7 = n4 + (nx + 1)
                hexes.append([n0, n0 + 1, n3 + 1, n3, n4, n4 + 1, n7 + 1, n7])

    tol = 1.0e-10 * max(lengths)
    point_sets = {}
    for name, spec in faces.items():
        axis = _AXIS[spec[0]]
        coord = points[:, axis]
        if spec[1] == "-":
            point_sets[name] = np.flatnonzero(coord < tol)
        else:
            point_sets[name] = np.flatnonzero(coord > lengths[axis] - tol)
    return InMemoryHex8Mesh(points, np.asarray(hexes), point_sets)


def gtn_throat_column(
    nz: int = 4, cross: float = 0.25e-3, length: float = 1.0e-3
) -> InMemoryHex8Mesh:
    """1 x 1 x nz column carrying the round-bar demo region tags (quarter symmetry)."""
    return hex8_box(
        (1, 1, nz),
        (cross, cross, length),
        {"sym_x": "x-", "sym_y": "y-", "fixed_end": "z-", "loaded_end": "z+"},
    )
