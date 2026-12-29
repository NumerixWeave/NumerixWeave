import logging

import numpy as np
import taichi as ti

from tifem.Mesh.Mesh_base import MeshClass_base

logger = logging.getLogger(__name__)


@ti.data_oriented
class MeshClass_Cyl(MeshClass_base):
    """Cylinder mesh: top/bottom surfaces found by z-extremes, plus their face connectivity.

    ``factor`` scales coordinates (default 1e-3, mm -> m); ``keys`` are the surface labels.
    """

    def __init__(self, mesh_path, factor=1e-3, dim=3, keys=None):
        if keys is None:
            keys = ["top", "bottom"]
        self.keys = keys
        # face_connectivity: {key: (n_faces, nodes_per_face)}, filled by _extract_face_connectivity.
        self.face_connectivity = {}
        # Base class reads the mesh (XYZnp, El_dict, NELM, Nnodes, ...).
        super().__init__(mesh_path, factor=factor, dim=dim)
        self._identify_surfaces_by_z()
        self._build_bc_node_fields()

    def _identify_surfaces_by_z(self):
        """Identify top/bottom surfaces by z-coordinate extremes."""
        for key in self.keys:
            if key == "top":
                z_val = np.max(self.XYZnp[:, 2])
            else:
                z_val = np.min(self.XYZnp[:, 2])
            tol = 1e-6
            nodes = np.where(np.abs(self.XYZnp[:, 2] - z_val) < tol)[0]
            self.surfaces[key] = nodes

    def _extract_face_connectivity(self, mesh):
        """Assign the mesh's surface (non-3-D) cell blocks to "top"/"bottom" by face-centroid z."""
        surface_cells = []
        for c in mesh.cells:
            if c.type not in self.supported_elements:
                surface_cells.append(c.data.astype(np.int32))

        if not surface_cells:
            logger.debug("No surface cells found in mesh; face_connectivity empty.")
            return

        z_max = np.max(self.XYZnp[:, 2])
        z_min = np.min(self.XYZnp[:, 2])
        tol = 1e-6

        for block in surface_cells:
            # block shape: (n_faces, nodes_per_face)
            centroids_z = self.XYZnp[block, 2].mean(axis=1)
            top_mask = np.abs(centroids_z - z_max) < tol
            bot_mask = np.abs(centroids_z - z_min) < tol

            if "top" in self.keys and np.any(top_mask):
                top_faces = block[top_mask]
                if "top" in self.face_connectivity:
                    self.face_connectivity["top"] = np.vstack(
                        [self.face_connectivity["top"], top_faces]
                    )
                else:
                    self.face_connectivity["top"] = top_faces

            if "bottom" in self.keys and np.any(bot_mask):
                bot_faces = block[bot_mask]
                if "bottom" in self.face_connectivity:
                    self.face_connectivity["bottom"] = np.vstack(
                        [self.face_connectivity["bottom"], bot_faces]
                    )
                else:
                    self.face_connectivity["bottom"] = bot_faces

        for key in self.keys:
            if key in self.face_connectivity:
                logger.info(f"Face connectivity '{key}': {self.face_connectivity[key].shape}")

    def read_mesh(self, mesh_path, factor):
        """Read mesh via base class, then extract surface face connectivity."""
        from tifem.Mesh.mesh_files import read_mesh_file

        mesh = read_mesh_file(mesh_path)
        # MeshClass_base.read_mesh reads the file itself; this copy only supplies the face blocks.
        super().read_mesh(mesh_path, factor)
        self._extract_face_connectivity(mesh)

    def _build_bc_node_fields(self):
        """Allocate and populate Taichi fields for BC node indices."""
        if len(self.keys) > 1:
            max_len = max(len(self.surfaces[key]) for key in self.keys)
            logger.debug(f"max_len of BC nodes: {max_len}")
            self.BC_nodes = ti.field(dtype=ti.i32, shape=(len(self.keys), max_len))
            logger.debug(f"BC_nodes shape: {self.BC_nodes.shape}")
            self.populate_BC_nodes()
        else:
            nodes = self.surfaces[self.keys[0]]
            self.BC_nodes = ti.field(dtype=ti.i32, shape=(len(nodes),))
            self.BC_nodes.from_numpy(nodes.astype(np.int32))

    def populate_BC_nodes(self):
        """Populate BC_nodes field from surfaces dict (plain Python, no ti.static)."""
        if len(self.keys) > 1:
            for i, key in enumerate(self.keys):
                nodes = self.surfaces[key]
                for j in range(len(nodes)):
                    self.BC_nodes[i, j] = nodes[j]
        else:
            self.BC_nodes.from_numpy(self.surfaces[self.keys[0]].astype(np.int32))
