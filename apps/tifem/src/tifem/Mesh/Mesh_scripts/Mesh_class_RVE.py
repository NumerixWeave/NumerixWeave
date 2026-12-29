"""RVE mesh reader: ``MeshClass_RVE`` (``read_mesh_file``, boundary sets "Surface_<n>_<direction>")."""

import numpy as np
import taichi as ti

from tifem.Mesh.mesh_files import read_mesh_file


@ti.data_oriented
class MeshClass_RVE:
    """Read an RVE mesh; ``surfaces`` maps bottom/top/left/right/front/back to face cells."""

    def __init__(self, mesh_path, factor=None, dim=3):
        factor = [] if factor is None else factor
        self.float_ti = ti.lang.impl.default_cfg().default_fp
        self.read_mesh(mesh_path, factor)

    def read_mesh(self, mesh_path, factor):
        directions = ["bottom", "top", "left", "right", "front", "back"]
        mesh = read_mesh_file(mesh_path)
        element_types = list(mesh.cells_dict.keys())
        print("element types:")
        print(element_types)
        sets_dict = list(mesh.cell_sets_dict.keys())
        print(sets_dict)
        print("number of 3d elements in the mesh:")
        print(mesh.cells[-1].data.shape[0])
        self.NELM = mesh.cells[-1].data.shape[0]
        self.nverts = mesh.cells[-1].data.shape[1]
        self.Nnodes = mesh.points.shape[0]
        print("number of defined surfaces")
        print(len(mesh.cells) - 1)
        self.nFaces = len(mesh.cells) - 1
        # Surface cell sets are named "Surface_<n>_<direction>"; map direction -> n.
        surface_indices = {}
        for direction in directions:
            for set_name in sets_dict:
                if direction in set_name and "Surface_" in set_name:
                    parts = set_name.split("_")
                    dir_index = next((i for i, part in enumerate(parts) if part == direction), -1)
                    if dir_index > 0:
                        try:
                            surface_num = int(parts[dir_index - 1])
                            surface_indices[direction] = surface_num
                            print(f"Found surface {surface_num} for direction {direction}")
                        except ValueError:
                            print(f"Could not parse surface number for {set_name}")
        self.ICONnp = mesh.cells[-1].data.astype(np.int32)
        self.XYZnp = mesh.points.astype(np.float64)
        if factor:
            self.XYZnp = self.XYZnp * factor
        self.surfaces = {}
        for key in surface_indices:
            surface_num = surface_indices[key] - 1
            nodes = mesh.cells[surface_num].data
            self.surfaces[key] = nodes
