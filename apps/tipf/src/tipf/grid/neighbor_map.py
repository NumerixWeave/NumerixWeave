"""Neighbor index storage for uniform grids: :class:`NeighborMap2D`, :class:`NeighborMap3D`.

Each holds a ``ti.Struct.field`` with a ``stencil``-wide index vector per axis; stencils
read ``f[nmap[I].x[s], nmap[I].y[s]]`` with ``s = m`` the centre (``m = (stencil-1)/2``).
The uniform periodic/Neumann fills serve the integrator operators; field-specific
policies are compiled by :mod:`tipf.bcs.neighbor_builder`.
"""

import taichi as ti


@ti.data_oriented
class NeighborMap2D:
    """2-D neighbor-index field over ``d_size`` with uniform periodic and Neumann fills."""

    def __init__(self, d_size, stencil):
        self.d_size = d_size
        self.stencil = stencil
        self.nx = d_size[0] - 1
        self.ny = d_size[1] - 1
        self.field = ti.Struct.field(
            {
                "x": ti.types.vector(stencil, ti.int32),
                "y": ti.types.vector(stencil, ti.int32),
            },
            shape=d_size,
        )

    # Wraps to the opposite face.
    @ti.func
    def set_neighbors_periodic(self):
        for i, j in self.field:
            m = int((self.stencil - 1) / 2)
            for s in range(self.stencil):
                x_neighbors = i - (m - s)
                y_neighbors = j - (m - s)
                x_neighbors = x_neighbors % self.d_size[0]
                y_neighbors = y_neighbors % self.d_size[1]
                self.field[i, j].x[s] = x_neighbors
                self.field[i, j].y[s] = y_neighbors

    # Homogeneous Neumann: clamps to the boundary cell.
    @ti.func
    def set_neighbors_newman(self):
        for i, j in self.field:
            m = int((self.stencil - 1) / 2)
            for s in range(self.stencil):
                x_neighbors = i - (m - s)
                y_neighbors = j - (m - s)
                x_neighbors = ti.min(ti.max(x_neighbors, 0), self.nx)
                y_neighbors = ti.min(ti.max(y_neighbors, 0), self.ny)
                self.field[i, j].x[s] = x_neighbors
                self.field[i, j].y[s] = y_neighbors


@ti.data_oriented
class NeighborMap3D:
    """3-D neighbor-index field over ``d_size``; only the uniform periodic fill lives here."""

    def __init__(self, d_size, stencil):
        self.d_size = d_size
        self.stencil = stencil
        self.nx = d_size[0] - 1
        self.ny = d_size[1] - 1
        self.nz = d_size[2] - 1
        self.field = ti.Struct.field(
            {
                "x": ti.types.vector(stencil, ti.int32),
                "y": ti.types.vector(stencil, ti.int32),
                "z": ti.types.vector(stencil, ti.int32),
            },
            shape=d_size,
        )

    @ti.func
    def set_neighbors_periodic(self):
        for i, j, k in self.field:
            m = int((self.stencil - 1) / 2)
            for s in range(self.stencil):
                x_neighbors = i - (m - s)
                y_neighbors = j - (m - s)
                z_neighbors = k - (m - s)
                x_neighbors = x_neighbors % self.d_size[0]
                y_neighbors = y_neighbors % self.d_size[1]
                z_neighbors = z_neighbors % self.d_size[2]
                self.field[i, j, k].x[s] = x_neighbors
                self.field[i, j, k].y[s] = y_neighbors
                self.field[i, j, k].z[s] = z_neighbors
