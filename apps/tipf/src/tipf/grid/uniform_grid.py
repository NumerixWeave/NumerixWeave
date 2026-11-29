"""Uniform Cartesian grids :class:`grid_2D` and :class:`grid_3D` built from the legacy flat dict.

``dx = space_step / length_factor`` is dimensionless; ``d_size`` is the point count per
axis (``domain / space_step + 1``) and ``nx``/``ny``/``nz`` the last indices. Grids
allocate but never fill their neighbor maps and carry no stencil math.
"""

import taichi as ti

from tipf.grid.neighbor_map import NeighborMap2D, NeighborMap3D


@ti.data_oriented
class grid_3D:
    """3-D uniform grid geometry plus an unfilled primary neighbor map."""

    def __init__(self, dictionary):
        self.dx = dictionary["space_step"] / dictionary["length_factor"]
        self.d_size = tuple(
            round(domain / dictionary["space_step"] + 1) for domain in dictionary["physical_domain"]
        )
        self.nx = self.d_size[0] - 1
        self.ny = self.d_size[1] - 1
        self.nz = self.d_size[2] - 1
        self.stencil = dictionary["stencil"]

        self._neighbor_map = self.allocate_neighbor_map()

    @property
    def primary_neighbor_map(self):
        """Reusable primary neighbor-map storage owned by this grid."""
        return self._neighbor_map

    def allocate_neighbor_map(self):
        """Allocate an unfilled map for a field whose topology differs from ``phis``."""
        return NeighborMap3D(self.d_size, self.stencil)


@ti.data_oriented
class grid_2D:
    """2-D uniform grid geometry plus an unfilled primary neighbor map."""

    def __init__(self, dictionary):
        self.dx = dictionary["space_step"] / dictionary["length_factor"]
        self.d_size = tuple(
            round(domain / dictionary["space_step"] + 1) for domain in dictionary["physical_domain"]
        )
        self.nx = self.d_size[0] - 1
        self.ny = self.d_size[1] - 1
        self.stencil = dictionary["stencil"]

        self._neighbor_map = self.allocate_neighbor_map()

    @property
    def primary_neighbor_map(self):
        """Reusable primary neighbor-map storage owned by this grid."""
        return self._neighbor_map

    def allocate_neighbor_map(self):
        """Allocate an unfilled map for a field whose topology differs from ``phis``."""
        return NeighborMap2D(self.d_size, self.stencil)
