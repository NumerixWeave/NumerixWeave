"""Uniform-grid containers :class:`grid_2D` / :class:`grid_3D`, one rank's x-slab
:class:`SlabGrid`, and the BC-aware neighbor index maps :class:`NeighborMap2D` /
:class:`NeighborMap3D`.

Stencil math lives in :mod:`tipf.stencils`; the grids carry none.
"""

from tipf.grid.neighbor_map import NeighborMap2D, NeighborMap3D
from tipf.grid.slab_grid import SlabGrid, is_slab_grid
from tipf.grid.uniform_grid import grid_2D, grid_3D

__all__ = ["NeighborMap2D", "NeighborMap3D", "SlabGrid", "grid_2D", "grid_3D", "is_slab_grid"]
