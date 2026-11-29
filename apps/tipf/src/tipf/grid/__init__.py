"""Uniform-grid containers :class:`grid_2D` / :class:`grid_3D` and the BC-aware
neighbor index maps :class:`NeighborMap2D` / :class:`NeighborMap3D`.

Stencil math lives in :mod:`tipf.stencils`; the grids carry none.
"""

from tipf.grid.neighbor_map import NeighborMap2D, NeighborMap3D
from tipf.grid.uniform_grid import grid_2D, grid_3D

__all__ = ["NeighborMap2D", "NeighborMap3D", "grid_2D", "grid_3D"]
