"""One rank's x-slab of a uniform grid: global geometry, padded slab storage.

Three index spaces, kept apart on purpose:

- **global** indices address the whole grid; they enter physics, initial conditions and
  metadata only (``global_size``, ``owned_start``/``owned_stop``);
- **storage** indices subscript the fields of this rank. ``d_size`` is the storage shape:
  along x it is ``ceil(Nx/R) + 2*halo`` on every rank, so every rank compiles the same
  kernels; y and z are not cut;
- **owned** storage planes ``owned_storage = [halo, halo + owned_count)`` are the ones this
  rank updates. Storage plane ``s`` holds global plane ``s - halo + owned_start``. The
  ``halo`` planes on each side are ghosts, filled from the neighbouring rank (or by the
  periodic wrap); the planes past the upper ghost on ranks that own fewer than
  ``ceil(Nx/R)`` planes are unused padding.

The grid carries no stencil math and no communication. Its primary neighbor map has the
storage shape and is filled from the global face policy by
:mod:`tipf.bcs.neighbor_builder`. :meth:`SlabGrid.layout` describes a slab field to
:mod:`tidist` (owned planes, ghosts, padding, topology), for binding it to an exchange.
"""

import math

import numpy as np
import taichi as ti

from tidist import pack
from tipf.grid.neighbor_map import NeighborMap2D, NeighborMap3D

_INT32_MAX = 2**31 - 1


def global_grid_size(dictionary) -> tuple[int, ...]:
    """Point count per axis of the whole grid, as :class:`~tipf.grid.grid_2D` computes it."""
    return tuple(
        round(domain / dictionary["space_step"] + 1) for domain in dictionary["physical_domain"]
    )


@ti.data_oriented
class SlabGrid:
    """2-D or 3-D uniform grid restricted to the x-slab of one rank.

    Parameters
    ----------
    dictionary:
        The legacy flat dict the serial grids read (``space_step``, ``length_factor``,
        ``physical_domain``, ``stencil``).
    partition:
        A :class:`tidist.partition.SlabPartition` over the global grid, cut along axis 0
        with ``halo == (stencil - 1) // 2``.
    rank:
        This rank, ``0 <= rank < partition.size``.

    Raises
    ------
    ValueError
        The partition does not match the global grid, its axis or halo is not the one the
        stencil needs, or the storage of one stencil-wide field would exceed the int32
        index range of Taichi's kernels.
    """

    def __init__(self, dictionary, partition, rank: int):
        self.dx = dictionary["space_step"] / dictionary["length_factor"]
        self.global_size = global_grid_size(dictionary)
        self.stencil = dictionary["stencil"]
        ndim = len(self.global_size)
        if ndim not in (2, 3):
            raise ValueError(f"SlabGrid needs a 2-D or 3-D grid, got {ndim}-D.")
        halo = (int(self.stencil) - 1) // 2
        if tuple(partition.shape) != self.global_size:
            raise ValueError(
                f"slab partition shape {tuple(partition.shape)} does not match the grid "
                f"{self.global_size}."
            )
        if partition.axis != 0 or partition.halo != halo:
            raise ValueError(
                f"tipf slabs are cut along x with {halo} ghost plane(s) per side; got axis "
                f"{partition.axis}, halo {partition.halo}."
            )
        self.partition = partition
        self.rank = int(rank)
        self.size = int(partition.size)
        self.halo = halo
        self.owned_start, self.owned_stop = partition.owned_range(self.rank)
        self.owned_count = self.owned_stop - self.owned_start
        self.owned_storage = (halo, halo + self.owned_count)
        self.d_size = tuple(partition.storage_shape)
        # Global last indices, as on the serial grids; kernels index storage via d_size.
        self.nx = self.global_size[0] - 1
        self.ny = self.global_size[1] - 1
        if ndim == 3:
            self.nz = self.global_size[2] - 1
        # Python ints: no overflow in the check itself.
        widest = math.prod(self.d_size) * max(int(self.stencil), 1)
        if widest > _INT32_MAX:
            raise ValueError(
                f"slab storage {self.d_size} with a {self.stencil}-wide neighbor map has "
                f"{widest} elements, beyond the int32 index range of Taichi kernels; use "
                "more ranks."
            )
        # tidist's own check of the same map, kept beside the one above.
        partition.layout("point", (), np.int32, rank=self.rank).check_stencil_map(int(self.stencil))

        self._neighbor_map = self.allocate_neighbor_map()

    @property
    def ndim(self) -> int:
        return len(self.global_size)

    @property
    def primary_neighbor_map(self):
        """Reusable primary neighbor-map storage owned by this grid."""
        return self._neighbor_map

    def allocate_neighbor_map(self):
        """Allocate an unfilled storage-shaped map for a field whose topology differs."""
        if self.ndim == 2:
            return NeighborMap2D(self.d_size, self.stencil)
        return NeighborMap3D(self.d_size, self.stencil)

    def layout(self, field, *, periodic: bool):
        """The :class:`tidist.layout.SlabLayout` of a slab field on this rank.

        ``field`` has the storage shape, optionally followed by axes that are never cut
        (``D_phi_i`` has one per phase); its components and dtype are taken from it.
        ``periodic`` is the x topology its ghost planes follow.

        Raises:
            ValueError: the field's first axes are not the storage shape.
            tidist.layout.LayoutLimitError: an index or buffer of the field would leave the
                int32 range.
        """
        shape = tuple(field.shape)
        grid_axes = len(self.d_size)
        if shape[:grid_axes] != tuple(self.d_size):
            raise ValueError(
                f"slab field of shape {shape}: its first axes must be the storage shape "
                f"{tuple(self.d_size)}."
            )
        return self.partition.layout(
            "point",
            pack.component_shape(field),
            pack.field_dtype(field),
            topology="periodic" if periodic else "bounded",
            rank=self.rank,
            trailing=shape[grid_axes:],
        )

    def storage_x(self, global_x: int) -> int:
        """Storage plane of an owned global plane.

        Raises:
            ValueError: this rank does not own ``global_x``.
        """
        if not self.owned_start <= global_x < self.owned_stop:
            raise ValueError(
                f"global plane {global_x} is not owned by rank {self.rank} "
                f"([{self.owned_start}, {self.owned_stop}))."
            )
        return global_x - self.owned_start + self.halo


def is_slab_grid(grid) -> bool:
    """Whether ``grid`` is one rank's slab rather than a whole serial grid."""
    return isinstance(grid, SlabGrid)


__all__ = ["SlabGrid", "global_grid_size", "is_slab_grid"]
