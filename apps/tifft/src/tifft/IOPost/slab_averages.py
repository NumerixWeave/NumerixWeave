"""Volume averages over the whole grid of fields that hold one x slab per rank."""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import numpy as np
import taichi as ti

__all__ = ["SlabAverages"]


@ti.data_oriented
class SlabAverages:
    """The averages of :class:`tifft.IOPost.output.Output` for a grid shared by several ranks.

    Both methods are collectives and return the same bits on every rank. The per-step histories
    and the file writers of ``Output`` have no counterpart here.

    Args:
        slab: the :class:`tifft.domains.slab_state.SlabState` of the run.
    """

    def __init__(self, slab):
        self._slab = slab
        nx, ny, nz = slab.dims
        self._voxels = nx * ny * nz

    def __getattr__(self, name):
        if name.startswith("_"):  # Taichi and Python probe objects for private names
            raise AttributeError(name)
        raise NotImplementedError(f"the SimData output ({name}) is not available on x slabs")

    @ti.kernel
    def _tensor_sum(self, tensor: ti.template()) -> ti.types.matrix(3, 3, ti.f64):
        total = ti.Matrix.zero(ti.f64, 3, 3)
        for I in ti.grouped(tensor):
            total += ti.cast(tensor[I], ti.f64)
        return total

    @ti.kernel
    def _scalar_sum(self, scalar: ti.template()) -> ti.f64:
        total = ti.f64(0.0)
        for I in ti.grouped(scalar):
            total += ti.cast(scalar[I], ti.f64)
        return total

    def homogenize_tensor(self, tensor) -> np.ndarray:
        """The volume average of a 3x3 tensor field."""
        local = self._tensor_sum(tensor)
        total = self._slab.sum(*(local[i, j] for i in range(3) for j in range(3)))
        return np.array(total).reshape(3, 3) / self._voxels

    def homogenize_scalar(self, scalar) -> float:
        """The volume average of a scalar field."""
        return self._slab.sum(self._scalar_sum(scalar))[0] / self._voxels
