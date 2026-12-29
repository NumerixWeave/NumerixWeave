"""The global Fourier mode of a spectral storage index.

A symbol belongs to a mode of the global grid. On one rank the arrays hold the modes in their own
order, so index and mode agree. On x slabs the spectrum is stored transposed (see
:mod:`tifft.Math.distributed_fft`), and a kernel that takes its loop index for the mode computes
the symbol of another mode without any error.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import taichi as ti

__all__ = ["SpectralModes"]


@ti.data_oriented
class SpectralModes:
    """Maps the storage index ``(a, b, c)`` of a spectral field to the global mode ``(x, y, z)``.

    Args:
        y_begin: ``None`` for storage in mode order. Otherwise the storage is ``(y, z, x)`` and
            holds the global y modes from ``y_begin`` on.
    """

    def __init__(self, y_begin: int | None = None):
        self.transposed = y_begin is not None
        self.y_begin = int(y_begin or 0)

    @ti.func
    def mode(self, a: ti.i32, b: ti.i32, c: ti.i32):
        x, y, z = a, b, c
        if ti.static(self.transposed):
            x, y, z = c, self.y_begin + a, b
        return x, y, z
