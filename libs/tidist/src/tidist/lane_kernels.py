"""Taichi kernels that copy the lanes of a reduction between fields and transport buffers.

:class:`tidist.reductions.CommReductions` calls them around a device allreduce, so that the lanes
of a Taichi field never pass through the host. ``buffer`` is what a kernel takes for a buffer of the
transport: a Torch tensor, a Taichi ndarray or a NumPy array, with the dtype of the field.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import taichi as ti

__all__ = ["load_lanes", "load_scalars", "store_lanes", "store_scalars"]


@ti.kernel
def load_lanes(
    buffer: ti.types.ndarray(ndim=1), field: ti.template(), begin: ti.i32, count: ti.i32
):
    """``buffer[k] = field[begin + k]`` for ``k < count``."""
    for k in range(count):
        buffer[k] = field[begin + k]


@ti.kernel
def store_lanes(
    field: ti.template(), buffer: ti.types.ndarray(ndim=1), begin: ti.i32, count: ti.i32
):
    """``field[begin + k] = buffer[k]`` for ``k < count``."""
    for k in range(count):
        field[begin + k] = buffer[k]


@ti.kernel
def load_scalars(buffer: ti.types.ndarray(ndim=1), fields: ti.template()):
    """``buffer[k] = fields[k][None]`` for a tuple of 0-d fields."""
    for k, field in ti.static(enumerate(fields)):
        buffer[k] = field[None]


@ti.kernel
def store_scalars(fields: ti.template(), buffer: ti.types.ndarray(ndim=1)):
    """``fields[k][None] = buffer[k]`` for a tuple of 0-d fields."""
    for k, field in ti.static(enumerate(fields)):
        field[None] = buffer[k]
