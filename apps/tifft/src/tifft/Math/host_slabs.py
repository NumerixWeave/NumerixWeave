"""Local transforms of the slab-distributed FFT in NumPy, on Taichi fields.

For runs without a GPU. The Taichi kernels of a spectral action read and write the same kind of
storage as with :class:`tifft.Math.cufft_slabs.CufftSlabTransforms`; every transform copies its
channels to the host and back.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

from typing import Any

import numpy as np
import taichi as ti

from tifft.Math.distributed_fft import NumpySlabTransforms, SlabSpectrum, SlabTransforms

__all__ = ["HostFieldSlabTransforms"]

_TAICHI = {np.dtype(np.float32): ti.f32, np.dtype(np.float64): ti.f64}


@ti.kernel
def _to_host(values: ti.types.ndarray(), field: ti.template(), channels: ti.i32):
    for I in ti.grouped(field):
        if I[0] < channels:
            values[I] = field[I]


@ti.kernel
def _to_field(field: ti.template(), values: ti.types.ndarray(), channels: ti.i32):
    for I in ti.grouped(field):
        if I[0] < channels:
            field[I] = values[I]


class HostFieldSlabTransforms(SlabTransforms):
    """:class:`~tifft.Math.distributed_fft.NumpySlabTransforms` with scalar Taichi fields as storage.

    A storage without points is ``None``, because a Taichi field cannot be empty.
    """

    name = "numpy_on_fields"

    def __init__(self, geometry: SlabSpectrum, channels: int, dtype: Any) -> None:
        self._host: Any = NumpySlabTransforms(geometry, channels, dtype)
        self._trees: list[Any] = []
        self.real, self.mixed, self.spectrum = (
            self._field(getattr(self._host, name)) for name in ("real", "mixed", "spectrum")
        )

    def _field(self, values: np.ndarray) -> Any:
        if values.size == 0:
            return None
        field = ti.field(_TAICHI[values.dtype])
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(*range(values.ndim)), values.shape).place(field)
        self._trees.append(builder.finalize())
        return field

    def _run(self, method: str, source: str, target: str, channels: int) -> None:
        if getattr(self, source) is None:
            return
        _to_host(getattr(self._host, source), getattr(self, source), channels)
        getattr(self._host, method)(channels)
        _to_field(getattr(self, target), getattr(self._host, target), channels)

    def forward_yz(self, channels: int) -> None:
        self._run("forward_yz", "real", "mixed", channels)

    def forward_x(self, channels: int) -> None:
        self._run("forward_x", "spectrum", "spectrum", channels)

    def inverse_x(self, channels: int) -> None:
        self._run("inverse_x", "spectrum", "spectrum", channels)

    def inverse_yz(self, channels: int) -> None:
        self._run("inverse_yz", "mixed", "real", channels)

    def poison(self, storage: str, channels: int) -> None:
        field = getattr(self, storage)
        if field is not None:
            self._host.poison(storage, channels)
            _to_field(field, getattr(self._host, storage), channels)

    def close(self) -> None:
        """Free the fields and the host copies. Idempotent."""
        while self._trees:
            self._trees.pop().destroy()
        self._host = self.real = self.mixed = self.spectrum = None
