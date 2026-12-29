"""Real-to-complex Fourier transform of a periodic grid cut into x slabs, one per rank.

Layouts
    The grid is ``(Nx, Ny, Nz)`` and ``nh = Nz // 2 + 1``. All storage is C-ordered with a leading
    channel axis; complex numbers are stored as (real, imaginary) pairs on a trailing axis.

    ============ =========================== ====================================================
    Storage      Shape on one rank           Holds
    ============ =========================== ====================================================
    ``real``     ``[C, nx, Ny, Nz]``         the rank's x planes of the real field
    ``mixed``    ``[C, nx, Ny, nh, 2]``      transformed in z (half spectrum) and y
    ``spectrum`` ``[C, ny, nh, Nx, 2]``      transformed in all axes, the rank's y modes
    ============ =========================== ====================================================

    Between ``mixed`` and ``spectrum`` the grid is redistributed
    (:mod:`tidist.redistribution`), so that every rank holds complete x lines. Entry
    ``(j, k, i)`` of ``spectrum`` is the global mode ``(i, y0 + j, k)``
    (:meth:`SlabSpectrum.global_mode`): the storage index is not the mode. A rank may hold no
    planes on either axis.

Conventions
    The forward transform has the sign -1 and the coefficients of ``numpy.fft.rfftn``. Both
    transforms are unnormalised; the caller multiplies once by :attr:`DistributedFFT.inverse_scale`.
    Inside the half spectrum only the planes ``kz = 0`` and, for even ``Nz``, ``kz = Nz / 2`` hold
    both members of a conjugate pair, and the partner may be on another rank.

    ``inverse`` expects the spectrum of a real field, so the pairs on those planes must be
    conjugate up to rounding. For other input the result depends on the local transforms: NumPy
    drops the imaginary parts that cannot belong to a real field, cuFFT leaves the result
    undefined.

    ``forward`` consumes ``real`` and ``mixed``; ``inverse`` consumes ``spectrum`` and ``mixed``. What
    is left in them is undefined.

Spectral actions
    :meth:`~DistributedFFT.forward` and :meth:`~DistributedFFT.inverse` run only inside
    :meth:`~DistributedFFT.action`, which spans everything from the first forward transform to the
    end of the last inverse one, the multiplication by the symbol included. A rank that fails
    anywhere in between leaves its peers waiting in the next exchange, where no status check
    reaches them, and repeating the action would pair its messages with the wrong ones. Such a
    failure ends the job.

The local transforms are behind :class:`SlabTransforms`. :class:`NumpySlabTransforms` runs them
on the host, :class:`tifft.Math.cufft_slabs.CufftSlabTransforms` on the GPU. A rank that cannot
build the requested ones raises; none falls back to others.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from tidist.layout import INT32_MAX, LayoutLimitError
from tidist.redistribution import BoxLayout
from tidist.status import abort_entered_exchange

__all__ = [
    "DistributedFFT",
    "DistributedFFTError",
    "NumpySlabTransforms",
    "SlabSpectrum",
    "SlabTransforms",
]

_COMPLEX = {np.dtype(np.float32): np.complex64, np.dtype(np.float64): np.complex128}


class DistributedFFTError(RuntimeError):
    """The transform could not be built (the same message on every rank) or was misused."""


@dataclass(frozen=True)
class SlabSpectrum:
    """Where the points and modes of the grid ``dims`` live when ``size`` ranks share it.

    x planes and y modes are split independently; the first ranks hold one more where the extent
    does not divide.
    """

    dims: tuple[int, int, int]
    size: int
    rank: int
    nh: int = field(init=False)
    mixed_layout: BoxLayout = field(init=False)
    spectral_layout: BoxLayout = field(init=False)

    dc_rank = 0
    """The rank that holds mode (0, 0, 0)."""
    origin_rank = 0
    """The rank that holds the grid point (0, 0, 0)."""

    def __post_init__(self) -> None:
        dims = tuple(int(n) for n in self.dims)
        if len(dims) != 3 or any(n < 1 for n in dims):
            raise ValueError(f"dims must be three positive extents, got {self.dims!r}")
        if not 0 <= self.rank < self.size:
            raise ValueError(f"rank {self.rank} is outside [0, {self.size})")
        nh = dims[2] // 2 + 1
        half = (dims[0], dims[1], nh)
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "nh", nh)
        object.__setattr__(self, "mixed_layout", BoxLayout.slabs(half, self.size, axis=0))
        object.__setattr__(
            self,
            "spectral_layout",
            BoxLayout.slabs(half, self.size, axis=1, order=(1, 2, 0)),
        )

    @property
    def x_range(self) -> tuple[int, int]:
        """Global x planes ``[begin, end)`` of this rank."""
        return self.mixed_layout.boxes[self.rank][0]

    @property
    def y_range(self) -> tuple[int, int]:
        """Global y modes ``[begin, end)`` of this rank."""
        return self.spectral_layout.boxes[self.rank][1]

    @property
    def inverse_scale(self) -> float:
        """``1 / (Nx Ny Nz)`` of the global grid, to be applied once per round trip."""
        return 1.0 / math.prod(self.dims)

    def real_shape(self, channels: int) -> tuple[int, ...]:
        """Shape of ``real`` on this rank."""
        begin, end = self.x_range
        return (channels, end - begin, self.dims[1], self.dims[2])

    def mixed_shape(self, channels: int) -> tuple[int, ...]:
        """Shape of ``mixed`` on this rank."""
        return (channels, *self.mixed_layout.storage_shape(self.rank), 2)

    def spectral_shape(self, channels: int) -> tuple[int, ...]:
        """Shape of ``spectrum`` on this rank."""
        return (channels, *self.spectral_layout.storage_shape(self.rank), 2)

    def global_mode(self, j: int, k: int, i: int) -> tuple[int, int, int]:
        """The mode ``(x, y, z)`` of the local spectral entry ``(j, k, i)``."""
        return i, self.y_range[0] + j, k

    def locate_mode(self, x: int, y: int, z: int) -> tuple[int, tuple[int, int, int], bool]:
        """``(rank, (j, k, i), conjugate)`` of a mode of the full lattice.

        Modes past the half spectrum are represented by the conjugate of their partner
        ``(-x, -y, -z)``; ``conjugate`` is then true.
        """
        nx, ny, nz = self.dims
        if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
            raise ValueError(f"mode {(x, y, z)} is outside the lattice {self.dims}")
        conjugate = z >= self.nh
        if conjugate:
            x, y, z = -x % nx, -y % ny, nz - z
        owner = self.spectral_layout.owner((x, y, z))
        return owner, (y - self.spectral_layout.boxes[owner][1][0], z, x), conjugate

    def plane_weight(self, k: int) -> int:
        """How often plane ``kz = k`` counts in a sum over the full spectrum: 1 for the planes that
        hold both members of a conjugate pair, 2 for the others."""
        if not 0 <= k < self.nh:
            raise ValueError(f"plane {k} is outside [0, {self.nh})")
        return 1 if k == 0 or 2 * k == self.dims[2] else 2

    def check_limits(self, channels: int) -> None:
        """Refuse storages with more elements than int32 kernel indices reach.

        The test uses rank 0, which holds the most planes on both axes, so every rank gets the
        same answer.

        Raises:
            LayoutLimitError: naming the storage.
        """
        largest = SlabSpectrum(self.dims, self.size, 0)
        for name, shape in (
            ("real", largest.real_shape(channels)),
            ("mixed", largest.mixed_shape(channels)),
            ("spectrum", largest.spectral_shape(channels)),
        ):
            if math.prod(shape) > INT32_MAX:
                raise LayoutLimitError(
                    "flat_elements", math.prod(shape), f"{name} of shape {shape}"
                )


class SlabTransforms(ABC):
    """The storages of one rank and the transforms that need no communication.

    Both directions are unnormalised, with the sign -1 forward and +1 inverse. Every method works
    on channels ``[0, channels)`` and leaves the others alone. ``real``, ``mixed`` and ``spectrum``
    have the shapes of :class:`SlabSpectrum`; a storage without points may be ``None``.
    """

    name: str
    real: Any
    mixed: Any
    spectrum: Any

    @abstractmethod
    def forward_yz(self, channels: int) -> None:
        """``real`` to ``mixed``: real-to-complex in z, complex in y."""

    @abstractmethod
    def forward_x(self, channels: int) -> None:
        """``spectrum`` in place: complex in x."""

    @abstractmethod
    def inverse_x(self, channels: int) -> None:
        """``spectrum`` in place: complex in x."""

    @abstractmethod
    def inverse_yz(self, channels: int) -> None:
        """``mixed`` to ``real``: complex in y, complex-to-real in z."""

    @abstractmethod
    def poison(self, storage: str, channels: int) -> None:
        """Fill the named storage with NaN, so that reading undefined data shows."""

    def close(self) -> None:  # noqa: B027 -- optional: only device backends hold plans
        """Release plans and buffers. Idempotent."""


TransformFactory = Callable[[SlabSpectrum, int, np.dtype], SlabTransforms]
"""Builds the local transforms from the geometry, the channel count and the real dtype."""


class NumpySlabTransforms(SlabTransforms):
    """Local transforms with ``numpy.fft`` on host arrays; the reference for other backends."""

    name = "numpy"

    def __init__(self, geometry: SlabSpectrum, channels: int, dtype: np.dtype) -> None:
        self._nz = geometry.dims[2]
        self._complex = _COMPLEX[np.dtype(dtype)]
        self.real = np.zeros(geometry.real_shape(channels), dtype=dtype)
        self.mixed = np.zeros(geometry.mixed_shape(channels), dtype=dtype)
        self.spectrum = np.zeros(geometry.spectral_shape(channels), dtype=dtype)

    def _view(self, pairs: np.ndarray, channels: int) -> np.ndarray:
        """The (real, imaginary) pairs as complex numbers on the same memory."""
        return pairs[:channels].view(self._complex)[..., 0]

    # numpy.fft refuses arrays without elements, so a rank without planes returns first.
    # norm="forward" puts the scale on the forward transform and leaves the inverse without one.

    def forward_yz(self, channels: int) -> None:
        if self.real.size:
            lines = np.fft.rfft(self.real[:channels], axis=3)
            self._view(self.mixed, channels)[...] = np.fft.fft(lines, axis=2)

    def forward_x(self, channels: int) -> None:
        if self.spectrum.size:
            lines = self._view(self.spectrum, channels)
            lines[...] = np.fft.fft(lines, axis=3)

    def inverse_x(self, channels: int) -> None:
        if self.spectrum.size:
            lines = self._view(self.spectrum, channels)
            lines[...] = np.fft.ifft(lines, axis=3, norm="forward")

    def inverse_yz(self, channels: int) -> None:
        if self.real.size:
            lines = np.fft.ifft(self._view(self.mixed, channels), axis=2, norm="forward")
            # Without n the length would come back even for an odd Nz.
            self.real[:channels] = np.fft.irfft(lines, n=self._nz, axis=3, norm="forward")

    def poison(self, storage: str, channels: int) -> None:
        getattr(self, storage)[:channels] = np.nan


class DistributedFFT:
    """The transform of up to ``channels`` real fields on the x slabs of a distributed context.

    The caller writes ``real``, calls :meth:`forward`, multiplies ``spectrum`` by its symbol, calls
    :meth:`inverse` and reads ``real``::

        with fft.action():
            fft.forward()
            ...  # multiply fft.spectrum
            fft.inverse()
        # multiply fft.real by fft.inverse_scale once

    One object serves every action of a run: ``channels`` is what is allocated, and each call
    names how many it uses.

    Args:
        context: the :class:`tidist.DistributedContext`; one rank works too.
        dims: the global grid.
        channels: channels to allocate.
        dtype: float32 or float64.
        transforms: builds the local transforms.
        check: send a sequence word with every message and fill storages with NaN when their
            contents become undefined.
        max_staging_elements: bound of one staging buffer of the redistribution.
        timeout: seconds for the collectives of the construction.
        label: name used in records and messages.

    Raises:
        DistributedFFTError: on every rank alike, when any rank refuses its arguments, cannot
            build its local transforms, or differs from the others.
        tidist.redistribution.RedistributionError: likewise, from the redistribution.
    """

    def __init__(
        self,
        context: Any,
        dims: tuple[int, int, int],
        *,
        channels: int,
        dtype: Any = np.float64,
        transforms: TransformFactory = NumpySlabTransforms,
        check: bool = False,
        max_staging_elements: int = INT32_MAX,
        timeout: float | None = None,
        label: str = "tifft_slab_fft",
    ) -> None:
        self._transport = context.transport
        self._label = label
        self._check = bool(check)
        self._calls = {"forward": 0, "inverse": 0}
        self._in_action = False
        self._on_enter: Callable[[], None] | None = None
        self._local: SlabTransforms | None = None
        self._redistribution: Any = None
        self._bound: Any = None

        cause: Exception | None = None
        same: tuple[Any, ...] = ()
        try:
            self.geometry = SlabSpectrum(tuple(dims), context.size, context.rank)
            self.channels = _channel_count(channels)
            self.dtype = np.dtype(dtype)
            if self.dtype not in _COMPLEX:
                raise ValueError(f"dtype must be float32 or float64, got {self.dtype}")
            self.geometry.check_limits(self.channels)
            self._local = transforms(self.geometry, self.channels, self.dtype)
            same = (self.geometry.dims, self.channels, self.dtype.str, self._local.name)
        except Exception as exc:
            cause = exc
        try:
            self._agree(cause, same, timeout)
            self._redistribution = context.schedules.redistribution(
                self.geometry.mixed_layout,
                self.geometry.spectral_layout,
                lead=self.channels,
                trail=2,
                dtype=self.dtype,
                check=self._check,
                max_staging_elements=max_staging_elements,
                timeout=timeout,
                label=label,
            )
            self._bound = self._redistribution.bind(
                self._local.mixed, self._local.spectrum, timeout=timeout
            )
        except BaseException:
            self.close()
            raise

    def _agree(self, cause: Exception | None, same: tuple[Any, ...], timeout: float | None) -> None:
        error = None if cause is None else f"{type(cause).__name__}: {cause}"
        gathered = self._transport.allgather_object((error, same), timeout)
        failed = [f"rank {r}: {e}" for r, (e, _) in enumerate(gathered) if e is not None]
        if failed:
            raise DistributedFFTError(
                f"{self._label} could not be built: {'; '.join(failed)}"
            ) from cause
        if any(s != gathered[0][1] for _, s in gathered):
            detail = "; ".join(f"rank {r}: {s}" for r, (_, s) in enumerate(gathered))
            raise DistributedFFTError(
                f"{self._label}: the ranks differ in dims, channels, dtype or local transforms "
                f"({detail})"
            )

    # -- description ----------------------------------------------------------------------------

    @property
    def real(self) -> Any:
        """The real storage, ``[C, nx, Ny, Nz]``."""
        return self._open().real

    @property
    def spectrum(self) -> Any:
        """The spectral storage, ``[C, ny, nh, Nx, 2]``."""
        return self._open().spectrum

    @property
    def inverse_scale(self) -> float:
        """The factor the caller applies once per round trip."""
        return self.geometry.inverse_scale

    @property
    def backend(self) -> str:
        """Name of the local transforms."""
        return self._open().name

    @property
    def fence(self) -> dict[str, str] | None:
        """How the local transforms are ordered with Taichi's kernels; ``None`` on the host."""
        mode = getattr(self._open(), "fence_mode", None)
        if mode is None:
            return None
        return {"fence_mode": mode, "fence_reason": self._open().fence_reason}

    def counters(self) -> dict[str, Any]:
        """Transforms run, and the traffic of :meth:`BoundRedistribution.counters
        <tidist.redistribution.BoundRedistribution.counters>`."""
        self._open()
        return {**self._calls, "redistribution": self._bound.counters()}

    # -- use ------------------------------------------------------------------------------------

    @contextmanager
    def action(self, on_enter: Callable[[], None] | None = None) -> Iterator[DistributedFFT]:
        """One spectral action, from before its first transform until after its last.

        On several ranks an exception inside ends the job (see the module docstring); on one rank
        it is raised.

        Args:
            on_enter: for an action promised to a :class:`tidist.status.StepStatus`: called once,
                right before the first exchange, to clear the promise
                (``lambda: status.enter(record)``). An exception before that point is raised
                instead of ending the job, and ``status.boundary()`` repeats the action. The
                repeated action is entered without ``on_enter``, since the status has dropped the
                promise by then.
        """
        self._open()
        if self._in_action:
            raise DistributedFFTError(f"{self._label}: an action is already running")
        self._in_action = True
        self._on_enter = on_enter
        try:
            yield self
        except BaseException:
            if self._on_enter is not None:  # no exchange entered: the promise still stands
                raise
            abort_entered_exchange(self._transport, f"spectral action of {self._label}")
        finally:
            self._in_action = False
            self._on_enter = None

    def forward(self, channels: int | None = None) -> None:
        """``real`` to ``spectrum`` for channels ``[0, channels)``; consumes ``real``.

        Every rank passes the same ``channels``; ``None`` is all of them.
        """
        local, used = self._start("forward", channels)
        local.forward_yz(used)
        self._enter()
        self._bound.forward(used)
        local.forward_x(used)
        self._finish("forward", ("real", "mixed"), used)

    def inverse(self, channels: int | None = None) -> None:
        """``spectrum`` to ``real`` for channels ``[0, channels)``, without the scale; consumes
        ``spectrum``."""
        local, used = self._start("inverse", channels)
        local.inverse_x(used)
        self._enter()
        self._bound.inverse(used)
        local.inverse_yz(used)
        self._finish("inverse", ("spectrum", "mixed"), used)

    def close(self) -> None:
        """Release the local transforms and the staging buffers. Idempotent."""
        redistribution, self._redistribution = self._redistribution, None
        local, self._local = self._local, None
        self._bound = None
        try:
            if local is not None:  # first: a device backend waits here for the last unpacking
                local.close()
        finally:
            if redistribution is not None:
                redistribution.close()

    def _open(self) -> SlabTransforms:
        if self._local is None:
            raise DistributedFFTError(f"{self._label} is closed")
        return self._local

    def _start(self, direction: str, channels: int | None) -> tuple[SlabTransforms, int]:
        local = self._open()
        if not self._in_action:
            raise DistributedFFTError(f"{self._label}: {direction} runs only inside action()")
        used = self.channels if channels is None else _channel_count(channels)
        if used > self.channels:
            raise ValueError(f"channels must be in [1, {self.channels}], got {used}")
        return local, used

    def _enter(self) -> None:
        on_enter, self._on_enter = self._on_enter, None
        if on_enter is not None:
            on_enter()

    def _finish(self, direction: str, consumed: tuple[str, ...], used: int) -> None:
        self._calls[direction] += 1
        if self._check:
            for storage in consumed:
                self._local.poison(storage, used)


def _channel_count(channels: Any) -> int:
    if isinstance(channels, bool) or not isinstance(channels, (int, np.integer)) or channels < 1:
        raise ValueError(f"channels must be a positive int, got {channels!r}")
    return int(channels)
