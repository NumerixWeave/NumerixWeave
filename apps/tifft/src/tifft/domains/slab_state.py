"""Voxel state of a grid cut into x slabs, one slab per rank.

:class:`SlabState` ties the geometry of the slab transform to the state containers:

- :meth:`SlabState.domain_manager` partitions this rank's voxels while the material ids and
  :class:`~tifft.domains.GlobalMaterialFacts` stay those of the whole grid;
- ``SimData(..., dims=<whole grid>, slab=slab)`` allocates every voxel field with the exact
  extents of the slab, without ghost planes or padding, and its two symbol fields on the
  transposed half spectrum;
- :meth:`SlabState.sum` and :meth:`SlabState.max` reduce what a rank can only see in part, for
  numbers that are on the host. What a kernel wrote is reduced in its field, before the host reads
  it: :meth:`SlabState.reduce_lanes` and :meth:`SlabState.reduce_scalars`;
- :meth:`SlabState.space` gives a solver of tisolvers its inner products over all ranks.

Everything that can fail on one rank alone is built through :meth:`SlabState.build`, so that the
others raise as well instead of waiting in the next exchange.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, TypeVar

import numpy as np

from tifft.domains.material_domain_manager import MaterialDomainManager
from tifft.Math.distributed_fft import SlabSpectrum
from tifft.Operators.spectral_modes import SpectralModes

__all__ = ["SlabState", "SlabStateError"]

T = TypeVar("T")


def _value(same: Any) -> Any:
    return same() if callable(same) else same


class SlabStateError(RuntimeError):
    """State could not be built on some rank, or the ranks differ. Raised on every rank."""


class SlabState:
    """The x slab of this rank.

    Args:
        context: the :class:`tidist.DistributedContext`; one rank works too.
        dims: the whole grid, the same on every rank.
        check: carry the sequence word of ``parallel.check_exchanges`` in the exchanges between
            neighbour slabs.

    Raises:
        SlabStateError: there are more ranks than x planes or y modes. A Taichi field cannot be
            empty, so every rank needs one of each.
    """

    def __init__(self, context: Any, dims: tuple[int, int, int], *, check: bool = False) -> None:
        self.geometry = SlabSpectrum(tuple(dims), context.size, context.rank)
        if context.size > min(self.geometry.dims[:2]):
            raise SlabStateError(
                f"{context.size} ranks need at least as many x planes and y modes; the grid is "
                f"{self.geometry.dims}"
            )
        self.modes = SpectralModes(y_begin=self.geometry.y_range[0])
        self.context = context
        self.check = bool(check)
        self._transport = context.transport
        self._reductions = context.reductions

    @property
    def rank(self) -> int:
        return self.context.rank

    @property
    def size(self) -> int:
        return self.context.size

    @property
    def dims(self) -> tuple[int, int, int]:
        """The whole grid."""
        return self.geometry.dims

    @property
    def local_dims(self) -> tuple[int, int, int]:
        """Extents of the voxel fields on this rank."""
        return self.geometry.real_shape(1)[1:]

    @property
    def spectral_dims(self) -> tuple[int, int, int]:
        """Extents ``(y, z, x)`` of the symbol fields on this rank."""
        return self.geometry.spectral_shape(1)[1:-1]

    def sum(self, *values: float) -> tuple[float, ...]:
        """Element-wise sum over the ranks. Collective."""
        return self._reductions.sum_floats(tuple(float(v) for v in values))

    def max(self, *values: float) -> tuple[float, ...]:
        """Element-wise maximum over the ranks; NaN wins. Collective."""
        return self._reductions.max_floats(tuple(float(v) for v in values))

    def reduce_lanes(self, field: Any, lanes: int, op: str) -> None:
        """Reduce the first ``lanes`` entries of a 1-D field over the ranks with ``op``, ``sum`` or
        ``max`` (NaN wins), in place. Collective.

        On a device transport the values stay on the device, so an iteration uses this and not
        :meth:`sum` or :meth:`max`.
        """
        self._reductions.reduce_lanes(field, lanes, op)

    def reduce_scalars(self, fields: tuple[Any, ...], op: str) -> None:
        """:meth:`reduce_lanes` for 0-D fields of one dtype, in one collective."""
        self._reductions.reduce_scalars(fields, op)

    def space(self, layout: Any, dtype: Any, name: str, *, owned: int | None = None) -> Any:
        """The inner products of one solver over all ranks. Allocates; no collective.

        ``owned`` is for a compact 1-D layout: only its first ``owned`` entries count, which leaves
        out the unused one of a rank without a dof. A voxel field has no ghosts and counts whole.
        """
        from tisolvers.utils.collective import CollectiveSpace

        bounds = None if owned is None else ((0, owned),)
        return CollectiveSpace(layout, bounds, self._reductions, dtype=dtype, name=name)

    def gather(self, what: str, factory: Callable[[], T], *, same: Any = None) -> list[T]:
        """``factory()`` of every rank in rank order, for small values. Collective.

        Raises like :meth:`build`, with the same rules for ``factory`` and ``same``.
        """
        return self._agree(what, lambda: (factory(), _value(same)), share=True)[1]

    def build(self, what: str, factory: Callable[[], T], *, same: Any = None) -> T:
        """Return ``factory()``, or raise on every rank if it raised on any. Collective.

        ``factory`` must not communicate: a rank that fails inside it would leave the others in
        that exchange. ``same`` is a small value that every rank must pass alike, for example a
        coefficient of the whole grid; a difference raises on every rank too. Pass a function that
        returns the value where making it can fail.
        """
        return self._build(what, lambda: (factory(), _value(same)))

    def domain_manager(
        self, phases: np.ndarray, materials: list[Any], ti_type: Any
    ) -> MaterialDomainManager:
        """The material domains and DOF maps of this slab. Collective.

        Args:
            phases: material ids of the whole grid, built by every rank. The ranks compare a
                hash, because a generated microstructure can differ between them.
            materials: the material configs, also compared.
        """

        def make() -> tuple[MaterialDomainManager, str]:
            if tuple(phases.shape) != self.dims:
                raise ValueError(f"phases have the shape {phases.shape}, the grid is {self.dims}")
            digest = hashlib.sha256(np.ascontiguousarray(phases, dtype=np.int64).tobytes())
            digest.update(repr(materials).encode())
            manager = MaterialDomainManager(
                phases, materials, ti_type, x_range=self.geometry.x_range
            )
            manager.build_domains()
            manager.build_pff_dof_map()
            manager.build_plastic_dof_map()
            return manager, digest.hexdigest()

        return self._build("the material domains", make)

    def _build(self, what: str, factory: Callable[[], tuple[T, Any]]) -> T:
        return self._agree(what, factory, share=False)[0]

    def _agree(
        self, what: str, factory: Callable[[], tuple[T, Any]], *, share: bool
    ) -> tuple[T, list[T]]:
        cause: Exception | None = None
        built, key = None, None
        try:
            built, key = factory()
        except Exception as exc:
            cause = exc
        error = None if cause is None else f"{type(cause).__name__}: {cause}"
        value = built if share else None
        gathered = self._transport.allgather_object((error, (what, self.dims, key), value))
        failed = [f"rank {r}: {e}" for r, (e, *_) in enumerate(gathered) if e is not None]
        if failed:
            raise SlabStateError(f"{what} could not be built: {'; '.join(failed)}") from cause
        if any(k != gathered[0][1] for _, k, _ in gathered):
            odd = [r for r, (_, k, _) in enumerate(gathered) if k != gathered[0][1]]
            raise SlabStateError(f"{what}: the input of ranks {odd} differs from that of rank 0")
        return built, [v for *_, v in gathered]  # type: ignore[return-value]
