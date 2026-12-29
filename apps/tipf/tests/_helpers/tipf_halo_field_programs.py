"""Rank programs for the slab halo exchange of named fields (:class:`SlabHaloExchange`).

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children and must
stay importable by module name. Each rank fills the owned planes of two fields from a global
array given by the test, marks its ghost and padding planes with a sentinel, exchanges, and
returns its whole storage, so the test can check every plane against NumPy slices of the
global array.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SENTINEL = -7.0
#: Added to the owned planes of the split-refreshed field after its exchange was posted.
SHIFT = 1000.0


def _grid(ctx: Any, shape: tuple[int, ...], periodic: bool) -> Any:
    from tidist.partition import SlabPartition
    from tipf.grid import SlabGrid

    dictionary = {
        "space_step": 1.0,
        "length_factor": 1.0,
        "physical_domain": tuple(float(n - 1) for n in shape),
        "stencil": 3,
    }
    partition = SlabPartition(tuple(shape), ctx.size, axis=0, halo=1, periodic=periodic)
    return SlabGrid(dictionary, partition, ctx.rank)


def _storage(grid: Any, global_values: np.ndarray) -> np.ndarray:
    """The rank's storage array: owned planes from ``global_values``, the rest the sentinel."""
    shape = (*grid.d_size, *global_values.shape[len(grid.d_size) :])
    out = np.full(shape, SENTINEL, dtype=global_values.dtype)
    lo, hi = grid.owned_storage
    out[lo:hi] = global_values[grid.owned_start : grid.owned_stop]
    return out


class _DirectSchedules:
    """The exchange of :class:`SlabHaloExchange` on schedules built directly by
    ``ctx.schedules.slab``, one per field: the reference the bound fields are held to."""

    def __init__(self, ctx: Any, grid: Any, fields: dict[str, Any], periodic: bool) -> None:
        from tidist import pack
        from tidist.partition import SlabPartition

        self._fields = fields
        self._schedules = {}
        self.refreshes = 0
        base = grid.partition
        for name in sorted(fields):
            field = fields[name]
            trailing = tuple(field.shape)[len(base.shape) :]
            partition = SlabPartition(
                (*base.shape, *trailing), base.size, axis=0, halo=base.halo, periodic=periodic
            )
            self._schedules[name] = ctx.schedules.slab(
                partition,
                components=pack.component_shape(field),
                dtype=pack.field_dtype(field),
                label=name,
            )

    def start(self, name: str) -> None:
        self._schedules[name].start(self._fields[name])

    def refresh(self, name: str) -> None:
        schedule = self._schedules[name]
        if schedule.in_flight:
            schedule.finish()
        else:
            schedule.refresh(self._fields[name])
        self.refreshes += 1

    def in_flight(self) -> tuple[str, ...]:
        return tuple(n for n in sorted(self._schedules) if self._schedules[n].in_flight)

    def bytes_per_refresh(self) -> dict[str, dict[str, int]]:
        result = {}
        for name, schedule in self._schedules.items():
            itemsize = np.dtype(schedule.plan.dtype).itemsize
            passes = schedule.plan.passes["refresh"]
            result[name] = {
                "sent": sum(t.elements for t in passes.sends) * itemsize,
                "received": sum(t.elements for t in passes.recvs) * itemsize,
            }
        return result

    def distributed_field(self, name: str) -> None:
        return None


def rank_halo_fields(
    ctx: Any,
    shape: tuple[int, ...],
    periodic: bool,
    scalar: np.ndarray,
    vector: np.ndarray,
    bound: bool,
    check: bool,
    bind_periodic: bool | None = None,
) -> dict[str, Any]:
    """Refresh a scalar field and split-refresh a 2-vector field with a trailing axis.

    ``scalar`` has the global grid shape; ``vector`` the global grid shape plus a trailing
    axis of 3 and a component axis of 2. ``bound`` exchanges both through
    :class:`SlabHaloExchange` (tidist distributed fields), otherwise through schedules built
    directly (``check`` must then be false). ``bind_periodic`` overrides the x topology both
    are exchanged under (a deliberately wrong topology).
    """
    import taichi as ti

    from tipf.parallel.slab import SlabHaloExchange

    grid = _grid(ctx, shape, periodic)
    a = ti.field(ti.f64, shape=grid.d_size)
    b = ti.Vector.field(2, ti.f64, shape=(*grid.d_size, vector.shape[len(shape)]))
    a.from_numpy(_storage(grid, scalar))
    b.from_numpy(_storage(grid, vector))
    topology = periodic if bind_periodic is None else bind_periodic
    faces = ("periodic",) * 2 if topology else ("neumann",) * 2
    if bound:
        exchange: Any = SlabHaloExchange(
            ctx,
            grid,
            {"a": a, "b": b},
            {"a": faces, "b": faces},
            check=check,
            depths={"a": 1, "b": 1},
        )
    else:
        exchange = _DirectSchedules(ctx, grid, {"a": a, "b": b}, topology)
    exchange.refresh("a")
    exchange.start("b")
    in_flight = exchange.in_flight()
    lo, hi = grid.owned_storage
    shifted = b.to_numpy()
    shifted[lo:hi] += SHIFT
    b.from_numpy(shifted)
    exchange.refresh("b")
    counters = {}
    for name in ("a", "b"):
        field = exchange.distributed_field(name)
        counters[name] = None if field is None else field.counters()
    return {
        "rank": ctx.rank,
        "owned": (grid.owned_start, grid.owned_stop),
        "storage_owned": grid.owned_storage,
        "a": a.to_numpy(),
        "b": b.to_numpy(),
        "in_flight": in_flight,
        "refreshes": exchange.refreshes,
        "bytes": exchange.bytes_per_refresh(),
        "counters": counters,
        "records": [
            {k: r[k] for k in ("label", "kind", "check", "staging_bytes", "peers")}
            for r in ctx.schedules.records()
        ],
    }


def rank_bad_depths(ctx: Any, depths: dict[str, Any]) -> dict[str, Any]:
    """Build a :class:`SlabHaloExchange` with ``depths`` on every rank; report the error and
    the schedules built meanwhile."""
    import taichi as ti

    from tipf.parallel.slab import SlabHaloExchange

    grid = _grid(ctx, (8, 5), False)
    a = ti.field(ti.f64, shape=grid.d_size)
    before = len(ctx.schedules.records())
    error = None
    try:
        SlabHaloExchange(ctx, grid, {"a": a}, {"a": ("neumann",) * 2}, depths=depths)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    return {"error": error, "schedules": len(ctx.schedules.records()) - before}


def rank_repeated_start(ctx: Any) -> dict[str, Any]:
    """In check mode, start a field's exchange twice: the second start must be refused before
    it poisons anything; the first exchange then completes as usual."""
    import taichi as ti

    import tipf.parallel.slab as slab

    grid = _grid(ctx, (8, 5), True)
    a = ti.field(ti.f64, shape=grid.d_size)
    a.fill(1.0)
    exchange = slab.SlabHaloExchange(ctx, grid, {"a": a}, {"a": ("periodic",) * 2}, check=True)
    original = slab.poison_ghost_planes
    calls = []

    def counted(field: Any, g: Any) -> None:
        calls.append(1)
        original(field, g)

    slab.poison_ghost_planes = counted
    try:
        exchange.start("a")
        poisons_after_first = len(calls)
        error = None
        try:
            exchange.start("a")
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        poisons_after_second = len(calls)
        exchange.refresh("a")
    finally:
        slab.poison_ghost_planes = original
    values = a.to_numpy()
    lo, hi = grid.owned_storage
    return {
        "error": error,
        "poisons": (poisons_after_first, poisons_after_second),
        "ghosts": [float(values[lo - 1].min()), float(values[hi].min())],
        "in_flight": exchange.in_flight(),
    }


__all__ = ["SENTINEL", "SHIFT", "rank_bad_depths", "rank_halo_fields", "rank_repeated_start"]
