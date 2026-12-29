"""Opt-in wall-clock timers for tipf runs: steps, halo exchanges and the slab solves.

Set ``NW_TIPF_TIMING=1`` (not a config key) to switch them on. With the variable unset every
timer is ``None`` and the timed code paths take one ``is None`` branch each: no clock read,
no device synchronisation, nothing recorded.

Device kernels run asynchronously on CUDA, so a timer synchronises the device (``ti.sync()``)
when a timed region starts and when it ends. The region then holds exactly the work issued
inside it, and earlier kernels are not charged to it. These extra synchronisations make a
timed run slightly slower than an untimed one; compare timed runs with timed runs.

What is recorded, read by :meth:`tipf.Sim_managers.unified_manager.UnifiedSimManager.timings`
and written into the x-slab rank record (``parallel_rank<r>.json``, key ``timings``):

- ``steps``: per-step wall seconds of the manager's step loop (the first step includes the
  kernel compilation), and the linear iterations each step reported;
- ``exchange``: per phase of :class:`tipf.parallel.slab.SlabHaloExchange` (``post`` for a
  started exchange, ``complete`` for finishing it, ``refresh`` for a blocking one), the
  seconds and the number of calls;
- ``imex`` (x-slab ``imex_fd``): the operator's ``applications`` counter, solves and linear
  iterations, and the seconds of the whole solve, of the stencil kernels of every
  application (``matvec``, the halo exchange excluded), of the operand exchanges and of the
  global reductions (``reductions``; see :class:`TimedReductions`);
- ``implicit`` (x-slab ``implicit_fd``): Newton and Krylov iterations, residual evaluations,
  and the seconds of the whole Newton solve (its halo refreshes included, which ``exchange``
  lists too) and of the global reductions of the step; with the linearly implicit KKS
  concentration update also ``concentration``: the operator's ``applications``, its stencil
  kernels (``matvec``) and the exchanges of its operand and of ``D_eff``.
"""

from __future__ import annotations

import os
import statistics
import time
from collections.abc import Callable, Mapping
from typing import Any

TIMING_ENV = "NW_TIPF_TIMING"
"""Environment variable that switches the timers on (``1``, ``true``, ``yes`` or ``on``)."""

_TRUE = frozenset({"1", "true", "yes", "on"})


def timing_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether :data:`TIMING_ENV` asks for timers."""
    env = os.environ if environ is None else environ
    return env.get(TIMING_ENV, "").strip().lower() in _TRUE


def _device_sync() -> None:
    import taichi as ti

    ti.sync()


class PhaseTimer:
    """Seconds and call counts per named phase, with a device sync around each region.

    Use :meth:`begin` and :meth:`end` around the region; ``sync`` replaces ``ti.sync`` (tests
    pass a no-op or a recorder).
    """

    def __init__(self, sync: Callable[[], None] | None = None) -> None:
        self._sync = _device_sync if sync is None else sync
        self._phases: dict[str, list[float]] = {}

    def begin(self) -> float:
        """Synchronise the device and return the start time."""
        self._sync()
        return time.perf_counter()

    def end(self, phase: str, started: float, count: int = 1) -> float:
        """Synchronise the device and charge the time since ``started`` to ``phase``."""
        self._sync()
        seconds = time.perf_counter() - started
        self.add(phase, seconds, count)
        return seconds

    def add(self, phase: str, seconds: float, count: int = 1) -> None:
        entry = self._phases.setdefault(phase, [0.0, 0])
        entry[0] += float(seconds)
        entry[1] += int(count)

    def reset(self) -> None:
        self._phases.clear()

    def seconds(self, phase: str) -> float:
        return self._phases.get(phase, [0.0, 0])[0]

    def count(self, phase: str) -> int:
        return int(self._phases.get(phase, [0.0, 0])[1])

    def as_dict(self) -> dict[str, dict[str, float]]:
        """``{phase: {"seconds": s, "count": n}}`` in phase-name order."""
        return {
            name: {"seconds": entry[0], "count": int(entry[1])}
            for name, entry in sorted(self._phases.items())
        }


class StepTimer:
    """Per-step wall seconds of a step loop, and the linear iterations each step reported."""

    def __init__(self, sync: Callable[[], None] | None = None) -> None:
        self._timer = PhaseTimer(sync)
        self.seconds: list[float] = []
        self.linear_iters: list[int | None] = []

    def time_step(self, step: Callable[[int], Any], index: int) -> Any:
        """Run ``step(index)`` between two device syncs and record its wall time."""
        started = self._timer.begin()
        result = step(index)
        self.seconds.append(self._timer.end("step", started))
        iters = getattr(result, "linear_iters", None)
        self.linear_iters.append(None if iters is None else int(iters))
        return result

    def summary(self) -> dict[str, Any]:
        """Count, total, first step, and the mean and median of the steps after the first."""
        steady = self.seconds[1:]
        iters = [n for n in self.linear_iters if n is not None]
        return {
            "count": len(self.seconds),
            "total_seconds": sum(self.seconds),
            "first_seconds": self.seconds[0] if self.seconds else None,
            "steady_mean_seconds": statistics.fmean(steady) if steady else None,
            "steady_median_seconds": statistics.median(steady) if steady else None,
            "seconds": list(self.seconds),
            "linear_iters": list(self.linear_iters) if iters else None,
            "linear_iters_total": sum(iters) if iters else None,
        }


def new_phase_timer() -> PhaseTimer | None:
    """A :class:`PhaseTimer` when :data:`TIMING_ENV` is set, else ``None``."""
    return PhaseTimer() if timing_enabled() else None


def new_step_timer() -> StepTimer | None:
    """A :class:`StepTimer` when :data:`TIMING_ENV` is set, else ``None``."""
    return StepTimer() if timing_enabled() else None


class TimedReductions:
    """A reduction provider that charges each collective call to ``timer`` (phase
    ``reductions``) and forwards it to ``provider``.

    Implements the ``tisolvers.utils.collective.ReductionProvider`` methods structurally, and
    the device route when ``provider`` has it. A host reduction takes values that the solver has
    already read back, so its time is the host communication and needs no device sync. A
    reduction on the device is timed between two syncs, which an untimed run does not make.
    """

    def __init__(self, provider: Any, timer: PhaseTimer) -> None:
        self._provider = provider
        self._timer = timer
        probe = getattr(provider, "reduces_on_device", None)
        self._on_device = probe is not None and bool(probe())

    def _timed(self, name: str, *args: Any) -> Any:
        if self._on_device and name in ("reduce_lanes", "reduce_scalars"):
            begun = self._timer.begin()
            getattr(self._provider, name)(*args)
            self._timer.end("reductions", begun)
            return None
        started = time.perf_counter()
        result = getattr(self._provider, name)(*args)
        self._timer.add("reductions", time.perf_counter() - started)
        return result

    def world_size(self) -> int:
        return self._provider.world_size()

    def sum_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        return self._timed("sum_floats", values)

    def max_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        return self._timed("max_floats", values)

    def min_floats(self, values: tuple[float, ...]) -> tuple[float, ...]:
        return self._timed("min_floats", values)

    def or_bits(self, value: int) -> int:
        return self._timed("or_bits", value)

    def reduce_lanes(self, field: Any, lanes: int, op: str) -> None:
        return self._timed("reduce_lanes", field, lanes, op)

    def reduces_on_device(self) -> bool:
        return self._on_device

    def reduce_scalars(self, fields: tuple[Any, ...], op: str) -> None:
        return self._timed("reduce_scalars", fields, op)


__all__ = [
    "TIMING_ENV",
    "PhaseTimer",
    "StepTimer",
    "TimedReductions",
    "new_phase_timer",
    "new_step_timer",
    "timing_enabled",
]
