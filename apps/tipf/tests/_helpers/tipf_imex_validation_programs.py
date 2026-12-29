"""Rank programs for the argument checks of the slab IMEX integrator, which must come before
any allocation and any collective schedule build."""

from __future__ import annotations

from typing import Any


class AllocationCounter:
    """Counts ``ti.field`` and ``ti.ndarray`` calls while active (restores both on exit)."""

    def __enter__(self) -> AllocationCounter:
        import taichi as ti

        self.calls = 0
        self._ti = ti
        self._saved = (ti.field, ti.ndarray)
        field, ndarray = self._saved

        def counted_field(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return field(*args, **kwargs)

        def counted_ndarray(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return ndarray(*args, **kwargs)

        ti.field, ti.ndarray = counted_field, counted_ndarray
        return self

    def __exit__(self, *exc: Any) -> None:
        self._ti.field, self._ti.ndarray = self._saved


def rank_bad_slab_arguments(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    """Build a slab IMEX integrator with ``arguments`` overriding valid ones on every rank;
    report the error, the fields allocated and the schedules built meanwhile.

    The entry ``basis_limit``, when given, replaces the index range a Krylov basis may use, so
    a small grid can exceed it."""
    from tipf_imex_slab_programs import slab_setup

    from tipf.parallel import slab
    from tipf.parallel.imex import SlabIMEXIntegrator

    faces = {
        "x_min": ("neumann", None),
        "x_max": ("neumann", None),
        "y_min": ("periodic", None),
        "y_max": ("periodic", None),
    }
    _, bound, _ = slab_setup(ctx, (7, 5), faces)
    records = len(ctx.schedules.records())
    kwargs = {"stiff_coeff": 0.5, "boundary_plan": bound, **arguments}
    limit = slab._INT32_MAX
    slab._INT32_MAX = kwargs.pop("basis_limit", limit)
    error = None
    with AllocationCounter() as counter:
        try:
            SlabIMEXIntegrator(ctx, 1.0, **kwargs)
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            slab._INT32_MAX = limit
    return {
        "error": error,
        "allocations": counter.calls,
        "schedules": len(ctx.schedules.records()) - records,
    }


class _Untimed:
    """An operand exchange without a timer that forwards refreshes."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.refreshes = 0

    def refresh(self, name: str) -> None:
        self._inner.refresh(name)
        self.refreshes += 1


def rank_timings_with_replaced_exchange(ctx: Any) -> dict[str, Any]:
    """With timing on, replace the operator's exchange by one without a timer, step once and
    read the timings."""
    import os

    import numpy as np
    from tipf_imex_slab_programs import slab_setup

    from tipf.parallel.imex import SlabIMEXIntegrator
    from tipf.parallel.timing import TIMING_ENV

    os.environ[TIMING_ENV] = "1"
    faces = {
        "x_min": ("neumann", None),
        "x_max": ("neumann", None),
        "y_min": ("periodic", None),
        "y_max": ("periodic", None),
    }
    _, bound, state = slab_setup(ctx, (7, 5), faces)
    state.from_numpy(np.full(tuple(state.shape), 0.5))
    integrator = SlabIMEXIntegrator(ctx, 1.0, stiff_coeff=0.5, boundary_plan=bound)
    operator = integrator.operator
    operator._exchange = _Untimed(operator._exchange)
    integrator.step(state, None, 0.1)
    timings = integrator.timings()
    return {
        "exchange": timings["exchange"],
        "applications": timings["applications"],
        "refreshes": operator.exchange.refreshes,
    }


__all__ = ["AllocationCounter", "rank_bad_slab_arguments", "rank_timings_with_replaced_exchange"]
