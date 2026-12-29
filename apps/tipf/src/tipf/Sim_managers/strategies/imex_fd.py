"""IMEX-FD strategy (``solver.kind: imex_fd``) wrapping :class:`tipf.integrators.IMEXIntegrator`.

Advances one scalar φ; the stiff diffusion is solved implicitly by tisolvers, the local
forcing is explicit. Built by ``StrategyFactory`` from a model's ``imex_split()``.
"""

from collections.abc import Callable
from typing import Any

import taichi as ti

from tipf.bcs.runtime import BoundBoundaryPlan
from tipf.integrators import IMEXIntegrator
from tipf.integrators.imex import default_imex_rtol
from tipf.Sim_managers.strategies.base import StepResult, Strategy


class ImexFDStrategy(Strategy):
    """``imex_fd`` strategy advancing a scalar φ with :class:`IMEXIntegrator`.

    ``stiff_coeff`` is ``M·C``; the per-step Helmholtz coefficient is ``dt·stiff_coeff``.
    ``rate_callback(state)`` returns the explicit forcing ``M·[R(φ) + A(φ)]`` (``None``:
    pure implicit diffusion). ``state_sync`` copies the solve state into the physical field
    after every step. ``physical_state``, if given, must be ``boundary_plan.fields[field_name]``,
    requires ``state_sync``, and is what the viz dump writes. ``self.bc`` is the uniform
    policy code or the per-face ``FieldBCConfig``. ``tol=None`` takes the dtype default
    (f64 1e-8, f32 1e-5; see :func:`tipf.integrators.imex.default_imex_rtol`).

    An x-slab run passes ``context`` (the :class:`tidist.DistributedContext`) and
    ``step_boundary`` (:class:`tipf.parallel.slab.SlabStepBoundary`); ``boundary_plan`` is
    then compiled on the rank's slab and the step runs
    :class:`tipf.parallel.imex.SlabIMEXIntegrator`. A non-converged solve does not raise on
    its own: the state and the physical field stay at ``uⁿ``, the solve's status and
    iteration count go into the step status, and the collective check that ends the step
    raises the same ``RuntimeError`` on every rank (it also raises when the ranks disagree on
    either number). Dumps go to the shard writer as device fields. ``check_halos``
    (``parallel.check_halos``) puts the operand exchange in check mode and needs ``context``.
    """

    def __init__(
        self,
        *,
        state: Any,
        dims: tuple[int, ...],
        dx: float,
        dt: float,
        stiff_coeff: float,
        boundary_plan: BoundBoundaryPlan,
        field_name: str = "phis",
        rate_callback: Callable[[Any], Any] | None = None,
        state_sync: Callable[[], None] | None = None,
        physical_state: Any | None = None,
        linear: str = "minres",
        tol: float | None = None,
        maxiter: int = 500,
        output_managers: tuple[Any, ...] | None = None,
        dtype=ti.f64,
        context: Any | None = None,
        step_boundary: Any | None = None,
        check_halos: bool = False,
    ) -> None:
        dt = float(dt)
        if dt <= 0.0:
            raise ValueError(f"ImexFDStrategy requires dt > 0; got {dt}.")
        if state_sync is not None and not callable(state_sync):
            raise TypeError(
                "ImexFDStrategy state_sync must be a zero-argument callable "
                f"(the device-side physical-state sync hook); got {type(state_sync).__name__}."
            )
        if physical_state is not None and state_sync is None:
            raise ValueError(
                "ImexFDStrategy physical_state requires a state_sync hook: "
                "outputs serialize the physical field AFTER the device-side "
                "sync, and without one every dump would carry a stale value. "
                "Pass the model's state_sync callback, or omit physical_state "
                "when the solve state IS the physical state."
            )
        if step_boundary is not None and context is None:
            raise ValueError("ImexFDStrategy step_boundary needs the distributed context.")
        if check_halos and context is None:
            raise ValueError(
                "ImexFDStrategy check_halos needs the distributed context: a serial run has "
                "no operand exchange to check."
            )
        rtol = float(tol) if tol is not None else default_imex_rtol(dtype)
        if context is None:
            self._integrator: Any = IMEXIntegrator(
                dims,
                dx,
                stiff_coeff=stiff_coeff,
                boundary_plan=boundary_plan,
                field_name=field_name,
                solver=linear,
                rtol=rtol,
                maxiter=int(maxiter),
                dtype=dtype,
            )
        else:
            from tipf.parallel.imex import SlabIMEXIntegrator

            if tuple(int(n) for n in dims) != tuple(int(n) for n in state.shape):
                raise ValueError(f"dims {tuple(dims)} do not match the state {state.shape}.")
            self._integrator = SlabIMEXIntegrator(
                context,
                dx,
                stiff_coeff=stiff_coeff,
                boundary_plan=boundary_plan,
                field_name=field_name,
                solver=linear,
                rtol=rtol,
                maxiter=int(maxiter),
                dtype=dtype,
                raise_on_nonconvergence=step_boundary is None,
                check_halos=check_halos,
            )
        if physical_state is not None:
            bound_field = boundary_plan.fields[field_name]
            if physical_state is not bound_field:
                raise ValueError(
                    f"ImexFDStrategy physical_state is not boundary_plan's bound "
                    f"{field_name!r} field: outputs would serialize a field the "
                    "boundary runtime never synchronizes or writes back, producing "
                    "a self-consistent-looking but wrong dump. Pass "
                    f"physical_state=boundary_plan.fields[{field_name!r}] (the "
                    "model field the plan was bound to), or omit physical_state."
                )
        self.bc = self._integrator.bc
        self._field_name = str(field_name)
        self._state = state
        self._dt = dt
        self._rate_callback = rate_callback
        self._state_sync = state_sync
        self._physical_state = physical_state
        self._output_managers = output_managers or ()
        self._step_boundary = step_boundary
        #: Diagnostics of the most recent step (None before the first).
        self.last_result = None

    @property
    def integrator(self) -> Any:
        """The serial :class:`IMEXIntegrator` or, on an x-slab, the slab integrator."""
        return self._integrator

    def step(self, step_index: int) -> StepResult:
        """Advance φ by one IMEX step, sync the physical field, then dump output if due.

        The dump is keyed by ``field_name`` with shape ``(nx, ny[, nz], 1)``.
        """
        self._integrator.step(self._state, self._rate_callback, self._dt)
        res = self._integrator.last_result
        # Sync before any consumer (viz dump, handoff, comparison) can observe the state. A
        # failed slab solve left the state at u^n; the step boundary below raises for it.
        if self._state_sync is not None and res.converged:
            self._state_sync()
        self.last_result = res
        if self._step_boundary is not None:
            self._step_boundary.record_linear_solve(res)
            self._step_boundary.check(step_index)
        t = (step_index + 1) * self._dt
        sr = res.to_step_result(step_index, t)

        if self._output_managers:
            viz_manager = self._output_managers[0]
            if viz_manager is not None and viz_manager.should_dump(step_index, t):
                dump_source = (
                    self._physical_state if self._physical_state is not None else self._state
                )
                if not getattr(viz_manager, "accepts_device_fields", False):
                    dump_source = dump_source.to_numpy()
                viz_manager.dump(step=step_index, t=t, fields={self._field_name: dump_source})
        return sr

    def restart_fields(self) -> dict[str, Any]:
        """The solution of the last solve, where the next solve starts from it."""
        start = self._integrator.solve_start
        return {} if start is None else {"imex_x": start}

    def exchange_bytes(self) -> dict[str, dict[str, int]]:
        """Bytes per operand exchange of an x-slab run; empty for a serial run."""
        exchange_bytes = getattr(self._integrator, "exchange_bytes", None)
        return exchange_bytes() if callable(exchange_bytes) else {}

    def timings(self) -> dict[str, Any]:
        """``{"imex": ...}`` from the slab integrator's timers; empty when timing is off or
        the run is serial (:mod:`tipf.parallel.timing`)."""
        timings = getattr(self._integrator, "timings", None)
        recorded = timings() if callable(timings) else None
        return {"imex": recorded} if recorded is not None else {}

    def allocation_records(self) -> list[dict[str, Any]]:
        """Allocation records of the slab integrator's buffers; empty for a serial run."""
        records = getattr(self._integrator, "allocation_records", None)
        return records() if callable(records) else []


__all__ = ["ImexFDStrategy"]
