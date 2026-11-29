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
        self._integrator = IMEXIntegrator(
            dims,
            dx,
            stiff_coeff=stiff_coeff,
            boundary_plan=boundary_plan,
            field_name=field_name,
            solver=linear,
            rtol=float(tol) if tol is not None else default_imex_rtol(dtype),
            maxiter=int(maxiter),
            dtype=dtype,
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
        #: Diagnostics of the most recent step (None before the first).
        self.last_result = None

    def step(self, step_index: int) -> StepResult:
        """Advance φ by one IMEX step, sync the physical field, then dump output if due.

        The dump is keyed by ``field_name`` with shape ``(nx, ny[, nz], 1)``.
        """
        self._integrator.step(self._state, self._rate_callback, self._dt)
        # Sync before any consumer (viz dump, handoff, comparison) can observe the state.
        if self._state_sync is not None:
            self._state_sync()
        res = self._integrator.last_result
        self.last_result = res
        t = (step_index + 1) * self._dt
        sr = res.to_step_result(step_index, t)

        if self._output_managers:
            viz_manager = self._output_managers[0]
            if viz_manager is not None and viz_manager.should_dump(step_index, t):
                dump_source = (
                    self._physical_state if self._physical_state is not None else self._state
                )
                viz_manager.dump(
                    step=step_index, t=t, fields={self._field_name: dump_source.to_numpy()}
                )
        return sr


__all__ = ["ImexFDStrategy"]
