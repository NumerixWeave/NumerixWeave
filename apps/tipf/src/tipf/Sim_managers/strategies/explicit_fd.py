"""Explicit-FD strategy: runs the model's :class:`~tipf.Models.contracts.ExplicitFDStepPlan`.

Stage order and the ``ti.sync()`` after every stage are part of the bit-identical
trajectory contract; see lesson L025.
"""

from __future__ import annotations

from typing import Any

import taichi as ti

from tipf.integrators import ForwardEulerIntegrator, TimeIntegrator
from tipf.Models.contracts import ExplicitFDStepModel
from tipf.Sim_managers.strategies.base import StepResult, Strategy
from tipf.Sim_managers.strategies.guards import (
    check_concentration_dt,
    check_finite_state,
    has_explicit_concentration,
)


class ExplicitFDStrategy(Strategy):
    """Explicit forward-Euler FD strategy for a model-owned step plan.

    ``dirichlet_applicator.apply()``, when given, runs after the advance stage and after each
    post-advance stage. ``output_managers`` is the ``(viz, handoff)`` pair; ``None`` slots are
    skipped. ``integrator`` (default :class:`ForwardEulerIntegrator`) is installed as
    ``model._integrator`` and inlined into ``advance_phi`` via ``ti.static``. A model with an
    explicit concentration update (``ExplicitConcentrationModel``) is refused above ``dt_c``
    and its state is checked after every step (inf/NaN, or c outside [0, 1]); see issue #977.

    A distributed run passes ``halo_exchange`` and ``step_boundary``. ``halo_exchange.refresh``
    runs for each field a stage declares in the plan's ``*_halos`` right before that stage
    (completing an exchange posted earlier, if any), and ``halo_exchange.start`` for each
    field it declares in ``*_sends`` right after it. ``step_boundary.check(step_index)`` is
    the collective status check that ends every step before any output. In a distributed run
    the explicit-concentration guards do not raise on one rank: a ``dt`` above ``dt_c`` is
    recorded in ``step_boundary.status`` and the step runs to the boundary, and the
    state scan is the step boundary's, OR-reduced over the ranks; every rank then raises
    the same error. A viz manager with ``accepts_device_fields`` receives the Taichi fields
    themselves instead of full host copies. Without these hooks the step is the serial one.
    """

    def __init__(
        self,
        model: ExplicitFDStepModel,
        *,
        dirichlet_applicator: Any | None = None,
        output_managers: tuple[Any, ...] | None = None,
        integrator: TimeIntegrator | None = None,
        halo_exchange: Any | None = None,
        step_boundary: Any | None = None,
    ) -> None:
        self._model = model
        plan_fn = getattr(model, "explicit_fd_step_plan", None)
        if plan_fn is None:
            raise TypeError(
                "ExplicitFDStrategy requires model.explicit_fd_step_plan(); "
                "implement the ExplicitFDStepModel contract."
            )
        # Plans are static; fetched once outside the hot loop.
        self._step_plan = plan_fn()
        self._has_T = getattr(model, "T", None) is not None
        self._guard_c = has_explicit_concentration(model)
        self._dirichlet_applicator = dirichlet_applicator
        self._output_managers = output_managers or ()
        self._integrator: TimeIntegrator = (
            integrator if integrator is not None else ForwardEulerIntegrator()
        )
        self._model._integrator = self._integrator
        self._halo_exchange = halo_exchange
        self._step_boundary = step_boundary
        if halo_exchange is not None and not self._step_plan.declares_halos:
            raise ValueError(
                "ExplicitFDStrategy: a distributed run needs the model's step plan to declare "
                "which fields each stage reads at a neighbour (pre_advance_halos / "
                "post_advance_halos)."
            )

    def _refresh_halos(self, halos: tuple[tuple[str, ...], ...], index: int) -> None:
        if self._halo_exchange is None:
            return
        for name in halos[index]:
            self._halo_exchange.refresh(name)

    def _start_sends(self, sends: tuple[tuple[str, ...], ...], index: int) -> None:
        if self._halo_exchange is None or not sends:
            return
        for name in sends[index]:
            self._halo_exchange.start(name)

    def _guard_dt(self, model: Any) -> None:
        try:
            check_concentration_dt(model, float(model.dt[None]), "ExplicitFDStrategy")
        except ValueError as exc:
            if self._step_boundary is None:
                raise
            # One rank's dt: every rank raises it at the step boundary instead.
            self._step_boundary.status.fail(exc, kind="value")

    def step(self, step_index: int) -> StepResult:
        """Advance one explicit-FD step and dump viz output when due.

        See lessons L025 and L061.
        """
        model = self._model
        if self._guard_c:
            self._guard_dt(model)

        plan = self._step_plan
        for index, stage in enumerate(plan.pre_advance):
            self._refresh_halos(plan.pre_advance_halos, index)
            stage()
            ti.sync()
            self._start_sends(plan.pre_advance_sends, index)

        plan.advance()
        ti.sync()

        if self._dirichlet_applicator is not None:
            self._dirichlet_applicator.apply()

        for index, stage in enumerate(plan.post_advance):
            self._refresh_halos(plan.post_advance_halos, index)
            stage()
            ti.sync()

            if self._dirichlet_applicator is not None:
                self._dirichlet_applicator.apply()
            self._start_sends(plan.post_advance_sends, index)

        if self._guard_c and self._step_boundary is None:
            check_finite_state(model, step_index, "ExplicitFDStrategy")

        if self._step_boundary is not None:
            self._step_boundary.check(step_index)

        dt = float(model.dt[None])
        t = (step_index + 1) * dt

        if self._output_managers:
            viz_manager = self._output_managers[0]
            if viz_manager is not None and viz_manager.should_dump(step_index, t):
                fields = {"phis": model.phis}
                if model.n_species > 0:
                    fields["c"] = model.c
                if self._has_T:
                    fields["T"] = model.T
                # Drop unrequested fields before anything leaves the device.
                requested = getattr(viz_manager, "fields", None)
                if isinstance(requested, (list, tuple, set, frozenset)):
                    fields = {name: v for name, v in fields.items() if name in requested}
                if not getattr(viz_manager, "accepts_device_fields", False):
                    fields = {name: value.to_numpy() for name, value in fields.items()}
                viz_manager.dump(step=step_index, t=t, fields=fields)

        return StepResult(step=step_index, t=t, dt=dt)


__all__ = ["ExplicitFDStrategy"]
