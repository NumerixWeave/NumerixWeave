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
    and checked for non-finite state after every step; see issue #977.
    """

    def __init__(
        self,
        model: ExplicitFDStepModel,
        *,
        dirichlet_applicator: Any | None = None,
        output_managers: tuple[Any, ...] | None = None,
        integrator: TimeIntegrator | None = None,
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

    def step(self, step_index: int) -> StepResult:
        """Advance one explicit-FD step and dump viz output when due.

        See lessons L025 and L061.
        """
        model = self._model
        if self._guard_c:
            check_concentration_dt(model, float(model.dt[None]), "ExplicitFDStrategy")

        plan = self._step_plan
        for stage in plan.pre_advance:
            stage()
            ti.sync()

        plan.advance()
        ti.sync()

        if self._dirichlet_applicator is not None:
            self._dirichlet_applicator.apply()

        for stage in plan.post_advance:
            stage()
            ti.sync()

            if self._dirichlet_applicator is not None:
                self._dirichlet_applicator.apply()

        if self._guard_c:
            check_finite_state(model, step_index, "ExplicitFDStrategy")

        dt = float(model.dt[None])
        t = (step_index + 1) * dt

        if self._output_managers:
            viz_manager = self._output_managers[0]
            if viz_manager is not None and viz_manager.should_dump(step_index, t):
                fields = {"phis": model.phis.to_numpy()}
                if model.n_species > 0:
                    fields["c"] = model.c.to_numpy()
                if self._has_T:
                    fields["T"] = model.T.to_numpy()
                viz_manager.dump(step=step_index, t=t, fields=fields)

        return StepResult(step=step_index, t=t, dt=dt)


__all__ = ["ExplicitFDStrategy"]
