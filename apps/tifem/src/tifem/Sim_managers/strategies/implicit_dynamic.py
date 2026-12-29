"""Implicit dynamic strategy: Newmark-beta time stepping with a Newton solve per step.

``ImplicitDynamicStrategy`` delegates the step to ``MechanicalSubSolver``;
``beta``/``gamma`` come from ``solver.newmark`` (default 0.25/0.5, average
acceleration). ``dt='auto'`` is not supported. An unconverged step is rolled back and
retried with a cut dt (``solver.time.cutback``, ``SolveStrategyBase._step_with_cutback``).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.strategies._inner_solve_report import newton_summary
from tifem.Sim_managers.strategies.base import SolveStrategyBase, StepResult, newton_failed

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

logger = logging.getLogger(__name__)


class ImplicitDynamicStrategy(SolveStrategyBase):
    """Newmark-beta implicit dynamic strategy driving ``MechanicalSubSolver``."""

    def __init__(self, config: SimConfig, components: Any) -> None:
        super().__init__(config, components)
        self._mech_sub: Any = None
        self._sim: Any = None

    def initialize(self) -> None:
        """Build the mechanical sub-solver and resolve ``dt`` from the config."""
        from tifem.Sim_managers.strategies.sub_solvers.mechanical import (
            MechanicalSubSolver,
        )

        mech_op = self.components.fe_operators["mechanical"]
        self._sim = mech_op.sim

        self._mech_sub = MechanicalSubSolver(
            operator=mech_op,
            solver_set=self.components.solvers,
            config=self._config,
            sim=self._sim,
            parallel_run=self.parallel_run,
        )
        # Loads the operator lumped mass into the Newmark mass mirror; without it the
        # effective residual carries no inertia. see lesson L490
        self._mech_sub.initialize()

        time_cfg = self._config.solver.time
        # n_steps overrides dt, as on every route: the run then ends on total.
        if time_cfg.n_steps is not None:
            self.dt = time_cfg.total / time_cfg.n_steps
        elif isinstance(time_cfg.dt, (int, float)):
            self.dt = time_cfg.dt
        else:
            raise ValueError(
                "implicit_dynamic requires an explicit dt or n_steps; "
                "dt='auto' is not supported for implicit dynamics"
            )

        from tifem.Sim_managers.strategies._initial_state import configured_initial_velocity

        # Before any step: v_0 from boundary_conditions.initial_velocity, a_0 from equilibrium.
        self._mech_sub.start_implicit(
            dt=self._dt,
            velocity=configured_initial_velocity(
                self._config, self._sim, getattr(self.components, "mesh", None)
            ),
            time_bcs=getattr(self.components, "time_bcs", ()),
        )

        newmark = self._config.solver.newmark
        logger.info(
            "ImplicitDynamicStrategy initialized: dt=%.6e, beta=%.4f, gamma=%.4f",
            self._dt,
            newmark.beta,
            newmark.gamma,
        )

    def _supports_cutback(self) -> bool:
        """An unconverged Newmark Newton solve is rolled back and retried with a cut dt."""
        return True

    def _step(self) -> StepResult:
        """Execute one implicit dynamic time step."""
        step = self._step_count
        t = self._step_end_time()

        self._update_bcs(t)

        self._mech_sub._debug_step_hint = step
        with self._solving():
            sub_result = self._mech_sub.step(t, self._dt)
        sub_meta = sub_result.metadata or {}
        failed = newton_failed(sub_result.converged, sub_meta.get("status"))

        # Commit every kept step: a converged one and a 'stagnated' one (the residual at its
        # round-off floor), which is not cut back (_keeps_step). A failed step is rolled back or,
        # with cut-back off, stops the run uncommitted. see lesson L20261129-865q
        if self._keeps_step(solver_failed=failed, converged=sub_result.converged):
            self._mech_sub.swap_state()

        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=sub_result.converged,
            iterations=sub_result.iterations,
            residual_norm=sub_result.residual_norm,
            metadata={
                "newton": newton_summary(
                    status=sub_meta.get("status"),
                    reason=sub_meta.get("reason"),
                    iterations=sub_result.iterations,
                    residual_norm=sub_result.residual_norm,
                    tol=sub_meta.get("tol"),
                )
            },
            solver_failed=failed,
        )

    def _finish_execution_step(self) -> None:
        if self.parallel_run is not None:
            self.parallel_run.finish_solve_step(self)

    def _update_bcs(self, t: float) -> None:
        """Update time-dependent BC values."""
        if hasattr(self.components, "time_bcs"):
            for tbc in self.components.time_bcs:
                tbc(t)

    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Extract current field data as numpy arrays."""
        sim = self._sim
        fields: dict[str, np.ndarray] = {}

        for name in [
            "Displacement",
            "Velocity",
            "Acceleration",
            "Stress",
            "Strain",
        ]:
            if hasattr(sim, name):
                field = getattr(sim, name)
                if hasattr(field, "to_numpy"):
                    fields[name.lower()] = field.to_numpy()

        return fields
