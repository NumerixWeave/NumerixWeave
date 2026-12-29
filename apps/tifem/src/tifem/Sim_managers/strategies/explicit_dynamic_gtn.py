"""Explicit dynamic + GTN ductile damage strategy.

GTN damage is local (void volume fraction at Gauss points, evolved inside
the constitutive update), so no damage PDE is solved.
"""

from __future__ import annotations

import logging

import numpy as np

from tifem.Sim_managers.strategies._gtn_output import (
    add_gtn_output_fields,
    gtn_history_output_names,
)
from tifem.Sim_managers.strategies._output_fields import GTN_EXPLICIT_OUTPUT_NAMES
from tifem.Sim_managers.strategies.base import StepResult
from tifem.Sim_managers.strategies.explicit_dynamic import (
    ExplicitDynamicStrategy,
)

logger = logging.getLogger(__name__)


class ExplicitDynamicGTNStrategy(ExplicitDynamicStrategy):
    """Explicit dynamics with GTN damage and element deletion.

    An element is deleted once ``gp_failure_fraction * nGP`` of its GPs reach
    the f* trigger; its internal force is then ramped to zero over
    ``ramp_window`` steps inside the GTN integrator (configured pre-JIT by the
    operator factory).
    """

    def initialize(self) -> None:
        # Seed generalized-GTN point history before the start evaluation and any checkpoint
        # restore, so neither reseeds it later.
        mechanical = self.components.fe_operators["mechanical"]
        if getattr(mechanical, "grouped_generalized_gtn", False):
            for suboperator in mechanical.group_operators:
                suboperator.integrator.initialize_history()
        else:
            integrator = getattr(mechanical, "integrator", None)
            if callable(getattr(integrator, "checkpoint_state_fields", None)):
                integrator.initialize_history()
        super().initialize()

    def _after_checkpoint_load(self, result: tuple[int, float, float]) -> None:
        """Refresh the grouped generalized-GTN history mirrors from the restored state."""
        if getattr(self._mech_op, "grouped_generalized_gtn", False):
            for suboperator in self._mech_op.group_operators:
                suboperator.integrator.restore_history_mirrors()
        super()._after_checkpoint_load(result)

    def _advance_explicit_trial(self) -> StepResult:
        """One explicit step with the GTN constitutive update, without archiving it.

        The parent's ``_step`` resolves dt (ramp windows, the end time, the deformed-mesh CFL;
        the setter pushes it to ``sim.dt`` before the stress update reads it), calls this and
        archives the state. The stress update evolves the porosity once per step and the
        element-failure pass runs on its result before the internal force is assembled. A point
        whose local return fails in every sub-step attempt has not taken its strain increment, and
        the ungrouped step has no snapshot to retry from: the run stops at the next read of the
        flags (``_check_steps``). The grouped operators take the parent's grouped trial.
        """
        if self._grouped_step_snapshot is not None:
            return super()._advance_explicit_trial()

        step = self._step_count + 1
        t = self._step_end_time()

        self._update_bcs(t)

        # The predictor integrates the prescribed motion of the velocity-driven DOFs.
        self._apply_predictor_velocity_bcs()

        # Predictor: u^{n+1} = u^n + dt*v^n + 0.5*dt^2*a^n
        self._update_displacement()

        self._apply_displacement_bcs()

        # Includes GTN void evolution.
        self._update_stress()

        self._check_element_failure()

        self._assemble_internal_forces()

        self._update_acceleration_velocity()

        self._apply_velocity_bcs()

        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=True,
            iterations=1,
            residual_norm=0.0,
        )

    def _update_stress(self) -> None:
        """Set ``sim.dt`` before the GTN stress update, then run it.

        The GTN integrator's ``Update()`` is the stress update and reads
        ``Sim.dt`` for the rate of deformation, so ``dt`` must be set before
        ``_assemble_internal_forces`` (where the parent sets it) or the kernel
        fails to compile on an unset ``sim.dt``.
        """
        self._sim.dt = self._dt
        super()._update_stress()

    def _check_element_failure(self) -> None:
        """Run the element-failure pass (sim-level kernel or GTN integrator).

        Failure bookkeeping only (force-degradation ramp, porosity snapped to
        ``Constit.ff``); void evolution stays in the lib (INV-IMP-4).
        """
        sim = self._sim
        if hasattr(sim, "Check_Element_Failure"):
            sim.Check_Element_Failure()
        elif hasattr(self._mech_op.integrator, "Check_Element_Failure"):
            self._mech_op.integrator.Check_Element_Failure()
        elif hasattr(sim, "Apply_Force_Degradation"):
            sim.Apply_Force_Degradation()

    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Extract fields including GTN damage variables and the stress ``triaxiality``."""
        fields = super()._get_output_fields()
        # triaxiality is derived from the stress, which a filtered write may not have pulled
        stress = getattr(self._sim, "Stress", None)
        if "stress" not in fields and stress is not None and self._wants_output("triaxiality"):
            fields["stress"] = stress.to_numpy()
        add_gtn_output_fields(
            self._sim, fields, gtn_history_output_names(self.config, GTN_EXPLICIT_OUTPUT_NAMES)
        )
        return fields
