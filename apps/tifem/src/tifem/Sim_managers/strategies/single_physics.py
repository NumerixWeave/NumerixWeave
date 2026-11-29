"""Single-physics strategy (deprecated, not registered with the orchestrator).

``SinglePhysicsStrategy`` delegates each step to one sub-solver (mechanics,
thermal or PFF). Production dispatch uses the dedicated strategies; no config
reaches this class (``SolveStrategyOrchestrator`` never returns it), so it is
built only directly, as its tests do.

Dynamic mechanics starts like the dedicated strategies: ``boundary_conditions.initial_velocity``
seeds ``MechanicalSubSolver.start_explicit`` / ``start_implicit``. A configuration without
inertia (quasi-static mechanics, mechanics disabled) that carries an initial velocity is
refused, as ``SimConfig._validate_initial_velocity_dynamic`` refuses it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.strategies.base import SolveStrategyBase, StepResult
from tifem.Sim_managers.strategies.sub_solvers import (
    MechanicalSubSolver,
    PFFSubSolver,
    ThermalSubSolver,
)

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

logger = logging.getLogger(__name__)

_OUTPUT_FIELD_NAMES = (
    "Displacement",
    "Velocity",
    "Acceleration",
    "Temperature",
    "Phi",
    "VoidFraction",
    "Stress",
    "Strain",
    "Force",
)


class SinglePhysicsStrategy(SolveStrategyBase):
    """Single-physics strategy delegating to one sub-solver (GTN = mechanical)."""

    def __init__(self, config: SimConfig, components: Any) -> None:
        super().__init__(config, components)
        self._sub_solver: MechanicalSubSolver | ThermalSubSolver | PFFSubSolver | None = None
        self._sim: Any = None

    def initialize(self) -> None:
        """Detect active physics and create the corresponding sub-solver."""
        config = self._config
        comp = self._components

        sim = _get_sim(comp)
        self._sim = sim

        physics = config.physics
        _refuse_initial_velocity_without_inertia(config)

        if physics.mechanics.enabled:
            op = comp.fe_operators.get("mechanical")
            self._sub_solver = MechanicalSubSolver(op, comp.solvers, config, sim, components=comp)
            dt_cfl = self._sub_solver.initialize()
            if dt_cfl is not None:
                self._dt = dt_cfl
            logger.info("SinglePhysics: mechanical (%s)", physics.mechanics.analysis_type)

        elif physics.thermal is not None and physics.thermal.enabled:
            op = comp.fe_operators.get("thermal")
            self._sub_solver = ThermalSubSolver(op, comp.solvers, config, sim)
            dt_cfl = self._sub_solver.initialize()
            if dt_cfl is not None:
                self._dt = dt_cfl
            logger.info("SinglePhysics: thermal")

        elif physics.damage is not None and physics.damage.enabled:
            op = comp.fe_operators.get("phase_field")
            self._sub_solver = PFFSubSolver(op, comp.solvers, config, sim)
            self._sub_solver.initialize()
            logger.info("SinglePhysics: phase-field only")

        else:
            raise ValueError("No active physics found in config")

        if self._dt <= 0:
            time_cfg = config.solver.time
            if isinstance(time_cfg.dt, (int, float)):
                self._dt = float(time_cfg.dt)

        if isinstance(self._sub_solver, MechanicalSubSolver):
            self._start_dynamics()

    def _start_dynamics(self) -> None:
        """Seed the dynamic start state: ``v_0`` from ``initial_velocity`` and, for implicit
        dynamics, the consistent ``a_0`` (``MechanicalSubSolver.start_implicit``)."""
        from tifem.Sim_managers.strategies._initial_state import configured_initial_velocity

        analysis = self._config.physics.mechanics.analysis_type
        if analysis not in {"explicit_dynamic", "implicit_dynamic"}:
            return
        comp = self._components
        velocity = configured_initial_velocity(self._config, self._sim, getattr(comp, "mesh", None))
        if analysis == "explicit_dynamic":
            self._sub_solver.start_explicit(velocity=velocity)
        else:
            self._sub_solver.start_implicit(
                dt=self._dt, velocity=velocity, time_bcs=getattr(comp, "time_bcs", ())
            )

    def _run_step_limit(self) -> int | None:
        """Explicit dynamics: ``solver.time.n_steps`` only; the run otherwise ends at the end
        time, since the stepper's dt is no fixed fraction of it."""
        if getattr(self._sub_solver, "chooses_explicit_dt", False):
            return self._config.solver.time.n_steps
        return super()._run_step_limit()

    def _step(self) -> StepResult:
        """Execute one time step via the sub-solver.

        The time-dependent BCs are evaluated at the step end first, unless the sub-solver does
        it inside its step. Explicit dynamics takes the step's dt and end time from the
        explicit stepper (``MechanicalSubSolver.advance_explicit``).
        """
        t = self._time
        if getattr(self._sub_solver, "chooses_explicit_dt", False):
            result = self._sub_solver.advance_explicit(t, self._step_count or 1)
            self._dt = dt = result.metadata["dt"]
            t_end = result.metadata["time"]
        else:
            dt = self._dt
            t_end = t + dt
            if not getattr(self._sub_solver, "advances_time_bcs", False):
                for tbc in getattr(self._components, "time_bcs", None) or ():
                    tbc(t_end)
            result = self._sub_solver.step(t_end, dt)
        if result.converged:
            self._sub_solver.swap_state()

        return StepResult(
            step=self._step_count,
            time=t_end,
            dt=dt,
            converged=result.converged,
            iterations=result.iterations,
            residual_norm=result.residual_norm,
        )

    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Return current field data as numpy arrays for output."""
        return _collect_output_fields(self._sim)


def _refuse_initial_velocity_without_inertia(config: Any) -> None:
    """Raise when ``initial_velocity`` is given without dynamic mechanics to carry it."""
    bc = getattr(config, "boundary_conditions", None)
    entries = list(getattr(bc, "initial_velocity", None) or ())
    mechanics = config.physics.mechanics
    if not entries:
        return
    if mechanics.enabled and mechanics.analysis_type in {"explicit_dynamic", "implicit_dynamic"}:
        return
    analysis = mechanics.analysis_type if mechanics.enabled else "mechanics disabled"
    regions = ", ".join(repr(getattr(entry, "region", "all")) for entry in entries)
    raise ValueError(
        f"boundary_conditions.initial_velocity (regions {regions}) requires "
        "physics.mechanics.analysis_type 'explicit_dynamic' or 'implicit_dynamic'; got "
        f"'{analysis}'. SinglePhysicsStrategy has no inertia to carry it there."
    )


def _get_sim(components: Any) -> Any:
    """Return the sim from the first operator with ``.sim``, else ``components.fields``."""
    for op in components.fe_operators.values():
        if op is not None and getattr(op, "sim", None) is not None:
            return op.sim
    if components.fields is not None:
        return components.fields
    raise RuntimeError(
        "Cannot find simulation state: no operator has .sim and components.fields is None"
    )


def _collect_output_fields(sim: Any) -> dict[str, np.ndarray]:
    """Collect available output fields from the sim object."""
    fields: dict[str, np.ndarray] = {}
    if sim is None:
        return fields
    for name in _OUTPUT_FIELD_NAMES:
        if hasattr(sim, name):
            f = getattr(sim, name)
            if hasattr(f, "to_numpy"):
                fields[name] = f.to_numpy()
    return fields
