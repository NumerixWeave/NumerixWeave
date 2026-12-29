"""Staggered thermo-mechanical-damage strategy (``StaggeredMultiPhysicsStrategy``).

Quasi-static mechanics iterates Gauss-Seidel (mechanics, phase field, thermal)
until every active field change is below its tolerance, each thermal pass a
backward-Euler correction from the step-start temperature. With ``solver.time.cutback`` on, a
step whose stagger, linear solve or local return fails is rolled back and retried with a
smaller dt by the loop of the other implicit routes (``SolveStrategyBase._step_with_cutback``).
``solver.thermal.on_stagger_failure`` says whether a step that merely runs out of passes is a
failure or is committed as it stands.
Transient mechanics and a thermal-only run (mechanics disabled) take one pass per step so the
dynamic / thermal state is advanced once. ``n_phi_skip`` / ``n_T_skip`` subcycle the
phase-field and thermal solves.

Explicit mechanics is stepped by the strategy the same run without the thermal PDE uses
(``MechanicalSubSolver.advance_explicit``): with phase-field damage that is the explicit
phase-field strategy, so its mechanics-damage stagger iteration (``solver.damage.max_stagger``),
the element erosion pass and the history update run inside the mechanical step, and the
thermal step follows. An eroded element carries no force and publishes no plastic heat
(``Heat_Source`` is cleared on it), but the thermal operator has no notion of erosion: the
element keeps its conduction and heat capacity.

Thermo-mechanical heat: the plastic return maps publish their Taylor-Quinney power density to
``Heat_Source`` (``PlasticHeatSourceMixin``), the thermal step turns it into nodal temperature,
and every accepted step resets the Gauss-point temperature ``El_Temp`` to the interpolated
nodal one (``_sync_gp_temperature``), so the next return map starts from the global field and
the adiabatic increment is counted once, in the nodal temperature.
"""

from __future__ import annotations

import csv
import logging
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from tifem.Sim_managers.allocation.thermal_support import ThermalSupport
from tifem.Sim_managers.config.predicates import mechanical_tangent_policy
from tifem.Sim_managers.strategies._material_trial import (
    ACCEPTED_RETURN_FAILURE,
    accepted_return_failed,
    grouped_failure_flags,
)
from tifem.Sim_managers.strategies._output_fields import (
    GTN_EXPLICIT_OUTPUT_NAMES,
    MECHANICS_OUTPUT_NAMES,
    PHASE_FIELD_DRIVE_OUTPUT_NAMES,
    eroded_output,
    mesh_order_numpy,
    phase_field_output_names,
)
from tifem.Sim_managers.strategies._pf_helper import (
    SHEAR,
    SPALL,
    FieldTriplet,
    PhaseFieldSolveError,
    damage_solve_kwargs_of,
    solve_phase_field,
    update_history,
)
from tifem.Sim_managers.strategies.base import (
    SolveStrategyBase,
    StepResult,
    _DumpMeshView,
    is_device_field,
    newton_failed,
)
from tifem.Sim_managers.strategies.explicit_dynamic import _EVENT_ABSORB_RTOL
from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver
from tifem.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver
from tifem.Sim_managers.strategies.sub_solvers.thermal import (
    ThermalSolveError,
    ThermalSubSolver,
    implicit_solve_kwargs,
    linear_solve_failed,
    raise_on_failed_linear_solve,
)
from tifem.utils.field_ops import elementwise_max_field, negate_field
from tisolvers.linear.base import PreconditionerBase

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

logger = logging.getLogger(__name__)

# Floor of the temperature norm in the relative stagger change, per node [K].
_TEMPERATURE_FLOOR_K = 1.0

# Floor of the displacement norm in the relative stagger change, per node, as a fraction of the
# diagonal of the reference bounding box (a displacement of one microstrain over the body).
_DISPLACEMENT_FLOOR_FRACTION = 1.0e-6

# The config key of each field tolerance of the quasi-static stagger, named in its messages.
_STAGGER_TOL_KEYS = {
    "displacement": "solver.mechanical.stagger_tol",
    "temperature": "solver.thermal.stagger_tol",
    "phase_field": "solver.damage.stagger_tol",
}

# Checkpoint-control names of the explicit mechanics stepper carry this prefix.
_EXPLICIT_CONTROL_PREFIX = "_explicit"

# The defaults of the tisolvers Krylov ``solve``, used where the deck sets nothing.
_KRYLOV_RTOL = 1.0e-8
_KRYLOV_ATOL = 1.0e-12
_KRYLOV_MAXITER = 500

# Ends the message of a failure that stops the run with the cut-back off.
_CUTBACK_HINT = "Set solver.time.cutback.enabled: true to retry a failed step with a smaller dt."


class MechanicalSolveError(RuntimeError):
    """The direct mechanical solve of a stagger pass did not return a usable increment."""


# Errors of a field solve that reject the trial; anything else is a fault of the run.
_FIELD_SOLVE_ERRORS = (MechanicalSolveError, PhaseFieldSolveError, ThermalSolveError)


class _ProjectedPreconditioner(PreconditionerBase):
    """``z = P M^-1 r``, with ``P`` the projection onto the free displacement components.

    The nodal blocks of block Jacobi couple the held and free components of a node. The matvec
    projects its argument in place, so an unprojected ``z`` would change a normalised GMRES
    basis vector.
    """

    def __init__(self, inner: Any, constraints: Any) -> None:
        self._inner = inner
        self._constraints = constraints

    def assemble(self) -> None:
        self._inner.assemble()

    def apply(self, z: Any, r: Any) -> None:
        self._inner.apply(z, r)
        self._constraints.project_free(z, z)


def _mechanical_solver_config(strategy: Any) -> Any:
    """``config.solver.mechanical`` of ``strategy``, or ``None``."""
    solver = getattr(getattr(strategy, "config", None), "solver", None)
    return getattr(solver, "mechanical", None)


def _projected_preconditioner(solver_set: Any, mech_cfg: Any, constraints: Any) -> Any | None:
    """The deck's mechanical preconditioner for the projected system, or ``None``.

    The diagonal keeps a zero residual zero on the held components and hp_multigrid masks them
    itself; block Jacobi is projected here.
    """
    precond = getattr(solver_set, "preconditioner", None)
    if not isinstance(precond, PreconditionerBase):
        return None
    if constraints is not None and getattr(mech_cfg, "preconditioner", None) == "block_jacobi":
        return _ProjectedPreconditioner(precond, constraints)
    return precond


def _krylov_solve_kwargs(mech_cfg: Any, precond: Any | None) -> dict[str, Any]:
    """Keywords of the quasi-static mechanical Krylov solve.

    ``nk_krylov_maxiter`` and ``atol`` are passed only when the deck sets them: their schema
    defaults are meant for Newton. ``mechanical.rtol`` is Newton's tolerance and is not used.
    """
    set_by_deck = getattr(mech_cfg, "model_fields_set", ())
    kwargs: dict[str, Any] = {}
    if "nk_krylov_maxiter" in set_by_deck:
        kwargs["maxiter"] = int(mech_cfg.nk_krylov_maxiter)
    if "atol" in set_by_deck:
        kwargs["atol"] = float(mech_cfg.atol)
    if precond is not None:
        kwargs["precond"] = precond
    return kwargs


def _krylov_failure_detail(
    mech_cfg: Any, solve_kwargs: dict[str, Any], result: tuple, rhs_norm: float
) -> str:
    """Solver, preconditioner, iterations, residual, tolerance and remedy of a failed solve."""
    info, iterations, residual = result[:3]
    # The solve starts from zero, so the right-hand side is also the first residual.
    tolerance = max(solve_kwargs.get("atol", _KRYLOV_ATOL), _KRYLOV_RTOL * rhs_norm)
    if int(info) == 1 and math.isfinite(float(residual)):
        remedy = (
            "raise solver.mechanical.nk_krylov_maxiter (now "
            f"{solve_kwargs.get('maxiter', _KRYLOV_MAXITER)}) or use a stronger "
            "solver.mechanical.preconditioner"
        )
    else:
        remedy = (
            "the solver broke down, so more iterations do not help: change "
            "solver.mechanical.linear_solver or solver.mechanical.preconditioner"
        )
    return (
        f"{getattr(mech_cfg, 'linear_solver', 'Krylov')} with preconditioner "
        f"{getattr(mech_cfg, 'preconditioner', 'none')}: info={int(info)} after {iterations} "
        f"iterations, residual {float(residual):.3e} against {tolerance:.3e}; {remedy}"
    )


class StaggeredMultiPhysicsStrategy(SolveStrategyBase):
    """Gauss-Seidel coupling of mechanics, phase field (spall/shear) and thermal."""

    def __init__(self, config: SimConfig, components: Any) -> None:
        super().__init__(config, components)
        self._mech_op: Any = None
        self._pf_op: Any = None
        self._pf_op_shear: Any = None
        self._thermal_op: Any = None
        self._sim: Any = None

        # Read from config.physics.damage in initialize().
        self._coupled_pf: bool = False
        self._uses_history: bool = False

        # Coupled mode only: one PFFSubSolver per driver; single mode uses the
        # strategy's own PF helpers.
        self._pff_sub_spall: PFFSubSolver | None = None
        self._pff_sub_shear: PFFSubSolver | None = None

        self._max_stagger: int = 10
        self._stagger_tol: float = 1e-6

        self._mech_tol: float = 1e-6
        self._thermal_tol: float = 1e-6
        # solver.thermal.on_stagger_failure: 'raise' or 'accept_last'.
        self._on_stagger_failure: str = "raise"
        # Last convergence check of the quasi-static stagger: field -> (change, tolerance).
        self._stagger_measures: dict[str, tuple[float, float]] = {}
        # Whether the last quasi-static mechanical linear solve reported failure.
        self._mech_linear_failed: bool = False
        # What that Krylov solve reported and which key to change; empty when it converged.
        self._mech_linear_detail: str = ""
        # Whether a phase-field history CG solve of the last pass reported failure.
        self._phase_linear_failed: bool = False
        # update_operator policy of every pass: the tangent at the current state where it moves.
        self._tangent_policy: dict[str, bool] | None = None
        # Per-node displacement floor of the relative stagger change [length unit of the mesh].
        self._displacement_floor: float = 0.0

        self._n_phi_skip: int = 1
        self._n_T_skip: int = 1

        self._mech_sub: MechanicalSubSolver | None = None
        self._thermal_sub: ThermalSubSolver | None = None
        # Explicit thermal: cfl_factor * dt_crit [s], the largest dt the thermal step accepts.
        self._dt_thermal_limit: float | None = None
        self._single_pass_transient_coupling: bool = False
        self._checked_coupled_trial = False
        # Thermal is the only physics and its integrator validates each trial.
        self._checked_standalone_thermal = False

        self._solver_diag_enabled: bool = False
        self._solver_diag_print: bool = False
        self._solver_diag_path: Path | None = None
        self._solver_diag_fieldnames = (
            "step",
            "physics",
            "solver_iter",
            "converged",
            "residual_norm",
            "relative_residual",
            "field_change",
            "status",
        )

    def _checkpoint_load(self) -> tuple[int, float, float] | None:
        """Refresh derived Gauss temperatures after a standalone insulated restart.

        See lesson L20261111-0ebd.
        """
        restored = super()._checkpoint_load()
        if restored is None:
            return None
        if (
            self._checked_standalone_thermal
            and getattr(self._thermal_op, "thermal_flux_integration", None) is None
            and ThermalSupport.for_sim(self._sim) is None
        ):
            self._thermal_op.integrator.interpolate_T_to_GP()
        stepper = getattr(self._mech_sub, "explicit_stepper", None)
        if stepper is not None:
            # The explicit stepper's dt controls travel in this strategy's checkpoint; its
            # post-load hook rebuilds what its own restart would (BC rates, GTN mirrors).
            for name, value in stepper._checkpoint_controls().items():
                setattr(stepper, name, getattr(self, _EXPLICIT_CONTROL_PREFIX + name, value))
            if self._checkpoint_mgr.solver_settings_changed:
                stepper._keep_stricter_step(restored)
            stepper._after_checkpoint_load(restored)
        return restored

    def _checkpoint_controls(self) -> dict[str, int | float | None]:
        """The base controls plus the explicit stepper's (its ``_dt_base`` cut by the deformed
        mesh), under ``_EXPLICIT_CONTROL_PREFIX`` so they restore onto this strategy and are
        then handed to the stepper."""
        controls = super()._checkpoint_controls()
        stepper = getattr(self._mech_sub, "explicit_stepper", None)
        if stepper is not None:
            for name, value in stepper._checkpoint_controls().items():
                controls[_EXPLICIT_CONTROL_PREFIX + name] = value
        return controls

    def _checkpoint_arrays(self) -> dict[str, np.ndarray]:
        stepper = getattr(self._mech_sub, "explicit_stepper", None)
        return {} if stepper is None else stepper._checkpoint_arrays()

    def _restore_checkpoint_arrays(self, arrays: dict[str, np.ndarray]) -> None:
        stepper = getattr(self._mech_sub, "explicit_stepper", None)
        if stepper is not None:
            stepper._restore_checkpoint_arrays(arrays)

    def initialize(self) -> None:
        """Set up strategy state and cache operator references."""
        time_cfg = self.config.solver.time

        if time_cfg.n_steps is not None:
            self.dt = time_cfg.total / time_cfg.n_steps
        elif isinstance(time_cfg.dt, (int, float)):
            self.dt = time_cfg.dt
        else:
            self.dt = time_cfg.total / 100

        # ``phase_field_shear`` exists only in coupled mode.
        self._mech_op = self.components.fe_operators.get("mechanical")
        self._pf_op = self.components.fe_operators.get("phase_field")
        self._pf_op_shear = self.components.fe_operators.get("phase_field_shear")
        self._thermal_op = self.components.fe_operators.get("thermal")
        thermal_integrator = getattr(self._thermal_op, "integrator", None)
        checked_thermal = getattr(thermal_integrator, "has_checked_trial", False) is True
        self._checked_standalone_thermal = checked_thermal and set(
            self.components.fe_operators
        ) == {"thermal"}
        # A thermal-only run (mechanics disabled) has no mechanical operator: its sim is the
        # thermal operator's.
        owner_op = self._mech_op if self._mech_op is not None else self._thermal_op
        self._sim = owner_op.sim if owner_op is not None else None
        support = ThermalSupport.for_sim(self._sim)
        if support is not None and "temperature" in self.output_manager.output_fields:
            self.output_manager.include_field("temperature_active")

        # Keep these reads in sync with operator_factory.py.
        physics_damage = getattr(getattr(self.config, "physics", None), "damage", None)
        if physics_damage is not None:
            self._coupled_pf = getattr(physics_damage, "pf_type", None) == "coupled"
            self._uses_history = (
                getattr(physics_damage, "solver_approach", "history") == "history"
                or getattr(physics_damage, "initial_damage", None) is not None
            )
        else:
            self._coupled_pf = False
            self._uses_history = False

        physics_cfg = getattr(self.config, "physics", None)
        mechanics_cfg = getattr(physics_cfg, "mechanics", None)
        analysis_type = getattr(mechanics_cfg, "analysis_type", "quasi_static")
        mechanics_on = bool(getattr(mechanics_cfg, "enabled", True))
        # Thermal only: one thermal advance per step through the thermal sub-solver (no field
        # couples to it, so there is nothing to stagger).
        self._single_pass_transient_coupling = (
            analysis_type in {"explicit_dynamic", "implicit_dynamic"} or not mechanics_on
        )
        self._checked_coupled_trial = (
            set(self.components.fe_operators) == {"mechanical", "thermal"}
            and self._single_pass_transient_coupling
            and checked_thermal
        )
        if self._single_pass_transient_coupling and self._sim is not None:
            if self._mech_op is not None:
                self._mech_sub = MechanicalSubSolver(
                    self._mech_op,
                    self.components.solvers,
                    self.config,
                    self._sim,
                    components=self.components,
                )
                dt_cfl = self._mech_sub.initialize()
                # Explicit mechanics: the stepper's stable step (its CFL limit, capped by a
                # numeric solver.time.dt) is the initial dt; each step then takes the dt the
                # stepper resolves (``_step_transient_coupled``).
                if dt_cfl is not None:
                    self.dt = dt_cfl
            if self._thermal_op is not None:
                self._thermal_sub = ThermalSubSolver(
                    self._thermal_op,
                    self.components.solvers,
                    self.config,
                    self._sim,
                )
                self._dt_thermal_limit = self._thermal_sub.initialize()
                # Explicit thermal advances with the strategy's dt: refuse an unstable one.
                self._check_thermal_dt(self.dt)
        thermal_cfg = self.config.solver.thermal
        if (
            self._thermal_op is not None
            and self._thermal_sub is None
            and getattr(thermal_cfg, "type", None) == "explicit"
        ):
            raise NotImplementedError(
                "solver.thermal.type='explicit' is implemented by the thermal sub-solver of the "
                "explicit/implicit dynamic coupling and the thermal-only run only; this "
                "quasi-static staggered route takes a backward-Euler (implicit) thermal step."
            )

        damage_cfg = self.config.solver.damage
        if damage_cfg is not None:
            self._max_stagger = getattr(damage_cfg, "max_stagger", 10)
            self._stagger_tol = getattr(damage_cfg, "stagger_tol", 1e-6)

        mech_cfg = self.config.solver.mechanical
        if mech_cfg is not None:
            self._mech_tol = getattr(mech_cfg, "stagger_tol", 1e-6)
        self._displacement_floor = _DISPLACEMENT_FLOOR_FRACTION * self._reference_diagonal()
        self._tangent_policy = mechanical_tangent_policy(self.config)

        thermal_cfg = self.config.solver.thermal
        if thermal_cfg is not None:
            self._thermal_tol = getattr(thermal_cfg, "stagger_tol", 1e-6)
            self._on_stagger_failure = getattr(thermal_cfg, "on_stagger_failure", "raise")

        solver_cfg = self.config.solver
        self._n_phi_skip = getattr(solver_cfg, "n_phi_skip", 1)
        self._n_T_skip = getattr(solver_cfg, "n_T_skip", 1)
        self._configure_solver_diagnostics()

        # Coupled mode: one sub-solver per driver, so History and History_shear evolve apart.
        if (
            self._coupled_pf
            and self._pf_op is not None
            and self._pf_op_shear is not None
            and self._sim is not None
        ):
            self._pff_sub_spall = PFFSubSolver(
                self._pf_op,
                self.components.solvers,
                self.config,
                self._sim,
                fields=SPALL,
                uses_history=self._uses_history,
            )
            self._pff_sub_shear = PFFSubSolver(
                self._pf_op_shear,
                self.components.solvers,
                self.config,
                self._sim,
                fields=SHEAR,
                uses_history=self._uses_history,
            )
        else:
            self._pff_sub_spall = None
            self._pff_sub_shear = None

        # The return maps start from the initial nodal temperature, not from 0 K.
        self._sync_gp_temperature(archive=True)

        if analysis_type in {"explicit_dynamic", "implicit_dynamic"} and self._mech_sub is not None:
            from tifem.Sim_managers.strategies._initial_state import configured_initial_velocity

            # Before any step: v_0 from boundary_conditions.initial_velocity; for implicit
            # dynamics also a_0 from equilibrium at the initial temperature.
            velocity = configured_initial_velocity(
                self.config, self._sim, getattr(self.components, "mesh", None)
            )
            if analysis_type == "implicit_dynamic":
                self._mech_sub.start_implicit(
                    dt=self.dt,
                    velocity=velocity,
                    time_bcs=getattr(self.components, "time_bcs", ()),
                )
            else:
                self._mech_sub.start_explicit(velocity=velocity)
                if self._mech_sub.explicit_erosion is not None:
                    self.output_manager.include_field("eroded")

        if self._single_pass_transient_coupling:
            logger.info(
                "Staggered transient thermo-mechanical coupling uses one mechanical "
                "time advance per physical step to avoid re-advancing transient "
                "state inside inner stagger iterations."
            )

        logger.info(
            "StaggeredMultiPhysicsStrategy initialized: coupled=%s, dt=%.6e, "
            "max_stagger=%d, stagger_tol=%.2e, "
            "tol(mech=%.2e, thermal=%.2e), "
            "n_phi_skip=%d, n_T_skip=%d",
            self._coupled_pf,
            self._dt,
            self._max_stagger,
            self._stagger_tol,
            self._mech_tol,
            self._thermal_tol,
            self._n_phi_skip,
            self._n_T_skip,
        )

    def _check_thermal_dt(self, dt: float) -> None:
        """Raise when ``dt`` exceeds the explicit-thermal stability limit.

        An explicit-mechanics step may exceed its own cap by the event-absorb fraction
        (``_EVENT_ABSORB_RTOL``) when it lands on a ramp end or the end time; that sliver is
        accepted here too.
        """
        limit = self._dt_thermal_limit
        if limit is None or dt <= limit * (1.0 + _EVENT_ABSORB_RTOL):
            return
        raise ValueError(
            f"solver.thermal.type='explicit': the coupled step dt={dt:.3e} s "
            f"exceeds the thermal stability limit cfl_factor * dt_crit = "
            f"{limit:.3e} s; lower solver.time.dt or use an implicit "
            "thermal scheme."
        )

    def _explicit_mechanics(self) -> bool:
        """True when the explicit mechanics stepper chooses each step's dt and end time."""
        return bool(getattr(self._mech_sub, "chooses_explicit_dt", False))

    def _takes_fixed_steps(self) -> bool:
        """Not with explicit mechanics, whose stepper chooses each step's dt and end time."""
        return not self._explicit_mechanics()

    def _run_step_limit(self) -> int | None:
        """Explicit mechanics: ``solver.time.n_steps`` only, as on the plain explicit route.

        The stepper's dt shrinks with the deformed mesh and ramp windows and its last step is
        clipped to the end time, so ``total / dt`` is no step count; without ``n_steps`` the run
        ends at the end time.
        """
        if self._explicit_mechanics():
            return self.config.solver.time.n_steps
        return super()._run_step_limit()

    def _run_ends(self, step: int, n_steps: int | None, total_time: float) -> bool:
        """With explicit mechanics also at the end time while steps of ``n_steps`` are left, as
        on the plain explicit route."""
        ends = super()._run_ends(step, n_steps, total_time)
        return ends or (self._explicit_mechanics() and self._time >= total_time)

    def _quasi_static_stagger(self) -> bool:
        """True on the route that iterates quasi-static mechanics with the other fields."""
        mechanics = getattr(getattr(self.config, "physics", None), "mechanics", None)
        return (
            getattr(mechanics, "analysis_type", "quasi_static") == "quasi_static"
            and self._mech_op is not None
            and not self._single_pass_transient_coupling
        )

    def _implicit_transient(self) -> bool:
        """True on the single pass with implicit-dynamic mechanics."""
        mechanics = getattr(getattr(self.config, "physics", None), "mechanics", None)
        return (
            self._single_pass_transient_coupling
            and self._mech_sub is not None
            and getattr(mechanics, "analysis_type", None) == "implicit_dynamic"
        )

    def _supports_cutback(self) -> bool:
        """The quasi-static stagger and the transient pass with implicit-dynamic mechanics.

        Explicit mechanics and a thermal-only run are not retried. The stagger is included only
        while ``solver.time.cutback`` is on: off, it stops at its own failures or follows
        ``solver.thermal.on_stagger_failure``, not the base rule for a failed step.
        """
        if self._implicit_transient():
            return True
        if not self._quasi_static_stagger():
            return False
        time_cfg = getattr(getattr(self.config, "solver", None), "time", None)
        return getattr(getattr(time_cfg, "cutback", None), "enabled", False) is True

    def _uncut_step_keeps_dt(self) -> bool:
        """The stagger gives the same numbers with the cut-back on and off while nothing is cut."""
        return self._quasi_static_stagger()

    def _cutback_state_names(self) -> list[str]:
        """Adds the thermal fields without an old copy, so that a rolled-back trial leaves no
        plastic heat, increment or temperature rate behind. Fields a run lacks are skipped."""
        names = super()._cutback_state_names()
        names.extend(("Heat_Source", "dTemperature", "T_GP", "Temperature_dot", "Temperature_ddot"))
        return list(dict.fromkeys(names))

    def _cutback_trial_state_fields(self) -> dict[str, Any]:
        """Adds the prescribed temperatures; the base covers the prescribed displacements."""
        fields = super()._cutback_trial_state_fields()
        if self._thermal_op is not None:
            values = getattr(self._get_field_constraints("temperature"), "xD", None)
            if values is not None:
                fields["temperature_bc_values"] = values
        return fields

    def _step_snapshot(self, *, checked_material_trial: bool) -> Any:
        """The stagger takes the device-only form, which also holds ``Force`` and the
        prescribed displacements, whenever its state lives on the device."""
        device_state = self._quasi_static_stagger() and is_device_field(
            getattr(self._sim, "Displacement", None)
        )
        return super()._step_snapshot(checked_material_trial=checked_material_trial or device_state)

    def _step(self) -> StepResult:
        """One coupled step: stagger iteration (quasi-static) or a single transient pass."""
        # execute() sets a 1-based _step_count; direct calls may leave it at 0.
        step = self._step_count if self._step_count > 0 else 1
        if self._explicit_mechanics():
            # The explicit stepper resolves this step's dt and end time.
            return self._step_transient_coupled(step=step, t=None)
        t = self._step_end_time()

        # Explicit mechanics evaluates the BCs inside its step (it keeps the start values).
        if not getattr(self._mech_sub, "advances_time_bcs", False):
            self._update_bcs(t)

        if self._single_pass_transient_coupling:
            return self._step_transient_coupled(step=step, t=t)

        old_snapshots = self._get_field_snapshots()

        converged = False
        stagger_iters = 0
        thermal_this_step = self._thermal_op is not None and step % self._n_T_skip == 0
        thermal_transient = thermal_this_step and self._begin_thermal_step()
        # A failed local return fails the step: it is reported unconverged and not archived.
        material_flags = self._reset_material_flags()
        material_failure = None

        try:
            for stagger_iter in range(self._max_stagger):
                stagger_iters = stagger_iter + 1
                self._phase_linear_failed = False  # n_phi_skip may skip the phase-field solve

                # Reads Phi and, in coupled mode, Phi_shear.
                self._solve_mechanical()
                material_failure = self._read_material_failure(material_flags)
                if material_failure is not None:
                    break

                if self._pf_op is not None and step % self._n_phi_skip == 0:
                    dphi_s, dphi_sh = self._drive_phase_field(t=t)
                    # Unused: convergence is the multi-field snapshot check below.
                    _ = (dphi_s, dphi_sh)

                if thermal_this_step:
                    self._solve_thermal()

                new_snapshots = self._get_field_snapshots()
                converged = self._check_stagger_convergence(new_snapshots, old_snapshots)
                # A small change says nothing when a linear solve of the pass failed.
                converged = converged and not self._failed_linear_solves()

                if converged:
                    break
                if self._nonfinite_change() and self._cutback_config() is not None:
                    break  # further passes cannot recover; the step is cut

                old_snapshots = new_snapshots
        except _FIELD_SOLVE_ERRORS as error:
            return self._failed_field_solve(error, step=step, t=t, passes=stagger_iters)
        finally:
            if thermal_transient:
                self._thermal_op.use_steady()

        if material_failure is not None:
            return self._local_failure_result(material_failure, step=True)
        if not converged:
            return self._exhausted_stagger(step=step, t=t, passes=stagger_iters)

        self._settle_mechanical_state()
        rejected = self._refuse_failed_returns(step=step, t=t)
        if rejected is not None:
            return rejected
        self._archive_state()
        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=True,
            iterations=stagger_iters,
            residual_norm=0.0,
        )

    def _rejected_step(
        self,
        failure: str,
        *,
        step: int,
        t: float,
        passes: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> StepResult:
        """A failed trial for the cut-back loop, which rolls it back and quotes ``failure``."""
        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=False,
            iterations=passes,
            residual_norm=math.inf,
            metadata={**(metadata or {}), "coupled_failure": failure},
            solver_failed=True,
        )

    def _failed_field_solve(
        self, error: RuntimeError, *, step: int, t: float, passes: int = 0
    ) -> StepResult:
        """Reject the trial of a failed field solve; without cut-back the error stops the run."""
        if self._cutback_config() is not None:
            return self._rejected_step(str(error), step=step, t=t, passes=passes)
        if self._quasi_static_stagger() or self._implicit_transient():
            raise type(error)(f"{error} {_CUTBACK_HINT}") from error
        raise error

    def _nonfinite_change(self) -> bool:
        """Whether the last pass left a NaN or an infinity in a field, from its change alone.

        A relative change is NaN then: an infinity stands in its numerator and denominator. The
        phase-field change is absolute, so an infinity there counts as well.
        """
        return any(
            math.isnan(change) or (name == "phase_field" and math.isinf(change))
            for name, (change, _) in self._stagger_measures.items()
        )

    def _failed_linear_solves(self) -> str:
        """The linear solves of the last pass that reported failure, named; empty if none did."""
        failed = []
        if self._mech_linear_failed:
            failed.append("mechanical")
        if self._phase_linear_failed:
            failed.append("phase-field")
        return " and ".join(failed)

    def _exhausted_stagger(self, *, step: int, t: float, passes: int) -> StepResult:
        """Apply ``solver.thermal.on_stagger_failure`` to a quasi-static step out of passes.

        ``accept_last`` keeps the last pass and, because the run loop continues from it, commits
        it exactly as a converged step is committed; the step is still reported as not
        converged. Under ``raise`` the step fails: it is cut with ``solver.time.cutback`` on and
        stops the run otherwise. A last pass whose mechanical or phase-field linear solve failed
        never counts as converged and is never committed. With cut-back on it is cut under
        either policy, as is a pass with a non-finite field; off, ``accept_last`` leaves its
        trial state in the current fields and marks the result ``solver_failed``. Whether the
        last pass is committed is decided by ``_keeps_step``, the archive test of every implicit
        route. see lesson L20261107-6h2v
        """
        changes = ", ".join(
            f"{name} {change:.3e} (tol {tol:.1e}, {_STAGGER_TOL_KEYS[name]})"
            for name, (change, tol) in self._stagger_measures.items()
        )
        where = f"step {step} (t={t:.6g}, dt={self._dt:.6g})"
        failed = self._failed_linear_solves()
        linear_note = f"; the last {failed} linear solve failed" if failed else ""
        if self._mech_linear_failed and self._mech_linear_detail:
            linear_note += f" (mechanical: {self._mech_linear_detail})"
        singular_note = ""
        if getattr(self.components.solvers, "direct", False) is True:
            singular_note = (
                " With solver.mechanical.linear_solver: direct, a mode without stiffness (a body "
                "that is not fully held, or a few HEX20 elements with the 2x2x2 rule) takes an "
                "arbitrary amplitude in every pass, so the stagger cannot converge."
            )
        metadata = {
            "stagger": {
                "passes": passes,
                "changes": {name: change for name, (change, _) in self._stagger_measures.items()},
            }
        }
        nonfinite = self._nonfinite_change()
        if self._cutback_config() is not None and (
            failed or nonfinite or self._on_stagger_failure == "raise"
        ):
            outcome = "gave a non-finite field" if nonfinite else "did not converge"
            remark = f" [{singular_note.strip()}]" if singular_note else ""
            return self._rejected_step(
                f"the thermo-mechanical stagger {outcome} after {passes} passes "
                f"({changes}){linear_note}{remark}",
                step=step,
                t=t,
                passes=passes,
                metadata=metadata,
            )
        if self._on_stagger_failure == "raise":
            commits = (
                "go on without committing this pass" if failed else "keep and commit the last pass"
            )
            raise RuntimeError(
                f"Quasi-static thermo-mechanical stagger did not converge at {where} after "
                f"{passes} passes (solver.damage.max_stagger={self._max_stagger}): "
                f"{changes}{linear_note}. Set solver.thermal.on_stagger_failure: accept_last "
                f"to {commits}, or raise solver.damage.max_stagger.{singular_note} {_CUTBACK_HINT}"
            )
        if not self._keeps_step(solver_failed=bool(failed), converged=False):
            logger.warning(
                "Thermo-mechanical stagger did not converge at %s after %d passes (%s)%s: the "
                "step is not committed.%s",
                where,
                passes,
                changes,
                linear_note,
                singular_note,
            )
            return StepResult(
                step=step,
                time=t,
                dt=self._dt,
                converged=False,
                iterations=passes,
                metadata=metadata,
                solver_failed=bool(failed),
            )
        logger.warning(
            "Thermo-mechanical stagger did not converge at %s after %d passes (%s); the last "
            "pass is kept and committed (solver.thermal.on_stagger_failure: accept_last).%s",
            where,
            passes,
            changes,
            singular_note,
        )
        self._settle_mechanical_state()
        rejected = self._refuse_failed_returns(step=step, t=t)
        if rejected is not None:
            return rejected
        self._archive_state()
        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=False,
            iterations=passes,
            metadata=metadata,
        )

    def _step_transient_coupled(self, *, step: int, t: float | None) -> StepResult:
        """Advance transient mechanics once, then update phase field and thermal once.

        ``t is None`` on explicit mechanics: the stepper chooses the step's dt and end time,
        and the thermal update takes that same dt (the explicit-thermal stability limit is
        checked against it). An explicit phase-field stepper also runs the phase field (its
        stagger iteration and erosion included), so it is not solved again here. See lesson
        L20261111-epwy.

        With implicit-dynamic mechanics and ``solver.time.cutback`` on, a failed phase-field or
        thermal solve is cut like a failed Newton solve.
        """
        phase_timings: dict[str, float] = {}

        self._emit_live_phase_progress(step, "begin mechanical")
        phase_t0 = time.perf_counter()
        if t is None:
            mech_result = self._mech_sub.advance_explicit(self._time, step)
            self.dt = mech_result.metadata["dt"]
            t = mech_result.metadata["time"]
            self._check_thermal_dt(self._dt)
        else:
            mech_result = self._solve_mechanical(time=t)
        phase_timings["mechanical_s"] = time.perf_counter() - phase_t0
        self._emit_live_phase_progress(
            step,
            f"mechanical done wall_s={phase_timings['mechanical_s']:.3f}",
        )
        thermal_result: Any = None
        converged = bool(getattr(mech_result, "converged", True))

        # Explicit phase-field mechanics: the stepper already ran the phase field and erosion.
        stepped_phase = bool(getattr(self._mech_sub, "advances_phase_field", False))
        self._phase_linear_failed = False
        if self._pf_op is not None and step % self._n_phi_skip == 0 and not stepped_phase:
            self._emit_live_phase_progress(step, "begin phase_field")
            phase_t0 = time.perf_counter()
            try:
                self._drive_phase_field(t=t)
            except PhaseFieldSolveError as error:
                return self._failed_field_solve(error, step=step, t=t)
            phase_timings["phase_field_s"] = time.perf_counter() - phase_t0
            self._emit_live_phase_progress(
                step,
                f"phase_field done wall_s={phase_timings['phase_field_s']:.3f}",
            )

        if (
            self._thermal_op is not None
            and step % self._n_T_skip == 0
            and (not self._checked_coupled_trial or converged)
        ):
            self._emit_live_phase_progress(step, "begin thermal")
            phase_t0 = time.perf_counter()
            try:
                thermal_result = self._solve_thermal(time=t)
            except ThermalSolveError as error:
                return self._failed_field_solve(error, step=step, t=t)
            phase_timings["thermal_s"] = time.perf_counter() - phase_t0
            self._emit_live_phase_progress(
                step,
                f"thermal done wall_s={phase_timings['thermal_s']:.3f}",
            )

        mech_failed = (
            not converged
            if self._checked_coupled_trial
            else (
                mech_result is not None
                and newton_failed(
                    converged, (getattr(mech_result, "metadata", None) or {}).get("status")
                )
            )
        )
        phase_cut = self._phase_linear_failed and self._cutback_config() is not None
        if phase_cut:
            converged = False
        elif self._phase_linear_failed:
            # One pass per step: nothing repeats the solve, so the step is reported unconverged.
            converged = False
            logger.warning(
                "The phase-field linear solve failed at step %d (t=%.6g, dt=%.6g): the step is "
                "reported as not converged. Raise solver.damage.phi_solver.maxiter or loosen its "
                "rtol.",
                step,
                t,
                self._dt,
            )
        mech_meta = getattr(mech_result, "metadata", None)
        if isinstance(mech_meta, dict):
            mech_meta.setdefault("phase_timings", phase_timings)
        metadata = {
            "solver_diagnostics": {
                "mode": "transient_single_pass",
                "mechanical": getattr(mech_result, "metadata", {}),
                "thermal": getattr(thermal_result, "metadata", {})
                if thermal_result is not None
                else {},
                "phase_timings": phase_timings,
            }
        }
        if phase_cut and not mech_failed:
            metadata["coupled_failure"] = "the phase-field linear solve failed"
        failed = mech_failed or phase_cut
        self._emit_transient_solver_diagnostics(
            step=step,
            converged=converged,
            mech_result=mech_result,
            thermal_result=thermal_result,
        )

        # Commit every kept step (_keeps_step): a 'stagnated' mechanical solve is not cut back,
        # so the run goes on from it. see lesson L20261129-865q
        if self._keeps_step(solver_failed=failed, converged=converged):
            self._emit_live_phase_progress(step, "begin archive_state")
            phase_t0 = time.perf_counter()
            self._archive_state()
            phase_timings["archive_state_s"] = time.perf_counter() - phase_t0
            self._emit_live_phase_progress(
                step,
                f"archive_state done wall_s={phase_timings['archive_state_s']:.3f}",
            )

        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=converged,
            iterations=int(getattr(mech_result, "iterations", 1)),
            residual_norm=float(getattr(mech_result, "residual_norm", 0.0)),
            metadata=metadata,
            solver_failed=failed,
        )

    def finalize(self) -> None:
        """Run the explicit stepper's end-of-run hook (unconverged-stagger report, erosion log)."""
        super().finalize()
        if self._mech_sub is not None:
            self._mech_sub.finalize()

    def _emit_live_phase_progress(self, step: int, message: str) -> None:
        """Print phase-boundary progress for long transient debug runs."""
        if not self._solver_diag_print:
            return
        print(f"[solver live] step {step}: {message}", flush=True)

    def _configure_solver_diagnostics(self) -> None:
        """Enable optional transient solver diagnostics driven by ``sim.debug``."""
        self._solver_diag_enabled = False
        self._solver_diag_print = False
        self._solver_diag_path = None

        sim_dict = getattr(self._sim, "__dict__", {}) if self._sim is not None else {}
        debug_ns = sim_dict.get("debug")
        if debug_ns is None:
            return

        self._solver_diag_print = bool(getattr(debug_ns, "print_solver_diagnostics", False))
        csv_path = self._coerce_csv_path(getattr(debug_ns, "solver_iteration_csv", None))
        if csv_path is not None:
            self._solver_diag_path = csv_path
            self._start_solver_iteration_csv()

        self._solver_diag_enabled = self._solver_diag_print or self._solver_diag_path is not None

    def _emit_transient_solver_diagnostics(
        self,
        *,
        step: int,
        converged: bool,
        mech_result: Any,
        thermal_result: Any | None,
    ) -> None:
        """Write/print transient single-pass convergence history when enabled."""
        if not self._solver_diag_enabled:
            return

        rows: list[dict[str, Any]] = []

        for row in getattr(mech_result, "metadata", {}).get("history_rows", []):
            rows.append(
                {
                    "step": int(step),
                    "physics": "mechanical",
                    "solver_iter": int(row.get("iter", len(rows) + 1)),
                    "converged": bool(getattr(mech_result, "converged", True)),
                    "residual_norm": float(row.get("residual_norm", 0.0)),
                    "relative_residual": float(row.get("relative_residual", 0.0)),
                    "field_change": float(row.get("field_change", 0.0)),
                    "status": str(row.get("status", "unknown")),
                }
            )

        for row in getattr(thermal_result, "metadata", {}).get("history_rows", []):
            rows.append(
                {
                    "step": int(step),
                    "physics": "thermal",
                    "solver_iter": int(row.get("iter", 1)),
                    "converged": bool(getattr(thermal_result, "converged", True)),
                    "residual_norm": float(row.get("residual_norm", 0.0)),
                    "relative_residual": float(row.get("relative_residual", 0.0)),
                    "field_change": float(row.get("field_change", 0.0)),
                    "status": str(row.get("status", "unknown")),
                }
            )

        if self._solver_diag_path is not None and rows:
            with self._solver_diag_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(self._solver_diag_fieldnames),
                )
                writer.writerows(rows)

        if not self._solver_diag_print:
            return

        phase_timings = None
        mech_meta = getattr(mech_result, "metadata", {})
        if isinstance(mech_meta, dict):
            phase_timings = mech_meta.get("phase_timings")

        mech_iters = int(getattr(mech_result, "iterations", 0))
        mech_res = float(getattr(mech_result, "residual_norm", 0.0))
        thermal_res = (
            float(getattr(thermal_result, "residual_norm", 0.0))
            if thermal_result is not None
            else float("nan")
        )
        print(
            f"[solver diagnostics] step {step}: mode=transient_single_pass, "
            f"converged={converged}, mech_iters={mech_iters}, "
            f"mech_res={mech_res:.6e}, thermal_res={thermal_res:.6e}",
            flush=True,
        )
        if isinstance(phase_timings, dict) and phase_timings:
            parts = [f"{name}={value:.3f}s" for name, value in phase_timings.items()]
            print(f"  phase timings: {'; '.join(parts)}", flush=True)
        for row in rows:
            print(
                "  "
                f"{row['physics']:<10s} "
                f"iter={int(row['solver_iter']):02d} "
                f"res={float(row['residual_norm']):.6e} "
                f"rel={float(row['relative_residual']):.6e} "
                f"dfield={float(row['field_change']):.6e} "
                f"status={row['status']}",
                flush=True,
            )

    def _solve_mechanical(self, time: float | None = None) -> Any:
        """Solve mechanical equilibrium (sub-solver for transient, else one projected solve).

        The tangent is singular on Dirichlet DOFs, so residual, matvec and
        increment are projected through the constraint policy. With a phase field the
        projected solve ends with one more residual evaluation at the solved displacement, so
        the PF drive reads the strain and stress of that displacement.

        A Krylov solve takes the deck's preconditioner, refreshed on every pass, and its
        ``nk_krylov_maxiter`` and ``atol`` when the deck sets them (:func:`_krylov_solve_kwargs`).

        Under ``linear_solver: direct`` the factors follow the operator's tangent revision,
        and a solve that fails or is not certified raises :class:`MechanicalSolveError`: its
        increment is never applied, and ``_step`` cuts the step or stops the run.
        """
        if self._mech_op is None:
            return

        sim = self._sim
        if sim is None:
            return

        if self._mech_sub is not None:
            self._mech_sub._debug_step_hint = self._step_count or None
            return self._mech_sub.step(self._time if time is None else time, self._dt)

        solver_set = self.components.solvers
        linear = solver_set.linear
        if linear is None:
            if getattr(solver_set, "direct", False) is True:
                raise RuntimeError("linear_solver 'direct': the thermal stagger has no solver")
            return
        direct = getattr(type(linear), "IS_DIRECT", False) is True

        mech_op = self._mech_op
        constraints = self._get_constraints()

        # Lift the current prescribed displacements first; time-dependent
        # updaters only mutate ``constraint.xD``.
        if constraints is not None:
            constraints.apply_state(sim.Displacement, sim)

        sim.dt = self._dt  # rate-aware constitutive calls read sim.dt
        # Residual first: the TL plastic tangents read the stress of the last residual.
        # see lesson L20261129-7mrx
        mech_op.assemble_residual(x=None, state=None, out_r=None)
        # Each pass is one Newton correction, so its tangent must be the current state's.
        mech_op.update_operator(state=None, policy=self._tangent_policy)

        if constraints is not None:
            constraints.project_free(sim.Force, sim.Force)

        if constraints is not None:

            def projected_matvec(y, x):
                constraints.project_free(x, x)
                mech_op.apply_A(x, None, y)
                constraints.project_free(y, y)

            linear.set_operator(projected_matvec)
        else:
            linear.set_operator(lambda y, x: mech_op.apply_A(x, None, y))

        # K dU = -R: negate Force in place, solve, restore.
        negate_field(sim.Force)
        sim.dU.fill(0.0)
        self._mech_linear_detail = ""
        if direct:
            linear.factorize()  # a no-op while the tangent revision stands
            result = linear.solve(sim.Force, sim.dU, atol=self.config.solver.mechanical.atol)
        else:
            mech_cfg = _mechanical_solver_config(self)
            precond = _projected_preconditioner(solver_set, mech_cfg, constraints)
            if precond is not None:
                precond.assemble()  # from the tangent of this pass, as Newton does per iteration
            solve_kwargs = _krylov_solve_kwargs(mech_cfg, precond)
            result = linear.solve(sim.Force, sim.dU, **solve_kwargs)
            if linear_solve_failed(result):
                self._mech_linear_detail = _krylov_failure_detail(
                    mech_cfg, solve_kwargs, result, float(np.linalg.norm(sim.Force.to_numpy()))
                )
        self._mech_linear_failed = linear_solve_failed(result)
        negate_field(sim.Force)
        if direct and self._mech_linear_failed:
            sim.dU.fill(0.0)
            diag = linear.last_solve_diagnostics
            raise MechanicalSolveError(
                f"The direct mechanical solve failed at step {max(self._step_count, 1)} "
                f"(dt={self._dt:.6g}): info={int(result[0])}, residual "
                f"{diag['residual']:.3e} against {diag['threshold']:.3e}, "
                f"{linear.n_failed_factorizations} failed factorisation(s). The step is not "
                "committed (solver.mechanical.linear_solver: direct)."
            )

        if constraints is not None:
            constraints.project_free(sim.dU, sim.dU)

        if hasattr(sim, "update_displacement"):
            sim.update_displacement()
        elif hasattr(sim, "Displacement") and hasattr(sim, "dU"):
            u = sim.Displacement.to_numpy()
            du = sim.dU.to_numpy()
            sim.Displacement.from_numpy(u + du)

        if constraints is not None:
            constraints.apply_state(sim.Displacement, sim)

        if self._pf_op is not None:
            # The residual above wrote Sim.Strain / Sim.Stress at the displacement before this
            # solve. The PF pass that follows reads its drive from them, so evaluate them at the
            # solved displacement: drive, temperature and displacement then belong to one state.
            mech_op.assemble_residual(x=None, state=None, out_r=None)

    def _settle_mechanical_state(self) -> None:
        """Evaluate the residual at the displacement and temperature a quasi-static step commits.

        Each stagger pass evaluates the residual before its linear solve, so after the last pass
        ``Stress``, ``Strain``, ``PEEQ`` and ``EigTemp`` still belong to the displacement before
        the last correction and to the temperature before the last thermal solve. Committing
        them as they stand archives a stress that is off by the last correction (of the order
        of the stagger tolerance) and makes the committed values depend on the Newton path,
        e.g. on which stress the tangent reads. One residual at the final iterate makes the
        committed state that of the committed displacement. The phase-field route is left as
        it is: its pass already ends with a residual at the solved displacement, which the
        phase-field drive reads.
        """
        if self._mech_op is None or self._sim is None:
            return
        if self._mech_sub is not None or self._pf_op is not None:
            return
        self._sim.dt = self._dt  # rate-aware constitutive calls read sim.dt
        self._mech_op.assemble_residual(x=None, state=None, out_r=None)

    def _refuse_failed_returns(self, *, step: int, t: float) -> StepResult | None:
        """Refuse the state about to be archived when a local return failed in it.

        Reads the flags of the last residual assembly: of :meth:`_settle_mechanical_state`, or
        of the last pass on the phase-field route. Returns the rejected trial for the cut-back
        loop, or None when every return converged; without cut-back a failed return stops the
        run. The caller archives nothing on a rejection.
        """
        failure = self._read_material_failure(grouped_failure_flags(self._mech_op))
        if failure is None and accepted_return_failed(self._mech_op):
            failure = ACCEPTED_RETURN_FAILURE
        if failure is None:
            return None
        if self._cutback_config() is not None:
            return self._rejected_step(failure, step=step, t=t)
        raise RuntimeError(
            f"Quasi-static thermo-mechanical step {step} (t={t:.6g}, dt={self._dt:.6g}) is not "
            f"accepted: {failure}. The step is not committed and the run stops. Use a smaller "
            f"solver.time.dt. {_CUTBACK_HINT}"
        )

    def _get_constraints(self) -> Any:
        """Return the active Dirichlet constraint policy, or None."""
        bc_ctx = self.components.bc_context
        if bc_ctx is None:
            return None
        if hasattr(bc_ctx, "get_constraints"):
            return bc_ctx.get_constraints("displacement")
        return getattr(bc_ctx, "constraints", None)

    def _get_field_constraints(self, field: str) -> Any:
        """Return field-specific Dirichlet constraints, or None."""
        bc_ctx = self.components.bc_context
        if bc_ctx is None:
            return None
        if hasattr(bc_ctx, "get_constraints"):
            return bc_ctx.get_constraints(field)
        field_constraints = getattr(bc_ctx, "field_constraints", None)
        if field_constraints is None:
            return None
        return field_constraints.get(field)

    def _drive_phase_field(self, *, t: float) -> tuple[float, float]:
        """Run one PF update for the active drivers; return ``(dphi_s, dphi_sh)``.

        Coupled mode uses the per-driver ``PFFSubSolver`` instances; single mode
        uses this strategy's history/solve/irreversibility helpers. ``dphi_sh``
        is 0.0 outside coupled mode. ``_phase_linear_failed`` records a failed solve.
        """
        dphi_s = 0.0
        dphi_sh = 0.0

        if self._coupled_pf and self._pff_sub_spall is not None:
            result_s = self._pff_sub_spall.step(t, self._dt)
            dphi_s = float(getattr(result_s, "field_change", 0.0))
            failed = not getattr(result_s, "converged", True)
            if self._pff_sub_shear is not None:
                result_sh = self._pff_sub_shear.step(t, self._dt)
                dphi_sh = float(getattr(result_sh, "field_change", 0.0))
                failed = failed or not getattr(result_sh, "converged", True)
            self._phase_linear_failed = failed
            return dphi_s, dphi_sh

        self._update_history(SPALL)
        self._solve_phase_field(SPALL)
        self._enforce_irreversibility(SPALL)
        return dphi_s, dphi_sh

    def _update_history(self, field_tag: FieldTriplet = SPALL) -> None:
        """Set ``H = max(H0, drive)`` for one driver on device when the route uses history."""
        if not self._uses_history:
            return
        op = self._pf_op_shear if field_tag == SHEAR else self._pf_op
        update_history(self._sim, op, field_tag)

    def _solve_phase_field(self, field_tag: FieldTriplet = SPALL) -> float:
        """Solve the PF problem for one driver; return its phi change.

        ``_phase_linear_failed`` records whether the history CG reported failure; a box solve
        that fails raises instead.
        """
        op = self._pf_op_shear if field_tag == SHEAR else self._pf_op
        report: dict[str, Any] = {}
        result = solve_phase_field(
            self._sim,
            self.components.solvers.damage,
            op,
            logger=None,
            return_phi_change=True,
            fields=field_tag,
            preconditioner=getattr(self.components.solvers, "damage_preconditioner", None),
            solve_kwargs=damage_solve_kwargs_of(self.components.solvers),
            report=report,
        )
        self._phase_linear_failed = linear_solve_failed(report.get("history_result"))
        return float(result) if isinstance(result, (int, float)) else 0.0

    def _enforce_irreversibility(self, field_tag: FieldTriplet = SPALL) -> None:
        """Enforce ``phi >= phi_old`` for one driver."""
        sim = self._sim
        if sim is None:
            return

        if field_tag == SPALL and hasattr(sim, "Enforce_Phi_Irreversibility"):
            sim.Enforce_Phi_Irreversibility()
            return

        phi = getattr(sim, field_tag.phi, None)
        phi0 = getattr(sim, field_tag.phi0, None)
        if phi is None or phi0 is None:
            return

        elementwise_max_field(phi, phi0)

    def _begin_thermal_step(self) -> bool:
        """Switch the thermal operator to backward Euler for this quasi-static step; call before the stagger loop.

        The operator archives ``T_n`` = the temperature at the start of the step, once: the loop
        solves the thermal step once per pass and every pass must use the same old state (each
        pass is a Newton correction towards one implicit step). A retry after a rollback calls
        this again, from the restored temperature and with the cut dt. ``T_n`` equals
        ``Temperature0`` when the previous step was archived; after a kept step that was not
        committed (its last mechanical linear solve failed) ``Temperature0`` is stale and
        restarting from it would drop that step's heat evolution. Returns whether the operator
        is now transient (the caller restores ``use_steady``).
        """
        op = self._thermal_op
        if op is None or not hasattr(op, "begin_backward_euler_step"):
            return False
        op.begin_backward_euler_step(self._dt)
        return True

    def _solve_thermal(self, time: float | None = None) -> Any:
        """Solve the thermal step: the sub-solver on the transient routes, else one projected linear solve.

        On the quasi-static stagger route the operator is the backward-Euler ``C/dt + K`` set up
        by :meth:`_begin_thermal_step` (``r = C (T - T_n)/dt + K T - Q - f_ext``), so each pass is a
        Newton correction towards the same implicit step; see lesson L20261107-k7z2.
        """
        if self._thermal_sub is not None:
            return self._thermal_sub.step(self._time if time is None else time, self._dt)

        sim = self._sim
        thermal_op = self._thermal_op
        thermal_constraints = self._get_field_constraints("temperature")

        if thermal_constraints is not None:
            thermal_constraints.apply_state(sim.Temperature, sim)

        sim.dt = self._dt
        thermal_op.update_operator(state=sim)
        thermal_op.assemble_residual(x=sim.Temperature, state=sim, out_r=sim.Residual_T)

        if thermal_constraints is not None:
            thermal_constraints.project_free(sim.Residual_T, sim.Residual_T)

        thermal_solver = getattr(self.components.solvers, "thermal", None)
        if thermal_solver is not None and sim is not None:
            if thermal_constraints is not None:

                def projected_matvec(y, v):
                    thermal_constraints.project_free(v, v)
                    thermal_op.apply_A(v, sim, y)
                    thermal_constraints.project_free(y, y)

                thermal_solver.set_operator(projected_matvec)
            else:
                thermal_solver.set_operator(lambda y, v: thermal_op.apply_A(v, sim, y))
            # K dT = -R: negate Residual_T in place, solve, restore.
            negate_field(sim.Residual_T)
            sim.dTemperature.fill(0.0)
            solve_kwargs = implicit_solve_kwargs(
                self.config.solver.thermal,
                getattr(self.components.solvers, "thermal_preconditioner", None),
                thermal_op,
            )
            try:
                outcome = thermal_solver.solve(sim.Residual_T, sim.dTemperature, **solve_kwargs)
            finally:
                negate_field(sim.Residual_T)
            raise_on_failed_linear_solve(outcome, "backward-Euler", self._time, self._dt)

            if thermal_constraints is not None:
                thermal_constraints.project_free(sim.dTemperature, sim.dTemperature)

            T = sim.Temperature.to_numpy()
            dT = sim.dTemperature.to_numpy()
            sim.Temperature.from_numpy(T + dT)
            if thermal_constraints is not None:
                thermal_constraints.apply_state(sim.Temperature, sim)

            return {
                "converged": True,
                "iterations": 1,
                "residual_norm": float(np.linalg.norm(sim.Residual_T.to_numpy())),
                "field_change": float(np.linalg.norm(dT)),
                "metadata": {
                    "history_rows": [
                        {
                            "iter": 1,
                            "residual_norm": float(np.linalg.norm(sim.Residual_T.to_numpy())),
                            "relative_residual": 1.0,
                            "field_change": float(np.linalg.norm(dT)),
                            "status": "implicit",
                        }
                    ]
                },
            }

        return None

    def _get_field_snapshots(self) -> dict[str, np.ndarray]:
        """Return copies of the active fields (displacement, phi, phi_shear, temperature)."""
        snapshots: dict[str, np.ndarray] = {}
        sim = self._sim
        if sim is None:
            return snapshots

        if hasattr(sim, "Displacement"):
            snapshots["displacement"] = sim.Displacement.to_numpy().copy()

        if self._pf_op is not None and hasattr(sim, "Phi"):
            snapshots["phi"] = sim.Phi.to_numpy().copy()

        if self._coupled_pf and self._pf_op_shear is not None and hasattr(sim, "Phi_shear"):
            snapshots["phi_shear"] = sim.Phi_shear.to_numpy().copy()

        if self._thermal_op is not None and hasattr(sim, "Temperature"):
            snapshots["temperature"] = sim.Temperature.to_numpy().copy()

        return snapshots

    def _check_stagger_convergence(
        self,
        new_snapshots: dict[str, np.ndarray],
        old_snapshots: dict[str, np.ndarray],
    ) -> bool:
        """Return whether every active field changed less than its tolerance (L2 norm).

        All norms are nodal L2 norms over the ``n`` nodes.

        * Displacement: the relative change ``||u_k - u_(k-1)|| / max(||u_k||, 1e-6 * D *
          sqrt(n))`` with ``solver.mechanical.stagger_tol``, ``D`` the diagonal of the
          reference bounding box. The measure is dimensionless and does not depend on the
          unit system or on the mesh size. The floor is the norm of a field that moves every
          node by a millionth of ``D``, so a body at rest with round-off displacements
          converges on the first check instead of dividing noise by noise. Without mesh
          coordinates the floor is zero.
        * ``phi`` and ``phi_shear``: the absolute L2 change with ``solver.damage.stagger_tol``
          (1e-6 without a damage block); the fields are bounded by 0 and 1. They share one
          combined-max check, so a divergent shear field cannot mask spall.
        * Temperature: the relative change ``||T_k - T_(k-1)|| / max(||T_k||, 1 K * sqrt(n))``
          with ``solver.thermal.stagger_tol``: kelvin values sit far from zero, so an absolute
          change would stall at the round-off of the field under a tight tolerance and scale
          with the mesh size; the floor is the norm of a uniform 1 K field, which keeps a field
          near 0 K well-posed.
        """
        self._stagger_measures = {}
        if not new_snapshots or not old_snapshots:
            return True

        tol_map: dict[str, float] = {
            "displacement": self._mech_tol,
            "phi": self._stagger_tol,
            "phi_shear": self._stagger_tol,
            "temperature": self._thermal_tol,
        }

        all_converged = True
        pf_combined_max = 0.0
        pf_seen = False

        for field_name, new_val in new_snapshots.items():
            old_val = old_snapshots.get(field_name)
            if old_val is None:
                continue

            diff = float(np.linalg.norm(new_val - old_val))
            if field_name == "temperature":
                floor = math.sqrt(new_val.size) * _TEMPERATURE_FLOOR_K
                diff /= max(float(np.linalg.norm(new_val)), floor)
            elif field_name == "displacement":
                n_nodes = new_val.shape[0] if new_val.ndim > 1 else new_val.size
                floor = math.sqrt(n_nodes) * self._displacement_floor
                scale = max(float(np.linalg.norm(new_val)), floor)
                if scale > 0.0:
                    diff /= scale
                elif diff > 0.0:
                    diff = math.inf
            tol = tol_map.get(field_name, self._stagger_tol)

            if field_name in ("phi", "phi_shear"):
                pf_seen = True
                # A NaN is kept as the maximum, so the field does not count as converged.
                if math.isnan(diff) or diff > pf_combined_max:
                    pf_combined_max = diff
                logger.debug(
                    "Stagger convergence [%s] (PF combined-max): ||delta||=%.6e, tol=%.2e",
                    field_name,
                    diff,
                    tol,
                )
                continue

            self._stagger_measures[field_name] = (diff, tol)
            field_converged = diff < tol
            logger.debug(
                "Stagger convergence [%s]: ||delta||=%.6e, tol=%.2e, %s",
                field_name,
                diff,
                tol,
                "CONVERGED" if field_converged else "NOT converged",
            )

            if not field_converged:
                all_converged = False

        if pf_seen:
            self._stagger_measures["phase_field"] = (pf_combined_max, self._stagger_tol)
            pf_converged = pf_combined_max < self._stagger_tol
            logger.debug(
                "Stagger convergence [PF combined-max]: %.6e, tol=%.2e, %s",
                pf_combined_max,
                self._stagger_tol,
                "CONVERGED" if pf_converged else "NOT converged",
            )
            if not pf_converged:
                all_converged = False

        return all_converged

    def _reference_diagonal(self) -> float:
        """Diagonal of the reference bounding box of the mesh nodes, 0.0 when unavailable.

        Reads the mesh coordinates (``components.mesh.XYZnp``), else the ``position`` field.
        """
        candidates = []
        mesh = getattr(self.components, "mesh", None)
        if mesh is not None:
            candidates.append(lambda: getattr(mesh, "XYZnp", None))
        if self._sim is not None and hasattr(self._sim, "position"):
            candidates.append(lambda: self._sim.position.to_numpy())
        for read in candidates:
            try:
                xyz = np.asarray(read(), dtype=np.float64)
            except (TypeError, ValueError, AttributeError):
                continue
            if xyz.ndim == 2 and xyz.shape[0] > 0 and np.all(np.isfinite(xyz)):
                return float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
        return 0.0

    def _update_bcs(self, t: float) -> None:
        """Update time-dependent BC values."""
        for tbc in self.components.time_bcs:
            tbc(t)

    def _archive_pairs(self) -> list[tuple[str, str]]:
        """``(current, old)`` field-name pairs that :meth:`_archive_state` copies.

        All physics: the explicit mechanics stepper defers its archive to this owner.
        """
        from tifem.Sim_managers.allocation.field_registry import config_old_state_pairs

        return config_old_state_pairs(self.config)

    def _archive_state(self) -> None:
        """Swap old/new state pairs from the field registry and commit the element history.

        Called once per accepted step. The history (cohesive largest opening and damage) is
        committed at the accepted displacement through the operator's ``commit_step``. The
        explicit mechanics stepper commits it inside its own step, so it is not repeated here.
        """
        from tifem.Sim_managers.strategies.base import swap_state_fields

        self._sync_gp_temperature(archive=False)
        swap_state_fields(self._sim, self._archive_pairs())
        if self._explicit_mechanics():
            return
        commit_step = getattr(self._mech_op, "commit_step", None)
        if callable(commit_step):
            commit_step(self._sim)

    def _sync_gp_temperature(self, *, archive: bool) -> None:
        """Set ``El_Temp`` to the nodal ``Temperature`` interpolated to the Gauss points (thermal + plasticity only).

        The return map heats ``El_Temp`` by the step's adiabatic increment and publishes the same
        heat to ``Heat_Source``; the thermal step has put it into ``Temperature``. Resetting
        ``El_Temp`` here, before the archive swap, makes the next step's return map (which reads
        the archive ``El_Temp0`` on implicit routes, the live field on explicit ones) start from
        the conducted global temperature, so the heat is not counted twice and thermal softening
        sees conduction. ``archive`` also copies it into ``El_Temp0`` (initialisation, where no
        swap follows).
        """
        sim = self._sim
        op = self._thermal_op
        if op is None or sim is None or self._mech_op is None:
            return
        if not (hasattr(sim, "El_Temp") and hasattr(sim, "T_GP")):
            return
        integrator = getattr(op, "integrator", None)
        if integrator is None or not hasattr(integrator, "interpolate_T_to_GP"):
            return
        if not self._checked_coupled_trial:
            integrator.interpolate_T_to_GP()
        sim.El_Temp.copy_from(sim.T_GP)
        if archive and hasattr(sim, "El_Temp0"):
            sim.El_Temp0.copy_from(sim.El_Temp)

    def _get_mesh(self) -> _DumpMeshView | None:
        """Provide the checked standalone thermal mesh to the raw output writer."""
        view = super()._get_mesh()
        if view is not None or self.config.output.format != "vtu":
            return view
        sim = self._sim
        mesh = getattr(self.components, "mesh", None)
        if (
            self._checked_standalone_thermal
            and mesh is not None
            and hasattr(sim, "position")
            and hasattr(sim, "ICON")
        ):
            return _DumpMeshView(sim=sim, mesh=mesh, append_output=True)
        return None

    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Return the output fields.

        Phase-field keys: single mode ``phi``/``phase_field`` and ``history``;
        coupled mode ``phi_spall``, ``phi_shear``, ``history_spall``,
        ``history_shear``; plus the allocated drive state (``w_p_dev``, ``w_p_vol_tensile``,
        ``psi_vol_eos_full``, ``e_int_eos``) and, with ``damage.erosion``, ``eroded``.
        """
        sim = self._sim
        fields: dict[str, np.ndarray] = {}

        if sim is None:
            return fields

        base_names: dict[str, tuple[str, ...]] = {
            **MECHANICS_OUTPUT_NAMES,
            "EPrate": ("eprate",),
            "Temperature": ("temperature",),
        }

        output_names = {**base_names, **phase_field_output_names(self._coupled_pf)}
        support = ThermalSupport.for_sim(sim)
        for attr_name, aliases in output_names.items():
            if (
                attr_name == "Temperature"
                and support is not None
                and not self._wants_output(*aliases)
            ):
                continue
            data = mesh_order_numpy(sim, attr_name)
            if data is not None:
                for alias in aliases:
                    fields[alias] = data

        if support is not None and self._wants_output("temperature_active"):
            fields["temperature_active"] = (support.dofs.node2dof >= 0).astype(np.int32)
        # See lesson L20261111-cvkd.
        if self._wants_output("temperature_gp"):
            if support is not None or self._checked_standalone_thermal:
                fields["temperature_gp"] = sim.fields.to_original_numpy("T_GP")

        # Phase-field drive state and erosion flags, as the explicit phase-field route writes them.
        for attr_name, aliases in PHASE_FIELD_DRIVE_OUTPUT_NAMES.items():
            if self._wants_output(*aliases):
                data = mesh_order_numpy(sim, attr_name)
                if data is not None:
                    for alias in aliases:
                        fields[alias] = data
        erosion = getattr(self._mech_sub, "explicit_erosion", None)
        if erosion is not None:
            fields["eroded"] = eroded_output(erosion)

        # El_Temp: GP-local Taylor-Quinney temperature rise from the JC return map,
        # distinct from the nodal Temperature.
        el_temp = mesh_order_numpy(sim, "El_Temp")
        if el_temp is not None:
            fields["el_temp"] = el_temp

        # GTN damage: the fields the explicit GTN strategy writes (porosity, driver, f*, the
        # element-deletion state and, with stress nucleation, the running maximum).
        damage = getattr(self.config.physics, "damage", None)
        if damage is not None and damage.enabled and damage.model == "gtn":
            from tifem.Sim_managers.strategies._gtn_output import (
                add_gtn_output_fields,
                add_gtn_strength,
                gtn_history_output_names,
            )

            names = gtn_history_output_names(self.config, GTN_EXPLICIT_OUTPUT_NAMES)
            add_gtn_output_fields(sim, fields, names)
            add_gtn_strength(sim, self.config, fields)

        return fields
