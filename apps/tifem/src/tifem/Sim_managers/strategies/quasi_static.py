"""Quasi-static strategy (``QuasiStaticStrategy``), the production path for quasi-static runs.

Each load step applies the BC increment, solves equilibrium with the configured
``tisolvers`` nonlinear solver (the strategy only wires residual, J*v and
Dirichlet projection, INV-IMP-4), staggers with the phase field when damage is
enabled, and archives state only once converged.
"""

from __future__ import annotations

import csv
import logging
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock

import numpy as np

from tifem.Sim_managers.strategies._inner_solve_report import (
    describe_newton,
    newton_summary,
    record_inner_cap_hits,
)
from tifem.Sim_managers.strategies._material_trial import (
    ACCEPTED_RETURN_FAILURE,
    accepted_return_failed,
    grouped_failure_flags,
    rank_failure_flags,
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
    newton_converged,
    time_increment,
)
from tifem.Sim_managers.strategies.base import newton_failed as is_newton_failure
from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult
from tifem.utils.field_ops import elementwise_max_field, negate_field

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

logger = logging.getLogger(__name__)


class QuasiStaticStrategy(SolveStrategyBase):
    """Newton-Krylov load stepping for quasi-static equilibrium, with optional PF stagger."""

    # Set by initialize for a Law card; class-level so strategies built without it have it.
    _converged_steps_only = False

    def __init__(self, config: SimConfig, components: Any) -> None:
        super().__init__(config, components)
        self._mech_op: Any = None
        self._material_flags: tuple = ()
        self._pf_op: Any = None
        self._pf_op_shear: Any = None
        self._strict_pf_history = False
        self._sim: Any = None
        self._max_newton: int = 50
        self._rtol: float = 1e-8
        self._atol: float = 1e-10
        self._max_stagger: int = 1
        self._stagger_tol: float = 1e-6
        # Read from config.physics.damage in initialize().
        self._coupled_pf: bool = False
        self._uses_history: bool = False
        self._krylov_maxiter: int = 500
        self._solver_diag_enabled: bool = False
        self._solver_diag_print: bool = False
        self._solver_diag_path: Path | None = None
        self._solver_diag_fieldnames: tuple[str, ...] = (
            "step",
            "stagger_iter",
            "newton_iter",
            "newton_iters_total",
            "linear_iters",
            "nk_initial_norm",
            "nk_norm",
            "linear_initial_norm",
            "linear_norm",
            "nk_exit_flag",
            "linear_exit_flag",
            "ls_alpha",
            "ls_backtracks",
            "ls_skipped",
            "peeq_min",
            "peeq_max",
            "phi_min",
            "phi_max",
            "vm_min",
            "vm_max",
        )
        self._last_newton_diagnostics: dict[str, Any] = {}
        self._load_predictor: Any = None
        self._last_predictor: Any = None
        self._path_follower: Any = None
        self._cohesive_fraction_limit: float | None = None
        self._cohesive_driven_limit: float | None = None
        #: Trials rejected by max_cohesive_driven_damage.
        self.cohesive_driven_rejections = 0

    def run_counters(self) -> dict[str, Any]:
        """Limit and rejected (and, under energy control, capped) steps of the driven damage
        bound, when it is set."""
        counts: dict[str, Any] = {}
        if self._cohesive_driven_limit is not None:
            counts["cohesive_driven_damage"] = {
                "route": "stepped",
                "limit": self._cohesive_driven_limit,
                "rejected_attempts": self.cohesive_driven_rejections,
            }
        switch = getattr(self._path_follower, "dissipation", None)
        if getattr(switch, "max_driven_damage", None) is not None:
            counts["cohesive_driven_damage"] = {
                "route": "energy_control",
                "limit": switch.max_driven_damage,
                "rejected_attempts": switch.driven_rejections,
                "capped_steps": switch.driven_capped,
            }
        return counts

    @property
    def _path_mode(self) -> bool:
        """``solver.path: arc_length``: one accepted arc-length step per run-loop step."""
        solver = getattr(self.__dict__.get("_config"), "solver", None)
        return getattr(solver, "path", "none") == "arc_length"

    def initialize(self) -> None:
        """Set up strategy state before stepping loop."""
        time_cfg = self.config.solver.time

        if time_cfg.n_steps is not None:
            self.dt = time_cfg.total / time_cfg.n_steps
        elif isinstance(time_cfg.dt, (int, float)):
            self.dt = time_cfg.dt
        else:
            self.dt = time_cfg.total / 100

        # ``phase_field_shear`` exists only in coupled mode.
        self._mech_op = self.components.fe_operators["mechanical"]
        self._pf_op = self.components.fe_operators.get("phase_field")
        self._pf_op_shear = self.components.fe_operators.get("phase_field_shear")
        self._strict_pf_history = getattr(self._pf_op, "requires_converged_history", False) is True
        self._sim = self._mech_op.sim
        limit = getattr(getattr(time_cfg, "cutback", None), "max_cohesive_damage_fraction", None)
        if isinstance(limit, float):
            if getattr(self._sim, "cohesive_element", None) is None:
                raise ValueError(
                    "solver.time.cutback.max_cohesive_damage_fraction requires a cohesive "
                    "interface (mesh.cohesive_block or mesh.precrack_block)"
                )
            self._cohesive_fraction_limit = limit
        driven = getattr(getattr(time_cfg, "cutback", None), "max_cohesive_driven_damage", None)
        if isinstance(driven, float):
            if getattr(self._sim, "cohesive_element", None) is None:
                raise ValueError(
                    "solver.time.cutback.max_cohesive_driven_damage requires a cohesive "
                    "interface (mesh.cohesive_block or mesh.precrack_block)"
                )
            self._cohesive_driven_limit = driven
        phase_support = getattr(getattr(self._sim, "fields", None), "phase_support", None)
        from tifem.Sim_managers.allocation.phase_field_support import PhaseFieldSupport

        requested = self.output_manager.output_fields
        for block in self._element_blocks().values():
            for name in ("Stress", "Strain", "PEEQ"):
                quantity = name.lower()
                if quantity in requested and hasattr(block, name):
                    self.output_manager.include_field(f"{quantity}_{block.name}")
                    self.output_manager.include_field(f"element_ids_{block.name}")
        if isinstance(phase_support, PhaseFieldSupport):
            self.output_manager.include_field("phase_field_active_node")
            self.output_manager.include_field("phase_field_active_gp")
        self._configure_solver_diagnostics()

        mech_cfg = self.config.solver.mechanical
        self._max_newton = mech_cfg.maxiter
        self._rtol = mech_cfg.rtol
        self._atol = mech_cfg.atol
        self._krylov_maxiter = getattr(mech_cfg, "nk_krylov_maxiter", mech_cfg.maxiter)
        self._load_predictor = None
        nonlinear = getattr(self.components.solvers, "nonlinear", None)
        probes = False
        if self._on_ranks():
            self._material_flags, probes = rank_failure_flags(self._mech_op)
        else:
            self._material_flags = grouped_failure_flags(self._mech_op)
        # A Law card commits only a converged step: a stagnated solve is a failure too. The
        # method is looked up on the integrator's class, which a test double does not have.
        self._converged_steps_only = callable(
            getattr(type(getattr(self._mech_op, "integrator", None)), "commit_law_state", None)
        )
        self._law_grid = None
        if self._converged_steps_only and not self._path_mode:
            # A Law card runs the step count its config check accepted: n_steps, or total / dt
            # rounded to the whole number it is within tolerance of. The step is total / count
            # and the last step ends on total.
            from tifem.Sim_managers.config.schema import user_law_step_count

            count = user_law_step_count(time_cfg)
            if count is None:
                raise ValueError(
                    f"solver.time (total={time_cfg.total!r}, dt={time_cfg.dt!r}, "
                    f"n_steps={time_cfg.n_steps!r}) is not a step grid a Law card can run"
                )
            self._law_grid = (float(time_cfg.total), count)
            self.dt = time_cfg.total / count
        set_flags = getattr(nonlinear, "set_residual_failure_flags", None)
        if self._material_flags and callable(set_flags):
            retry = {"retry_flagged_trials": True} if probes else {}
            set_flags(self._material_flags, **retry)
        constraints = self._get_constraints()
        if (
            not self._path_mode
            and getattr(mech_cfg, "load_predictor", "none") == "tangent"
            and constraints is not None
            and callable(getattr(nonlinear, "solve_linearized", None))
        ):
            from tifem.Sim_managers.strategies._load_predictor import TangentLoadPredictor

            self._load_predictor = TangentLoadPredictor(
                self._sim,
                self._mech_op,
                constraints,
                nonlinear,
                rtol=mech_cfg.load_predictor_rtol,
                maxiter=self._krylov_maxiter,
                residual_norm=self._checked_norm if self._material_flags else None,
                norm=nonlinear.norm2 if self._on_ranks() else None,
                probe_flags=self._material_flags if probes else (),
            )

        damage_cfg = self.config.solver.damage
        if damage_cfg is not None and self._pf_op is not None:
            self._max_stagger = damage_cfg.max_stagger
            self._stagger_tol = damage_cfg.stagger_tol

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

        logger.info(
            "QuasiStaticStrategy initialized: "
            "coupled=%s, dt=%.6e, max_newton=%d, rtol=%.2e, "
            "max_stagger=%d, stagger_tol=%.2e",
            self._coupled_pf,
            self._dt,
            self._max_newton,
            self._rtol,
            self._max_stagger,
            self._stagger_tol,
        )

        if self._solver_diag_print:
            self._print_tolerance_summary(mech_cfg, damage_cfg)

        if self._path_mode:
            from tifem.Sim_managers.strategies._path_following import PathFollower

            self._path_follower = PathFollower(self)

    def _print_tolerance_summary(self, mech_cfg: Any, damage_cfg: Any) -> None:
        """Print every tolerance/maxiter setting that governs this strategy."""
        nk_eta_choice = getattr(mech_cfg, "nk_eta_choice", "n/a")
        nk_eta_const = getattr(mech_cfg, "nk_eta_constant", float("nan"))
        nk_eta_init = getattr(mech_cfg, "nk_eta_initial", float("nan"))
        nk_krylov_max = getattr(mech_cfg, "nk_krylov_maxiter", "n/a")
        line_search = getattr(mech_cfg, "line_search", "n/a")
        armijo_c1 = getattr(mech_cfg, "armijo_c1", float("nan"))
        armijo_rho = getattr(mech_cfg, "armijo_rho", float("nan"))

        print("[solver diagnostics] tolerance summary:")
        print(
            "  Newton-Krylov (mech): "
            f"rtol={mech_cfg.rtol:.2e}, atol={mech_cfg.atol:.2e}, "
            f"maxiter={mech_cfg.maxiter}, "
            f"line_search={line_search} (c1={armijo_c1}, rho={armijo_rho}), "
            f"eta_choice={nk_eta_choice}, eta_const={nk_eta_const:.2e}, "
            f"eta_init={nk_eta_init:.2e}"
        )
        print(
            "  Linear (inner CG): "
            f"solver={getattr(mech_cfg, 'linear_solver', 'n/a')}, "
            f"precond={getattr(mech_cfg, 'preconditioner', 'n/a')}, "
            f"krylov_maxiter={nk_krylov_max}"
        )
        if damage_cfg is not None and self._pf_op is not None:
            phi = damage_cfg.phi_solver
            print(
                "  Stagger (mech<->phi): "
                f"max_stagger={damage_cfg.max_stagger}, "
                f"stagger_tol={damage_cfg.stagger_tol:.2e}"
            )
            print(
                "  Phi solver (FISTA/PDAS): "
                f"type={phi.type}, rtol={phi.rtol:.2e}, "
                f"maxiter={phi.maxiter}, precond={phi.preconditioner}"
            )
        else:
            print("  Stagger / Phi solver: disabled (no damage)")

    def _supports_cutback(self) -> bool:
        """Newton failure or excessive cohesive damage triggers a smaller load step.

        Not under path following: the arc-length solver cuts its own step.
        """
        return not self._path_mode

    def _takes_fixed_steps(self) -> bool:
        """Not under path following, whose pseudo-time has no end time to land on."""
        return not self._path_mode

    def _run_step_limit(self) -> int | None:
        """Path following runs ``arc_length.max_steps`` accepted steps at most; a Law card
        runs the count of ``user_law_step_count``; other cards the base budget."""
        if self._path_mode:
            return int(self.config.solver.arc_length.max_steps)
        grid = self.__dict__.get("_law_grid")
        if grid is not None:
            return grid[1]
        return super()._run_step_limit()

    def _nominal_step_end(self, t_start: float, dt: float) -> float:
        """With a Law card the k-th step ends on ``total * k / count``, the last on ``total``; a
        step taken after that one keeps its full ``dt``."""
        grid = self.__dict__.get("_law_grid")
        if grid is None:
            return super()._nominal_step_end(t_start, dt)
        total, count = grid
        if t_start >= total:
            return t_start + dt
        k = self._law_grid_steps(t_start) + 1
        return total if k >= count else total * k / count

    def _law_grid_steps(self, t: float) -> int:
        """Whole steps of a Law card's grid up to the time ``t``. A checkpoint of a run with
        another grid may lie between two of its times; its first step then ends on the next.

        The allowance is the rounding of ``t * count / total`` and of a grid time
        ``total * k / count`` (of this or a coinciding grid), half an ulp per operation. A wider
        one would take a time just before a grid time for it and skip that end.
        """
        total, count = self._law_grid
        return math.floor(t * count / total * (1.0 + 4.0 * sys.float_info.epsilon))

    def _fixed_step_limit(self, resumed_at: int | None = None) -> int | None:
        """After a restart with a Law card, the steps left are those of its grid."""
        grid = self.__dict__.get("_law_grid")
        if grid is None or resumed_at is None:
            return super()._fixed_step_limit(resumed_at)
        return resumed_at + max(0, grid[1] - self._law_grid_steps(self._time))

    def _roller_history_extra_fields(self) -> tuple[str, ...]:
        """Under dissipation control: the constraint and the per-step energy balance."""
        follower = self.__dict__.get("_path_follower")
        if follower is not None and getattr(follower, "dissipation", None) is not None:
            from tifem.Sim_managers.strategies._path_following import (
                ENERGY_HISTORY_FIELDS,
                VISCOUS_HISTORY_FIELDS,
            )

            return ENERGY_HISTORY_FIELDS + (VISCOUS_HISTORY_FIELDS if follower.viscous else ())
        return super()._roller_history_extra_fields()

    def _roller_history_row(self, result: StepResult) -> dict[str, Any]:
        """Under path following: lambda, the roller state read at commit and the path tags."""
        follower = self.__dict__.get("_path_follower")
        if follower is not None and follower.history_row is not None:
            return follower.history_row
        return super()._roller_history_row(result)

    def _step(self) -> StepResult:
        """Execute one load step: Newton solve, PF stagger, archive of the accepted state.

        The mechanical operator sees the load interval of this attempt (a cut-back retry's is
        shorter) as its time increment: residual, tangent and history commit of the attempt all
        read it, and it is 0 again once the attempt ends, so evaluations between steps see no
        time passing.
        """
        follower = self.__dict__.get("_path_follower")
        if follower is not None:
            return follower.step()
        t = self._step_end_time()
        with time_increment(self._mech_op, t - self._time), self._solving():
            return self._step_attempt(t)

    def _finish_execution_step(self) -> None:
        if self.parallel_run is not None:
            self.parallel_run.finish_solve_step(self)

    def _step_attempt(self, t: float) -> StepResult:
        step = self._step_count + 1
        diag_step = self._step_count if self._step_count > 0 else step

        self._update_bcs(t)
        # Every stagger pass of this load step is judged against one reference: the load
        # predictor's plain-start norm, else the first pass's starting residual. A later pass
        # starts near equilibrium, so its own ||R0|| would put rtol * ||R0|| below the round-off
        # floor of the residual and leave only atol, and Newton would stall at a converged
        # state. A cut-back retry or a restart runs _step afresh and takes a new reference.
        r_ref = self._predict_load_step()

        converged = False
        total_newton = 0
        r_norm = 0.0
        step_diag_rows: list[dict[str, Any]] = []

        n_stagger = self._max_stagger if self._pf_op is not None else 1
        newton_converged = False
        newton_failed = False
        phase_failure = None
        dphi_s = dphi_sh = 0.0
        newton_failure: dict[str, Any] | None = None
        floor_summary: dict[str, Any] | None = None
        stagger_met = False

        for stagger_iter in range(n_stagger):
            newton_converged, newton_iters, r_norm = self._newton_solve(r_ref=r_ref)
            if r_ref is None:
                r_ref = self._last_newton_diagnostics.get("reference_norm")
            total_newton += newton_iters
            step_diag_rows.extend(
                {
                    "step": diag_step,
                    "stagger_iter": stagger_iter + 1,
                    "newton_iters_total": int(newton_iters),
                    **row,
                }
                for row in self._last_newton_diagnostics.get("rows", [])
            )

            diag = self._last_newton_diagnostics
            if diag.get("status") == "converged_at_floor":
                floor_summary = newton_summary(
                    status="converged_at_floor",
                    reason=diag.get("reason"),
                    iterations=newton_iters,
                    residual_norm=r_norm,
                    tol=diag.get("tol"),
                    residual_floor=diag.get("residual_floor"),
                )
                logger.info(
                    "Step %d, stagger %d: %s",
                    diag_step,
                    stagger_iter,
                    describe_newton(floor_summary),
                )

            if not newton_converged:
                newton_failed = (
                    newton_failed
                    or bool(self._element_blocks())
                    or self._converged_steps_only
                    or is_newton_failure(
                        newton_converged, self._last_newton_diagnostics.get("status")
                    )
                )
                diag = self._last_newton_diagnostics
                summary = newton_summary(
                    status=diag.get("status", "max_iters"),
                    reason=diag.get("reason"),
                    iterations=newton_iters,
                    residual_norm=r_norm,
                    tol=diag.get("tol"),
                )
                if newton_failure is None:
                    newton_failure = summary
                logger.warning(
                    "Newton did not converge at step %d, stagger %d: %s",
                    diag_step,
                    stagger_iter,
                    describe_newton(summary),
                )

            # Coupled mode converges on max(dphi_s, dphi_sh) so a divergent
            # shear field cannot mask spall.
            if self._pf_op is not None:
                if self._strict_pf_history and not newton_converged:
                    break
                try:
                    if self._uses_history:
                        self._update_history(SPALL)
                        if self._coupled_pf:
                            self._update_history(SHEAR)

                    dphi_s = self._solve_phase_field(SPALL)
                    self._enforce_irreversibility(SPALL)
                except PhaseFieldSolveError as error:
                    if not self._strict_pf_history:
                        raise
                    phase_failure = str(error)
                    break

                if self._coupled_pf and self._pf_op_shear is not None:
                    dphi_sh = self._solve_phase_field(SHEAR)
                    self._enforce_irreversibility(SHEAR)
                    if max(dphi_s, dphi_sh) < self._stagger_tol:
                        converged = newton_converged
                        stagger_met = True
                        break
                else:
                    if dphi_s < self._stagger_tol:
                        converged = newton_converged
                        stagger_met = True
                        break
            else:
                converged = newton_converged
                stagger_met = True
                break

        if self._strict_pf_history and not converged:
            if phase_failure is None and newton_converged:
                phase_failure = (
                    f"PF stagger did not converge after {n_stagger} iterations "
                    f"(max|dphi| = {dphi_s:.3e}, stagger_tol={self._stagger_tol:.3e})"
                )
            return StepResult(
                step=step,
                time=t,
                dt=self._dt,
                converged=False,
                iterations=total_newton,
                residual_norm=r_norm,
                metadata={
                    **({} if newton_failure is None else {"newton": newton_failure}),
                    **({} if phase_failure is None else {"phase_field_failure": phase_failure}),
                },
                solver_failed=True,
            )

        # A step is kept (the run loop goes on from it, no cut-back) unless a Newton pass failed
        # in the sense of newton_failed(): a converged step, a stagger that ends without meeting
        # stagger_tol, and a 'stagnated' Newton solve (residual at its round-off floor) are all
        # kept. A kept step is committed (phase-field lower bound, drive history, plastic state
        # and displacement advance) and still reported as unconverged when it is. Archiving
        # follows _keeps_step, the predicate of the step's owner (cut-back loop or material
        # trial), so the two cannot disagree. The stagger and cohesive limits below apply
        # before archiving. see lesson L20261129-865q
        accepted = self._keeps_step(solver_failed=newton_failed, converged=converged)
        if not stagger_met and self._pf_op is not None and accepted and n_stagger > 1:
            # Stagger exhausted with a kept mechanical solve: the last iterate stays (a
            # quasi-static step re-solves from it); on_stagger_failure='raise' stops instead.
            # A single pass per step (max_stagger: 1) is kept without this check.
            residual = max(dphi_s, dphi_sh)
            policy = getattr(self.config.solver.damage, "on_stagger_failure", "accept_best")
            if policy == "raise":
                raise PhaseFieldSolveError(
                    f"Step {diag_step}: PF stagger did not converge in {n_stagger} iterations "
                    f"(max|dphi| = {residual:.3e}, stagger_tol={self._stagger_tol:.3e}); "
                    "solver.damage.on_stagger_failure='raise'"
                )
            logger.warning(
                "Step %d: PF stagger did not converge in %d iterations (max|dphi| = %.3e, "
                "stagger_tol=%.3e)",
                diag_step,
                n_stagger,
                residual,
                self._stagger_tol,
            )

        self._emit_step_solver_diagnostics(
            step=diag_step,
            rows=step_diag_rows,
            total_newton=total_newton,
            final_residual=r_norm,
            converged=converged,
        )

        limit = self._cohesive_fraction_limit
        cohesive_cut = (
            accepted
            and limit is not None
            and self._sim.cohesive_element.exceeds_damage_fraction(
                self._sim.position, self._sim.Displacement, t - self._time, limit
            )
        )
        cut_reason = (
            f"cohesive damage exceeded max_cohesive_damage_fraction={limit:g}"
            if cohesive_cut
            else None
        )
        driven_max = None
        driven_limit = self._cohesive_driven_limit
        if accepted and not cohesive_cut and driven_limit is not None:
            coh = self._sim.cohesive_element
            driven_max = float(
                coh.driven_damage(self._sim.position, self._sim.Displacement, t - self._time).max()
            )
            if driven_max > driven_limit:
                cohesive_cut = True
                self.cohesive_driven_rejections += 1
                cut_reason = (
                    f"cohesive driven damage {driven_max:.3g} exceeded "
                    f"max_cohesive_driven_damage={driven_limit:g}"
                )
        # A cohesive damage cut is a rejected trial: it goes to _keeps_step as a failed solve,
        # so the archive below and the cut-back loop read the same rule.
        accepted = self._keeps_step(
            solver_failed=newton_failed or bool(cohesive_cut), converged=converged
        )
        if cohesive_cut:
            return StepResult(
                step=step,
                time=t,
                dt=self._dt,
                converged=False,
                iterations=total_newton,
                residual_norm=r_norm,
                metadata={"cohesive_cutback": cut_reason},
                solver_failed=True,
            )

        # After a failed mechanical solve the trial plastic history stays in the current fields
        # and is not committed. see lesson L20261107-6h2v
        if accepted:
            self._archive_state()

        metadata = (
            {"newton": newton_failure}
            if newton_failure is not None
            else ({} if floor_summary is None else {"newton": floor_summary})
        )
        if driven_max is not None:
            metadata["cohesive_driven_damage"] = driven_max
        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=converged,
            iterations=total_newton,
            residual_norm=r_norm,
            metadata=metadata,
            solver_failed=newton_failed,
        )

    def solve_static(self, *, warm_start: bool = False, t: float | None = None) -> SubSolveResult:
        """Solve equilibrium once with the current material state, without advancing time.

        Exposed as ``UnifiedSimManager.solve_static``: re-solve after changing
        material data in place. No archiving, PF stagger or output.

        Args:
            warm_start: start from the current ``Displacement`` instead of 0
                (Dirichlet values are applied either way).
            t: evaluate time-dependent BCs at ``t`` first.

        Returns:
            ``SubSolveResult``; ``residual_norm`` is the final ``||R||_2`` on free
            DOFs, ``metadata`` holds ``status``, ``linear_iterations`` and
            ``initial_residual_norm``.
        """
        if self._mech_op is None:
            self.initialize()

        def solve() -> SubSolveResult:
            with self._solving():
                return self._solve_static(warm_start, t)

        return self._run_material_trial(solve)

    def _solve_static(self, warm_start: bool, t: float | None) -> SubSolveResult:
        if t is not None:
            self._update_bcs(t)
        if not warm_start:
            self._sim.Displacement.fill(0.0)
        converged, iters, r_norm = self._newton_solve()
        diag = self._last_newton_diagnostics
        rows = diag.get("rows") or [{}]
        return SubSolveResult(
            converged=bool(converged),
            iterations=int(iters),
            residual_norm=float(r_norm),
            metadata={
                "status": diag.get("status", "converged" if converged else "max_iters"),
                "linear_iterations": int(diag.get("total_krylov_iters", 0)),
                "initial_residual_norm": float(rows[0].get("nk_initial_norm", float("nan"))),
            },
        )

    def _predict_load_step(self) -> float | None:
        """Run the tangent load predictor (``load_predictor='tangent'``); return the tolerance reference.

        Returns ``||R||`` at the plain start (new boundary values, old interior), the
        Newton tolerance reference, or ``None`` when the predictor is off.
        see lesson L20261105-nb94
        """
        self._last_predictor = None
        if self._load_predictor is None:
            return None
        assemble_tangent, eval_residual, projected_jvp = self._newton_callbacks(
            self._get_constraints()
        )
        result = self._load_predictor.predict(
            assemble_tangent=assemble_tangent,
            eval_residual=eval_residual,
            projected_jvp=projected_jvp,
        )
        self._last_predictor = result
        if self._solver_diag_print:
            print(
                f"[solver diagnostics] load predictor: applied={result.applied}, "
                f"||R|| plain={result.reference_norm:.6e} -> start={result.start_norm:.6e}, "
                f"krylov_iters={result.krylov_iters}, krylov_info={result.krylov_info}"
                + (f" ({result.reason})" if result.reason else "")
            )
        return result.reference_norm

    def _newton_callbacks(self, constraints: Any) -> tuple[Any, Any, Any]:
        """Return the ``(assemble_tangent, eval_residual, projected_jvp)`` FE callbacks."""
        # A small-strain operator keeps its first tangent unless forced; a plastic or
        # phase-field-degraded tangent is state-dependent, so it is rebuilt at every iterate.
        # see lesson L491
        from tifem.Sim_managers.config.predicates import (
            has_plasticity,
            mechanical_tangent_policy,
        )

        tangent_policy = (
            {"force": True}
            if has_plasticity(self.config)
            else mechanical_tangent_policy(self.config)
        )

        def assemble_tangent() -> None:
            self._sim.dt = 1.0
            if tangent_policy is None:
                self._mech_op.update_operator(state=None)
            else:
                self._mech_op.update_operator(state=None, policy=tangent_policy)

        def eval_residual() -> None:
            self._sim.dt = 1.0
            self._mech_op.assemble_residual(
                self._sim.Displacement,
                self._sim,
                self._sim.Force,
            )
            if constraints is not None:
                constraints.project_free(self._sim.Force, self._sim.Force)

        def projected_jvp(out: Any, v: Any) -> None:
            if constraints is not None:
                constraints.project_free(v, v)
            self._mech_op.apply_A(v, self._sim, out)
            if constraints is not None:
                constraints.project_free(out, out)

        return assemble_tangent, eval_residual, projected_jvp

    def _newton_solve(self, r_ref: float | None = None) -> tuple[bool, int, float]:
        """Run the nonlinear solve; return ``(converged, iterations, final ||R||)``.

        A solve that ends on a state with a failed GTN return is not converged, whatever its
        residual: its status is ``material_failure`` and the step goes the way of a failed solve.

        ``r_ref`` replaces ``||R0||`` as the relative-tolerance reference (the load-step
        reference of ``_step``). The reference and tolerance used are kept in
        ``_last_newton_diagnostics`` (``reference_norm``, ``tol``). Requires
        ``components.solvers.nonlinear``.
        """
        nonlinear = getattr(self.components.solvers, "nonlinear", None)
        if nonlinear is None:
            raise RuntimeError(
                "QuasiStaticStrategy requires components.solvers.nonlinear; "
                "the local inexact-Newton fallback was removed so Newton "
                "responsibility stays in tisolvers."
            )
        converged, iters, r_norm = self._newton_solve_with_nonlinear(nonlinear, r_ref=r_ref)
        # Every exit of the solve leaves the material fields of the iterate it ends on, so the
        # flag of the last assembly belongs to the state that would be accepted.
        diag = self._last_newton_diagnostics
        if (converged or diag.get("status") == "stagnated") and accepted_return_failed(
            self._mech_op
        ):
            diag.update(status="material_failure", reason=ACCEPTED_RETURN_FAILURE)
            converged = False
        return converged, iters, r_norm

    def _newton_solve_with_nonlinear(
        self, nonlinear: Any, r_ref: float | None = None
    ) -> tuple[bool, int, float]:
        """Drive the ``tisolvers`` nonlinear solver with the strategy's FE wiring.

        Applies Dirichlet state, projects constrained DOFs out of R and J*v,
        sets ``sim.dt = 1.0`` (rate-independent quasi-static contract) and uses
        ``tol = max(atol, rtol * ||R0||)``, ``||R0||`` replaced by ``r_ref`` when given. A start
        already below ``tol`` is converged in zero iterations, without calling the solver.
        """
        constraints = self._get_constraints()
        self._last_newton_diagnostics = {}
        self._newton_reference = (None, None)

        if constraints is not None:
            constraints.apply_state(self._sim.Displacement, None)

        assemble_tangent, eval_residual, projected_jvp = self._newton_callbacks(constraints)

        assemble_tangent()
        eval_residual()
        r0_norm = self._compute_residual_norm()
        r_tol_ref = r0_norm if r_ref is None else r_ref
        tol = max(self._atol, self._rtol * max(r_tol_ref, 1.0e-30))
        self._newton_reference = (float(r_tol_ref), float(tol))

        # r0 < max(atol, rtol r0) reduces to r0 < atol when r_ref is None
        if r0_norm < tol:
            self._store_last_newton_diagnostics(
                status="converged",
                iters=0,
                final_residual=r0_norm,
                total_krylov_iters=0,
                rows=[
                    self._make_solver_diag_row(
                        newton_iter=1,
                        nk_initial_norm=r0_norm,
                        nk_norm=r0_norm,
                        linear_initial_norm=0.0,
                        linear_norm=0.0,
                        linear_iters=0,
                        linear_exit_flag="not_run",
                    )
                ],
            )
            return True, 0, r0_norm

        nonlinear.set_residual(eval_residual)
        nonlinear.set_jacobian_vector_product(projected_jvp)
        if hasattr(nonlinear, "set_tangent_assembler"):
            nonlinear.set_tangent_assembler(assemble_tangent)

        history_rows: list[dict[str, Any]] = []
        nonlinear_dict = getattr(nonlinear, "__dict__", {})
        had_instance_step = "step" in nonlinear_dict
        original_instance_step = nonlinear_dict.get("step")
        original_bound_step = getattr(nonlinear, "step", None)
        wrapped_step_installed = False

        if self._solver_diag_enabled and callable(original_bound_step):

            def wrapped_step(x, F, iter_idx: int = 0, step_idx: int = 0):
                diags = original_bound_step(x, F, iter_idx=iter_idx, step_idx=step_idx)
                diags_get = getattr(diags, "get", lambda *_args, **_kwargs: float("nan"))
                nk_initial = diags_get("F_norm_old", float("nan"))
                history_rows.append(
                    self._make_solver_diag_row(
                        newton_iter=iter_idx + 1,
                        nk_initial_norm=nk_initial,
                        nk_norm=diags_get("F_norm", float("nan")),
                        linear_initial_norm=nk_initial,
                        linear_norm=diags_get("krylov_res", float("nan")),
                        linear_iters=diags_get("krylov_iters", 0),
                        linear_exit_flag=diags_get("krylov_info", "nan"),
                        ls_alpha=diags_get("alpha", float("nan")),
                        ls_backtracks=diags_get("ls_backtracks", 0),
                        ls_skipped=diags_get("ls_skipped", False),
                    )
                )
                return diags

            nonlinear.step = wrapped_step
            wrapped_step_installed = True

        set_residual_scale = getattr(nonlinear, "set_residual_scale", None)
        if callable(set_residual_scale):
            set_residual_scale(self._residual_scale_callback(constraints))
        try:
            result = nonlinear.solve(
                self._sim.Displacement,
                self._sim.Force,
                max_iters=self._max_newton,
                tol=tol,
                verbose=False,
            )
        finally:
            if callable(set_residual_scale):
                set_residual_scale(None)
            if wrapped_step_installed:
                if had_instance_step:
                    nonlinear.step = original_instance_step
                else:
                    try:
                        delattr(nonlinear, "step")
                    except AttributeError:
                        pass

        if isinstance(result, dict):
            r_norm = float(result.get("F_norm", self._compute_residual_norm()))
            iters = int(result.get("iters", 0))
            status = result.get("status", "max_iters")
            record_inner_cap_hits(self, result, where=f"Step {self._step_count}")
            if not history_rows and iters > 0:
                history_rows.append(
                    self._make_solver_diag_row(
                        newton_iter=max(iters, 1),
                        nk_initial_norm=r0_norm,
                        nk_norm=r_norm,
                        linear_initial_norm=r0_norm,
                        linear_norm=result.get("linear_norm", float("nan")),
                        linear_iters=result.get("total_krylov_iters", 0),
                        linear_exit_flag=result.get("linear_exit_flag", "nan"),
                    )
                )
            self._store_last_newton_diagnostics(
                status=str(status),
                iters=iters,
                final_residual=r_norm,
                total_krylov_iters=int(result.get("total_krylov_iters", 0)),
                rows=history_rows,
                reason=result.get("reason"),
                residual_floor=result.get("residual_floor"),
            )
            converged = newton_converged(status)
            return converged, iters, r_norm

        # Test stubs may return a namespace with converged/iterations/residual_norm.
        result_vars = getattr(result, "__dict__", None)
        if isinstance(result_vars, dict) and {
            "converged",
            "iterations",
            "residual_norm",
        }.issubset(result_vars):
            if not history_rows and int(result.iterations) > 0:
                history_rows.append(
                    self._make_solver_diag_row(
                        newton_iter=max(int(result.iterations), 1),
                        nk_initial_norm=r0_norm,
                        nk_norm=float(result.residual_norm),
                        linear_initial_norm=r0_norm,
                        linear_norm=float("nan"),
                        linear_iters=0,
                        linear_exit_flag="nan",
                    )
                )
            self._store_last_newton_diagnostics(
                status="converged" if bool(result.converged) else "max_iters",
                iters=int(result.iterations),
                final_residual=float(result.residual_norm),
                total_krylov_iters=0,
                rows=history_rows,
            )
            return (
                bool(result.converged),
                int(result.iterations),
                float(result.residual_norm),
            )

        # Bare mocks: re-evaluate R and apply the rtol/atol test here.
        eval_residual()
        r_norm = self._compute_residual_norm()
        relative = r_norm / max(r0_norm, 1.0e-30)
        converged = (r_norm < self._atol) or (relative < self._rtol)
        if not history_rows:
            history_rows.append(
                self._make_solver_diag_row(
                    newton_iter=1,
                    nk_initial_norm=r0_norm,
                    nk_norm=r_norm,
                    linear_initial_norm=r0_norm,
                    linear_norm=float("nan"),
                    linear_iters=0,
                    linear_exit_flag="nan",
                )
            )
        self._store_last_newton_diagnostics(
            status="converged" if converged else "max_iters",
            iters=0,
            final_residual=r_norm,
            total_krylov_iters=0,
            rows=history_rows,
        )
        return converged, 0, r_norm

    def _residual_scale_callback(self, constraints: Any) -> Any:
        """``NewtonKrylov``'s residual-scale callback, or ``None`` when the operator has no scale.

        The scale is the operator's ``||sum_e |f^e| + |f_ext|||_2`` over the free DOFs, set
        up by ``solver.mechanical.residual_floor_factor``.
        """
        residual_scale = getattr(self._mech_op, "residual_scale", None)
        if not callable(residual_scale) or not isinstance(residual_scale(constraints), float):
            return None
        return lambda: residual_scale(constraints)

    def _get_constraints(self) -> Any:
        """Return the Dirichlet constraint policy, or None if BCs are absent."""
        bc_ctx = self.components.bc_context
        if bc_ctx is None:
            return None
        return getattr(bc_ctx, "constraints", None)

    def _configure_solver_diagnostics(self) -> None:
        """Enable optional solver diagnostics driven by ``sim.debug``."""
        self._solver_diag_enabled = False
        self._solver_diag_print = False
        self._solver_diag_path = None
        self._last_newton_diagnostics = {}

        sim_dict = getattr(self._sim, "__dict__", {})
        debug_ns = sim_dict.get("debug")
        if debug_ns is None:
            return

        csv_path = self._coerce_csv_path(getattr(debug_ns, "solver_iteration_csv", None))
        self._solver_diag_print = bool(getattr(debug_ns, "print_solver_diagnostics", False))

        if csv_path is not None:
            self._solver_diag_path = csv_path
            self._start_solver_iteration_csv()

        self._solver_diag_enabled = self._solver_diag_print or self._solver_diag_path is not None

    @staticmethod
    def _as_float(value: Any) -> float:
        """Best-effort float conversion returning NaN on failure."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    @staticmethod
    def _as_int(value: Any) -> int:
        """Best-effort integer conversion returning zero on failure."""
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def _scalar_field_min_max(self, field_name: str) -> tuple[float, float]:
        """Return min/max for a scalar Taichi field, or ``(nan, nan)``."""
        field = getattr(self._sim, field_name, None)
        if field is None or not hasattr(field, "to_numpy"):
            return float("nan"), float("nan")

        try:
            data = np.asarray(field.to_numpy(), dtype=float)
        except Exception:
            return float("nan"), float("nan")

        if data.size == 0:
            return float("nan"), float("nan")

        return float(np.nanmin(data)), float(np.nanmax(data))

    def _von_mises_min_max(self) -> tuple[float, float]:
        """Return min/max von Mises stress from the current stress field."""
        stress_field = getattr(self._sim, "Stress", None)
        if stress_field is None or not hasattr(stress_field, "to_numpy"):
            return float("nan"), float("nan")

        try:
            stress = np.asarray(stress_field.to_numpy(), dtype=float)
        except Exception:
            return float("nan"), float("nan")

        if stress.size == 0:
            return float("nan"), float("nan")

        if stress.shape[-1] == 6:
            sxx = stress[..., 0]
            syy = stress[..., 1]
            szz = stress[..., 2]
            sxy = stress[..., 3]
            sxz = stress[..., 4]
            syz = stress[..., 5]
        elif stress.ndim >= 2 and stress.shape[-2:] == (3, 3):
            sxx = stress[..., 0, 0]
            syy = stress[..., 1, 1]
            szz = stress[..., 2, 2]
            sxy = stress[..., 0, 1]
            sxz = stress[..., 0, 2]
            syz = stress[..., 1, 2]
        else:
            return float("nan"), float("nan")

        vm_sq = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (
            sxy**2 + sxz**2 + syz**2
        )
        vm = np.sqrt(np.maximum(vm_sq, 0.0))
        return float(np.nanmin(vm)), float(np.nanmax(vm))

    def _make_solver_diag_row(
        self,
        *,
        newton_iter: int,
        nk_initial_norm: Any,
        nk_norm: Any,
        linear_initial_norm: Any,
        linear_norm: Any,
        linear_iters: Any,
        linear_exit_flag: Any,
        ls_alpha: Any = float("nan"),
        ls_backtracks: Any = 0,
        ls_skipped: Any = False,
    ) -> dict[str, Any]:
        """Build one Newton-iteration diagnostics row (line-search fields default to sentinels)."""
        peeq_min, peeq_max = self._scalar_field_min_max("PEEQ")
        phi_min, phi_max = self._scalar_field_min_max("Phi")
        vm_min, vm_max = self._von_mises_min_max()
        return {
            "newton_iter": int(newton_iter),
            "linear_iters": self._as_int(linear_iters),
            "nk_initial_norm": self._as_float(nk_initial_norm),
            "nk_norm": self._as_float(nk_norm),
            "linear_initial_norm": self._as_float(linear_initial_norm),
            "linear_norm": self._as_float(linear_norm),
            "linear_exit_flag": self._format_diag_flag(linear_exit_flag),
            "ls_alpha": self._as_float(ls_alpha),
            "ls_backtracks": self._as_int(ls_backtracks),
            "ls_skipped": bool(ls_skipped),
            "peeq_min": peeq_min,
            "peeq_max": peeq_max,
            "phi_min": phi_min,
            "phi_max": phi_max,
            "vm_min": vm_min,
            "vm_max": vm_max,
        }

    def _store_last_newton_diagnostics(
        self,
        *,
        status: str,
        iters: int,
        final_residual: float,
        total_krylov_iters: int,
        rows: list[dict[str, Any]],
        reason: str | None = None,
        residual_floor: float | None = None,
    ) -> None:
        """Cache diagnostics from the latest Newton solve, with its reference and tolerance."""
        rows_with_status = [{**row, "nk_exit_flag": status} for row in rows]
        reference, tol = getattr(self, "_newton_reference", (None, None))
        self._last_newton_diagnostics = {
            "status": status,
            "reason": None if reason is None else str(reason),
            "iters": int(iters),
            "F_norm": float(final_residual),
            "total_krylov_iters": int(total_krylov_iters),
            "rows": rows_with_status,
            "reference_norm": reference,
            "tol": tol,
            "residual_floor": None if residual_floor is None else float(residual_floor),
        }

    @staticmethod
    def _format_diag_value(value: Any) -> str:
        """Format a floating-point diagnostic for console output."""
        try:
            value_f = float(value)
        except (TypeError, ValueError):
            return "nan"
        if not np.isfinite(value_f):
            return "nan"
        return f"{value_f:.6e}"

    @staticmethod
    def _format_diag_flag(value: Any) -> str:
        """Format a solver exit flag for CSV/console output."""
        if value is None:
            return "nan"
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        if isinstance(value, float) and np.isfinite(value) and value.is_integer():
            return str(int(value))
        text = str(value).strip()
        return text or "nan"

    def _emit_step_solver_diagnostics(
        self,
        *,
        step: int,
        rows: list[dict[str, Any]],
        total_newton: int,
        final_residual: float,
        converged: bool,
    ) -> None:
        """Write/print the per-step Newton diagnostics if enabled."""
        if not self._solver_diag_enabled:
            return

        if self._solver_diag_path is not None and rows:
            with self._solver_diag_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=list(self._solver_diag_fieldnames),
                )
                writer.writerows(rows)

        if not self._solver_diag_print:
            return

        total_linear = sum(int(row.get("linear_iters", 0)) for row in rows)
        print(
            f"[solver diagnostics] step {step}: converged={converged}, "
            f"newton_iters={total_newton}, linear_iters_total={total_linear}, "
            f"final_nk_norm={self._format_diag_value(final_residual)}, "
            f"nk_flag={self._format_diag_flag(rows[-1]['nk_exit_flag']) if rows else 'nan'}"
        )
        for row in rows:
            print(
                "  "
                f"stg={int(row['stagger_iter']):02d} "
                f"iter={int(row['newton_iter']):02d}/{int(row['newton_iters_total']):02d} "
                f"nk0={self._format_diag_value(row['nk_initial_norm'])} "
                f"nk={self._format_diag_value(row['nk_norm'])} "
                f"lin0={self._format_diag_value(row['linear_initial_norm'])} "
                f"lin={self._format_diag_value(row['linear_norm'])} "
                f"lin_iters={int(row['linear_iters']):03d} "
                f"nk_flag={self._format_diag_flag(row['nk_exit_flag'])} "
                f"lin_flag={self._format_diag_flag(row['linear_exit_flag'])} "
                f"peeq=[{self._format_diag_value(row['peeq_min'])}, {self._format_diag_value(row['peeq_max'])}] "
                f"phi=[{self._format_diag_value(row['phi_min'])}, {self._format_diag_value(row['phi_max'])}] "
                f"vm=[{self._format_diag_value(row['vm_min'])}, {self._format_diag_value(row['vm_max'])}]"
            )

    def _update_bcs(self, t: float) -> None:
        """Evaluate the time-dependent Dirichlet updaters at ``t`` (they write ``constraint.xD``)."""
        for tbc in self.components.time_bcs:
            tbc(t)

    def _checked_norm(self, field: Any) -> float:
        return self.components.solvers.nonlinear.norm2_checked(field, self._material_flags)

    def _compute_residual_norm(self) -> float:
        """Compute L2 norm of the residual force vector."""
        sim = self._sim
        force = sim.Force
        if self._material_flags:
            return self._checked_norm(force)
        if self._on_ranks():
            return float(self.components.solvers.nonlinear.norm2(force))
        if hasattr(force, "to_numpy"):
            f_np = force.to_numpy()
            return float(np.linalg.norm(f_np.ravel()))
        return 0.0

    def _solve_linear(self, rtol: float | None = None) -> None:
        """Solve ``K dU = -R`` with Dirichlet projection of RHS, matvec and increment.

        ``rtol`` overrides the linear solver's tolerance for this call
        (forcing-term schemes). Without projection CG diverges on the
        singular constrained tangent.
        """
        solver_set = self.components.solvers
        sim = self._sim
        linear = solver_set.linear

        if linear is None:
            raise RuntimeError("No linear solver configured")

        mech_op = self._mech_op
        constraints = self._get_constraints()

        # Project the matvec input and output on constrained DOFs.
        if constraints is not None:

            def projected_matvec(y, x):
                constraints.project_free(x, x)
                mech_op.apply_A(x, None, y)
                constraints.project_free(y, y)

            linear.set_operator(projected_matvec)
        else:
            linear.set_operator(lambda y, x: mech_op.apply_A(x, None, y))

        self._negate_force()
        sim.dU.fill(0.0)
        if rtol is not None:
            linear.solve(
                sim.Force,
                sim.dU,
                rtol=rtol,
                atol=self._atol,
                maxiter=self._krylov_maxiter,
            )
        else:
            linear.solve(sim.Force, sim.dU)
        self._negate_force()

        if constraints is not None:
            constraints.project_free(sim.dU, sim.dU)

    def _negate_force(self) -> None:
        """Negate the Force field in-place on the device."""
        force = self._sim.Force
        try:
            negate_field(force)
        except Exception:
            if hasattr(force, "to_numpy") and hasattr(force, "from_numpy"):
                force.from_numpy(-np.asarray(force.to_numpy()))
            else:
                raise

    def _update_displacement(self) -> None:
        """Apply ``U += dU``."""
        sim = self._sim
        if hasattr(sim, "Displacement") and hasattr(sim, "dU"):
            if hasattr(sim, "update_displacement"):
                sim.update_displacement()
            else:
                u = sim.Displacement.to_numpy()
                du = sim.dU.to_numpy()
                sim.Displacement.from_numpy(u + du)

    def _solve_phase_field(self, field_tag: FieldTriplet = SPALL) -> float:
        """Solve the PF problem for one driver; return ``max|dphi|`` of the field within ``[Phi0, 1]``."""
        op = self._pf_op_shear if field_tag == SHEAR else self._pf_op
        solvers = self.components.solvers
        # See lesson L20261111-e5et.
        preconditioner = solvers.damage_preconditioner if self._strict_pf_history else None
        if (
            self._strict_pf_history
            and self.config.solver.damage.phi_solver.preconditioner == "diagonal"
            and preconditioner is None
        ):
            raise RuntimeError("Grouped history PCG requires its assembled diagonal preconditioner")
        return cast(
            float,
            solve_phase_field(
                self._sim,
                self.components.solvers.damage,
                op,
                logger=logger,
                return_phi_change=True,
                fields=field_tag,
                solve_kwargs=damage_solve_kwargs_of(solvers),
                preconditioner=preconditioner,
                require_converged_history=self._strict_pf_history,
            ),
        )

    def _update_history(self, field_tag: FieldTriplet = SPALL) -> None:
        """Set ``H = max(H0, drive)`` for one driver on device (``_pf_helper.update_history``)."""
        op = self._pf_op_shear if field_tag == SHEAR else self._pf_op
        update_history(self._sim, op, field_tag)

    def _enforce_irreversibility(self, field_tag: FieldTriplet = SPALL) -> None:
        """Enforce ``phi >= phi_old`` (cracks don't heal) for one driver."""
        sim = self._sim
        if field_tag == SPALL and hasattr(sim, "Enforce_Phi_Irreversibility"):
            sim.Enforce_Phi_Irreversibility()
            return

        phi = getattr(sim, field_tag.phi, None)
        phi0 = getattr(sim, field_tag.phi0, None)
        if phi is None or phi0 is None:
            return

        if isinstance(phi, Mock) or isinstance(phi0, Mock):
            phi_np = phi.to_numpy()
            phi_old = phi0.to_numpy()
            phi.from_numpy(np.maximum(phi_np, phi_old))
        else:
            elementwise_max_field(phi, phi0)

    def _archive_pairs(self) -> list[tuple[str, str]]:
        """``(current, old)`` field-name pairs that :meth:`_archive_state` copies."""
        from tifem.Sim_managers.allocation.field_registry import config_old_state_pairs

        return config_old_state_pairs(self.config)

    def _archive_targets(self) -> list[Any] | None:
        """Every field :meth:`_archive_state` overwrites: the old-state archives of the sim
        and the element blocks, and the committed element history of the mechanical operator.

        ``None`` when one of them cannot be named (a legacy ``Swap`` kernel, or an operator
        whose ``commit_step`` does not list its history): the archive is then not reversible.
        """
        from tifem.Sim_managers.strategies.state_registry import StateRegistry

        pairs = self._archive_pairs()
        names = [name for pair in pairs for name in pair]
        targets: dict[int, Any] = {}
        for owner in (self._sim, *self._element_blocks().values()):
            if owner is None:
                continue
            if hasattr(owner, "Swap"):
                return None
            registry = StateRegistry(owner, names, required=False)
            for current, old in pairs:
                src, dst = registry.field(current), registry.field(old)
                if src is not None and dst is not None and dst is not src:
                    targets[id(dst)] = dst
        if callable(getattr(self._mech_op, "commit_step", None)):
            history = getattr(self._mech_op, "committed_history_fields", None)
            if not callable(history):
                return None
            for field in history():
                targets[id(field)] = field
        return list(targets.values())

    def _archive_state(self) -> None:
        """Swap old/new state pairs and commit path-dependent element history."""
        from tifem.Sim_managers.strategies.base import swap_state_fields

        pairs = self._archive_pairs()
        swap_state_fields(self._sim, pairs)
        for block in self._element_blocks().values():
            swap_state_fields(block, pairs)

        # Commit trial-only element history (cohesive max_delta/damage) at the
        # converged displacement.
        commit_step = getattr(self._mech_op, "commit_step", None)
        if callable(commit_step):
            commit_step(self._sim)

    def _mixed_output_fields(self, sim: Any) -> dict[str, np.ndarray]:
        fields = {}
        if self._wants_output("displacement"):
            fields["displacement"] = sim.Displacement.to_numpy()
        for block in self._element_blocks().values():
            for name in ("Stress", "Strain", "PEEQ"):
                key = f"{name.lower()}_{block.name}"
                if self._wants_output(key) and hasattr(block, name):
                    fields[key] = getattr(block, name).to_numpy()
                    fields[f"element_ids_{block.name}"] = block.original_ids
        return fields

    def _get_output_fields(self) -> dict[str, np.ndarray]:
        """Return the output fields.

        Phase-field keys: single mode ``phi``/``phase_field`` and ``history``;
        coupled mode ``phi_spall``, ``phi_shear``, ``history_spall``,
        ``history_shear``.
        """
        sim = self._sim
        if self._element_blocks():
            return self._mixed_output_fields(sim)
        fields: dict[str, np.ndarray] = {}

        base_names: dict[str, tuple[str, ...]] = {
            "Displacement": ("displacement",),
            "Stress": ("stress",),
            "Strain": ("strain",),
            "PEEQ": ("peeq",),
        }

        if self._coupled_pf:
            pf_names: dict[str, tuple[str, ...]] = {
                "Phi": ("phi_spall",),
                "Phi_shear": ("phi_shear",),
                "History": ("history_spall",),
                "History_shear": ("history_shear",),
            }
        else:
            pf_names = {
                "Phi": ("phi", "phase_field"),
                "History": ("history",),
            }

        from tifem.Sim_managers.allocation.field_allocator import FieldSet

        field_set = getattr(sim, "fields", None)
        if isinstance(field_set, FieldSet) and field_set.phase_support is not None:
            support = field_set.phase_support
            fields["phase_field_active_node"] = support.node_mask
            fields["phase_field_active_gp"] = support.gp_mask
        output_names = {**base_names, **pf_names}
        for attr_name, aliases in output_names.items():
            if hasattr(sim, attr_name):
                field = getattr(sim, attr_name)
                if hasattr(field, "to_numpy"):
                    if isinstance(field_set, FieldSet) and field_set.has_field(attr_name):
                        data = field_set.to_original_numpy(attr_name)
                    else:
                        data = field.to_numpy()
                    for alias in aliases:
                        fields[alias] = data

        # A Law card's committed state, by the names its layout declares.
        integrator = getattr(self._mech_op, "integrator", None)
        state_names = getattr(integrator, "state_output_names", None)
        if callable(state_names):
            for name in state_names():
                if self._wants_output(name):
                    fields[name] = integrator.state_output(name)

        interface_fields = getattr(self._mech_op, "interface_output_fields", None)
        if callable(interface_fields):
            from tifem.Sim_managers.factories.composite_boxel_route import INTERFACE_OUTPUT_NAMES

            fields.update(
                interface_fields(
                    [name for name in INTERFACE_OUTPUT_NAMES if self._wants_output(name)]
                )
            )
        return fields
