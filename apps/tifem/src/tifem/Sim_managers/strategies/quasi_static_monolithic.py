"""Quasi-static steps that solve displacement and damage together (experimental).

``QuasiStaticMonolithicStrategy`` runs ``physics.coupling_mode: monolithic``. Each load step is
one call of the block Newton solver of ``tisolvers``: the displacement with its prescribed
values, the damage between its value at the start of the step and one. With
``solver.monolithic.fallback.kind: staggered`` that solver goes on with staggered passes when the
coupled solve fails. A step that still does not converge is cut like any other quasi-static step.
Whether or not it is retried, a step that is not accepted leaves every field as the last accepted
step left it. This includes a step that ends in an exception after the solve, while its stress is
evaluated or its state is archived.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any

from tifem.Sim_managers.strategies._inner_solve_report import newton_summary
from tifem.Sim_managers.strategies.base import StepResult, _StateSnapshot
from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy
from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult

logger = logging.getLogger(__name__)


class QuasiStaticMonolithicStrategy(QuasiStaticStrategy):
    """Load stepping with one coupled solve of displacement and damage per step."""

    def __init__(self, config: Any, components: Any) -> None:
        super().__init__(config, components)
        self._coupled: Any = None
        #: Tolerances at which the last accepted state was accepted, by field. A step that starts
        #: within them has nothing to solve.
        self._accepted_tolerances: dict[str, float] = {}
        #: Totals over the run. An attempt that ends in an exception counts as rejected; the
        #: iterations and linear solves of a solve that raised are not known and not counted.
        self.solve_counts = {
            "accepted_steps": 0,
            "rejected_attempts": 0,
            "newton_iterations": 0,
            "linear_solves": 0,
        }
        #: Totals of the staggered fallback over the run; ``runs`` stays zero without one.
        self.fallback_counts: dict[str, Any] = {
            "runs": 0,
            "failed": 0,
            "triggers": {},
            "passes": 0,
            "iterations": {},
            "linear_solves": 0,
            "factorisations": 0,
            "resumes": 0,
            "seconds": 0.0,
        }

    def run_counters(self) -> dict[str, Any]:
        counts = {**self.solve_counts, "fallback": deepcopy(self.fallback_counts)}
        return {**super().run_counters(), "monolithic": counts}

    def _count_fallback(self, report: Any, t: float) -> None:
        """Add one run of the fallback to the totals; the first one of a run is a warning."""
        counts = self.fallback_counts
        if counts["runs"] == 0:
            logger.warning(
                "The coupled solve of the step ending at t=%.6g failed and the staggered fallback "
                "took over (%s, %.3g s). Later uses are only counted, in run_metadata.json.",
                t,
                report.describe(),
                report.seconds,
            )
        counts["runs"] += 1
        counts["failed"] += report.reason != "converged"
        counts["triggers"][report.trigger] = counts["triggers"].get(report.trigger, 0) + 1
        for name, iterations in report.iterations.items():
            counts["iterations"][name] = counts["iterations"].get(name, 0) + iterations
        for key in ("passes", "linear_solves", "factorisations", "resumes", "seconds"):
            counts[key] += getattr(report, key)

    def initialize(self) -> None:
        super().initialize()
        self._coupled = self.components.solvers.monolithic
        if self._coupled is None:
            raise RuntimeError("coupling_mode 'monolithic' needs components.solvers.monolithic")

    def _step_snapshot(self, *, checked_material_trial: bool) -> _StateSnapshot:
        """The copies of the cut-back, always in their complete form.

        Next to the live and archived state these are ``Force`` and the prescribed values, which
        an attempt overwrites too. The cut-back and :meth:`_step_attempt` share the copies.
        """
        return super()._step_snapshot(checked_material_trial=True)

    def _step_attempt(self, t: float) -> StepResult:
        """Solve the step ending at ``t`` and commit it when it converged, else undo it.

        The solve, the evaluation of the stress and the archive of the state are one operation:
        an exception in any of them puts back every field. The cut-back loop takes the copies
        before each attempt; without it they are taken here.
        """
        accepted = self._step_snapshot(checked_material_trial=True)
        if self._cutback_config() is None:
            accepted.take()
        try:
            result = self._solve_step(t)
            kept = self._keeps_step(solver_failed=result.solver_failed, converged=result.converged)
            if kept:
                # Stress, Strain and the internal force of the accepted state, for the output.
                sim = self._sim
                self._mech_op.assemble_residual(sim.Displacement, sim, sim.Force)
                self._archive_state()
        except BaseException:
            self.solve_counts["rejected_attempts"] += 1
            accepted.restore()
            raise
        if kept:
            self.solve_counts["accepted_steps"] += 1
            self._accepted_tolerances = result.metadata["monolithic"]["tolerances"]
        else:
            self.solve_counts["rejected_attempts"] += 1
            accepted.restore()
        return result

    def _solve_step(self, t: float) -> StepResult:
        """The coupled solve at the prescribed values of ``t``, in ``Displacement`` and ``Phi``."""
        step = self._step_count + 1
        self._update_bcs(t)
        coupled, sim = self._coupled, self._sim
        constraints = self._get_constraints()
        if constraints is not None:
            coupled.solver.set_fixed("u", constraints.mask, constraints.xD)
        coupled.solver.set_bounds("d", sim.Phi0, 1.0)
        outcome = coupled.solver.solve(coupled.state, coupled.references, self._accepted_tolerances)

        counts = self.solve_counts
        counts["newton_iterations"] += outcome.iterations
        counts["linear_solves"] += outcome.linear_solves
        force_norm = float(outcome.residual_norms.get("u", float("inf")))
        metadata: dict[str, Any] = {
            "monolithic": {
                "status": outcome.status,
                "linear_solves": outcome.linear_solves,
                "residual_norms": outcome.residual_norms,
                "tolerances": outcome.tolerances,
                "references": outcome.references,
                "increments": outcome.increments,
                "active": outcome.active,
            }
        }
        reason = "coupled solve"
        if outcome.fallback is not None:
            metadata["monolithic"]["fallback"] = outcome.fallback.as_dict()
            self._count_fallback(outcome.fallback, t)
            reason = outcome.fallback.describe()
        if not outcome.converged:
            for name, label in (("u", "force"), ("d", "damage")):
                reason += (
                    f"; {label} residual {outcome.residual_norms.get(name, float('inf')):.3e}, "
                    f"tolerance {outcome.tolerances[name]:.3e}, "
                    f"reference {outcome.references[name]:.3e}"
                )
            metadata["newton"] = newton_summary(
                status=outcome.status,
                reason=reason,
                iterations=outcome.iterations,
                residual_norm=force_norm,
                tol=outcome.tolerances["u"],
            )
        logger.debug("Step %d (t=%.6g): %s", step, t, metadata["monolithic"])
        return StepResult(
            step=step,
            time=t,
            dt=self._dt,
            converged=outcome.converged,
            iterations=outcome.iterations,
            residual_norm=force_norm,
            metadata=metadata,
            solver_failed=not outcome.converged,
        )

    def solve_static(self, *, warm_start: bool = False, t: float | None = None) -> SubSolveResult:
        """Refused: there is no solve of the displacement alone in this mode."""
        raise NotImplementedError(
            "solve_static is not available with physics.coupling_mode 'monolithic'"
        )
