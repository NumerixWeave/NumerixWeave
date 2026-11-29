"""Application binding (evaluator, projection, bound selector) for the mixed projected L-BFGS.

Iteration, inverse and line search stay in ``tisolvers``; callbacks return only scalars.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from tifft.Sim_managers.strategies.energy_minimization import (
    LocalSettlementError,
    TransactionalEnergyEvaluator,
)
from tifft.Sim_managers.strategies.incremental_energy import (
    AcceptedAnchor,
    EnergyCandidate,
    EnergyToken,
)
from tisolvers.nonlinear import (
    MixedLBFGSResult,
    MixedLBFGSSettings,
    MixedObjectiveEvaluation,
    MixedProjectedLBFGS,
    TrialEvaluationFailure,
)
from tisolvers.utils import EnergyBlockVector


class TransactionalProjectedEnergyProblem:
    """Fixed-anchor view of one transactional incremental-energy problem."""

    def __init__(
        self,
        evaluator: TransactionalEnergyEvaluator,
        *,
        anchor: AcceptedAnchor,
        seed: Any,
        token_template: EnergyToken,
        vector_factory: Callable[[], EnergyBlockVector],
        free_damage_selector: Callable[[EnergyBlockVector, EnergyBlockVector], Any],
        energy_resolution: float | Callable[[object, object], float] = 0.0,
    ) -> None:
        if token_template.vector_space != anchor.vector_space:
            raise ValueError("token and accepted anchor use different vector spaces")
        if token_template.anchor_id != anchor.identity:
            raise ValueError("token template does not bind the accepted anchor")
        if not callable(vector_factory) or not callable(free_damage_selector):
            raise TypeError("vector factory and free-damage selector must be callable")
        if not callable(energy_resolution):
            value = float(energy_resolution)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("energy resolution must be finite and nonnegative")
        self.evaluator = evaluator
        self.anchor = anchor
        self.seed = seed
        self.token_template = token_template
        self._vector_factory = vector_factory
        self._free_damage_selector = free_damage_selector
        self._energy_resolution = energy_resolution
        self._generation = token_template.generation
        self.certified_evaluation = None
        self.final_certificate = None
        self.objective_id = (
            f"{token_template.model_id}:{token_template.vector_space.layout_id}:"
            f"{token_template.vector_space.metric_id}"
        )
        self.anchor_id = f"{anchor.identity}:{anchor.history_generation}"

    def vector_factory(self) -> EnergyBlockVector:
        return self._vector_factory()

    def rebind_accepted_anchor(self, *, anchor, seed, token_template):
        """Advance physical metadata, keeping solver/device workspaces; the solver resets its
        history.
        """
        self.evaluator._validate_token(token_template, anchor)
        self.evaluator.backend.restore_anchor(anchor)
        self.evaluator.backend.restore_seed(seed)
        TransactionalProjectedEnergyProblem.__init__(
            self,
            self.evaluator,
            anchor=anchor,
            seed=seed,
            token_template=token_template,
            vector_factory=self._vector_factory,
            free_damage_selector=self._free_damage_selector,
            energy_resolution=self._energy_resolution,
        )

    def evaluate(self, state: EnergyBlockVector) -> MixedObjectiveEvaluation:
        self._generation += 1
        token = replace(self.token_template, generation=self._generation)
        try:
            evaluation = self.evaluator.evaluate(
                EnergyCandidate(token, state),
                anchor=self.anchor,
                seed=self.seed,
                need_gradient=True,
            )
        except LocalSettlementError as error:
            status = error.status
            if status not in {
                "local_minimization_failed",
                "local_reduced_nonsmooth",
                "local_condensation_singular",
                "nonfinite",
            }:
                status = "local_minimization_failed"
            raise TrialEvaluationFailure(status) from error
        except FloatingPointError as error:
            raise TrialEvaluationFailure("nonfinite") from error
        except ValueError as error:
            message = str(error)
            if message.startswith("nonfinite "):
                raise TrialEvaluationFailure("nonfinite") from error
            if message == "local settlement must provide a branch signature":
                raise TrialEvaluationFailure("local_reduced_nonsmooth") from error
            raise
        return MixedObjectiveEvaluation(
            objective=evaluation.objective,
            branch_signature=evaluation.branch_signature,
            payload=evaluation,
        )

    def copy_gradient(
        self,
        out: EnergyBlockVector,
        evaluation: MixedObjectiveEvaluation,
    ) -> None:
        self.evaluator.copy_gradient(out, evaluation.payload)

    def energy_change(
        self,
        base: MixedObjectiveEvaluation,
        trial: MixedObjectiveEvaluation,
    ) -> float:
        return self.evaluator.energy_change(base.payload, trial.payload)

    def energy_resolution(
        self,
        base: MixedObjectiveEvaluation,
        trial: MixedObjectiveEvaluation,
    ) -> float:
        if callable(self._energy_resolution):
            value = float(self._energy_resolution(base.payload, trial.payload))
        else:
            value = float(self._energy_resolution)
        if not math.isfinite(value):
            raise TrialEvaluationFailure("nonfinite")
        if value < 0.0:
            raise TrialEvaluationFailure("energy_resolution_limit")
        return value

    def project(self, out: EnergyBlockVector, candidate: EnergyBlockVector) -> None:
        self.evaluator.project_mechanics(out, candidate)
        self.evaluator.project_damage(out, out, anchor=self.anchor)

    def free_damage_selector(
        self,
        state: EnergyBlockVector,
        gradient: EnergyBlockVector,
    ) -> Any:
        return self._free_damage_selector(state, gradient)

    @staticmethod
    def certificate_evaluation_cost() -> int:
        """Reserve the evaluator's mandatory independent repeat evaluation."""
        return 1

    @staticmethod
    def certificate_gradient_evaluation_cost() -> int:
        """The independent repeat assembles a fresh physical gradient."""
        return 1

    def certify(self, evaluation: MixedObjectiveEvaluation):
        self.certified_evaluation = evaluation.payload
        self.final_certificate = self.evaluator.certify(evaluation.payload)
        return self.final_certificate


def solve_transactional_energy_plbfgs(
    evaluator: TransactionalEnergyEvaluator,
    state: EnergyBlockVector,
    *,
    anchor: AcceptedAnchor,
    seed: Any,
    token_template: EnergyToken,
    vector_factory: Callable[[], EnergyBlockVector],
    free_damage_selector: Callable[[EnergyBlockVector, EnergyBlockVector], Any],
    settings: MixedLBFGSSettings | None = None,
    energy_resolution: float | Callable[[object, object], float] = 0.0,
) -> MixedLBFGSResult:
    """Run the opt-in mixed solver without committing the accepted anchor."""
    problem = TransactionalProjectedEnergyProblem(
        evaluator,
        anchor=anchor,
        seed=seed,
        token_template=token_template,
        vector_factory=vector_factory,
        free_damage_selector=free_damage_selector,
        energy_resolution=energy_resolution,
    )
    return MixedProjectedLBFGS(problem, settings).solve(state)


__all__ = [
    "TransactionalProjectedEnergyProblem",
    "solve_transactional_energy_plbfgs",
]
