"""``solve_transactional_energy_plbfgs``: seed/generation binding and failure taxonomy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from tifft.Sim_managers.strategies.energy_minimization import LocalSettlementError
from tifft.Sim_managers.strategies.energy_plbfgs import (
    TransactionalProjectedEnergyProblem,
    solve_transactional_energy_plbfgs,
)
from tifft.Sim_managers.strategies.incremental_energy import AcceptedAnchor, EnergyToken
from tisolvers.nonlinear import (
    MixedLBFGSSettings,
    MixedObjectiveEvaluation,
    TrialEvaluationFailure,
)
from tisolvers.utils import EnergyBlockNorms, EnergyBlockVector, EnergyVectorSpace


def _space() -> EnergyVectorSpace:
    return EnergyVectorSpace(
        layout_id="energy-plbfgs-test",
        metric_id="weighted-mixed-v1",
        voxel_weights_id="weights-0",
        tensor_convention="symmetric_tensor_3x3",
        strain_scale=1.0,
        energy_density_scale=1.0,
    )


class _Block(EnergyBlockVector):
    def __init__(self) -> None:
        self.mechanical = np.zeros((1, 3, 3))
        self.damage = np.zeros(1)
        self.space = _space()

    def copy_from(self, other):
        self.require_compatible(other)
        self.mechanical[...] = other.mechanical
        self.damage[...] = other.damage

    def zero(self):
        self.mechanical.fill(0.0)
        self.damage.fill(0.0)

    def axpy(self, alpha, other):
        self.require_compatible(other)
        self.mechanical += alpha * other.mechanical
        self.damage += alpha * other.damage

    def scale(self, alpha):
        self.mechanical *= alpha
        self.damage *= alpha

    def dot(self, other):
        self.require_compatible(other)
        return float(
            np.sum(self.mechanical * other.mechanical) + np.sum(self.damage * other.damage)
        )

    def rms_norm(self):
        return self.dot(self) ** 0.5

    def block_max_norms(self):
        return EnergyBlockNorms(
            float(np.max(np.abs(self.mechanical))),
            float(np.max(np.abs(self.damage))),
        )

    def all_finite(self):
        return bool(np.isfinite(self.mechanical).all() and np.isfinite(self.damage).all())

    def project_mechanics(self):
        self.mechanical[0] = 0.5 * (self.mechanical[0] + self.mechanical[0].T)

    def project_damage(self, lower, upper):
        np.clip(self.damage, lower, upper, out=self.damage)

    def apply_damage_mask(self, mask):
        self.damage *= mask


@dataclass(frozen=True)
class _Certificate:
    passed: bool
    status: str
    diagnostics: dict[str, float]
    objective_evaluations: int = 1
    gradient_evaluations: int = 1


class _TransactionalEvaluator:
    def __init__(self) -> None:
        self.lower = np.zeros(1)
        self.upper = np.ones(1)
        self.seed_ids: list[int] = []
        self.generations: list[int] = []
        self.anchor_ids: list[str] = []

    def evaluate(self, candidate, *, anchor, seed, need_gradient):
        assert need_gradient
        self.seed_ids.append(id(seed))
        self.generations.append(candidate.token.generation)
        self.anchor_ids.append(anchor.identity)
        mechanical = candidate.fields.mechanical.copy()
        damage = candidate.fields.damage.copy()
        objective = 0.5 * float(np.sum(mechanical * mechanical)) + 0.5 * float(
            np.sum((damage - 0.4) ** 2)
        )
        return SimpleNamespace(
            objective=objective,
            branch_signature="smooth",
            mechanical=mechanical,
            damage=damage,
        )

    @staticmethod
    def copy_gradient(out, evaluation):
        out.mechanical[...] = evaluation.mechanical
        out.damage[...] = evaluation.damage - 0.4

    @staticmethod
    def energy_change(base, trial):
        step_mechanical = trial.mechanical - base.mechanical
        step_damage = trial.damage - base.damage
        return float(
            np.sum(base.mechanical * step_mechanical)
            + 0.5 * np.sum(step_mechanical * step_mechanical)
            + np.sum((base.damage - 0.4) * step_damage)
            + 0.5 * np.sum(step_damage * step_damage)
        )

    @staticmethod
    def project_mechanics(out, candidate):
        if out is not candidate:
            out.copy_from(candidate)
        out.project_mechanics()

    def project_damage(self, out, candidate, *, anchor):
        if out is not candidate:
            out.copy_from(candidate)
        out.project_damage(self.lower, self.upper)

    @staticmethod
    def certify(evaluation):
        maximum = max(
            float(np.max(np.abs(evaluation.mechanical))),
            float(np.max(np.abs(evaluation.damage - 0.4))),
        )
        return _Certificate(maximum < 1.0e-10, "accepted", {"maximum": maximum})


def _anchor_token():
    anchor = AcceptedAnchor(
        identity="accepted-0",
        model_id="V0",
        vector_space=_space(),
        store_namespace="plbfgs-test",
        parent_identity="initial",
        history_generation=0,
        histories={},
    )
    token = EnergyToken(
        attempt=1,
        generation=4,
        model_id="V0",
        anchor_id=anchor.identity,
        store_namespace="plbfgs-test",
        anchor_history_generation=0,
        vector_space=_space(),
    )
    return anchor, token


def test_transactional_binding_reuses_seed_and_unique_generations_without_commit() -> None:
    evaluator = _TransactionalEvaluator()
    anchor, token = _anchor_token()
    seed = object()
    state = _Block()
    state.mechanical[0, 0, 1] = 0.2
    state.damage[0] = 0.0

    result = solve_transactional_energy_plbfgs(
        evaluator,
        state,
        anchor=anchor,
        seed=seed,
        token_template=token,
        vector_factory=_Block,
        free_damage_selector=lambda x, g: np.array(((x.damage[0] > 0.0) or (g.damage[0] < 0.0),)),
        settings=MixedLBFGSSettings(
            max_iterations=20,
            mechanical_tolerance=1.0e-10,
            damage_tolerance=1.0e-10,
            rms_tolerance=1.0e-10,
        ),
    )

    assert result.accepted
    np.testing.assert_allclose(state.mechanical, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(state.damage, 0.4, atol=1.0e-12)
    assert len(set(evaluator.generations)) == len(evaluator.generations)
    assert min(evaluator.generations) > token.generation
    assert set(evaluator.seed_ids) == {id(seed)}
    assert set(evaluator.anchor_ids) == {anchor.identity}
    assert anchor.history_generation == 0


def test_problem_identity_changes_when_anchor_generation_changes() -> None:
    evaluator = _TransactionalEvaluator()
    anchor, token = _anchor_token()
    first = TransactionalProjectedEnergyProblem(
        evaluator,
        anchor=anchor,
        seed=object(),
        token_template=token,
        vector_factory=_Block,
        free_damage_selector=lambda _x, _g: np.ones(1, bool),
    )
    changed_anchor = AcceptedAnchor(
        identity=anchor.identity,
        model_id=anchor.model_id,
        vector_space=anchor.vector_space,
        store_namespace=anchor.store_namespace,
        parent_identity=anchor.parent_identity,
        history_generation=1,
        histories={},
    )
    changed_token = EnergyToken(
        attempt=token.attempt,
        generation=token.generation,
        model_id=token.model_id,
        anchor_id=token.anchor_id,
        store_namespace=token.store_namespace,
        anchor_history_generation=1,
        vector_space=token.vector_space,
    )
    second = TransactionalProjectedEnergyProblem(
        evaluator,
        anchor=changed_anchor,
        seed=object(),
        token_template=changed_token,
        vector_factory=_Block,
        free_damage_selector=lambda _x, _g: np.ones(1, bool),
    )
    assert first.anchor_id != second.anchor_id


@pytest.mark.parametrize(
    ("error", "expected"),
    (
        (LocalSettlementError("local_condensation_singular"), "local_condensation_singular"),
        (LocalSettlementError("backend_specific_failure"), "local_minimization_failed"),
        (ValueError("nonfinite energy, term, or local certificate"), "nonfinite"),
        (
            ValueError("local settlement must provide a branch signature"),
            "local_reduced_nonsmooth",
        ),
        (FloatingPointError("invalid local arithmetic"), "nonfinite"),
    ),
)
def test_binding_maps_terminal_evaluation_failures_to_mandatory_taxonomy(
    error,
    expected,
) -> None:
    class _FailingEvaluator(_TransactionalEvaluator):
        def evaluate(self, candidate, *, anchor, seed, need_gradient):
            del candidate, anchor, seed, need_gradient
            raise error

    anchor, token = _anchor_token()
    problem = TransactionalProjectedEnergyProblem(
        _FailingEvaluator(),
        anchor=anchor,
        seed=object(),
        token_template=token,
        vector_factory=_Block,
        free_damage_selector=lambda _x, _g: np.ones(1, bool),
    )

    with pytest.raises(TrialEvaluationFailure) as failure:
        problem.evaluate(_Block())
    assert failure.value.status == expected


def test_binding_does_not_mask_unrelated_evaluator_value_error() -> None:
    class _FailingEvaluator(_TransactionalEvaluator):
        def evaluate(self, candidate, *, anchor, seed, need_gradient):
            del candidate, anchor, seed, need_gradient
            raise ValueError("foreign token contract violation")

    anchor, token = _anchor_token()
    problem = TransactionalProjectedEnergyProblem(
        _FailingEvaluator(),
        anchor=anchor,
        seed=object(),
        token_template=token,
        vector_factory=_Block,
        free_damage_selector=lambda _x, _g: np.ones(1, bool),
    )

    with pytest.raises(ValueError, match="foreign token"):
        problem.evaluate(_Block())


@pytest.mark.parametrize(
    ("resolution", "expected"),
    ((math.nan, "nonfinite"), (-1.0, "energy_resolution_limit")),
)
def test_binding_classifies_invalid_energy_resolution(resolution, expected) -> None:
    anchor, token = _anchor_token()
    problem = TransactionalProjectedEnergyProblem(
        _TransactionalEvaluator(),
        anchor=anchor,
        seed=object(),
        token_template=token,
        vector_factory=_Block,
        free_damage_selector=lambda _x, _g: np.ones(1, bool),
        energy_resolution=lambda _base, _trial: resolution,
    )
    evaluation = MixedObjectiveEvaluation(0.0, "smooth", object())

    with pytest.raises(TrialEvaluationFailure) as failure:
        problem.energy_resolution(evaluation, evaluation)
    assert failure.value.status == expected
