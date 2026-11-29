"""``MixedProjectedLBFGS`` on mixed mechanical-damage energy blocks: the two-loop recursion
against dense BFGS inverses, accepted-pair history, active-bound solutions, classified
failures and objective budgets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pytest

from tisolvers.nonlinear.lbfgs_mixed_box import (
    MixedLBFGSHistory,
    MixedLBFGSSettings,
    MixedObjectiveEvaluation,
    MixedProjectedLBFGS,
    TrialEvaluationFailure,
)
from tisolvers.utils import EnergyBlockNorms, EnergyBlockVector, EnergyVectorSpace


def _space() -> EnergyVectorSpace:
    return EnergyVectorSpace(
        layout_id="mixed-lbfgs-test",
        metric_id="euclidean-test-v1",
        voxel_weights_id="unit-weights",
        tensor_convention="mandel_symmetric_3d",
        strain_scale=1.0,
        energy_density_scale=1.0,
    )


class _Block(EnergyBlockVector):
    def __init__(self) -> None:
        self.mechanical = np.zeros(2)
        self.damage = np.zeros(2)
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
        return float(self.mechanical @ other.mechanical + self.damage @ other.damage)

    def rms_norm(self):
        return self.dot(self) ** 0.5

    def block_max_norms(self):
        return EnergyBlockNorms(
            float(np.max(np.abs(self.mechanical), initial=0.0)),
            float(np.max(np.abs(self.damage), initial=0.0)),
        )

    def all_finite(self):
        return bool(np.isfinite(self.mechanical).all() and np.isfinite(self.damage).all())

    def project_mechanics(self):
        pass

    def project_damage(self, lower, upper):
        np.clip(self.damage, lower, upper, out=self.damage)

    def apply_damage_mask(self, mask):
        self.damage *= mask

    def assign(self, values) -> None:
        values = np.asarray(values, dtype=np.float64)
        self.mechanical[:] = values[:2]
        self.damage[:] = values[2:]

    def values(self) -> np.ndarray:
        return np.concatenate((self.mechanical, self.damage))


class _WeightedBlock(_Block):
    _weights = np.diag((0.25, 1.5, 0.5, 2.0))

    def __init__(self) -> None:
        super().__init__()
        self.space = replace(
            _space(),
            metric_id="diagonal-weighted-test-v1",
            voxel_weights_id="nonuniform-weights",
        )

    def dot(self, other):
        self.require_compatible(other)
        return float(self.values() @ self._weights @ other.values())


def _block(values) -> _Block:
    result = _Block()
    result.assign(values)
    return result


def _weighted_block(values) -> _WeightedBlock:
    result = _WeightedBlock()
    result.assign(values)
    return result


def _dense_inverse(pairs, scale):
    matrix = scale * np.eye(4)
    for step, y in pairs:
        rho = 1.0 / float(step @ y)
        left = np.eye(4) - rho * np.outer(step, y)
        right = np.eye(4) - rho * np.outer(y, step)
        matrix = left @ matrix @ right + rho * np.outer(step, step)
    return matrix


def _dense_weighted_inverse(pairs, scale, weights):
    matrix = scale * np.eye(4)
    for step, y in pairs:
        rho = 1.0 / float(step @ weights @ y)
        left = np.eye(4) - rho * np.outer(step, y) @ weights
        right = np.eye(4) - rho * np.outer(y, step) @ weights
        matrix = left @ matrix @ right + rho * np.outer(step, step) @ weights
    return matrix


def test_mixed_two_loop_matches_dense_bfgs_inverse_and_selector_sandwich() -> None:
    history = MixedLBFGSHistory(_Block, capacity=4)
    history.prepare(objective_id="energy-v0", anchor_id="accepted-0")
    pairs = (
        (np.array((0.3, -0.1, 0.2, 0.1)), np.array((0.8, 0.1, 0.5, 0.2))),
        (np.array((-0.1, 0.25, 0.05, -0.1)), np.array((-0.2, 0.9, 0.15, -0.25))),
    )
    for step, y in pairs:
        assert step @ y > 0.0
        assert history.update(
            _block(step),
            _block(y),
            accepted=True,
            branch_continuous=True,
        )

    gradient = np.array((0.4, -0.3, 0.7, -0.2))
    full_action_before = _Block()
    history.apply_inverse(full_action_before, _block(gradient), np.ones(2, bool))
    selector = np.array((True, False))
    action = _Block()
    history.apply_inverse(action, _block(gradient), selector)

    q = np.diag((1.0, 1.0, 1.0, 0.0))
    dense = q @ _dense_inverse(pairs, history.inverse_scale) @ q @ gradient
    np.testing.assert_allclose(action.values(), dense, rtol=2.0e-14, atol=2.0e-14)
    assert gradient @ action.values() > 0.0
    full_action_after = _Block()
    history.apply_inverse(full_action_after, _block(gradient), np.ones(2, bool))
    np.testing.assert_array_equal(full_action_after.values(), full_action_before.values())


def test_mixed_two_loop_matches_dense_inverse_in_nonuniform_metric() -> None:
    history = MixedLBFGSHistory(_WeightedBlock, capacity=3)
    history.prepare(objective_id="weighted-energy", anchor_id="accepted-0")
    pairs = (
        (np.array((0.3, -0.1, 0.2, 0.1)), np.array((0.8, 0.1, 0.5, 0.2))),
        (np.array((-0.1, 0.25, 0.05, -0.1)), np.array((-0.2, 0.9, 0.15, -0.25))),
    )
    for step, y in pairs:
        assert step @ _WeightedBlock._weights @ y > 0.0
        assert history.update(
            _weighted_block(step),
            _weighted_block(y),
            accepted=True,
            branch_continuous=True,
        )

    gradient = np.array((0.4, -0.3, 0.7, -0.2))
    selector = np.array((True, False))
    action = _WeightedBlock()
    history.apply_inverse(action, _weighted_block(gradient), selector)

    q = np.diag((1.0, 1.0, 1.0, 0.0))
    dense = (
        q
        @ _dense_weighted_inverse(pairs, history.inverse_scale, _WeightedBlock._weights)
        @ q
        @ gradient
    )
    np.testing.assert_allclose(action.values(), dense, rtol=2.0e-14, atol=2.0e-14)
    assert gradient @ _WeightedBlock._weights @ action.values() > 0.0


def test_history_uses_only_accepted_pairs_and_resets_on_identity_or_branch_change() -> None:
    history = MixedLBFGSHistory(_Block, capacity=2)
    assert history.prepare(objective_id="energy-v0", anchor_id="accepted-0")
    step = _block((1.0, 0.0, 0.0, 0.0))
    y = _block((2.0, 0.0, 0.0, 0.0))
    assert not history.update(step, y, accepted=False, branch_continuous=True)
    assert history.size == 0
    assert history.update(step, y, accepted=True, branch_continuous=True)
    assert history.size == 1
    assert not history.prepare(objective_id="energy-v0", anchor_id="accepted-0")
    assert history.size == 1
    assert history.prepare(objective_id="energy-v0", anchor_id="accepted-1")
    assert history.size == 0
    assert history.update(step, y, accepted=True, branch_continuous=True)
    assert not history.update(step, y, accepted=True, branch_continuous=False)
    assert history.size == 0


def test_history_detects_corrupted_reciprocal_curvature() -> None:
    history = MixedLBFGSHistory(_Block)
    history.prepare(objective_id="energy-v0", anchor_id="accepted-0")
    assert history.update(
        _block((1.0, 0.0, 0.0, 0.0)),
        _block((2.0, 0.0, 0.0, 0.0)),
        accepted=True,
        branch_continuous=True,
    )
    history._pairs[-1] = replace(history._pairs[-1], reciprocal_curvature=-1.0)
    with pytest.raises(RuntimeError, match="corrupted"):
        history.apply_inverse(_Block(), _block((1.0, 0.0, 0.0, 0.0)), np.ones(2, bool))
    assert history.size == 0


def test_skipped_pair_does_not_evict_valid_history_at_capacity() -> None:
    history = MixedLBFGSHistory(_Block, capacity=1)
    history.prepare(objective_id="energy-v0", anchor_id="accepted-0")
    assert history.update(
        _block((1.0, 0.0, 0.0, 0.0)),
        _block((2.0, 0.0, 0.0, 0.0)),
        accepted=True,
        branch_continuous=True,
    )
    before = _Block()
    gradient = _block((0.5, -0.25, 0.0, 0.0))
    history.apply_inverse(before, gradient, np.ones(2, bool))

    assert not history.update(
        _block((1.0, 0.0, 0.0, 0.0)),
        _block((-1.0, 0.0, 0.0, 0.0)),
        accepted=True,
        branch_continuous=True,
    )

    after = _Block()
    history.apply_inverse(after, gradient, np.ones(2, bool))
    assert history.size == 1
    np.testing.assert_array_equal(after.values(), before.values())


@dataclass(frozen=True)
class _Certificate:
    passed: bool
    status: str
    diagnostics: dict[str, float]
    objective_evaluations: int = 0
    gradient_evaluations: int = 0


class _QuadraticProblem:
    objective_id = "quadratic-energy-v1"
    anchor_id = "accepted-0"

    def __init__(self, *, fail_first_trial=False, certificate_passes=True) -> None:
        self.matrix = np.diag((2.0, 4.0, 3.0, 5.0))
        self.rhs = np.array((1.0, -2.0, 3.0, -1.0))
        self.lower = np.array((0.0, 0.0))
        self.upper = np.array((0.6, 1.0))
        self.fail_first_trial = fail_first_trial
        self.failed = False
        self.certificate_passes = certificate_passes
        self.evaluated: list[np.ndarray] = []

    @staticmethod
    def vector_factory():
        return _Block()

    def evaluate(self, state):
        value = state.values().copy()
        self.evaluated.append(value)
        if self.fail_first_trial and len(self.evaluated) > 1 and not self.failed:
            self.failed = True
            raise TrialEvaluationFailure("local_minimization_failed")
        objective = 0.5 * value @ self.matrix @ value - self.rhs @ value
        return MixedObjectiveEvaluation(float(objective), "smooth", value)

    def copy_gradient(self, out, evaluation):
        out.assign(self.matrix @ evaluation.payload - self.rhs)

    @staticmethod
    def energy_change(base, trial):
        step = trial.payload - base.payload
        gradient = np.diag((2.0, 4.0, 3.0, 5.0)) @ base.payload - np.array((1.0, -2.0, 3.0, -1.0))
        return float(gradient @ step + 0.5 * step @ np.diag((2.0, 4.0, 3.0, 5.0)) @ step)

    @staticmethod
    def energy_resolution(base, trial):
        return 0.0

    def project(self, out, candidate):
        if out is not candidate:
            out.copy_from(candidate)
        out.project_mechanics()
        out.project_damage(self.lower, self.upper)

    def free_damage_selector(self, state, gradient):
        return (
            ((state.damage > self.lower) | (gradient.damage < 0.0))
            & ((state.damage < self.upper) | (gradient.damage > 0.0))
            & (self.lower < self.upper)
        )

    def certify(self, evaluation):
        state = _block(evaluation.payload)
        gradient = _block(self.matrix @ evaluation.payload - self.rhs)
        projected = _Block()
        projected.copy_from(state)
        projected.axpy(-1.0, gradient)
        self.project(projected, projected)
        projected.scale(-1.0)
        projected.axpy(1.0, state)
        maximum = max(
            projected.block_max_norms().mechanical_max,
            projected.block_max_norms().damage_max,
        )
        passed = self.certificate_passes and maximum <= 1.0e-8
        return _Certificate(passed, "accepted" if passed else "common_kkt_failed", {"max": maximum})

    @staticmethod
    def certificate_evaluation_cost():
        return 0

    @staticmethod
    def certificate_gradient_evaluation_cost():
        return 0


def _solver_settings(**changes):
    settings = MixedLBFGSSettings(
        max_iterations=80,
        mechanical_tolerance=1.0e-9,
        damage_tolerance=1.0e-9,
        rms_tolerance=1.0e-9,
        step_tolerance=1.0e-14,
    )
    return replace(settings, **changes)


def test_projected_solver_reaches_known_active_bound_solution_and_frees_lower_bound() -> None:
    problem = _QuadraticProblem()
    state = _block((0.0, 0.0, 0.0, 0.0))
    result = MixedProjectedLBFGS(problem, _solver_settings()).solve(state)

    expected = np.array((0.5, -0.5, 0.6, 0.0))
    np.testing.assert_allclose(state.values(), expected, atol=2.0e-9)
    assert result.status == "converged"
    assert result.accepted
    assert state.damage[0] == pytest.approx(problem.upper[0])
    assert result.work.accepted_steps > 0
    assert result.work.pairs_accepted > 0


def test_invalid_local_trial_backtracks_from_identical_base_and_is_counted() -> None:
    problem = _QuadraticProblem(fail_first_trial=True)
    state = _block((0.0, 0.0, 0.0, 0.0))
    result = MixedProjectedLBFGS(problem, _solver_settings()).solve(state)

    assert result.accepted
    assert result.work.invalid_trial_evaluations == 1
    np.testing.assert_array_equal(problem.evaluated[0], np.zeros(4))
    assert not np.array_equal(problem.evaluated[1], problem.evaluated[0])
    assert not np.array_equal(problem.evaluated[2], problem.evaluated[1])


@pytest.mark.parametrize(
    "failure_status",
    (
        "local_minimization_failed",
        "local_reduced_nonsmooth",
        "local_condensation_singular",
        "nonfinite",
    ),
)
def test_terminal_invalid_trials_preserve_mandatory_failure_status(failure_status) -> None:
    class _TerminalFailureProblem(_QuadraticProblem):
        def evaluate(self, state):
            if self.evaluated:
                self.evaluated.append(state.values().copy())
                raise TrialEvaluationFailure(failure_status)
            return super().evaluate(state)

    problem = _TerminalFailureProblem()
    result = MixedProjectedLBFGS(
        problem,
        _solver_settings(max_line_search_evaluations=3),
    ).solve(_block((0.0, 0.0, 0.0, 0.0)))

    assert result.status == failure_status
    assert not result.accepted
    assert result.work.invalid_trial_evaluations == 3
    assert result.work.gradient_evaluations == 1


def test_initial_invalid_evaluation_returns_classified_failure_without_certificate() -> None:
    class _InitialFailureProblem(_QuadraticProblem):
        def evaluate(self, state):
            self.evaluated.append(state.values().copy())
            raise TrialEvaluationFailure("local_condensation_singular")

    result = MixedProjectedLBFGS(
        _InitialFailureProblem(),
        _solver_settings(),
    ).solve(_block((0.0, 0.0, 0.0, 0.0)))

    assert result.status == "local_condensation_singular"
    assert result.certificate_status == "local_condensation_singular"
    assert not result.certificate_passed
    assert result.work.objective_evaluations == 1
    assert result.work.gradient_evaluations == 0
    assert result.work.certificate_evaluations == 0


def test_initial_nonfinite_gradient_returns_classified_failure() -> None:
    class _NonfiniteGradientProblem(_QuadraticProblem):
        def copy_gradient(self, out, evaluation):
            del evaluation
            out.assign((math.nan, 0.0, 0.0, 0.0))

    result = MixedProjectedLBFGS(
        _NonfiniteGradientProblem(),
        _solver_settings(),
    ).solve(_block((0.0, 0.0, 0.0, 0.0)))

    assert result.status == "nonfinite"
    assert not result.certificate_passed
    assert result.work.objective_evaluations == 1
    assert result.work.gradient_evaluations == 1


def test_raw_nonfinite_initial_state_fails_before_projection_or_evaluation() -> None:
    problem = _QuadraticProblem()
    state = _block((math.nan, 0.0, 0.0, 0.0))

    result = MixedProjectedLBFGS(problem, _solver_settings()).solve(state)

    assert result.status == "nonfinite"
    assert result.work.objective_evaluations == 0
    assert result.work.invalid_trial_evaluations == 1
    assert problem.evaluated == []


def test_nonfinite_trial_projection_is_a_structured_failure() -> None:
    class _NonfiniteTrialProjectionProblem(_QuadraticProblem):
        def __init__(self):
            super().__init__()
            self.project_calls = 0

        def project(self, out, candidate):
            super().project(out, candidate)
            self.project_calls += 1
            if self.project_calls > 1:
                out.damage[0] = math.nan

    result = MixedProjectedLBFGS(
        _NonfiniteTrialProjectionProblem(),
        _solver_settings(),
    ).solve(_block((0.0, 0.0, 0.0, 0.0)))

    assert result.status == "nonfinite"
    assert result.work.objective_evaluations == 1
    assert result.work.invalid_trial_evaluations == 1


def test_terminal_energy_resolution_failure_keeps_its_classification() -> None:
    class _InvalidResolutionProblem(_QuadraticProblem):
        @staticmethod
        def energy_resolution(base, trial):
            del base, trial
            raise TrialEvaluationFailure("energy_resolution_limit")

    result = MixedProjectedLBFGS(
        _InvalidResolutionProblem(),
        _solver_settings(max_line_search_evaluations=2),
    ).solve(_block((0.0, 0.0, 0.0, 0.0)))

    assert result.status == "energy_resolution_limit"
    assert result.work.invalid_trial_evaluations == 2
    assert result.work.gradient_evaluations == 3


def test_non_descent_rejection_does_not_count_an_objective_evaluation() -> None:
    problem = _QuadraticProblem()
    solver = MixedProjectedLBFGS(problem, _solver_settings())
    state = _block((0.0, 0.0, 0.0, 0.0))
    evaluation = problem.evaluate(state)
    gradient = _Block()
    problem.copy_gradient(gradient, evaluation)

    outcome = solver._line_search(state, evaluation, gradient, gradient, 4)

    assert outcome[0] == "non_descent"
    assert outcome[4] == 0
    assert len(problem.evaluated) == 1


def test_common_certificate_not_optimizer_motion_controls_acceptance() -> None:
    problem = _QuadraticProblem(certificate_passes=False)
    state = _block((0.0, 0.0, 0.0, 0.0))
    result = MixedProjectedLBFGS(problem, _solver_settings()).solve(state)

    assert result.status == "converged"
    assert not result.accepted
    assert result.certificate_status == "common_kkt_failed"


class _UnresolvedProblem(_QuadraticProblem):
    def evaluate(self, state):
        value = state.values().copy()
        self.evaluated.append(value)
        return MixedObjectiveEvaluation(1.0, "smooth", value)

    def copy_gradient(self, out, evaluation):
        out.assign(np.ones(4))

    @staticmethod
    def energy_change(base, trial):
        return 0.0

    @staticmethod
    def energy_resolution(base, trial):
        return 1.0e-15


def test_unresolved_energy_change_is_not_accepted_as_descent() -> None:
    problem = _UnresolvedProblem()
    state = _block((0.0, 0.0, 0.5, 0.5))
    result = MixedProjectedLBFGS(
        problem,
        _solver_settings(max_line_search_evaluations=4),
    ).solve(state)

    assert result.status == "energy_resolution_limit"
    assert result.work.projected_gradient_restarts == 0
    assert result.work.accepted_steps == 0


def test_total_objective_budget_stops_before_an_extra_trial() -> None:
    problem = _UnresolvedProblem()
    state = _block((0.0, 0.0, 0.5, 0.5))
    result = MixedProjectedLBFGS(
        problem,
        _solver_settings(
            max_objective_evaluations=3,
            max_line_search_evaluations=20,
        ),
    ).solve(state)

    assert result.status == "budget_exhausted"
    assert result.work.objective_evaluations == 3
    assert result.work.line_search_evaluations == 2
    assert result.work.gradient_evaluations == 3
    assert len(problem.evaluated) == 3
    assert result.work.projected_gradient_restarts == 0


def test_total_budget_reserves_declared_common_certificate_work() -> None:
    class _CertificateCostProblem(_UnresolvedProblem):
        @staticmethod
        def certificate_evaluation_cost():
            return 1

        def certify(self, evaluation):
            return replace(super().certify(evaluation), objective_evaluations=1)

    problem = _CertificateCostProblem()
    result = MixedProjectedLBFGS(
        problem,
        _solver_settings(
            max_objective_evaluations=3,
            max_line_search_evaluations=20,
        ),
    ).solve(_block((0.0, 0.0, 0.5, 0.5)))

    assert result.status == "budget_exhausted"
    assert result.work.objective_evaluations == 3
    assert result.work.certificate_evaluations == 1
    assert result.work.line_search_evaluations == 1
    assert len(problem.evaluated) == 2


def test_retained_history_failure_gets_exactly_one_projected_gradient_restart() -> None:
    problem = _UnresolvedProblem()
    solver = MixedProjectedLBFGS(
        problem,
        _solver_settings(max_line_search_evaluations=2),
    )
    solver.history.prepare(objective_id=problem.objective_id, anchor_id=problem.anchor_id)
    assert solver.history.update(
        _block((1.0, 0.0, 0.0, 0.0)),
        _block((2.0, 0.0, 0.0, 0.0)),
        accepted=True,
        branch_continuous=True,
    )

    result = solver.solve(_block((0.0, 0.0, 0.5, 0.5)))

    assert result.status == "energy_resolution_limit"
    assert result.work.projected_gradient_restarts == 1
    assert result.work.objective_evaluations == 5
    assert result.work.line_search_evaluations == 4


def test_small_step_with_failed_stationarity_is_stalled_not_success() -> None:
    problem = _QuadraticProblem(certificate_passes=False)
    state = _block((0.0, 0.0, 0.0, 0.0))
    result = MixedProjectedLBFGS(
        problem,
        _solver_settings(step_tolerance=10.0),
    ).solve(state)

    assert result.status == "stalled"
    assert not result.accepted


def test_solver_allocates_all_mixed_workspaces_before_the_hot_loop() -> None:
    class _LockedFactoryProblem(_QuadraticProblem):
        def __init__(self) -> None:
            super().__init__()
            self.factory_calls = 0
            self.locked = False

        def vector_factory(self):
            if self.locked:
                raise AssertionError("mixed-vector allocation occurred inside solve")
            self.factory_calls += 1
            return _Block()

    problem = _LockedFactoryProblem()
    solver = MixedProjectedLBFGS(problem, _solver_settings())
    allocated = problem.factory_calls
    assert allocated > 0
    problem.locked = True
    result = solver.solve(_block((0.0, 0.0, 0.0, 0.0)))

    assert result.accepted
    assert problem.factory_calls == allocated


def test_certificate_reserves_gradient_budget_but_charges_reported_work():
    class RepeatFailsBeforeGradient(_QuadraticProblem):
        @staticmethod
        def certificate_evaluation_cost():
            return 1

        @staticmethod
        def certificate_gradient_evaluation_cost():
            return 1

        def certify(self, evaluation):
            return _Certificate(False, "local_reduced_nonsmooth", {}, 1, 0)

    problem = RepeatFailsBeforeGradient()
    result = MixedProjectedLBFGS(problem, _solver_settings()).solve(_block((0.0, 0.0, 0.5, 0.5)))
    assert result.status == "converged"
    assert not result.accepted
    assert result.certificate_status == "local_reduced_nonsmooth"
    assert result.work.certificate_evaluations == 1
    assert result.work.objective_evaluations == len(problem.evaluated) + 1
    assert result.work.gradient_evaluations == len(problem.evaluated)
