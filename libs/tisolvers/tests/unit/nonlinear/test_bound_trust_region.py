"""``BoundTrustRegion``: exact quadratic models, feasible Cauchy and refinement steps,
negative-curvature exits on the feasible boundary, and fail-closed certification on mixed
mechanical-damage problems.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tisolvers.nonlinear.bound_trust_region import BoundTrustRegion, TrustRegionSettings
from tisolvers.nonlinear.constrained_curvature import dense_critical_cone
from tisolvers.nonlinear.lbfgs_mixed_box import MixedObjectiveEvaluation, TrialEvaluationFailure

from .test_lbfgs_mixed_box import _Block, _block


class Coordinates:
    dimension = 4

    def __init__(self, problem):
        self.problem = problem

    def restrict(self, vector):
        return vector.values()

    def lift(self, values, out):
        out.assign(values)

    def direction_bounds(self, state):
        return self.problem.lower - state.values(), self.problem.upper - state.values()


class Quadratic:
    vector_factory = _Block

    def __init__(self, hessian, linear, lower=None, upper=None):
        self.H = np.asarray(hessian, float)
        self.g = np.asarray(linear, float)
        self.lower = np.array([-np.inf, -np.inf, 0, 0] if lower is None else lower, float)
        self.upper = np.array([np.inf, np.inf, 1, 1] if upper is None else upper, float)
        self.calls = 0
        self.invalid_once = False

    def project(self, out, state):
        out.assign(np.clip(state.values(), self.lower, self.upper))

    def evaluate(self, state):
        self.calls += 1
        if self.invalid_once and self.calls == 2:
            raise TrialEvaluationFailure("local_minimization_failed")
        x = state.values()
        return MixedObjectiveEvaluation(
            float(self.g @ x + 0.5 * x @ self.H @ x), "smooth", x.copy()
        )

    def copy_gradient(self, out, evaluation):
        out.assign(self.g + self.H @ evaluation.payload)

    def energy_change(self, base, trial):
        p = trial.payload - base.payload
        return float((self.g + self.H @ base.payload) @ p + 0.5 * p @ self.H @ p)

    def energy_resolution(self, base, trial):
        return 0.0

    def freeze_hessian(self, evaluation):
        return self.H.copy()

    def apply_hessian(self, out, direction, generation):
        out.assign(generation @ direction.values())

    def free_face(self, point):
        return (point.damage > self.lower[2:]) & (point.damage < self.upper[2:])

    def box_step_limit(self, point, direction):
        x, d = point.values(), direction.values()
        active = d != 0
        distances = (
            np.where(d[active] > 0, self.upper[active] - x[active], self.lower[active] - x[active])
            / d[active]
        )
        return max(0.0, float(np.min(distances, initial=np.inf)))

    def curvature_diagnostic(self, state, evaluation, generation, budget):
        return dense_critical_cone(
            self, state, evaluation, generation, coordinate_map=Coordinates(self), budget=budget
        )

    def certificate_evaluation_cost(self):
        return 1

    def certify(self, evaluation):
        self.calls += 1
        return SimpleNamespace(
            passed=True, status="accepted", objective_evaluations=1, gradient_evaluations=1
        )


def test_exact_quadratic_rho_and_work_and_no_storage_growth():
    p = Quadratic(np.diag([2, 3, 4, 5]), [-0.4, 0.3, -1, -2])
    state = _block([0, 0, 0, 0])
    solver = BoundTrustRegion(p)
    storage = [id(v) for v in solver.v.values()]
    result = solver.solve(state)
    assert result.accepted
    np.testing.assert_allclose(state.values(), [0.2, -0.1, 0.25, 0.4], atol=2e-9)
    assert result.work.objective_evaluations == p.calls <= 1000
    assert all(abs(row["rho"] - 1) < 1e-8 for row in result.trial_log)
    assert [id(v) for v in solver.v.values()] == storage
    assert result.curvature.status == "no_negative_curvature_detected"


@pytest.mark.parametrize("radius", [0.01, 1.0, 4.0])
def test_feasible_cauchy_and_refinement_never_worse(radius):
    p = Quadratic(np.diag([-2, 1, 0, 3]), [0.1, -0.2, -4, -5], upper=[np.inf, np.inf, 0.05, 0.05])
    state, gradient = _block([0, 0, 0, 0]), _block(p.g)
    solver = BoundTrustRegion(p)
    step, model = solver.model_step(state, gradient, p.H, radius)
    assert model.model_value <= model.cauchy_model_value < 0
    assert step.rms_norm() <= radius * (1 + 1e-12)
    assert np.all(step.damage <= 0.05 + 1e-14)
    assert np.all(step.damage >= 0)


def test_active_cauchy_columns_enter_free_residual():
    H = np.array([[3, 0, 2, 0], [0, 1, 0, 0], [2, 0, 3, 0], [0, 0, 0, 1.0]])
    p = Quadratic(H, [0, 0, -4, 0], upper=[np.inf, np.inf, 0.1, 0])
    solver = BoundTrustRegion(p)
    step, model = solver.model_step(_block([0, 0, 0, 0]), _block(p.g), H, 1)
    np.testing.assert_allclose(step.values(), [-0.2 / 3, 0, 0.1, 0], atol=1e-14)
    assert model.model_value < model.cauchy_model_value


@pytest.mark.parametrize("curvature", [0.0, -1.0])
def test_nonpositive_curvature_stops_on_feasible_boundary(curvature):
    H = np.diag([curvature, 1, 1, 1])
    p = Quadratic(H, [-1, 0, 0, 0])
    step, model = BoundTrustRegion(p).model_step(_block([0, 0, 0, 0]), _block(p.g), H, 0.3)
    assert model.model_value < 0
    assert step.rms_norm() == pytest.approx(0.3)
    assert np.isfinite(step.values()).all()


def test_nonzero_projected_gradient_with_insufficient_scale_is_failure():
    p = Quadratic(np.diag([1e30, 1, 1, 1]), [1, 0, 0, 0])
    step, result = BoundTrustRegion(p, TrustRegionSettings(max_cauchy_trials=1)).model_step(
        _block([0, 0, 0, 0]), _block(p.g), p.H, 0.1
    )
    assert result.status == "cauchy_unresolved"
    assert step.rms_norm() == 0


def test_invalid_trial_shrinks_and_reuses_base_and_certification_budget():
    p = Quadratic(np.eye(4), [-0.2, 0, 0, 0])
    p.invalid_once = True
    result = BoundTrustRegion(p).solve(_block([0, 0, 0, 0]))
    assert result.accepted
    assert result.work.invalid_trials == 1
    assert result.trial_log[0]["next_radius"] == pytest.approx(0.025)
    assert result.work.objective_evaluations == p.calls


@pytest.mark.parametrize("bad", [lambda x: x, -1, 0, object()])
def test_unqualified_preconditioner_rejected(bad):
    with pytest.raises(TypeError):
        BoundTrustRegion(Quadratic(np.eye(4), [0] * 4), preconditioner=bad)


@pytest.mark.parametrize(
    "linear,status", [([0, 0, 0, 0], "stationary_unstable"), ([0, 0, 1, 0], "converged")]
)
def test_weak_bound_negative_curvature_and_strong_bound_exclusion(linear, status):
    p = Quadratic(np.diag([1, 1, -2, 1]), linear)
    result = BoundTrustRegion(p).solve(_block([0, 0, 0, 0]))
    assert result.status == status
    assert result.curvature.hvps == 4
    if status == "stationary_unstable":
        assert result.curvature.feasible_energy_change < 0
        assert not result.accepted


def test_zero_gradient_mechanical_saddle_cannot_bypass_diagnostic():
    p = Quadratic(np.diag([-2, 1, 1, 1]), [0] * 4)
    result = BoundTrustRegion(p).solve(_block([0] * 4))
    assert result.status == "stationary_unstable"
    assert result.work.curvature_trials == 1


def test_budget_is_finite_and_certificate_counted():
    p = Quadratic(np.diag([100, 2, 3, 4]), [-10, -1, -1, -1])
    result = BoundTrustRegion(p, TrustRegionSettings(max_objective_evaluations=2)).solve(
        _block([0] * 4)
    )
    assert result.status == "budget_exhausted"
    assert result.work.objective_evaluations == p.calls == 2


def test_nonsymmetric_hessian_diagnostic_is_not_symmetrized():
    H = np.eye(4)
    H[0, 1] = 1
    result = BoundTrustRegion(Quadratic(H, [0] * 4)).solve(_block([0] * 4))
    assert result.status == "curvature_inconclusive"
    assert result.curvature.method == "nonsymmetric-hessian"


def test_all_fixed_damage_preserves_bounds_and_mechanics_still_moves():
    p = Quadratic(
        np.eye(4),
        [-1, 0.3, -10, 10],
        lower=[-np.inf, -np.inf, 0.4, 0.6],
        upper=[np.inf, np.inf, 0.4, 0.6],
    )
    state = _block([0, 0, 0.4, 0.6])
    result = BoundTrustRegion(p).solve(state)
    assert result.accepted
    np.testing.assert_allclose(state.values(), [1, -0.3, 0.4, 0.6], atol=1e-12)


def test_projector_null_mode_is_excluded_from_dense_coordinates():
    class ReducedCoordinates(Coordinates):
        dimension = 3

        def restrict(self, vector):
            return vector.values()[[0, 2, 3]]

        def lift(self, values, out):
            full = np.zeros(4)
            full[[0, 2, 3]] = values
            out.assign(full)

        def direction_bounds(self, state):
            lo, hi = super().direction_bounds(state)
            return lo[[0, 2, 3]], hi[[0, 2, 3]]

    p = Quadratic(np.diag([1, -100, 1, 1]), [0] * 4)
    state = _block([0] * 4)
    report = dense_critical_cone(
        p, state, p.evaluate(state), p.H, coordinate_map=ReducedCoordinates(p), budget=3
    )
    assert report.status == "no_negative_curvature_detected"
    assert report.hvps == 3


def test_projected_actual_step_prediction_uses_modified_displacement():
    class RoundedProjection(Quadratic):
        def project(self, out, state):
            super().project(out, state)
            # A deterministic additional feasible projection onto x0<=.03.
            out.mechanical[0] = min(out.mechanical[0], 0.03)

    p = RoundedProjection(np.eye(4), [-1, 0, 0, 0])
    result = BoundTrustRegion(p).solve(_block([0] * 4))
    assert result.trial_log
    for row in result.trial_log:
        assert row["rho"] == pytest.approx(1.0)
