"""Projected L-BFGS on mixed compatible-strain/damage vectors for incremental energies.

Entry point: :class:`MixedProjectedLBFGS`. Works only through
:class:`~tisolvers.utils.EnergyBlockVector`, so device-backed state stays on
the device; the application owns assembly, projection and certification
(failure classes: lesson L345).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

from tisolvers.utils import EnergyBlockNorms, EnergyBlockVector, transfer_guard
from tisolvers.utils.collective import refuse_distributed_solver
from tisolvers.utils.energy_block_ti import TaichiEnergyBlockVector

from ._lbfgs_backend import resolve_lbfgs_backend
from ._lbfgs_mixed_device import _DeviceMixedHistory


class TrialEvaluationFailure(RuntimeError):
    """A recoverable candidate evaluation failed before producing an energy."""

    def __init__(self, status: str) -> None:
        self.status = status
        super().__init__(status)


class MixedCertificate(Protocol):
    passed: bool
    status: str
    diagnostics: Any
    objective_evaluations: int
    gradient_evaluations: int


@dataclass(frozen=True)
class MixedObjectiveEvaluation:
    """Opaque application evaluation retained by the line search."""

    objective: float
    branch_signature: str
    payload: Any


class MixedProjectedEnergyProblem(Protocol):
    """Application operations required by the mixed optimizer."""

    objective_id: str
    anchor_id: str

    def vector_factory(self) -> EnergyBlockVector: ...

    def evaluate(self, state: EnergyBlockVector) -> MixedObjectiveEvaluation: ...

    def copy_gradient(
        self,
        out: EnergyBlockVector,
        evaluation: MixedObjectiveEvaluation,
    ) -> None: ...

    def energy_change(
        self,
        base: MixedObjectiveEvaluation,
        trial: MixedObjectiveEvaluation,
    ) -> float: ...

    def energy_resolution(
        self,
        base: MixedObjectiveEvaluation,
        trial: MixedObjectiveEvaluation,
    ) -> float: ...

    def project(self, out: EnergyBlockVector, candidate: EnergyBlockVector) -> None: ...

    def free_damage_selector(
        self,
        state: EnergyBlockVector,
        gradient: EnergyBlockVector,
    ) -> Any: ...

    def certificate_evaluation_cost(self) -> int: ...

    def certificate_gradient_evaluation_cost(self) -> int: ...

    def certify(self, evaluation: MixedObjectiveEvaluation) -> MixedCertificate: ...


@dataclass(frozen=True)
class MixedLBFGSSettings:
    """Fixed work limits and numerical controls for one solve."""

    history_size: int = 10
    max_iterations: int = 200
    max_objective_evaluations: int = 1000
    max_line_search_evaluations: int = 20
    armijo_c1: float = 1.0e-4
    backtrack: float = 0.5
    curvature_epsilon: float = 1.0e-8
    initial_inverse_scale: float = 1.0
    minimum_inverse_scale: float = 1.0e-12
    maximum_inverse_scale: float = 1.0e12
    mechanical_tolerance: float = 1.0e-8
    damage_tolerance: float = 1.0e-8
    rms_tolerance: float = 1.0e-8
    step_tolerance: float = 1.0e-14
    energy_resolution_factor: float = 0.0
    history_backend: str = field(default="auto", kw_only=True)

    def __post_init__(self) -> None:
        if self.history_backend not in ("auto", "host", "device"):
            raise ValueError(f"unknown history_backend {self.history_backend!r}")
        counts = (
            self.history_size,
            self.max_iterations,
            self.max_objective_evaluations,
            self.max_line_search_evaluations,
        )
        if min(counts) <= 0:
            raise ValueError("mixed L-BFGS work limits must be positive")
        if not (0.0 < self.armijo_c1 < 1.0):
            raise ValueError("armijo_c1 must lie in (0, 1)")
        if not (0.0 < self.backtrack < 1.0):
            raise ValueError("backtrack must lie in (0, 1)")
        positive = (
            self.curvature_epsilon,
            self.initial_inverse_scale,
            self.minimum_inverse_scale,
            self.maximum_inverse_scale,
            self.mechanical_tolerance,
            self.damage_tolerance,
            self.rms_tolerance,
            self.step_tolerance,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError("mixed L-BFGS tolerances and scales must be finite and positive")
        if not math.isfinite(self.energy_resolution_factor) or self.energy_resolution_factor < 0.0:
            raise ValueError("energy_resolution_factor must be finite and nonnegative")
        if self.minimum_inverse_scale > self.maximum_inverse_scale:
            raise ValueError("mixed L-BFGS inverse-scale bounds are reversed")


@dataclass(frozen=True)
class MixedLBFGSWork:
    objective_evaluations: int = 0
    gradient_evaluations: int = 0
    certificate_evaluations: int = 0
    line_search_evaluations: int = 0
    invalid_trial_evaluations: int = 0
    accepted_steps: int = 0
    projected_gradient_restarts: int = 0
    pairs_accepted: int = 0
    pairs_skipped: int = 0


@dataclass(frozen=True)
class MixedLBFGSResult:
    status: str
    iterations: int
    objective: float
    projected_rms: float
    projected_max: EnergyBlockNorms
    certificate_passed: bool
    certificate_status: str
    certificate_diagnostics: Any
    work: MixedLBFGSWork
    history_size: int
    inverse_scale: float

    @property
    def accepted(self) -> bool:
        return self.status == "converged" and self.certificate_passed


@dataclass(frozen=True)
class _SecantPair:
    step: EnergyBlockVector
    gradient_change: EnergyBlockVector
    reciprocal_curvature: float


@dataclass
class MixedLBFGSHistory:
    """Limited-memory inverse action ``Q H Q g`` in the fixed mixed-vector metric.

    ``Q`` masks/projects input and output; stored pairs are never rewritten
    when the damage selector changes.
    """

    vector_factory: Any
    capacity: int = 10
    curvature_epsilon: float = 1.0e-8
    initial_scale: float = 1.0
    minimum_scale: float = 1.0e-12
    maximum_scale: float = 1.0e12
    history_backend: str = field(default="auto", kw_only=True)
    _pairs: list[_SecantPair] = field(default_factory=list, init=False)
    _objective_id: str | None = field(default=None, init=False)
    _anchor_id: str | None = field(default=None, init=False)
    _scale: float = field(init=False)
    _step_storage: list[EnergyBlockVector] = field(init=False)
    _y_storage: list[EnergyBlockVector] = field(init=False)
    _q: EnergyBlockVector = field(init=False)
    _candidate_step: EnergyBlockVector = field(init=False)
    _candidate_y: EnergyBlockVector = field(init=False)
    _alphas: list[float] = field(init=False)

    def __post_init__(self) -> None:
        if self.capacity <= 0:
            raise ValueError("mixed L-BFGS history capacity must be positive")
        if not math.isfinite(self.curvature_epsilon) or self.curvature_epsilon <= 0.0:
            raise ValueError("curvature_epsilon must be finite and positive")
        if not (
            math.isfinite(self.initial_scale)
            and math.isfinite(self.minimum_scale)
            and math.isfinite(self.maximum_scale)
            and 0.0 < self.minimum_scale <= self.initial_scale <= self.maximum_scale
        ):
            raise ValueError("mixed L-BFGS inverse scales must be finite, positive and ordered")
        self._scale = self.initial_scale
        self._q = self.vector_factory()
        collective = getattr(self._q, "collective", None)
        if collective is not None:
            world = collective.provider.world_size()
            if world > 1 or collective.excludes_entries:
                refuse_distributed_solver(
                    "MixedProjectedLBFGS",
                    world,
                    "its secant history does not take the ownership of its vectors",
                )
        self.history_backend = resolve_lbfgs_backend(
            self.history_backend,
            getattr(self._q, "_reduce_dtype", None),
            is_taichi_vector=isinstance(self._q, TaichiEnergyBlockVector),
        )
        self._candidate_step = self.vector_factory()
        self._candidate_y = self.vector_factory()
        self._device = None
        if self.history_backend == "device":
            self._step_storage = []
            self._y_storage = []
            self._alphas = []
            self._device = _DeviceMixedHistory(self)
            return
        self._step_storage = [self.vector_factory() for _ in range(self.capacity)]
        self._y_storage = [self.vector_factory() for _ in range(self.capacity)]
        self._alphas = [0.0] * self.capacity

    @property
    def size(self) -> int:
        return self._device.size if self._device else len(self._pairs)

    @property
    def inverse_scale(self) -> float:
        return float(self._device.scale[None]) if self._device else self._scale

    def reset(self, *, objective_id: str | None = None, anchor_id: str | None = None) -> None:
        if self._device:
            self._device.reset()
        self._pairs.clear()
        self._scale = self.initial_scale
        self._objective_id = objective_id
        self._anchor_id = anchor_id

    def prepare(self, *, objective_id: str, anchor_id: str) -> bool:
        """Reset when the objective or accepted physical anchor changes."""
        if not objective_id or not anchor_id:
            raise ValueError("objective and anchor identities must be nonempty")
        changed = (self._objective_id, self._anchor_id) != (objective_id, anchor_id)
        if changed:
            self.reset(objective_id=objective_id, anchor_id=anchor_id)
        return changed

    def update(
        self,
        step: EnergyBlockVector,
        gradient_change: EnergyBlockVector,
        *,
        accepted: bool,
        branch_continuous: bool,
    ) -> bool:
        """Store one actual accepted scaled pair when its curvature is safe."""
        step.require_compatible(gradient_change)
        if not accepted:
            return False
        if not branch_continuous:
            self.reset(objective_id=self._objective_id, anchor_id=self._anchor_id)
            return False
        candidate_step = self._candidate_step
        candidate_y = self._candidate_y
        if self._device:
            candidate_step.require_compatible(step)
            candidate_y.require_compatible(gradient_change)
            candidate_step._projector(candidate_step.mechanical, step.mechanical)
            candidate_y._projector(candidate_y.mechanical, gradient_change.mechanical)
            stored = bool(self._device.update(step, gradient_change, candidate_step, candidate_y))
            self._device.size = min(self.capacity, self._device.size + int(stored))
            return stored
        candidate_step.copy_from(step)
        candidate_y.copy_from(gradient_change)
        candidate_step.project_mechanics()
        candidate_y.project_mechanics()
        if not candidate_step.all_finite() or not candidate_y.all_finite():
            return False
        sty = candidate_step.dot(candidate_y)
        sts = candidate_step.dot(candidate_step)
        yty = candidate_y.dot(candidate_y)
        threshold = self.curvature_epsilon * math.sqrt(max(0.0, sts * yty))
        if (
            not all(math.isfinite(value) for value in (sty, sts, yty, threshold))
            or sty <= threshold
            or yty <= 0.0
        ):
            return False
        if len(self._pairs) < self.capacity:
            index = len(self._pairs)
            stored_step = self._step_storage[index]
            stored_y = self._y_storage[index]
        else:
            oldest = self._pairs.pop(0)
            stored_step = oldest.step
            stored_y = oldest.gradient_change
        stored_step.copy_from(candidate_step)
        stored_y.copy_from(candidate_y)
        scale = sty / yty
        self._scale = min(self.maximum_scale, max(self.minimum_scale, scale))
        self._pairs.append(_SecantPair(stored_step, stored_y, 1.0 / sty))
        return True

    def apply_inverse(
        self,
        out: EnergyBlockVector,
        gradient: EnergyBlockVector,
        free_damage_selector: Any,
    ) -> bool:
        """Apply ``Q H Q`` and return whether retained history was used."""
        out.require_compatible(gradient)
        if self._device:
            self._q.require_compatible(gradient)
            return self._device.apply(out, gradient, free_damage_selector)
        q = self._q
        q.copy_from(gradient)
        q.project_mechanics()
        q.apply_damage_mask(free_damage_selector)
        if not q.all_finite():
            raise FloatingPointError("nonfinite mixed gradient before inverse action")
        pair_count = len(self._pairs)
        for reverse_index in range(pair_count):
            pair = self._pairs[pair_count - 1 - reverse_index]
            rho = pair.reciprocal_curvature
            if not math.isfinite(rho) or rho <= 0.0:
                self.reset(objective_id=self._objective_id, anchor_id=self._anchor_id)
                raise RuntimeError("corrupted mixed L-BFGS reciprocal curvature")
            alpha = rho * pair.step.dot(q)
            if not math.isfinite(alpha):
                raise FloatingPointError("nonfinite mixed L-BFGS backward coefficient")
            self._alphas[reverse_index] = alpha
            q.axpy(-alpha, pair.gradient_change)
        q.scale(self._scale)
        for index in range(pair_count):
            pair = self._pairs[index]
            alpha = self._alphas[pair_count - 1 - index]
            beta = pair.reciprocal_curvature * pair.gradient_change.dot(q)
            if not math.isfinite(beta):
                raise FloatingPointError("nonfinite mixed L-BFGS forward coefficient")
            q.axpy(alpha - beta, pair.step)
        q.project_mechanics()
        q.apply_damage_mask(free_damage_selector)
        action = gradient.dot(q)
        if not math.isfinite(action) or action <= 0.0:
            self.reset(objective_id=self._objective_id, anchor_id=self._anchor_id)
            q.copy_from(gradient)
            q.project_mechanics()
            q.apply_damage_mask(free_damage_selector)
            q.scale(self.initial_scale)
        out.copy_from(q)
        return bool(self._pairs)


class MixedProjectedLBFGS:
    """Projected energy L-BFGS with one bounded steepest-descent restart.

    Runs on one rank only: it takes no reduction provider, so on fields split
    between ranks its curvature pairs, line-search slopes and residual norms are
    rank-local and the result is wrong.
    """

    def __init__(
        self,
        problem: MixedProjectedEnergyProblem,
        settings: MixedLBFGSSettings | None = None,
    ) -> None:
        self.problem = problem
        self.settings = settings or MixedLBFGSSettings()
        self.history = MixedLBFGSHistory(
            problem.vector_factory,
            capacity=self.settings.history_size,
            history_backend=self.settings.history_backend,
            curvature_epsilon=self.settings.curvature_epsilon,
            initial_scale=self.settings.initial_inverse_scale,
            minimum_scale=self.settings.minimum_inverse_scale,
            maximum_scale=self.settings.maximum_inverse_scale,
        )
        self._device = self.history._device
        self._gradient = problem.vector_factory()
        self._residual = problem.vector_factory()
        self._projected = problem.vector_factory()
        self._inverse = problem.vector_factory()
        self._direction = problem.vector_factory()
        self._trial = problem.vector_factory()
        self._displacement = problem.vector_factory()
        self._new_gradient = problem.vector_factory()
        self._gradient_change = problem.vector_factory()

    def _projected_residual(
        self,
        out: EnergyBlockVector,
        state: EnergyBlockVector,
        gradient: EnergyBlockVector,
    ) -> tuple[float, EnergyBlockNorms]:
        projected = self._projected
        projected.copy_from(state)
        projected.axpy(-1.0, gradient)
        self.problem.project(projected, projected)
        if self._device:
            return self._device_residual(out, state, projected)
        out.copy_from(state)
        out.axpy(-1.0, projected)
        return out.rms_norm(), out.block_max_norms()

    def _device_residual(self, out, state, projected):
        norms = self._device.residual_and_norms(out, state, projected, True)
        return (float("nan") if norms.invalid else float(norms.rms)), EnergyBlockNorms(
            float(norms.mechanical), float(norms.damage)
        )

    def _line_search(
        self,
        state: EnergyBlockVector,
        evaluation: MixedObjectiveEvaluation,
        gradient: EnergyBlockVector,
        direction: EnergyBlockVector,
        evaluation_budget: int,
    ) -> tuple[
        str,
        EnergyBlockVector | None,
        MixedObjectiveEvaluation | None,
        EnergyBlockVector | None,
        int,
        int,
        int,
    ]:
        alpha = 1.0
        unresolved = False
        invalid = 0
        evaluations = 0
        gradient_evaluations = 0
        progress_tested = False
        terminal_failure_status: str | None = None
        limit = min(self.settings.max_line_search_evaluations, evaluation_budget)
        if limit <= 0:
            return "budget_exhausted", None, None, None, 0, 0, 0
        for _ in range(limit):
            trial = self._trial
            if self._device:
                finite = self._device.trial_and_finite(trial, state, alpha, direction)
            else:
                trial.copy_from(state)
                trial.axpy(alpha, direction)
                finite = trial.all_finite()
            if not finite:
                return (
                    "nonfinite",
                    None,
                    None,
                    None,
                    evaluations,
                    invalid + 1,
                    gradient_evaluations,
                )
            self.problem.project(trial, trial)
            if not self._device and not trial.all_finite():
                return (
                    "nonfinite",
                    None,
                    None,
                    None,
                    evaluations,
                    invalid + 1,
                    gradient_evaluations,
                )
            displacement = self._displacement
            if self._device:
                result = self._device.displacement_slope(displacement, trial, state, gradient)
                slope = float("nan") if result.invalid else float(result.value)
            else:
                displacement.copy_from(trial)
                displacement.axpy(-1.0, state)
                slope = gradient.dot(displacement)
            if not math.isfinite(slope):
                return (
                    "nonfinite",
                    None,
                    None,
                    None,
                    evaluations,
                    invalid + 1,
                    gradient_evaluations,
                )
            if slope >= 0.0:
                return (
                    "non_descent",
                    None,
                    None,
                    None,
                    evaluations,
                    invalid,
                    gradient_evaluations,
                )
            try:
                evaluations += 1
                trial_evaluation = self.problem.evaluate(trial)
            except TrialEvaluationFailure as error:
                invalid += 1
                terminal_failure_status = error.status
                alpha *= self.settings.backtrack
                continue
            gradient_evaluations += 1
            if not math.isfinite(trial_evaluation.objective):
                invalid += 1
                terminal_failure_status = "nonfinite"
                alpha *= self.settings.backtrack
                continue
            try:
                change = self.problem.energy_change(evaluation, trial_evaluation)
                resolution = self.problem.energy_resolution(
                    evaluation,
                    trial_evaluation,
                )
            except TrialEvaluationFailure as error:
                invalid += 1
                terminal_failure_status = error.status
                alpha *= self.settings.backtrack
                continue
            scale = max(
                1.0,
                abs(evaluation.objective),
                abs(trial_evaluation.objective),
            )
            if not math.isfinite(resolution) or resolution < 0.0:
                invalid += 1
                terminal_failure_status = "nonfinite"
                alpha *= self.settings.backtrack
                continue
            resolution += self.settings.energy_resolution_factor * scale
            if not math.isfinite(change):
                invalid += 1
                terminal_failure_status = "nonfinite"
            elif abs(change) <= resolution:
                progress_tested = True
                unresolved = True
            elif change <= self.settings.armijo_c1 * slope:
                return (
                    "accepted",
                    trial,
                    trial_evaluation,
                    displacement,
                    evaluations,
                    invalid,
                    gradient_evaluations,
                )
            else:
                progress_tested = True
            alpha *= self.settings.backtrack
        if not progress_tested and terminal_failure_status is not None:
            status = terminal_failure_status
        elif evaluations >= evaluation_budget:
            status = "budget_exhausted"
        elif unresolved:
            status = "energy_resolution_limit"
        else:
            status = "line_search_failed"
        return (
            status,
            None,
            None,
            None,
            evaluations,
            invalid,
            gradient_evaluations,
        )

    def _initial_failure_result(
        self,
        *,
        status: str,
        objective: float = math.nan,
        objective_evaluations: int,
        gradient_evaluations: int,
        invalid_trials: int,
    ) -> MixedLBFGSResult:
        """Return a classified failure when no certifiable evaluation exists."""
        return MixedLBFGSResult(
            status=status,
            iterations=0,
            objective=objective,
            projected_rms=math.inf,
            projected_max=EnergyBlockNorms(math.inf, math.inf),
            certificate_passed=False,
            certificate_status=status,
            certificate_diagnostics=None,
            work=MixedLBFGSWork(
                objective_evaluations=objective_evaluations,
                gradient_evaluations=gradient_evaluations,
                invalid_trial_evaluations=invalid_trials,
            ),
            history_size=self.history.size,
            inverse_scale=self.history.inverse_scale,
        )

    def solve(self, state: EnergyBlockVector) -> MixedLBFGSResult:
        """Minimize from ``state`` in place; never commit physical histories."""
        certificate_evaluations = self.problem.certificate_evaluation_cost()
        certificate_gradient_evaluations = self.problem.certificate_gradient_evaluation_cost()
        if (
            isinstance(certificate_evaluations, bool)
            or not isinstance(certificate_evaluations, int)
            or certificate_evaluations < 0
            or isinstance(certificate_gradient_evaluations, bool)
            or not isinstance(certificate_gradient_evaluations, int)
            or certificate_gradient_evaluations < 0
            or certificate_gradient_evaluations > certificate_evaluations
        ):
            raise ValueError(
                "certificate objective/gradient costs must be nonnegative integers "
                "with gradient cost no larger than objective cost"
            )
        optimization_evaluation_limit = (
            self.settings.max_objective_evaluations - certificate_evaluations
        )
        if optimization_evaluation_limit < 1:
            raise ValueError(
                "objective budget must leave room for the initial state and certificate"
            )
        self.history.prepare(
            objective_id=self.problem.objective_id,
            anchor_id=self.problem.anchor_id,
        )
        if not state.all_finite():
            return self._initial_failure_result(
                status="nonfinite",
                objective_evaluations=0,
                gradient_evaluations=0,
                invalid_trials=1,
            )
        self.problem.project(state, state)
        if not state.all_finite():
            return self._initial_failure_result(
                status="nonfinite",
                objective_evaluations=0,
                gradient_evaluations=0,
                invalid_trials=1,
            )
        try:
            evaluation = self.problem.evaluate(state)
        except TrialEvaluationFailure as error:
            return self._initial_failure_result(
                status=error.status,
                objective_evaluations=1,
                gradient_evaluations=0,
                invalid_trials=1,
            )
        if not math.isfinite(evaluation.objective):
            return self._initial_failure_result(
                status="nonfinite",
                objective=evaluation.objective,
                objective_evaluations=1,
                gradient_evaluations=1,
                invalid_trials=1,
            )
        gradient = self._gradient
        self.problem.copy_gradient(gradient, evaluation)
        if not gradient.all_finite():
            return self._initial_failure_result(
                status="nonfinite",
                objective=evaluation.objective,
                objective_evaluations=1,
                gradient_evaluations=1,
                invalid_trials=1,
            )
        objective_evaluations = 1
        gradient_evaluations = 1
        line_search_evaluations = 0
        invalid_trials = 0
        accepted_steps = 0
        restarts = 0
        pairs_accepted = 0
        pairs_skipped = 0
        status = "max_iterations"
        iterations = 0
        residual = self._residual
        projected_rms, projected_max = self._projected_residual(
            residual,
            state,
            gradient,
        )

        for iteration in range(self.settings.max_iterations + 1):
            iterations = iteration
            if (
                math.isfinite(projected_rms)
                and projected_rms <= self.settings.rms_tolerance
                and projected_max.mechanical_max <= self.settings.mechanical_tolerance
                and projected_max.damage_max <= self.settings.damage_tolerance
            ):
                status = "converged"
                break
            if iteration == self.settings.max_iterations:
                break
            if objective_evaluations >= optimization_evaluation_limit:
                status = "budget_exhausted"
                break

            if transfer_guard.iteration_started:
                transfer_guard.iteration_started()
            selector = self.problem.free_damage_selector(state, gradient)
            inverse = self._inverse
            used_history = self.history.apply_inverse(inverse, gradient, selector)
            direction = self._direction
            if self._device:
                self._device.copy_scaled(direction, inverse, -1.0)
            else:
                direction.copy_from(inverse)
                direction.scale(-1.0)
            direction.project_mechanics()
            direction.apply_damage_mask(selector)
            outcome = self._line_search(
                state,
                evaluation,
                gradient,
                direction,
                optimization_evaluation_limit - objective_evaluations,
            )
            (
                line_status,
                trial,
                trial_evaluation,
                step,
                used,
                invalid,
                gradient_work,
            ) = outcome
            line_search_evaluations += used
            invalid_trials += invalid
            objective_evaluations += used
            gradient_evaluations += gradient_work

            if (
                line_status not in {"accepted", "budget_exhausted"}
                and used_history
                and restarts == 0
            ):
                restarts = 1
                self.history.reset(
                    objective_id=self.problem.objective_id,
                    anchor_id=self.problem.anchor_id,
                )
                direction.copy_from(gradient)
                direction.project_mechanics()
                direction.apply_damage_mask(selector)
                direction.scale(-self.settings.initial_inverse_scale)
                outcome = self._line_search(
                    state,
                    evaluation,
                    gradient,
                    direction,
                    optimization_evaluation_limit - objective_evaluations,
                )
                (
                    line_status,
                    trial,
                    trial_evaluation,
                    step,
                    used,
                    invalid,
                    gradient_work,
                ) = outcome
                line_search_evaluations += used
                invalid_trials += invalid
                objective_evaluations += used
                gradient_evaluations += gradient_work

            if line_status != "accepted":
                status = line_status
                break
            assert trial is not None and trial_evaluation is not None and step is not None
            if self._device:
                norms = self._device.residual_and_norms(step, step, step, False)
                step_norms = EnergyBlockNorms(float(norms.mechanical), float(norms.damage))
            else:
                step_norms = step.block_max_norms()
            new_gradient = self._new_gradient
            self.problem.copy_gradient(new_gradient, trial_evaluation)
            gradient_change = self._gradient_change
            if self._device:
                finite = self._device.diff_and_finite(gradient_change, new_gradient, gradient)
            else:
                finite = new_gradient.all_finite()
            if not finite:
                status = "nonfinite"
                invalid_trials += 1
                break
            if not self._device:
                gradient_change.copy_from(new_gradient)
                gradient_change.axpy(-1.0, gradient)
            pair_stored = self.history.update(
                step,
                gradient_change,
                accepted=True,
                branch_continuous=(
                    trial_evaluation.branch_signature == evaluation.branch_signature
                ),
            )
            if pair_stored:
                pairs_accepted += 1
            else:
                pairs_skipped += 1
            evaluation = trial_evaluation
            accepted_steps += 1
            if self._device:
                self._device.commit_and_step(state, trial, gradient, new_gradient, self._projected)
                self.problem.project(self._projected, self._projected)
                projected_rms, projected_max = self._device_residual(
                    residual, state, self._projected
                )
            else:
                state.copy_from(trial)
                gradient.copy_from(new_gradient)
                projected_rms, projected_max = self._projected_residual(residual, state, gradient)
            if max(
                step_norms.mechanical_max, step_norms.damage_max
            ) <= self.settings.step_tolerance and not (
                projected_rms <= self.settings.rms_tolerance
                and projected_max.mechanical_max <= self.settings.mechanical_tolerance
                and projected_max.damage_max <= self.settings.damage_tolerance
            ):
                status = "stalled"
                break

        certificate = self.problem.certify(evaluation)
        # Actual certificate work must fit its reservation (see lesson L352).
        actual_objectives = certificate.objective_evaluations
        actual_gradients = certificate.gradient_evaluations
        if not (
            isinstance(actual_objectives, int)
            and not isinstance(actual_objectives, bool)
            and isinstance(actual_gradients, int)
            and not isinstance(actual_gradients, bool)
            and 0 <= actual_objectives <= certificate_evaluations
            and 0 <= actual_gradients <= min(actual_objectives, certificate_gradient_evaluations)
        ):
            raise ValueError("actual certificate work must fit its reserved budget")
        objective_evaluations += actual_objectives
        gradient_evaluations += actual_gradients
        work = MixedLBFGSWork(
            objective_evaluations=objective_evaluations,
            gradient_evaluations=gradient_evaluations,
            certificate_evaluations=actual_objectives,
            line_search_evaluations=line_search_evaluations,
            invalid_trial_evaluations=invalid_trials,
            accepted_steps=accepted_steps,
            projected_gradient_restarts=restarts,
            pairs_accepted=pairs_accepted,
            pairs_skipped=pairs_skipped,
        )
        return MixedLBFGSResult(
            status=status,
            iterations=iterations,
            objective=evaluation.objective,
            projected_rms=projected_rms,
            projected_max=projected_max,
            certificate_passed=bool(certificate.passed),
            certificate_status=certificate.status,
            certificate_diagnostics=certificate.diagnostics,
            work=work,
            history_size=self.history.size,
            inverse_scale=self.history.inverse_scale,
        )


__all__ = [
    "MixedLBFGSHistory",
    "MixedLBFGSResult",
    "MixedLBFGSSettings",
    "MixedLBFGSWork",
    "MixedObjectiveEvaluation",
    "MixedProjectedEnergyProblem",
    "MixedProjectedLBFGS",
    "TrialEvaluationFailure",
]
