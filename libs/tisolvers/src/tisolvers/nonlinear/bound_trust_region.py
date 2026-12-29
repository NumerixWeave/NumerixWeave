"""Feasible trust region for mixed mechanics/damage energy minimization.

Entry point: :class:`BoundTrustRegion`. Only scalar reductions cross the
vector interface; identity is the only qualified PCG preconditioner.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import asdict, dataclass
from typing import Any

from ..utils.collective import agree_solve_options
from .lbfgs_mixed_box import TrialEvaluationFailure


@dataclass(frozen=True)
class TrustRegionSettings:
    max_iterations: int = 100
    max_objective_evaluations: int = 1000
    max_rejections: int = 12
    max_cauchy_trials: int = 20
    max_pcg_hvps: int = 60
    initial_radius: float = 0.1
    minimum_radius: float = 1e-10
    maximum_radius: float = 1.0
    cauchy_decrease: float = 0.1
    pcg_relative_tolerance: float = 0.1
    pcg_absolute_tolerance: float = 1e-14
    mechanical_tolerance: float = 1e-10
    damage_tolerance: float = 5e-10
    rms_tolerance: float = 1e-10
    initial_cauchy_scale: float = 1.0

    def __post_init__(self):
        for name in (
            "max_iterations",
            "max_objective_evaluations",
            "max_rejections",
            "max_cauchy_trials",
            "max_pcg_hvps",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "initial_radius",
            "minimum_radius",
            "maximum_radius",
            "cauchy_decrease",
            "pcg_relative_tolerance",
            "pcg_absolute_tolerance",
            "mechanical_tolerance",
            "damage_tolerance",
            "rms_tolerance",
            "initial_cauchy_scale",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not self.minimum_radius <= self.initial_radius <= self.maximum_radius:
            raise ValueError("trust radii must be ordered")
        if not 0 < self.cauchy_decrease < 1 or not 0 < self.pcg_relative_tolerance < 1:
            raise ValueError("decrease and relative residual constants must lie in (0,1)")


@dataclass
class TrustRegionWork:
    objective_evaluations: int = 0
    gradient_evaluations: int = 0
    certificate_evaluations: int = 0
    cauchy_hvps: int = 0
    pcg_hvps: int = 0
    prediction_hvps: int = 0
    preconditioner_applications: int = 0
    curvature_hvps: int = 0
    curvature_trials: int = 0
    accepted_steps: int = 0
    rejected_trials: int = 0
    invalid_trials: int = 0
    hessian_generations: int = 0


@dataclass(frozen=True)
class TrustRegionResult:
    status: str
    iterations: int
    objective: float
    certificate_passed: bool
    certificate_status: str
    work: TrustRegionWork
    curvature: Any
    radius: float
    trial_log: tuple
    evaluation: Any = None
    certificate: Any = None

    @property
    def accepted(self):
        return self.status == "converged" and self.certificate_passed


@dataclass(frozen=True)
class IdentityPreconditioner:
    """Fixed, linear, self-adjoint positive inverse on the current free face."""

    def apply(self, out, residual, selector):
        out.copy_from(residual)
        out.project_mechanics()
        out.apply_damage_mask(selector)


@dataclass(frozen=True)
class ModelStep:
    status: str
    model_value: float
    cauchy_model_value: float
    norm: float


def _ball_limit(step, direction, radius):
    a = direction.dot(direction)
    b = step.dot(direction)
    c = step.dot(step) - radius * radius
    if not all(math.isfinite(v) for v in (a, b, c)) or a <= 0:
        raise FloatingPointError("nonfinite or zero trust direction")
    discriminant = max(0.0, b * b - a * c)
    # Rationalized positive root avoids cancellation for outward directions.
    root = math.sqrt(discriminant)
    return max(0.0, -c / (b + root) if b > 0 and b + root > 0 else (-b + root) / a)


class BoundTrustRegion:
    """Cauchy safeguard plus a free-face truncated PCG step per trial.

    Beyond ``MixedProjectedEnergyProblem`` the problem provides
    ``freeze_hessian``, ``apply_hessian(out, direction, generation)``,
    ``free_face``, ``box_step_limit`` and ``curvature_diagnostic`` (returning
    ``status``, ``hvps``, ``objective_evaluations``).

    Distributed use: the region takes its :class:`~tisolvers.utils.collective.CollectiveSpace`
    from the vectors of ``vector_factory`` (``collective``), so its products and norms are those
    of the whole problem. The state given to :meth:`solve` must have the same ``collective``.
    :meth:`solve` starts with an agreement on the settings. Every rank calls every operation of the
    problem in the same order. Of the problem's results

    * ``box_step_limit`` may be the limit of the entries this rank owns (infinity for none): the
      smallest one counts;
    * the objective, ``energy_change`` and ``energy_resolution`` are of the whole problem. One
      that is not finite on some rank is not finite on all; finite ones that differ raise
      ``CollectiveFailure`` on every rank, and so do a curvature report or a certificate that
      differ in status or work;
    * ``evaluate``, ``energy_change``, ``energy_resolution`` and the copy of a trial gradient may
      raise ``TrialEvaluationFailure`` or ``FloatingPointError`` on some ranks only, each after
      its own last collective. Every rank then fails as a serial solve does: a
      ``FloatingPointError`` on any rank ends the solve as ``"nonfinite"``. Otherwise the
      evaluation is invalid, with the status of the failure if all ranks agree on it, else
      ``"evaluation_failed"``.

    Any other operation must fail on all ranks or on none.
    """

    def __init__(self, problem, settings=None, *, preconditioner=None):
        self.problem = problem
        self.settings = settings or TrustRegionSettings()
        self.preconditioner = IdentityPreconditioner() if preconditioner is None else preconditioner
        # Fail closed: an arbitrary callable cannot certify fixed SPD action.
        if type(self.preconditioner) is not IdentityPreconditioner:
            raise TypeError("only the verified fixed identity preconditioner is qualified")
        names = (
            "gradient",
            "step",
            "hp",
            "point",
            "residual",
            "z",
            "direction",
            "hv",
            "candidate",
            "best",
            "best_hp",
            "scratch",
            "trial",
            "actual_step",
            "projected",
        )
        self.v = {name: problem.vector_factory() for name in names}
        self.work = TrustRegionWork()
        self.space = getattr(self.v["step"], "collective", None)
        self._distributed = self.space is not None and self.space.provider.world_size() > 1

    def _agree(self, error=None, **options) -> None:
        """Raise this rank's ``error``, or ``CollectiveFailure`` where ``options`` differ.

        Every rank raises when one does.
        """
        if self.space is not None:
            agree_solve_options(
                self.space, type(self).__name__, self.space._reduce_dtype, error, options
            )
        elif error is not None:
            raise error

    def _whole(self, **values) -> tuple[float, ...]:
        """Numbers the problem returned, as all ranks hold them (NaN if one has no finite one)."""
        if not self._distributed:
            return tuple(values.values())
        settled, _ = self.space.agree_values(
            tuple(values.values()), names=tuple(values), what=f"{type(self).__name__}.solve"
        )
        return settled

    def _together(self, operation, *args):
        """``operation(*args)``, whose recoverable failure on one rank is one on every rank.

        One operation per call: after a failure this rank goes to the reduction below, where the
        others arrive only after all collectives of theirs.
        """
        if not self._distributed:
            return operation(*args)
        result = error = None
        code = 0.0
        try:
            result = operation(*args)
        except (TrialEvaluationFailure, FloatingPointError) as exc:
            error = exc
            name = str(getattr(exc, "status", ""))
            code = float(zlib.crc32(name.encode("utf-8", "backslashreplace")))
        nonfinite = isinstance(error, FloatingPointError)
        failed, passed, any_nonfinite, largest, smallest = self.space.provider.max_floats(
            (float(error is not None), float(error is None), float(nonfinite), code, -code)
        )
        if any_nonfinite > 0.0:
            if nonfinite:
                raise error
            raise FloatingPointError("nonfinite value on a peer rank") from error
        if failed > 0.0:
            if passed == 0.0 and largest == -smallest:
                raise error
            raise TrialEvaluationFailure("evaluation_failed") from error
        return result

    def _hvp(self, out, direction, generation, kind):
        setattr(self.work, kind, getattr(self.work, kind) + 1)
        self.problem.apply_hessian(out, direction, generation)
        if not out.all_finite():
            raise FloatingPointError("nonfinite Hessian action")

    def _model(self, gradient, step, hp):
        result = gradient.dot(step) + 0.5 * step.dot(hp)
        if not math.isfinite(result):
            raise FloatingPointError("nonfinite quadratic model")
        return result

    def _boundary(self, state, step, direction, radius):
        point = self.v["point"]
        point.copy_from(state)
        point.axpy(1.0, step)
        box = self.problem.box_step_limit(point, direction)
        invalid = math.isnan(box) or box < 0
        if self._distributed:
            box, valid = self.space.provider.min_floats(
                (0.0 if invalid else box, float(not invalid))
            )
            invalid = valid == 0.0
        if invalid:
            raise ValueError("box intersection must be nonnegative")
        return min(box, _ball_limit(step, direction, radius))

    def model_step(self, state, gradient, generation, radius):
        """Return a persistent feasible step, overwritten at the next call."""
        v = self.v
        step, hp, candidate = v["step"], v["hp"], v["candidate"]
        projected = v["projected"]
        projected.copy_from(state)
        projected.axpy(-1.0, gradient)
        self.problem.project(projected, projected)
        projected.axpy(-1.0, state)
        if projected.rms_norm() == 0:
            step.zero()
            return step, ModelStep("projected_stationary", 0.0, 0.0, 0.0)
        scale = min(self.settings.initial_cauchy_scale, radius / max(gradient.rms_norm(), 1e-300))
        cauchy_model = math.inf
        for _ in range(self.settings.max_cauchy_trials):
            candidate.copy_from(state)
            candidate.axpy(-scale, gradient)
            self.problem.project(candidate, candidate)
            step.copy_from(candidate)
            step.axpy(-1.0, state)
            norm = step.rms_norm()
            slope = gradient.dot(step)
            if norm <= radius * (1 + 1e-14) and norm > 0 and slope < 0:
                self._hvp(hp, step, generation, "cauchy_hvps")
                model = self._model(gradient, step, hp)
                if -model >= self.settings.cauchy_decrease * (-slope) and model < 0:
                    cauchy_model = model
                    break
            scale *= 0.5
        if not math.isfinite(cauchy_model):
            step.zero()
            return step, ModelStep("cauchy_unresolved", math.inf, math.inf, 0.0)
        best, best_hp = v["best"], v["best_hp"]
        best.copy_from(step)
        best_hp.copy_from(hp)
        best_model = cauchy_model
        # candidate is exactly y+p_C, including active-coordinate Cauchy motion.
        selector = self.problem.free_face(candidate)
        residual = v["residual"]
        residual.copy_from(gradient)
        residual.axpy(1.0, hp)
        residual.project_mechanics()
        residual.apply_damage_mask(selector)
        residual_target = max(
            self.settings.pcg_absolute_tolerance,
            self.settings.pcg_relative_tolerance * residual.rms_norm(),
        )
        direction, z, hv = v["direction"], v["z"], v["hv"]
        status = "pcg_residual"
        if residual.rms_norm() > residual_target:
            self.preconditioner.apply(z, residual, selector)
            self.work.preconditioner_applications += 1
            rz = residual.dot(z)
            if not math.isfinite(rz) or rz <= 0:
                raise ValueError("preconditioner must be positive on the free face")
            direction.copy_from(z)
            direction.scale(-1)
            status = "pcg_budget"
            for _ in range(self.settings.max_pcg_hvps):
                self._hvp(hv, direction, generation, "pcg_hvps")
                curvature = direction.dot(hv)
                positive_limit = self._boundary(state, step, direction, radius)
                if curvature <= 0:
                    # Both line endpoints use the FULL accumulated step.
                    direction.scale(-1)
                    negative_limit = self._boundary(state, step, direction, radius)
                    direction.scale(-1)
                    choices = (positive_limit, -negative_limit)
                    status = "negative_curvature"
                else:
                    alpha = rz / curvature
                    choices = (min(alpha, positive_limit),)
                    status = "boundary" if alpha >= positive_limit else "pcg_budget"
                chosen = None
                chosen_model = math.inf
                for alpha in choices:
                    candidate.copy_from(step)
                    candidate.axpy(alpha, direction)
                    v["scratch"].copy_from(hp)
                    v["scratch"].axpy(alpha, hv)
                    model = self._model(gradient, candidate, v["scratch"])
                    if model < chosen_model:
                        chosen, chosen_model = alpha, model
                    if model < best_model:
                        best_model = model
                        best.copy_from(candidate)
                        best_hp.copy_from(v["scratch"])
                if curvature <= 0 or status == "boundary":
                    break
                step.axpy(chosen, direction)
                hp.axpy(chosen, hv)
                residual.axpy(chosen, hv)
                residual.project_mechanics()
                residual.apply_damage_mask(selector)
                if residual.rms_norm() <= residual_target:
                    status = "pcg_residual"
                    break
                self.preconditioner.apply(z, residual, selector)
                self.work.preconditioner_applications += 1
                new_rz = residual.dot(z)
                if not math.isfinite(new_rz) or new_rz <= 0:
                    raise ValueError("preconditioner must remain fixed and positive")
                direction.scale(new_rz / rz)
                direction.axpy(-1, z)
                rz = new_rz
        step.copy_from(best)
        hp.copy_from(best_hp)
        return step, ModelStep(status, best_model, cauchy_model, step.rms_norm())

    def solve(self, state):
        self.work = TrustRegionWork()
        settings, problem, v = self.settings, self.problem, self.v
        reserve = problem.certificate_evaluation_cost()
        misfit = None
        if getattr(state, "collective", None) is not self.space:
            misfit = ValueError("the state and the problem's vectors must share one collective=")
        self._agree(misfit, reserve=reserve, **asdict(settings))
        limit = settings.max_objective_evaluations - reserve
        if limit < 1:
            raise ValueError("budget must reserve initial evaluation and certificate")
        radius, log, curvature = settings.initial_radius, [], None
        self.problem.project(state, state)
        evaluation, certificate = None, None
        objective = math.nan
        status = "max_iterations"
        iterations = 0
        try:
            self.work.objective_evaluations += 1
            evaluation = self._together(problem.evaluate, state)
            (objective,) = self._whole(objective=evaluation.objective)
            self.work.gradient_evaluations += 1
            for iteration in range(settings.max_iterations + 1):
                iterations = iteration
                gradient = v["gradient"]
                problem.copy_gradient(gradient, evaluation)
                if not gradient.all_finite() or not math.isfinite(objective):
                    status = "nonfinite"
                    break
                projected = v["projected"]
                projected.copy_from(state)
                projected.axpy(-1, gradient)
                problem.project(projected, projected)
                projected.axpy(-1, state)
                norms = projected.block_max_norms()
                generation = problem.freeze_hessian(evaluation)
                self.work.hessian_generations += 1
                if (
                    projected.rms_norm() <= settings.rms_tolerance
                    and norms.mechanical_max <= settings.mechanical_tolerance
                    and norms.damage_max <= settings.damage_tolerance
                ):
                    curvature = problem.curvature_diagnostic(
                        state,
                        evaluation,
                        generation,
                        max(0, limit - self.work.objective_evaluations),
                    )
                    self._agree(
                        curvature_status=curvature.status,
                        curvature_hvps=curvature.hvps,
                        curvature_evaluations=curvature.objective_evaluations,
                    )
                    if (
                        not 0
                        <= curvature.objective_evaluations
                        <= max(0, limit - self.work.objective_evaluations)
                    ):
                        raise ValueError("curvature work exceeds its reserved budget")
                    self.work.curvature_hvps += curvature.hvps
                    self.work.curvature_trials += curvature.objective_evaluations
                    self.work.objective_evaluations += curvature.objective_evaluations
                    self.work.gradient_evaluations += curvature.objective_evaluations
                    status = (
                        "converged"
                        if curvature.status == "no_negative_curvature_detected"
                        else curvature.status
                    )
                    break
                if iteration == settings.max_iterations:
                    break
                accepted = False
                for _rejection in range(settings.max_rejections):
                    if self.work.objective_evaluations >= limit:
                        status = "budget_exhausted"
                        break
                    step, model = self.model_step(state, gradient, generation, radius)
                    if model.status in ("projected_stationary", "cauchy_unresolved"):
                        status = model.status
                        break
                    trial = v["trial"]
                    trial.copy_from(state)
                    trial.axpy(1, step)
                    problem.project(trial, trial)
                    actual = v["actual_step"]
                    actual.copy_from(trial)
                    actual.axpy(-1, state)
                    self._hvp(v["scratch"], actual, generation, "prediction_hvps")
                    pred = -self._model(gradient, actual, v["scratch"])
                    (resolution,) = self._whole(
                        energy_resolution=self._together(
                            problem.energy_resolution, evaluation, evaluation
                        )
                    )
                    # A resolution that is not finite resolves no decrease.
                    if not math.isfinite(pred) or not pred > resolution:
                        status = "energy_resolution_limit"
                        break
                    trial_evaluation = None
                    self.work.objective_evaluations += 1
                    try:
                        trial_evaluation = self._together(problem.evaluate, trial)
                        self.work.gradient_evaluations += 1
                        pair = (evaluation, trial_evaluation)
                        change = self._together(problem.energy_change, *pair)
                        resolution = self._together(problem.energy_resolution, *pair)
                        self._together(problem.copy_gradient, v["candidate"], trial_evaluation)
                        change, resolution, trial_objective = self._whole(
                            energy_change=change,
                            energy_resolution=resolution,
                            objective=trial_evaluation.objective,
                        )
                        ared = -change
                        rho = ared / pred
                        valid = v["candidate"].all_finite() and all(
                            math.isfinite(x) for x in (ared, rho, trial_objective)
                        )
                    except TrialEvaluationFailure:
                        valid, ared, rho = False, math.nan, -math.inf
                    accept = valid and ared > resolution and rho >= 0.1
                    old_radius = radius
                    if not valid or rho < 0.25:
                        radius = max(settings.minimum_radius, 0.25 * radius)
                    elif rho > 0.75 and actual.rms_norm() >= 0.9 * radius:
                        radius = min(settings.maximum_radius, 2 * radius)
                    log.append(
                        {
                            "pred": pred,
                            "ared": ared,
                            "rho": rho,
                            "radius": old_radius,
                            "next_radius": radius,
                            "accepted": accept,
                            "valid": valid,
                            "model_status": model.status,
                        }
                    )
                    if accept:
                        state.copy_from(trial)
                        evaluation, objective = trial_evaluation, trial_objective
                        self.work.accepted_steps += 1
                        accepted = True
                        break
                    self.work.rejected_trials += 1
                    self.work.invalid_trials += int(not valid)
                    status = "rejection_budget"
                    if old_radius == settings.minimum_radius:
                        status = "trust_region_stalled"
                        break
                if not accepted:
                    break
        except TrialEvaluationFailure as error:
            status = error.status
            self.work.invalid_trials += 1
        except FloatingPointError:
            status = "nonfinite"
        if evaluation is not None:
            certificate = problem.certify(evaluation)
            self._agree(
                certificate_passed=certificate.passed,
                certificate_status=certificate.status,
                certificate_evaluations=certificate.objective_evaluations,
                certificate_gradients=certificate.gradient_evaluations,
            )
            if not 0 <= certificate.objective_evaluations <= reserve:
                raise ValueError("certificate work exceeds reserved budget")
            self.work.certificate_evaluations += certificate.objective_evaluations
            self.work.objective_evaluations += certificate.objective_evaluations
            self.work.gradient_evaluations += certificate.gradient_evaluations
        return TrustRegionResult(
            status,
            iterations,
            objective,
            certificate is not None and certificate.passed,
            status if certificate is None else certificate.status,
            self.work,
            curvature,
            radius,
            tuple(log),
            evaluation,
            certificate,
        )
