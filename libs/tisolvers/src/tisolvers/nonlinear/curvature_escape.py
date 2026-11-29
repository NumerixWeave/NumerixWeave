"""Bounded restart-seed selection along confirmed negative-curvature modes.

Entry point: :func:`select_curvature_escape`. Every trial starts from the same
stationary state; nothing is certified or committed here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .lbfgs_mixed_box import TrialEvaluationFailure


@dataclass(frozen=True)
class CurvatureEscapeSettings:
    amplitudes: tuple[float, ...] = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5)
    maximum_radius: float = 0.1
    max_objective_evaluations: int = 24

    def __post_init__(self):
        if not self.amplitudes or any(not math.isfinite(a) or a <= 0 for a in self.amplitudes):
            raise ValueError("escape amplitudes must be finite and positive")
        if not math.isfinite(self.maximum_radius) or self.maximum_radius <= 0:
            raise ValueError("escape radius must be finite and positive")
        if (
            isinstance(self.max_objective_evaluations, bool)
            or not isinstance(self.max_objective_evaluations, int)
            or self.max_objective_evaluations <= 0
        ):
            raise ValueError("escape evaluation budget must be positive")


@dataclass(frozen=True)
class CurvatureEscapeResult:
    status: str
    seed: Any
    energy_change: float | None
    objective_evaluations: int
    selected_direction: int | None
    selected_sign: int | None
    selected_amplitude: float | None
    trials: tuple[dict, ...]


def select_curvature_escape(problem, state, evaluation, curvature, *, settings=None):
    """Lowest-energy feasible seed along reported escape directions, both signs, each amplitude.

    ``curvature`` must be a ``"stationary_unstable"`` same-state report; trials
    that fail or change branch are recorded and skipped.
    """
    settings = settings or CurvatureEscapeSettings()
    if curvature.status != "stationary_unstable" or not curvature.escape_directions:
        return CurvatureEscapeResult("stationary_unstable", None, None, 0, None, None, None, ())
    trial, direction, actual = (problem.vector_factory() for _ in range(3))
    best_seed, best_change = None, math.inf
    selected = (None, None, None)
    trials = []
    attempts = 0
    for index, source in enumerate(curvature.escape_directions):
        for sign in (1, -1):
            direction.copy_from(source)
            direction.scale(sign)
            norm = direction.rms_norm()
            if not math.isfinite(norm) or norm <= 0:
                continue
            maximum = min(problem.box_step_limit(state, direction), settings.maximum_radius / norm)
            for amplitude in settings.amplitudes:
                if attempts >= settings.max_objective_evaluations:
                    break
                if not math.isfinite(maximum) or maximum < amplitude:
                    continue
                trial.copy_from(state)
                trial.axpy(amplitude, direction)
                problem.project(trial, trial)
                actual.copy_from(trial)
                actual.axpy(-1, state)
                if actual.rms_norm() <= 0:
                    continue
                attempts += 1
                record = {"direction": index, "sign": sign, "amplitude": amplitude}
                try:
                    candidate = problem.evaluate(trial)
                    if candidate.branch_signature != evaluation.branch_signature:
                        record["status"] = "branch_change"
                    else:
                        change = problem.energy_change(evaluation, candidate)
                        resolution = problem.energy_resolution(evaluation, candidate)
                        if not math.isfinite(change) or not math.isfinite(resolution):
                            record["status"] = "nonfinite"
                        elif change < -resolution:
                            record.update(
                                status="decreased", energy_change=change, resolution=resolution
                            )
                            if change < best_change:
                                best_change = change
                                best_seed = problem.vector_factory()
                                best_seed.copy_from(trial)
                                selected = (index, sign, amplitude)
                        else:
                            record.update(
                                status="unresolved", energy_change=change, resolution=resolution
                            )
                except TrialEvaluationFailure as error:
                    record["status"] = error.status
                trials.append(record)
            if attempts >= settings.max_objective_evaluations:
                break
        if attempts >= settings.max_objective_evaluations:
            break
    return CurvatureEscapeResult(
        "seed_selected" if best_seed is not None else "stationary_unstable",
        best_seed,
        None if best_seed is None else best_change,
        attempts,
        *selected,
        tuple(trials),
    )
