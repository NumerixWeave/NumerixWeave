"""Bounded constrained-curvature diagnostics with optional escape modes.

Entry points: :func:`dense_critical_cone` (small CPU reference),
:func:`bounded_feasible_probes` (device). Strong active bounds remove
directions, weak ones keep one-sided directions; a negative Rayleigh quotient
is confirmed by a feasible energy decrease. Nothing proves global stability.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..utils.energy_storage import require_disjoint_energy_storage
from .lbfgs_mixed_box import TrialEvaluationFailure


@dataclass(frozen=True)
class CurvatureReport:
    status: str
    hvps: int
    objective_evaluations: int
    minimum_rayleigh: float | None
    feasible_energy_change: float | None
    method: str
    directions_checked: int
    limitation: str
    mode_coordinates: tuple[tuple[float, ...], ...] = ()
    near_degenerate_rayleigh: tuple[float, ...] = ()
    escape_directions: tuple[Any, ...] = field(default=(), repr=False, compare=False)


@dataclass
class FeasibleProbeWorkspace:
    """Five probe vectors allocated once; reports borrow escape directions until reuse."""

    direction: Any
    action: Any
    gradient: Any
    trial: Any
    signed: Any

    @classmethod
    def allocate(cls, vector_factory):
        return cls(*(vector_factory() for _ in range(5)))


def _confirm(
    problem,
    state,
    evaluation,
    direction,
    budget,
    work,
    rayleigh,
    method,
    checked,
    limitation,
    *,
    mode_coordinates=(),
    near_degenerate_rayleigh=(),
    escape_directions=(),
    trial_workspace=None,
):
    if trial_workspace is None:
        trial, signed = problem.vector_factory(), problem.vector_factory()
    else:
        trial, signed = trial_workspace
    used = 0
    for sign in (1, -1):
        signed.copy_from(direction)
        signed.scale(sign)
        maximum = problem.box_step_limit(state, signed)
        for size in (1e-4, 1e-5, 1e-6):
            if used >= budget:
                break
            step = min(size, maximum)
            if step <= 0:
                continue
            trial.copy_from(state)
            trial.axpy(step, signed)
            problem.project(trial, trial)
            used += 1
            try:
                candidate = problem.evaluate(trial)
                if candidate.branch_signature != evaluation.branch_signature:
                    continue
                change = problem.energy_change(evaluation, candidate)
                resolution = problem.energy_resolution(evaluation, candidate)
            except TrialEvaluationFailure:
                continue
            if math.isfinite(change) and change < -resolution:
                return CurvatureReport(
                    "stationary_unstable",
                    work,
                    used,
                    rayleigh,
                    change,
                    method,
                    checked,
                    limitation,
                    mode_coordinates,
                    near_degenerate_rayleigh,
                    escape_directions,
                )
    return CurvatureReport(
        "curvature_inconclusive",
        work,
        used,
        rayleigh,
        None,
        method,
        checked,
        limitation,
        mode_coordinates,
        near_degenerate_rayleigh,
        escape_directions,
    )


def dense_critical_cone(
    problem,
    state,
    evaluation,
    generation,
    *,
    coordinate_map,
    budget,
    max_dimension=200,
    multiplier_tolerance=1e-9,
    curvature_tolerance=1e-10,
):
    """Dense critical-cone curvature on metric-orthonormal ``coordinate_map`` axes (CPU reference).

    With <= 10 weak bounds every principal face is enumerated; degenerate
    eigenspace combinations are not exhaustively sampled.
    """
    dimension = coordinate_map.dimension
    limitation = "bounded critical-cone face/eigenvector probes; degenerate eigenspace combinations are not exhaustively certified"
    if dimension > max_dimension:
        return CurvatureReport(
            "curvature_inconclusive", 0, 0, None, None, "dense-size-limit", 0, limitation
        )
    vector, action, gradient = (problem.vector_factory() for _ in range(3))
    problem.copy_gradient(gradient, evaluation)
    g = coordinate_map.restrict(gradient)
    H = np.empty((dimension, dimension))
    for index in range(dimension):
        axis = np.zeros(dimension)
        axis[index] = 1
        coordinate_map.lift(axis, vector)
        problem.apply_hessian(action, vector, generation)
        H[:, index] = coordinate_map.restrict(action)
    if not np.isfinite(H).all():
        return CurvatureReport(
            "curvature_inconclusive", dimension, 0, None, None, "nonfinite-hessian", 0, limitation
        )
    scale = max(1.0, float(np.max(np.abs(H))))
    if np.max(np.abs(H - H.T)) > 1e-9 * scale:
        return CurvatureReport(
            "curvature_inconclusive",
            dimension,
            0,
            None,
            None,
            "nonsymmetric-hessian",
            0,
            limitation,
        )
    # No symmetrization: a nonsymmetric Hessian fails above.
    lo, hi = coordinate_map.direction_bounds(state)
    fixed = (lo == 0) & (hi == 0)
    lower = (lo == 0) & ~fixed
    upper = (hi == 0) & ~fixed
    strong = fixed | (lower & (g > multiplier_tolerance)) | (upper & (g < -multiplier_tolerance))
    weak = np.flatnonzero((lower | upper) & ~strong)
    free = np.flatnonzero(~(lower | upper | strong))
    candidates = []
    sets = (
        itertools.product((False, True), repeat=len(weak))
        if len(weak) <= 10
        else [tuple(True for _ in weak)]
    )
    for subset in sets:
        indices = np.concatenate((free, weak[np.asarray(subset, dtype=bool)]))
        if not len(indices):
            continue
        _, eigenvectors = np.linalg.eigh(H[np.ix_(indices, indices)])
        for eigenvector in eigenvectors.T:
            raw = np.zeros(dimension)
            raw[indices] = eigenvector
            for sign in (-1, 1):
                candidate = sign * raw
                candidate[strong] = 0
                candidate[lower] = np.maximum(candidate[lower], 0)
                candidate[upper] = np.minimum(candidate[upper], 0)
                candidates.append(candidate)
    for index in weak:
        candidate = np.zeros(dimension)
        candidate[index] = 1 if lower[index] else -1
        candidates.append(candidate)
    minimum, best, checked = math.inf, None, 0
    admissible = []
    for candidate in candidates:
        norm = np.linalg.norm(candidate)
        if norm <= 1e-14:
            continue
        candidate = candidate / norm
        # Strong-bound deletion and sign clipping must still give a critical direction.
        if abs(g @ candidate) > multiplier_tolerance * max(1.0, np.linalg.norm(g)):
            continue
        rayleigh = float(candidate @ H @ candidate)
        admissible.append((rayleigh, candidate.copy()))
        checked += 1
        if rayleigh < minimum:
            minimum, best = rayleigh, candidate.copy()
    if minimum < -curvature_tolerance * scale:
        # Keep a deterministic independent basis of the lowest negative subspace (<= 4 modes).
        modes = []
        for value, candidate in sorted(admissible, key=lambda item: item[0]):
            if value > minimum + 1e-8 * scale or len(modes) >= 4:
                break
            first = np.flatnonzero(np.abs(candidate) > 1e-12)
            if len(first) and candidate[first[0]] < 0:
                candidate = -candidate
            if any(abs(float(candidate @ prior)) > 1 - 1e-8 for _, prior in modes):
                continue
            modes.append((value, candidate))
        directions = []
        for _, candidate in modes:
            mode = problem.vector_factory()
            coordinate_map.lift(candidate, mode)
            directions.append(mode)
        coordinate_map.lift(best, vector)
        return _confirm(
            problem,
            state,
            evaluation,
            vector,
            budget,
            dimension,
            minimum,
            "dense-critical-cone",
            checked,
            limitation,
            mode_coordinates=tuple(tuple(float(x) for x in candidate) for _, candidate in modes),
            near_degenerate_rayleigh=tuple(float(value) for value, _ in modes),
            escape_directions=tuple(directions),
        )
    return CurvatureReport(
        "no_negative_curvature_detected",
        dimension,
        0,
        None if not math.isfinite(minimum) else minimum,
        None,
        "dense-critical-cone",
        checked,
        limitation,
    )


def bounded_feasible_probes(
    problem,
    state,
    evaluation,
    generation,
    *,
    directions,
    budget,
    max_hvps=36,
    curvature_tolerance=1e-10,
    workspace=None,
):
    """Rayleigh quotients along supplied critical directions, on device (scalar syncs only).

    ``directions`` must be projected free-space or weak-bound one-sided vectors
    and exclude null directions.
    """
    if workspace is None:
        direction, action = problem.vector_factory(), problem.vector_factory()
        gradient = problem.vector_factory()
    else:
        vectors = (
            workspace.direction,
            workspace.action,
            workspace.gradient,
            workspace.trial,
            workspace.signed,
        )
        if len({id(v) for v in vectors}) != 5 or any(v is state for v in vectors):
            raise ValueError("probe workspace must contain five distinct non-state vectors")
        for vector in vectors:
            state.require_compatible(vector)
        require_disjoint_energy_storage((state, *vectors))
        direction, action, gradient = vectors[:3]
    problem.copy_gradient(gradient, evaluation)
    minimum, checked = math.inf, 0
    limitation = (
        "deterministic supplied critical directions only; unsampled curvature remains unqualified"
    )
    for source in itertools.islice(directions, max_hvps):
        direction.copy_from(source)
        direction.project_mechanics()
        norm = direction.rms_norm()
        if not math.isfinite(norm) or norm <= 1e-14:
            continue
        direction.scale(1 / norm)
        if abs(gradient.dot(direction)) > 1e-9 or problem.box_step_limit(state, direction) <= 0:
            continue
        problem.apply_hessian(action, direction, generation)
        checked += 1
        rayleigh = direction.dot(action)
        if not math.isfinite(rayleigh):
            return CurvatureReport(
                "curvature_inconclusive",
                checked,
                0,
                None,
                None,
                "deterministic-probes",
                checked,
                limitation,
            )
        minimum = min(minimum, rayleigh)
        if rayleigh < -curvature_tolerance:
            return _confirm(
                problem,
                state,
                evaluation,
                direction,
                budget,
                checked,
                rayleigh,
                "deterministic-probes",
                checked,
                limitation,
                escape_directions=(direction,),
                near_degenerate_rayleigh=(float(rayleigh),),
                trial_workspace=None if workspace is None else (workspace.trial, workspace.signed),
            )
    return CurvatureReport(
        "no_negative_curvature_detected" if checked else "curvature_inconclusive",
        checked,
        0,
        None if not checked else minimum,
        None,
        "deterministic-probes",
        checked,
        limitation,
    )
