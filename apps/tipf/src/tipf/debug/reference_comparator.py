"""Reference comparators: :func:`compare_to_reference` (field errors against a snapshot, an
analytic ``f(X, t)`` or a ``f(manager)`` callable) and :func:`compare_dihedral_angle`
(triple-junction angles of a 2-D handoff archive against Young's equation).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_EXPECTED_SCHEMA_VERSION: int = 1


@dataclass(frozen=True)
class FieldStats:
    """Error statistics for one field.

    ``max_rel_error`` divides by ``max|reference|`` floored at 1e-300; ``passed`` is
    ``max_abs_error <= atol + rtol·max|reference|``.
    """

    field_name: str
    max_abs_error: float
    max_rel_error: float
    worst_voxel: tuple[int, ...]
    passed: bool


@dataclass(frozen=True)
class ComparisonReport:
    """Per-field :class:`FieldStats`; ``aggregate_verdict`` needs every compared field to pass."""

    fields: Mapping[str, FieldStats]
    aggregate_verdict: bool
    rtol: float
    atol: float


@dataclass(frozen=True)
class JunctionStats:
    """Measured vs Young's-equation angles [deg] at one triple junction, ordered like ``phases``."""

    location: tuple[int, ...]
    phases: tuple[int, int, int]
    measured_degrees: tuple[float, float, float]
    expected_degrees: tuple[float, float, float]
    deviation_degrees: tuple[float, float, float]
    passed: bool


@dataclass(frozen=True)
class AngleReport:
    """Per-junction stats; ``aggregate_verdict`` needs at least one junction and all passing."""

    junctions: Sequence[JunctionStats]
    aggregate_verdict: bool
    atol_degrees: float
    gammas: tuple[float, float, float]


# Relative-error floor: keeps zero references finite, far below any rtol.
_REL_ERROR_FLOOR: float = 1e-300


def _extract_field(state: Any, name: str) -> np.ndarray | None:
    """Return field ``name`` from a mapping or attribute as an array; ``None`` if missing."""
    val = state.get(name, None) if isinstance(state, Mapping) else getattr(state, name, None)
    if val is None:
        return None
    return np.asarray(val)


def _compute_field_stats(
    name: str,
    actual: np.ndarray,
    reference: np.ndarray,
    rtol: float,
    atol: float,
) -> FieldStats:
    """Compute :class:`FieldStats` for one actual/reference pair of equal shape."""
    if actual.shape != reference.shape:
        raise ValueError(
            f"Shape mismatch for field '{name}': "
            f"actual {actual.shape} vs reference {reference.shape}"
        )

    diff = np.abs(actual - reference)
    if diff.size == 0:
        return FieldStats(
            field_name=name,
            max_abs_error=0.0,
            max_rel_error=0.0,
            worst_voxel=(),
            passed=True,
        )

    flat_idx = int(np.argmax(diff))
    worst_voxel = tuple(int(i) for i in np.unravel_index(flat_idx, diff.shape))
    max_abs_error = float(diff.flat[flat_idx])

    ref_scale = float(np.max(np.abs(reference)))
    denom = max(ref_scale, _REL_ERROR_FLOOR)
    max_rel_error = max_abs_error / denom

    passed = max_abs_error <= atol + rtol * ref_scale

    return FieldStats(
        field_name=name,
        max_abs_error=max_abs_error,
        max_rel_error=max_rel_error,
        worst_voxel=worst_voxel,
        passed=passed,
    )


def _resolve_reference_field(
    reference: Any,
    name: str,
    *,
    coords: np.ndarray | None,
    t: float,
    manager: Any | None,
) -> np.ndarray:
    """Resolve the reference for ``name``: snapshot field, ``reference(coords, t)`` or
    ``reference(manager)``, whichever of ``coords``/``manager`` is given.
    """
    if callable(reference):
        if coords is not None:
            result = reference(coords, t)
        elif manager is not None:
            result = reference(manager)
        else:
            raise ValueError(
                "compare_to_reference: callable reference requires either "
                "'coords' (analytic form: reference(X, t)) or 'manager' "
                "(legacy form: reference(manager)) to be supplied."
            )
        return np.asarray(result)

    ref_field = _extract_field(reference, name)
    if ref_field is None:
        raise KeyError(
            f"compare_to_reference: reference snapshot lacks field '{name}'. "
            f"Either provide it on the reference, or restrict 'fields=' to "
            f"the subset present on both sides."
        )
    return ref_field


def compare_to_reference(
    actual: Any,
    reference: Any,
    *,
    fields: tuple[str, ...] = ("phis", "c"),
    rtol: float = 1e-6,
    atol: float = 1e-12,
    coords: np.ndarray | None = None,
    t: float = 0.0,
    manager: Any | None = None,
) -> ComparisonReport:
    """Compare the requested ``fields`` of ``actual`` against ``reference``.

    A callable reference's single result is compared to every field, so pass one field name.
    Fields absent from ``actual`` are skipped.

    Raises:
        ValueError: callable reference without ``coords``/``manager``, or a shape mismatch.
        KeyError: a field missing from a snapshot reference.
    """
    per_field: dict[str, FieldStats] = {}

    for name in fields:
        actual_field = _extract_field(actual, name)
        if actual_field is None:
            continue

        ref_field = _resolve_reference_field(
            reference,
            name,
            coords=coords,
            t=t,
            manager=manager,
        )

        stats = _compute_field_stats(name, actual_field, ref_field, rtol, atol)
        per_field[name] = stats

    aggregate_verdict = bool(per_field) and all(s.passed for s in per_field.values())

    return ComparisonReport(
        fields=per_field,
        aggregate_verdict=aggregate_verdict,
        rtol=rtol,
        atol=atol,
    )


def _youngs_equation_angles(
    gamma_12: float, gamma_13: float, gamma_23: float
) -> tuple[float, float, float]:
    """Young's-equation angles [deg] for phases 1, 2, 3, clamped to ``[0, 180]``.

    ``cos θ_α = (γ_β + γ_γ - γ_α) / (2 sqrt(γ_β γ_γ))`` with ``γ_α`` the energy of the
    interface opposite phase α.
    """
    if gamma_12 <= 0 or gamma_13 <= 0 or gamma_23 <= 0:
        raise ValueError(
            "compare_dihedral_angle: all gammas must be strictly positive; "
            f"got gamma_12={gamma_12}, gamma_13={gamma_13}, gamma_23={gamma_23}"
        )

    cos_1 = (gamma_12 + gamma_13 - gamma_23) / (2.0 * math.sqrt(gamma_12 * gamma_13))
    cos_2 = (gamma_12 + gamma_23 - gamma_13) / (2.0 * math.sqrt(gamma_12 * gamma_23))
    cos_3 = (gamma_13 + gamma_23 - gamma_12) / (2.0 * math.sqrt(gamma_13 * gamma_23))

    theta_1 = math.degrees(math.acos(max(-1.0, min(1.0, cos_1))))
    theta_2 = math.degrees(math.acos(max(-1.0, min(1.0, cos_2))))
    theta_3 = math.degrees(math.acos(max(-1.0, min(1.0, cos_3))))
    return (theta_1, theta_2, theta_3)


def _find_triple_junction_2d(
    phis: np.ndarray,
    phase_triplet: tuple[int, int, int],
    *,
    threshold: float = 0.1,
) -> tuple[int, int] | None:
    """Centroid of the voxels where all three phases exceed ``threshold``; ``None`` if none."""
    a, b, c = phase_triplet
    mask = (phis[..., a] >= threshold) & (phis[..., b] >= threshold) & (phis[..., c] >= threshold)
    if not np.any(mask):
        return None
    i0_idx, i1_idx = np.nonzero(mask)
    # (index along axis 0, index along axis 1)
    ci0 = int(np.round(i0_idx.mean()))
    ci1 = int(np.round(i1_idx.mean()))
    return (ci0, ci1)


def _interface_tangent_2d(
    phis: np.ndarray,
    phase_a: int,
    phase_b: int,
    centre: tuple[int, int],
    *,
    radius: int,
) -> np.ndarray:
    """Unit tangent of the ``a/b`` interface near ``centre`` (sign arbitrary).

    Smallest eigenvector of ``Σ w ∇d ∇dᵀ`` with ``d = φ_a - φ_b`` and weight ``w = φ_a φ_b``.
    """
    n0, n1 = phis.shape[:2]
    i0, i1 = centre
    lo0 = max(0, i0 - radius)
    hi0 = min(n0, i0 + radius + 1)
    lo1 = max(0, i1 - radius)
    hi1 = min(n1, i1 + radius + 1)

    patch_a = phis[lo0:hi0, lo1:hi1, phase_a]
    patch_b = phis[lo0:hi0, lo1:hi1, phase_b]
    diff = patch_a - patch_b
    g0, g1 = np.gradient(diff)

    weight = (patch_a * patch_b).astype(np.float64)

    w = weight.ravel()
    g0f = g0.ravel().astype(np.float64)
    g1f = g1.ravel().astype(np.float64)
    if float(w.sum()) <= 0.0:
        return np.array([1.0, 0.0], dtype=np.float64)

    m00 = float((w * g0f * g0f).sum())
    m01 = float((w * g0f * g1f).sum())
    m11 = float((w * g1f * g1f).sum())
    M = np.array([[m00, m01], [m01, m11]], dtype=np.float64)
    trace = m00 + m11
    if trace < 1e-30:
        return np.array([1.0, 0.0], dtype=np.float64)

    _eigvals, eigvecs = np.linalg.eigh(M)
    tangent = eigvecs[:, 0]
    norm = float(np.linalg.norm(tangent))
    if norm < 1e-30:
        return np.array([1.0, 0.0], dtype=np.float64)
    return tangent / norm


def _angle_between_lines(t1: np.ndarray, t2: np.ndarray) -> float:
    """Acute angle [deg] in ``[0, 90]`` between two undirected 2-D lines.

    Matches the Young's-equation convention: equal energies give 60°, not the 120° wedge.
    """
    n1 = float(np.linalg.norm(t1))
    n2 = float(np.linalg.norm(t2))
    if n1 < 1e-30 or n2 < 1e-30:
        return float("nan")
    cos_theta = float(np.dot(t1, t2)) / (n1 * n2)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    angle = math.degrees(math.acos(cos_theta))
    if angle > 90.0:
        angle = 180.0 - angle
    return angle


def _measure_junction_angles_2d(
    phis: np.ndarray,
    phase_triplet: tuple[int, int, int],
    centre: tuple[int, int],
    *,
    radius: int,
) -> tuple[float, float, float]:
    """Measured angles for ``(a, b, c)``; phase a's angle is between its a/b and a/c interfaces."""
    a, b, c = phase_triplet
    t_ab = _interface_tangent_2d(phis, a, b, centre, radius=radius)
    t_ac = _interface_tangent_2d(phis, a, c, centre, radius=radius)
    t_bc = _interface_tangent_2d(phis, b, c, centre, radius=radius)

    theta_a = _angle_between_lines(t_ab, t_ac)
    theta_b = _angle_between_lines(t_ab, t_bc)
    theta_c = _angle_between_lines(t_ac, t_bc)
    return (theta_a, theta_b, theta_c)


def compare_dihedral_angle(
    handoff_path: str | Path,
    gamma_12: float,
    gamma_13: float,
    gamma_23: float,
    *,
    atol_degrees: float = 2.0,
    threshold: float = 0.1,
    fit_radius: int = 4,
) -> AngleReport:
    """Check the triple-junction angles of a 2-D 3-phase continuous handoff archive.

    The junction is that of phases 0, 1, 2; each angle passes within ``atol_degrees``.

    Raises:
        FileNotFoundError: no such archive.
        ValueError: bad ``schema_version``, missing ``phis`` or fewer than 3 phases.
        NotImplementedError: 3-D ``phis``.
    """
    path = Path(handoff_path)
    if not path.exists():
        raise FileNotFoundError(f"compare_dihedral_angle: file not found: {path}")

    with np.load(path, allow_pickle=False) as arc:
        if "schema_version" not in arc:
            raise ValueError(f"compare_dihedral_angle: 'schema_version' missing in {path}")
        version = int(np.asarray(arc["schema_version"]).flat[0])
        if version != _EXPECTED_SCHEMA_VERSION:
            raise ValueError(
                f"compare_dihedral_angle: unsupported schema_version={version} "
                f"in {path}; expected {_EXPECTED_SCHEMA_VERSION}."
            )
        if "phis" not in arc:
            raise ValueError(f"compare_dihedral_angle: 'phis' missing in {path}")
        phis = np.array(arc["phis"])

    if phis.ndim == 4:
        raise NotImplementedError(
            "compare_dihedral_angle: 3-D phis archives are not yet supported. "
            "Only 2-D (nx, ny, n_phases) archives, as written by the 02a/02b "
            "grooving demos, are accepted."
        )
    if phis.ndim != 3:
        raise ValueError(
            f"compare_dihedral_angle: expected 2-D phis with shape "
            f"(nx, ny, n_phases); got {phis.shape}"
        )
    if phis.shape[-1] < 3:
        raise ValueError(
            f"compare_dihedral_angle: need at least 3 phases for a triple "
            f"junction; got {phis.shape[-1]}"
        )

    phase_triplet: tuple[int, int, int] = (0, 1, 2)

    expected = _youngs_equation_angles(gamma_12, gamma_13, gamma_23)

    centre = _find_triple_junction_2d(phis, phase_triplet, threshold=threshold)
    junctions: list[JunctionStats] = []
    if centre is not None:
        measured = _measure_junction_angles_2d(phis, phase_triplet, centre, radius=fit_radius)
        deviation = tuple(abs(m - e) for m, e in zip(measured, expected))
        passed = all(d < atol_degrees for d in deviation)
        junctions.append(
            JunctionStats(
                location=tuple(centre),
                phases=phase_triplet,
                measured_degrees=measured,
                expected_degrees=expected,
                deviation_degrees=deviation,
                passed=passed,
            )
        )

    aggregate_verdict = bool(junctions) and all(j.passed for j in junctions)

    return AngleReport(
        junctions=junctions,
        aggregate_verdict=aggregate_verdict,
        atol_degrees=atol_degrees,
        gammas=(gamma_12, gamma_13, gamma_23),
    )


__all__ = [
    "AngleReport",
    "ComparisonReport",
    "FieldStats",
    "JunctionStats",
    "compare_dihedral_angle",
    "compare_to_reference",
]
