r"""Anisotropic per-axis phase-field regularization lengths (host closure + device twin).

``E_s(n) = Gc sqrt(ell_b/ell_a)`` for a flat crack, so weighting only the gradient term
inflates toughness off-axis. Instead one scalar field ``ell(x)`` fills BOTH slots, closed
by the band normal through the ellipsoid ``ell_of_direction``: ``E_s = Gc`` for every
orientation and any closure value. ``x, y, z`` axis order throughout (INV-IMP-4).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import taichi as ti

__all__ = [
    "DEFAULT_GRAD_EPS_REL",
    "DEFAULT_SMOOTH_RADIUS",
    "at1_half_width",
    "at1_profile",
    "ell_axes_are_isotropic",
    "ell_field_from_gradient",
    "ell_of_direction",
    "ell_ratio_field",
    "ell_ratio_from_structure_ti",
    "naive_gradient_length",
    "normalize_ell_axes",
    "surface_energy_per_area",
]

# Relative cutoff on |grad d| (vs max over the field) below which the closure returns ell_ref.
DEFAULT_GRAD_EPS_REL = 1.0e-3

# Structure-tensor box radius in cells; one bridges the gradient null at a band centre.
DEFAULT_SMOOTH_RADIUS = 1


def normalize_ell_axes(
    ell_axes: Sequence[float] | None,
    ell_ref: float,
) -> tuple[float, float, float] | None:
    """Validate ``(ell_x, ell_y, ell_z)``; return ``None`` for ``None`` or all equal to ``ell_ref``.

    The ``None`` for the all-equal case routes callers onto the scalar path, which keeps the
    isotropic limit bit-identical.
    """
    if ell_axes is None:
        return None
    values = tuple(float(v) for v in ell_axes)
    if len(values) != 3:
        raise ValueError(f"ell_axes must have exactly 3 entries (x, y, z); got {values!r}")
    for axis, value in zip("xyz", values, strict=True):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                f"ell_axes[{axis}] must be finite and strictly positive; got {value!r}"
            )
    ell_ref = float(ell_ref)
    if not math.isfinite(ell_ref) or ell_ref <= 0.0:
        raise ValueError(f"ell_ref must be finite and strictly positive; got {ell_ref!r}")
    if values[0] == ell_ref and values[1] == ell_ref and values[2] == ell_ref:
        return None
    return values  # type: ignore[return-value]


def ell_axes_are_isotropic(ell_axes: Sequence[float] | None, ell_ref: float) -> bool:
    """True when ``ell_axes`` requests exactly the existing scalar behavior."""
    return normalize_ell_axes(ell_axes, ell_ref) is None


def ell_of_direction(
    ell_axes: Sequence[float],
    direction: Sequence[float] | np.ndarray,
) -> np.ndarray:
    r"""Length ellipsoid ``sqrt(sum_i ell_i^2 m_i^2)`` for unit ``m`` (even in m; ``(..., 3)`` ok)."""
    ell = np.asarray(ell_axes, dtype=float)
    if ell.shape != (3,):
        raise ValueError(f"ell_axes must have shape (3,); got {ell.shape}")
    m = np.asarray(direction, dtype=float)
    if m.shape[-1] != 3:
        raise ValueError(f"direction must have trailing axis 3; got shape {m.shape}")
    norm = np.linalg.norm(m, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = np.where(norm > 0.0, m / np.where(norm > 0.0, norm, 1.0), 0.0)
    return np.sqrt(np.sum((ell**2) * unit**2, axis=-1))


def _box_smooth(field: np.ndarray, radius: int) -> np.ndarray:
    """Separable box filter with edge replication (NumPy only: INV-DG-1 keeps SciPy out)."""
    if radius <= 0:
        return field
    out = field
    for axis in range(field.ndim):
        if field.shape[axis] == 1:
            continue
        pad = [(0, 0)] * field.ndim
        pad[axis] = (radius, radius)
        padded = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        for shift in range(2 * radius + 1):
            sl = [slice(None)] * field.ndim
            sl[axis] = slice(shift, shift + field.shape[axis])
            acc = acc + padded[tuple(sl)]
        out = acc / float(2 * radius + 1)
    return out


def ell_field_from_gradient(
    grad: Sequence[np.ndarray],
    *,
    ell_axes: Sequence[float],
    ell_ref: float,
    eps_rel: float = DEFAULT_GRAD_EPS_REL,
    smooth_radius: int = DEFAULT_SMOOTH_RADIUS,
) -> np.ndarray:
    r"""Close the length field on the lagged damage gradient via the structure tensor.

    ``ell(x) = sqrt(sum_i ell_i^2 <g_i^2> / <|g|^2>)`` with ``<.>`` a box average of radius
    ``smooth_radius`` (0 = pointwise). Smoothing the squares keeps the band core (where
    ``grad d = 0``) on the band's normal. Voxels below ``eps_rel max|grad d|`` take ``ell_ref``,
    which sets the nucleation threshold ``Gc/(c_alpha ell)``.
    """
    if len(grad) != 3:
        raise ValueError(f"grad must be a 3-sequence (g_x, g_y, g_z); got length {len(grad)}")
    gx, gy, gz = (np.asarray(g, dtype=float) for g in grad)
    if not (gx.shape == gy.shape == gz.shape):
        raise ValueError(
            f"grad components must share a shape; got {gx.shape}, {gy.shape}, {gz.shape}"
        )
    eps_rel = float(eps_rel)
    if not math.isfinite(eps_rel) or eps_rel < 0.0:
        raise ValueError(f"eps_rel must be finite and non-negative; got {eps_rel!r}")
    smooth_radius = int(smooth_radius)
    if smooth_radius < 0:
        raise ValueError(f"smooth_radius must be non-negative; got {smooth_radius!r}")

    ell = np.asarray(ell_axes, dtype=float)
    if ell.shape != (3,):
        raise ValueError(f"ell_axes must have shape (3,); got {ell.shape}")
    ell_ref = float(ell_ref)

    # Exact isotropic short-circuit: the sqrt round trip would perturb ell by 1e-16.
    if ell[0] == ell[1] == ell[2]:
        return np.full(gx.shape, float(ell[0]))

    mag_sq = gx * gx + gy * gy + gz * gz
    cutoff_sq = (eps_rel * math.sqrt(float(mag_sq.max()) if mag_sq.size else 0.0)) ** 2

    sxx = _box_smooth(gx * gx, smooth_radius)
    syy = _box_smooth(gy * gy, smooth_radius)
    szz = _box_smooth(gz * gz, smooth_radius)
    trace = sxx + syy + szz

    # Reuse ell_of_direction on (sqrt sxx, sqrt syy, sqrt szz): one ellipsoid implementation.
    ell_aniso = ell_of_direction(ell, np.stack((np.sqrt(sxx), np.sqrt(syy), np.sqrt(szz)), axis=-1))

    resolved = _box_smooth(mag_sq, smooth_radius) > cutoff_sq
    return np.where(resolved & (trace > 0.0), ell_aniso, ell_ref)


def ell_ratio_field(
    grad: Sequence[np.ndarray],
    *,
    ell_axes: Sequence[float],
    ell_ref: float,
    eps_rel: float = DEFAULT_GRAD_EPS_REL,
    smooth_radius: int = DEFAULT_SMOOTH_RADIUS,
) -> np.ndarray:
    """``r(x) = ell(x) / ell_ref``: gradient coefficient times r, local coefficient divided by r."""
    field = ell_field_from_gradient(
        grad,
        ell_axes=ell_axes,
        ell_ref=ell_ref,
        eps_rel=eps_rel,
        smooth_radius=smooth_radius,
    )
    return field / float(ell_ref)


def surface_energy_per_area(Gc: float, ell_local, ell_gradient) -> np.ndarray:
    r"""``E_s = Gc sqrt(ell_gradient / ell_local)`` (AT1 and AT2)."""
    a = np.asarray(ell_local, dtype=float)
    b = np.asarray(ell_gradient, dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        raise ValueError("ell_local and ell_gradient must be strictly positive")
    return float(Gc) * np.sqrt(b / a)


def at1_half_width(ell_local, ell_gradient) -> np.ndarray:
    """AT1 support half-width ``D = 2 sqrt(ell_local ell_gradient)`` (band ``2D`` wide)."""
    a = np.asarray(ell_local, dtype=float)
    b = np.asarray(ell_gradient, dtype=float)
    if np.any(a <= 0.0) or np.any(b <= 0.0):
        raise ValueError("ell_local and ell_gradient must be strictly positive")
    return 2.0 * np.sqrt(a * b)


def at1_profile(s, half_width: float) -> np.ndarray:
    """AT1 optimal 1-D profile ``d(s) = (1 - |s|/D)^2`` on ``|s| <= D``, else 0."""
    s = np.asarray(s, dtype=float)
    D = float(half_width)
    if not math.isfinite(D) or D <= 0.0:
        raise ValueError(f"half_width must be finite and positive; got {half_width!r}")
    t = 1.0 - np.abs(s) / D
    return np.where(t > 0.0, t * t, 0.0)


def naive_gradient_length(
    ell_axes: Sequence[float],
    ell_ref: float,
    direction: Sequence[float] | np.ndarray,
    *,
    variant: str = "squared",
) -> np.ndarray:
    r"""Rejected uncompensated weightings (test-only; never wire into an assembly path).

    ``"squared"``: ``ell_b = sum_i ell_i^2/ell_ref m_i^2``; ``"linear"``: ``ell_b = sum_i ell_i m_i^2``.
    Both inflate ``Gc_eff`` off-axis.
    """
    ell = np.asarray(ell_axes, dtype=float)
    if ell.shape != (3,):
        raise ValueError(f"ell_axes must have shape (3,); got {ell.shape}")
    m = np.asarray(direction, dtype=float)
    norm = np.linalg.norm(m, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = np.where(norm > 0.0, m / np.where(norm > 0.0, norm, 1.0), 0.0)
    if variant == "squared":
        return np.sum((ell**2 / float(ell_ref)) * unit**2, axis=-1)
    if variant == "linear":
        return np.sum(ell * unit**2, axis=-1)
    raise ValueError(f"unknown naive variant {variant!r}; expected 'squared' or 'linear'")


@ti.func
def ell_ratio_from_structure_ti(diagonal, axes, ell_ref, cutoff_sq):
    """Device twin of the smoothed ellipsoid closure (ratio to ``ell_ref``); NaN propagates.
    see lesson L247"""
    trace = diagonal.sum()
    value = ti.sqrt(diagonal.dot(axes * axes) / ti.select(trace > 0.0, trace, 1.0)) / ell_ref
    return ti.select(
        ti.math.isnan(trace) | ti.math.isinf(trace),
        trace,
        ti.select(trace > cutoff_sq, value, 1.0),
    )
