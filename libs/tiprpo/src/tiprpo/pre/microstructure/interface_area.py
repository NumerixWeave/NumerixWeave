"""Interface area density ``eta_Gamma = A_Gamma / V_b`` of a planar-cut boxel.

Entry points: :func:`interface_area_density`, :func:`plane_box_cut`. A box of
edges ``(hx, hy, hz)`` is cut by one plane of unit normal ``n``; the cut area
depends on all three edges, so ``h^2`` or ``1/h`` is wrong on anisotropic grids.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from typing import Any

import numpy as np

from tiprpo.pre.damage_seeding.relaxation import GridSpec

__all__ = ["interface_area_density", "plane_box_cut"]

#: Normal components below this are zeroed: the vertex sum divides by
#: prod(active n_i), so tiny components yield pure cancellation noise.
#: see lesson L234
_PASSIVE_TOL = 1e-6
_BISECTION_ITERS = 100  # 2^-100 of the offset range

#: Subsets of {0, 1, 2}, as (mask, sign) pairs, for the vertex sums.
_SUBSETS: tuple[tuple[np.ndarray, float], ...] = tuple(
    (np.array(bits, dtype=np.float64), float((-1) ** int(sum(bits))))
    for bits in product((0, 1), repeat=3)
)


def _spacing_xyz(spacing: GridSpec | Sequence[float] | float | Any) -> np.ndarray:
    """``(hx, hy, hz)`` from a :class:`GridSpec`, a scalar, or a 3-sequence."""
    if isinstance(spacing, GridSpec):
        h = np.asarray(spacing.spacing_xyz, dtype=np.float64)
    else:
        raw = np.asarray(spacing, dtype=np.float64).reshape(-1)
        if raw.shape == (1,):
            h = np.repeat(raw, 3)
        elif raw.shape == (3,):
            h = raw
        else:
            raise ValueError(
                f"spacing must be a GridSpec, a scalar, or an (hx, hy, hz) triple; got shape {raw.shape}"
            )
    if not np.all(np.isfinite(h)) or np.any(h <= 0.0):
        raise ValueError(f"spacing must be finite and > 0 per axis; got {h.tolist()}")
    return h


def _cut_volume_and_area(
    d: np.ndarray, n_abs: np.ndarray, h: np.ndarray, active: np.ndarray, m: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ``(V(d), A(d))`` below the plane ``n.x = d``; ``d`` (N,), normals (N, 3).

    V = prod_passive(h) / (m! prod_active n_i)
        * sum_{S subset active} (-1)^|S| <d - sum_S n_i h_i>_+^m,
    A = dV/dd; ``m`` is the number of active (non-zero) normal components.
    """
    n_active = np.where(active, n_abs, 1.0)
    prod_n = np.prod(n_active, axis=1)
    prod_h_passive = np.prod(np.where(active, 1.0, h[None, :]), axis=1)
    fact = np.array([1.0, 1.0, 2.0, 6.0])  # m!
    V = np.zeros_like(d)
    A = np.zeros_like(d)
    nh = n_abs * h[None, :]
    for mask, sign in _SUBSETS:
        # Subsets containing a passive axis cancel exactly; weight them out.
        weight = np.prod(np.where(mask[None, :] > 0.5, active, True), axis=1)
        if not np.any(weight):
            continue
        x = d - nh @ mask
        pos = x > 0.0
        xp = np.where(pos, x, 0.0)
        V += np.where(weight, sign * np.power(xp, m), 0.0)
        A += np.where(weight & pos, sign * np.power(xp, m - 1.0), 0.0)
    V *= prod_h_passive / (fact[m.astype(np.intp)] * prod_n)
    A *= prod_h_passive / (fact[m.astype(np.intp) - 1] * prod_n)
    return V, A


def plane_box_cut(
    c_plus: np.ndarray | float,
    normal_xyz: np.ndarray,
    spacing: GridSpec | Sequence[float] | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(area, offset)`` of the plane cutting fraction ``c_plus`` off each boxel.

    ``offset`` is ``d`` in the reflected non-negative-normal frame. ``c`` and
    ``1 - c`` give the same area; ``c_plus`` exactly 0 or 1 gives area 0.
    """
    c = np.asarray(c_plus, dtype=np.float64).reshape(-1)
    n_raw = np.asarray(normal_xyz, dtype=np.float64)
    if n_raw.ndim == 1:
        n_raw = n_raw.reshape(1, 3)
    if n_raw.ndim != 2 or n_raw.shape[1] != 3 or n_raw.shape[0] != c.shape[0]:
        raise ValueError(
            f"normal_xyz must have shape (N, 3) matching c_plus (N,); got {n_raw.shape} vs {c.shape}"
        )
    h = _spacing_xyz(spacing)
    n_vox = int(c.shape[0])
    if n_vox == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(c)) or np.any(c < 0.0) or np.any(c > 1.0):
        raise ValueError("c_plus must be finite and lie in [0, 1]")
    if not np.all(np.isfinite(n_raw)):
        raise ValueError("normal_xyz must be finite")
    norms = np.linalg.norm(n_raw, axis=1)
    if np.any(norms < 1e-14):
        raise ValueError("normal_xyz must be a non-zero vector for every boxel")
    n_abs = np.abs(n_raw / norms[:, None])
    active = n_abs > _PASSIVE_TOL
    n_abs = np.where(active, n_abs, 0.0)
    m = active.sum(axis=1).astype(np.float64)
    if np.any(m < 1.0):  # pragma: no cover — unreachable for a unit vector
        raise ValueError("normal_xyz has no active component after unitization")

    V_box = float(np.prod(h))
    target = c * V_box
    d_max = (n_abs * h[None, :]).sum(axis=1)
    lo = np.zeros(n_vox, dtype=np.float64)
    hi = d_max.copy()
    # Fixed iteration count, no early exit: a boxel's result is bit-identical
    # whether solved alone or in a batch.
    for _ in range(_BISECTION_ITERS):
        mid = 0.5 * (lo + hi)
        V, _A = _cut_volume_and_area(mid, n_abs, h, active, m)
        below = target > V
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    d = 0.5 * (lo + hi)
    _V, area = _cut_volume_and_area(d, n_abs, h, active, m)
    # Clamp tiny negatives from vertex-sum cancellation.
    area = np.where((c <= 0.0) | (c >= 1.0), 0.0, np.maximum(area, 0.0))
    return area, d


def interface_area_density(
    c_plus: np.ndarray | float,
    normal_xyz: np.ndarray,
    spacing: GridSpec | Sequence[float] | float,
) -> np.ndarray:
    """Return ``eta_Gamma = A_Gamma / V_b`` per boxel (1/length), shape ``(N,)``."""
    h = _spacing_xyz(spacing)
    area, _d = plane_box_cut(c_plus, normal_xyz, h)
    return area / float(np.prod(h))
