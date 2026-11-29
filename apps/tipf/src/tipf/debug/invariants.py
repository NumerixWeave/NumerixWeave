"""Numpy invariant checks returning an :class:`InvariantReport`: Gibbs simplex
(:func:`check_simplex_invariant`), mass conservation (:func:`check_concentration_conservation`)
and energy monotonicity (:func:`check_energy_monotonicity`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "InvariantReport",
    "check_concentration_conservation",
    "check_energy_monotonicity",
    "check_simplex_invariant",
]


@dataclass(frozen=True)
class InvariantReport:
    """Result of one invariant check.

    ``worst_voxel`` is the grid index of the largest deviation on a failed per-voxel check,
    else ``None``.
    """

    name: str
    passed: bool
    max_deviation: float
    worst_voxel: tuple[int, ...] | None
    details: str


def check_simplex_invariant(
    phis: np.ndarray,
    atol: float = 1e-10,
) -> InvariantReport:
    """Check ``sum(phis, axis=-1) == 1`` and ``0 <= phis <= 1`` at every voxel within ``atol``.

    ``phis`` has shape ``(*grid, n_phases)``; a 1-D array is one voxel. Use ``atol ~ 1e-6``
    for real runs, where the KKS projection accumulates drift.
    """
    phis = np.asarray(phis, dtype=float)

    if phis.ndim == 1:
        phis = phis[np.newaxis, :]

    spatial_shape = phis.shape[:-1]

    sum_residual: np.ndarray = np.abs(phis.sum(axis=-1) - 1.0)

    lb_viol: np.ndarray = np.maximum(0.0, -phis).max(axis=-1)
    ub_viol: np.ndarray = np.maximum(0.0, phis - 1.0).max(axis=-1)
    bound_viol: np.ndarray = np.maximum(lb_viol, ub_viol)

    combined: np.ndarray = np.maximum(sum_residual, bound_viol)

    max_deviation: float = float(combined.max()) if combined.size > 0 else 0.0
    passed: bool = max_deviation <= atol

    worst_voxel: tuple[int, ...] | None
    if not passed:
        flat_idx: int = int(np.argmax(combined))
        idx_tuple: tuple[int, ...] = tuple(
            int(i) for i in np.unravel_index(flat_idx, spatial_shape)
        )
        worst_voxel = idx_tuple
    else:
        worst_voxel = None

    if passed:
        details = (
            f"simplex invariant OK: max_deviation={max_deviation:.3e} "
            f"(atol={atol:.3e}, n_voxels={combined.size})"
        )
    else:
        details = (
            f"simplex invariant FAILED: max_deviation={max_deviation:.3e} "
            f"(atol={atol:.3e}), worst_voxel={worst_voxel}"
        )

    return InvariantReport(
        name="simplex",
        passed=passed,
        max_deviation=max_deviation,
        worst_voxel=worst_voxel,
        details=details,
    )


def check_concentration_conservation(
    c_history: list[np.ndarray],
    dx: float,
    rtol: float = 1e-6,
) -> InvariantReport:
    """Check ``|M_i - M_0| / |M_0| <= rtol`` for ``M_i = sum(c_i)·dx^D`` over a history.

    ``D`` is ``c.ndim``; with ``M_0 = 0`` the drift is absolute.
    """
    if len(c_history) == 0:
        return InvariantReport(
            name="mass_conservation",
            passed=True,
            max_deviation=0.0,
            worst_voxel=None,
            details="mass_conservation: empty history — trivially conserved.",
        )

    c0 = np.asarray(c_history[0], dtype=float)
    D: int = c0.ndim
    cell_volume: float = dx**D

    m0: float = float(c0.sum()) * cell_volume
    if m0 == 0.0:
        # M_0 = 0: compare absolute drift.
        drifts: list[float] = []
        for c in c_history[1:]:
            m_i = float(np.asarray(c, dtype=float).sum()) * cell_volume
            drifts.append(abs(m_i - m0))
        max_deviation = max(drifts) if drifts else 0.0
        passed = max_deviation <= rtol
        details = (
            f"mass_conservation {'OK' if passed else 'FAILED'} (M_0=0, absolute drift): "
            f"max |M_i - M_0|={max_deviation:.3e} (rtol={rtol:.3e})"
        )
        return InvariantReport(
            name="mass_conservation",
            passed=passed,
            max_deviation=max_deviation,
            worst_voxel=None,
            details=details,
        )

    rel_drifts: list[float] = []
    for c in c_history[1:]:
        m_i = float(np.asarray(c, dtype=float).sum()) * cell_volume
        rel_drifts.append(abs(m_i - m0) / abs(m0))

    max_deviation = max(rel_drifts) if rel_drifts else 0.0
    passed = max_deviation <= rtol
    details = (
        f"mass_conservation {'OK' if passed else 'FAILED'}: "
        f"max |dM/M_0|={max_deviation:.3e} (rtol={rtol:.3e}, steps={len(c_history)})"
    )
    return InvariantReport(
        name="mass_conservation",
        passed=passed,
        max_deviation=max_deviation,
        worst_voxel=None,
        details=details,
    )


def check_energy_monotonicity(
    energy_history: list[float],
    rtol: float = 1e-6,
) -> InvariantReport:
    """Check that no step raises the energy by more than ``rtol·|E_0|`` (``rtol`` if ``E_0 = 0``).

    The worst step index is reported in ``details``.
    """
    energies = [float(e) for e in energy_history]

    if len(energies) <= 1:
        return InvariantReport(
            name="energy_monotonicity",
            passed=True,
            max_deviation=0.0,
            worst_voxel=None,
            details="energy_monotonicity: single-step or empty history — trivially monotone.",
        )

    e0: float = energies[0]
    allowed_rise: float = rtol * abs(e0) if e0 != 0.0 else rtol

    max_rise: float = 0.0
    worst_step: int = -1
    for i in range(1, len(energies)):
        rise = energies[i] - energies[i - 1]
        if rise > max_rise:
            max_rise = rise
            worst_step = i

    passed: bool = max_rise <= allowed_rise

    if passed:
        details = (
            f"energy_monotonicity OK: max_rise={max_rise:.3e} "
            f"<= allowed_rise={allowed_rise:.3e} (rtol={rtol:.3e}, steps={len(energies)})"
        )
    else:
        details = (
            f"energy_monotonicity FAILED: max_rise={max_rise:.3e} "
            f"> allowed_rise={allowed_rise:.3e} (rtol={rtol:.3e}), "
            f"worst_step={worst_step}"
        )

    return InvariantReport(
        name="energy_monotonicity",
        passed=passed,
        max_deviation=max_rise,
        worst_voxel=None,
        details=details,
    )
