"""Penalty-free tensile axial split for a Wu--Nguyen fiber phase field.

Only ``<Q:eps>_+^2/(2 E_a)`` is degraded (``M = a (x) a``, ``Q = C:M``, ``E_a = M:C:M``),
so the tangent stays major-symmetric. ``*_ti`` functions are the device twins.
"""

# No ``from __future__ import annotations``: Taichi annotations must be live.

import numpy as np
import taichi as ti

from .CompositeBoxelMandel import mandel_basis, mandel_basis_ti

__all__ = [
    "axial_acoustic_ti",
    "axial_degraded_stiffness_mandel",
    "axial_degraded_stiffness_mandel_ti",
    "axial_projection",
    "axial_response",
    "axial_response_ti",
    "axial_tensile_energy",
    "axial_tensile_energy_mandel",
    "axial_tensile_energy_mandel_ti",
    "axial_tensile_energy_ti",
    "wu_nguyen_length_limit",
]


def wu_nguyen_length_limit(E_axial: float, fracture_energy: float, strength: float) -> float:
    """Largest admissible ``ell`` for the optimal linear law: 8 E_a G_F / (3 pi X_t^2)."""
    E_a = float(E_axial)
    G_f = float(fracture_energy)
    f_t = float(strength)
    if not np.isfinite(E_a) or E_a <= 0.0:
        raise ValueError(f"E_axial must be finite and > 0; got {E_a!r}")
    if not np.isfinite(G_f) or G_f <= 0.0:
        raise ValueError(f"fracture_energy must be finite and > 0; got {G_f!r}")
    if not np.isfinite(f_t) or f_t <= 0.0:
        raise ValueError(f"strength must be finite and > 0; got {f_t!r}")
    return 8.0 * E_a * G_f / (3.0 * np.pi * f_t * f_t)


def axial_projection(C4: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, float]:
    """Return ``(Q=C:(a tensor a), E_a=(a tensor a):C:(a tensor a))``."""
    C = np.asarray(C4, dtype=np.float64).reshape(3, 3, 3, 3)
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(a))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("axial phase-field axis must be finite and non-zero")
    a = a / norm
    M = np.outer(a, a)
    Q = np.einsum("ijkl,kl->ij", C, M)
    E_a = float(np.einsum("ij,ij->", M, Q))
    if not np.isfinite(E_a) or E_a <= 0.0:
        raise ValueError(f"axial phase-field modulus must be finite and > 0; got {E_a!r}")
    return Q, E_a


def axial_tensile_energy(C4: np.ndarray, axis: np.ndarray, strain: np.ndarray) -> float:
    """The active energy ``<Q:eps>_+^2/(2 E_a)``."""
    Q, E_a = axial_projection(C4, axis)
    eps = np.asarray(strain, dtype=np.float64).reshape(3, 3)
    s = max(float(np.einsum("ij,ij->", Q, eps)), 0.0)
    return 0.5 * s * s / E_a


def axial_response(
    C4: np.ndarray,
    axis: np.ndarray,
    strain: np.ndarray,
    degradation: float,
    *,
    active: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Return stress, tangent, active/passive energies and branch; ``active`` freezes the branch."""
    C = np.asarray(C4, dtype=np.float64).reshape(3, 3, 3, 3)
    eps = np.asarray(strain, dtype=np.float64).reshape(3, 3)
    Q, E_a = axial_projection(C, axis)
    s = float(np.einsum("ij,ij->", Q, eps))
    tensile = s > 0.0
    branch = tensile if active is None else bool(active)
    w = float(degradation)
    if not np.isfinite(w) or w < 0.0 or w > 1.0:
        raise ValueError(f"axial degradation must lie in [0, 1]; got {w!r}")
    tangent = C.copy()
    stress = np.einsum("ijkl,kl->ij", C, eps)
    if branch:
        tangent -= (1.0 - w) * np.einsum("ij,kl->ijkl", Q, Q) / E_a
        stress -= (1.0 - w) * s * Q / E_a
    active_energy = 0.5 * s * s / E_a if tensile else 0.0
    total = 0.5 * float(np.einsum("ij,ij->", eps, np.einsum("ijkl,kl->ij", C, eps)))
    passive_energy = total - active_energy
    return stress, tangent, active_energy, passive_energy, branch


def _axial_mandel_projection(C6: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, float]:
    C = np.asarray(C6, dtype=np.float64).reshape(6, 6)
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    a = a / np.linalg.norm(a)
    m = mandel_basis(a) @ a
    q = C @ m
    E_a = float(m @ q)
    if not np.isfinite(E_a) or E_a <= 0.0:
        raise ValueError(f"axial phase-field modulus must be finite and > 0; got {E_a!r}")
    return q, E_a


def axial_tensile_energy_mandel(C6, axis, strain6) -> float:
    """Mandel-vector twin of :func:`axial_tensile_energy`."""
    q, E_a = _axial_mandel_projection(C6, axis)
    s = max(float(q @ np.asarray(strain6, dtype=np.float64).reshape(6)), 0.0)
    return 0.5 * s * s / E_a


def axial_degraded_stiffness_mandel(C6, axis, degradation: float, active: bool) -> np.ndarray:
    """Frozen-branch Mandel stiffness ``C - (1-w) Q tensor Q/E_a``."""
    C = np.asarray(C6, dtype=np.float64).reshape(6, 6)
    if not active:
        return C.copy()
    q, E_a = _axial_mandel_projection(C, axis)
    return C - (1.0 - float(degradation)) * np.outer(q, q) / E_a


@ti.func
def _axial_projection_ti(apply_C: ti.template(), axis):
    M = axis.outer_product(axis)
    Q = apply_C(M)
    E_a = axis.dot(Q @ axis)
    return Q, E_a


@ti.func
def axial_tensile_energy_ti(apply_C: ti.template(), axis, strain):
    """Device active energy ``<Q:eps>_+^2/(2 E_a)``."""
    Q, E_a = _axial_projection_ti(apply_C, axis)
    s = ti.max((Q * strain).sum(), 0.0)
    return 0.5 * s * s / E_a


@ti.func
def axial_response_ti(apply_C: ti.template(), axis, degradation, active, strain):
    """Device frozen-branch stress of the penalty-free axial split."""
    Q, E_a = _axial_projection_ti(apply_C, axis)
    stress = apply_C(strain)
    if active != 0:
        stress -= (1.0 - degradation) * (Q * strain).sum() * Q / E_a
    return stress


@ti.func
def axial_acoustic_ti(apply_C: ti.template(), axis, normal, acoustic, degradation, active):
    """Acoustic tensor of the frozen axial tangent along ``normal``."""
    out = acoustic
    if active != 0:
        Q, E_a = _axial_projection_ti(apply_C, axis)
        qn = Q @ normal
        out = acoustic - (1.0 - degradation) * qn.outer_product(qn) / E_a
    return out


@ti.func
def axial_tensile_energy_mandel_ti(C6, axis, strain6):
    """Device Mandel-vector active energy."""
    m = mandel_basis_ti(axis) @ axis
    q = C6 @ m
    E_a = m.dot(q)
    s = ti.max(q.dot(strain6), 0.0)
    return 0.5 * s * s / E_a


@ti.func
def axial_degraded_stiffness_mandel_ti(C6, axis, degradation, active):
    """Device frozen-branch Mandel stiffness."""
    out = C6
    if active != 0:
        m = mandel_basis_ti(axis) @ axis
        q = C6 @ m
        E_a = m.dot(q)
        out = C6 - (1.0 - degradation) * q.outer_product(q) / E_a
    return out
