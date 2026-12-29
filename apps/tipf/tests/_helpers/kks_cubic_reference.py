"""NumPy reference for the 2-D cubic-anisotropy stages of ``KKSModel``.

The pair anisotropy is written in the angle of the interface normal, not in its components as
ticonstit does, so the two agree only if both are right. With ``q = grad phi_i - grad phi_j``
at the angle ``theta`` from x and the crystal angle ``alpha``::

    a_ij = 1 - zeta cos(4 (theta + alpha)),   da/dtheta = 4 zeta sin(4 (theta + alpha))

The two small-gradient guards of the law are part of the reference: ``|q|^2 + 1e-15`` in the
normal, which makes ``a = 1 + 3 zeta`` where ``q`` vanishes, and ``max(|q|^3, 1e-10)`` in the
derivative.

The phase rate is the sum over the pairs of the coded formula, in the form::

    rate_a = - sum_b M_ab (2 - a_ab) / (N eps) (G_a - G_b + P_ab dG_ab + X_a - X_b)
    G_a = sum_(j != a) a_aj (omega_aj phi_j + k_aj lap phi_j)
    X_a = sum_(j != a) (k_aj grad a_aj . grad phi_j - div t_aj)
    t_aj = da_aj/d(grad phi_a) (omega_aj phi_a phi_j - k_aj grad phi_a . grad phi_j)

Walls have no rule of their own here. The state is continued past every face and the whole
domain is evaluated with the interior formulas. Behind a mirror the crystal is mirrored too.

This checks the code against the formulas, not the formulas against an experiment.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def pair_index(i: int, j: int, phases: int = 3) -> int:
    """Component of the ordered pair ``(i, j)``: the pairs i < j first, then i > j, row by row."""
    pairs = [(a, b) for a in range(phases) for b in range(a + 1, phases)]
    return pairs.index((i, j)) if i < j else len(pairs) + pairs.index((j, i))


class Stencils:
    """The centred first differences and the 9-point Laplacian, for arrays padded by two cells."""

    def __init__(self, dx: float) -> None:
        self._dx = dx

    @staticmethod
    def _at(f: np.ndarray, i: int, j: int) -> np.ndarray:
        """``f`` at the offset ``(i - 1, j - 1)``; the outermost padding cells wrap, unused."""
        return np.roll(f, (1 - i, 1 - j), axis=(0, 1))

    def grad(self, f: np.ndarray) -> np.ndarray:
        """``(..., 2)`` gradient of a scalar array."""
        return np.stack(
            [
                self._at(f, 2, 1) - self._at(f, 0, 1),
                self._at(f, 1, 2) - self._at(f, 1, 0),
            ],
            axis=-1,
        ) / (2.0 * self._dx)

    def div(self, v: np.ndarray) -> np.ndarray:
        """Divergence of a ``(..., 2)`` vector array."""
        return self.grad(v[..., 0])[..., 0] + self.grad(v[..., 1])[..., 1]

    def lap(self, f: np.ndarray) -> np.ndarray:
        """``2/3`` of the axial and ``1/3`` of the diagonal 5-point Laplacian."""
        axial = sum(self._at(f, *n) for n in ((2, 1), (0, 1), (1, 2), (1, 0))) - 4.0 * f
        diagonal = sum(self._at(f, *n) for n in ((2, 2), (0, 2), (2, 0), (0, 0))) - 4.0 * f
        return (2.0 * axial / 3.0 + diagonal / 6.0) / self._dx**2


def continue_past_walls(
    phis: np.ndarray, faces: tuple[str, ...], alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """``phis`` with two more cells past every face, and the crystal angle of every cell.

    ``faces`` are the kinds on x_min, x_max, y_min, y_max. Neumann mirrors the cells at the
    outer cell faces, periodic repeats them, and Dirichlet reflects them in the prescribed
    value of the outermost cells, so that the difference across that plane is the one-sided one.
    A mirror image has the mirrored crystal, with the angle ``-alpha``.
    """
    angle = np.full(phis.shape[:2], alpha)
    for axis in (0, 1):
        for side in (0, 1):
            width = [(0, 0)] * 3
            width[axis] = (2, 0) if side == 0 else (0, 2)
            kind = faces[2 * axis + side]
            if kind == "neumann":
                phis = np.pad(phis, width, mode="symmetric")
            elif kind == "dirichlet":
                phis = np.pad(phis, width, mode="reflect", reflect_type="odd")
            elif side == 0:  # periodic faces come in pairs
                width[axis] = (2, 2)
                phis = np.pad(phis, width, mode="wrap")
            else:
                width[axis] = (0, 0)
            angle = np.pad(angle, width[:2], mode="edge")
            if kind != "periodic":
                ghosts = [slice(None)] * 2
                ghosts[axis] = slice(0, 2) if side == 0 else slice(-2, None)
                angle[tuple(ghosts)] *= -1.0
    return phis, angle


def pair_anisotropy(
    q: np.ndarray, zeta: float, alpha: float | np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``a`` and ``da/dq`` of a ``(..., 2)`` array of gradient differences (``alpha`` in radians)."""
    s = np.sum(q * q, axis=-1)
    angle = 4.0 * (np.arctan2(q[..., 1], q[..., 0]) + alpha)
    shrink = s / (s + 1.0e-15)
    a = 1.0 - zeta * (shrink**2 * (3.0 + np.cos(angle)) - 3.0)
    # da/dq = da/dtheta (-q_y, q_x) / |q|^2; the guards multiply it, and it is 0 at q = 0.
    guard = shrink**1.5 * s**1.5 / np.maximum(s**1.5, 1.0e-10)
    slope = 4.0 * zeta * np.sin(angle) * guard / np.where(s > 0.0, s, 1.0)
    return a, slope[..., None] * np.stack([-q[..., 1], q[..., 0]], axis=-1)


def pair_fields(
    phis: np.ndarray,
    st: Stencils,
    omega: np.ndarray,
    k: np.ndarray,
    zeta: float,
    alpha: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``anisotropy`` ``(..., 6)`` and ``anisotropy_term`` ``(..., 6, 2)`` of stage 1."""
    n = phis.shape[-1]
    grads = [st.grad(phis[..., a]) for a in range(n)]
    aniso = np.zeros((*phis.shape[:-1], n * (n - 1)))
    term = np.zeros((*aniso.shape, 2))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, slope = pair_anisotropy(grads[i] - grads[j], zeta, alpha)
            energy = omega[i, j] * phis[..., i] * phis[..., j] - k[i, j] * np.sum(
                grads[i] * grads[j], axis=-1
            )
            aniso[..., pair_index(i, j, n)] = a
            term[..., pair_index(i, j, n), :] = slope * energy[..., None]
    return aniso, term


def driving_force(c_i: np.ndarray, c_eq: np.ndarray, rt_vm: float) -> np.ndarray:
    """``(..., 3, 3)`` pair driving forces of the dilute binary: ``F - mu c`` is a single log.

    ``c_i`` is ``(..., 3)`` and ``c_eq`` the three equilibrium concentrations.
    """
    grand = rt_vm * (np.log((1.0 - c_eq[2]) / (1.0 - c_eq)) + np.log(1.0 - c_i))
    return grand[..., :, None] - grand[..., None, :]


def phase_rates(
    phis: np.ndarray,
    aniso: np.ndarray,
    term: np.ndarray,
    mobility: np.ndarray,
    force: np.ndarray,
    st: Stencils,
    omega: np.ndarray,
    k: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Phase rates ``(..., 3)`` of stage 2; ``mobility`` is the isotropic ``M_ab``."""
    n = phis.shape[-1]
    grads = [st.grad(phis[..., a]) for a in range(n)]
    laps = [st.lap(phis[..., a]) for a in range(n)]
    total = np.zeros_like(phis)
    for a in range(n):
        for j in range(n):
            if j == a:
                continue
            p = pair_index(a, j, n)
            total[..., a] += aniso[..., p] * (omega[a, j] * phis[..., j] + k[a, j] * laps[j])
            total[..., a] += k[a, j] * np.sum(st.grad(aniso[..., p]) * grads[j], axis=-1)
            total[..., a] -= st.div(term[..., p, :])
    rates = np.zeros_like(phis)
    for a in range(n):
        for b in range(n):
            if b == a:
                continue
            product = np.maximum(phis[..., a] * phis[..., b], 0.0)
            weight = 8.0 * n / math.pi * (phis[..., a] + phis[..., b]) * np.sqrt(product)
            m = mobility[..., a, b] * (2.0 - aniso[..., pair_index(a, b, n)])
            bracket = total[..., a] - total[..., b] + weight * force[..., a, b]
            rates[..., a] -= m / (n * eps) * bracket
    interior = np.any((phis > 0.0) & (phis < 1.0), axis=-1)
    active = interior | np.any(np.stack(laps, axis=-1) != 0.0, axis=-1)
    return np.where(active[..., None], rates, 0.0)


def model_reference(
    model: Any, phis: np.ndarray, mobility: np.ndarray, zeta: float, angle_deg: float
) -> dict[str, np.ndarray]:
    """The stage-1 pair fields and the stage-2 rates of a serial 2-D ``KKSModel``.

    ``phis`` is the pre-advance state and ``mobility`` the ``M_field`` of an isotropic model on
    the same state. ``c_i`` and ``T`` are read from the model. The rates of a Dirichlet plane
    mean nothing: the step overwrites that plane with the prescribed value.
    """
    st = Stencils(float(model.dx))
    faces = model.compiled_boundary_plan.face_codes("phis")
    omega, k = (np.asarray(m.to_numpy(), dtype=float) for m in (model.omega_ij, model.k_ij))
    padded, angle = continue_past_walls(phis, faces, math.radians(angle_deg))
    aniso, term = pair_fields(padded, st, omega, k, zeta, angle)
    temperature = float(model.T.to_numpy().flat[0])
    slopes = np.asarray(model.slope_alpha_i.to_numpy(), dtype=float).reshape(-1)
    c_eq = (temperature - float(model.Tm_pure)) / slopes
    c_i = model.c_i.to_numpy().reshape(*phis.shape)
    force = driving_force(c_i, c_eq, float(model.R) * temperature / float(model.Vm))
    # Read in the cell only, so the padding takes any value.
    mobility, force = (
        np.pad(f, ((2, 2), (2, 2), (0, 0), (0, 0)), mode="edge") for f in (mobility, force)
    )
    rates = phase_rates(padded, aniso, term, mobility, force, st, omega, k, float(model.eps))
    out = {"anisotropy": aniso, "anisotropy_term": term, "phis_rates": rates}
    return {name: values[2:-2, 2:-2] for name, values in out.items()}


__all__ = [
    "Stencils",
    "continue_past_walls",
    "driving_force",
    "model_reference",
    "pair_anisotropy",
    "pair_fields",
    "pair_index",
    "phase_rates",
]
