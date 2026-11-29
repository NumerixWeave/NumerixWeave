"""``CubicAnisotropy``: cubic-symmetry orientation-dependent anisotropy kernel.

``cool_temperature`` keeps the directional-solidification cooling that the tipf
KKS rtol=1e-12 regression depends on. Per-cell fields are allocated in :meth:`bind`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import taichi as ti

from ticonstit.Microstructure.anisotropy.base import AnisotropyKernel

if TYPE_CHECKING:  # pragma: no cover — typing-only import
    from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics


@ti.data_oriented
class CubicAnisotropy(AnisotropyKernel):
    """Cubic anisotropy ``a_ab = 1 - zeta_a (4 ||n_rot||_4^4 - 3)`` per phase pair.

    Mobility is scaled by ``(2 - a_ab)`` and an extra divergence term enters the
    phi-rate equation; ``n_rot`` is the rotated interface normal.

    Args:
        angle_deg: per-phase rotation angle in degrees.
        cool_temperature: subtract ``dt`` from the temperature field each
            ``compute_primary_terms`` pass.
    """

    def __init__(
        self,
        zeta: tuple[float, ...] = (0.08, 0.08, 0.08),
        angle_deg: tuple[float, ...] = (45.0, 45.0, 45.0),
        cool_temperature: bool = True,
    ) -> None:
        self._zeta_init = tuple(zeta)
        self._angle_deg_init = tuple(angle_deg)
        self.cool_temperature = bool(cool_temperature)
        self.zeta = None
        self.angle = None
        self.anisotropy = None
        self.anisotropy_term = None
        self.multiphase_fun: KKSCouplingPhysics | None = None
        self.phases: int = 0

    def bind(
        self,
        grid_size: tuple[int, ...],
        dims: int,
        phases: int,
        dtype,
        multiphase_fun: KKSCouplingPhysics,
    ) -> None:
        if len(self._zeta_init) < phases or len(self._angle_deg_init) < phases:
            raise ValueError(
                f"CubicAnisotropy expects at least {phases} zeta / angle entries; "
                f"got zeta={self._zeta_init}, angle_deg={self._angle_deg_init}"
            )
        self.phases = phases
        self.multiphase_fun = multiphase_fun
        self.zeta = ti.Vector(list(self._zeta_init[:phases]))
        self.angle = ti.Vector([float(a) * math.pi / 180.0 for a in self._angle_deg_init[:phases]])
        perwise = (phases - 1) * phases
        self.anisotropy = ti.Vector.field(perwise, dtype, shape=grid_size)
        self.anisotropy_term = ti.Matrix.field(perwise, dims, dtype, shape=grid_size)

    @ti.func
    def kappa(self, grad_phi_i, kappa_iso):  # Taichi @ti.func — no type hints
        # Cubic anisotropy acts on mobility and the functional derivative, not kappa.
        return kappa_iso

    @ti.func
    def precompute(self, phis_I, grad_phi_i, I):
        self.anisotropy[I] = self.multiphase_fun.Anisotropy_cubic(grad_phi_i, self.zeta, self.angle)
        self.anisotropy_term[I] = self.multiphase_fun.Anisotropy_derivative(
            grad_phi_i, phis_I, self.zeta, self.angle
        )

    @ti.func
    def modulate_mobility(self, M, I):
        # Off-diagonal only: the diagonal is recomputed downstream.
        for alpha, beta in ti.ndrange(self.phases, self.phases):
            if alpha != beta:
                idx = self.multiphase_fun.mat_to_vec_index(alpha, beta)
                M[alpha, beta] = M[alpha, beta] * (2.0 - self.anisotropy[I][idx])
        return M

    @ti.func
    def func_deriv(self, phis_I, lap_i, phi_index, I):
        return self.multiphase_fun.Functional_derivative_F_phi_aniso(
            phis_I, lap_i, phi_index, self.anisotropy, I
        )

    @ti.func
    def extra_rate_terms(self, grad_phi_i, I, alpha, beta):
        return self.multiphase_fun.Anisotropy_multiphase(
            self.anisotropy, grad_phi_i, self.anisotropy_term, I, alpha
        ) - self.multiphase_fun.Anisotropy_multiphase(
            self.anisotropy, grad_phi_i, self.anisotropy_term, I, beta
        )
