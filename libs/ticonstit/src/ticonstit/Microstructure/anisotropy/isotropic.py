"""``IsotropicAnisotropy``: identity anisotropy kernel (zero runtime cost under ``ti.static`` dispatch)."""

from __future__ import annotations

import taichi as ti

from ticonstit.Microstructure.anisotropy.base import AnisotropyKernel


@ti.data_oriented
class IsotropicAnisotropy(AnisotropyKernel):
    """Identity kernel: ``kappa`` is passed through and every hook is a no-op."""

    def __init__(self) -> None:
        pass

    @ti.func
    def kappa(self, grad_phi_i, kappa_iso):  # Taichi @ti.func — no type hints
        return kappa_iso
