"""``AnisotropyKernel``: strategy contract for orientation-dependent gradient energy.

Only ``kappa`` is required; the other hooks default to identity / no-op.
Concrete ``@ti.func`` overrides must stay unannotated (Taichi rejects ``Any``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import taichi as ti

if TYPE_CHECKING:  # pragma: no cover — typing-only import
    from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics


@ti.data_oriented
class AnisotropyKernel(ABC):
    """Abstract base for anisotropy strategies injected into a multiphase model."""

    @abstractmethod
    def kappa(self, grad_phi_i: Any, kappa_iso: Any) -> Any:
        """Return the modulated gradient coefficient; ``grad_phi_i`` has shape ``(phases, dims)``."""
        raise NotImplementedError

    def bind(  # noqa: B027 (documented optional hook: the default is a deliberate no-op, and subclasses opt in)
        self,
        grid_size: tuple[int, ...],
        dims: int,
        phases: int,
        dtype,
        multiphase_fun: KKSCouplingPhysics,
    ) -> None:
        """Allocate per-cell state once the grid size is known; default no-op."""

    @ti.func  # noqa: B027 (documented optional hook: the default is a deliberate no-op, and subclasses opt in)
    def precompute(self, phis_I, grad_phi_i, I):
        """Per-cell precomputation at the top of ``compute_primary_terms``; default no-op."""

    @ti.func
    def modulate_mobility(self, M, I):
        """Mutate the mobility matrix ``M`` in-place if needed and return it."""
        return M

    @ti.func
    def func_deriv(self, phis_I, lap_i, phi_index, I):
        """Anisotropy-augmented functional derivative; unused (0.0) on the isotropic branch."""
        return 0.0

    @ti.func
    def extra_rate_terms(self, grad_phi_i, I, alpha, beta):
        """Extra additive phi-rate term for the (alpha, beta) pair; default zero."""
        return 0.0
