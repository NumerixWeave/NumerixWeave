"""Taichi-free protocol taxonomy for tipf phase-field models, plus :class:`ExplicitFDStepPlan`.

Axes: arity (binary / N-phase), conservation (Allen-Cahn ``NonConservedPFModel`` vs
Cahn-Hilliard ``ConservedPFModel``), concentration coupling (``ConcentrationCouplingMixin``),
anisotropy and mechanical driving force. The protocols type only the Python orchestration
surface; ``runtime_checkable`` checks names, never ``@ti.func`` numerics.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ExplicitFDStepPlan:
    """Model-owned kernel stages for one explicit FD step.

    The strategy owns synchronization and boundary write-back. Strategies fetch the plan
    once at construction and reuse it, so a model must not vary it over time.
    """

    pre_advance: tuple[Callable[[], None], ...]
    advance: Callable[[], None]
    post_advance: tuple[Callable[[], None], ...] = ()


@runtime_checkable
class PFModelBase(Protocol):
    """Universal surface every microstructure-PF model exposes."""

    dtype: type
    n_phases: int

    def free_energy(self, phis, c_i, T): ...
    def gibbs_simplex_project(self, phis, M): ...
    def boundary_state_fields(self) -> Mapping[str, object]:
        """Return the physical state fields addressable by boundary conditions."""

        ...


@runtime_checkable
class ExplicitFDStepModel(PFModelBase, Protocol):
    """Runtime step surface consumed by explicit and implicit FD strategies."""

    n_species: int

    def explicit_fd_step_plan(self) -> ExplicitFDStepPlan: ...


@runtime_checkable
class ExplicitConcentrationModel(Protocol):
    """Models whose concentration update stays explicit inside an implicit-φ step.

    ``dt_c`` is the forward-Euler stability limit of that update; the FD strategies refuse
    ``model.dt > dt_c`` and call ``nonfinite_state_fields()`` after every step, raising on a
    non-empty result (names in the order the step computes them). See issue #977.
    """

    @property
    def dt_c(self) -> float: ...

    def nonfinite_state_fields(self) -> tuple[str, ...]: ...


@runtime_checkable
class ImplicitPhiRateModel(Protocol):
    """Models whose phi-rate stage can be evaluated with a frozen activity gate and a lagged prefactor.

    ``ImplicitFDStrategy`` calls ``freeze_phi_gate()`` at step start (on ``phi^n``) and swaps
    ``compute_phi_rate`` in the step plan for ``phi_rate_stage(...)``; both flags off must
    reproduce ``compute_phi_rate`` exactly. See issue #977 item 6.
    """

    def freeze_phi_gate(self) -> None: ...
    def phi_rate_stage(
        self, *, frozen_gate: bool, lagged_prefactor: bool
    ) -> Callable[[], None]: ...


@runtime_checkable
class NonConservedPFModel(PFModelBase, Protocol):
    """Allen-Cahn family: φ relaxes along ``-δF/δφ`` without a conservation constraint."""

    def functional_derivative_F_phi(self, phis, lap_i, phase_idx): ...


@runtime_checkable
class ConservedPFModel(PFModelBase, Protocol):
    """Cahn-Hilliard family: φ evolves by ``∇·(M ∇μ)``; protocol only, no implementation."""

    def chemical_potential(self, phis, c_i, T): ...


@runtime_checkable
class MultiphaseNonConservedPF(NonConservedPFModel, Protocol):
    """N-phase Allen-Cahn: N >= 2 order parameters with simplex constraint."""

    def driving_force(self, phis, c_i, T): ...


@runtime_checkable
class BinaryNonConservedPF(NonConservedPFModel, Protocol):
    """Single order-parameter Allen-Cahn; an arity marker with no extra members."""

    ...


@runtime_checkable
class ConcentrationCouplingMixin(Protocol):
    """Models with phase-resolved concentrations ``c_i`` in partition equilibrium.

    KKS (per-cell common-tangent Newton) is the implementation; a grand-potential model
    would satisfy the same protocol.
    """

    def partition_concentrations(self, phis, c, T): ...
    def equilibrium_concentration(self, T): ...
    def mobility_correction(self, T, c_i, c_eq): ...
    def antitrapping(self, phis, c_i, phis_rates, grad_phi_i): ...


@runtime_checkable
class AnisotropyKernel(Protocol):
    """Orientation-dependent gradient-energy coefficient.

    ``KKSModel`` consumes the richer ABC ``ticonstit.Microstructure.anisotropy.base.AnisotropyKernel``,
    not this minimal protocol.
    """

    def kappa(self, grad_phi_i, kappa_iso): ...


class IsotropicAnisotropy:
    """Default :class:`AnisotropyKernel`: returns ``kappa_iso`` unchanged."""

    def kappa(self, grad_phi_i, kappa_iso):
        return kappa_iso


@runtime_checkable
class MechanicalDrivingForce(Protocol):
    """Elastic driving-force contribution added to the chemical driving force.

    ``delta_f(a, b)`` returns a Taichi field on the model's node grid
    (``round(domain_i / space_step + 1)`` per axis), added for transforming ``phase_b``
    toward ``phase_a``. Providers should keep ``delta_f(a, b) == -delta_f(b, a)`` so the
    sum-of-phases constraint gains no source; binary Allen-Cahn reads only ``(1, 0)``.
    """

    version: str
    description: str

    def delta_f(self, phase_a: int, phase_b: int): ...
