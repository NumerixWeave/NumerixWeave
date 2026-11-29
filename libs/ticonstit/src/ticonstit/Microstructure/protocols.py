"""Microstructure phase-field model protocols.

Axes: arity, conservation (Allen-Cahn / Cahn-Hilliard), concentration coupling
(KKS partition) and an injected ``AnisotropyKernel``; concrete models mix them in.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class PFModelBase(Protocol):
    """Universal surface every microstructure-PF model exposes."""

    dtype: type
    n_phases: int

    def free_energy(self, phis, c_i, T): ...
    def gibbs_simplex_project(self, phis, M): ...


@runtime_checkable
class NonConservedPFModel(PFModelBase, Protocol):
    """Allen-Cahn family — phi evolves via functional derivative."""

    def functional_derivative_F_phi(self, phis, lap_i, phase_idx): ...


@runtime_checkable
class ConservedPFModel(PFModelBase, Protocol):
    """Cahn-Hilliard family — phi evolves via div(M*grad(mu))."""

    def chemical_potential(self, phis, c_i, T): ...


@runtime_checkable
class MultiphaseNonConservedPF(NonConservedPFModel, Protocol):
    """N-phase Allen-Cahn: N >= 2 order parameters with simplex constraint."""

    def driving_force(self, phis, c_i, T): ...


@runtime_checkable
class BinaryNonConservedPF(NonConservedPFModel, Protocol):
    """Single order-parameter Allen-Cahn (e.g. WBM with binary alloy)."""

    ...


@runtime_checkable
class ConcentrationCouplingMixin(Protocol):
    """Phase-resolved concentrations with partition equilibrium (KKS-style)."""

    def partition_concentrations(self, phis, c, T): ...
    def equilibrium_concentration(self, T): ...
    def mobility_correction(self, T, c_i, c_eq): ...
    def antitrapping(self, phis, c_i, phis_rates, grad_phi_i): ...


@runtime_checkable
class AnisotropyKernel(Protocol):
    """Orientation-dependent gradient-energy coefficient kernel."""

    def kappa(self, grad_phi_i, kappa_iso): ...
