"""``KKSMultiphase``: N-phase Allen-Cahn with KKS concentration partitioning (Kim-Kim-Suzuki 1999).

Per-point operations only — no field storage, ``dt`` or time loop; :meth:`phi_rate`
returns a rate the caller multiplies by ``dt``. Physics is delegated to
:class:`KKSCouplingPhysics`.
"""

from __future__ import annotations

from typing import Any

from ticonstit.Microstructure.multiphase.kks_coupling import KKSCouplingPhysics


class KKSMultiphase:
    """N-phase Allen-Cahn model with KKS coupling; thin per-point delegation to ``coupling``.

    Satisfies ``MultiphaseNonConservedPF`` and ``ConcentrationCouplingMixin``.
    """

    dtype: type
    n_phases: int

    def __init__(self, coupling: KKSCouplingPhysics) -> None:
        self.coupling = coupling
        self.dtype = coupling.dtype
        self.n_phases = coupling.n_phases

    def free_energy(self, phis: Any, c_i: Any, T: Any) -> Any:
        """Free-energy density at a point, gradient term omitted; ``c_i`` is ``(phases, species)``."""
        c_i_eq = self.coupling.Equilibrium_concentration(T)
        # Zero gradient keeps this per-point; callers needing the gradient term
        # call ``coupling.Energy_density`` with their own ``grad_phi_i``.
        zero_grad = self.coupling.phases_species_matrix_type(0.0)
        return self.coupling.Energy_density(T, phis, zero_grad, c_i, c_i_eq)

    def gibbs_simplex_project(self, phis: Any, M: Any) -> Any:
        """Project ``phis`` onto the Gibbs simplex with mobility weight ``M``."""
        return self.coupling.M_weighted_gibbs_simplex_multiphase(phis, M)

    def functional_derivative_F_phi(self, phis: Any, lap_i: Any, phase_idx: Any) -> Any:
        """Functional derivative ``dF/dphi_alpha`` at a point."""
        return self.coupling.Functional_derivative_F_phi(phis, lap_i, phase_idx)

    def driving_force(self, phis: Any, c_i: Any, T: Any) -> Any:
        """Driving force ``Delta_f`` for the (0, 1) pair; ``phis`` is unused in the dilute form."""
        c_i_eq = self.coupling.Equilibrium_concentration(T)
        # The protocol carries no pair indices; other pairs go through coupling.Driving_force.
        return self.coupling.Driving_force(T, c_i, c_i_eq, 0, 1)

    def partition_concentrations(self, phis: Any, c: Any, T: Any) -> Any:
        """KKS partitioning Newton solve at a point, for species 0 (binary dilute)."""
        c_i_eq = self.coupling.Equilibrium_concentration(T)
        c_i_init = self.coupling.phases_species_matrix_type(0.0)
        return self.coupling.Newton(T, c, phis, c_i_eq, c_i_init, 0)

    def equilibrium_concentration(self, T: Any) -> Any:
        """Per-phase equilibrium concentrations at temperature ``T``."""
        return self.coupling.Equilibrium_concentration(T)

    def mobility_correction(self, T: Any, c_i: Any, c_eq: Any) -> Any:
        """Steinbach mobility correction at a point."""
        return self.coupling.Mobility_correction(T, c_i, c_eq)

    def antitrapping(self, phis: Any, c_i: Any, phis_rates: Any, grad_phi_i: Any) -> Any:
        """Anti-trapping current at a point."""
        return self.coupling.Antitrapping(phis, c_i, phis_rates, grad_phi_i)

    def phi_rate(
        self,
        phis: Any,
        lap_i: Any,
        c_i: Any,
        T: Any,
        M: Any,
        alpha: int,
        beta: int,
    ) -> Any:
        """Pairwise ``(alpha, beta)`` contribution to ``dphi_alpha/dt`` (no ``dt`` applied).

        ``M`` is the mobility matrix, already corrected / anisotropy-modulated by the caller.
        """
        c_i_eq = self.coupling.Equilibrium_concentration(T)
        df_alpha = self.coupling.Functional_derivative_F_phi(phis, lap_i, alpha)
        df_beta = self.coupling.Functional_derivative_F_phi(phis, lap_i, beta)
        prefactor = self.coupling.prefactor(phis[alpha], phis[beta])
        dforce = self.coupling.Driving_force(T, c_i, c_i_eq, alpha, beta)
        eps = self.coupling.eps
        n_phases = self.coupling.n_phases
        return (-M[alpha, beta] / (n_phases * eps)) * ((df_alpha - df_beta) + prefactor * dforce)


__all__ = ["KKSMultiphase"]
