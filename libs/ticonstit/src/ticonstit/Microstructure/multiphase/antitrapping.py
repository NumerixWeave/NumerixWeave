"""Pairwise anti-trapping current for KKS-type multiphase couplings (``AntitrappingMixin``).

Mixin for a ``@ti.data_oriented`` consumer, which must populate the attributes
listed on the class.
"""

from __future__ import annotations

import taichi as ti


class AntitrappingMixin:
    """Mixin contributing ``Antitrapping`` to ``KKSCouplingPhysics``.

    Requires ``eps`` (interface width), ``n_species``, ``n_phases``,
    ``Antitrapping_correction_phases_ij`` (pair toggle), ``D_alpha_ij``
    (per-phase diffusion blocks, ``(species, phases*species)``),
    ``mat_type_species`` and ``mat_type_species_dims``.
    """

    @ti.func
    def Antitrapping(self, phis, c_i, phis_rates, grad_phi_i):
        """Anti-trapping current, ``(species, dims)``; ``c_i`` is ``(phases, species)``, ``grad_phi_i`` ``(phases, dims)``.

        The pair weight ``sqrt(phi_i * phi_j)`` clamps the product at 0, so a -ulp
        phase fraction gives a zero pair contribution, not NaN.
        """
        eps = self.eps
        species = self.n_species
        phases = self.n_phases
        Antitrapping_correction_phases_ij = self.Antitrapping_correction_phases_ij
        D_alpha_ij = self.D_alpha_ij

        antitrapping = self.mat_type_species_dims(0.0)
        for i in range(phases):
            for j in range(i + 1, phases):
                if Antitrapping_correction_phases_ij[i, j] == 1:
                    D_i = self.mat_type_species(0.0)
                    D_j = self.mat_type_species(0.0)
                    for k, l in ti.ndrange(species, species):
                        D_i[k, l] = D_alpha_ij[k, i * species + l]
                        D_j[k, l] = D_alpha_ij[k, j * species + l]
                    beta = 0
                    beta = j if D_i.max() >= D_j.max() else i

                    for s in range(species):
                        antitrapping[s, :] += (
                            (ti.math.pi * eps / 4)
                            * ti.math.sqrt(ti.max(phis[i] * phis[j], 0.0))
                            * (c_i[i, s] - c_i[j, s])
                            * ((D_i[s, s] - D_j[s, s]) / (D_i[s, s] + D_j[s, s]))
                            * phis_rates[beta]
                            * grad_phi_i[beta, :]
                            / (grad_phi_i[beta, :].norm(1.0e-15))
                        )
        return antitrapping
