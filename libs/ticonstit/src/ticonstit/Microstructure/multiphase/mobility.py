"""Steinbach-style thermodynamic mobility correction for multiphase KKS.

``MobilityMixin`` supplies ``Mobility_correction`` as a ``@ti.func`` bound to a
``@ti.data_oriented`` consumer (Steinbach 2009, MSMSE 17, 073001).
"""

from __future__ import annotations

import taichi as ti


class MobilityMixin:
    """Mixin contributing ``Mobility_correction`` to ``KKSCouplingPhysics``.

    The consumer must define ``M_ij``, ``n_species``, ``n_phases``,
    ``slope_alpha_i``, ``Tm_pure``, ``D_alpha_ij``, ``eps``,
    ``Mobility_correction_phases_ij`` (per-pair 0/1 toggle),
    ``Driving_force_function(T, c_i, c_i_eq, alpha, beta)`` and the
    ``mat_type_phases`` / ``mat_type_species`` matrix types.
    """

    @ti.func
    def Mobility_correction(self, T, c_i, c_i_eq):
        """Return the (n_phases, n_phases) mobility matrix; the diagonal holds the row sum."""
        M_ij = self.M_ij
        species = self.n_species
        phases = self.n_phases
        slope_alpha_i = self.slope_alpha_i
        Tm_pure = self.Tm_pure
        D_alpha_ij = self.D_alpha_ij
        eps = self.eps
        Mobility_correction_phases_ij = self.Mobility_correction_phases_ij
        M = self.mat_type_phases(0.0)

        for i in range(phases):
            for j in range(i + 1, phases):
                M[i, j] = M_ij[i, j]
                if Mobility_correction_phases_ij[i, j] == 1:
                    D_i = self.mat_type_species(0.0)
                    D_j = self.mat_type_species(0.0)
                    for k, l in ti.ndrange(species, species):
                        D_i[k, l] = D_alpha_ij[k, i * species + l]
                        D_j[k, l] = D_alpha_ij[k, j * species + l]
                    alpha = 0
                    beta = 0
                    D_inv = self.mat_type_species(0.0)
                    if D_i.max() >= D_j.max():
                        alpha = i
                        beta = j
                        D_inv = D_i.inverse()
                    else:
                        alpha = j
                        beta = i
                        D_inv = D_j.inverse()

                    entropy_ij = self.Driving_force_function(T, c_i, c_i_eq, alpha, beta) / (
                        Tm_pure + ti.math.dot(slope_alpha_i[alpha, :], c_i[alpha, :]) - T
                    )
                    M[i, j] = M_ij[i, j] / (
                        1
                        + (
                            (M_ij[i, j] * (eps * ti.pow(ti.math.pi, 2) / 4) * entropy_ij / 8)
                            * ti.math.dot(
                                slope_alpha_i[alpha, :],
                                (D_inv @ (c_i[beta, :] - c_i[alpha, :])),
                            )
                        )
                    )
                    # Clamp keeps the Gauss elimination away from round-off singularity.
                    M[i, j] = ti.math.clamp(M[i, j], 1.0e-7, 1.0e7)
                M[j, i] = M[i, j]

        for i in range(phases):
            M[i, i] = 0.0
            M[i, i] = M[i, :].sum()

        return M
