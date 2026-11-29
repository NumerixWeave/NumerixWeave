"""Projection of multiphase volume fractions back onto the simplex ``{phi_i >= 0, sum phi_i = 1}``.

``M_weighted_gibbs_simplex_3phases`` is the closed-form 3-phase projection;
``GibbsSimplexMixin.M_weighted_gibbs_simplex_multiphase`` is the N-phase
active-set version.
"""

from __future__ import annotations

import taichi as ti


@ti.func
def M_weighted_gibbs_simplex_3phases(phi_a, phi_b, phi_c, Mab, Mac, Mbc):
    """Redistribute a negative fraction onto the others in proportion to pair mobilities, then normalise."""
    violations = 0
    if phi_a < 0.0 or phi_b < 0.0 or phi_c < 0.0:
        violations += 1
    while violations > 0:
        violations = 0
        if phi_a < 0.0:
            if phi_b <= 0.0:
                phi_a = 0.0
                phi_b = 0.0
                phi_c = 1.0
            elif phi_c <= 0.0:
                phi_a = 0.0
                phi_b = 1.0
                phi_c = 0.0
            else:
                phi_b = phi_b + (Mab / (Mab + Mac)) * phi_a
                phi_c = phi_c + (Mac / (Mab + Mac)) * phi_a
                phi_a = 0.0
        elif phi_b < 0.0:
            if phi_c <= 0.0:
                phi_a = 1.0
                phi_b = 0.0
                phi_c = 0.0
            else:
                phi_a = phi_a + (Mab / (Mab + Mbc)) * phi_b
                phi_c = phi_c + (Mbc / (Mab + Mbc)) * phi_b
                phi_b = 0.0
        elif phi_c < 0.0:
            phi_a = phi_a + (Mac / (Mac + Mbc)) * phi_c
            phi_b = phi_b + (Mbc / (Mac + Mbc)) * phi_c
            phi_c = 0.0
        if phi_a < 0.0 or phi_b < 0.0 or phi_c < 0.0:
            violations += 1
    sum_phi = phi_a + phi_b + phi_c
    phi_a = phi_a / sum_phi
    phi_b = phi_b / sum_phi
    phi_c = phi_c / sum_phi
    return phi_a, phi_b, phi_c


class GibbsSimplexMixin:
    """N-phase simplex projection; requires ``n_phases``, ``vec_type_int`` and ``vec_type``."""

    @ti.func
    def prefactor(self, phi1, phi2):
        """Pairwise prefactor ``(8*nu/pi)*(phi1+phi2)*sqrt(phi1*phi2)``.

        The product is clamped at 0 so a -ulp phase fraction gives 0, not NaN.
        """
        nu = self.n_phases
        return (8 * nu / ti.math.pi) * (phi1 + phi2) * ti.math.sqrt(ti.max(phi1 * phi2, 0.0))

    @ti.func
    def M_weighted_gibbs_simplex_multiphase(self, phis_in, M_in):
        """Project ``phis_in`` onto the simplex by repeated mobility-weighted active-set solves.

        ``M_in`` off-diagonals are negated first: its row-sum sign convention is
        opposite to what the solve expects.
        """
        phases = self.n_phases
        phis = phis_in
        M = M_in
        # Enumerate off-diagonal pairs directly to avoid a divergent i != j branch.
        for pair in range(phases * (phases - 1)):
            i = pair // (phases - 1)
            j = pair % (phases - 1)
            j += ti.cast(j >= i, ti.i32)
            M[i, j] *= -1

        violations = 1
        while violations > 0:
            violations = 0
            active_indices = self.vec_type_int(0)
            non_violations = 0
            corrected_indices = self.vec_type_int(0)
            multipliers = self.vec_type(0)
            minus_phis = self.vec_type(0)
            for i in range(phases):
                minus_phis[i] = -phis[i]
            for i in range(phases):
                if phis[i] <= 0.0:
                    active_indices[violations] = i
                    violations += 1
                else:
                    corrected_indices[non_violations] = i
                    non_violations += 1

            multipliers = self.gauss_elimination(
                M, minus_phis, multipliers, active_indices, violations
            )
            for i_mp in range(non_violations):
                i = corrected_indices[i_mp]
                for j_mp in range(violations):
                    j = active_indices[j_mp]
                    phis[i] += M[i, j] * multipliers[j]
                    phis[j] = 0.0
            violations = 0
            for i in range(phases):
                if phis[i] < 0.0:
                    violations += 1

        norm_phis = phis / phis.sum()
        phis = norm_phis
        return phis

    @ti.func
    def gauss_elimination(self, A_in, b_in, x_in, active_indices, violations):
        """Gauss elimination with partial pivoting on the active (violating) sub-system."""
        A = A_in
        b = b_in
        x = x_in
        for l in range(violations):
            k = active_indices[l]
            max_row = k
            for i_mp in range(l + 1, violations):
                i = active_indices[i_mp]
                if abs(A[i, k]) > abs(A[max_row, k]):
                    max_row = i
            for j_mp in range(violations):
                j = active_indices[j_mp]
                A[k, j], A[max_row, j] = A[max_row, j], A[k, j]
            b[k], b[max_row] = b[max_row], b[k]

            for i_mp in range(l + 1, violations):
                i = active_indices[i_mp]
                factor = A[i, k] / A[k, k]
                A[i, k] = 0.0
                for j_mp in range(l + 1, violations):
                    j = active_indices[j_mp]
                    A[i, j] -= factor * A[k, j]
                b[i] -= factor * b[k]

        for i_mp in range(violations):
            i = violations - 1 - i_mp
            idx = active_indices[i]
            sum_ax = 0.0
            for j_mp in range(i + 1, violations):
                j = active_indices[j_mp]
                sum_ax += A[idx, j] * x[j]
            x[idx] = (b[idx] - sum_ax) / A[idx, idx]
        return x

    @ti.func
    def M_weighted_gibbs_simplex_3phases(self, phi_a, phi_b, phi_c, Mab, Mac, Mbc):
        """Instance-bound alias of the module-level 3-phase projection."""
        return M_weighted_gibbs_simplex_3phases(phi_a, phi_b, phi_c, Mab, Mac, Mbc)
