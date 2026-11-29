"""Dilute-alloy KKS thermodynamics code generator (taichi-free, SymPy only).

``generate(n_phases, n_species)`` derives the KKS equal-potential residual and
Jacobian symbolically and returns ``{filename: taichi_source}`` for
``thermodynamics/generated/``.
"""

from __future__ import annotations

import textwrap

import sympy as sp


def generate(n_phases: int, n_species: int) -> dict[str, str]:
    """Render the dilute-alloy KKS ``chem_class`` Taichi source.

    The emitted class provides ``Newton`` (KKS equal-potential partitioning),
    ``Driving_force`` between phases ``alpha``/``beta`` and ``Energy_density``
    (bulk + gradient + obstacle). Regular-solution dilute free energy, with the last
    phase ``ref = n_phases - 1`` as reference:
    ``f_i = RT/Vm [c ln c + (1-c) ln(1-c) + c ln(c_ref^eq/c_i^eq)
    + (1-c) ln((1-c_ref^eq)/(1-c_i^eq))]``.

    Raises:
        ValueError: if ``n_phases < 2`` or ``n_species < 1``.
    """
    if n_phases < 2:
        raise ValueError(f"n_phases must be >= 2, got {n_phases}")
    if n_species < 1:
        raise ValueError(f"n_species must be >= 1, got {n_species}")

    R, T, Vm, c = sp.symbols("R T Vm c")
    phi_i = sp.symbols(f"phi_:{n_phases}")
    c_phases_species = sp.Matrix(
        n_phases,
        n_species,
        lambda i, j: sp.symbols(f"c_{i}_{j}"),
    )
    c_phases_species_eq = sp.Matrix(
        n_phases,
        n_species,
        lambda i, j: sp.symbols(f"c_eq_{i}_{j}"),
    )

    ref = n_phases - 1
    F_i: list[sp.Expr] = []
    for phase_idx in range(n_phases):
        j = 0  # single-species path
        c_ph = c_phases_species[phase_idx, j]
        c_ph_eq = c_phases_species_eq[phase_idx, j]
        c_ref_eq = c_phases_species_eq[ref, j]
        if phase_idx == ref:
            # Reference phase: no equilibrium-ratio correction term
            f_ph = (R * T / Vm) * (c_ph * sp.log(c_ph) + (1 - c_ph) * sp.log(1 - c_ph))
        else:
            f_ph = (R * T / Vm) * (
                c_ph * sp.log(c_ph)
                + (1 - c_ph) * sp.log(1 - c_ph)
                + c_ph * sp.log(c_ref_eq / c_ph_eq)
                + (1 - c_ph) * sp.log((1 - c_ref_eq) / (1 - c_ph_eq))
            )
        F_i.append(f_ph)

    mu_i_j = sp.Matrix.zeros(n_phases, n_species)
    for i in range(n_phases):
        for j in range(n_species):
            mu_i_j[i, j] = sp.diff(F_i[i], c_phases_species[i, j])

    # Row 0: mixture rule sum_i phi_i c_i_j = c; rows 1..n-1: mu_{i-1,j} = mu_{i,j}.
    R_i_j = sp.Matrix.zeros(n_phases, n_species)
    for j in range(n_species):
        R_i_j[0, j] = sum(phi_i[i] * c_phases_species[i, j] for i in range(n_phases)) - c
    for i in range(1, n_phases):
        for j in range(n_species):
            R_i_j[i, j] = mu_i_j[i - 1, j] - mu_i_j[i, j]

    J_total = sp.Matrix.zeros(n_phases, n_phases * n_species)
    for i in range(n_species):
        variables = c_phases_species[:, i]
        J_total[:, i * n_phases : (i + 1) * n_phases] = sp.Matrix(
            [[sp.diff(f, var) for var in variables] for f in R_i_j[:, i]]
        )

    def _render(expr: sp.Basic, subs: dict[str, str]) -> str:
        """Render a sympy expression as Taichi source (``math.`` -> ``tm.``, symbols -> indices)."""
        s = sp.printing.pycode(expr)
        s = s.replace("ImmutableDenseMatrix", "ti.Matrix")
        # Before the symbol substitutions, so they cannot inject ``math.`` into a name.
        s = s.replace("math.", "tm.")
        for old, new in subs.items():
            s = s.replace(old, new)
        return s

    subs: dict[str, str] = {}
    for i in range(n_phases):
        subs[f"phi_{i}"] = f"phis[{i}]"
        for j in range(n_species):
            subs[f"c_{i}_{j}"] = f"c_i[{i},{j}]"
            subs[f"c_eq_{i}_{j}"] = f"c_i_eq[{i},{j}]"

    r_i_j_str = _render(R_i_j, subs)
    jac_total_str = _render(J_total, subs)
    f_i_str = _render(F_i, subs)
    m_i_j_str = _render(mu_i_j, subs)
    c_i_j_str = _render(c_phases_species, subs)

    # Pre-indent to 20 (8 template + 12 output) so textwrap.dedent strips the common 8.
    newton_update_lines = []
    for i in range(n_phases):
        newton_update_lines.append(f"c_i[{i},j] = c_i[{i},j] - delta_c[{i}]")
        newton_update_lines.append(f"concentrations_vector[{i}] = c_i[{i},j]")
    newton_update_block = textwrap.indent("\n".join(newton_update_lines), " " * 20)

    header = textwrap.dedent(
        f"""\
        # AUTO-GENERATED — DO NOT EDIT
        # Regenerate via tools/regenerate_thermodynamics.py
        # Generator : ticonstit.Microstructure.thermodynamics.generators.dilute.generate
        # Args      : n_phases={n_phases}, n_species={n_species}
        import taichi as ti
        from taichi import math as tm
        import sys


        @ti.data_oriented
        class chem_class:
            def __init__(
                self,
                nphases,
                nspecies,
                R,
                Vm,
                k_ij,
                omega_ij,
                tol_norm,
                max_iter,
                tol_res,
                dtype,
            ):
                self.nphases = nphases
                self.nspecies = nspecies
                self.dtype = dtype
                self.R = R
                self.Vm = Vm
                self.k_ij = k_ij
                self.omega_ij = omega_ij
                self.max_iter = max_iter
                self.tol_norm = tol_norm
                self.tol_res = tol_res
                self.vec_type = ti.types.vector(nphases, dtype)
                self.mat_type = ti.types.matrix(nphases, nphases, dtype)

            @ti.func
            def Newton(self, T, c, phis, c_i_eq, c_i, j):
                R, Vm, max_iter, tol_norm, tol_res = ti.static(
                    self.R, self.Vm, self.max_iter, self.tol_norm, self.tol_res
                )
                concentrations_vector = self.vec_type(0)
                stepper = 0
                conv = True
                while stepper < max_iter and conv:
                    R_i_j = {r_i_j_str}
                    F = self.vec_type(R_i_j[:, j])
                    jacobian_total = {jac_total_str}
                    J = self.mat_type(0)
                    for row in range(self.nphases):
                        for col in range(self.nphases):
                            J[row, col] = jacobian_total[row, j * self.nphases + col]
                    J_inv = J.inverse()
                    delta_c = J_inv @ F
{newton_update_block}
                    conv = F.norm() > tol_norm and ti.abs(F).max() > tol_res
                    stepper += 1
                return concentrations_vector

            @ti.func
            def Driving_force(self, T, c_i, c_i_eq, alpha, beta):
                R, Vm = ti.static(self.R, self.Vm)
                F = ti.Vector({f_i_str})
                mu = {m_i_j_str}
                conc = {c_i_j_str}
                return -(
                    F[beta]
                    - F[alpha]
                    - (
                        tm.dot(mu[beta, :], conc[beta, :])
                        - tm.dot(mu[alpha, :], conc[alpha, :])
                    )
                )

            @ti.func
            def Energy_density(self, T, phis, grad_phi_i, c_i, c_i_eq):
                R, Vm, k_ij, O_ij = self.R, self.Vm, self.k_ij, self.omega_ij
                F = ti.Vector({f_i_str})
                f_chem = 0.0
                f_grad = 0.0
                f_ob = 0.0
                for alpha in ti.static(range(self.nphases)):
                    f_chem += phis[alpha] * F[alpha]
                    for beta in ti.static(range(alpha + 1, self.nphases)):
                        f_grad -= k_ij[alpha, beta] * tm.dot(
                            grad_phi_i[alpha, :], grad_phi_i[beta, :]
                        )
                        f_ob += O_ij[alpha, beta] * phis[alpha] * phis[beta]
                energy_density = f_chem + f_grad + f_ob
                return energy_density
        """
    )

    filename = f"dilute_{n_phases}phase_{n_species}species.py"
    return {filename: header}
