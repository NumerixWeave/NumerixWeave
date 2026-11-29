"""``KKSCouplingPhysics``: point-wise KKS multiphase coupling physics.

Equilibrium concentrations, KKS partitioning Newton solve, driving force, free
energy, functional derivatives and cubic-anisotropy helpers, plus the mobility,
anti-trapping and simplex mixins. ``gradient`` / ``divergence`` are injected
``@ti.func`` callables (INV-DG-1).
"""

from __future__ import annotations

import taichi as ti
from taichi import math as tm

from ticonstit.Microstructure.multiphase.antitrapping import AntitrappingMixin
from ticonstit.Microstructure.multiphase.gibbs_simplex import GibbsSimplexMixin
from ticonstit.Microstructure.multiphase.mobility import MobilityMixin


@ti.data_oriented
class KKSCouplingPhysics(AntitrappingMixin, MobilityMixin, GibbsSimplexMixin):
    """Multiphase KKS coupling physics with injected grid callables.

    Args:
        Driving_force_function: ``@ti.func (T, c_i, c_i_eq, alpha, beta) -> scalar``
            used by ``Mobility_correction``; ``None`` selects :meth:`Driving_force`.
        gradient: ``@ti.func (field, I, i) -> vector``.
        divergence: ``@ti.func (field, I, i) -> scalar``.
        omega_ij: multi-obstacle barrier matrix.
        Mobility_correction_phases_ij, Antitrapping_correction_phases_ij: per-pair 0/1 toggles.
        R, Vm, max_iter, tol_norm, tol_res: dimensionless gas constant, molar volume
            and Newton controls; needed only by the built-in binary-dilute
            3-phase / 1-species :meth:`Driving_force`, :meth:`Newton`, :meth:`Energy_density`.

    Attributes:
        newton_nonconverged: 0-D ``i32`` counter, incremented once per :meth:`Newton` call
            that ends without meeting the tolerances (iteration cap, non-finite residual, or
            no in-bounds step). Read it with :meth:`newton_nonconverged_count`; it only grows
            until :meth:`reset_newton_nonconverged`.
    """

    def __init__(
        self,
        Driving_force_function,
        gradient,
        divergence,
        nphases: int,
        n_species: int,
        k_ij,
        omega_ij,
        M_ij,
        D_alpha_ij,
        slope_alpha_i,
        Tm_pure: float,
        eps: float,
        Mobility_correction_phases_ij,
        Antitrapping_correction_phases_ij,
        dims: int,
        dtype,
        R: float = 0.0,
        Vm: float = 0.0,
        max_iter: int = 0,
        tol_norm: float = 0.0,
        tol_res: float = 0.0,
    ) -> None:
        self.n_phases = nphases
        self.n_species = n_species
        self.k_ij = k_ij
        self.omega_ij = omega_ij
        self.M_ij = M_ij
        self.dtype = dtype
        self.Driving_force_function = (
            Driving_force_function if Driving_force_function is not None else self.Driving_force
        )
        self.gradient = gradient
        self.divergence = divergence
        self.slope_alpha_i = slope_alpha_i
        self.Tm_pure = Tm_pure
        self.eps = eps
        self.D_alpha_ij = D_alpha_ij
        self.Mobility_correction_phases_ij = Mobility_correction_phases_ij
        self.Antitrapping_correction_phases_ij = Antitrapping_correction_phases_ij
        self.dims = dims

        self.R = R
        self.Vm = Vm
        self.max_iter = max_iter
        self.tol_norm = tol_norm
        self.tol_res = tol_res

        self.vec_type_int = ti.types.vector(nphases, ti.i32)
        self.vec_type = ti.types.vector(nphases, dtype)
        self.vec_type_dims = ti.types.vector(dims, dtype)
        perwise = self.n_phases * (self.n_phases - 1)
        self.vec_type_perwise = ti.types.vector(perwise, dtype)
        self.mat_type_perwise = ti.types.matrix(perwise, dims, dtype)
        self.mat_type_dims = ti.types.matrix(dims, dims, dtype)
        self.mat_type_species = ti.types.matrix(n_species, n_species, dtype)
        self.phases_species_matrix_type = ti.types.matrix(nphases, n_species, dtype)
        self.mat_type_phases = ti.types.matrix(nphases, nphases, dtype)
        self.mat_type_species_dims = ti.types.matrix(n_species, dims, dtype)

        # Phase concentrations stay in [bound, 1 - bound], where every log term is finite
        # (1 - 1e-12 would round to 1 in f32).
        self.partition_bound = 1.0e-12 if dtype == ti.f64 else 1.0e-6
        self.newton_nonconverged = ti.field(ti.i32, shape=())

    def newton_nonconverged_count(self) -> int:
        """Number of :meth:`Newton` calls that did not converge since the last reset."""
        return int(self.newton_nonconverged[None])

    def reset_newton_nonconverged(self) -> None:
        """Zero the :attr:`newton_nonconverged` counter."""
        self.newton_nonconverged[None] = 0

    @ti.func
    def _is_finite(self, x):
        """Exponent-bit finiteness test: unlike ``x == x`` it survives fast-math."""
        finite = True
        if ti.static(self.dtype == ti.f64):
            finite = (ti.bit_cast(ti.cast(x, ti.f64), ti.u64) >> 52) & 0x7FF != 0x7FF
        else:
            finite = (ti.bit_cast(ti.cast(x, ti.f32), ti.u32) >> 23) & 0xFF != 0xFF
        return finite

    @ti.func
    def _in_partition_bounds(self, x):
        lo = ti.static(self.partition_bound)
        hi = ti.static(1.0 - self.partition_bound)
        inside = True
        for k in ti.static(range(self.n_phases)):
            inside = inside and x[k] >= lo and x[k] <= hi
        return inside

    @ti.func
    def Equilibrium_concentration(self, T):
        """Pointwise equilibrium-concentration matrix at temperature ``T``."""
        phases = self.n_phases
        species = self.n_species
        slope_alpha_i = self.slope_alpha_i
        Tm_pure = self.Tm_pure
        c_i_eq = self.phases_species_matrix_type(0)
        for i, j in ti.ndrange(phases, species):
            c_i_eq[i, j] = (T - Tm_pure) / slope_alpha_i[i, j]
        return c_i_eq

    @ti.func
    def Functional_derivative_F_phi(self, phis, lap_i, phi_index):
        """Isotropic per-phase functional derivative of the free energy."""
        omega_ij = self.omega_ij
        k_ij = self.k_ij
        nu = self.n_phases
        func_deriv = 0.0
        for j in range(nu):
            cond = phi_index == j
            func_deriv += ti.select(
                cond,
                0,
                (omega_ij[phi_index, j] * phis[j] + k_ij[phi_index, j] * lap_i[j]),
            )
        return func_deriv

    @ti.func
    def Newton(self, T, c, phis, c_i_eq, c_i, j):
        """KKS partitioning Newton solve for the binary-dilute 3-phase case.

        Bounded Newton: the seed is clamped into ``[b, 1 - b]`` (``b`` =
        :attr:`partition_bound`) and a step that would leave that box is halved until it
        stays inside, so every ``log(c)`` / ``log(1 - c)`` is finite. A full step that
        stays inside is taken unchanged, bit for bit. A call that ends unconverged (the
        iteration cap, a non-finite residual, or no in-bounds step after the halvings)
        increments :attr:`newton_nonconverged`; see issue #977.
        """
        R, Vm, max_iter, tol_norm, tol_res = ti.static(
            self.R, self.Vm, self.max_iter, self.tol_norm, self.tol_res
        )
        lo = ti.static(self.partition_bound)
        hi = ti.static(1.0 - self.partition_bound)
        for k in ti.static(range(self.n_phases)):
            c_i[k, j] = ti.min(ti.max(c_i[k, j], lo), hi)
        concentrations_vector = self.vec_type(0)
        stepper = 0
        conv = True
        failed = False
        while stepper < max_iter and conv:
            R_i_j = ti.Matrix(
                [
                    [-c + c_i[0, 0] * phis[0] + c_i[1, 0] * phis[1] + c_i[2, 0] * phis[2]],
                    [
                        R
                        * T
                        * (
                            tm.log(c_i[0, 0])
                            + tm.log(c_i_eq[2, 0] / c_i_eq[0, 0])
                            - tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[0, 0]))
                            - tm.log(1 - c_i[0, 0])
                        )
                        / Vm
                        - R
                        * T
                        * (
                            tm.log(c_i[1, 0])
                            + tm.log(c_i_eq[2, 0] / c_i_eq[1, 0])
                            - tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[1, 0]))
                            - tm.log(1 - c_i[1, 0])
                        )
                        / Vm
                    ],
                    [
                        -R * T * (tm.log(c_i[2, 0]) - tm.log(1 - c_i[2, 0])) / Vm
                        + R
                        * T
                        * (
                            tm.log(c_i[1, 0])
                            + tm.log(c_i_eq[2, 0] / c_i_eq[1, 0])
                            - tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[1, 0]))
                            - tm.log(1 - c_i[1, 0])
                        )
                        / Vm
                    ],
                ]
            )
            F = self.vec_type(R_i_j[:, j])
            jacobian_total = ti.Matrix(
                [
                    [phis[0], phis[1], phis[2]],
                    [
                        R * T * (1 / (1 - c_i[0, 0]) + 1 / c_i[0, 0]) / Vm,
                        -R * T * (1 / (1 - c_i[1, 0]) + 1 / c_i[1, 0]) / Vm,
                        0,
                    ],
                    [
                        0,
                        R * T * (1 / (1 - c_i[1, 0]) + 1 / c_i[1, 0]) / Vm,
                        -R * T * (1 / (1 - c_i[2, 0]) + 1 / c_i[2, 0]) / Vm,
                    ],
                ]
            )
            J = self.mat_type_phases(0)
            for row in range(self.n_phases):
                for col in range(self.n_phases):
                    J[row, col] = jacobian_total[row, j * self.n_phases + col]
            J_inv = J.inverse()
            delta_c = J_inv @ F
            trial = self.vec_type(0)
            for k in ti.static(range(self.n_phases)):
                trial[k] = c_i[k, j] - delta_c[k]
            # Halving keeps the direction; past 2**-60 a step still leaving the box points out of it.
            halvings = 0
            while not self._in_partition_bounds(trial) and halvings < 60:
                delta_c *= 0.5
                for k in ti.static(range(self.n_phases)):
                    trial[k] = c_i[k, j] - delta_c[k]
                halvings += 1
            if not self._in_partition_bounds(trial):
                failed = True
                for k in ti.static(range(self.n_phases)):
                    trial[k] = c_i[k, j]
            for k in ti.static(range(self.n_phases)):
                c_i[k, j] = trial[k]
                concentrations_vector[k] = trial[k]
            F_norm = F.norm()
            conv = F_norm > tol_norm and ti.abs(F).max() > tol_res
            if not self._is_finite(F_norm):
                failed = True
            if failed:
                conv = False
            stepper += 1
        # Still above tolerance after max_iter steps counts as non-convergence too.
        if failed or conv:
            ti.atomic_add(self.newton_nonconverged[None], 1)
        return concentrations_vector

    @ti.func
    def partition_slope(self, phis, c_i):
        """``k_alpha = dc_alpha/dc`` of the binary-dilute KKS partition (species 0).

        Equal chemical potentials give ``dc_alpha/dmu = c_alpha (1 - c_alpha) Vm/(RT)`` for
        every phase, and ``sum_alpha phis[alpha] c_alpha = c`` fixes the common factor, so
        ``k_alpha = w_alpha / sum_beta phis[beta] w_beta`` with ``w_alpha = c_alpha (1 - c_alpha)``
        and ``sum_alpha phis[alpha] k_alpha = 1``. The denominator is floored at 1e-300 so an
        all-saturated cell gives finite slopes. Consumers build an effective diffusivity
        ``sum_alpha phis[alpha] D_alpha k_alpha <= max D_alpha`` from it (issue #977).
        """
        w = self.vec_type(0)
        denom = ti.cast(0.0, self.dtype)
        for a in ti.static(range(self.n_phases)):
            w[a] = c_i[a, 0] * (1 - c_i[a, 0])
            denom += phis[a] * w[a]
        denom = ti.max(denom, 1e-300)
        k = self.vec_type(0)
        for a in ti.static(range(self.n_phases)):
            k[a] = w[a] / denom
        return k

    @ti.func
    def Driving_force(self, T, c_i, c_i_eq, alpha, beta):
        """Binary-dilute driving force ``-(F_beta - F_alpha - (mu_beta c_beta - mu_alpha c_alpha))``."""
        R, Vm = ti.static(self.R, self.Vm)
        F = ti.Vector(
            [
                R
                * T
                * (
                    c_i[0, 0] * tm.log(c_i[0, 0])
                    + c_i[0, 0] * tm.log(c_i_eq[2, 0] / c_i_eq[0, 0])
                    + (1 - c_i[0, 0]) * tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[0, 0]))
                    + (1 - c_i[0, 0]) * tm.log(1 - c_i[0, 0])
                )
                / Vm,
                R
                * T
                * (
                    c_i[1, 0] * tm.log(c_i[1, 0])
                    + c_i[1, 0] * tm.log(c_i_eq[2, 0] / c_i_eq[1, 0])
                    + (1 - c_i[1, 0]) * tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[1, 0]))
                    + (1 - c_i[1, 0]) * tm.log(1 - c_i[1, 0])
                )
                / Vm,
                R
                * T
                * (c_i[2, 0] * tm.log(c_i[2, 0]) + (1 - c_i[2, 0]) * tm.log(1 - c_i[2, 0]))
                / Vm,
            ]
        )
        mu = ti.Matrix(
            [
                [
                    R
                    * T
                    * (
                        tm.log(c_i[0, 0])
                        + tm.log(c_i_eq[2, 0] / c_i_eq[0, 0])
                        - tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[0, 0]))
                        - tm.log(1 - c_i[0, 0])
                    )
                    / Vm
                ],
                [
                    R
                    * T
                    * (
                        tm.log(c_i[1, 0])
                        + tm.log(c_i_eq[2, 0] / c_i_eq[1, 0])
                        - tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[1, 0]))
                        - tm.log(1 - c_i[1, 0])
                    )
                    / Vm
                ],
                [R * T * (tm.log(c_i[2, 0]) - tm.log(1 - c_i[2, 0])) / Vm],
            ]
        )
        conc = ti.Matrix([[c_i[0, 0]], [c_i[1, 0]], [c_i[2, 0]]])
        return -(
            F[beta]
            - F[alpha]
            - (tm.dot(mu[beta, :], conc[beta, :]) - tm.dot(mu[alpha, :], conc[alpha, :]))
        )

    @ti.func
    def Energy_density(self, T, phis, grad_phi_i, c_i, c_i_eq):
        """Free-energy density (chemistry + gradient + multi-obstacle barrier)."""
        R, Vm, k_ij, O_ij = self.R, self.Vm, self.k_ij, self.omega_ij
        F = ti.Vector(
            [
                R
                * T
                * (
                    c_i[0, 0] * tm.log(c_i[0, 0])
                    + c_i[0, 0] * tm.log(c_i_eq[2, 0] / c_i_eq[0, 0])
                    + (1 - c_i[0, 0]) * tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[0, 0]))
                    + (1 - c_i[0, 0]) * tm.log(1 - c_i[0, 0])
                )
                / Vm,
                R
                * T
                * (
                    c_i[1, 0] * tm.log(c_i[1, 0])
                    + c_i[1, 0] * tm.log(c_i_eq[2, 0] / c_i_eq[1, 0])
                    + (1 - c_i[1, 0]) * tm.log((1 - c_i_eq[2, 0]) / (1 - c_i_eq[1, 0]))
                    + (1 - c_i[1, 0]) * tm.log(1 - c_i[1, 0])
                )
                / Vm,
                R
                * T
                * (c_i[2, 0] * tm.log(c_i[2, 0]) + (1 - c_i[2, 0]) * tm.log(1 - c_i[2, 0]))
                / Vm,
            ]
        )
        f_chem = 0.0
        f_grad = 0.0
        f_ob = 0.0
        for alpha in ti.static(range(self.n_phases)):
            f_chem += phis[alpha] * F[alpha]
            for beta in ti.static(range(alpha + 1, self.n_phases)):
                f_grad -= k_ij[alpha, beta] * tm.dot(grad_phi_i[alpha, :], grad_phi_i[beta, :])
                f_ob += O_ij[alpha, beta] * phis[alpha] * phis[beta]
        energy_density = f_chem + f_grad + f_ob
        return energy_density

    @ti.func
    def Normal_vector_rotated(self, grad_phis, i, j, angle_i, angle_j):
        """Rotated interface-normal between phases ``i`` and ``j``."""
        vec = self.vec_type_dims(0.0)
        sub = (
            self.Rotation_matrix_2D(angle_i) @ grad_phis[i, :]
            - self.Rotation_matrix_2D(angle_j) @ grad_phis[j, :]
        )
        vec = sub / sub.norm(1.0e-15)
        return vec, sub

    @ti.func
    def Rotation_matrix_2D(self, angle):
        """2-D rotation matrix."""
        rot_mat = self.mat_type_dims(0.0)
        rot_mat[0, 0] = tm.cos(angle)
        rot_mat[0, 1] = -tm.sin(angle)
        rot_mat[1, 0] = tm.sin(angle)
        rot_mat[1, 1] = tm.cos(angle)
        return rot_mat

    @ti.func
    def mat_to_vec_index(self, i, j):
        """Pairwise matrix → flat-vector index for the perwise storage layout."""
        phases = self.n_phases
        upper = i * (phases - 1) - (i * (i + 1)) // 2 + j - 1
        lower = (phases * (phases - 1)) // 2 + j * (phases - 1) - (j * (j + 1)) // 2 + i - 1
        # Off-diagonal pairs only; both operands are safe to evaluate eagerly.
        return ti.select(i < j, upper, lower)

    @ti.func
    def Anisotropy_cubic(self, grad_phis, zeta, angle):
        """Per-pair cubic-anisotropy modulator ``a_{αβ}``."""
        phases = self.n_phases
        anisotropy = self.vec_type_perwise(0.0)
        for pair in range(phases * (phases - 1)):
            i = pair // (phases - 1)
            j = pair % (phases - 1)
            j += ti.cast(j >= i, ti.i32)
            norm_rot, _ = self.Normal_vector_rotated(grad_phis, i, j, angle[i], angle[j])
            a_i_j = 1 - zeta[i] * (4 * ti.pow(norm_rot, 4).sum() - 3)
            anisotropy[self.mat_to_vec_index(i, j)] = a_i_j
        return anisotropy

    @ti.func
    def Anisotropy_derivative(self, grad_phis, phis, zeta, angle):
        """Per-pair derivative of the cubic-anisotropy modulator."""
        phases = self.n_phases
        omega_ij = self.omega_ij
        k_ij = self.k_ij
        anisotropy_term = self.mat_type_perwise(0.0)
        for pair in range(phases * (phases - 1)):
            i = pair // (phases - 1)
            j = pair % (phases - 1)
            j += ti.cast(j >= i, ti.i32)
            norm_rot, sub = self.Normal_vector_rotated(grad_phis, i, j, angle[i], angle[j])
            a_div_norm_rot = -16 * zeta[i] * ti.pow(norm_rot, 3)

            W = sub[0]
            Z = sub[1]
            epsilon = 1.0e-10
            denom = ti.max(ti.pow(W**2 + Z**2, (3.0 / 2.0)), epsilon)
            factor = 1 / denom
            n_rot_div_W_Z = factor * ti.Matrix([[Z**2, -Z * W], [-Z * W, W**2]])

            rot_mat = self.Rotation_matrix_2D(angle[i])

            a_div_grad_phis = self.vec_type_dims(0.0)
            a_div_grad_phis = a_div_norm_rot @ (n_rot_div_W_Z @ rot_mat)

            mat_to_vec_index = self.mat_to_vec_index(i, j)
            anisotropy_term[mat_to_vec_index, :] = a_div_grad_phis * (
                omega_ij[i, j] * phis[i] * phis[j]
                - k_ij[i, j] * tm.dot(grad_phis[i, :], grad_phis[j, :])
            )
        return anisotropy_term

    @ti.func
    def Anisotropy_multiphase(self, anisotropy, grad_phi_i, a_term, I, phi_index):
        """Divergence-/gradient-coupled anisotropy term for phase ``phi_index``."""
        k_ij = self.k_ij
        phases = self.n_phases
        A_ij = 0.0
        for compact_j in range(phases - 1):
            j = compact_j + ti.cast(compact_j >= phi_index, ti.i32)
            mat_to_vec_index = self.mat_to_vec_index(phi_index, j)
            grad_a = self.gradient(anisotropy, I, mat_to_vec_index)
            diver_a_term = self.divergence(a_term, I, mat_to_vec_index)

            A_ij += k_ij[phi_index, j] * tm.dot(grad_a, grad_phi_i[j, :]) - diver_a_term
        return A_ij

    @ti.func
    def Functional_derivative_F_phi_aniso(self, phis, lap_i, phi_index, anisotropy, I):
        """Anisotropy-modulated functional derivative."""
        omega_ij = self.omega_ij
        k_ij = self.k_ij
        nu = self.n_phases
        func_deriv = 0.0
        mat_to_vec_index = 0
        for j in range(nu):
            mat_to_vec_index = self.mat_to_vec_index(phi_index, j)

            cond = phi_index == j
            func_deriv += ti.select(
                cond,
                0,
                (
                    anisotropy[I][mat_to_vec_index]
                    * (omega_ij[phi_index, j] * phis[j] + k_ij[phi_index, j] * lap_i[j])
                ),
            )
        return func_deriv
