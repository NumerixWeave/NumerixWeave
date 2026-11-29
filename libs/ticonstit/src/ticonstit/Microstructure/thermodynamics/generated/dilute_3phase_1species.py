# AUTO-GENERATED — DO NOT EDIT
# Regenerate via tools/regenerate_thermodynamics.py
# Generator : ticonstit.Microstructure.thermodynamics.generators.dilute.generate
# Args      : n_phases=3, n_species=1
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
            R_i_j = ti.Matrix([[-c + c_i[0,0]*phis[0] + c_i[1,0]*phis[1] + c_i[2,0]*phis[2]], [R*T*(tm.log(c_i[0,0]) + tm.log(c_i_eq[2,0]/c_i_eq[0,0]) - tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[0,0])) - tm.log(1 - c_i[0,0]))/Vm - R*T*(tm.log(c_i[1,0]) + tm.log(c_i_eq[2,0]/c_i_eq[1,0]) - tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[1,0])) - tm.log(1 - c_i[1,0]))/Vm], [-R*T*(tm.log(c_i[2,0]) - tm.log(1 - c_i[2,0]))/Vm + R*T*(tm.log(c_i[1,0]) + tm.log(c_i_eq[2,0]/c_i_eq[1,0]) - tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[1,0])) - tm.log(1 - c_i[1,0]))/Vm]])
            F = self.vec_type(R_i_j[:, j])
            jacobian_total = ti.Matrix([[phis[0], phis[1], phis[2]], [R*T*(1/(1 - c_i[0,0]) + 1/c_i[0,0])/Vm, -R*T*(1/(1 - c_i[1,0]) + 1/c_i[1,0])/Vm, 0], [0, R*T*(1/(1 - c_i[1,0]) + 1/c_i[1,0])/Vm, -R*T*(1/(1 - c_i[2,0]) + 1/c_i[2,0])/Vm]])
            J = self.mat_type(0)
            for row in range(self.nphases):
                for col in range(self.nphases):
                    J[row, col] = jacobian_total[row, j * self.nphases + col]
            J_inv = J.inverse()
            delta_c = J_inv @ F
            c_i[0,j] = c_i[0,j] - delta_c[0]
            concentrations_vector[0] = c_i[0,j]
            c_i[1,j] = c_i[1,j] - delta_c[1]
            concentrations_vector[1] = c_i[1,j]
            c_i[2,j] = c_i[2,j] - delta_c[2]
            concentrations_vector[2] = c_i[2,j]
            conv = F.norm() > tol_norm and ti.abs(F).max() > tol_res
            stepper += 1
        return concentrations_vector

    @ti.func
    def Driving_force(self, T, c_i, c_i_eq, alpha, beta):
        R, Vm = ti.static(self.R, self.Vm)
        F = ti.Vector([R*T*(c_i[0,0]*tm.log(c_i[0,0]) + c_i[0,0]*tm.log(c_i_eq[2,0]/c_i_eq[0,0]) + (1 - c_i[0,0])*tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[0,0])) + (1 - c_i[0,0])*tm.log(1 - c_i[0,0]))/Vm, R*T*(c_i[1,0]*tm.log(c_i[1,0]) + c_i[1,0]*tm.log(c_i_eq[2,0]/c_i_eq[1,0]) + (1 - c_i[1,0])*tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[1,0])) + (1 - c_i[1,0])*tm.log(1 - c_i[1,0]))/Vm, R*T*(c_i[2,0]*tm.log(c_i[2,0]) + (1 - c_i[2,0])*tm.log(1 - c_i[2,0]))/Vm])
        mu = ti.Matrix([[R*T*(tm.log(c_i[0,0]) + tm.log(c_i_eq[2,0]/c_i_eq[0,0]) - tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[0,0])) - tm.log(1 - c_i[0,0]))/Vm], [R*T*(tm.log(c_i[1,0]) + tm.log(c_i_eq[2,0]/c_i_eq[1,0]) - tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[1,0])) - tm.log(1 - c_i[1,0]))/Vm], [R*T*(tm.log(c_i[2,0]) - tm.log(1 - c_i[2,0]))/Vm]])
        conc = ti.Matrix([[c_i[0,0]], [c_i[1,0]], [c_i[2,0]]])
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
        F = ti.Vector([R*T*(c_i[0,0]*tm.log(c_i[0,0]) + c_i[0,0]*tm.log(c_i_eq[2,0]/c_i_eq[0,0]) + (1 - c_i[0,0])*tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[0,0])) + (1 - c_i[0,0])*tm.log(1 - c_i[0,0]))/Vm, R*T*(c_i[1,0]*tm.log(c_i[1,0]) + c_i[1,0]*tm.log(c_i_eq[2,0]/c_i_eq[1,0]) + (1 - c_i[1,0])*tm.log((1 - c_i_eq[2,0])/(1 - c_i_eq[1,0])) + (1 - c_i[1,0])*tm.log(1 - c_i[1,0]))/Vm, R*T*(c_i[2,0]*tm.log(c_i[2,0]) + (1 - c_i[2,0])*tm.log(1 - c_i[2,0]))/Vm])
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
