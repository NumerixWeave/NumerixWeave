"""Thermal FE assembly kernels (Fourier and Maxwell-Cattaneo-Vernotte): ``ThermalIntegrator``.

R = int grad N . k grad T dV - int N Q dV, M = int N rhoCp N dV, K = int grad N . k grad N dV.
Element matrices are stored for matrix-free products; each element accumulates locally
and scatters once per node with atomics.
"""

# No `from __future__ import annotations`: it breaks Taichi kernel annotations.

import math

import taichi as ti

from tifem.FE_integrators._block_jacobi_assembly import (
    assemble_nodal_diagonal_blocks_1d,
)
from tifem.Sim_managers.allocation.thermal_support import ThermalSupport
from tisolvers.utils.reductions import finite_as

BLOCK_DIM: int = 256
# Reduction start value for the min-kernels; f32-representable.
_NO_BOUND: float = 1.0e30


@ti.data_oriented
class ThermalIntegrator:
    """Thermal residual, capacity / conductivity matrices, matvecs, preconditioner and explicit flux."""

    def __init__(self, Sim):
        """Bind to ``Sim`` (mesh, element, ``Constit_Thermal``, nodal and element thermal fields)."""
        self.Sim = Sim
        self.support = ThermalSupport.for_sim(Sim)
        self.NELM = Sim.NELM
        self.Nnodes = Sim.Nnodes
        self._connectivity = Sim.ICON
        # Taichi uses the cached Python bool for the static branch. See lesson L101.
        self._compact = self.support is not None
        if self._compact:
            self.NELM = len(self.support.storage_original_element_ids)
            self.Nnodes = self.support.dofs.ndof
            self._connectivity = self.support.connectivity
        self.nverts = Sim.nverts
        self.nGP = Sim.element.nGP
        self.dtype = Sim.default_fp
        # Global nodal diagonal of K_thermal for the tisolvers DiagonalPreconditioner (issue #448).
        self._f_gdiag = getattr(Sim, "Thermal_GlobalDiag", None)
        self._tis_precond = None
        # Reduction targets of the explicit route (stable step, capacity floor).
        self._dt_crit = ti.field(self.dtype, shape=())
        self._cap_min = ti.field(self.dtype, shape=())
        self.trial_increment = self.support.trial_increment if self._compact else None
        # Held nodes can mask residual failures. See lesson L20261112-6kta.
        self._source_status = self.support.source_status if self._compact else None
        self._check_source = self._source_status is not None
        self.residual_failure_flags = (self._source_status,) if self._check_source else ()
        self._held_temperature_mask = None
        self.require_positive_temperature = False

    @property
    def has_checked_trial(self):
        """Return whether this integrator stages a trial before publishing it."""
        return self.trial_increment is not None

    def bind_full_checked_trial(self, scratch, *, positive_temperature=False):
        """Bind the simulation's trial increment and residual status before compilation."""
        if self.has_checked_trial:
            raise ValueError("The thermal trial workspace is already bound")
        scratch.require_layout(self.Nnodes, self.dtype)
        self.trial_increment = scratch.increment
        self._source_status = scratch.source_status
        self._check_source = True
        self.residual_failure_flags = (scratch.source_status,)
        self.require_positive_temperature = positive_temperature

    @property
    def _has_held_temperature_mask(self):
        """Resolve mask presence before kernel compilation. See lesson L101."""
        return self._held_temperature_mask is not None

    def bind_held_temperature_mask(self, mask):
        """Use the bound nodal constraints to check the trial increment."""
        if self._held_temperature_mask is not None or mask.shape != (self.Nnodes,):
            raise ValueError("Invalid held-temperature mask for the thermal trial")
        self._held_temperature_mask = mask

    @ti.func
    def _original_element(self, slot):
        element = slot
        if ti.static(self._compact):
            element = self.support.elements[slot]
        return element

    @ti.func
    def _nodal_values(self, slot, field):
        if ti.static(self._compact):
            return ti.Vector([field[self._connectivity[slot, i]] for i in range(self.nverts)])
        else:
            return self.Sim.map_scalar_node_to_elem(slot, field)

    def initialize_temperature_by_material(self, temperature_by_material):
        """Lump the capacity-weighted temperature so total sensible heat is preserved."""
        self._accumulate_initial_temperature(temperature_by_material)
        if self._project_initial_temperature():
            raise ValueError(
                "Initial thermal projection requires finite positive capacity and temperature at each active node"
            )
        self.interpolate_T_to_GP()

    @ti.kernel
    def _accumulate_initial_temperature(self, temperature: ti.types.ndarray(dtype=ti.f64, ndim=1)):
        for element, gp in self.Sim.T_GP:
            self.Sim.T_GP[element, gp] = temperature[self.Sim.material[element, gp]]
        self.Sim.Residual_T.fill(0.0)
        self.Sim.Lumped_Capacity.fill(0.0)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            numerator = ti.Vector.zero(self.dtype, self.nverts)
            capacity = ti.Vector.zero(self.dtype, self.nverts)
            for gp in ti.static(range(self.nGP)):
                row = self.Sim.material[element, gp]
                initial = temperature[row]
                rho_cp = self.Sim.Constit_Thermal.get_heat_capacity(row, initial)
                weights = self.Sim.element.Domain_SF_GScalar(gp, rho_cp, self.Sim.Vol0[element, gp])
                numerator += initial * weights
                capacity += weights
            for i in ti.static(range(self.nverts)):
                node = self._connectivity[slot, i]
                ti.atomic_add(self.Sim.Residual_T[node], numerator[i])
                ti.atomic_add(self.Sim.Lumped_Capacity[node], capacity[i])

    @ti.kernel
    def _project_initial_temperature(self) -> ti.i32:
        invalid = 0
        for node in range(self.Nnodes):
            capacity = self.Sim.Lumped_Capacity[node]
            value = self.Sim.Residual_T[node] / capacity
            if (
                capacity > 0.0
                and finite_as(capacity, self.dtype)
                and value > 0.0
                and finite_as(value, self.dtype)
            ):
                self.Sim.Temperature[node] = value
                self.Sim.Temperature0[node] = value
            else:
                ti.atomic_max(invalid, 1)
            self.Sim.Residual_T[node] = 0.0
        return invalid

    @ti.kernel
    def assemble_residual(self):
        """Assemble R_i = int grad N_i . k grad T dV - int N_i Q dV into ``Sim.Residual_T`` (zeroed first)."""
        self.Sim.Residual_T.fill(0.0)
        if ti.static(self._check_source):
            self._source_status[None] = 0

        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            Nodes_xyz = self.Sim.get_el_pos(element)

            T_vec = self._nodal_values(slot, self.Sim.Temperature)

            R_elem = self.Sim.element.Nvec(0.0)
            invalid = 0

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                vol = self.Sim.Vol0[element, GPi]

                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                k = self.Sim.Constit_Thermal.get_conductivity(mat_id, T_gp)

                grad_T = self.Sim.element.valGrad_at_GP(GPi, Nodes_xyz, T_vec)

                heat_flux = k * grad_T

                R_elem += self.Sim.element.Domain_Grad_GVec(GPi, heat_flux, Nodes_xyz)

                Q = self.Sim.Heat_Source[element, GPi]
                valid_source = True
                if ti.static(self._check_source):
                    valid_source = finite_as(Q, self.dtype)
                if valid_source:
                    R_elem -= self.Sim.element.Domain_SF_GScalar(GPi, Q, vol)
                else:
                    invalid = 1

            if ti.static(self._check_source):
                if invalid:
                    ti.atomic_max(self._source_status[None], 1)
            for i in ti.static(range(self.nverts)):
                node = self._connectivity[slot, i]
                ti.atomic_add(self.Sim.Residual_T[node], R_elem[i])

    @ti.kernel
    def assemble_residual_transient(self, dT_dt: ti.template()):
        """Transient residual: adds int N_i rhoCp dT/dt dV to the steady residual."""
        self.Sim.Residual_T.fill(0.0)

        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            Nodes_xyz = self.Sim.get_el_pos(element)
            T_vec = self._nodal_values(slot, self.Sim.Temperature)
            dTdt_vec = self._nodal_values(slot, dT_dt)

            R_elem = self.Sim.element.Nvec(0.0)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                vol = self.Sim.Vol0[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                k = self.Sim.Constit_Thermal.get_conductivity(mat_id, T_gp)
                rho_Cp = self.Sim.Constit_Thermal.get_heat_capacity(mat_id, T_gp)

                dTdt_gp = self.Sim.element.val_at_GP(GPi, dTdt_vec)
                R_elem += self.Sim.element.Domain_SF_GScalar(GPi, rho_Cp * dTdt_gp, vol)

                grad_T = self.Sim.element.valGrad_at_GP(GPi, Nodes_xyz, T_vec)
                R_elem += self.Sim.element.Domain_Grad_GVec(GPi, k * grad_T, Nodes_xyz)

                Q = self.Sim.Heat_Source[element, GPi]
                R_elem -= self.Sim.element.Domain_SF_GScalar(GPi, Q, vol)

            for i in ti.static(range(self.nverts)):
                node = self._connectivity[slot, i]
                ti.atomic_add(self.Sim.Residual_T[node], R_elem[i])

    @ti.kernel
    def assemble_capacity_matrix(self):
        """Assemble the consistent capacity matrices M_e = int N rhoCp N dV and the row-sum lumped capacity."""
        self.Sim.M_thermal.fill(0.0)
        self.Sim.Lumped_Capacity.fill(0.0)

        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            T_vec = self._nodal_values(slot, self.Sim.Temperature)

            M_local = ti.Matrix.zero(self.dtype, self.nverts, self.nverts)
            M_lumped_local = ti.Vector.zero(self.dtype, self.nverts)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                vol = self.Sim.Vol0[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                rho_Cp = self.Sim.Constit_Thermal.get_heat_capacity(mat_id, T_gp)

                SF = self.Sim.element.SF(
                    self.Sim.element.GPs[GPi][0],
                    self.Sim.element.GPs[GPi][1],
                    self.Sim.element.GPs[GPi][2],
                )

                wgt = rho_Cp * vol * self.Sim.element.GPs[GPi][3]

                for i in range(self.nverts):
                    for j in range(i):
                        val = SF[i] * SF[j] * wgt
                        M_local[i, j] += val
                        M_local[j, i] += val
                    M_local[i, i] += SF[i] * SF[i] * wgt

                for i in ti.static(range(self.nverts)):
                    M_lumped_local[i] += SF[i] * wgt

            for i, j in ti.ndrange(self.nverts, self.nverts):
                self.Sim.M_thermal[slot, i, j] = M_local[i, j]

            for i in ti.static(range(self.nverts)):
                node = self._connectivity[slot, i]
                ti.atomic_add(self.Sim.Lumped_Capacity[node], M_lumped_local[i])

    @ti.kernel
    def compute_lumped_capacity_inverse(self):
        """Inverse lumped capacity, floored at 1e-30."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for node in range(self.Nnodes):
            self.Sim.Lumped_Capacity_inv[node] = 1.0 / ti.max(self.Sim.Lumped_Capacity[node], 1e-30)

    def min_lumped_capacity(self) -> float:
        """Smallest nodal ``Sim.Lumped_Capacity`` [J/K] (after ``assemble_capacity_matrix``)."""
        self._min_lumped_capacity_kernel()
        return float(self._cap_min[None])

    @ti.kernel
    def _min_lumped_capacity_kernel(self):
        self._cap_min[None] = _NO_BOUND
        for node in range(self.Nnodes):
            ti.atomic_min(self._cap_min[None], self.Sim.Lumped_Capacity[node])

    def compute_dt_cfl_thermal(self) -> float:
        """Stable forward-Euler step [s] of ``C_L dT/dt = -K T``: ``2 / lambda_max(C_L^-1 K)``.

        Bounds ``lambda_max`` element by element (the Rayleigh quotient of the assembled pair
        is at most the largest element one) and each element by Gershgorin,
        ``max_i sum_j |K_e,ij| / C_e,i`` with ``C_e,i`` the row-sum lump of ``M_e``, so the
        returned step is a sufficient stability bound. Needs ``assemble_capacity_matrix`` and
        ``assemble_conductivity_matrix`` first; ``k`` and ``rho c_p`` are those at the
        temperature of that assembly. Returns ``inf`` when no element conducts.
        """
        self._dt_cfl_kernel()
        dt = float(self._dt_crit[None])
        return math.inf if dt >= _NO_BOUND else dt

    @ti.kernel
    def _dt_cfl_kernel(self):
        self._dt_crit[None] = _NO_BOUND
        for slot in range(self.NELM):
            lam = ti.cast(0.0, self.dtype)
            for i in ti.static(range(self.nverts)):
                k_row = ti.cast(0.0, self.dtype)
                c_row = ti.cast(0.0, self.dtype)
                for j in ti.static(range(self.nverts)):
                    k_row += ti.abs(self.Sim.K_thermal[slot, i, j])
                    c_row += self.Sim.M_thermal[slot, i, j]
                if c_row > 0.0:
                    lam = ti.max(lam, k_row / c_row)
            if lam > 0.0:
                ti.atomic_min(self._dt_crit[None], 2.0 / lam)

    @ti.kernel
    def explicit_update(self, dt: ti.f64, residual: ti.template()) -> ti.f64:
        """Stage an update when a trial workspace is bound. See lesson L20261111-yccf."""
        dT_sq = ti.cast(0.0, self.dtype)
        invalid = 0
        ti.loop_config(block_dim=BLOCK_DIM)
        for node in range(self.Nnodes):
            dT = -dt * self.Sim.Lumped_Capacity_inv[node] * residual[node]
            if ti.static(not self.has_checked_trial):
                self.Sim.Temperature[node] += dT
                dT_sq += dT * dT
            else:
                trial_temperature = self.Sim.Temperature[node] + dT
                self.trial_increment[node] = dT
                if finite_as(trial_temperature, self.dtype):
                    dT_sq += dT * dT
                else:
                    ti.atomic_max(invalid, 1)
        if ti.static(self.has_checked_trial):
            if ti.static(self._check_source):
                invalid |= self._source_status[None]
            # Use a finite tag on the existing norm return. See lesson L20261111-rqyr.
            if invalid:
                dT_sq = -1.0
        return dT_sq

    @ti.kernel
    def flag_nonfinite_rhs(self, rhs: ti.template()):
        """Keep the source flag set if assembled algebra produces a nonfinite RHS."""
        for node in rhs:
            valid = finite_as(rhs[node], self.dtype)
            if ti.static(self.require_positive_temperature):
                temperature = self.Sim.Temperature[node]
                valid = valid and finite_as(temperature, self.dtype) and temperature > 0.0
            if not valid:
                ti.atomic_max(self._source_status[None], 1)

    @ti.kernel
    def checked_increment_norm(self, increment: ti.template()) -> ti.f64:
        """Return the squared norm or a negative tag for an invalid trial."""
        norm_sq = ti.cast(0.0, self.dtype)
        invalid = 0
        ti.loop_config(block_dim=BLOCK_DIM)
        for node in increment:
            delta = increment[node]
            temperature = self.Sim.Temperature[node] + delta
            valid = finite_as(temperature, self.dtype)
            if ti.static(self.require_positive_temperature):
                valid = valid and temperature > 0.0
            if ti.static(self._has_held_temperature_mask):
                if self._held_temperature_mask[node]:
                    valid = valid and finite_as(delta, self.dtype) and delta == 0.0
            if valid:
                norm_sq += delta * delta
            else:
                ti.atomic_max(invalid, 1)
        if invalid:
            norm_sq = -1.0
        return norm_sq

    @ti.kernel
    def accept_temperature_increment(self):
        """Publish the checked trial increment."""
        for node in self.Sim.Temperature:
            increment = self.trial_increment[node]
            self.Sim.dTemperature[node] = increment
            self.Sim.Temperature[node] += increment

    @ti.kernel
    def assemble_conductivity_matrix(self):
        """Assemble the element conductivity matrices K_e = int grad N . k grad N dV into ``Sim.K_thermal``."""
        self.Sim.K_thermal.fill(0.0)

        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            Nodes_xyz = self.Sim.get_el_pos(element)
            T_vec = self._nodal_values(slot, self.Sim.Temperature)

            K_local = ti.Matrix.zero(self.dtype, self.nverts, self.nverts)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                k = self.Sim.Constit_Thermal.get_conductivity(mat_id, T_gp)

                J, dN_dxyz = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                Jdet = J.determinant()
                wgt = k * Jdet * self.Sim.element.GPs[GPi][3]

                for i in range(self.nverts):
                    for j in range(i):
                        grad_dot = ti.cast(0.0, self.dtype)
                        for d in ti.static(range(3)):
                            grad_dot += dN_dxyz[i, d] * dN_dxyz[j, d]
                        val = grad_dot * wgt
                        K_local[i, j] += val
                        K_local[j, i] += val
                    grad_dot = ti.cast(0.0, self.dtype)
                    for d in ti.static(range(3)):
                        grad_dot += dN_dxyz[i, d] * dN_dxyz[i, d]
                    K_local[i, i] += grad_dot * wgt

            for i, j in ti.ndrange(self.nverts, self.nverts):
                self.Sim.K_thermal[slot, i, j] = K_local[i, j]

            # The preconditioner diagonal is assembled globally in assemble_global_diag: per-element
            # 1/K_vv summed at shared nodes gives sum(1/d_e), not 1/sum(d_e) (issue #448).

    @ti.kernel
    def apply_K_thermal(self, x: ti.template(), Ax: ti.template()):
        """Ax = K x from the stored element conductivity matrices."""
        Ax.fill(0.0)
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot, vi in ti.ndrange(self.NELM, self.nverts):
            node_i = self._connectivity[slot, vi]
            temp_res = 0.0
            for vj in range(self.nverts):
                node_j = self._connectivity[slot, vj]
                temp_res += self.Sim.K_thermal[slot, vi, vj] * x[node_j]
            ti.atomic_add(Ax[node_i], temp_res)

    @ti.kernel
    def apply_K_thermal_mf(self, x: ti.template(), Ax: ti.template()):
        """Ax = K(T) x recomputed on the fly at the current temperature (no stored ``K_thermal``)."""
        Ax.fill(0.0)
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            Nodes_xyz = self.Sim.get_el_pos(element)
            T_vec = self._nodal_values(slot, self.Sim.Temperature)
            x_vec = self._nodal_values(slot, x)

            Ax_elem = self.Sim.element.Nvec(0.0)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                k = self.Sim.Constit_Thermal.get_conductivity(mat_id, T_gp)
                grad_x = self.Sim.element.valGrad_at_GP(GPi, Nodes_xyz, x_vec)

                Ax_elem += self.Sim.element.Domain_Grad_GVec(GPi, k * grad_x, Nodes_xyz)

            for i in ti.static(range(self.nverts)):
                node = self._connectivity[slot, i]
                ti.atomic_add(Ax[node], Ax_elem[i])

    @ti.kernel
    def apply_M_thermal(self, x: ti.template(), Mx: ti.template()):
        """Mx = M x from the stored consistent capacity matrices."""
        Mx.fill(0.0)
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot, vi in ti.ndrange(self.NELM, self.nverts):
            node_i = self._connectivity[slot, vi]
            temp_res = 0.0
            for vj in range(self.nverts):
                node_j = self._connectivity[slot, vj]
                temp_res += self.Sim.M_thermal[slot, vi, vj] * x[node_j]
            ti.atomic_add(Mx[node_i], temp_res)

    @ti.kernel
    def apply_M_lumped(self, x: ti.template(), Mx: ti.template()):
        """Mx = M_lumped x."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for node in range(self.Nnodes):
            Mx[node] = self.Sim.Lumped_Capacity[node] * x[node]

    # Backward-Euler capacity terms of the implicit Fourier step, A = C/dt + K and
    # R = C (T - T_n)/dt + K T - Q - f_ext. ``lumped`` picks the row-sum ``Lumped_Capacity``
    # (the explicit route's capacity) or the consistent element ``M_thermal``; both need
    # ``assemble_capacity_matrix`` first.

    @ti.kernel
    def add_capacity_matvec(
        self, x: ti.template(), Ax: ti.template(), inv_dt: ti.f64, lumped: ti.template()
    ):
        """Ax += (C / dt) x."""
        if ti.static(lumped):
            ti.loop_config(block_dim=BLOCK_DIM)
            for node in range(self.Nnodes):
                Ax[node] += inv_dt * self.Sim.Lumped_Capacity[node] * x[node]
        else:
            ti.loop_config(block_dim=BLOCK_DIM)
            for slot, vi in ti.ndrange(self.NELM, self.nverts):
                node_i = self._connectivity[slot, vi]
                temp_res = ti.cast(0.0, self.dtype)
                for vj in ti.static(range(self.nverts)):
                    temp_res += self.Sim.M_thermal[slot, vi, vj] * x[self._connectivity[slot, vj]]
                ti.atomic_add(Ax[node_i], inv_dt * temp_res)

    @ti.kernel
    def add_capacity_rate(
        self, r: ti.template(), T_old: ti.template(), inv_dt: ti.f64, lumped: ti.template()
    ):
        """r += C (Temperature - T_old) / dt, the backward-Euler capacity term of the residual."""
        if ti.static(lumped):
            ti.loop_config(block_dim=BLOCK_DIM)
            for node in range(self.Nnodes):
                r[node] += (
                    inv_dt
                    * self.Sim.Lumped_Capacity[node]
                    * (self.Sim.Temperature[node] - T_old[node])
                )
        else:
            ti.loop_config(block_dim=BLOCK_DIM)
            for slot, vi in ti.ndrange(self.NELM, self.nverts):
                node_i = self._connectivity[slot, vi]
                temp_res = ti.cast(0.0, self.dtype)
                for vj in ti.static(range(self.nverts)):
                    node_j = self._connectivity[slot, vj]
                    temp_res += self.Sim.M_thermal[slot, vi, vj] * (
                        self.Sim.Temperature[node_j] - T_old[node_j]
                    )
                ti.atomic_add(r[node_i], inv_dt * temp_res)

    def add_capacity_to_global_diag(self, inv_dt: float, lumped: bool):
        """Add diag(C) / dt to the ``K_thermal`` nodal diagonal (after ``assemble_global_diag``)."""
        if self._f_gdiag is None:
            raise RuntimeError(
                "ThermalIntegrator.add_capacity_to_global_diag: no global-diagonal field bound."
            )
        self._add_capacity_diag_kernel(self._f_gdiag, inv_dt, lumped)

    @ti.kernel
    def _add_capacity_diag_kernel(
        self, gdiag: ti.template(), inv_dt: ti.f64, lumped: ti.template()
    ):
        if ti.static(lumped):
            for node in range(self.Nnodes):
                gdiag[node] += inv_dt * self.Sim.Lumped_Capacity[node]
        else:
            for slot, vi in ti.ndrange(self.NELM, self.nverts):
                node_i = self._connectivity[slot, vi]
                ti.atomic_add(gdiag[node_i], inv_dt * self.Sim.M_thermal[slot, vi, vi])

    @property
    def diagonal_preconditioner(self):
        """The tisolvers ``DiagonalPreconditioner`` over ``Thermal_GlobalDiag`` (``None`` before the first ``assemble_global_diag``)."""
        return self._tis_precond

    @ti.kernel
    def apply_effective_stiffness(
        self,
        x: ti.template(),
        Ax: ti.template(),
        dt: ti.f64,
        theta: ti.f64,
    ):
        """Ax = (M/dt + theta K) x; theta = 1 backward Euler, 0.5 Crank-Nicolson."""
        Ax.fill(0.0)
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot, vi in ti.ndrange(self.NELM, self.nverts):
            node_i = self._connectivity[slot, vi]
            temp_res = 0.0
            for vj in range(self.nverts):
                node_j = self._connectivity[slot, vj]
                M_contrib = self.Sim.M_thermal[slot, vi, vj] / dt
                K_contrib = theta * self.Sim.K_thermal[slot, vi, vj]
                temp_res += (M_contrib + K_contrib) * x[node_j]
            ti.atomic_add(Ax[node_i], temp_res)

    @ti.kernel
    def assemble_capacity_matrix_tau(self):
        """Assemble the tau-weighted capacity M_tau = int N (tau rhoCp) N dV into ``Sim.M_tau_thermal`` (MCV)."""
        self.Sim.M_tau_thermal.fill(0.0)

        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            T_vec = self._nodal_values(slot, self.Sim.Temperature)
            M_local = ti.Matrix.zero(self.dtype, self.nverts, self.nverts)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                vol = self.Sim.Vol0[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                rho_Cp = self.Sim.Constit_Thermal.get_heat_capacity(mat_id, T_gp)
                tau = self.Sim.Constit_Thermal.get_tau_relaxation(mat_id)

                SF = self.Sim.element.SF(
                    self.Sim.element.GPs[GPi][0],
                    self.Sim.element.GPs[GPi][1],
                    self.Sim.element.GPs[GPi][2],
                )
                wgt = tau * rho_Cp * vol * self.Sim.element.GPs[GPi][3]

                # nverts is a small compile-time constant: unroll the symmetric fill.
                for i in ti.static(range(self.nverts)):
                    for j in ti.static(range(i)):
                        val = SF[i] * SF[j] * wgt
                        M_local[i, j] += val
                        M_local[j, i] += val
                    M_local[i, i] += SF[i] * SF[i] * wgt

            for i, j in ti.ndrange(self.nverts, self.nverts):
                self.Sim.M_tau_thermal[slot, i, j] = M_local[i, j]

    @ti.kernel
    def assemble_thermal_source(self, out: ti.template()):
        """Assemble the source load F_i = +int N_i Q dV (opposite sign to the residual's source term)."""
        out.fill(0.0)
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            R_elem = self.Sim.element.Nvec(0.0)
            for GPi in ti.static(range(self.nGP)):
                vol = self.Sim.Vol0[element, GPi]
                Q = self.Sim.Heat_Source[element, GPi]
                R_elem += self.Sim.element.Domain_SF_GScalar(GPi, Q, vol)
            for i in ti.static(range(self.nverts)):
                node = self._connectivity[slot, i]
                ti.atomic_add(out[node], R_elem[i])

    @ti.kernel
    def apply_effective_stiffness_mcv(
        self,
        x: ti.template(),
        Ax: ti.template(),
        dt: ti.f64,
        beta: ti.f64,
        gamma: ti.f64,
    ):
        """Ax = (M_tau + gamma dt M_c + beta dt^2 K) x, the MCV Newmark effective operator."""
        Ax.fill(0.0)
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot, vi in ti.ndrange(self.NELM, self.nverts):
            node_i = self._connectivity[slot, vi]
            temp_res = 0.0
            # nverts is a small compile-time constant: unroll the element-row matvec.
            for vj in ti.static(range(self.nverts)):
                node_j = self._connectivity[slot, vj]
                Mtau = self.Sim.M_tau_thermal[slot, vi, vj]
                Mc = self.Sim.M_thermal[slot, vi, vj]
                Kc = self.Sim.K_thermal[slot, vi, vj]
                coeff = Mtau + gamma * dt * Mc + beta * dt * dt * Kc
                temp_res += coeff * x[node_j]
            ti.atomic_add(Ax[node_i], temp_res)

    @ti.kernel
    def assemble_effective_diag_mcv(
        self, out: ti.template(), dt: ti.f64, beta: ti.f64, gamma: ti.f64
    ):
        """Nodal diagonal of the MCV operator, sum_e (M_tau_ii + gamma dt M_c_ii + beta dt^2 K_ii); positive."""
        out.fill(0.0)
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot, vi in ti.ndrange(self.NELM, self.nverts):
            node_i = self._connectivity[slot, vi]
            d = (
                self.Sim.M_tau_thermal[slot, vi, vi]
                + gamma * dt * self.Sim.M_thermal[slot, vi, vi]
                + beta * dt * dt * self.Sim.K_thermal[slot, vi, vi]
            )
            ti.atomic_add(out[node_i], d)

    @ti.kernel
    def mcv_predict(self, dt: ti.f64, beta: ti.f64, gamma: ti.f64):
        """Newmark predictor: T_pred = T + dt Tdot + (1/2 - beta) dt^2 Tddot, Tdot_pred = Tdot + (1 - gamma) dt Tddot."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for node in range(self.Nnodes):
            T_n = self.Sim.Temperature[node]
            Td_n = self.Sim.Temperature_dot[node]
            Tdd_n = self.Sim.Temperature_ddot[node]
            self.Sim.Temperature_pred[node] = (
                T_n + dt * Td_n + 0.5 * (1.0 - 2.0 * beta) * dt * dt * Tdd_n
            )
            self.Sim.Temperature_dot_pred[node] = Td_n + (1.0 - gamma) * dt * Tdd_n

    @ti.kernel
    def mcv_correct(self, dt: ti.f64, beta: ti.f64, gamma: ti.f64):
        """Newmark corrector from the solved Tddot_{n+1}: T = T_pred + beta dt^2 Tddot, Tdot = Tdot_pred + gamma dt Tddot."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for node in range(self.Nnodes):
            Tdd_np1 = self.Sim.Temperature_ddot[node]
            self.Sim.Temperature[node] = self.Sim.Temperature_pred[node] + beta * dt * dt * Tdd_np1
            self.Sim.Temperature_dot[node] = (
                self.Sim.Temperature_dot_pred[node] + gamma * dt * Tdd_np1
            )

    @ti.kernel
    def mcv_axpy(self, y: ti.template(), x: ti.template(), a: ti.f64):
        """y += a x over all nodes."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for node in range(self.Nnodes):
            y[node] += a * x[node]

    def assemble_global_diag(self):
        """Assemble the global nodal diagonal sum_e K[e, v, v] of K_thermal (after ``assemble_conductivity_matrix``).

        Builds the tisolvers ``DiagonalPreconditioner`` on first call.
        """
        if self._f_gdiag is None:
            raise RuntimeError(
                "ThermalIntegrator.assemble_global_diag: no global-diagonal "
                "field bound (_f_gdiag is None). Sim.Thermal_GlobalDiag must "
                "be allocated (thermal field group) before the first "
                "preconditioner assembly."
            )
        if self._tis_precond is None:
            from tisolvers.linear import DiagonalPreconditioner, LayoutSpec

            ndof = self._f_gdiag.shape[0]
            layout = LayoutSpec(ndim=1, dims=(ndof,), kind="scalar")
            self._tis_precond = DiagonalPreconditioner(layout, self._f_gdiag, eps=1e-10)
        self._f_gdiag.fill(0.0)
        assemble_nodal_diagonal_blocks_1d(
            self.Sim.K_thermal, self._connectivity, self.NELM, self.nverts, self._f_gdiag
        )

    def apply_preconditioner(self, r: ti.template(), z: ti.template()):
        """z = diag(A)^{-1} r via the tisolvers ``DiagonalPreconditioner`` (A = K, or C/dt + K)."""
        if self._tis_precond is None:
            self.assemble_global_diag()
        # tisolvers signature is apply(z_out, r_in).
        self._tis_precond.apply(z, r)

    @ti.kernel
    def compute_explicit_flux(self):
        """Explicit RHS F = Q - K T into ``Sim.Heat_Flux``; the update is T_{n+1} = T_n + dt M^{-1} F."""
        self.Sim.Heat_Flux.fill(0.0)

        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            Nodes_xyz = self.Sim.get_el_pos(element)
            T_vec = self._nodal_values(slot, self.Sim.Temperature)

            flux_elem = self.Sim.element.Nvec(0.0)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                vol = self.Sim.Vol0[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                k = self.Sim.Constit_Thermal.get_conductivity(mat_id, T_gp)

                # Conduction flux: -∫ ∇N · k∇T dV (negative for explicit RHS)
                grad_T = self.Sim.element.valGrad_at_GP(GPi, Nodes_xyz, T_vec)
                flux_elem -= self.Sim.element.Domain_Grad_GVec(GPi, k * grad_T, Nodes_xyz)

                # Heat source: +∫ N · Q dV
                Q = self.Sim.Heat_Source[element, GPi]
                flux_elem += self.Sim.element.Domain_SF_GScalar(GPi, Q, vol)

            for i in ti.static(range(self.nverts)):
                node = self._connectivity[slot, i]
                ti.atomic_add(self.Sim.Heat_Flux[node], flux_elem[i])

    @ti.kernel
    def interpolate_T_to_GP(self):
        """Interpolate nodal temperatures to ``Sim.T_GP``."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            T_vec = self._nodal_values(slot, self.Sim.Temperature)
            for GPi in ti.static(range(self.nGP)):
                self.Sim.T_GP[element, GPi] = self.Sim.element.val_at_GP(GPi, T_vec)

    @ti.kernel
    def compute_heat_flux_at_GP(self):
        """Heat flux q = -k grad T per Gauss point into ``Sim.Heat_Flux_GP``."""
        ti.loop_config(block_dim=BLOCK_DIM)
        for slot in range(self.NELM):
            element = self._original_element(slot)
            Nodes_xyz = self.Sim.get_el_pos(element)
            T_vec = self._nodal_values(slot, self.Sim.Temperature)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                k = self.Sim.Constit_Thermal.get_conductivity(mat_id, T_gp)
                grad_T = self.Sim.element.valGrad_at_GP(GPi, Nodes_xyz, T_vec)

                for d in ti.static(range(3)):
                    self.Sim.Heat_Flux_GP[element, GPi, d] = -k * grad_T[d]
