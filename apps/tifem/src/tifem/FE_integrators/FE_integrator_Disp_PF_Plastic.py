"""Mechanical + phase-field integrator, plastic variant: ``MechanicalPFIntegrator``.

Chosen by the operator factory when PFF is on and a material has a ``Plastic`` block
(``FE_integrator_Disp_PF_Elastic`` otherwise). The single nodal phase field enters the return
map in both damage slots (``d_s = d_t = phi``), as on the explicit VPF route without coupling;
the model's PF drivers decide which one degrades. The return is effective-stress plasticity from
the archived ``Stress_eff0``; ``Sim.Stress`` is its degraded image. PF kernels come from
``PFIntegratorBase`` (the ASB drive reads ``Stress_eff``); the PF drive state (``W_p_*``, EOS
energy) is rebuilt from its archives at every iterate. Strategies must write ``Sim.dt`` before
``update_operator`` / ``assemble_residual``.

TL tangents: the default (``_tl_store_cmat_kernel``) pushes the degraded algorithmic moduli and
treats the degradation weights and both half-step rotations as constants.
``tl_tangent='consistent'`` (``_tl_store_pk1_range_kernel``) is the derivative of the discrete
corotational step at fixed nodal ``Phi``: the law returns the Jacobians of the degraded stress
in the carried effective stress and the strain increment (``cpp_update_jacobians_eff``).
"""

import taichi as ti

from ticonstit.bricks.damage_coupling import PFDamageCoupling

from ..Elements.Kinematics import TLCorotated
from ._abs_force import AbsForceMixin
from ._block_jacobi_assembly import (
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
)
from ._consistent_tl_tangent import (
    ConsistentTLTangentMixin,
    consistent_tl_tangent_class_refusal,
    consistent_tl_tangent_damaged_law_refusal,
)
from ._pf_base import PFIntegratorBase
from ._pf_drive_accumulation import PFDriveAccumulatorMixin
from ._plastic_heat_source import PlasticHeatSourceMixin
from ._tl_assembly import TLAssemblerMixin
from ._tl_dump_mixin import _TLDumpMixin


@ti.data_oriented
class MechanicalPFIntegrator(
    AbsForceMixin,
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
    PFIntegratorBase,
    TLAssemblerMixin,
    ConsistentTLTangentMixin,
    _TLDumpMixin,
    PFDriveAccumulatorMixin,
    PlasticHeatSourceMixin,
):
    """Mechanical + phase-field integrator (plastic); small-strain or corotational TL kinematics."""

    ABS_FORCE_SCATTER = True

    #: This class's corotational residual has a consistent TL tangent at fixed phase field.
    CONSISTENT_TL_TANGENT_REFUSAL = ""

    def __init__(self, Sim):
        super().__init__(Sim)
        # One integrator owns every element; the shared contraction kernel reads the flag.
        self._grouped = False
        self._init_consistent_tl_tangent()
        # PEEQ0/EPrate0/El_Temp0 exist only on the implicit path; the explicit path reads the
        # live state, which is the converged previous step at the start of an explicit step.
        self.has_plastic_archive = (
            hasattr(Sim, "PEEQ0") and hasattr(Sim, "EPrate0") and hasattr(Sim, "El_Temp0")
        )
        # Kinematics switches, overwritten by the factory before the first JIT.
        self._formulation = "small_strain"
        self._geometric_stiffness = False
        # Hughes-Winget corotational helper, in the element float type.
        self._kinematics = TLCorotated(float_ti=self.float_ti)
        # TL tangent scratch: the heavy per-GP chain (_tl_store_cmat_kernel) and the ndof-wide
        # contraction (_tl_contract_kernel) are split, since a fused kernel does not compile in
        # reasonable time at HEX8/HEX20.
        _nGP = getattr(self.Sim.element, "nGP", 0)
        if self.NELM > 0 and _nGP > 0:
            self._tl_Cmat = ti.Matrix.field(6, 6, self.float_ti, shape=(self.NELM, _nGP))
            self._tl_Spk2 = ti.Matrix.field(3, 3, self.float_ti, shape=(self.NELM, _nGP))
        # INV-IMP-4: the ticonstit PFDamageCoupling brick owns all runtime degradation math; it
        # reuses the PF models already attached to the constitutive model.
        self._pf_damage = PFDamageCoupling.from_constitutive(getattr(Sim, "Constit", None))
        # Compile-time composition mode. False: degradation stays inside the d_t-threaded
        # Closest_Point_Projection / get_Cep_cpp_alg. True (not yet set by any production path):
        # a PF-agnostic anisotropic EVP block is degraded through the _compose_* seams; certified
        # for isotropic elasticity only.
        self._compose_pf_degradation = False
        # Effective stress for the ASB drive, and the PF drive state rebuilt from its archives.
        self._bind_effective_stress(getattr(Sim, "Stress_eff", None))
        self._bind_pf_drive_accumulators(Sim, from_archive=self.has_plastic_archive)

    def consistent_tl_tangent_refusal(self) -> str:
        """Why this integrator cannot assemble the consistent TL tangent ("" when it can).

        The tangent differentiates the corotational effective-stress residual of this class
        at fixed ``Phi``, with the law supplying the Jacobians of its degraded stress update.
        """
        reason = consistent_tl_tangent_class_refusal(type(self))
        if reason:
            return reason
        if self._formulation != "total_lagrangian":
            return "the route is not the corotational total-Lagrangian one"
        if not self._geometric_stiffness:
            return "geometric_stiffness is off, and the tangent always holds the stress terms"
        if self._compose_pf_degradation:
            return "the degradation is composed outside the constitutive model"
        if not self.has_plastic_archive or not hasattr(self.Sim, "Stress_eff0"):
            return "the start-of-step plastic state is not archived (explicit analysis)"
        return consistent_tl_tangent_damaged_law_refusal(getattr(self.Sim, "Constit", None))

    """
    We need to solve Ku+F_int = f_ext (in our case f_ext = 0)
    where K is the stiffness matrix, u is the displacement increment, F_int is the internal force
    and f_ext is the external force

    **Internal Force kernel: self.Calc_Inner_Force()**:

    to get the internal force vector, we calculate the stress increment arising from du: dsigma=C:deps = C:(Bdu)
    where C is the constitutive matrix, B is the strain-displacement matrix and deps is the strain increment
    the internal force vector is then given by F_int = int_V B^T dsigma dV = int_V B^T C:deps dV

    **Building K on the element level: self.Calc_Element_Stiffness()**
    the stiffness matrix is given by K = int_V B^T C B dV
    where B is the strain-displacement matrix and C is the constitutive matrix
    We also construct BJacobi which is the inverse of the diagonal of the stiffness matrix at the element level
    This is a really simple preconditioner for the stiffness matrix, but it helps to speed up the convergence

    **Applying K on du:**
    self.Mat_Vec_Ku() calculates the action of the stiffness matrix on the displacement increment
    """

    def Calc_Element_Stiffness(self):
        """Assemble element tangents K = B^T C B into ``Sim.Ktangent`` and the raw diagonal into ``Sim.GlobalDiag``.

        ``GlobalDiag`` is zeroed on every reassembly. ``Sim.debug.assemble_full_K`` fills both
        triangles without the symmetry mirror (diagnostic).
        """
        self.Sim.GlobalDiag.fill(0.0)
        # TL uses the two-kernel split assembly; small strain the single fused kernel.
        if self._formulation == "total_lagrangian" and self._tl_tangent_consistent:
            self._tl_store_pk1_range_kernel(self.NELM)
            self._tl_contract_pk1_range_kernel(self.NELM)
        elif self._formulation == "total_lagrangian":
            self._tl_store_cmat_kernel()
            self._tl_contract_kernel()
        elif self.Sim.debug.assemble_full_K:
            self._calc_element_stiffness_kernel(False)
        else:
            self._calc_element_stiffness_kernel(True)

    @ti.kernel
    def _calc_element_stiffness_kernel(self, mirror: ti.template()):
        """Kernel body of ``Calc_Element_Stiffness``; ``mirror=False`` is the debug full-pair assembly."""
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(self.NELM):
            Nodes_xyz = self.Sim.get_el_pos(element)
            PhiVec = self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi)
            self.get_E_tangent(element, Nodes_xyz, PhiVec, mirror)
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )

    @ti.kernel
    def _tl_store_cmat_kernel(self):
        """TL tangent pass 1: per-GP damage-coupled (d_s = d_t = phi) corotational chain into ``_tl_Cmat`` / ``_tl_Spk2``."""
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            PhiVec = self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi)
            D2 = self.Sim.getU(element)
            D1 = self.Sim.getU0(element)
            xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
            dUdt = (D2 - D1) / self.Sim.dt_field[None]
            phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
            _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
            _L, D, _dR, R_half = self._kinematics.kinematics_and_rotation(
                dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
            )
            peeq_in = self.Sim.PEEQ[element, GPi]
            temp_in = self.Sim.El_Temp[element, GPi]
            if ti.static(self.has_plastic_archive):
                peeq_in = self.Sim.PEEQ0[element, GPi]
                temp_in = self.Sim.El_Temp0[element, GPi]
            # Algorithmic CPP tangent with d_s = d_t = phi, from the mid-frame rate of deformation.
            sigv_mid_prev, Dv = self._kinematics.stress_to_voigt_MID(
                self.Sim.Stress_eff0[element, GPi], D, R_half
            )
            Cep_mid = self._tl_mid_alg_tangent(
                Dv, sigv_mid_prev, peeq_in, temp_in, phi_at_gp, phi_at_gp, 1.0
            )
            Cep_end = self._rotate_store_tangent(Cep_mid, R_half)
            if ti.static(self._compose_pf_degradation):
                # Degrade the SPATIAL tangent before the push to the material frame: the push is linear
                # and the split affine, so the order matters. Cold start: Sim.Stress is zero before the
                # first Calc_Inner_Force, so h == 0 takes the (softer) tension branch on the first
                # assembly only; the integrated stress is unaffected.
                Cep_end = self._compose_degraded_spatial_tangent(
                    Cep_end,
                    self._trace_voigt(self.Sim.Stress[element, GPi]),
                    phi_at_gp,
                    phi_at_gp,
                )
            C_mat = self._push_store_tangent(Cep_end, F)
            sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
            S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
            if ti.static(self._geometric_stiffness):
                # Pull-back stress modulus of the degraded PK2, the material-side partner of
                # K_geo (as on the plain plastic route; this route has only the symmetric part).
                C_mat = C_mat + self._kinematics.pullback_stress_modulus(S_pk2, F, True)
            self._tl_Cmat[element, GPi] = C_mat
            self._tl_Spk2[element, GPi] = S_pk2

    @ti.kernel
    def _tl_store_pk1_range_kernel(self, stop: ti.i32):
        """Consistent TL tangent pass 1: dP/dF of the discrete corotational step at fixed ``Phi``.

        Repeats the residual's step from the archived state (U0, Stress_eff0, PEEQ0, El_Temp0)
        at the current displacement and nodal ``Phi`` (``d_s = d_t = phi``), with one return
        solve. The law carries the effective stress and returns the degraded one, so the
        rotation into the midpoint frame acts on ``Stress_eff0`` and the rotation out, like
        ``P``, on the degraded stress. Reads no trial field and writes only ``_tl_Apk1``.
        """
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            dt = self.Sim.dt_field[None]
            PhiVec = self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi)
            phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(
                GPi, Nodes_xyz, self.Sim.getU(element)
            )
            _Jn, _dNn, F_n, _detFn = self.Sim.element.get_DefGrad(
                GPi, Nodes_xyz, self.Sim.getU0(element)
            )
            H, E, R, A_inv, Fm_inv = self._kinematics.hw_increment(F_n, F)
            sigma_eff_n = self._kinematics.from_voigt_tensorial_2nd(
                self.Sim.Stress_eff0[element, GPi]
            )
            sigma_eff_n_mid = R @ sigma_eff_n @ R.transpose()
            sigv_mid, _sigv_eff_mid, dsig_dsig_n, dsig_dstrain, _converged = (
                self.Sim.Constit.cpp_update_jacobians_eff(
                    self._kinematics.to_voigt_tensorial_2nd(E) / dt,
                    self._kinematics.to_voigt_tensorial_2nd(sigma_eff_n_mid),
                    self.Sim.PEEQ0[element, GPi],
                    self.Sim.El_Temp0[element, GPi],
                    dt,
                    phi_at_gp,
                    phi_at_gp,
                )
            )
            sigma_end = R @ self._kinematics.from_voigt_tensorial_2nd(sigv_mid) @ R.transpose()
            self._tl_store_pk1_directions(
                element,
                GPi,
                F,
                H,
                R,
                A_inv,
                Fm_inv,
                sigma_eff_n_mid,
                ti.Matrix.zero(self.float_ti, 3, 3),
                sigma_end,
                dsig_dsig_n,
                dsig_dstrain,
            )

    @ti.kernel
    def _tl_store_cmat_continuum_kernel(self):
        """TL continuum tangent at the end state, damage-coupled (d_s = d_t = phi), for the element dump."""
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            PhiVec = self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi)
            D2 = self.Sim.getU(element)
            D1 = self.Sim.getU0(element)
            xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
            dUdt = (D2 - D1) / self.Sim.dt_field[None]
            phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
            _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
            _L, D, _dR, _R_half = self._kinematics.kinematics_and_rotation(
                dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
            )
            peeq_end = self.Sim.PEEQ[element, GPi]
            temp_end = self.Sim.El_Temp[element, GPi]
            edot_eq = ti.sqrt(2.0 / 3.0) * D.norm()
            Cep_end = self._end_continuum_tangent(
                self.Sim.Stress_eff[element, GPi],
                peeq_end,
                temp_end,
                edot_eq,
                phi_at_gp,
                phi_at_gp,
                1.0,
            )
            if ti.static(self._compose_pf_degradation):
                # Spatial tangent degraded before the push (see _tl_store_cmat_kernel).
                Cep_end = self._compose_degraded_spatial_tangent(
                    Cep_end,
                    self._trace_voigt(self.Sim.Stress[element, GPi]),
                    phi_at_gp,
                    phi_at_gp,
                )
            C_mat = self._push_store_tangent(Cep_end, F)
            sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
            S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
            if ti.static(self._geometric_stiffness):
                # Same pull-back stress modulus as the algorithmic kernel.
                C_mat = C_mat + self._kinematics.pullback_stress_modulus(S_pk2, F, True)
            self._tl_Cmat[element, GPi] = C_mat
            self._tl_Spk2[element, GPi] = S_pk2

    @ti.kernel
    def _tl_contract_kernel(self):
        """TL tangent pass 2: contract the stored ``C_mat`` / ``S_pk2`` into ``Sim.Ktangent`` (damage already applied)."""
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(self.NELM):
            Nodes_xyz = self.Sim.get_el_pos(element)
            D2 = self.Sim.getU(element)
            for _zi, _zj in ti.ndrange(self.nverts * self.dim, self.nverts * self.dim):
                self.Sim.Ktangent[element, _zi, _zj] = 0.0
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                B = self.Sim.element.get_B(GPi, Nodes_xyz)
                BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, D2)
                C_mat = self._tl_Cmat[element, GPi]
                self._tl_accumulate_material(element, C_mat, B, BNL, vol0)
                if ti.static(self._geometric_stiffness):
                    # Off-toggle path pays for neither the G gradient operator nor S_pk2 (#338).
                    G = self.Sim.element.get_G(GPi, Nodes_xyz)
                    S_pk2 = self._tl_Spk2[element, GPi]
                    self._tl_accumulate_geometric(element, S_pk2, G, vol0)
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )

    @ti.kernel
    def Calc_Inner_Force(self):
        """Assemble the internal force F_int = int B^T sigma dV (Cauchy, Voigt) and update the GP state.

        The return starts from the archived effective stress and plastic state; the PF drive state
        is rebuilt from its archives (``_accumulate_pf_drive``), so a Newton iterate never
        accumulates on top of the previous one.
        """
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(self.NELM):
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            Forc_mat = self.Sim.element.NvecU(0.0)
            PhiVec = self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi)
            if ti.static(self._formulation == "total_lagrangian"):
                # Corotational Hughes-Winget route; phi enters the return map as d_s and d_t.
                D2 = dU
                D1 = self.Sim.getU0(element)
                xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
                dUdt = (D2 - D1) / self.Sim.dt_field[None]
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
                    _Jd, _dN, F, detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
                    _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
                    _L, D, _dR, R_half = self._kinematics.kinematics_and_rotation(
                        dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
                    )
                    sigv_prev, Dv = self._kinematics.stress_to_voigt_MID(
                        self.Sim.Stress_eff0[element, GPi], D, R_half
                    )
                    peeq_in = self.Sim.PEEQ[element, GPi]
                    temp_in = self.Sim.El_Temp[element, GPi]
                    if ti.static(self.has_plastic_archive):
                        peeq_in = self.Sim.PEEQ0[element, GPi]
                        temp_in = self.Sim.El_Temp0[element, GPi]
                    sigv_mid_np1, sigv_eff_mid, peeq_new, edot_new, temp_new, dep_new = (
                        self._tl_mid_stress_update(
                            Dv, sigv_prev, peeq_in, temp_in, phi_at_gp, phi_at_gp, 1.0
                        )
                    )
                    # Degraded SPATIAL stress (the split does not commute with the PK2 pull-back);
                    # it commutes with the rotation, so both images rotate to the end frame.
                    sigv_end = self._kinematics.update_stress_voigt_from_MID(sigv_mid_np1, R_half)
                    sigv_eff_end = self._kinematics.update_stress_voigt_from_MID(
                        sigv_eff_mid, R_half
                    )
                    # PF drive state; the EOS path integral needs ln J at both increment ends.
                    lnJ_n = 0.0
                    lnJ_np1 = 0.0
                    if ti.static(self._acc_eos_full):
                        _J1, _dN1, _F1, detF_n = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D1)
                        lnJ_n = ti.log(ti.max(detF_n, 1.0e-12))
                        lnJ_np1 = ti.log(ti.max(detF, 1.0e-12))
                    self._accumulate_pf_drive(
                        element,
                        GPi,
                        peeq_in,
                        peeq_new,
                        edot_new,
                        temp_in,
                        1.0,
                        dep_new,
                        sigv_end,
                        phi_at_gp,
                        phi_at_gp,
                        detF,
                        lnJ_n,
                        lnJ_np1,
                    )
                    sigma_end = self.Sim.element.from_voigt(sigv_end)
                    S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
                    S_voigt = self.Sim.element.to_voigt(S_pk2)
                    B = self.Sim.element.get_B(GPi, Nodes_xyz)
                    BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, D2)
                    vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                    Forc_mat += self._tl_internal_force(S_voigt, B, BNL, vol0)

                    self.Sim.Stress[element, GPi] = sigv_end
                    self.Sim.Stress_eff[element, GPi] = sigv_eff_end
                    self.Sim.PEEQ[element, GPi] = peeq_new
                    self.Sim.EPrate[element, GPi] = edot_new
                    self.Sim.El_Temp[element, GPi] = temp_new
                    self._publish_plastic_heat(element, GPi, temp_in, temp_new)
                    self.Sim.Strain[element, GPi] = self.Sim.element.green_strain_from_F(F)
            else:
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
                    # get_small_strain returns total strain; the return map takes the increment from Strain0.
                    B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)
                    dstrain = total_strain - self.Sim.Strain0[element, GPi]

                    # The return map multiplies its strain argument by dt: every path passes the rate
                    # dstrain / dt (the quasi-static strategy's dt = 1 makes it the increment).
                    peeq_in = self.Sim.PEEQ[element, GPi]
                    temp_in = self.Sim.El_Temp[element, GPi]
                    cpp_strain = dstrain / self.Sim.dt_field[None]
                    if ti.static(self.has_plastic_archive):
                        peeq_in = self.Sim.PEEQ0[element, GPi]
                        temp_in = self.Sim.El_Temp0[element, GPi]
                    stress_new, stress_eff_new, peeq_new, edot_new, temp_new, dep_new = (
                        self._tl_mid_stress_update(
                            cpp_strain,
                            self.Sim.Stress_eff0[element, GPi],
                            peeq_in,
                            temp_in,
                            phi_at_gp,
                            phi_at_gp,
                            1.0,
                        )
                    )
                    # PF drive state; small strain: J = 1, ln J ~ tr eps.
                    strain_n = self.Sim.Strain0[element, GPi]
                    strain_np1 = strain_n + dstrain
                    self._accumulate_pf_drive(
                        element,
                        GPi,
                        peeq_in,
                        peeq_new,
                        edot_new,
                        temp_in,
                        1.0,
                        dep_new,
                        stress_new,
                        phi_at_gp,
                        phi_at_gp,
                        1.0,
                        strain_n[0] + strain_n[1] + strain_n[2],
                        strain_np1[0] + strain_np1[1] + strain_np1[2],
                    )

                    self.Sim.Stress[element, GPi] = stress_new
                    self.Sim.Stress_eff[element, GPi] = stress_eff_new
                    self.Sim.PEEQ[element, GPi] = peeq_new
                    self.Sim.EPrate[element, GPi] = edot_new
                    self.Sim.El_Temp[element, GPi] = temp_new
                    self._publish_plastic_heat(element, GPi, temp_in, temp_new)
                    # Strain tracks total strain (Strain0 + Δε).
                    self.Sim.Strain[element, GPi] = self.Sim.Strain0[element, GPi] + dstrain

                    vol0 = self.Sim.Vol0[element, GPi]
                    Forc_mat += self.Sim.element.Domain_B_Tensor_voigt(GPi, B, stress_new, vol0)
            for i in range(self.nverts):
                node = self.Sim.ICON[element, i]
                ti.atomic_add(self.Sim.Force[node].x, Forc_mat[i * 3])
                ti.atomic_add(self.Sim.Force[node].y, Forc_mat[i * 3 + 1])
                ti.atomic_add(self.Sim.Force[node].z, Forc_mat[i * 3 + 2])
                if ti.static(self._track_abs_force):
                    for c in ti.static(range(3)):
                        ti.atomic_add(self._abs_force[node][c], ti.abs(Forc_mat[i * 3 + c]))

    @ti.kernel
    def Mat_Vec_Ku(self, x: ti.template(), Ax: ti.template()):
        """Matrix-vector product: Ax = Ktangent * x (mechanical stiffness matvec)."""
        Ax.fill(0.0)
        ti.loop_config(block_dim=256)
        for element, vi in ti.ndrange(self.NELM, self.nverts * self.dim):
            node_i = self.Sim.ICON[element, vi // 3]
            comp_i = vi % 3
            temp_res = 0.0
            for vj in range(self.nverts * self.dim):
                node_j = self.Sim.ICON[element, vj // 3]
                comp_j = vj % 3
                temp_res += self.Sim.Ktangent[element, vi, vj] * x[node_j][comp_j]

            ti.atomic_add(Ax[node_i][comp_i], temp_res)

    # Precon_Ku (tisolvers DiagonalPreconditioner over Sim.GlobalDiag; its _tis_precond_ku is
    # separate from PFIntegratorBase._tis_precond) and assemble_block_jacobi are inherited.

    @ti.func
    def get_E_tangent(self, element, Nodes_xyz, PhiVec, mirror: ti.template() = False):
        """Element tangent K_e = sum_gp B^T (G C_ep) B dV with the damage-coupled (d_s = d_t = phi) CPP tangent.

        ``mirror=True`` assembles one triangle and mirrors it; ``mirror=False`` fills both
        (debug), which agrees to f64 precision for symmetric tangents.
        """
        K_local = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, self.nverts * self.dim)

        if ti.static(self._formulation == "total_lagrangian"):
            # Corotational consistent tangent at the archived state, rotated mid -> end before the
            # push to PK2.
            D2 = self.Sim.getU(element)
            D1 = self.Sim.getU0(element)
            xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
            dUdt = (D2 - D1) / self.Sim.dt_field[None]
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
                _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
                _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
                _L, D, _dR, R_half = self._kinematics.kinematics_and_rotation(
                    dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
                )
                peeq_in = self.Sim.PEEQ[element, GPi]
                temp_in = self.Sim.El_Temp[element, GPi]
                if ti.static(self.has_plastic_archive):
                    peeq_in = self.Sim.PEEQ0[element, GPi]
                    temp_in = self.Sim.El_Temp0[element, GPi]
                # Algorithmic CPP tangent with d_s = d_t = phi, from the mid-frame rate of deformation.
                sigv_mid_prev, Dv = self._kinematics.stress_to_voigt_MID(
                    self.Sim.Stress_eff0[element, GPi], D, R_half
                )
                Cep_mid = self._tl_mid_alg_tangent(
                    Dv, sigv_mid_prev, peeq_in, temp_in, phi_at_gp, phi_at_gp, 1.0
                )
                Cep_end = self._rotate_store_tangent(Cep_mid, R_half)
                if ti.static(self._compose_pf_degradation):
                    # Degrade before the push (see _tl_store_cmat_kernel).
                    Cep_end = self._compose_degraded_spatial_tangent(
                        Cep_end,
                        self._trace_voigt(self.Sim.Stress[element, GPi]),
                        phi_at_gp,
                        phi_at_gp,
                    )
                C_mat = self._push_store_tangent(Cep_end, F)
                S_pk2 = ti.Matrix.zero(self.float_ti, 3, 3)
                if ti.static(self._geometric_stiffness):
                    # Off-toggle path skips the PK2 conversion, the pull-back modulus and get_G (#338).
                    sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
                    S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
                    C_mat = C_mat + self._kinematics.pullback_stress_modulus(S_pk2, F, True)

                B = self.Sim.element.get_B(GPi, Nodes_xyz)
                BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, D2)
                K_gp = self._tl_material_tangent(C_mat, B, BNL, vol0)
                if ti.static(self._geometric_stiffness):
                    G = self.Sim.element.get_G(GPi, Nodes_xyz)
                    K_gp = K_gp + self._tl_geometric_tangent(S_pk2, G, vol0)
                K_local += K_gp
        else:
            dU = self.Sim.getU(element)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                Vwgt = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)
                phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
                peeq_in = self.Sim.PEEQ[element, GPi]
                temp_in = self.Sim.El_Temp[element, GPi]
                # Strain rate, as in Calc_Inner_Force (the return map multiplies it by dt).
                cpp_arg = (total_strain - self.Sim.Strain0[element, GPi]) / self.Sim.dt_field[None]
                if ti.static(self.has_plastic_archive):
                    peeq_in = self.Sim.PEEQ0[element, GPi]
                    temp_in = self.Sim.El_Temp0[element, GPi]
                Cep = self._tl_mid_alg_tangent(
                    cpp_arg,
                    self.Sim.Stress_eff0[element, GPi],
                    peeq_in,
                    temp_in,
                    phi_at_gp,
                    phi_at_gp,
                    1.0,
                )
                if ti.static(self._compose_pf_degradation):
                    Cep = self._compose_degraded_spatial_tangent(
                        Cep,
                        self._trace_voigt(self.Sim.Stress_eff0[element, GPi]),
                        phi_at_gp,
                        phi_at_gp,
                    )
                # Fold the Voigt metric into Cep so K is work-conjugate under tensorial-Voigt B.
                GCep = self.Sim.Constit._voigt_metric() @ Cep
                BTC = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, 6)
                for i in range(self.nverts * self.dim):
                    for k in ti.static(range(6)):
                        for l in ti.static(range(6)):
                            BTC[i, l] += B[k, i] * GCep[k, l]

                if ti.static(mirror):
                    # Lower triangle, mirrored.
                    for i in range(self.nverts * self.dim):
                        for j in range(i):
                            temp_sum = 0.0
                            for l in ti.static(range(6)):
                                temp_sum += BTC[i, l] * B[l, j]

                            val = temp_sum * Vwgt
                            K_local[i, j] += val
                            K_local[j, i] += val

                        diag_sum = 0.0
                        for l in ti.static(range(6)):
                            diag_sum += BTC[i, l] * B[l, i]
                        K_local[i, i] += diag_sum * Vwgt
                else:
                    # Full pair iteration (debug).
                    for i in range(self.nverts * self.dim):
                        for j in range(self.nverts * self.dim):
                            temp_sum = 0.0
                            for l in ti.static(range(6)):
                                temp_sum += BTC[i, l] * B[l, j]
                            K_local[i, j] += temp_sum * Vwgt

        for _i in range(self.nverts * self.dim):
            for _j in range(self.nverts * self.dim):
                self.Sim.Ktangent[element, _i, _j] = K_local[_i, _j]

    # Composition switches. This class has a single nodal Phi, passed in both damage slots
    # (d_s = d_t = phi). Argument order (..., d_s, d_t, yield_scale_e) matches
    # FE_integrator_Disp_VPF; callers pass yield_scale_e = 1.0 because this class does not thread
    # Sim.yield_scale_by_elem.

    @ti.func
    def _tl_mid_stress_update(self, Dv, sigv_eff_prev, peeq_in, temp_in, d_s, d_t, yield_scale_e):
        """Spatial (mid-frame TL or small-strain) effective-stress update from ``sigv_eff_prev``.

        Returns ``(sigv_np1, sigv_eff_np1, peeq_new, edot_new, temp_new, dep)``: the degraded and
        the effective stress. Composition off: ``d_s`` / ``d_t`` go to the constitutive model,
        which degrades internally. Composition on: the call is PF-agnostic at the undegraded
        yield, and the brick degrades its (spatial) result once.
        """
        if ti.static(self._compose_pf_degradation):
            s, p, e, t, _vm, pl = self.Sim.Constit.Closest_Point_Projection(
                Dv,
                sigv_eff_prev,
                peeq_in,
                temp_in,
                self.Sim.dt_field[None],
                yield_scale=yield_scale_e,
            )
            return self._compose_degraded_stress(s, d_s, d_t), s, p, e, t, pl
        else:
            s, s_eff, p, e, t, _vm, pl = self.Sim.Constit.Closest_Point_Projection_eff(
                Dv,
                sigv_eff_prev,
                peeq_in,
                temp_in,
                self.Sim.dt_field[None],
                d_s=d_s,
                d_t=d_t,
                yield_scale=yield_scale_e,
            )
            return s, s_eff, p, e, t, pl

    @ti.func
    def _tl_mid_alg_tangent(self, Dv, sigv_mid_prev, peeq_in, temp_in, d_s, d_t, yield_scale_e):
        """Mid-frame algorithmic tangent; same contract and argument order as ``_tl_mid_stress_update``."""
        if ti.static(self._compose_pf_degradation):
            return self.Sim.Constit.get_Cep_cpp_alg(
                Dv,
                sigv_mid_prev,
                peeq_in,
                temp_in,
                self.Sim.dt_field[None],
                yield_scale=yield_scale_e,
            )
        else:
            return self.Sim.Constit.get_Cep_cpp_alg(
                Dv, sigv_mid_prev, peeq_in, temp_in, self.Sim.dt_field[None], d_s=d_s, d_t=d_t
            )

    @ti.func
    def _end_continuum_tangent(
        self, stress_eff, peeq_end, temp_end, edot_eq, d_s, d_t, yield_scale_e
    ):
        """End-state continuum tangent (element dump) at the EFFECTIVE stress; same contract as ``_tl_mid_alg_tangent``."""
        if ti.static(self._compose_pf_degradation):
            return self.Sim.Constit.get_Cep_cpp(
                stress_eff,
                peeq_end,
                temp_end,
                edot_eq,
                self.Sim.dt_field[None],
                yield_scale=yield_scale_e,
            )
        else:
            return self.Sim.Constit.get_Cep_cpp(
                stress_eff,
                peeq_end,
                temp_end,
                edot_eq,
                self.Sim.dt_field[None],
                d_s=d_s,
                d_t=d_t,
            )

    @ti.func
    def _trace_voigt(self, stress_voigt):
        """tr(sigma) of a tensorial-Voigt stress; selects the brick's tension/compression branch."""
        return stress_voigt[0] + stress_voigt[1] + stress_voigt[2]

    @ti.func
    def _compose_degraded_spatial_tangent(self, Cep_intact, tr_sigma, d_s, d_t):
        """Degrade the intact corotated SPATIAL tangent through the brick; must run before the PK2 push.

        ``tr_sigma`` selects the tension/compression branch; the degradation weights are positive,
        so the stored (degraded) trace selects the same branch as the intact one.
        """
        return self._pf_damage.degrade_spatial_tangent(
            Cep_intact,
            self.Sim.Constit.StressModel.elastic.get_Lmat(self.Sim.Constit.is_eng),
            tr_sigma,
            d_s,
            d_t,
        )

    @ti.func
    def _compose_degraded_stress(self, stress_intact, d_s, d_t):
        """Degrade an intact spatial (Cauchy or Kirchhoff) Voigt stress through the brick (ws / wt split).

        Must not be applied to PK2: S = J F^-1 sigma F^-T mixes deviatoric and volumetric parts.
        """
        return self._pf_damage.degrade_stress(stress_intact, d_s, d_t)

    @ti.func
    def _compose_degraded_tangent(self, Cep_dev_eff, K_el, v, tr_sigma, d_s, d_t):
        """Degrade the consistent tangent through the brick (ws on the deviatoric, wt on the volumetric block)."""
        return self._pf_damage.degrade_tangent_from_damage(Cep_dev_eff, K_el, v, tr_sigma, d_s, d_t)
