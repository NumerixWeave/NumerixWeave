"""Mechanical + phase-field integrator, degraded-elastic variant: ``MechanicalPFIntegrator``.

Stress is sigma = g(phi) C_el : eps (small strain) or S = g(phi) C_el : E (degraded SVK,
TL), with g from the ``UniPF_Frac`` adapter; no return mapping and no PEEQ / EPrate /
El_Temp fields. Phase-field kernels come from ``PFIntegratorBase``.

A law built with a tension/compression split (``mechanical_degradation: spectral`` or
``modal_amor``; the ticonstit capability ``eval_spectral_pf``) takes its small-strain stress and
consistent fixed-phi tangent from that split instead (experimental: small strain, no
eigenstrain, f64; the schema refuses the rest).

With a bound eigenstrain (``bind_eigenstrain``) the degraded law receives ``eps - eps*(T)`` or
``F F*^-1(T)`` (TL, response pulled back to the reference configuration), and the spall drive
reads the same mechanical strain. The operator factory binds it under quasi-static mechanics;
the stagger then evaluates the drive after each pass's solve and commits only the last pass of
an accepted step (``PFIntegratorBase.update_history``).
"""

import taichi as ti

from ticonstit.utils.tensor_spectral import r4_to_voigt6_minor_sym

from ._abs_force import AbsForceMixin
from ._block_jacobi_assembly import BlockJacobiAssemblerMixin, DiagonalJacobiPreconditionerMixin
from ._pf_base import PFIntegratorBase
from ._tl_assembly import TLAssemblerMixin


@ti.data_oriented
class MechanicalPFIntegrator(
    AbsForceMixin,
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
    PFIntegratorBase,
    TLAssemblerMixin,
):
    """Degraded-elastic mechanical + phase-field integrator (small strain or TL)."""

    ABS_FORCE_SCATTER = True

    CONSISTENT_TL_TANGENT_REFUSAL = (
        "the degraded-elastic phase-field integrator has no corotational closest-point step"
    )

    def __init__(self, Sim, *, constitutive=None, element_ids=None, phase_support=None):
        super().__init__(
            Sim,
            constitutive=constitutive,
            element_ids=element_ids,
            phase_support=phase_support,
        )
        # Kinematics switches; the factory overwrites them before JIT.
        self._formulation = "small_strain"
        self._geometric_stiffness = False

    @property
    def _mechanical_split(self):
        """True when the bound law carries a tension/compression split (a Python bool for ``ti.static``)."""
        return callable(getattr(self._constitutive, "eval_spectral_pf", None))

    def _require_split_kinematics(self):
        if self._mechanical_split and (self._formulation != "small_strain" or self._eig_on):
            raise NotImplementedError(
                "The spectral / modal-Amor mechanical split is implemented for small strain "
                "without eigenstrain only (formulation="
                f"{self._formulation!r}, eigenstrain={'on' if self._eig_on else 'off'})."
            )

    def Calc_Element_Stiffness(self):
        """Assemble element tangents and the raw global diagonal ``Sim.GlobalDiag`` (zeroed per assembly).

        ``Sim.debug.assemble_full_K`` fills both triangles instead of mirroring (diagnostic).
        """
        self._require_split_kinematics()
        if not self._owned:
            self.Sim.GlobalDiag.fill(0.0)
        # The total-Lagrangian tangent fills both triangles for either value of ``mirror``.
        if self._tl_split_route():
            self._tl_assemble_split(self._owned_count, pk1=False)
            return
        mirror = not self.Sim.debug.assemble_full_K
        self._calc_element_stiffness_kernel(self._owned_count, mirror)

    @ti.func
    def _tl_pk2_at(self, element, GPi):
        """Degraded St. Venant-Kirchhoff stress and tangent of one point, as in ``get_E_tangent``."""
        C_el = self._constitutive.StressModel.elastic.get_Lmat(self._constitutive.is_eng)
        PhiVec = self._gather_phase(element, self._phase_element_row(element), self.Sim.Phi)
        g_phi = self._degradation(self.Sim.element.val_at_GP(GPi, PhiVec))
        C_deg = g_phi * self._eig_svk_tangent(element, GPi, C_el)
        S_pk2 = ti.Matrix.zero(self.float_ti, 3, 3)
        if ti.static(self._geometric_stiffness):
            E, F, _J = self.Sim.element.get_E(
                GPi, self.Sim.get_el_pos(element), self.Sim.getU(element)
            )
            S = g_phi * (C_el @ E)
            if ti.static(self._eig_on):
                S = g_phi * self._eig_svk_pk2(element, GPi, F, C_el)
            S_pk2 = self.Sim.element.from_voigt(S)
        return S_pk2, C_deg, True

    @ti.kernel
    def _calc_element_stiffness_kernel(self, stop: ti.i32, mirror: ti.template()):
        """Kernel of ``Calc_Element_Stiffness``; ``mirror=False`` assembles every (i, j) pair."""
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            Nodes_xyz = self.Sim.get_el_pos(element)
            PhiVec = self._gather_phase(element, self._phase_element_row(element), self.Sim.Phi)
            self.get_E_tangent(element, Nodes_xyz, PhiVec, mirror)
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )

    def Calc_Inner_Force(self):
        """Accumulate the owned degraded-elastic force and write stress and strain."""
        self._require_split_kinematics()
        self._calc_inner_force_range(self._owned_count)

    @ti.kernel
    def _calc_inner_force_range(self, stop: ti.i32):
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            Forc_mat = self.Sim.element.NvecU(0.0)
            PhiVec = self._gather_phase(element, self._phase_element_row(element), self.Sim.Phi)

            # Constant elastic stiffness, hoisted out of the GP loop.
            C_el = self._constitutive.StressModel.elastic.get_Lmat(self._constitutive.is_eng)

            for GPi in ti.ndrange(self.Sim.element.nGP):
                phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
                g_phi = self._degradation(phi_at_gp)

                if ti.static(self._formulation == "total_lagrangian"):
                    # Degraded SVK: S = g(phi) C_el : E; raw S goes to the mixin (it applies the Voigt metric).
                    E, F, _Jdet = self.Sim.element.get_E(GPi, Nodes_xyz, dU)
                    B = self.Sim.element.get_B(GPi, Nodes_xyz)
                    BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, dU)
                    S = g_phi * (C_el @ E)
                    if ti.static(self._eig_on):
                        S = g_phi * self._eig_svk_pk2(element, GPi, F, C_el)
                    vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                    Forc_mat += self._tl_internal_force(S, B, BNL, vol0)

                    # Outputs: Cauchy stress in Sim.Stress, Green-Lagrange strain in Sim.Strain.
                    Jf = F.determinant()
                    sigma = (1.0 / Jf) * (F @ self.Sim.element.from_voigt(S) @ F.transpose())
                    self.Sim.Stress[element, GPi] = self.Sim.element.to_voigt(sigma)
                    self.Sim.Strain[element, GPi] = E
                else:
                    # sigma = g(phi) C_el : eps from the total strain, recomputed each step; adding to
                    # Stress0 would double-count the elastic part every substep.
                    B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)

                    mech_strain = total_strain
                    if ti.static(self._eig_on):
                        mech_strain = self._eig.small_strain(
                            total_strain, self._eig_x(element, GPi), self._eig_Q(element)
                        )
                    stress_new = g_phi * (C_el @ mech_strain)
                    if ti.static(self._mechanical_split):
                        sigma, _C, _psi_p, _psi_m = self._constitutive.eval_spectral_pf(
                            self.Sim.element.from_voigt(mech_strain), phi_at_gp
                        )
                        stress_new = self.Sim.element.to_voigt(sigma)

                    self.Sim.Strain[element, GPi] = total_strain
                    self.Sim.Stress[element, GPi] = stress_new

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

    def Mat_Vec_Ku(self, x, Ax):
        """Accumulate the owned mechanical matvec from the stored element tangents."""
        self._mat_vec_ku_range(x, Ax, self._owned_count, not self._owned)

    @ti.kernel
    def _mat_vec_ku_range(
        self, x: ti.template(), Ax: ti.template(), stop: ti.i32, clear: ti.template()
    ):
        if ti.static(clear):
            Ax.fill(0.0)
        ti.loop_config(block_dim=256)
        for index, vi in ti.ndrange(stop, self.nverts * self.dim):
            element = self._element_from_range(index)
            node_i = self.Sim.ICON[element, vi // 3]
            comp_i = vi % 3
            temp_res = 0.0
            for vj in range(self.nverts * self.dim):
                node_j = self.Sim.ICON[element, vj // 3]
                comp_j = vj % 3
                temp_res += self.Sim.Ktangent[element, vi, vj] * x[node_j][comp_j]

            ti.atomic_add(Ax[node_i][comp_i], temp_res)

    # Precon_Ku comes from DiagonalJacobiPreconditionerMixin.

    @ti.func
    def _degradation(self, phi):
        """Scalar degradation g(phi) from PF_ASB if present, else PF_Spall (same omega / kappa in single-material PF)."""
        g = 1.0
        if ti.static(self._constitutive.has_asb):
            g = self._constitutive.PF_ASB.degradation(phi)
        elif ti.static(self._constitutive.has_spall):
            g = self._constitutive.PF_Spall.degradation(phi)
        return g

    @ti.func
    def get_E_tangent(self, element, Nodes_xyz, PhiVec, mirror: ti.template() = False):
        """Element tangent K_e = sum_gp B^T (g(phi) M C_el) B dV, or the degraded-SVK TL tangent.

        ``mirror=True`` fills one triangle and mirrors it; ``mirror=False`` fills both (debug).
        """
        # Constant elastic stiffness, hoisted out of the GP loop.
        C_el = self._constitutive.StressModel.elastic.get_Lmat(self._constitutive.is_eng)

        K_local = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, self.nverts * self.dim)
        if ti.static(self._formulation == "total_lagrangian"):
            dU = self.Sim.getU(element)
            for GPi in ti.ndrange(self.Sim.element.nGP):
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
                g_phi = self._degradation(phi_at_gp)

                _J, grad = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                C_deg = g_phi * self._eig_svk_tangent(element, GPi, C_el)
                self._tl_accumulate_material(K_local, C_deg, grad, dU, vol0)
                if ti.static(self._geometric_stiffness):
                    E, F_gp, _J = self.Sim.element.get_E(GPi, Nodes_xyz, dU)
                    S = g_phi * (C_el @ E)
                    if ti.static(self._eig_on):
                        S = g_phi * self._eig_svk_pk2(element, GPi, F_gp, C_el)
                    S_pk2 = self.Sim.element.from_voigt(S)
                    self._tl_accumulate_geometric(K_local, S_pk2, grad, vol0)
        else:
            dU_split = self.Sim.getU(element)

            for GPi in ti.ndrange(self.Sim.element.nGP):
                Vwgt = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                B = self.Sim.element.get_B(GPi, Nodes_xyz)

                phi_at_gp = self.Sim.element.val_at_GP(GPi, PhiVec)
                g_phi = self._degradation(phi_at_gp)
                C_gp = g_phi * C_el
                if ti.static(self._mechanical_split):
                    # Fixed-phi split tangent on symmetric strain increments (tensorial-Voigt strain to
                    # stress); the Miehe C_alg is not minor-symmetric in its last pair.
                    _B, strain_gp = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU_split)
                    _s, C_alg, _psi_p, _psi_m = self._constitutive.eval_spectral_pf(
                        self.Sim.element.from_voigt(strain_gp), phi_at_gp
                    )
                    C_gp = r4_to_voigt6_minor_sym(C_alg)

                self._small_strain_point(K_local, C_gp, B, Vwgt, mirror)

        self._store_tangent(element, K_local)
