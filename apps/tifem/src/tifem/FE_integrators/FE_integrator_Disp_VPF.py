"""Mechanical integrator for explicit viscoplastic + phase-field runs: ``MechanicalVPFIntegrator``.

Damage enters the return map through ``_select_damage_pair``: Phi -> d_t (spall) and
Phi_shear -> d_s (ASB) when ``_coupled_pf`` is True, otherwise both slots get Phi. The return is
effective-stress plasticity: it carries ``Sim.Stress_eff`` (archive ``Stress_eff0``) and writes
its degraded image to ``Sim.Stress``. With an EOS on the material the return is ticonstit's
``CPP_EOS_eff`` (Zhang 2023 eqs. 29-32): pressure from the Mie-Grueneisen EOS at the kinematic
``J`` (``det F``; ``exp(tr eps)`` on small strain) and the per-GP internal energy ``Sim.E_int_eos``.
The PF kernels live on a separate ``ViscoplasticPFIntegrator``. TL uses the corotational
Hughes-Winget route; explicit dynamics assembles no TL tangent. Strategies write ``Sim.dt``.
F-bar (``_fbar_mode``, TL only): the return sees ``D_bar = dev D + tr(D_bar)/3 I``, the volume
readers see the element ``J_bar`` and the internal force is the variationally consistent one
(``FBarKinematicsMixin``; docs/apps/tifem/workflows/fbar-hex8.md).

With ``enable_hourglass_control`` (TL only) the one-point HEX8 uses the element mean gradient
and adds the incremental, state-scaled objective stabilisation of ``HourglassAssemblerMixin``:
its scale is the step's deviatoric tangent ratio (ticonstit) times the deviator's damage
factor (ticonstit ``PFDamageCoupling``). See docs/apps/tifem/workflows/hourglass-control.md.
One-point + hourglass and full integration + F-bar exclude each other (``_hourglass_route_error``).

Element erosion (``ErosionMixin``, ``damage.erosion``): an eroded element is skipped by
``Calc_Inner_Force`` and ``lumped_mass_matrix``; the element work feeds the erosion ledger.
Under ``mode: compression_only`` it keeps its mass and carries only its compressive pressure.
``EOS.energy == "full"`` swaps in ``_gp_stress_update_eos_full`` (``J_n`` for the ``-p dJ`` work).

Inverted Gauss points (TL, per-integrator route): the return reads the point's own
mid-configuration gradient and the force its current ``F``, both through an inverse that does
not exist once ``det F <= 0``. A live point with ``det F <= 0`` at the end of the step or at
the mid-step configuration is therefore skipped (no return, no force, state unchanged). When
``damage.erosion.min_jacobian`` will erode its element at the end of the step that is all;
otherwise the point is recorded and the step driver stops the run with
``gp_inversion_failure``. The grouped (owned) route checks the same points through its
material failure flag.

Experimental crack-normal spall closure (``_crack_normal``, ``deviatoric_spall_closure:
crack_normal``): the return sees ``d_t = 0`` and its spatial stress loses ``(1 - wt)`` of the
normal traction on a per-GP crack normal ``Sim.CrackN`` frozen at onset (ticonstit
``crack_normal_update`` / ``degrade_stress_crack_normal``). F-bar, HEX20 and the small-strain
branch carry it; the factory refuses it with hourglass control or an EOS.
"""

import taichi as ti
import taichi.math as tm

from ticonstit.bricks.damage_coupling import (
    PFDamageCoupling,
    crack_normal_update,
    degrade_stress_crack_normal,
    degrade_tangent_crack_normal,
)
from tisolvers.utils.reductions import finite_as

from ..Elements.Kinematics import TLCorotated
from ._block_jacobi_assembly import (
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
)
from ._erosion import ErosionMixin
from ._fbar_kinematics import FBarKinematicsMixin
from ._hourglass_assembly import HourglassAssemblerMixin
from ._pf_drive_accumulation import PFDriveAccumulatorMixin
from ._plastic_heat_source import PlasticHeatSourceMixin
from ._tl_assembly import TLAssemblerMixin


@ti.data_oriented
class MechanicalVPFIntegrator(
    BlockJacobiAssemblerMixin,
    DiagonalJacobiPreconditionerMixin,
    TLAssemblerMixin,
    PFDriveAccumulatorMixin,
    FBarKinematicsMixin,
    HourglassAssemblerMixin,
    ErosionMixin,
    PlasticHeatSourceMixin,
):
    """Mechanical integrator for viscoplasticity with phase-field degradation (small strain or corotational TL)."""

    CONSISTENT_TL_TANGENT_REFUSAL = (
        "the dual-field phase-field mechanics (separate spall and shear damage, equation of "
        "state, F-bar, erosion) is not differentiated; only the single-field implicit "
        "phase-field plastic integrator is"
    )

    def __init__(self, Sim):
        self.Sim = Sim
        # Only attributes used in kernel loop bounds / matrix sizes; resolved at JIT.
        self.dim = Sim.dim
        self.float_ti = Sim.default_fp
        self.NELM = Sim.NELM
        self.nverts = Sim.nverts
        self._constit = None
        self._owned_ids = None
        self._owned = False
        self._owned_count = self.NELM
        self._phase_inactive = False
        element = getattr(Sim, "element", None)
        self.nGP_full = getattr(element, "nGP_full", getattr(element, "nGP", 0))
        self.GPs_Full = getattr(element, "GPs_Full", getattr(element, "GPs", None))
        self.has_rho_by_mat = hasattr(Sim, "rho_by_mat") and hasattr(Sim, "mat_id_ti")
        # GP strain rate: write-only here, so the explicit route does not allocate it.
        self._store_eprate = hasattr(Sim, "EPrate")
        # Kinematics switches, overwritten by the factory before the first JIT.
        self._formulation = "small_strain"
        self._geometric_stiffness = False
        # Coupled damage mode; a Python bool so ti.static folds it (never a ti.i32). The
        # factory sets it for pf_type == "coupled" before the first JIT.
        self._coupled_pf = False
        # Hughes-Winget corotational helper, in the element float type (never hard-code f64).
        self._kinematics = TLCorotated(float_ti=self.float_ti)
        # Compile-time composition mode. False: degradation stays inside Closest_Point_Projection
        # via d_s / d_t. True (not yet set by any production path): a PF-agnostic anisotropic EVP
        # block is degraded through the _compose_* seams; certified for isotropic elasticity only.
        self._compose_pf_degradation = False
        # Experimental crack-normal spall closure: the return map gets d_t = 0 and its result
        # loses (1 - wt) of the normal traction on the fixed crack normal Sim.CrackN (end frame,
        # zero until frozen). Python bool set by the factory before the first JIT.
        self._crack_normal = False
        self._bind_material_response()
        # One-point HEX8 hourglass control (HourglassAssemblerMixin), bound before the first JIT.
        self._hg_init()
        # Phase-field element erosion (ErosionMixin), enabled by the factory before the first JIT.
        self._erosion_init()
        # Inverted Gauss points on the per-integrator TL route (``gp_inversion_failure``): how
        # many were seen, and the first one's element and point index and its det F at the end
        # of the step and at the mid-step configuration.
        self._inv_count = ti.field(ti.i32, shape=())
        self._inv_where = ti.field(ti.i32, shape=2)
        self._inv_det = ti.field(self.float_ti, shape=2)

    def set_constitutive_group(self, constitutive, owned_ids):
        """Bind the concrete return map and its device field of original element indices."""
        self._constit = constitutive
        self._owned_ids = owned_ids
        self._owned = True
        self._owned_count = int(owned_ids.shape[0])
        self._phase_inactive = not (constitutive.has_spall or constitutive.has_asb)
        self._bind_material_response()

    def _bind_material_response(self):
        """Bind the owner's EOS, degradation and path drive before JIT."""
        constit = self._constitutive
        self._pf_damage = PFDamageCoupling.from_constitutive(constit)
        self._eos_stress = bool(getattr(constit, "has_eos", False))
        eos = getattr(getattr(constit, "StressModel", None), "EOS", None)
        self._eos_energy_full = self._eos_stress and (
            getattr(eos, "energy_mode", "plastic_work") == "full"
        )
        if self._eos_energy_full:
            self._gp_stress_update = self._gp_stress_update_eos_full
        elif "_gp_stress_update" in self.__dict__:
            del self._gp_stress_update
        self._bind_pf_drive_accumulators(
            self.Sim, eos_stress=self._eos_stress, constitutive=constit
        )

    @property
    def _constitutive(self):
        if self._constit is None:
            return getattr(self.Sim, "Constit", None)
        return self._constit

    @ti.func
    def _element_from_range(self, index):
        element = index
        if ti.static(self._owned):
            element = self._owned_ids[index]
        return element

    def _hourglass_route_error(self):
        """The incremental stabilisation covers the TL corotational effective-stress return only."""
        if self._formulation != "total_lagrangian":
            return (
                f"the VPF route supports formulation 'total_lagrangian' only (got "
                f"'{self._formulation}')"
            )
        if getattr(self, "_fbar_mode", None) is not None:
            return (
                "F-bar (mesh.volumetric='fbar') is the fully integrated alternative; it does not "
                "compose with the one-point stabilisation"
            )
        if self._compose_pf_degradation:
            return "the PF-agnostic composition seam (_compose_pf_degradation) is not supported"
        constit = getattr(self.Sim, "Constit", None)
        if not callable(getattr(constit, "deviatoric_tangent_shear_ratio", None)):
            return (
                f"the bound law ({type(constit).__name__}) does not provide "
                "deviatoric_tangent_shear_ratio"
            )
        if bool(getattr(constit, "has_eos", False)) and not callable(
            getattr(constit, "eos_closure_mean_stress", None)
        ):
            return (
                f"the bound EOS law ({type(constit).__name__}) does not provide "
                "eos_closure_mean_stress"
            )
        return ""

    def enable_hourglass_control(self, basis, stabilisation, mean_gradients, volume):
        """Bind the factors (``HourglassAssemblerMixin``) and allocate the incremental state."""
        HourglassAssemblerMixin.enable_hourglass_control(
            self, basis, stabilisation, mean_gradients, volume
        )
        self._hg_enable_incremental_state()

    def lumped_mass_matrix(self):
        """Lump mass over the owned spans, or the whole mesh on the single-law route."""
        self._lumped_mass_range(self._owned_count)

    @ti.kernel
    def _lumped_mass_range(self, stop: ti.i32):
        """HRZ-lumped nodal mass over the full quadrature set, rescaled to the element's integrated mass.

        Density is per material when ``sim.rho_by_mat`` / ``sim.mat_id_ti`` exist. The Jacobian
        is rebuilt from ``get_dN`` because the reduced-set ``Jacobian_mat`` table is out of bounds
        for GPi >= nGP (e.g. HEX20).
        """
        if ti.static(not self._owned):
            self.Sim.Mass.fill(0.0)
        for index in range(stop):
            element = self._element_from_range(index)
            # An eroded element's mass leaves its nodes (erosion recomputes the lump); a
            # pressure-only one (compression_only, latch 1) keeps it.
            if ti.static(self._erosion):
                if ti.static(self._ero_pressure_only):
                    if self._eroded[element] == 2:
                        continue
                else:
                    if self._eroded[element] != 0:
                        continue
            el_mass = self.Sim.element.Nvec(0.0)
            tot_mass = 0.0
            nodes_xyz = self.Sim.get_el_pos(element)
            # ti.static if/else, not assign-then-overwrite: the StressModel.elastic.rho chain is
            # resolved at AST build, so it would fail for laws without a StressModel even when
            # rho_by_mat is present.
            rho = 0.0
            if ti.static(self.has_rho_by_mat):
                rho = self.Sim.rho_by_mat[self.Sim.mat_id_ti[element]]
            else:
                rho = self._constitutive.StressModel.elastic.rho

            for GPi in range(self.nGP_full):
                xi = self.GPs_Full[GPi][0]
                eta = self.GPs_Full[GPi][1]
                zeta = self.GPs_Full[GPi][2]
                SF = self.Sim.element.SF(xi, eta, zeta)
                # Inline Jacobian: the dN_qp table only covers the reduced set.
                dN_dxi = self.Sim.element.get_dN(xi, eta, zeta)
                J = nodes_xyz.transpose() @ dN_dxi
                gp_vol = self.GPs_Full[GPi][3] * ti.abs(J.determinant())
                tot_mass += gp_vol * rho
                for vert in range(self.nverts):
                    el_mass[vert] += SF[vert] * SF[vert] * gp_vol * rho

            alpha = 1.0
            if el_mass.sum() > 0.0:
                alpha = tot_mass / el_mass.sum()

            for vert in range(self.nverts):
                self.Sim.Mass[self.Sim.ICON[element, vert]] += el_mass[vert] * alpha

    def Calc_Element_Stiffness(self):
        """Assemble element tangents K = B^T C_ep B (small strain) into ``Sim.Ktangent`` and the raw diagonal into ``Sim.GlobalDiag``.

        ``GlobalDiag`` is zeroed on every reassembly. ``Sim.debug.assemble_full_K`` fills both
        triangles without the symmetry mirror (diagnostic).
        """
        self.Sim.GlobalDiag.fill(0.0)
        if self.Sim.debug.assemble_full_K:
            self._calc_element_stiffness_kernel(False)
        else:
            self._calc_element_stiffness_kernel(True)

    @ti.kernel
    def _calc_element_stiffness_kernel(self, mirror: ti.template()):
        """Kernel body of ``Calc_Element_Stiffness``; ``mirror=False`` is the debug full-pair assembly."""
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(self.NELM):
            Nodes_xyz = self.Sim.get_el_pos(element)
            PhiVec_spall = self._spall_nodal_phase(element)
            self.get_E_tangent(element, Nodes_xyz, PhiVec_spall, mirror)
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )

    def Calc_Inner_Force(self):
        """Assemble internal force and update history once per owned element."""
        self._calc_inner_force_range(self._owned_count)

    @ti.kernel
    def _calc_inner_force_range(self, stop: ti.i32):
        """Assemble the internal force F_int = int B^T sigma dV and update the GP state.

        TL: corotational Hughes-Winget route, ``Sim.Stress`` holds end-frame Cauchy and
        ``Sim.Strain`` Green-Lagrange. Small strain: the increment is passed as a rate. Both
        read the live PEEQ / El_Temp (no archive on the explicit path); no tangent is touched.
        Both add the step's PF drive increments (``_accumulate_pf_drive``) from the return map.
        The return starts from the archived effective stress ``Stress_eff0``. Erosion: an eroded
        element contributes no force and leaves its state untouched (only its release work); a
        pressure-only one (``compression_only``) contributes ``_erosion_pressure_force``.
        """
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            if ti.static(self._erosion):
                if self._eroded[element] != 0:
                    if ti.static(self._ero_pressure_only):
                        if self._eroded[element] == 1:
                            self._erosion_pressure_force(element)
                        else:
                            self._erosion_release_work(element)
                    else:
                        self._erosion_release_work(element)
                    for GPi in range(self.Sim.element.nGP):
                        self._clear_plastic_heat(element, GPi)
                    continue
            Nodes_xyz = self.Sim.get_el_pos(element)
            dU = self.Sim.getU(element)
            Forc_mat = self.Sim.element.NvecU(0.0)
            PhiVec_spall = self._spall_nodal_phase(element)

            # Per-element yield-strength scatter; folds to 1.0 at JIT when not configured.
            yield_scale_e = 1.0
            if ti.static(hasattr(self.Sim, "yield_scale_by_elem")):
                yield_scale_e = self.Sim.yield_scale_by_elem[element]

            if ti.static(self._formulation == "total_lagrangian"):
                # Mid-configuration kinematics: D1 = U_n (Displacement0), D2 = U_{n+1},
                # xyz_mid = X + (D1 + D2)/2, dUdt = (D2 - D1)/dt; live PEEQ / El_Temp.
                D2 = dU
                D1 = self.Sim.getU0(element)
                xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
                dUdt = (D2 - D1) / self.Sim.dt_field[None]
                # F-bar element dilatation (folds to the per-GP values when off): J_bar at both
                # step ends, g_bar at n+1 for the force, tr D_bar from the mid-configuration g_bar.
                Jbar_np1 = 1.0
                Jbar_n = 1.0
                trD_bar = 0.0
                g_bar_np1 = dU * 0.0
                p_bar_resultant = 0.0
                # Stiffness scale of the hourglass stabilisation, set at the (single) point.
                hg_scale = 1.0
                if ti.static(self._fbar):
                    Jbar_np1, g_bar_np1 = self._fbar_element(element, Nodes_xyz, D2)
                    _Jbar_mid, g_bar_mid = self._fbar_element(element, Nodes_xyz, 0.5 * (D1 + D2))
                    for a, i in ti.ndrange(self.nverts, 3):
                        trD_bar += g_bar_mid[a, i] * dUdt[a, i]
                    if ti.static(self._acc_eos_full):
                        Jbar_n, _g_bar_n = self._fbar_element(element, Nodes_xyz, D1)
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    d_s, d_t = self._select_damage_pair(element, GPi, PhiVec_spall)
                    # Hourglass control: F and det F of the element mean gradient, which is the
                    # element J, so the _volumetric_J seam keeps it (J_bar is F-bar's only).
                    F, detF, detF_mid, dN_dX, dN_dxyz_mid = self._tl_point_kinematics(
                        element, GPi, Nodes_xyz, xyz_mid, D1, D2
                    )
                    if ti.static(not self._owned):
                        # The inverses below do not exist at an inverted point (the negated
                        # test also catches NaN): skip it, and record it unless erosion takes
                        # its element at the end of the step.
                        if not (detF > 0.0 and detF_mid > 0.0):
                            if not self._gp_inversion_erodes(element):
                                if ti.atomic_add(self._inv_count[None], 1) == 0:
                                    self._inv_where[0] = element
                                    self._inv_where[1] = GPi
                                    self._inv_det[0] = detF
                                    self._inv_det[1] = detF_mid
                            continue
                    if ti.static(self._owned):
                        valid = finite_as(detF, self.float_ti) and detF > 0.0
                        for a, i in ti.static(ti.ndrange(self.nverts, 3)):
                            valid = valid and finite_as(dN_dxyz_mid[a, i], self.float_ti)
                        if not valid:
                            ti.atomic_max(self._constit.simulation_failed_flag[None], 1)
                            continue
                    J_vol = self._volumetric_J(detF, Jbar_np1)
                    if ti.static(self._owned and self._eos_energy_full):
                        if not self._constit.check_full_eos_step(
                            self._start_volume_ratio(element, GPi), J_vol
                        ):
                            continue
                    _L, D, _dR, R_half = self._kinematics.kinematics_and_rotation(
                        dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
                    )
                    if ti.static(self._fbar):
                        # L_bar = L + (tr D_bar - tr D)/3 I: same spin (R_half), element dilatation.
                        D = D + (trD_bar - D.trace()) / 3.0 * tm.eye(3)
                    sigv_prev, Dv = self._kinematics.stress_to_voigt_MID(
                        self.Sim.Stress_eff0[element, GPi], D, R_half
                    )
                    # Start-of-step EOS energy: the return tests its spall closure with it, and
                    # _gp_stress_update overwrites it; the hourglass scale tests the same closure.
                    E_eos_n = 0.0
                    if ti.static(self._hourglass_control and self._eos_stress):
                        E_eos_n = self.Sim.E_int_eos[element, GPi]
                    sigv_mid_np1, sigv_eff_mid, peeq_new, edot_new, temp_new, _vm_new, dep_new = (
                        self._gp_stress_update(
                            element,
                            GPi,
                            Dv,
                            sigv_prev,
                            d_s,
                            self._return_map_d_t(d_t),
                            yield_scale_e,
                            J_vol,
                        )
                    )
                    if ti.static(self._crack_normal):
                        # The stored normal rotates with the stress: end frame n -> mid -> end.
                        sigv_mid_np1, n_store = self._crack_normal_split(
                            sigv_mid_np1,
                            sigv_eff_mid,
                            R_half @ self.Sim.CrackN[element, GPi],
                            d_s,
                            d_t,
                        )
                        self.Sim.CrackN[element, GPi] = R_half @ n_store
                    # The split commutes with the rotation: both images rotate to the end frame.
                    sigv_end = self._kinematics.update_stress_voigt_from_MID(sigv_mid_np1, R_half)
                    sigv_eff_end = self._kinematics.update_stress_voigt_from_MID(
                        sigv_eff_mid, R_half
                    )
                    if ti.static(self._owned):
                        valid = (
                            finite_as(peeq_new, self.float_ti)
                            and finite_as(edot_new, self.float_ti)
                            and finite_as(temp_new, self.float_ti)
                        )
                        for i in ti.static(range(6)):
                            valid = (
                                valid
                                and finite_as(sigv_end[i], self.float_ti)
                                and finite_as(sigv_eff_end[i], self.float_ti)
                            )
                        if not valid:
                            ti.atomic_max(self._constit.simulation_failed_flag[None], 1)
                            continue
                    # PF drive increments; the EOS path integral needs ln J at both step ends.
                    lnJ_n = 0.0
                    lnJ_np1 = 0.0
                    if ti.static(self._acc_eos_full):
                        detF_n = self._tl_point_detF(element, GPi, Nodes_xyz, D1)
                        J_vol_n = self._volumetric_J(detF_n, Jbar_n)
                        lnJ_n = ti.log(ti.max(J_vol_n, 1.0e-12))
                        lnJ_np1 = ti.log(ti.max(J_vol, 1.0e-12))
                    self._accumulate_pf_drive(
                        element,
                        GPi,
                        self.Sim.PEEQ[element, GPi],
                        peeq_new,
                        edot_new,
                        self.Sim.El_Temp[element, GPi],
                        yield_scale_e,
                        dep_new,
                        sigv_end,
                        d_s,
                        d_t,
                        J_vol,
                        lnJ_n,
                        lnJ_np1,
                    )
                    # sigv_end is the degraded SPATIAL stress (the split does not commute with the
                    # PK2 pull-back). Pass RAW S_voigt: the mixin folds the Voigt metric; pre-multiplying double-counts shear.
                    sigma_end = self.Sim.element.from_voigt(sigv_end)
                    vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                    F_out = F
                    if ti.static(self._fbar):
                        # f_a += w J0 J_bar s grad_x N_a here; the pressure resultant
                        # w J0 J_bar p goes on g_bar_np1 after the GP loop.
                        p_gp = sigma_end.trace() / 3.0
                        s_dev = sigma_end - p_gp * tm.eye(3)
                        dN_dx = dN_dX @ F.inverse()
                        wJ = vol0 * J_vol
                        for a, i in ti.ndrange(self.nverts, 3):
                            acc = 0.0
                            for j in ti.static(range(3)):
                                acc += s_dev[i, j] * dN_dx[a, j]
                            Forc_mat[3 * a + i] += wJ * acc
                        p_bar_resultant += wJ * p_gp
                        F_out = ti.pow(ti.max(J_vol / detF, 1.0e-12), 1.0 / 3.0) * F
                    else:
                        S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
                        S_voigt = self.Sim.element.to_voigt(S_pk2)
                        B, BNL, vol0_op = self._tl_point_operators(element, GPi, Nodes_xyz, D2)
                        Forc_mat += self._tl_internal_force(S_voigt, B, BNL, vol0_op)
                    if ti.static(self._hourglass_control):
                        hg_scale = self._hg_point_scale(
                            sigv_eff_mid,
                            self.Sim.PEEQ[element, GPi],
                            peeq_new,
                            temp_new,
                            yield_scale_e,
                            d_s,
                            d_t,
                            J_vol,
                            E_eos_n,
                        )

                    # Sim.Stress: end-frame Cauchy; Sim.Strain: Green-Lagrange (of F_bar under F-bar).
                    self.Sim.Stress[element, GPi] = sigv_end
                    self.Sim.Stress_eff[element, GPi] = sigv_eff_end
                    self.Sim.PEEQ[element, GPi] = peeq_new
                    if ti.static(self._store_eprate):
                        self.Sim.EPrate[element, GPi] = edot_new
                    # Live El_Temp is the start-of-step value on this (explicit) route.
                    self._publish_plastic_heat(
                        element, GPi, self.Sim.El_Temp[element, GPi], temp_new
                    )
                    self.Sim.El_Temp[element, GPi] = temp_new
                    self.Sim.Strain[element, GPi] = self.Sim.element.green_strain_from_F(F_out)
                if ti.static(self._fbar):
                    # Dilatation term of the consistent force: (sum_g w J0 J_bar p_g) g_bar_a.
                    for a, i in ti.ndrange(self.nverts, 3):
                        Forc_mat[3 * a + i] += p_bar_resultant * g_bar_np1[a, i]
                # Stabilisation force, once per element (incremental objective form).
                if ti.static(self._hourglass_control):
                    Forc_mat += self._hg_incremental_force(element, D1, D2, hg_scale)
                if ti.static(self._erosion):
                    self._erosion_accumulate_work(element, Forc_mat, D1, D2)
            else:
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    d_s, d_t = self._select_damage_pair(element, GPi, PhiVec_spall)
                    # get_small_strain returns total strain; the return map takes the increment from Strain0.
                    B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)
                    dstrain = total_strain - self.Sim.Strain0[element, GPi]

                    # The return map multiplies its strain argument by dt, so the explicit route passes a rate.
                    cpp_strain = dstrain / self.Sim.dt_field[None]
                    # Small strain: V/V0 = exp(tr eps) (Zhang 2023 eq. 19).
                    # F-bar is TL-only (refused here by SimConfig): the seam keeps the GP value.
                    J_gp = ti.exp(total_strain[0] + total_strain[1] + total_strain[2])
                    J_np1 = self._volumetric_J(J_gp, J_gp)
                    stress_new, stress_eff_new, peeq_new, edot_new, temp_new, _vm_new, dep_new = (
                        self._gp_stress_update(
                            element,
                            GPi,
                            cpp_strain,
                            self.Sim.Stress_eff0[element, GPi],
                            d_s,
                            self._return_map_d_t(d_t),
                            yield_scale_e,
                            J_np1,
                        )
                    )
                    if ti.static(self._crack_normal):
                        stress_new, n_store = self._crack_normal_split(
                            stress_new, stress_eff_new, self.Sim.CrackN[element, GPi], d_s, d_t
                        )
                        self.Sim.CrackN[element, GPi] = n_store
                    # PF drive increments; small strain: J = 1, ln J ~ tr eps.
                    strain_n = self.Sim.Strain0[element, GPi]
                    self._accumulate_pf_drive(
                        element,
                        GPi,
                        self.Sim.PEEQ[element, GPi],
                        peeq_new,
                        edot_new,
                        self.Sim.El_Temp[element, GPi],
                        yield_scale_e,
                        dep_new,
                        stress_new,
                        d_s,
                        d_t,
                        1.0,
                        strain_n[0] + strain_n[1] + strain_n[2],
                        total_strain[0] + total_strain[1] + total_strain[2],
                    )

                    self.Sim.Stress[element, GPi] = stress_new
                    self.Sim.Stress_eff[element, GPi] = stress_eff_new
                    self.Sim.PEEQ[element, GPi] = peeq_new
                    if ti.static(self._store_eprate):
                        self.Sim.EPrate[element, GPi] = edot_new
                    # Live El_Temp is the start-of-step value on this (explicit) route.
                    self._publish_plastic_heat(
                        element, GPi, self.Sim.El_Temp[element, GPi], temp_new
                    )
                    self.Sim.El_Temp[element, GPi] = temp_new
                    # Total strain, read by output and by the PF spall driver.
                    self.Sim.Strain[element, GPi] = total_strain

                    dstress = stress_new - self.Sim.Stress0[element, GPi]

                    vol0 = self.Sim.Vol0[element, GPi]
                    Forc_mat += self.Sim.element.Domain_B_Tensor_voigt(
                        GPi, B, self.Sim.Stress0[element, GPi] + dstress, vol0
                    )

            for i in range(self.nverts):
                node = self.Sim.ICON[element, i]
                ti.atomic_add(self.Sim.Force[node].x, Forc_mat[i * 3])
                ti.atomic_add(self.Sim.Force[node].y, Forc_mat[i * 3 + 1])
                ti.atomic_add(self.Sim.Force[node].z, Forc_mat[i * 3 + 2])

    @ti.func
    def _tl_point_kinematics(self, element, GPi, Nodes_xyz, xyz_mid, D1, D2):
        """``(F, det F, det F_mid, dN/dX, dN/dx_mid)`` at ``GPi``; the element mean gradient under hourglass control.

        Stabilised: ``F = I + D2^T gbar``, ``dN/dX = gbar`` and the mid-configuration spatial
        gradient ``gbar Fmid^-1`` (``Fmid`` at ``(D1 + D2) / 2``), exact for affine fields.
        ``det F`` is then the element ``v / V0``. ``det F_mid`` is the volume ratio of the
        mid-step configuration whose inverse gives ``dN/dx_mid`` (the point's
        ``det(dx_mid/dxi) / det(dX/dxi)`` without hourglass control).
        """
        F = tm.eye(3)
        detF = F[0, 0]
        detF_mid = F[0, 0]
        dN_dX = ti.Matrix.zero(self.float_ti, self.nverts, 3)
        dN_dxyz_mid = ti.Matrix.zero(self.float_ti, self.nverts, 3)
        if ti.static(self._hourglass_control):
            F = self._hg_mean_F(element, D2)
            detF = F.determinant()
            if detF <= 0.0:
                ti.atomic_add(self.Sim.element._detF_inv_count[None], 1)
            dN_dX = self._hg_gbar[element]
            F_mid = self._hg_mean_F(element, 0.5 * (D1 + D2))
            detF_mid = F_mid.determinant()
            dN_dxyz_mid = dN_dX @ F_mid.inverse()
        else:
            det_J0, dN_dX, F, detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
            J_mid, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
            detF_mid = J_mid.determinant() / det_J0
        return F, detF, detF_mid, dN_dX, dN_dxyz_mid

    @ti.func
    def _gp_inversion_erodes(self, element):
        """True when ``min_jacobian`` erosion will take ``element`` at the end of this step.

        The end-of-step check reads the same current displacement, so an element with a point
        at ``det F <= 0 < min_jacobian`` is certain to erode; a point inverted only at the
        mid-step configuration may not be, and is reported.
        """
        erodes = False
        if ti.static(self._erosion and self._ero_use_jacobian):
            erodes = self._erosion_min_detF(element) < ti.static(self._ero_min_jacobian)
        return erodes

    def gp_inversion_failure(self):
        """Describe the inverted live Gauss points of the last force pass, or ``None``.

        One device read. A non-``None`` answer is an error for the caller: the points were
        skipped, which leaves the step without their stress, and no erosion criterion will
        remove them. The count is cleared once read.
        """
        if self._owned or self._formulation != "total_lagrangian":
            return None
        count = int(self._inv_count[None])
        if count == 0:
            return None
        element, gp = (int(v) for v in self._inv_where.to_numpy())
        det_end, det_mid = (float(v) for v in self._inv_det.to_numpy())
        self._inv_count[None] = 0
        return (
            f"{count} Gauss point(s) of live elements reached det F <= 0 (first: element index "
            f"{element}, Gauss point {gp}, det F = {det_end:.4g} at the end of the step, "
            f"{det_mid:.4g} at the mid-step configuration the stress return reads). The return "
            "and the internal force need the inverse of that point's deformation, which does "
            "not exist there. Set damage.erosion.min_jacobian so that such an element erodes, "
            "or use another element formulation (the one-point HEX8 with "
            "mesh.hourglass_control instead of mesh.volumetric: fbar, or a finer mesh)."
        )

    @ti.func
    def _tl_point_detF(self, element, GPi, Nodes_xyz, U):
        """det F at ``GPi`` for displacements ``U`` (mean gradient under hourglass control)."""
        detF = U[0, 0] * 0.0
        if ti.static(self._hourglass_control):
            detF = self._hg_mean_F(element, U).determinant()
        else:
            _J1, _dN1, _F1, detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, U)
        return detF

    @ti.func
    def _tl_point_operators(self, element, GPi, Nodes_xyz, U):
        """``(B, B_NL, weighted V0)`` at ``GPi``: mean-gradient operators over V0 under hourglass control."""
        B = self.Sim.element.Btype(0.0)
        BNL = self.Sim.element.Btype(0.0)
        vol0 = U[0, 0] * 0.0
        if ti.static(self._hourglass_control):
            gbar = self._hg_gbar[element]
            B = self.Sim.element.get_B_from_grad(gbar)
            BNL = self.Sim.element.get_BNL_from_grad(gbar, U)
            vol0 = self._hg_vol[element]
        else:
            B = self.Sim.element.get_B(GPi, Nodes_xyz)
            BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, U)
            vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
        return B, BNL, vol0

    @ti.func
    def _hg_point_scale(
        self, sigv_eff, peeq_n, peeq_np1, temp_np1, yield_scale_e, d_s, d_t, J_np1, E_eos_n
    ):
        """Hourglass stiffness scale ``s = ws_eff * r_ep`` of the step's (single) return-map point.

        ``r_ep``: the undegraded deviatoric tangent ratio of the return (ticonstit
        ``deviatoric_tangent_shear_ratio``; the EOS return has the same radial deviator);
        ``ws_eff``: the deviator's damage factor with the spall closure (ticonstit
        ``PFDamageCoupling.deviatoric_factor``) at the mean stress the return tests it at.
        Linear bulk: the isochoric return keeps the trial mean, so the end mean of ``sigv_eff``.
        EOS: ``-p_eos(1/J_np1 - 1, E_n)`` (ticonstit ``eos_closure_mean_stress``), the start-of-step
        energy, not the end mean of ``sigv_eff`` (which carries ``E_n+1``).
        """
        r_ep = self.Sim.Constit.deviatoric_tangent_shear_ratio(
            sigv_eff, peeq_n, peeq_np1, temp_np1, self.Sim.dt_field[None], yield_scale_e
        )
        h = (sigv_eff[0] + sigv_eff[1] + sigv_eff[2]) / 3.0
        if ti.static(self._eos_stress):
            h = self.Sim.Constit.eos_closure_mean_stress(J_np1, E_eos_n)
        return self._pf_damage.deviatoric_factor(d_s, d_t, h) * r_ep

    @ti.kernel
    def Mat_Vec_Ku(self, x: ti.template(), Ax: ti.template()):
        """Matrix-vector product Ax = Ktangent x (no constitutive call)."""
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

    # Precon_Ku (tisolvers DiagonalPreconditioner over Sim.GlobalDiag) and
    # assemble_block_jacobi are inherited from the mixins.

    @ti.func
    def _spall_nodal_phase(self, element):
        values = self.Sim.element.Nvec(0.0)
        if ti.static(not self._phase_inactive):
            values = self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi)
        return values

    #   Phi       -> d_t  (tensile / spall)
    #   Phi_shear -> d_s  (shear   / ASB)
    @ti.func
    def _select_damage_pair(self, element, GPi, PhiVec_spall):
        d_t = self.Sim.element.val_at_GP(GPi, PhiVec_spall)
        d_s = d_t
        if ti.static(self._coupled_pf):
            PhiVec_shear = self.Sim.map_scalar_node_to_elem(element, self.Sim.Phi_shear)
            d_s = self.Sim.element.val_at_GP(GPi, PhiVec_shear)
        return d_s, d_t

    @ti.func
    def _return_map_d_t(self, d_t):
        """Spall damage the return map sees: 0 under the crack-normal closure (applied after it)."""
        out = d_t
        if ti.static(self._crack_normal):
            out = 0.0 * d_t
        return out

    @ti.func
    def _crack_normal_split(self, stress, stress_eff, n_stored, d_s, d_t):
        """``(stress_degraded, n_store)``: the ticonstit crack-normal split of a spatial stress.

        The normal is frozen from the effective stress (``crack_normal_update``); the weight is
        the brick's spall factor ``wt`` (``d_comb`` in combined coupling).
        """
        n, n_store = crack_normal_update(n_stored, stress_eff, d_t)
        elastic = self.Sim.Constit.StressModel.elastic
        wt = self._pf_damage.spall_weight(d_s, d_t)
        return degrade_stress_crack_normal(stress, n, wt, elastic.K, elastic.mu), n_store

    @ti.func
    def _volumetric_J(self, J_gp, J_bar):
        """``V/V0`` every volume reader sees: the GP's ``J_gp``, or under F-bar the element ``J_bar``.

        The one seam for the EOS return's ``J_np1``, the EOS drive's ``ln J_n`` / ``ln J_np1`` and
        the drive accumulator's ``J``; ``J_bar`` comes from ``_fbar_element`` (1.0 when off).
        """
        result = J_gp
        if ti.static(self._fbar):
            result = J_bar
        return result

    @ti.func
    def _gp_stress_update(self, element, GPi, Dv, sigv_eff_prev, d_s, d_t, yield_scale_e, J_np1):
        """GP return from the live ``PEEQ`` / ``El_Temp``: ``_tl_mid_stress_update``, or with an EOS
        ticonstit's ``CPP_EOS_eff`` at the kinematic ``J_np1``, which also advances
        ``Sim.E_int_eos[element, GPi]`` (written here, before the drive increment reads it).

        Same 7-tuple as ``_tl_mid_stress_update``.
        """
        peeq_in = self.Sim.PEEQ[element, GPi]
        temp_in = self.Sim.El_Temp[element, GPi]
        if ti.static(self._eos_stress):
            s, s_eff, p, e, t, vm, pl, _p_eos, E_np1 = self._constitutive.CPP_EOS_eff(
                Dv,
                sigv_eff_prev,
                peeq_in,
                temp_in,
                self.Sim.dt_field[None],
                J_np1,
                self.Sim.E_int_eos[element, GPi],
                d_s=d_s,
                d_t=d_t,
                yield_scale=yield_scale_e,
            )
            self.Sim.E_int_eos[element, GPi] = E_np1
            return s, s_eff, p, e, t, vm, pl
        else:
            return self._tl_mid_stress_update(
                Dv, sigv_eff_prev, peeq_in, temp_in, d_s, d_t, yield_scale_e
            )

    @ti.func
    def _gp_stress_update_eos_full(
        self, element, GPi, Dv, sigv_eff_prev, d_s, d_t, yield_scale_e, J_np1
    ):
        """``_gp_stress_update`` for ``EOS.energy == "full"`` (bound in its place by ``__init__``).

        ticonstit's ``CPP_EOS_eff_full`` also takes the start-of-step ``J_n``
        (``_start_volume_ratio``) for the ``-p dJ`` energy work; same 7-tuple and
        ``Sim.E_int_eos`` update as the default EOS return.
        """
        peeq_in = self.Sim.PEEQ[element, GPi]
        temp_in = self.Sim.El_Temp[element, GPi]
        J_n = self._start_volume_ratio(element, GPi)
        s, s_eff, p, e, t, vm, pl, _p_eos, E_np1 = self._constitutive.CPP_EOS_eff_full(
            Dv,
            sigv_eff_prev,
            peeq_in,
            temp_in,
            self.Sim.dt_field[None],
            J_n,
            J_np1,
            self.Sim.E_int_eos[element, GPi],
            d_s=d_s,
            d_t=d_t,
            yield_scale=yield_scale_e,
        )
        self.Sim.E_int_eos[element, GPi] = E_np1
        return s, s_eff, p, e, t, vm, pl

    @ti.func
    def tl_volume_ratio(self, element, GPi, Nodes_xyz, U):
        """TL ``V/V0`` at ``GPi`` for displacements ``U``: the J the mechanics uses there.

        ``_tl_point_detF`` (the element mean-gradient J under hourglass control) through the
        ``_volumetric_J`` seam (``J_bar`` under F-bar). The PF spall drive reads its ``ln J``
        here (``PFIntegratorBase._volume_seam``), so drive and mechanics see the same volume.
        """
        J_bar = U[0, 0] * 0.0 + 1.0
        if ti.static(self._fbar):
            J_bar, _g_bar = self._fbar_element(element, Nodes_xyz, U)
        return self._volumetric_J(self._tl_point_detF(element, GPi, Nodes_xyz, U), J_bar)

    @ti.func
    def _start_volume_ratio(self, element, GPi):
        """Start-of-step ``V/V0`` at ``GPi`` through the ``_volumetric_J`` seam (``J_bar_n`` under F-bar)."""
        J_n = 1.0
        if ti.static(self._formulation == "total_lagrangian"):
            Nodes_xyz = self.Sim.get_el_pos(element)
            J_n = self.tl_volume_ratio(element, GPi, Nodes_xyz, self.Sim.getU0(element))
        else:
            strain_n = self.Sim.Strain0[element, GPi]
            J_n = ti.exp(strain_n[0] + strain_n[1] + strain_n[2])
        return J_n

    @ti.func
    def _tl_mid_stress_update(self, Dv, sigv_eff_prev, peeq_in, temp_in, d_s, d_t, yield_scale_e):
        """Spatial (mid-frame TL or small-strain) effective-stress update from ``sigv_eff_prev``.

        Returns ``(sigv_np1, sigv_eff_np1, peeq, edot, temp, vm, dep)``: the degraded and the
        effective stress. Composition off: ``d_s`` / ``d_t`` go to the constitutive model, which
        degrades internally. Composition on: the call is PF-agnostic at the undegraded yield, and
        the brick degrades its (spatial) result once.
        """
        if ti.static(self._compose_pf_degradation):
            s, p, e, t, vm, pl = self.Sim.Constit.Closest_Point_Projection(
                Dv,
                sigv_eff_prev,
                peeq_in,
                temp_in,
                self.Sim.dt_field[None],
                yield_scale=yield_scale_e,
            )
            return self._compose_degraded_stress(s, d_s, d_t), s, p, e, t, vm, pl
        else:
            s, s_eff, p, e, t, vm, pl = self._constitutive.Closest_Point_Projection_eff(
                Dv,
                sigv_eff_prev,
                peeq_in,
                temp_in,
                self.Sim.dt_field[None],
                d_s=d_s,
                d_t=d_t,
                yield_scale=yield_scale_e,
            )
            return s, s_eff, p, e, t, vm, pl

    @ti.func
    def _alg_tangent(self, cpp_arg, stress_n, peeq_in, temp_in, d_s, d_t, yield_scale_e):
        """Small-strain algorithmic tangent; same contract and argument order as ``_tl_mid_stress_update``.

        Callers pass ``yield_scale_e = 1.0``: this tangent path does not thread
        ``Sim.yield_scale_by_elem`` (unlike ``Calc_Inner_Force``).
        """
        if ti.static(self._compose_pf_degradation):
            return self.Sim.Constit.get_Cep_cpp_alg(
                cpp_arg,
                stress_n,
                peeq_in,
                temp_in,
                self.Sim.dt_field[None],
                yield_scale=yield_scale_e,
            )
        else:
            return self.Sim.Constit.get_Cep_cpp_alg(
                cpp_arg,
                stress_n,
                peeq_in,
                temp_in,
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
        """Split-degrade an intact tangent through the brick (same contract as on ``FE_integrator_Disp_PF_Plastic``).

        Small strain needs no push-forward ordering. The brick assumes v^T C = 3 K v^T, true for
        isotropic elasticity only; an anisotropic elastic operator would make the tangent
        inconsistent with the degraded stress.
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

    @ti.func
    def get_E_tangent(self, element, Nodes_xyz, PhiVec_spall, mirror: ti.template() = False):
        """Small-strain element tangent K_e = sum_gp B^T (G C_ep) B dV for every formulation.

        ``(d_s, d_t)`` come from ``_select_damage_pair``; under composition the tangent comes from
        ``_alg_tangent`` and is split-degraded by the brick. ``mirror=True`` mirrors one triangle;
        ``mirror=False`` fills both (debug).
        """
        K_local = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, self.nverts * self.dim)

        dU = self.Sim.getU(element)
        for GPi in ti.ndrange(self.Sim.element.nGP):
            Vwgt = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
            B, total_strain = self.Sim.element.get_small_strain(GPi, Nodes_xyz, dU)
            d_s, d_t = self._select_damage_pair(element, GPi, PhiVec_spall)

            # No PEEQ0 / El_Temp0 archive here: the increment is passed as a rate, as in Calc_Inner_Force.
            cpp_arg = (total_strain - self.Sim.Strain0[element, GPi]) / self.Sim.dt_field[None]
            Cep = self._alg_tangent(
                cpp_arg,
                self.Sim.Stress_eff0[element, GPi],
                self.Sim.PEEQ[element, GPi],
                self.Sim.El_Temp[element, GPi],
                d_s,
                self._return_map_d_t(d_t),
                1.0,
            )
            if ti.static(self._crack_normal):
                # Derivative of the split at the stored (fixed) normal; branch from the stress.
                elastic = self.Sim.Constit.StressModel.elastic
                Cep = degrade_tangent_crack_normal(
                    Cep,
                    self.Sim.Stress[element, GPi],
                    self.Sim.CrackN[element, GPi],
                    self._pf_damage.spall_weight(d_s, d_t),
                    elastic.K,
                    elastic.mu,
                )
            if ti.static(self._compose_pf_degradation):
                # Branch taken from the same archived stress the tangent is evaluated at.
                Cep = self._compose_degraded_spatial_tangent(
                    Cep, self._trace_voigt(self.Sim.Stress_eff0[element, GPi]), d_s, d_t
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
