"""GTN (Gurson-Tvergaard-Needleman) ductile-damage mechanical integrator: ``MechanicalIntegrator``.

A subclass of the plastic integrator that swaps its constitutive calls for the ticonstit
GTN interface (``Stress_Update_elem``, ``get_Cep_elem``, ``get_Cep_rate_tangent_continuum_elem``)
and adds app-owned element-deletion bookkeeping (INV-IMP-4). Explicit step: ``Update`` ->
``Check_Element_Failure`` -> ``Force_update``; stresses are end-frame Cauchy in Voigt form.

On the implicit route the default TL tangent pushes the law's algorithmic modulus forward
with the rotations and the midpoint kinematics held constant. ``tl_tangent='consistent'``
(``_tl_store_pk1_range_kernel``) is the derivative of the discrete step of
``Calc_Inner_Force`` at fixed start-of-step state, with the law's
``implicit_update_jacobians_elem`` for the return map.
"""

import taichi as ti

from ticonstit.GTN_Uni import CHI_UNSET
from tisolvers.utils.reductions import finite_as

from ._consistent_tl_tangent import (
    consistent_tl_tangent_class_refusal,
    consistent_tl_tangent_porous_law_refusal,
)
from .FE_integrator_Disp_Plastic import MechanicalIntegrator as _PlasticIntegrator


@ti.data_oriented
class MechanicalIntegrator(_PlasticIntegrator):
    """GTN mechanical integrator.

    Total Lagrangian: the Hughes-Winget corotational frame. Small strain (explicit update
    only): the strain increment of the step drives the same return map, the stress is carried
    without rotation and the force is ``B^T sigma``.

    ``_gp_failure_fraction`` (default 0.45 of nGP) and ``_ramp_window`` (default 50 steps)
    control element deletion; the strategy overwrites them before the first kernel JIT.
    """

    # Its own force kernels have no absolute-force scatter.
    ABS_FORCE_SCATTER = False

    #: The implicit corotational residual of this class has a consistent TL tangent.
    CONSISTENT_TL_TANGENT_REFUSAL = ""

    def __init__(self, Sim, *, tl_scratch=None, grouped_explicit=False, allocate_tl_scratch=True):
        super().__init__(Sim, tl_scratch=tl_scratch, allocate_tl_scratch=allocate_tl_scratch)
        self._gtn_trial_failure = ti.field(ti.i32, shape=()) if grouped_explicit else None
        self._reports_gtn_trial = bool(grouped_explicit)
        # Rows of the GTN damage state (Gauss-point fields, Frac, Force_snapshot) when it is
        # stored on the GTN elements only. A bound group whose elements occupy one block reads
        # row = base + k; any other launch looks the row up in the device map.
        from tifem.Sim_managers.allocation.field_allocator import FieldSet

        fields = getattr(Sim, "fields", None)
        gtn_view = fields.gp_view("VolFrc") if isinstance(fields, FieldSet) else None
        self._gtn_gp_view = gtn_view
        self._gtn_gp_indices = None if gtn_view is None else gtn_view.original_to_storage
        self._mapped_gtn_state = gtn_view is not None
        self._gtn_group_rows = False
        self._gtn_row_base = 0
        # The committed history VolFrc0 / PEEQ0 / El_Temp0 exists only on the implicit path. There
        # the return map must read start-of-step (f_n, peeq_n, T_n) from it, so values do not
        # compound across Newton iterates; the explicit path reads the live fields, which are the
        # start-of-step values. All three must be present.
        self.has_gtn_committed_history = (
            hasattr(Sim, "VolFrc0") and hasattr(Sim, "PEEQ0") and hasattr(Sim, "El_Temp0")
        )
        # The implicit path also commits the stress-nucleation running maximum (SNUMX0) so the
        # residual and the tangent read chi_n from the accepted state, not from a Newton iterate.
        self.has_gtn_committed_chi = self.has_gtn_committed_history and hasattr(Sim, "SNUMX0")
        constit = getattr(Sim, "Constit", None)
        if (
            not grouped_explicit
            and self.has_gtn_committed_history
            and not self.has_gtn_committed_chi
            and getattr(constit, "stress_nucleation", False)
        ):
            raise ValueError(
                "GTN stress nucleation on the implicit path needs the committed running maximum "
                "SNUMX0; it is not allocated."
            )
        # Element-deletion knobs, read as ti.static. A GP vanishes when it fails or when
        # nfrct >= fraction * nGP GPs of its element failed (0.45 * 8 = 3.6, so >= 4 on the
        # 8-GP hex; nGP = 1 means the single GP failed). ramp_window is the force-ramp length.
        self._gp_failure_fraction = 0.45
        self._ramp_window = 50
        # Local substepping of the explicit stress update (ti.static): a GP increment the lib
        # rejects (Newton failure, or an inadmissible root with f < 0 or q < 0) is retried in up
        # to max_substeps equal sub-steps, the count growing by cut_factor; see lesson
        # L20261103-gtnf.
        self._max_substeps = 64
        self._cut_factor = 2

        # Resize the lib's per-element GTN palette index to NELM once, before any kernel JIT:
        # the palette is built before the mesh, and an undersized index is read out of bounds
        # (segfault at launch).
        constit = self.Sim.Constit
        if not grouped_explicit and hasattr(constit, "set_param_group_index"):
            constit.set_param_group_index(self.NELM)

    def consistent_tl_tangent_refusal(self) -> str:
        """Why this integrator cannot assemble the consistent TL tangent ("" when it can).

        The tangent differentiates the implicit residual of this class (``Calc_Inner_Force``)
        only, at fixed committed porosity, matrix strain, temperature and running maximum,
        with the law supplying the Jacobians of its implicit stress update.
        """
        reason = consistent_tl_tangent_class_refusal(type(self))
        if reason:
            return reason
        if self._formulation != "total_lagrangian" or self._finite_strain_state_hist:
            return "the route is not the corotational total-Lagrangian one"
        if not self._geometric_stiffness:
            return "geometric_stiffness is off, and the tangent always holds the stress terms"
        if not self.has_gtn_committed_history:
            return (
                "the start-of-step porosity and plastic state are not archived (explicit analysis)"
            )
        return consistent_tl_tangent_porous_law_refusal(getattr(self.Sim, "Constit", None))

    def set_constitutive_group(self, constitutive, element_ids):
        """Scope the integrator to one group and locate its block of GTN state rows."""
        super().set_constitutive_group(constitutive, element_ids)
        base = getattr(self._gtn_gp_view, "group_base", lambda _ids: None)(self._group_elem_host)
        self._gtn_group_rows = base is not None
        self._gtn_row_base = 0 if base is None else base

    @ti.func
    def _gtn_state_index(self, element, k, base):
        """Row of the GTN damage state of ``element``, the ``k``-th element of the launch."""
        index = element
        if ti.static(self._gtn_group_rows):
            index = base + k
        elif ti.static(self._mapped_gtn_state):
            index = self._gtn_gp_indices[element]
        return index

    @ti.kernel
    def Update(self):
        """Per-GP GTN stress update through the lib, in the mid-step corotational frame.

        sigma_n is rotated to the mid frame (D, the midpoint rate, is already there),
        ``Stress_Update_substepped_elem`` integrates the step, and the result is rotated to the
        end frame and stored. No force is assembled here.
        A GP whose step is still rejected at ``_max_substeps`` keeps its start-of-step state.
        """
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(self.NELM):
            self._update_gtn_element(self.Sim.Constit, element, element, element, element)

    @ti.func
    def _update_gtn_element(self, constit: ti.template(), element, parameter_row, prow, grow):
        """Advance the Gauss points of ``element``.

        ``prow`` is its row in the plastic state (PEEQ, EPrate, El_Temp) and ``grow`` its row
        in the GTN damage state; stress and strain are indexed by the element itself.
        """
        Nodes_xyz = self.Sim.get_el_pos(element)
        D2 = self.Sim.getU(element)
        D1 = self.Sim.getU0(element)
        xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
        dUdt = (D2 - D1) / self.Sim.dt_field[None]

        for GPi in ti.ndrange(self.Sim.element.nGP):
            detF = ti.cast(1.0, self.float_ti)
            R_half = self._kinematics.I3
            sigv_prev = self.Sim.Stress0[element, GPi]
            Dv = ti.Vector.zero(self.float_ti, 6)
            strain = ti.Vector.zero(self.float_ti, 6)
            F_end = self._kinematics.I3
            if ti.static(self._gtn_small_strain):
                # Linear kinematics: the rate is the strain increment of the step, the stress
                # is carried without rotation and the stored strain is the total small strain.
                _B, strain_new = self.Sim.element.get_small_strain(GPi, Nodes_xyz, D2)
                _B0, strain_old = self.Sim.element.get_small_strain(GPi, Nodes_xyz, D1)
                Dv = (strain_new - strain_old) / self.Sim.dt_field[None]
                strain = strain_new
            else:
                # End-config F (push-back of the new Cauchy); mid-config dN/dx gives grad_x v
                # at mid.
                _Jd, _dN, F, detF_end = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
                _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
                _L, D, _dR, R_mid = self._kinematics.kinematics_and_rotation(
                    dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
                )
                # sigma_n (end frame of the last converged step) to the mid frame; D, the
                # midpoint rate, is already there.
                sigv_prev, Dv = self._kinematics.stress_to_voigt_MID(
                    self.Sim.Stress0[element, GPi], D, R_mid
                )
                detF = detF_end
                R_half = R_mid
                F_end = F

            # A vanished GP is integrated at zero rate (Dv * live_f), so the lib takes the elastic exit
            # and its state stays frozen without a branch; its stress is then zeroed and its force comes
            # only from the ramped snapshot in Force_update. Dead GPs still cost one cheap eval per
            # step (a live/dead SNode partition is tracked in issue #565). is_vanished is a latch
            # (0 live, 1 snapshot pending, 2 ramping); Update reads last step's value, so the vanish
            # step itself still runs live.
            live_f = ti.cast(self.Sim.is_vanished[grow, GPi] == 0, self.float_ti)

            inp = constit._make_input(
                Dv * live_f,
                sigv_prev,
                self.Sim.PEEQ[prow, GPi],
                self.Sim.VolFrc[grow, GPi],
                self.Sim.El_Temp[prow, GPi],
                self.Sim.dt_field[None],
            )
            inp.isnuc = ti.cast(self.Sim.IsNuc[grow, GPi], ti.i32)
            chi_n = self.Sim.SNUMX[grow, GPi]
            if ti.static(constit.stress_nucleation):
                # Stress nucleation: SNUMX is the committed running maximum of sigma_bar + p and
                # the law cuts the increment there; isnuc only switches a vanished GP off.
                inp.chi_n = chi_n
                inp.isnuc = ti.cast(live_f > 0.5, ti.i32)
            out, _n_sub = constit.Stress_Update_substepped_elem(
                inp,
                parameter_row,
                ti.static(int(self._max_substeps)),
                ti.static(int(self._cut_factor)),
            )

            sigv_end = out.stress
            if ti.static(self._formulation != "small_strain"):
                sigv_end = self._kinematics.update_stress_voigt_from_MID(out.stress, R_half)
                strain = self.Sim.element.green_strain_from_F(F_end)
            snuc = out.sigbar + out.p
            if ti.static(self._grouped):
                # The terminal status permits recovered local substeps. See lesson L20261111-36my.
                valid = finite_as(detF, self.float_ti) and detF > 0.0 and out.converged == 1
                valid = valid and finite_as(snuc, self.float_ti)
                if ti.static(constit.stress_nucleation):
                    valid = valid and finite_as(out.chi, self.float_ti)
                for value in ti.static(
                    (out.f, out.peeq, out.edot, out.El_Temp, out.p, out.fstar, out.sigbar)
                ):
                    valid = valid and finite_as(value, self.float_ti)
                for component in ti.static(range(6)):
                    valid = valid and finite_as(sigv_end[component], self.float_ti)
                    valid = valid and finite_as(strain[component], self.float_ti)
                if not valid:
                    ti.atomic_or(self._gtn_trial_failure[None], 1)

            # Stress is zeroed for a vanished GP; the rest of its state is already frozen.
            self.Sim.Stress[element, GPi] = sigv_end * live_f
            # A vanished GP's porosity is pinned to ff, so the lib keeps its f* above the trigger.
            ff = constit.ff_elem(parameter_row)
            self.Sim.VolFrc[grow, GPi] = ti.select(live_f > 0.5, out.f, ff)
            self.Sim.PEEQ[prow, GPi] = out.peeq
            self.Sim.EPrate[prow, GPi] = out.edot
            # Live El_Temp is the start-of-step value on this (explicit) route.
            self._publish_plastic_heat(element, GPi, self.Sim.El_Temp[prow, GPi], out.El_Temp)
            self.Sim.El_Temp[prow, GPi] = out.El_Temp
            self.Sim.Hydro[grow, GPi] = out.p
            # f* drives the deletion trigger in _check_element_failure_kernel.
            self.Sim.Fstar[grow, GPi] = out.fstar
            self.Sim.Strain[element, GPi] = strain

            # SNUMX is the running maximum of SNUC = sigbar + p (0-initialised) and IsNuc is 1 on a
            # step that raised it. With stress nucleation on, the law returns the maximum (out.chi,
            # over the local sub-steps) and SNUMX is the next step's chi_n; IsNuc is diagnostic.
            # A vanished GP never re-nucleates and its running max holds.
            if ti.static(constit.stress_nucleation):
                self.Sim.IsNuc[grow, GPi] = ti.cast((out.chi > chi_n) and (live_f > 0.5), ti.i8)
                self.Sim.SNUMX[grow, GPi] = ti.select(live_f > 0.5, out.chi, chi_n)
            else:
                self.Sim.IsNuc[grow, GPi] = ti.cast((snuc > chi_n) and (live_f > 0.5), ti.i8)
                self.Sim.SNUMX[grow, GPi] = ti.max(chi_n, snuc * live_f)

    @ti.kernel
    def Force_update(self):
        """Assemble F_int = int B^T sigma dV, ramping each vanished GP's force linearly to zero.

        Explicit-path entry, run after ``Update`` and ``Check_Element_Failure``; live GPs are pure
        assembly (Cauchy -> PK2, TL mixin), no constitutive call. Branchless (``ti.select``) for a
        vanished GP: the live nodal force is snapshotted on the vanish step, the snapshot and
        ``ramp_counter`` are scaled by (rc-1)/rc each step, and the snapshot is zeroed once
        rc < 0.5. see lesson L008
        """
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(self.NELM):
            self._assemble_gtn_element_force(element, element)

    @ti.func
    def _assemble_gtn_element_force(self, element, grow):
        """Assemble the force of ``element``; ``grow`` is its row in the GTN damage state."""
        vmin = ti.static(0.5)
        Nodes_xyz = self.Sim.get_el_pos(element)
        D2 = self.Sim.getU(element)
        Forc_mat = self.Sim.element.NvecU(0.0)
        for GPi in ti.ndrange(self.Sim.element.nGP):
            # Live per-GP nodal force; ~0 for a vanished GP (zeroed stress).
            f_gp = self.Sim.element.NvecU(0.0)
            if ti.static(self._gtn_small_strain):
                B_lin = self.Sim.element.get_B(GPi, Nodes_xyz)
                f_gp = self.Sim.element.Domain_B_Tensor_voigt(
                    GPi, B_lin, self.Sim.Stress[element, GPi], self.Sim.Vol0[element, GPi]
                )
            else:
                _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
                sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
                S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
                S_voigt = self.Sim.element.to_voigt(S_pk2)
                B = self.Sim.element.get_B(GPi, Nodes_xyz)
                BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, D2)
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                f_gp = self._tl_internal_force(S_voigt, B, BNL, vol0)

            # is_vanished latch: 0 live, 1 just vanished (snapshot pending), 2 ramping. Testing the
            # state, not the float ramp_counter, avoids an exact-equality sentinel.
            state = self.Sim.is_vanished[grow, GPi]
            vanished = state != 0
            just_vanished = state == 1
            rc = self.Sim.ramp_counter[grow, GPi]
            ramp_valid = True
            if ti.static(self._grouped):
                # Live points also retain ramp state. See lesson L20261111-2y5h.
                ramp_valid = finite_as(rc, self.float_ti)
            # decay = (rc-1)/rc while rc >= VMIN, else 0 (element removed); the max() guard keeps
            # live GPs (rc = 0) finite, and their value is discarded by the select.
            decay = ti.select(
                rc >= vmin,
                (rc - 1.0) / ti.max(rc, 1.0),
                ti.cast(0.0, self.float_ti),
            )
            for i in range(self.nverts):
                for c in ti.static(range(self.dim)):
                    idx = i * self.dim + c
                    snap = self.Sim.Force_snapshot[grow, GPi, i, c]
                    snap = ti.select(just_vanished, f_gp[idx], snap)
                    snap = ti.select(vanished, snap * decay, snap)
                    if ti.static(self._grouped):
                        ramp_valid = ramp_valid and finite_as(snap, self.float_ti)
                    self.Sim.Force_snapshot[grow, GPi, i, c] = snap
                    Forc_mat[idx] += ti.select(vanished, snap, f_gp[idx])
            # Telescope the counter (rc * (rc-1)/rc = rc - 1); unchanged for live GPs.
            next_counter = ti.select(vanished, rc * decay, rc)
            if ti.static(self._grouped):
                if not (ramp_valid and finite_as(next_counter, self.float_ti)):
                    ti.atomic_or(self._gtn_trial_failure[None], 1)
            self.Sim.ramp_counter[grow, GPi] = next_counter
            # Promote 1 -> 2 now that the snapshot is captured; the latch never reverts.
            self.Sim.is_vanished[grow, GPi] = ti.select(just_vanished, ti.cast(2, ti.i8), state)

        for i in range(self.nverts):
            node = self.Sim.ICON[element, i]
            for c in ti.static(range(self.dim)):
                ti.atomic_add(self.Sim.Force[node][c], Forc_mat[i * self.dim + c])

    @ti.kernel
    def Calc_Inner_Force(self):
        """Assemble F_int = int B^T sigma dV with the GTN stress update fused in (implicit residual).

        Each Newton iterate re-runs the update on the current displacement. Element-deletion
        degradation is not applied on this path.
        """
        ti.loop_config(block_dim=256)
        for element in ti.ndrange(self.NELM):
            self._implicit_gtn_element_force(self.Sim.Constit, element, element, element, element)

    @property
    def _gtn_small_strain(self) -> bool:
        """Whether the GTN update runs linear kinematics.

        Only the per-card integrators do, when the run is small strain. The one-card
        integrator is corotational total Lagrangian whatever ``_formulation`` holds.
        """
        return self._reports_gtn_trial and self._formulation == "small_strain"

    @ti.func
    def _implicit_gtn_element_force(
        self, constit: ti.template(), element, parameter_row, prow, grow
    ):
        """Update and assemble ``element`` for the implicit residual.

        ``prow`` and ``grow`` are its rows in the plastic and the GTN state and their
        archives; stress and strain are indexed by the element itself.
        """
        Nodes_xyz = self.Sim.get_el_pos(element)
        D2 = self.Sim.getU(element)
        D1 = self.Sim.getU0(element)
        xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
        dUdt = (D2 - D1) / self.Sim.dt_field[None]
        Forc_mat = self.Sim.element.NvecU(0.0)

        for GPi in ti.ndrange(self.Sim.element.nGP):
            _detF = ti.cast(1.0, self.float_ti)
            F = self._kinematics.I3
            R_half = self._kinematics.I3
            sigv_prev = self.Sim.Stress0[element, GPi]
            Dv = ti.Vector.zero(self.float_ti, 6)
            strain_lin = ti.Vector.zero(self.float_ti, 6)
            if ti.static(self._gtn_small_strain):
                # Linear kinematics: the strain increment from the committed displacement.
                _B, strain_new = self.Sim.element.get_small_strain(GPi, Nodes_xyz, D2)
                _B0, strain_old = self.Sim.element.get_small_strain(GPi, Nodes_xyz, D1)
                Dv = (strain_new - strain_old) / self.Sim.dt_field[None]
                strain_lin = strain_new
            else:
                _Jd, _dN, F_end, detF_end = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
                _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
                _L, D, _dR, R_mid = self._kinematics.kinematics_and_rotation(
                    dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
                )
                sigv_prev, Dv = self._kinematics.stress_to_voigt_MID(
                    self.Sim.Stress0[element, GPi], D, R_mid
                )
                F, _detF, R_half = F_end, detF_end, R_mid

            # Start-of-step (f_n, peeq_n, T_n) for the incremental return map: committed *0 snapshots on
            # the implicit path, live fields on the explicit one. see lesson L006
            peeq_n = self.Sim.PEEQ[prow, GPi]
            f_n = self.Sim.VolFrc[grow, GPi]
            temp_n = self.Sim.El_Temp[prow, GPi]
            if ti.static(self.has_gtn_committed_history):
                peeq_n = self.Sim.PEEQ0[prow, GPi]
                f_n = self.Sim.VolFrc0[grow, GPi]
                temp_n = self.Sim.El_Temp0[prow, GPi]
            inp = constit._make_input(
                Dv,
                sigv_prev,
                peeq_n,
                f_n,
                temp_n,
                self.Sim.dt_field[None],
            )
            inp.isnuc = ti.cast(self.Sim.IsNuc[grow, GPi], ti.i32)
            chi_n = self._gtn_chi_row(constit, grow, GPi)
            if ti.static(constit.stress_nucleation):
                inp.chi_n = chi_n
                inp.isnuc = 1
            out = constit.Stress_Update_elem(inp, parameter_row)
            if ti.static(self._reports_gtn_trial):
                # A grouped trial reports a failed or nonfinite return to the step control.
                valid = out.converged == 1 and finite_as(_detF, self.float_ti) and _detF > 0.0
                for value in ti.static((out.f, out.peeq, out.El_Temp, out.p)):
                    valid = valid and finite_as(value, self.float_ti)
                for component in ti.static(range(6)):
                    valid = valid and finite_as(out.stress[component], self.float_ti)
                if not valid:
                    ti.atomic_or(self._gtn_trial_failure[None], 1)

            sigv_end = out.stress
            if ti.static(self._gtn_small_strain):
                B_lin = self.Sim.element.get_B(GPi, Nodes_xyz)
                Forc_mat += self.Sim.element.Domain_B_Tensor_voigt(
                    GPi, B_lin, sigv_end, self.Sim.Vol0[element, GPi]
                )
            else:
                sigv_end = self._kinematics.update_stress_voigt_from_MID(out.stress, R_half)
                sigma_end = self.Sim.element.from_voigt(sigv_end)
                S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
                S_voigt = self.Sim.element.to_voigt(S_pk2)
                B = self.Sim.element.get_B(GPi, Nodes_xyz)
                BNL = self.Sim.element.get_BNL(GPi, Nodes_xyz, D2)
                vol0 = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                Forc_mat += self._tl_internal_force(S_voigt, B, BNL, vol0)

            self.Sim.Stress[element, GPi] = sigv_end
            self.Sim.VolFrc[grow, GPi] = out.f
            self.Sim.PEEQ[prow, GPi] = out.peeq
            self.Sim.EPrate[prow, GPi] = out.edot
            self.Sim.El_Temp[prow, GPi] = out.El_Temp
            self._publish_plastic_heat(element, GPi, temp_n, out.El_Temp)
            self.Sim.Hydro[grow, GPi] = out.p
            if ti.static(self._gtn_small_strain):
                self.Sim.Strain[element, GPi] = strain_lin
            else:
                self.Sim.Strain[element, GPi] = self.Sim.element.green_strain_from_F(F)
            if ti.static(constit.stress_nucleation):
                # Trial running maximum; committed to SNUMX0 when the step is accepted.
                self.Sim.SNUMX[grow, GPi] = out.chi
                self.Sim.IsNuc[grow, GPi] = ti.cast(out.chi > chi_n, ti.i8)

        for i in range(self.nverts):
            node = self.Sim.ICON[element, i]
            for c in ti.static(range(self.dim)):
                ti.atomic_add(self.Sim.Force[node][c], Forc_mat[i * self.dim + c])

    @ti.kernel
    def _tl_store_cmat_kernel(self):
        """TL tangent pass 1: per-GP GTN algorithmic tangent into the C_mat / S_pk2 scratch.

        Uses the lib's flag-aliased ``get_Cep_elem`` (Aravas implicit or Peirce-Needleman rate
        tangent, chosen by the builder), rotated mid -> end and pushed to the material frame.
        Feeds ``Calc_Element_Stiffness`` and the algorithmic element dump.
        """
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            self._gtn_store_cmat_point(self.Sim.Constit, element, GPi, element, element, element)

    @ti.func
    def _gtn_store_cmat_point(
        self, constit: ti.template(), element, GPi, parameter_row, prow, grow
    ):
        """Store the algorithmic tangent and PK2 stress of one Gauss point of ``element``."""
        Nodes_xyz = self.Sim.get_el_pos(element)
        D2 = self.Sim.getU(element)
        D1 = self.Sim.getU0(element)
        xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
        dUdt = (D2 - D1) / self.Sim.dt_field[None]
        _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
        _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
        _L, D, _dR, R_half = self._kinematics.kinematics_and_rotation(
            dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
        )
        sigv_mid_prev, Dv = self._kinematics.stress_to_voigt_MID(
            self.Sim.Stress0[element, GPi], D, R_half
        )
        # Same history source as Calc_Inner_Force, so the tangent is the exact derivative of the
        # step that ran. see lesson L007
        peeq_n = self.Sim.PEEQ[prow, GPi]
        f_n = self.Sim.VolFrc[grow, GPi]
        temp_n = self.Sim.El_Temp[prow, GPi]
        if ti.static(self.has_gtn_committed_history):
            peeq_n = self.Sim.PEEQ0[prow, GPi]
            f_n = self.Sim.VolFrc0[grow, GPi]
            temp_n = self.Sim.El_Temp0[prow, GPi]
        # Element-aware (palette) algorithmic tangent; per-GP f_N_* stay inert. isnuc and chi_n
        # are the residual's stress-nucleation inputs, so the active set matches the update.
        isnuc = ti.cast(self.Sim.IsNuc[grow, GPi], ti.i32)
        chi_n = self._gtn_chi_row(constit, grow, GPi)
        if ti.static(constit.stress_nucleation):
            isnuc = 1
        Cep_mid = constit.get_Cep_elem(
            Dv,
            sigv_mid_prev,
            peeq_n,
            f_n,
            temp_n,
            self.Sim.dt_field[None],
            parameter_row,
            isnuc=isnuc,
            chi_n=chi_n,
        )
        Cep_end = self._rotate_store_tangent(Cep_mid, R_half)
        C_mat = self._push_store_tangent(Cep_end, F)
        sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
        S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
        self._tl_Cmat[element, GPi] = C_mat
        self._tl_Spk2[element, GPi] = S_pk2

    @ti.kernel
    def _tl_store_pk1_range_kernel(self, stop: ti.i32, base: ti.i32):
        """Consistent TL tangent pass 1: dP/dF of the discrete corotational GTN step per Gauss point.

        Repeats the step of ``Calc_Inner_Force`` from the committed state (U0, Stress0, PEEQ0,
        VolFrc0, El_Temp0 and, with stress nucleation, SNUMX0) at the current displacement,
        with one return solve, and differentiates it along the nine ``dF`` basis directions.
        The porosity and the matrix state the step updates do not enter its own stress, so
        they are held at their committed values. A coalesced (frozen) point returns its trial
        stress and is differentiated as such; element deletion does not act on this path.
        Writes only the ``_tl_Apk1`` scratch. ``base`` is the launch's first plastic state row,
        unused here: this route keeps its state on every element in original order.
        """
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            dt = self.Sim.dt_field[None]
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(
                GPi, Nodes_xyz, self.Sim.getU(element)
            )
            _Jn, _dNn, F_n, _detFn = self.Sim.element.get_DefGrad(
                GPi, Nodes_xyz, self.Sim.getU0(element)
            )
            H, E, R, A_inv, Fm_inv = self._kinematics.hw_increment(F_n, F)
            sigma_n = self._kinematics.from_voigt_tensorial_2nd(self.Sim.Stress0[element, GPi])
            sigma_n_mid = R @ sigma_n @ R.transpose()
            inp = self.Sim.Constit._make_input(
                self._kinematics.to_voigt_tensorial_2nd(E) / dt,
                self._kinematics.to_voigt_tensorial_2nd(sigma_n_mid),
                self.Sim.PEEQ0[element, GPi],
                self.Sim.VolFrc0[element, GPi],
                self.Sim.El_Temp0[element, GPi],
                dt,
            )
            # The residual's nucleation inputs. Without stress nucleation the law has no
            # stress rate and the gate is inert; with it the gate is open and the threshold
            # is the committed running maximum.
            inp.isnuc = ti.cast(self.Sim.IsNuc[element, GPi], ti.i32)
            if ti.static(self.Sim.Constit.stress_nucleation):
                inp.chi_n = self._gtn_chi_n(element, GPi)
                inp.isnuc = 1
            out, dsig_dsig_n, dsig_dstrain = self.Sim.Constit.implicit_update_jacobians_elem(
                inp, element
            )
            sigma_mid = self._kinematics.from_voigt_tensorial_2nd(out.stress)
            sigma_end = R @ sigma_mid @ R.transpose()
            self._tl_store_pk1_directions(
                element,
                GPi,
                F,
                H,
                R,
                A_inv,
                Fm_inv,
                sigma_n_mid,
                ti.Matrix.zero(self.float_ti, 3, 3),
                sigma_end,
                dsig_dsig_n,
                dsig_dstrain,
            )

    @ti.kernel
    def _tl_store_cmat_continuum_kernel(self):
        """TL tangent, continuum variant for the element dump (``tangent_kind == 'continuum'``).

        Dumps the symmetric continuum operator C - (C:m)⊗(C:m)/H at the end-of-step state,
        evaluated in the end frame and pushed to the material PK2 frame.
        """
        ti.loop_config(block_dim=256)
        for element, GPi in ti.ndrange(self.NELM, self.Sim.element.nGP):
            Nodes_xyz = self.Sim.get_el_pos(element)
            D2 = self.Sim.getU(element)
            D1 = self.Sim.getU0(element)
            xyz_mid = Nodes_xyz + 0.5 * (D1 + D2)
            dUdt = (D2 - D1) / self.Sim.dt_field[None]
            _Jd, _dN, F, _detF = self.Sim.element.get_DefGrad(GPi, Nodes_xyz, D2)
            _Jm, dN_dxyz_mid = self.Sim.element.Jacobian_mat(GPi, xyz_mid)
            _L, D, _dR, _R_half = self._kinematics.kinematics_and_rotation(
                dUdt, dN_dxyz_mid, self.Sim.dt_field[None]
            )
            # End-of-step live fields; element-aware entry (palette), per-GP f_N_* inert. With
            # stress nucleation the history is the end-of-step running maximum (live SNUMX).
            isnuc = ti.cast(self.Sim.IsNuc[element, GPi], ti.i32)
            chi_n = ti.cast(CHI_UNSET, self.float_ti)
            if ti.static(self.Sim.Constit.stress_nucleation):
                isnuc = 1
                chi_n = self.Sim.SNUMX[element, GPi]
            Cep_end = self.Sim.Constit.get_Cep_rate_tangent_continuum_elem(
                D,
                self.Sim.Stress[element, GPi],
                self.Sim.PEEQ[element, GPi],
                self.Sim.VolFrc[element, GPi],
                self.Sim.El_Temp[element, GPi],
                self.Sim.dt_field[None],
                element,
                isnuc=isnuc,
                chi_n=chi_n,
            )
            C_mat = self._push_store_tangent(Cep_end, F)
            sigma_end = self.Sim.element.from_voigt(self.Sim.Stress[element, GPi])
            S_pk2 = self._kinematics.spatial_to_PK2(sigma_end, F)
            self._tl_Cmat[element, GPi] = C_mat
            self._tl_Spk2[element, GPi] = S_pk2

    @ti.func
    def _gtn_chi_n(self, element, GPi):
        """Start-of-step stress-nucleation running maximum of a one-card run (row = element)."""
        return self._gtn_chi_row(self.Sim.Constit, element, GPi)

    @ti.func
    def _gtn_chi_row(self, constit: ti.template(), grow, GPi):
        """Start-of-step stress-nucleation running maximum for the implicit residual and tangent.

        The committed SNUMX0 on the implicit path, the live SNUMX otherwise; ``CHI_UNSET`` (no
        history) when the law has no stress nucleation, which then never reads it.
        """
        chi_n = ti.cast(CHI_UNSET, self.float_ti)
        if ti.static(constit.stress_nucleation):
            if ti.static(self.has_gtn_committed_chi):
                chi_n = self.Sim.SNUMX0[grow, GPi]
            else:
                chi_n = self.Sim.SNUMX[grow, GPi]
        return chi_n

    def Check_Element_Failure(self):
        """Element-deletion trigger pass: flag failed GPs and arm newly vanished ones for the force ramp."""
        self._check_element_failure_kernel()

    @ti.kernel
    def _check_element_failure_kernel(self):
        """Branchless element-deletion trigger and cascade.

        A GP fails when its committed f* reaches 0.99 * fstar_fail (lib, per element); ``Frac``
        gets the fresh per-step count nfrct. A GP vanishes if it failed or nfrct >= cascade_min.
        On first vanish ``is_vanished`` latches 0 -> 1 and ``ramp_counter`` is armed to
        ``ramp_window``. A vanished GP's f* stays above the trigger, so it keeps counting.
        see lesson L008
        """
        for element in ti.ndrange(self.NELM):
            self._check_gtn_element_failure(self.Sim.Constit, element, element)

    @ti.func
    def _check_gtn_element_failure(self, constit: ti.template(), grow, parameter_row):
        """Deletion trigger of one element, given its row ``grow`` in the GTN damage state."""
        # f* and its per-element freeze band come from the lib; the 0.99 lead is app deletion policy.
        trigger_lead = ti.static(0.99)
        # Float cutoff against the integer nfrct (3.6 -> >= 4 for nGP = 8).
        cascade_min = ti.static(self._gp_failure_fraction * float(self.Sim.element.nGP))
        ramp_window = ti.static(float(self._ramp_window))
        fstar_trigger = trigger_lead * constit.fstar_fail_elem(parameter_row)
        nfrct = 0
        for GPi in ti.ndrange(self.Sim.element.nGP):
            nfrct += ti.cast(self.Sim.Fstar[grow, GPi] >= fstar_trigger, ti.i32)
        self.Sim.Frac[grow] = ti.cast(nfrct, ti.i8)  # overwrite, never +=

        for GPi in ti.ndrange(self.Sim.element.nGP):
            failed = self.Sim.Fstar[grow, GPi] >= fstar_trigger
            should_vanish = failed or (nfrct >= cascade_min)
            newly = should_vanish and (self.Sim.is_vanished[grow, GPi] == 0)
            self.Sim.is_vanished[grow, GPi] = ti.select(
                newly, ti.cast(1, ti.i8), self.Sim.is_vanished[grow, GPi]
            )
            self.Sim.ramp_counter[grow, GPi] = ti.select(
                newly, ramp_window, self.Sim.ramp_counter[grow, GPi]
            )


@ti.data_oriented
class GroupedExplicitGTNIntegrator(MechanicalIntegrator):
    """Advance one concrete GTN material over its owned elements."""

    CONSISTENT_TL_TANGENT_REFUSAL = (
        "the grouped GTN route runs explicit dynamics only and assembles no Newton tangent"
    )

    def __init__(self, Sim, *, tl_scratch=None, allocate_tl_scratch=True):
        super().__init__(
            Sim,
            tl_scratch=tl_scratch,
            grouped_explicit=True,
            allocate_tl_scratch=allocate_tl_scratch,
        )

    def Calc_Inner_Force(self):
        """Advance owned history, deletion and force into the shared trial buffers."""
        self._launch_ranges(self._update_group, self._plastic_row_base, self._gtn_row_base)
        self._launch_ranges(self._check_group_failure, self._gtn_row_base)
        self._launch_ranges(self._assemble_group_force, self._gtn_row_base)

    @ti.kernel
    def _update_group(self, stop: ti.i32, plastic_base: ti.i32, gtn_base: ti.i32):
        ti.loop_config(block_dim=256)
        for row in range(stop):
            element = self._group_elem[row]
            # Each bound flat card owns a single GTN parameter row.
            self._update_gtn_element(
                self._constit,
                element,
                0,
                self._plastic_state_index(element, row, plastic_base),
                self._gtn_state_index(element, row, gtn_base),
            )

    @ti.kernel
    def _check_group_failure(self, stop: ti.i32, gtn_base: ti.i32):
        for row in range(stop):
            self._check_gtn_element_failure(
                self._constit, self._gtn_state_index(self._group_elem[row], row, gtn_base), 0
            )

    @ti.kernel
    def _assemble_group_force(self, stop: ti.i32, gtn_base: ti.i32):
        ti.loop_config(block_dim=256)
        for row in range(stop):
            element = self._group_elem[row]
            self._assemble_gtn_element_force(element, self._gtn_state_index(element, row, gtn_base))


@ti.data_oriented
class GroupedImplicitGTNIntegrator(MechanicalIntegrator):
    """Implicit residual and tangent of one concrete GTN material over its owned elements.

    The residual is the fused update of the one-card implicit route, read from the committed
    state, in total Lagrangian or with linear kinematics. The tangent is the default
    corotational one in total Lagrangian and ``B^T C B`` with the derivative of the return in
    small strain. Element deletion does not act on implicit steps.
    """

    CONSISTENT_TL_TANGENT_REFUSAL = (
        "the grouped GTN route assembles the default corotational tangent only"
    )

    def __init__(self, Sim, *, tl_scratch=None, allocate_tl_scratch=True):
        super().__init__(
            Sim,
            tl_scratch=tl_scratch,
            grouped_explicit=True,
            allocate_tl_scratch=allocate_tl_scratch,
        )
        if not self.has_gtn_committed_history:
            raise ValueError(
                "The implicit GTN residual reads the committed porosity and plastic state "
                "(VolFrc0, PEEQ0, El_Temp0); they are not allocated."
            )

    def set_constitutive_group(self, constitutive, element_ids):
        if getattr(constitutive, "stress_nucleation", False) and not self.has_gtn_committed_chi:
            raise ValueError(
                "GTN stress nucleation on the implicit path needs the committed running "
                "maximum SNUMX0; it is not allocated."
            )
        super().set_constitutive_group(constitutive, element_ids)

    def Calc_Inner_Force(self):
        """Update the owned elements from the committed state and assemble their force."""
        self._launch_ranges(self._implicit_group_force, self._plastic_row_base, self._gtn_row_base)

    @ti.kernel
    def _implicit_group_force(self, stop: ti.i32, plastic_base: ti.i32, gtn_base: ti.i32):
        ti.loop_config(block_dim=256)
        for row in range(stop):
            element = self._group_elem[row]
            # Each bound flat card owns a single GTN parameter row.
            self._implicit_gtn_element_force(
                self._constit,
                element,
                0,
                self._plastic_state_index(element, row, plastic_base),
                self._gtn_state_index(element, row, gtn_base),
            )

    def Calc_Element_Stiffness(self):
        """Assemble the owned element tangents and their diagonal.

        Small strain: ``B^T C B`` with the derivative of the return map in the strain
        increment. Total Lagrangian: the corotational store and contraction of the base.
        """
        if self._gtn_small_strain:
            self._launch_ranges(
                self._small_strain_group_stiffness, self._plastic_row_base, self._gtn_row_base
            )
        else:
            super().Calc_Element_Stiffness()

    @ti.kernel
    def _small_strain_group_stiffness(self, stop: ti.i32, plastic_base: ti.i32, gtn_base: ti.i32):
        """Small-strain tangent of the implicit residual over the owned elements.

        Each point repeats the residual's return from the committed state and takes the
        library's derivative of the stress in the strain increment. The Voigt-metric product
        ``G C`` is symmetrized: the element matrix is stored for symmetric solvers, and the
        Aravas linearization is not symmetric once the porosity evolves.
        """
        ti.loop_config(block_dim=256)
        for row in range(stop):
            element = self._group_elem[row]
            prow = self._plastic_state_index(element, row, plastic_base)
            grow = self._gtn_state_index(element, row, gtn_base)
            Nodes_xyz = self.Sim.get_el_pos(element)
            D2 = self.Sim.getU(element)
            D1 = self.Sim.getU0(element)
            dt = self.Sim.dt_field[None]
            for i, j in ti.ndrange(self.nverts * self.dim, self.nverts * self.dim):
                self.Sim.Ktangent[element, i, j] = 0.0
            for GPi in ti.ndrange(self.Sim.element.nGP):
                B, strain_new = self.Sim.element.get_small_strain(GPi, Nodes_xyz, D2)
                _B0, strain_old = self.Sim.element.get_small_strain(GPi, Nodes_xyz, D1)
                inp = self._constit._make_input(
                    (strain_new - strain_old) / dt,
                    self.Sim.Stress0[element, GPi],
                    self.Sim.PEEQ0[prow, GPi],
                    self.Sim.VolFrc0[grow, GPi],
                    self.Sim.El_Temp0[prow, GPi],
                    dt,
                )
                inp.isnuc = ti.cast(self.Sim.IsNuc[grow, GPi], ti.i32)
                if ti.static(self._constit.stress_nucleation):
                    inp.chi_n = self._gtn_chi_row(self._constit, grow, GPi)
                    inp.isnuc = 1
                _out, _dsig_dsig_n, dsig_dstrain = self._constit.implicit_update_jacobians_elem(
                    inp, 0
                )
                GC = self._constit._voigt_metric() @ dsig_dstrain
                GC = 0.5 * (GC + GC.transpose())
                weight = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                BTC = ti.Matrix.zero(self.float_ti, self.nverts * self.dim, 6)
                for i in range(self.nverts * self.dim):
                    for k in ti.static(range(6)):
                        for m in ti.static(range(6)):
                            BTC[i, m] += B[k, i] * GC[k, m]
                for i in range(self.nverts * self.dim):
                    for j in range(self.nverts * self.dim):
                        entry = 0.0
                        for m in ti.static(range(6)):
                            entry += BTC[i, m] * B[m, j]
                        self.Sim.Ktangent[element, i, j] += entry * weight
            for v in range(self.nverts):
                node = self.Sim.ICON[element, v]
                for c in ti.static(range(self.dim)):
                    ti.atomic_add(
                        self.Sim.GlobalDiag[node][c],
                        self.Sim.Ktangent[element, v * self.dim + c, v * self.dim + c],
                    )

    def _tl_store_cmat_kernel(self):
        """Store the algorithmic tangents of the owned elements."""
        self._launch_ranges(self._store_group_cmat, self._plastic_row_base, self._gtn_row_base)

    @ti.kernel
    def _store_group_cmat(self, stop: ti.i32, plastic_base: ti.i32, gtn_base: ti.i32):
        ti.loop_config(block_dim=256)
        for row, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            element = self._group_elem[row]
            self._gtn_store_cmat_point(
                self._constit,
                element,
                GPi,
                0,
                self._plastic_state_index(element, row, plastic_base),
                self._gtn_state_index(element, row, gtn_base),
            )
