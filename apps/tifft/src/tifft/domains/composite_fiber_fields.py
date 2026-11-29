"""Constituent fiber rupture inside linear composite boxels.

Entry points: ``attach_composite_fiber_slices``, ``refresh_composite_fiber_stiffness``,
``update_history_composite_fiber``. Each yarn constituent's stiffness is degraded
(cohesive-plane or axial PF-CZM) BEFORE the laminate/Voigt condensation that
rebuilds ``C_eff_p2``; stiffnesses are orthonormal Mandel, penalties stay intact.
"""

# No ``from __future__ import annotations``: Taichi resolves annotations at runtime.

from dataclasses import replace
from typing import Any

import numpy as np
import taichi as ti

from ticonstit.AxialFiberPhaseField import (
    axial_degraded_stiffness_mandel_ti,
    axial_tensile_energy_mandel_ti,
)
from ticonstit.CompositeBoxelMandel import (
    acoustic_mandel_ti,
    bulk_modulus_mandel_ti,
    cohesive_condensed_stiffness_mandel_ti,
    laminate_condense_mandel_ti,
    laminate_constituent_strains_mandel_ti,
    mandel_basis_ti,
    mandel_to_pattern2_ti,
    mandel_to_sym_ti,
    sym_to_mandel_ti,
)
from ticonstit.CompositeCohesive import cohesive_boxel_jump_ti, decide_contact_and_jump_ti
from ticonstit.CompositeCohesiveDerivative import cohesive_drive_derivative_ti
from ticonstit.utils.elastic_tensor import tensor4_to_mandel
from tifft.domains.material_domain_manager import MaterialDomainManager

__all__ = [
    "CompositeFiberPlaneData",
    "CompositeMultiphaseFiberData",
    "attach_composite_fiber_slices",
    "refresh_composite_fiber_stiffness",
    "refresh_pair_fiber_stiffness",
    "update_history_composite_fiber",
    "update_history_pair_fiber",
]


@ti.data_oriented
class CompositeFiberPlaneData:
    """Pair-boxel fiber-family slices of a linear pair domain's constituents.

    ``has_plus``/``has_minus`` are ``ti.static`` branches; ``dof_*[k]`` is the
    channel dof of record slot ``k``; intact ``C_*6`` are orthonormal Mandel.
    Contact and coefficient anchors are paired; see lesson L271.
    """

    def __init__(
        self,
        *,
        mat_id: int,
        phase_plus: int,
        phase_minus: int,
        C_plus6: np.ndarray,
        C_minus6: np.ndarray,
        state_plus: Any,
        dof_plus: ti.Field | None,
        state_minus: Any,
        dof_minus: ti.Field | None,
        composite_data: Any,
        composite_cohesive: Any,
    ) -> None:
        self.mat_id = int(mat_id)
        self.phase_plus = int(phase_plus)
        self.phase_minus = int(phase_minus)
        self.has_plus = state_plus is not None
        self.has_minus = state_minus is not None
        if not (self.has_plus or self.has_minus):
            raise ValueError(
                "CompositeFiberPlaneData: at least one constituent must carry a fiber family"
            )
        self.state_plus = state_plus
        self.state_minus = state_minus
        self.dof_plus = dof_plus
        self.dof_minus = dof_minus
        self.data = composite_data
        self.coh = composite_cohesive
        self.has_coh = composite_cohesive is not None
        self.has_K_eff = getattr(composite_data, "K_eff", None) is not None
        Cp = np.asarray(C_plus6, dtype=np.float64)
        Cm = np.asarray(C_minus6, dtype=np.float64)
        self.dtype = composite_data.c_plus.dtype
        self.C_plus6 = Cp
        self.C_minus6 = Cm
        self._Cp = ti.Matrix([[float(Cp[i, j]) for j in range(6)] for i in range(6)], self.dtype)
        self._Cm = ti.Matrix([[float(Cm[i, j]) for j in range(6)] for i in range(6)], self.dtype)
        for side, state in (("p", state_plus), ("m", state_minus)):
            if state is None:
                continue
            a = np.asarray(state.axis_unit, dtype=np.float64)
            A = np.asarray(state.acoustic_ref, dtype=np.float64)
            setattr(self, f"_axis_{side}", ti.Vector([float(v) for v in a], self.dtype))
            setattr(
                self,
                f"_A_{side}",
                ti.Matrix([[float(A[i, j]) for j in range(3)] for i in range(3)], self.dtype),
            )
            setattr(self, f"_eta_{side}", float(state.eta_F))
            setattr(self, f"_K_n_{side}", float(state.K_n_ref))
            setattr(self, f"_K_s_{side}", float(state.K_s_ref))
        self.names = tuple(s.name for s in (state_plus, state_minus) if s is not None)

    @property
    def n_voxels(self) -> int:
        return int(self.data.c_plus.shape[0])

    @ti.func
    def box_plus(self, k):
        """``C_+,box`` at record slot ``k`` (intact ``C_+`` when ``+`` carries no fiber family)."""
        C = self._Cp
        if ti.static(self.has_plus):
            d = self.dof_plus[k]
            w = self.state_plus.degradation_at_dof(d)
            if ti.static(self.state_plus.is_axial_pf):
                C = axial_degraded_stiffness_mandel_ti(
                    self._Cp, self._axis_p, w, self.state_plus.axial_active[d]
                )
            else:
                C = cohesive_condensed_stiffness_mandel_ti(
                    self._Cp, self._axis_p, self._eta_p, self._K_n_p, self._K_s_p,
                    w, self.state_plus.contact_state[d],
                )  # fmt: skip
        return C

    @ti.func
    def box_minus(self, k):
        C = self._Cm
        if ti.static(self.has_minus):
            d = self.dof_minus[k]
            w = self.state_minus.degradation_at_dof(d)
            if ti.static(self.state_minus.is_axial_pf):
                C = axial_degraded_stiffness_mandel_ti(
                    self._Cm, self._axis_m, w, self.state_minus.axial_active[d]
                )
            else:
                C = cohesive_condensed_stiffness_mandel_ti(
                    self._Cm, self._axis_m, self._eta_m, self._K_n_m, self._K_s_m,
                    w, self.state_minus.contact_state[d],
                )  # fmt: skip
        return C

    @ti.func
    def box_plus_accepted(self, k):
        """Plus constituent stiffness with the accepted fiber coefficient."""
        C = self._Cp
        if ti.static(self.has_plus):
            d = self.dof_plus[k]
            w = self.state_plus.degradation_at_accepted_dof(d)
            if ti.static(self.state_plus.is_axial_pf):
                C = axial_degraded_stiffness_mandel_ti(
                    self._Cp, self._axis_p, w, self.state_plus.axial_active_accepted[d]
                )
            else:
                C = cohesive_condensed_stiffness_mandel_ti(
                    self._Cp, self._axis_p, self._eta_p, self._K_n_p, self._K_s_p,
                    w, self.state_plus.contact_state_accepted[d],
                )  # fmt: skip
        return C

    @ti.func
    def box_minus_accepted(self, k):
        """Minus constituent stiffness with the accepted fiber coefficient."""
        C = self._Cm
        if ti.static(self.has_minus):
            d = self.dof_minus[k]
            w = self.state_minus.degradation_at_accepted_dof(d)
            if ti.static(self.state_minus.is_axial_pf):
                C = axial_degraded_stiffness_mandel_ti(
                    self._Cm, self._axis_m, w, self.state_minus.axial_active_accepted[d]
                )
            else:
                C = cohesive_condensed_stiffness_mandel_ti(
                    self._Cm, self._axis_m, self._eta_m, self._K_n_m, self._K_s_m,
                    w, self.state_minus.contact_state_accepted[d],
                )  # fmt: skip
        return C

    @ti.func
    def box_plus_history(self, k):
        """Plus stiffness for History: accepted coefficients, current axial branch."""
        C = self.box_plus_accepted(k)
        if ti.static(self.has_plus):
            if ti.static(self.state_plus.is_axial_pf):
                d = self.dof_plus[k]
                w = self.state_plus.degradation_at_accepted_dof(d)
                C = axial_degraded_stiffness_mandel_ti(
                    self._Cp, self._axis_p, w, self.state_plus.axial_active[d]
                )
        return C

    @ti.func
    def box_minus_history(self, k):
        """Minus stiffness for History: accepted coefficients, current axial branch."""
        C = self.box_minus_accepted(k)
        if ti.static(self.has_minus):
            if ti.static(self.state_minus.is_axial_pf):
                d = self.dof_minus[k]
                w = self.state_minus.degradation_at_accepted_dof(d)
                C = axial_degraded_stiffness_mandel_ti(
                    self._Cm, self._axis_m, w, self.state_minus.axial_active[d]
                )
        return C

    @ti.func
    def interface_normal(self, k):
        # ``normal_xyz`` is a scalar (n, 3) field of raw (unnormalized) bundle normals.
        n = ti.Vector(
            [self.data.normal_xyz[k, 0], self.data.normal_xyz[k, 1], self.data.normal_xyz[k, 2]],
            self.dtype,
        )
        return n / n.norm()

    @property
    def transaction_fields(self) -> tuple[tuple[str, ti.Field], ...]:
        """The refreshed per-boxel operators must roll back with the fiber damage."""
        out = [("C_eff_p2", self.data.C_eff_p2)]
        if self.data.K_eff is not None:
            out.append(("K_eff", self.data.K_eff))
        if self.has_coh:
            out.append(("acoustic_eff", self.coh.acoustic_eff))
        return tuple(out)


@ti.data_oriented
class CompositeMultiphaseFiberData:
    """Axial-fiber slices of one four-constituent linear Voigt mixture.

    Energy ``sum_p c_p psi_p(eps)`` at common strain: each yarn stiffness is
    degraded before the sum and its drive and crack density carry the same ``c_p``.
    """

    def __init__(
        self,
        *,
        mat_id: int,
        phase_ids: tuple[int, ...],
        stiffnesses6: tuple[np.ndarray, ...],
        states: tuple[Any, ...],
        dofs: tuple[ti.Field | None, ...],
        composite_data: Any,
    ) -> None:
        if len(phase_ids) != 4 or len(stiffnesses6) != 4 or len(states) != 4 or len(dofs) != 4:
            raise ValueError("CompositeMultiphaseFiberData requires exactly four constituents")
        if not any(state is not None for state in states):
            raise ValueError("CompositeMultiphaseFiberData requires an axial-fiber constituent")
        if any(state is not None and not state.is_axial_pf for state in states):
            raise NotImplementedError(
                "composite multiphase fiber degradation supports wu_nguyen_axial only"
            )
        self.mat_id = int(mat_id)
        self.phase_ids = tuple(int(v) for v in phase_ids)
        self.data = composite_data
        self.dtype = composite_data.phase_fractions.dtype
        self.has_K_eff = getattr(composite_data, "K_eff", None) is not None
        self.names = tuple(state.name for state in states if state is not None)
        for p, (C6, state, dof) in enumerate(zip(stiffnesses6, states, dofs, strict=True)):
            C = np.asarray(C6, dtype=np.float64)
            setattr(self, f"C{p}6", C)
            setattr(
                self,
                f"_C{p}",
                ti.Matrix([[float(C[i, j]) for j in range(6)] for i in range(6)], self.dtype),
            )
            setattr(self, f"state{p}", state)
            setattr(self, f"dof{p}", dof)
            setattr(self, f"has{p}", state is not None)
            if state is not None:
                a = np.asarray(state.axis_unit, dtype=np.float64)
                setattr(self, f"_axis{p}", ti.Vector([float(v) for v in a], self.dtype))

    @property
    def n_voxels(self) -> int:
        return int(self.data.phase_fractions.shape[0])

    @ti.func
    def box0(self, k, accepted: ti.template(), history: ti.template()):
        C = self._C0
        if ti.static(self.has0):
            d = self.dof0[k]
            if d >= 0:
                w = self.state0.degradation_at_dof(d)
                active = self.state0.axial_active[d]
                if ti.static(accepted):
                    w = self.state0.degradation_at_accepted_dof(d)
                    active = self.state0.axial_active_accepted[d]
                if ti.static(history):
                    active = self.state0.axial_active[d]
                C = axial_degraded_stiffness_mandel_ti(self._C0, self._axis0, w, active)
        return C

    @ti.func
    def box1(self, k, accepted: ti.template(), history: ti.template()):
        C = self._C1
        if ti.static(self.has1):
            d = self.dof1[k]
            if d >= 0:
                w = self.state1.degradation_at_dof(d)
                active = self.state1.axial_active[d]
                if ti.static(accepted):
                    w = self.state1.degradation_at_accepted_dof(d)
                    active = self.state1.axial_active_accepted[d]
                if ti.static(history):
                    active = self.state1.axial_active[d]
                C = axial_degraded_stiffness_mandel_ti(self._C1, self._axis1, w, active)
        return C

    @ti.func
    def box2(self, k, accepted: ti.template(), history: ti.template()):
        C = self._C2
        if ti.static(self.has2):
            d = self.dof2[k]
            if d >= 0:
                w = self.state2.degradation_at_dof(d)
                active = self.state2.axial_active[d]
                if ti.static(accepted):
                    w = self.state2.degradation_at_accepted_dof(d)
                    active = self.state2.axial_active_accepted[d]
                if ti.static(history):
                    active = self.state2.axial_active[d]
                C = axial_degraded_stiffness_mandel_ti(self._C2, self._axis2, w, active)
        return C

    @ti.func
    def box3(self, k, accepted: ti.template(), history: ti.template()):
        C = self._C3
        if ti.static(self.has3):
            d = self.dof3[k]
            if d >= 0:
                w = self.state3.degradation_at_dof(d)
                active = self.state3.axial_active[d]
                if ti.static(accepted):
                    w = self.state3.degradation_at_accepted_dof(d)
                    active = self.state3.axial_active_accepted[d]
                if ti.static(history):
                    active = self.state3.axial_active[d]
                C = axial_degraded_stiffness_mandel_ti(self._C3, self._axis3, w, active)
        return C

    @property
    def transaction_fields(self) -> tuple[tuple[str, ti.Field], ...]:
        out = [("C_eff_p2", self.data.C_eff_p2)]
        if self.data.K_eff is not None:
            out.append(("K_eff", self.data.K_eff))
        return tuple(out)


@ti.kernel
def _refresh_pair_fiber_stiffness(
    rec: ti.template(), n_vox: ti.i32, accepted_history: ti.template()
):
    """``C_eff_p2[k]``, ``K_eff[k]`` (and ``acoustic_eff[k]``) from the degraded constituents."""
    for k in range(n_vox):
        n = rec.interface_normal(k)
        c = rec.data.c_plus[k]
        Cp, Cm = rec._Cp, rec._Cm
        if ti.static(accepted_history):
            Cp, Cm = rec.box_plus_accepted(k), rec.box_minus_accepted(k)
        else:
            Cp, Cm = rec.box_plus(k), rec.box_minus(k)
        Ceff = laminate_condense_mandel_ti(Cp, Cm, c, n)
        P2 = mandel_to_pattern2_ti(Ceff)
        for a in ti.static(range(6)):
            for b in ti.static(range(6)):
                rec.data.C_eff_p2[k, a, b] = P2[a, b]  # scalar (n, 6, 6) field
        if ti.static(rec.has_K_eff):
            rec.data.K_eff[k] = bulk_modulus_mandel_ti(Ceff)
        if ti.static(rec.has_coh):
            rec.coh.acoustic_eff[k] = acoustic_mandel_ti(Ceff, rec.coh.normal_unit[k])


def refresh_pair_fiber_stiffness(
    record: CompositeFiberPlaneData, *, accepted_history: bool = False
) -> None:
    """Rebuild one pair domain's stored operators at the frozen fiber damage."""
    _refresh_pair_fiber_stiffness(record, int(record.n_voxels), bool(accepted_history))


@ti.kernel
def _refresh_multiphase_fiber_stiffness(
    rec: ti.template(), n_vox: ti.i32, accepted_history: ti.template()
):
    """Rebuild the existing linear Voigt mixture from degraded constituents."""
    for k in range(n_vox):
        C0 = rec.box0(k, accepted_history, False)
        C1 = rec.box1(k, accepted_history, False)
        C2 = rec.box2(k, accepted_history, False)
        C3 = rec.box3(k, accepted_history, False)
        Ceff = (
            rec.data.phase_fractions[k, 0] * C0
            + rec.data.phase_fractions[k, 1] * C1
            + rec.data.phase_fractions[k, 2] * C2
            + rec.data.phase_fractions[k, 3] * C3
        )
        P2 = mandel_to_pattern2_ti(Ceff)
        for a in ti.static(range(6)):
            for b in ti.static(range(6)):
                rec.data.C_eff_p2[k, a, b] = P2[a, b]
        if ti.static(rec.has_K_eff):
            rec.data.K_eff[k] = bulk_modulus_mandel_ti(Ceff)


def refresh_multiphase_fiber_stiffness(
    record: CompositeMultiphaseFiberData, *, accepted_history: bool = False
) -> None:
    _refresh_multiphase_fiber_stiffness(record, int(record.n_voxels), bool(accepted_history))


def refresh_composite_fiber_stiffness(record: Any, *, accepted_history: bool = False) -> None:
    """Refresh a pair laminate or a linear multiphase Voigt record."""
    if isinstance(record, CompositeMultiphaseFiberData):
        refresh_multiphase_fiber_stiffness(record, accepted_history=accepted_history)
    else:
        refresh_pair_fiber_stiffness(record, accepted_history=accepted_history)


@ti.kernel
def _update_history_pair_fiber(
    idx_list: ti.template(),
    rec: ti.template(),
    sim_data: ti.template(),
    strain: ti.template(),
    primary_degradation_local: ti.template(),
    primary_kappa: ti.template(),
    primary_a1: ti.template(),
    mode_code: ti.template(),
    use_accepted_snapshot: ti.template(),
    history_threshold: ti.template(),
):
    """Fiber-plane History of a pair boxel from the constituent strain of the degraded laminate."""
    for k in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[k])
        eps6 = sym_to_mandel_ti(strain[I])
        n = rec.interface_normal(k)
        c = rec.data.c_plus[k]
        Cp = rec.box_plus_history(k)
        Cm = rec.box_minus_history(k)
        primary_weight = 1.0
        if ti.static(rec.has_coh):
            # Eliminate the primary cohesive jump first: the fiber drive differentiates
            # the same condensed energy, so it needs the regular macro strain.
            Ceff = laminate_condense_mandel_ti(Cp, Cm, c, n)
            n_primary = rec.coh.normal_unit[k]
            acoustic = acoustic_mandel_ti(Ceff, n_primary)
            primary_w = primary_degradation_local(
                sim_data._read_damage_at(I),
                rec.coh.a1[k],
                primary_kappa,
                sim_data._pf_ratio_at(I),
            )
            traction = mandel_to_sym_ti(Ceff @ eps6) @ n_primary
            delta = cohesive_boxel_jump_ti(
                n_primary,
                acoustic,
                rec.coh.eta_Gamma[k],
                rec.coh.K_n[k],
                rec.coh.K_s[k],
                primary_w,
                rec.coh.contact_state[k],
                traction,
            )
            eps6 -= rec.coh.eta_Gamma[k] * (mandel_basis_ti(n_primary) @ delta)
        else:
            primary_weight = primary_degradation_local(
                sim_data._read_damage_at(I),
                primary_a1,
                primary_kappa,
                sim_data._pf_ratio_at(I),
            )
        eps_p, eps_m = laminate_constituent_strains_mandel_ti(Cp, Cm, c, n, eps6)
        if ti.static(rec.has_plus):
            d = rec.dof_plus[k]
            if ti.static(rec.state_plus.is_axial_pf):
                H = primary_weight * axial_tensile_energy_mandel_ti(rec._Cp, rec._axis_p, eps_p)
                rec.state_plus.axial_update_at_dof(
                    d, H, c, ti.cast(H > 0.0, ti.i32), mode_code,
                    use_accepted_snapshot, history_threshold,
                )  # fmt: skip
            else:
                w = rec.state_plus.degradation_at_accepted_dof(d)
                t_L = mandel_to_sym_ti(rec._Cp @ eps_p) @ rec._axis_p
                contact, delta = decide_contact_and_jump_ti(
                    rec._axis_p, rec._A_p, rec._eta_p, rec._K_n_p, rec._K_s_p, w, t_L
                )
                drive_derivative = cohesive_drive_derivative_ti(
                    rec._axis_p,
                    rec._A_p,
                    rec._eta_p,
                    rec._K_n_p,
                    rec._K_s_p,
                    w,
                    rec.state_plus.degradation_derivative_at_accepted_dof(d),
                    contact,
                    t_L,
                )
                rec.state_plus.plane_update_at_dof(
                    d, delta, contact, w, rec._K_n_p, rec._K_s_p, rec._eta_p,
                    drive_derivative,
                    mode_code, use_accepted_snapshot, history_threshold,
                )  # fmt: skip
        if ti.static(rec.has_minus):
            d = rec.dof_minus[k]
            if ti.static(rec.state_minus.is_axial_pf):
                H = primary_weight * axial_tensile_energy_mandel_ti(rec._Cm, rec._axis_m, eps_m)
                rec.state_minus.axial_update_at_dof(
                    d, H, 1.0 - c, ti.cast(H > 0.0, ti.i32), mode_code,
                    use_accepted_snapshot, history_threshold,
                )  # fmt: skip
            else:
                w = rec.state_minus.degradation_at_accepted_dof(d)
                t_L = mandel_to_sym_ti(rec._Cm @ eps_m) @ rec._axis_m
                contact, delta = decide_contact_and_jump_ti(
                    rec._axis_m, rec._A_m, rec._eta_m, rec._K_n_m, rec._K_s_m, w, t_L
                )
                drive_derivative = cohesive_drive_derivative_ti(
                    rec._axis_m,
                    rec._A_m,
                    rec._eta_m,
                    rec._K_n_m,
                    rec._K_s_m,
                    w,
                    rec.state_minus.degradation_derivative_at_accepted_dof(d),
                    contact,
                    t_L,
                )
                rec.state_minus.plane_update_at_dof(
                    d, delta, contact, w, rec._K_n_m, rec._K_s_m, rec._eta_m,
                    drive_derivative,
                    mode_code, use_accepted_snapshot, history_threshold,
                )  # fmt: skip


def update_history_pair_fiber(
    domain,
    record: CompositeFiberPlaneData,
    sim_data,
    strain,
    primary_degradation_local,
    primary_kappa: float,
    primary_a1: float,
    mode_code: int,
    use_accepted_snapshot: bool,
    history_threshold: float,
) -> None:
    _update_history_pair_fiber(
        domain.voxel_indices,
        record,
        sim_data,
        strain,
        primary_degradation_local,
        float(primary_kappa),
        float(primary_a1),
        int(mode_code),
        bool(use_accepted_snapshot),
        float(history_threshold),
    )


@ti.kernel
def _update_history_multiphase_fiber(
    idx_list: ti.template(),
    rec: ti.template(),
    sim_data: ti.template(),
    strain: ti.template(),
    primary_degradation: ti.template(),
    mode_code: ti.template(),
    use_accepted_snapshot: ti.template(),
    history_threshold: ti.template(),
):
    """Common-strain constituent drives of the linear Voigt mixture."""
    for k in range(idx_list.shape[0]):
        I = sim_data._unflatten(idx_list[k])
        eps6 = sym_to_mandel_ti(strain[I])
        primary_weight = sim_data._degrade_at(primary_degradation, sim_data._read_damage_at(I), I)
        if ti.static(rec.has0):
            if rec.dof0[k] >= 0:
                H = primary_weight * axial_tensile_energy_mandel_ti(rec._C0, rec._axis0, eps6)
                rec.state0.axial_update_at_dof(
                    rec.dof0[k], H, rec.data.phase_fractions[k, 0], ti.cast(H > 0.0, ti.i32),
                    mode_code, use_accepted_snapshot, history_threshold,
                )  # fmt: skip
        if ti.static(rec.has1):
            if rec.dof1[k] >= 0:
                H = primary_weight * axial_tensile_energy_mandel_ti(rec._C1, rec._axis1, eps6)
                rec.state1.axial_update_at_dof(
                    rec.dof1[k], H, rec.data.phase_fractions[k, 1], ti.cast(H > 0.0, ti.i32),
                    mode_code, use_accepted_snapshot, history_threshold,
                )  # fmt: skip
        if ti.static(rec.has2):
            if rec.dof2[k] >= 0:
                H = primary_weight * axial_tensile_energy_mandel_ti(rec._C2, rec._axis2, eps6)
                rec.state2.axial_update_at_dof(
                    rec.dof2[k], H, rec.data.phase_fractions[k, 2], ti.cast(H > 0.0, ti.i32),
                    mode_code, use_accepted_snapshot, history_threshold,
                )  # fmt: skip
        if ti.static(rec.has3):
            if rec.dof3[k] >= 0:
                H = primary_weight * axial_tensile_energy_mandel_ti(rec._C3, rec._axis3, eps6)
                rec.state3.axial_update_at_dof(
                    rec.dof3[k], H, rec.data.phase_fractions[k, 3], ti.cast(H > 0.0, ti.i32),
                    mode_code, use_accepted_snapshot, history_threshold,
                )  # fmt: skip


def update_history_composite_fiber(
    domain,
    record: Any,
    sim_data,
    strain,
    mode_code: int,
    use_accepted_snapshot: bool,
    history_threshold: float,
) -> None:
    """Update pair-recovered or multiphase common-strain axial history."""
    if isinstance(record, CompositeMultiphaseFiberData):
        primary_degradation = sim_data._composite_degradation_func(domain)
        _update_history_multiphase_fiber(
            domain.voxel_indices,
            record,
            sim_data,
            strain,
            primary_degradation,
            int(mode_code),
            bool(use_accepted_snapshot),
            float(history_threshold),
        )
    else:
        primary_pf = domain.composite_pf.PF_Spall
        primary_kappa = (
            float(record.coh.params["kappa_Gamma"])
            if record.has_coh
            else float(primary_pf.Params.kappa)
        )
        primary_a1 = float(primary_pf.Params.a1)
        update_history_pair_fiber(
            domain,
            record,
            sim_data,
            strain,
            primary_pf.degradation_local,
            primary_kappa,
            primary_a1,
            mode_code,
            use_accepted_snapshot,
            history_threshold,
        )


def _record_phase_ids(record: Any) -> tuple[int, ...]:
    if isinstance(record, CompositeMultiphaseFiberData):
        return record.phase_ids
    return (record.phase_plus, record.phase_minus)


def attach_composite_fiber_slices(
    domain_manager: MaterialDomainManager,
    materials: dict[int, Any],
    physical_C4s: dict[int, np.ndarray],
    families: dict[int, Any],
) -> int:
    """Attach constituent fiber slices to linear pair and multiphase domains; return the count."""
    from tifft.domains.yarn_cohesive_fields import (
        multiphase_descriptor_for,
        pair_descriptor_for,
    )

    if not families:
        return 0
    new_domains = []
    n_attached = 0
    for domain in domain_manager.domains:
        desc = pair_descriptor_for(materials, domain)
        if desc is None:
            mixture = multiphase_descriptor_for(materials, domain)
            if mixture is None:
                new_domains.append(domain)
                continue
            phase_ids = tuple(int(v) for v in mixture.phase_ids)
            states = tuple(families.get(pid) for pid in phase_ids)
            if not any(state is not None for state in states):
                new_domains.append(domain)
                continue
            if any(state is not None and not state.is_axial_pf for state in states):
                # A cohesive-plane law has an opening the common-strain mixture cannot carry.
                new_domains.append(domain)
                continue
            flat = np.asarray(domain.voxel_indices.to_numpy(), dtype=np.int64)
            fractions = np.asarray(domain.composite_data.phase_fractions.to_numpy())
            dofs = tuple(
                None if state is None else state.dof_map_for_subset(flat, fractions[:, p] > 0.0)
                for p, state in enumerate(states)
            )
            record = CompositeMultiphaseFiberData(
                mat_id=int(domain.mat_id),
                phase_ids=phase_ids,
                stiffnesses6=tuple(
                    tensor4_to_mandel(np.asarray(physical_C4s[pid], dtype=np.float64))
                    for pid in phase_ids
                ),
                states=states,
                dofs=dofs,
                composite_data=domain.composite_data,
            )
            new_domains.append(replace(domain, composite_fiber=record))
            n_attached += 1
            continue
        p_id, m_id = int(desc.phase_plus_id), int(desc.phase_minus_id)
        state_p = families.get(p_id)
        state_m = families.get(m_id)
        if state_p is None and state_m is None:
            new_domains.append(domain)
            continue
        flat = domain.voxel_indices.to_numpy()
        record = CompositeFiberPlaneData(
            mat_id=int(domain.mat_id),
            phase_plus=p_id,
            phase_minus=m_id,
            C_plus6=tensor4_to_mandel(np.asarray(physical_C4s[p_id], dtype=np.float64)),
            C_minus6=tensor4_to_mandel(np.asarray(physical_C4s[m_id], dtype=np.float64)),
            state_plus=state_p,
            dof_plus=None if state_p is None else state_p.dof_map_for(flat),
            state_minus=state_m,
            dof_minus=None if state_m is None else state_m.dof_map_for(flat),
            composite_data=domain.composite_data,
            composite_cohesive=getattr(domain, "composite_cohesive", None),
        )
        new_domains.append(replace(domain, composite_fiber=record))
        n_attached += 1
    domain_manager.domains = new_domains
    # gc_scale = constituent volume fraction before the first History/RHS; pure voxels keep 1.
    for domain in domain_manager.domains:
        rec = getattr(domain, "composite_fiber", None)
        if rec is None:
            continue
        if isinstance(rec, CompositeMultiphaseFiberData):
            fractions = np.asarray(rec.data.phase_fractions.to_numpy())
            for p in range(4):
                state = getattr(rec, f"state{p}")
                if state is None:
                    continue
                dof = getattr(rec, f"dof{p}").to_numpy()
                active = dof >= 0
                weights = state.gc_scale.to_numpy()
                weights[dof[active]] = fractions[active, p]
                state.gc_scale.from_numpy(weights)
        else:
            c = np.asarray(rec.data.c_plus.to_numpy())
            for state, dof, weights_here in (
                (rec.state_plus, rec.dof_plus, c),
                (rec.state_minus, rec.dof_minus, 1.0 - c),
            ):
                if state is None or not state.is_axial_pf:
                    continue
                mapped = dof.to_numpy()
                weights = state.gc_scale.to_numpy()
                weights[mapped] = weights_here
                state.gc_scale.from_numpy(weights)
    for state in families.values():
        state.participants = [
            d
            for d in domain_manager.domains
            if (d.constitutive_kind == "standard" and int(d.mat_id) == state.mat_id)
            or (
                getattr(d, "composite_fiber", None) is not None
                and state.mat_id in _record_phase_ids(d.composite_fiber)
            )
        ]
    for domain in domain_manager.domains:
        rec = getattr(domain, "composite_fiber", None)
        if rec is not None:
            refresh_composite_fiber_stiffness(rec)
    return n_attached
