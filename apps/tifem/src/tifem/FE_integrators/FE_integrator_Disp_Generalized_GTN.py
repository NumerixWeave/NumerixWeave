"""Explicit FEM assembly over a registered spatial porous (generalized GTN) behaviour.

The frame Q transports the fixed material orientation R0. The single-material
operator stages results and checks their status before committing; its point
history lives in plain per-member fields that the start-state guard and
checkpoints carry. The owned operator updates native rows in the explicit step
transaction and contributes a device status to that transaction. Pre-degradation
stress is stored in the end frame so transport and pressure output survive a
physical failure latch.
"""

import numpy as np
import taichi as ti

from ticonstit.bricks.behaviour_contracts import SPATIAL_POROUS_BEHAVIOUR_CONTRACT
from tisolvers.utils.reductions import finite_as

from .FE_integrator_Disp_GTN import (
    GroupedExplicitGTNIntegrator,
)
from .FE_integrator_Disp_GTN import (
    MechanicalIntegrator as LegacyGTNIntegrator,
)

_INTEGER_STATE = frozenset({"isnuc", "material_failed"})


class StateFields:
    """Per-member point-history fields read and written as one mapping of arrays."""

    def __init__(self, fields):
        self.fields = dict(fields)

    def __getitem__(self, name):
        return self.fields[name]

    def to_numpy(self):
        return {name: field.to_numpy() for name, field in self.fields.items()}

    def from_numpy(self, arrays):
        for name, values in arrays.items():
            self.fields[name].from_numpy(values)


@ti.func
def seed_point_state(constit: ti.template(), sim: ti.template(), e, g, d_s, d_t):
    """Fresh history of one point from the start fields; ``chi_max`` is the initial peak.

    The material values are read from the behaviour's palette (``constit.gather``), not
    compiled into the kernel, so a changed card reuses the compiled kernel.
    """
    _row, payload = constit.gather()
    peak = constit.initial_peak(
        sim.Stress0[e, g],
        sim.PEEQ[e, g],
        sim.El_Temp[e, g],
        d_s,
        d_t,
        ti.cast(1.0, constit.float_ti),
        payload,
    )
    return constit.state_type(
        alpha=sim.PEEQ[e, g],
        f=sim.VolFrc[e, g],
        alphadot=sim.EPrate[e, g],
        T=sim.El_Temp[e, g],
        W=ti.cast(0.0, constit.float_ti),
        chi_max=peak,
        isnuc=ti.cast(sim.IsNuc[e, g], ti.i32),
        material_failed=ti.cast(sim.is_vanished[e, g] != 0, ti.i32),
    )


@ti.func
def midpoint_point_update(
    constit: ti.template(),
    sim: ti.template(),
    kinematics: ti.template(),
    e,
    g,
    F,
    detF,
    xyz_mid,
    velocity,
    dt,
    sigma_pre_old,
    frame_old,
    state,
    d_s,
    d_t,
):
    """One point's midpoint-frame return, with the material row and payload read from the
    behaviour's palette (``constit.gather``).

    Returns ``(valid, mech, sigma_pre, sigma, frame, strain)``: the mechanical result and
    the end-of-step pre-degradation stress, assembly stress, frame and Green strain. The
    return is skipped for a non-finite or non-positive ``det F``; ``valid`` also requires a
    converged return and finite kinematics, stresses, effective porosity, mean stress and
    state.
    """
    ft = constit.float_ti
    valid = finite_as(detF, ft) and detF > 0.0
    mech = constit.mechanical_result_type()
    sigma_pre = ti.Vector.zero(ft, 6)
    sigma = ti.Vector.zero(ft, 6)
    frame = ti.Matrix.identity(ft, 3)
    strain = ti.Vector.zero(ft, 6)
    if valid:
        _jm, dn_mid = sim.element.Jacobian_mat(g, xyz_mid)
        _L, D, _dR, half = kinematics.kinematics_and_rotation(velocity, dn_mid, dt)
        sigma_mid, rate_mid = kinematics.stress_to_voigt_MID(sigma_pre_old, D, half)
        frame_mid = half @ frame_old
        orientation = frame_mid @ sim.R_palette[sim.orient_id[e]]
        row, payload = constit.gather()
        # Negative limits keep the behaviour's configured iteration count and tolerance.
        result = constit.update_p(
            sigma_mid,
            rate_mid * dt,
            state,
            dt,
            d_s,
            d_t,
            ti.cast(1.0, ft),
            payload,
            row,
            -1,
            ti.cast(-1.0, ft),
            orientation,
        )
        mech = result.mechanical
        strain = sim.element.green_strain_from_F(F)
        sigma_pre = kinematics.update_stress_voigt_from_MID(result.sigma_pre, half)
        sigma = kinematics.update_stress_voigt_from_MID(result.sigma, half)
        frame = half @ frame_mid
        # The same product by 1/3 as the published Hydro mirror (see _publish_history).
        hydro = (sigma_pre[0] + sigma_pre[1] + sigma_pre[2]) * ti.cast(1.0 / 3.0, ft)
        valid = mech.converged == 1 and finite_as(mech.fstar, ft) and finite_as(hydro, ft)
        for i, j in ti.static(ti.ndrange(3, 3)):
            for matrix in ti.static((F, D, half, orientation, frame)):
                valid = valid and finite_as(matrix[i, j], ft)
        for i in ti.static(range(6)):
            for vector in ti.static((strain, sigma_pre, sigma)):
                valid = valid and finite_as(vector[i], ft)
        for name in ti.static(constit.state_fields):
            valid = valid and finite_as(ti.cast(mech[name], ft), ft)
    return valid, mech, sigma_pre, sigma, frame, strain


@ti.func
def latch_element_failure(sim: ti.template(), failed: ti.template(), row, e, fraction, ramp):
    """Count an element's failed points and vanish its points once the element has failed:
    each point that failed itself, or all of them when ``fraction`` of the points failed."""
    count = 0
    for g in range(sim.element.nGP):
        count += failed[row, g]
    sim.Frac[e] = ti.cast(count, ti.i8)
    for g in range(sim.element.nGP):
        point_failed = failed[row, g] == 1
        cascade = count >= fraction * sim.element.nGP
        if (point_failed or cascade) and sim.is_vanished[e, g] == 0:
            sim.is_vanished[e, g] = ti.cast(1, ti.i8)
            sim.ramp_counter[e, g] = ramp


@ti.data_oriented
class MechanicalIntegrator(LegacyGTNIntegrator):
    """One concrete registered porous behaviour over the supplied element set.

    ``_history`` holds the committed scalar state (one field per state member), with the
    pre-degradation stress ``_sigma_pre`` and the transported frame ``_frame``. A step
    stages every point, refuses the whole step on any non-converged return or non-finite
    kinematics, stress or state, and commits only when every point is valid.
    """

    CONSISTENT_TL_TANGENT_REFUSAL = (
        "the generalized GTN route runs explicit dynamics only and assembles no Newton tangent"
    )

    def __init__(self, Sim):
        constit = getattr(Sim, "Constit", None)
        if getattr(constit, "contract", None) != SPATIAL_POROUS_BEHAVIOUR_CONTRACT:
            raise TypeError("generalized GTN FEM requires a registered spatial porous behaviour")
        if constit.implicit:
            raise ValueError(
                "generalized GTN explicit FEM requires Behaviour.options.mode='explicit'"
            )
        if constit.float_ti != Sim.default_fp:
            raise TypeError("generalized GTN behaviour and FEM must share a dtype")
        if not hasattr(Sim, "R_palette") or not hasattr(Sim, "orient_id"):
            raise ValueError("generalized GTN FEM requires the external orientation palette")
        super().__init__(Sim)
        self._porous = constit
        shape = (self.NELM, Sim.element.nGP)

        def state_fields():
            return {
                name: ti.field(ti.i32 if name in _INTEGER_STATE else self.float_ti, shape=shape)
                for name in constit.state_fields
            }

        self._state = state_fields()
        self._history = StateFields(self._state)
        self._sigma_pre = ti.Vector.field(6, self.float_ti, shape=shape)
        self._frame = ti.Matrix.field(3, 3, self.float_ti, shape=shape)
        self._trial_state = state_fields()
        self._trial_fstar = ti.field(self.float_ti, shape=shape)
        self._trial_pre = ti.Vector.field(6, self.float_ti, shape=shape)
        self._trial_sigma = ti.Vector.field(6, self.float_ti, shape=shape)
        self._trial_frame = ti.Matrix.field(3, 3, self.float_ti, shape=shape)
        self._trial_strain = ti.Vector.field(6, self.float_ti, shape=shape)
        self._failure_count = ti.field(ti.i32, shape=())
        self._damage_s = ti.field(self.float_ti, shape=shape)
        self._damage_t = ti.field(self.float_ti, shape=shape)
        self._has_peak = hasattr(Sim, "SNUMX")
        self._has_shear_nodes = hasattr(Sim, "Phi0_shear")
        self._has_damage_nodes = hasattr(Sim, "Phi0")
        self._damage_supplied = False
        self._initialized = False

    def set_committed_damage(self, d_s_old, d_t_old):
        """Supply fixed old GP damage; never advance a phase-field solve here."""
        shape = (self.NELM, self.Sim.element.nGP)
        dtype = np.float32 if self.float_ti == ti.f32 else np.float64
        arrays = []
        for name, values in (("d_s_old", d_s_old), ("d_t_old", d_t_old)):
            values = np.broadcast_to(np.asarray(values, dtype=float), shape)
            if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
                raise ValueError(f"{name} must contain finite damage in [0, 1]")
            arrays.append(np.ascontiguousarray(values, dtype=dtype))
        self._damage_s.from_numpy(arrays[0])
        self._damage_t.from_numpy(arrays[1])
        self._damage_supplied = True

    def checkpoint_state_fields(self):
        """Committed point history a checkpoint must carry (indexed by original element)."""
        fields = {f"generalized_gtn_{name}": field for name, field in self._state.items()}
        fields.update(generalized_gtn_sigma_pre=self._sigma_pre, generalized_gtn_Q=self._frame)
        return fields

    def initialize_history(self):
        """Seed initial mechanical history once, before any start evaluation or restore.

        see lesson L446
        """
        if not self._initialized:
            self._prepare_old_damage()
            self._seed_history()
            self._initialized = True

    @ti.func
    def _load_state(self, e, g):
        state = self._porous.state_type()
        for name in ti.static(self._porous.state_fields):
            state[name] = self._state[name][e, g]
        return state

    @ti.kernel
    def _seed_history(self):
        for e, g in self._sigma_pre:
            state = seed_point_state(
                self._porous,
                self.Sim,
                e,
                g,
                self._damage_s[e, g],
                self._damage_t[e, g],
            )
            for name in ti.static(self._porous.state_fields):
                self._state[name][e, g] = state[name]
            self._sigma_pre[e, g] = self.Sim.Stress0[e, g]
            self._frame[e, g] = ti.Matrix.identity(self.float_ti, 3)

    @ti.kernel
    def _gather_old_damage(self):
        for e, g in self._damage_s:
            ds = ti.cast(0.0, self.float_ti)
            dt = ti.cast(0.0, self.float_ti)
            N = self.Sim.element.SF_at_GP(g)
            for a in ti.static(range(self.nverts)):
                node = self.Sim.ICON[e, a]
                if ti.static(self._porous.coupling.has_asb):
                    if ti.static(self._porous.coupling.has_spall):
                        ds += N[a] * self.Sim.Phi0_shear[node]
                    else:
                        ds += N[a] * self.Sim.Phi0[node]
                if ti.static(self._porous.coupling.has_spall):
                    dt += N[a] * self.Sim.Phi0[node]
            self._damage_s[e, g] = ds
            self._damage_t[e, g] = dt

    def _prepare_old_damage(self):
        coupling = self._porous.coupling
        if not self._damage_supplied and (coupling.has_asb or coupling.has_spall):
            if not self._has_damage_nodes or (
                coupling.has_asb and coupling.has_spall and not self._has_shear_nodes
            ):
                raise ValueError(
                    "PF requires committed Phi0 fields or set_committed_damage snapshots"
                )
            self._gather_old_damage()
            for values in (self._damage_s.to_numpy(), self._damage_t.to_numpy()):
                if not np.all(np.isfinite(values)) or np.any((values < 0) | (values > 1)):
                    raise ValueError("committed nodal PF damage must interpolate into [0, 1]")

    def Update(self):
        """Stage all GPs, refuse any numerical failure, then commit all GPs."""
        if not np.isfinite(self.Sim.dt) or self.Sim.dt <= 0:
            raise ValueError("generalized GTN FEM dt must be finite and positive")
        if self._initialized:
            self._prepare_old_damage()
        self.initialize_history()
        self._failure_count[None] = 0
        self._stage_update()
        failures = int(self._failure_count[None])
        if failures:
            raise RuntimeError(
                f"generalized GTN refused {failures} GP updates; no history committed"
            )
        self._commit_update()

    @ti.kernel
    def _stage_update(self):
        for e in range(self.NELM):
            xyz = self.Sim.get_el_pos(e)
            u0, u = self.Sim.getU0(e), self.Sim.getU(e)
            xyz_mid = xyz + (u0 + u) * 0.5
            velocity = (u - u0) / self.Sim.dt_field[None]
            for g in range(self.Sim.element.nGP):
                _jd, _dn, F, detF = self.Sim.element.get_DefGrad(g, xyz, u)
                state = self._load_state(e, g)
                if self.Sim.is_vanished[e, g] != 0:
                    state.material_failed = 1
                valid, mech, sigma_pre, sigma, frame, strain = midpoint_point_update(
                    self._porous,
                    self.Sim,
                    self._kinematics,
                    e,
                    g,
                    F,
                    detF,
                    xyz_mid,
                    velocity,
                    self.Sim.dt_field[None],
                    self._sigma_pre[e, g],
                    self._frame[e, g],
                    state,
                    self._damage_s[e, g],
                    self._damage_t[e, g],
                )
                if valid:
                    for name in ti.static(self._porous.state_fields):
                        self._trial_state[name][e, g] = mech[name]
                    self._trial_fstar[e, g] = mech.fstar
                    self._trial_pre[e, g] = sigma_pre
                    self._trial_sigma[e, g] = sigma
                    self._trial_frame[e, g] = frame
                    self._trial_strain[e, g] = strain
                if not valid:
                    ti.atomic_add(self._failure_count[None], 1)

    @ti.kernel
    def _commit_update(self):
        for e, g in self._sigma_pre:
            for name in ti.static(self._porous.state_fields):
                self._state[name][e, g] = self._trial_state[name][e, g]
            self._sigma_pre[e, g] = self._trial_pre[e, g]
            self._frame[e, g] = self._trial_frame[e, g]
            live = ti.cast(self.Sim.is_vanished[e, g] == 0, self.float_ti)
            self.Sim.Stress[e, g] = self._trial_sigma[e, g] * live
            self.Sim.VolFrc[e, g] = self._state["f"][e, g]
            self.Sim.PEEQ[e, g] = self._state["alpha"][e, g]
            self.Sim.EPrate[e, g] = self._state["alphadot"][e, g]
            self.Sim.El_Temp[e, g] = self._state["T"][e, g]
            self.Sim.IsNuc[e, g] = ti.cast(self._state["isnuc"][e, g], ti.i8)
            if ti.static(self._has_peak):
                self.Sim.SNUMX[e, g] = self._state["chi_max"][e, g]
            self.Sim.Hydro[e, g] = (
                self._trial_pre[e, g][0] + self._trial_pre[e, g][1] + self._trial_pre[e, g][2]
            ) / 3.0
            self.Sim.Fstar[e, g] = self._trial_fstar[e, g]
            self.Sim.Strain[e, g] = self._trial_strain[e, g]

    @ti.kernel
    def _check_element_failure_kernel(self):
        """Deletion bookkeeping uses the core failure flag, with no earlier threshold."""
        for e in range(self.NELM):
            latch_element_failure(
                self.Sim,
                self._state["material_failed"],
                e,
                e,
                self._gp_failure_fraction,
                ti.cast(self._ramp_window, self.float_ti),
            )

    def Calc_Inner_Force(self):
        raise NotImplementedError(
            "generalized GTN FEM supports explicit Update + Force_update only"
        )

    def Calc_Element_Stiffness(self):
        raise NotImplementedError("generalized GTN FEM implicit geometric tangent is not qualified")


@ti.data_oriented
class GroupedExplicitGeneralizedGTNIntegrator(GroupedExplicitGTNIntegrator):
    """Advance registered porous history on one owner's rows of the shared GP block."""

    CONSISTENT_TL_TANGENT_REFUSAL = (
        "the grouped generalized GTN route runs explicit dynamics only and assembles no "
        "Newton tangent"
    )

    def __init__(self, Sim, *, tl_scratch=None, allocate_tl_scratch=True):
        from tifem.Sim_managers.allocation.field_registry import GENERALIZED_GTN_STATE

        super().__init__(Sim, tl_scratch=tl_scratch, allocate_tl_scratch=allocate_tl_scratch)
        fields = Sim.fields
        view = fields.compact_gp_views["generalized_gtn"]
        self._state_index = view.original_to_storage
        self._native = {name: fields.get(fd.name) for name, fd in GENERALIZED_GTN_STATE.items()}
        self._initialized = False

    def set_constitutive_group(self, constitutive, element_ids):
        if (
            getattr(constitutive, "contract", None) != SPATIAL_POROUS_BEHAVIOUR_CONTRACT
            or constitutive.implicit
            or constitutive.float_ti != self.float_ti
            or constitutive.coupling.has_asb
            or constitutive.coupling.has_spall
        ):
            raise ValueError("Owned GTN requires a matching explicit mechanical porous behaviour")
        super().set_constitutive_group(constitutive, element_ids)

    def initialize_history(self):
        """Seed cold native rows before the first snapshot or checkpoint restore."""
        if not self._initialized:
            self._launch_ranges(self._seed_group)
            self._initialized = True

    def restore_history_mirrors(self):
        """Rebuild original-order output mirrors from restored native history."""
        self._launch_ranges(self._restore_group_mirrors)

    def Calc_Inner_Force(self):
        """Advance owned history, publish its mirrors, then deletion and force.

        The mirrors are rewritten by the same kernel a checkpoint restore runs: under fast
        math the update kernel may reassociate the mean stress of values it still holds, and
        a restored ``Hydro`` must equal the accepted one bit for bit
        (see lesson L20261119-f0ej).

        The history and deletion kernels of this class find their rows through the device
        map; the inherited force pass takes the first row of the GTN damage state, which
        this route keeps on every element (row = element).
        """
        self._launch_ranges(self._update_group)
        self._launch_ranges(self._restore_group_mirrors)
        self._launch_ranges(self._check_group_failure)
        self._launch_ranges(self._assemble_group_force, 0)

    @ti.func
    def _load_native_state(self, row, g):
        state = self._constit.state_type()
        for name in ti.static(self._constit.state_fields):
            state[name] = self._native[name][row, g]
        return state

    @ti.func
    def _store_native_state(self, row, g, state: ti.template()):
        for name in ti.static(self._constit.state_fields):
            self._native[name][row, g] = state[name]

    @ti.func
    def _publish_history(self, e, g, row):
        self.Sim.PEEQ[e, g] = self._native["alpha"][row, g]
        self.Sim.VolFrc[e, g] = self._native["f"][row, g]
        self.Sim.EPrate[e, g] = self._native["alphadot"][row, g]
        self.Sim.El_Temp[e, g] = self._native["T"][row, g]
        self.Sim.SNUMX[e, g] = self._native["chi_max"][row, g]
        self.Sim.IsNuc[e, g] = ti.cast(self._native["isnuc"][row, g], ti.i8)
        # The transported pre-degradation stress can remain nonzero after vanish.
        sigma = self._native["sigma_pre"][row, g]
        # An explicit product by 1/3: under fast math a division by a constant compiles to a
        # reciprocal product or not depending on the kernel, and the restored mirror must
        # equal the one the update kernel wrote, bit for bit.
        third = ti.cast(1.0 / 3.0, self.float_ti)
        self.Sim.Hydro[e, g] = (sigma[0] + sigma[1] + sigma[2]) * third

    @ti.kernel
    def _seed_group(self, stop: ti.i32):
        for k in range(stop):
            e = self._group_elem[k]
            row = self._state_index[e]
            for g in range(self.Sim.element.nGP):
                zero = ti.cast(0.0, self.float_ti)
                state = seed_point_state(self._constit, self.Sim, e, g, zero, zero)
                self._store_native_state(row, g, state)
                self._native["sigma_pre"][row, g] = self.Sim.Stress0[e, g]
                self._native["Q"][row, g] = ti.Matrix.identity(self.float_ti, 3)
                self._publish_history(e, g, row)

    @ti.kernel
    def _restore_group_mirrors(self, stop: ti.i32):
        for k in range(stop):
            e = self._group_elem[k]
            row = self._state_index[e]
            for g in range(self.Sim.element.nGP):
                self._publish_history(e, g, row)

    @ti.kernel
    def _update_group(self, stop: ti.i32):
        for k in range(stop):
            e = self._group_elem[k]
            row = self._state_index[e]
            xyz = self.Sim.get_el_pos(e)
            u0, u = self.Sim.getU0(e), self.Sim.getU(e)
            xyz_mid = xyz + (u0 + u) * 0.5
            dt = self.Sim.dt_field[None]
            velocity = (u - u0) / dt
            zero = ti.cast(0.0, self.float_ti)
            for g in range(self.Sim.element.nGP):
                _jd, _dn, F, detF = self.Sim.element.get_DefGrad(g, xyz, u)
                state = self._load_native_state(row, g)
                if self.Sim.is_vanished[e, g] != 0:
                    state.material_failed = 1
                valid, mech, sigma_pre, sigma, frame, strain = midpoint_point_update(
                    self._constit,
                    self.Sim,
                    self._kinematics,
                    e,
                    g,
                    F,
                    detF,
                    xyz_mid,
                    velocity,
                    dt,
                    self._native["sigma_pre"][row, g],
                    self._native["Q"][row, g],
                    state,
                    zero,
                    zero,
                )
                if valid:
                    self._store_native_state(row, g, mech)
                    self._native["sigma_pre"][row, g] = sigma_pre
                    self._native["Q"][row, g] = frame
                    self._publish_history(e, g, row)
                    live = ti.cast(self.Sim.is_vanished[e, g] == 0, self.float_ti)
                    self.Sim.Stress[e, g] = sigma * live
                    self.Sim.Fstar[e, g] = mech.fstar
                    self.Sim.Strain[e, g] = strain
                else:
                    ti.atomic_or(self._gtn_trial_failure[None], 1)

    @ti.kernel
    def _check_group_failure(self, stop: ti.i32):
        for k in range(stop):
            e = self._group_elem[k]
            latch_element_failure(
                self.Sim,
                self._native["material_failed"],
                self._state_index[e],
                e,
                self._gp_failure_fraction,
                ti.cast(self._ramp_window, self.float_ti),
            )
