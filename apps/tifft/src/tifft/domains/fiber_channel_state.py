"""Family-level state of a fiber-rupture damage channel ``phi_F^c``.

Entry points: ``FiberFamilyState``, ``fiber_channel_name``. The channel lives on the
union of pure-yarn voxels and pair boxels carrying that yarn, indexed by channel
dof ``d`` (sorted flat order); each participant maps its record slot via ``dof[k]``.

On x slabs a rank holds the dofs of its own voxels. Every rank has every family, also one without a
voxel on its slab (``n_dof == 0``; its fields then hold one unused entry), because the operator and
the solver of the channel are collectives.
"""

# No ``from __future__ import annotations``: Taichi resolves annotations at runtime.

from typing import Any

import numpy as np
import taichi as ti

from ticonstit.CompositeCohesive import (
    a1_latch_mode_code,
    cohesive_a1,
    effective_penalty_stiffness,
    interface_traction_split_ti,
    latched_cohesive_a1,
    mixed_mode_strength,
    mode_mix_from_split,
    nucleation_drive,
    update_mode_mix_history,
)
from ticonstit.CompositeCohesive import (
    gc_scale as gc_scale_of,
)
from ticonstit.PFF.aniso_ell import ell_ratio_from_structure_ti
from tifft.domains.irreversibility import (
    IRREVERSIBILITY_HISTORY,
    IRREVERSIBILITY_HYBRID_HISTORY,
)
from tifft.Operators.compact_fd_neumann import build_compact_fd_neumann

__all__ = ["FiberFamilyState", "fiber_channel_name"]


def fiber_channel_name(mat_id: int) -> str:
    """Channel / output name of the fiber plane of material ``mat_id``: ``fiber_m<id>``."""
    return f"fiber_m{int(mat_id)}"


@ti.data_oriented
class FiberFamilyState:
    """Compact per-dof state of one fiber family's rupture channel over its voxel union."""

    # Normal-only onset gate: sigma_s -> "infinity", kept finite so B / sigma_s^2 -> 0 stays finite.
    SIGMA_S_GATE = 1.0e30

    def __init__(
        self,
        *,
        mat_id: int,
        axis_unit: np.ndarray,
        eta_F: float,
        beta: float,
        K_n_ref: float,
        K_s_ref: float,
        acoustic_ref: np.ndarray,
        kappa_Gamma: float,
        X_t: float,
        G_Ic: float,
        ell: float,
        c_alpha: float,
        pf: Any,
        params: dict[str, Any],
        active_flat: np.ndarray,
        shape: tuple[int, int, int],
        spacing: tuple[float, float, float],
        isolated_voxels: str,
        ti_type: Any,
        drive_envelope: str = "live",
        formulation: str = "cohesive_plane",
        a1_latch: str = "live",
        cohesive_phase_mass: str = "reduced",
        slab: Any = None,
    ) -> None:
        self.slab = slab
        self.mat_id = int(mat_id)
        self.name = fiber_channel_name(mat_id)

        def checked() -> np.ndarray:
            """Validate and store the arguments; returns the voxel mask of this process."""
            if str(formulation) not in ("cohesive_plane", "wu_nguyen_axial"):
                raise ValueError(f"fiber family {self.name}: unknown formulation {formulation!r}")
            self.formulation = str(formulation)
            self.is_axial_pf = self.formulation == "wu_nguyen_axial"
            a = np.asarray(axis_unit, dtype=np.float64).reshape(3)
            self.axis_unit = a
            self.eta_F = float(eta_F)
            self.beta = float(beta)
            self.K_n_ref = float(K_n_ref)
            self.K_s_ref = float(K_s_ref)
            self.acoustic_ref = np.asarray(acoustic_ref, dtype=np.float64)
            self.kappa_Gamma = float(kappa_Gamma)
            self.X_t = float(X_t)
            self.G_Ic = float(G_Ic)
            self.ell = float(ell)
            self.c_alpha = float(c_alpha)
            self.sigma_s_gate = float(self.SIGMA_S_GATE)
            if str(drive_envelope) not in ("live", "step"):
                raise ValueError(
                    f"fiber family {self.name}: drive_envelope must be 'live' or 'step', "
                    f"got {drive_envelope!r}"
                )
            # ``ti.static`` at first launch; ``step`` only fills the diagnostic carrier.
            self.drive_envelope = str(drive_envelope)
            self.drive_envelope_step = self.drive_envelope == "step"
            # Un-initiated branch of ``latched_cohesive_a1`` (``A1_LATCH_*``); ``ti.static``.
            self.a1_latch = str(a1_latch)
            self.a1_latch_mode = a1_latch_mode_code(a1_latch)
            self.phase_mass_reduced = str(cohesive_phase_mass) == "reduced"
            self.pf = pf
            self.params = dict(params)
            self.E_axial = float(self.params.get("E_axial", 0.0))
            self.shape = tuple(int(s) for s in shape)
            flat = np.asarray(active_flat, dtype=np.int64).reshape(-1)
            if flat.size == 0 and slab is None:
                raise ValueError(f"fiber family {self.name}: empty voxel union")
            if not np.array_equal(flat, np.unique(flat)):
                raise ValueError(
                    f"fiber family {self.name}: active voxels must be sorted and unique"
                )
            self.active_flat = flat
            self.n_dof = int(flat.shape[0])
            # Mode-I (B = 0) seed of the coefficients.
            if self.is_axial_pf:
                a1_0 = float(self.pf.Params.a1)
                gc_0 = 1.0
            else:
                a1_0 = float(cohesive_a1(self.K_n_ref, self.G_Ic, self.X_t))
                gc_0 = float(gc_scale_of(self.eta_F, self.ell, self.c_alpha, self.G_Ic, self.G_Ic))
            self.a1_seed = a1_0
            self.gc_scale_seed = gc_0
            self.spacing = tuple(float(v) for v in spacing)
            mask = np.zeros(int(np.prod(self.shape)), dtype=bool)
            mask[flat] = True
            return mask.reshape(self.shape)

        # The operator below is a collective on slabs, so whatever is refused on one rank has to be
        # refused on every rank before it. Of the arguments, those of the config have to agree.
        same = (self.mat_id, formulation, X_t, G_Ic, ell, c_alpha, drive_envelope, a1_latch)
        what = f"the arguments of fiber family {self.name}"
        mask = checked() if slab is None else slab.build(what, checked, same=same)
        # Compact FD gradient restricted to the union; dof order == active_flat.
        self.grad = build_compact_fd_neumann(
            mask,
            spacing=self.spacing,
            periodic=(True, True, True),
            q=self.gc_scale_seed * (2.0 * self.G_Ic * self.ell / self.c_alpha),
            isolated_voxels=str(isolated_voxels),
            dtype=ti_type,
            slab=slab,
        )
        self.coverage: dict[str, Any] = self.grad.coverage.as_dict()
        self.participants: list[Any] = []
        if slab is None:
            self._place_fields(ti_type)
        else:
            slab.build(
                f"the state of fiber family {self.name}", lambda: self._place_fields(ti_type)
            )

    def _place_fields(self, ti_type: Any) -> None:
        """Allocate and seed the fields of this process."""
        n = max(self.n_dof, 1)
        if not np.array_equal(
            self.grad.dof_to_flat.to_numpy()[: self.n_dof].astype(np.int64), self.active_flat
        ):
            raise RuntimeError(
                f"fiber family {self.name}: compact operator dof order differs from the union order"
            )
        scalars = {
            name: ti.field(ti_type)
            for name in (
                "damage",
                "damage_prev",
                "history",
                "history_prev",
                "H_step_env",
                "B_hist",
                "B_hist_new",
                "H_env",
                "H_env_new",
                "gc_scale",
                "a1",
                "a1_accepted",
                "drive_derivative",
                "phase_mass_anchor",
                "ell_ratio",
            )
        }
        self.ell_axes = None
        self._ell_enabled = False
        self._ell_structure = ti.Vector.field(3, ti_type)
        self._ell_norm_max = ti.field(ti_type)
        contact_state = ti.field(ti.i32)
        contact_state_accepted = ti.field(ti.i32)
        a1_locked = ti.field(ti.i32)
        a1_locked_accepted = ti.field(ti.i32)
        damage_full = ti.field(ti_type)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, n).place(
            *scalars.values(),
            contact_state,
            contact_state_accepted,
            a1_locked,
            a1_locked_accepted,
            self._ell_structure,
        )
        builder.place(self._ell_norm_max)
        builder.dense(ti.ijk, self.shape).place(damage_full)
        builder.finalize()
        for name, f in scalars.items():
            setattr(self, name, f)
        self.ell_ratio.fill(1.0)
        self.contact_state = contact_state
        self.contact_state_accepted = contact_state_accepted
        self.a1_locked = a1_locked
        self.a1_locked_accepted = a1_locked_accepted
        self.damage_full = damage_full
        # Axial state only on the axial route so the cohesive-plane transaction set is unchanged.
        self.axial_active = None
        self.axial_active_accepted = None
        if self.is_axial_pf:
            self.axial_active = ti.field(ti.i32)
            self.axial_active_accepted = ti.field(ti.i32)
            axial_builder = ti.FieldsBuilder()
            axial_builder.dense(ti.i, n).place(self.axial_active, self.axial_active_accepted)
            axial_builder.finalize()
        width = np.float32 if ti_type == ti.f32 else np.float64
        self.a1.from_numpy(np.full(n, self.a1_seed, dtype=width))
        self.a1_accepted.copy_from(self.a1)
        self.gc_scale.from_numpy(np.full(n, self.gc_scale_seed, dtype=width))
        a = self.axis_unit
        self._axis_const = ti.Vector([float(a[0]), float(a[1]), float(a[2])], ti_type)

    @property
    def n_voxels(self) -> int:
        return self.n_dof

    def dof_map_for(self, voxel_indices: np.ndarray, ti_type_i32=ti.i32) -> ti.Field:
        """``dof[k]`` of one participating domain's record order (its sorted flat list)."""
        flat = np.asarray(voxel_indices, dtype=np.int64).reshape(-1)
        pos = np.searchsorted(self.active_flat, flat)
        if np.any(pos >= self.n_dof) or not np.array_equal(self.active_flat[pos], flat):
            raise ValueError(f"fiber family {self.name}: a participant voxel is not in the union")
        dof = ti.field(ti_type_i32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, int(flat.shape[0])).place(dof)
        builder.finalize()
        dof.from_numpy(pos.astype(np.int32))
        return dof

    def dof_map_for_subset(
        self, voxel_indices: np.ndarray, active: np.ndarray, ti_type_i32=ti.i32
    ) -> ti.Field:
        """Record-order dofs with ``-1`` where this constituent has zero volume."""
        flat = np.asarray(voxel_indices, dtype=np.int64).reshape(-1)
        mask = np.asarray(active, dtype=bool).reshape(-1)
        if mask.shape != flat.shape:
            raise ValueError(
                f"fiber family {self.name}: subset mask shape {mask.shape} != {flat.shape}"
            )
        mapped = np.full(flat.shape, -1, dtype=np.int32)
        if np.any(mask):
            selected = flat[mask]
            pos = np.searchsorted(self.active_flat, selected)
            if np.any(pos >= self.n_dof) or not np.array_equal(self.active_flat[pos], selected):
                raise ValueError(
                    f"fiber family {self.name}: an active subset voxel is not in the union"
                )
            mapped[mask] = pos.astype(np.int32)
        dof = ti.field(ti_type_i32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, int(flat.shape[0])).place(dof)
        builder.finalize()
        dof.from_numpy(mapped)
        return dof

    @ti.func
    def degradation_at_dof(self, d):
        """``w_F = kappa_Gamma + (1 - kappa_Gamma) omega(phi_F[d]; a1[d])``."""
        return self.pf.degradation_local(
            self.damage[d], self.a1[d], self.kappa_Gamma, self.ell_ratio[d]
        )

    @ti.func
    def degradation_at_accepted_dof(self, d):
        """Fiber degradation evaluated with the accepted history coefficient."""
        return self.pf.degradation_local(
            self.damage[d], self.a1_accepted[d], self.kappa_Gamma, self.ell_ratio[d]
        )

    @ti.func
    def degradation_derivative_at_accepted_dof(self, d):
        """Derivative of the accepted-coefficient mechanical degradation."""
        local_a1 = self.a1_accepted[d] / ti.select(self.pf.Params.xi == 2.0, self.ell_ratio[d], 1.0)
        return (1.0 - self.kappa_Gamma) * self.pf.domega_a1(self.damage[d], local_a1)

    @ti.func
    def plane_update_at_dof(
        self,
        d,
        delta,
        contact,
        w_F,
        K_n,
        K_s,
        eta,
        drive_derivative,
        mode_code: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold,
    ):
        """Write the fiber-plane state at dof ``d`` once its jump ``delta`` is decided.

        Shared by the pure-yarn and pair-boxel History kernels. Drive
        ``H_F = eta_F psi_F^0``; ``gc_scale`` uses ``G_c,F == G_Ic,F``; channel 0's
        irreversibility policy is applied to ``history[d]``.
        """
        self.contact_state[d] = contact
        tn_F, ts_F, psi0_F = interface_traction_split_ti(
            delta, self._axis_const, K_n, K_s, w_F, contact
        )
        H_live_F = eta * psi0_F
        B_live_F = mode_mix_from_split(tn_F, ts_F)
        f_tF = mixed_mode_strength(B_live_F, self.X_t, self.sigma_s_gate)
        K_effF = effective_penalty_stiffness(B_live_F, K_n, K_s)
        H_thF = nucleation_drive(eta, K_effF, f_tF)
        B_newF, H_env_newF = update_mode_mix_history(
            self.B_hist[d], self.H_env[d], B_live_F, H_live_F, H_thF
        )
        self.B_hist_new[d] = B_newF
        self.H_env_new[d] = H_env_newF
        f_t2F = mixed_mode_strength(B_newF, self.X_t, self.sigma_s_gate)
        K_eff2F = effective_penalty_stiffness(B_newF, K_n, K_s)
        self.a1[d] = latched_cohesive_a1(
            self.a1_accepted[d],
            self.a1_locked_accepted[d],
            cohesive_a1(K_eff2F, self.G_Ic, f_t2F),
            ti.static(self.a1_latch_mode),
        )
        self.a1_locked[d] = self.a1_locked_accepted[d]
        if H_env_newF > 0.0:
            self.a1_locked[d] = 1
        self.gc_scale[d] = gc_scale_of(eta, self.ell, self.c_alpha, self.G_Ic, self.G_Ic)
        self.phase_mass_anchor[d] = self.damage[d]
        H_newF = H_live_F
        if ti.static(self.drive_envelope_step):
            self.H_step_env[d] = H_live_F
        H_refF = self.history[d]
        if ti.static(use_accepted_snapshot):
            H_refF = self.history_prev[d]
        if ti.static(mode_code == IRREVERSIBILITY_HISTORY):
            H_newF = ti.max(H_refF, H_newF)
            if H_live_F <= H_refF:
                drive_derivative = 0.0
        elif ti.static(mode_code == IRREVERSIBILITY_HYBRID_HISTORY):
            phi_refF = self.damage[d]
            if ti.static(use_accepted_snapshot):
                phi_refF = self.damage_prev[d]
            if phi_refF >= history_threshold:
                H_newF = ti.max(H_refF, H_newF)
                if H_live_F <= H_refF:
                    drive_derivative = 0.0
        self.drive_derivative[d] = drive_derivative
        self.history[d] = H_newF

    @ti.func
    def axial_update_at_dof(
        self,
        d,
        H_live,
        volume_fraction,
        active,
        mode_code: ti.template(),
        use_accepted_snapshot: ti.template(),
        history_threshold,
    ):
        """Update the penalty-free axial PF-CZM from ``H_live = <Q:eps>_+^2/(2 E_a)``.

        ``volume_fraction`` weights both the drive and (via ``gc_scale``) the
        crack density. The stored drive and ``H_th = X_t^2/(2 E_a)`` are UNDEGRADED;
        ``(1 - kappa_Gamma)`` is applied once in ``UniPF_Frac.phase_coeffs_local``.
        see lesson L311
        """
        self.axial_active[d] = active
        self.contact_state[d] = 0
        self.B_hist_new[d] = 0.0
        H_scaled = volume_fraction * H_live
        H_th = volume_fraction * self.X_t * self.X_t / (2.0 * self.E_axial)
        self.H_env_new[d] = 0.0
        self.a1_locked[d] = self.a1_locked_accepted[d]
        if H_scaled >= H_th:
            self.H_env_new[d] = H_scaled
            self.a1_locked[d] = 1
        self.a1[d] = self.a1_seed
        self.gc_scale[d] = volume_fraction
        self.drive_derivative[d] = 0.0
        self.phase_mass_anchor[d] = self.damage[d]
        if ti.static(self.drive_envelope_step):
            self.H_step_env[d] = H_scaled
        H_new = H_scaled
        H_ref = self.history[d]
        if ti.static(use_accepted_snapshot):
            H_ref = self.history_prev[d]
        if ti.static(mode_code == IRREVERSIBILITY_HISTORY):
            H_new = ti.max(H_ref, H_new)
        elif ti.static(mode_code == IRREVERSIBILITY_HYBRID_HISTORY):
            phi_ref = self.damage[d]
            if ti.static(use_accepted_snapshot):
                phi_ref = self.damage_prev[d]
            if phi_ref >= history_threshold:
                H_new = ti.max(H_ref, H_new)
        self.history[d] = H_new

    @ti.func
    def phase_ell_ratio_at(self, d):
        r = 1.0
        if ti.static(self._ell_enabled):
            r = self.ell_ratio[d]
        return r

    @ti.kernel
    def _ell_gradient_structure(self):
        self._ell_norm_max[None] = 0.0
        ny, nz = ti.static(self.shape[1]), ti.static(self.shape[2])
        for d in range(self.n_dof):
            f = self.grad.dof_to_flat[d]
            i, j, k = f // (ny * nz), (f // nz) % ny, f % nz
            diagonal = ti.Vector.zero(self.ell_ratio.dtype, 3)
            for a in ti.static(range(3)):
                g, count = 0.0, 0.0
                for step in ti.static((-1, 1)):
                    other = self.grad._neighbor_dof(i, j, k, a, step)
                    if other >= 0:
                        g += step * (self.damage[other] - self.damage[d])
                        count += 1.0
                g /= ti.max(count, 1.0) * ti.static(self.spacing[a])
                diagonal[a] = g * g
            self._ell_structure[d] = diagonal
            ti.atomic_max(self._ell_norm_max[None], diagonal.sum())

    @ti.kernel
    def _ell_close(self):
        ny, nz = ti.static(self.shape[1]), ti.static(self.shape[2])
        axes = ti.Vector([self.ell_axes[0], self.ell_axes[1], self.ell_axes[2]])
        cutoff = 1e-6 * self._ell_norm_max[None]
        for d in range(self.n_dof):
            f = self.grad.dof_to_flat[d]
            i, j, k = f // (ny * nz), (f // nz) % ny, f % nz
            diagonal = ti.Vector.zero(self.ell_ratio.dtype, 3)
            # Same radius-one, edge-replicated box filter as the host closure.
            for u, v, w in ti.ndrange((-1, 2), (-1, 2), (-1, 2)):
                ii = ti.min(ti.max(i + u, 0), self.shape[0] - 1)
                jj = ti.min(ti.max(j + v, 0), self.shape[1] - 1)
                kk = ti.min(ti.max(k + w, 0), self.shape[2] - 1)
                other = self.grad.voxel_to_dof[ii, jj, kk]
                if other >= 0:
                    diagonal += self._ell_structure[other] / 27.0
            self.ell_ratio[d] = ell_ratio_from_structure_ti(diagonal, axes, self.ell, cutoff)

    def refresh_ell_ratio(self):
        """Freeze this channel's own band-normal closure before building its operator."""
        if self.ell_axes is not None:
            if self.slab is not None:
                raise NotImplementedError("the direction of ell_F is not available on x slabs")
            self._ell_enabled = True
            self._ell_gradient_structure()
            self._ell_close()

    @property
    def transaction_fields(self) -> tuple[tuple[str, ti.Field], ...]:
        fields = (
            ("damage", self.damage),
            ("damage_prev", self.damage_prev),
            ("history", self.history),
            ("history_prev", self.history_prev),
            ("H_step_env", self.H_step_env),
            ("B_hist", self.B_hist),
            ("B_hist_new", self.B_hist_new),
            ("H_env", self.H_env),
            ("H_env_new", self.H_env_new),
            ("contact_state", self.contact_state),
            ("contact_state_accepted", self.contact_state_accepted),
            ("gc_scale", self.gc_scale),
            ("a1", self.a1),
            ("a1_accepted", self.a1_accepted),
            ("drive_derivative", self.drive_derivative),
            ("phase_mass_anchor", self.phase_mass_anchor),
            ("a1_locked", self.a1_locked),
            ("a1_locked_accepted", self.a1_locked_accepted),
        ) + ((("ell_ratio", self.ell_ratio),) if self.ell_axes is not None else ())
        if self.is_axial_pf:
            fields += (
                ("axial_active", self.axial_active),
                ("axial_active_accepted", self.axial_active_accepted),
            )
        return fields

    def commit_trial_history(self) -> None:
        """Promote the trial mode-mix pair to the committed one (load-step accept)."""
        self.B_hist.copy_from(self.B_hist_new)
        self.H_env.copy_from(self.H_env_new)
        self.contact_state_accepted.copy_from(self.contact_state)
        self.a1_accepted.copy_from(self.a1)
        self.a1_locked_accepted.copy_from(self.a1_locked)
        if self.is_axial_pf:
            self.axial_active_accepted.copy_from(self.axial_active)

    def snapshot_prev(self) -> None:
        """Pin ``phi_F,n`` / ``H_F,n`` at load-step start (the bounded solver's lower bound)."""
        self.damage_prev.copy_from(self.damage)
        self.history_prev.copy_from(self.history)
        self.H_step_env.fill(0.0)
