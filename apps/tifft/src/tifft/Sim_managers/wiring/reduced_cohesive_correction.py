"""Opt-in fixed-strain correction of cohesive primary damage with an analytic JVP.

Only selected composite / yarn-transverse damage moves; accepted anchors never advance, and
any unsupported coefficient or contact change rejects the attempt. Newton-Krylov comes from
tisolvers. see lesson L275
"""

import math

import taichi as ti

from ticonstit.CompositeCohesiveDerivative import (
    cohesive_drive_derivative_ti,
    cohesive_drive_opening_derivative_ti,
    cohesive_opening_derivative_ti,
    domega_coefficient_derivative_ti,
    refreshed_a1_derivative_ti,
    two_plane_opening_derivative_ti,
)
from tisolvers.linear import BiCGSTABSolver, GMRESSolverFusedV2
from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov
from tisolvers.utils.snode_trees import finalize_tree


@ti.data_oriented
class ReducedCohesiveCorrection:
    def __init__(
        self,
        bridge,
        pff,
        *,
        max_evaluations=30,
        krylov="gmres_fused_v2",
        yarn_material_ids=(),
        include_composites=True,
        support_enter=None,
        support_exit=None,
    ):
        self.b, self.sd, self.pff = bridge, bridge.sim_data, pff
        if bridge.cohesive_phase_mass == "reduced":
            raise ValueError(
                "ReducedCohesiveCorrection must not be layered over "
                "cohesive_phase_mass='reduced'; the primary channel already carries "
                "the eliminated-opening curvature."
            )
        self.tol = pff._cfg.kkt_tol
        if self.tol is None or not math.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("Reduced correction requires a positive KKT tolerance")
        if self.sd.default_fp != ti.f64 or self.sd.GOps.formulation != "small_strain":
            raise ValueError("Reduced correction currently requires small-strain f64")
        if bridge.sim_manager.mechanical_mode != "linear" or pff._cfg.viscosity is not None:
            raise ValueError("Reduced correction requires elastic nonviscous mechanics")
        if getattr(self.sd, "pf_ell_ratio", None) is not None:
            raise ValueError("Reduced correction requires scalar isotropic ell")
        if pff._cfg.phi_solver.type != "fista":
            raise ValueError("Reduced correction requires the bounded FISTA reference route")
        if bridge.irreversibility_mode != "bounds":
            raise ValueError(
                "Reduced correction requires bounds irreversibility and live trial drive"
            )
        from tifft.domains.material_domain_manager import PHYS_PLASTIC

        if any(d.phys_flags & PHYS_PLASTIC for d in bridge.domain_manager.domains):
            raise ValueError("Reduced correction does not linearize plastic constituent history")
        self.max_evaluations = int(max_evaluations)
        if self.max_evaluations < 2:
            raise ValueError("Reduced correction needs at least two evaluations")
        # Optional residual-driven support (fractions of the KKT tol): join at >= enter, leave below
        # exit (exit <= enter, else it chatters); the cohesive base is never dropped.
        # see lesson L278 (limiting DOFs outside the material-only support)
        if (support_enter is None) != (support_exit is None):
            raise ValueError("support_enter and support_exit must be given together")
        if support_enter is not None:
            support_enter, support_exit = float(support_enter), float(support_exit)
            if not (0.0 < support_exit <= support_enter):
                raise ValueError(
                    "Residual support needs 0 < support_exit <= support_enter "
                    f"(got enter={support_enter}, exit={support_exit})"
                )
        self.support_enter, self.support_exit = support_enter, support_exit
        self.support_size = None  # (total, admitted beyond the cohesive base)
        if support_enter is not None:
            from tifft.domains.material_domain_manager import PHYS_PFF

            # Every PF domain, so admitted non-cohesive voxels get their floored-tangent correction.
            self.pff_domains = [d for d in bridge.domain_manager.domains if d.phys_flags & PHYS_PFF]
        self.domains = [
            d
            for d in bridge.domain_manager.domains
            if include_composites and getattr(d, "composite_cohesive", None) is not None
        ]
        requested = set(yarn_material_ids)
        self.yarn_domains = [
            d
            for d in bridge.domain_manager.domains
            if d.mat_id in requested and d.yarn_cohesive is not None
        ]
        if {d.mat_id for d in self.yarn_domains} != requested:
            raise ValueError("Every selected yarn material must have a cohesive transverse plane")
        axial_selected = [
            int(d.mat_id)
            for d in self.yarn_domains
            if d.yarn_cohesive.has_fiber
            and getattr(d.yarn_cohesive.fiber, "formulation", "cohesive_plane") == "wu_nguyen_axial"
        ]
        if axial_selected:
            raise ValueError(
                "Reduced cohesive correction does not linearize the penalty-free axial "
                f"fiber branch for selected yarn materials {axial_selected}; use the direct "
                "mechanical/PF stagger route"
            )
        if not self.domains and not self.yarn_domains:
            raise ValueError("Reduced correction requires participating cohesive voxels")
        self.phi, self.lower = bridge.damage_full, bridge.damage_prev_full
        shape = tuple(self.phi.shape)
        self.x = ti.field(ti.f64, shape=shape)
        self.F = ti.field(ti.f64, shape=shape)
        self.anchor = ti.field(ti.f64, shape=shape)
        self.progress_reference = ti.field(ti.f64, shape=shape)
        self.scale = ti.field(ti.f64, shape=shape)
        self.mask = ti.field(ti.i32, shape=shape)
        self.input = ti.field(ti.f64, shape=shape)
        self.output = ti.field(ti.f64, shape=shape)
        self.mass_delta = ti.field(ti.f64, shape=shape)
        self.install_free = ti.field(ti.i32, shape=shape)
        self.natural_free = ti.field(ti.i32, shape=shape)
        self.violations = ti.field(ti.i32, shape=())
        self.progress_stats = ti.field(ti.f64, shape=5)
        self.scale.fill(1)
        self.mask.fill(0)
        for domain in self.domains:
            self.mark(domain.voxel_indices, domain.composite_cohesive.a1_accepted)
        for domain in self.yarn_domains:
            self.mark(domain.voxel_indices, domain.yarn_cohesive.a1_accepted)
        # Cohesive support; residual-driven selection may only add to it.
        self.base_mask = ti.field(ti.i32, shape=shape)
        self.base_mask.copy_from(self.mask)
        self.support_count = ti.field(ti.i32, shape=2)
        # Admissible for residual admission: guarded voxels or voxels without a cohesive record. An
        # unselected cohesive voxel has live, damage-dependent coefficients that neither the guard
        # nor the tangent covers. see lesson L281
        self.admissible = ti.field(ti.i32, shape=shape)
        if support_enter is not None:
            self.admissible.fill(0)
            selected = {id(d) for d in self.domains} | {id(d) for d in self.yarn_domains}
            for d in self.pff_domains:
                unguarded_cohesive = id(d) not in selected and (
                    getattr(d, "composite_cohesive", None) is not None
                    or getattr(d, "yarn_cohesive", None) is not None
                )
                if not unguarded_cohesive:
                    self.allow(d.voxel_indices)
        layout = NonlinLayout.scalar(ndim=len(shape), dims=shape)
        if krylov == "gmres_fused_v2":
            linear = GMRESSolverFusedV2(layout, dtype=ti.f64, restart=15)
        elif krylov == "bicgstab":
            linear = BiCGSTABSolver(layout, dtype=ti.f64)
        else:
            raise ValueError("Use gmres_fused_v2 or bicgstab for the reduced tangent")
        self.solver = NewtonKrylov(
            layout,
            dtype=ti.f64,
            linear_solver=linear,
            method="gmres",
            line_search=True,
            ls_interp="halving",
            max_ls_iters=8,
            armijo_c1_adapt=False,
            eta_choice="constant",
            eta_constant=0.05,
            krylov_maxiter=30,
            krylov_restart=15,
        )
        self.solver.finalize()
        linear.finalize()
        self.solver.set_residual(self.evaluate)
        self.solver.set_tangent_assembler(self.assemble)
        self.solver.set_jacobian_vector_product(self.jvp)
        self.evaluations = 0
        self.coefficient_snapshots = []
        self.coefficient_names = []
        self.coefficient_scopes = []
        self.coefficient_changes = []
        # Opening reference (candidate-entry a1) and guard baseline (re-taken after the first
        # refresh) are different states and must not share a buffer.
        # see lesson L292
        self.opening_snapshots = []
        self.yarn_opening_a1 = {}
        self.composite_opening_a1 = {}
        # Persistent device copies; scalar-only branch checks during attempts.
        for d in self.domains:
            coh = d.composite_cohesive
            dynamic_a1 = d.composite_cohesive.params["G_Ic"] == d.composite_cohesive.params["G_IIc"]
            names = (
                "a1",
                "gc_scale",
                "contact_state",
                "a1_locked",
                "B_hist_new",
                "a1_accepted",
                "a1_locked_accepted",
                "contact_state_accepted",
                "B_hist",
                "H_env",
                "acoustic_eff",
                "K_n",
                "K_s",
            )
            for name in names:
                # With the a1 chain differentiated, ``a1`` is a tracked input and ``a1_locked`` /
                # ``B_hist_new`` are outputs; exempting them without the chain reintroduces L275.
                if dynamic_a1 and name in ("a1_locked", "B_hist_new"):
                    continue
                field = getattr(coh, name)
                snap = bridge.unplaced_field_like(field)
                fb = ti.FieldsBuilder()
                fb.dense(ti.axes(*range(len(field.shape))), field.shape).place(snap)
                tree = finalize_tree(fb)
                self.coefficient_snapshots.append((field, snap, tree))
                if name == "a1":
                    # Candidate-entry a1 for the opening, in its own buffer.
                    self.composite_opening_a1[d.mat_id] = self._register_opening(bridge, field)
                self.coefficient_names.append(f"composite.{d.mat_id}.{name}")
                self.coefficient_scopes.append(
                    "dynamic_a1" if (dynamic_a1 and name == "a1") else None
                )
            field = d.composite_data.C_eff_p2
            snap = bridge.unplaced_field_like(field)
            fb = ti.FieldsBuilder()
            fb.dense(ti.axes(*range(len(field.shape))), field.shape).place(snap)
            tree = finalize_tree(fb)
            self.coefficient_snapshots.append((field, snap, tree))
            self.coefficient_names.append(f"composite.{d.mat_id}.C_eff_p2")
            self.coefficient_scopes.append(None)

        for domain in self.yarn_domains:
            coh = domain.yarn_cohesive
            # Equal toughness: differentiate live a1 too; mixed keeps the fixed-coefficient guard.
            dynamic_a1 = coh.has_fiber and coh.params["G_Ic"] == coh.params["G_IIc"]
            fields = [
                (
                    name,
                    getattr(coh, name),
                    (domain.voxel_indices, None)
                    if name in ("a1", "contact_state", "a1_locked")
                    else None,
                )
                for name in (
                    "a1",
                    "gc_scale",
                    "contact_state",
                    "a1_locked",
                    "a1_accepted",
                    "a1_locked_accepted",
                    "contact_state_accepted",
                    "B_hist",
                    "H_env",
                )
            ]
            if coh.has_fiber:
                # Opening uses accepted (not live) fiber a1; contact only at selected voxels.
                fields.extend(
                    (
                        f"fiber.{name}",
                        getattr(coh.fiber.state, name),
                        (domain.voxel_indices, coh.fiber.dof) if name == "contact_state" else None,
                    )
                    for name in (
                        "damage",
                        "damage_prev",
                        "a1_accepted",
                        "contact_state",
                        "a1_locked_accepted",
                        "B_hist",
                        "H_env",
                    )
                )
            for name, field, scope in fields:
                if dynamic_a1 and name == "a1_locked":
                    continue  # trial latch is an output; accepted latch stays guarded
                if dynamic_a1 and name == "a1":
                    scope = "dynamic_a1"
                snap = bridge.unplaced_field_like(field)
                fb = ti.FieldsBuilder()
                fb.dense(ti.axes(*range(len(field.shape))), field.shape).place(snap)
                tree = finalize_tree(fb)
                self.coefficient_snapshots.append((field, snap, tree))
                if name == "a1":
                    self.yarn_opening_a1[domain.mat_id] = self._register_opening(bridge, field)
                self.coefficient_names.append(f"yarn.{domain.mat_id}.{name}")
                self.coefficient_scopes.append(scope)
        self.coefficient_counts = ti.field(ti.i32, shape=len(self.coefficient_snapshots))

    def take_candidate_snapshots(self):
        """Take both candidate-entry copies (opening reference and guard baseline).

        Only here is the opening reference taken; :meth:`rebaseline_guard` moves the guard only.
        see lesson L292
        """
        for live, saved, _ in self.opening_snapshots:
            saved.copy_from(live)
        for live, saved, _ in self.coefficient_snapshots:
            saved.copy_from(live)

    def rebaseline_guard(self):
        """Re-take the guard baseline after the first refresh; NEVER the opening one."""
        for live, saved, _ in self.coefficient_snapshots:
            saved.copy_from(live)

    def _register_opening(self, bridge, field):
        """A dedicated candidate-entry copy of `field`, never re-taken mid-attempt."""
        snap = bridge.unplaced_field_like(field)
        fb = ti.FieldsBuilder()
        fb.dense(ti.axes(*range(len(field.shape))), field.shape).place(snap)
        tree = finalize_tree(fb)
        self.opening_snapshots.append((field, snap, tree))
        return snap

    @ti.kernel
    def allow(self, indices: ti.template()):
        """Mark a domain's voxels as eligible for residual-driven admission."""
        for k in range(indices.shape[0]):
            I = self.sd._unflatten(indices[k])
            if self.sd.domain_manager.pff_dof_map.voxel_to_dof[I] >= 0:
                self.admissible[I] = 1

    @ti.kernel
    def mark(self, indices: ti.template(), a1: ti.template()):
        for k in range(indices.shape[0]):
            I = self.sd._unflatten(indices[k])
            if self.sd.domain_manager.pff_dof_map.voxel_to_dof[I] >= 0:
                self.mask[I] = 1
                self.scale[I] = ti.max(1.0, a1[k])

    @ti.kernel
    def pack(self):
        for I in ti.grouped(self.phi):
            self.anchor[I] = self.phi[I]
            self.x[I] = self.scale[I] * self.phi[I]

    @ti.kernel
    def install(self):
        for I in ti.grouped(self.phi):
            self.phi[I] = self.anchor[I]
            if self.mask[I]:
                self.phi[I] = ti.min(1.0, ti.max(self.lower[I], self.x[I] / self.scale[I]))

    @ti.kernel
    def compare(self, live: ti.template(), saved: ti.template(), slot: ti.i32):
        for I in ti.grouped(live):
            bad = False
            if ti.static(hasattr(live, "n")):
                bad = (live[I] != saved[I]).any()
                if ti.static(live.dtype in (ti.f32, ti.f64)):
                    bad = bad or ti.math.isnan(live[I]).any() or ti.math.isinf(live[I]).any()
                    bad = bad or ti.math.isnan(saved[I]).any() or ti.math.isinf(saved[I]).any()
            else:
                bad = live[I] != saved[I]
                if ti.static(live.dtype in (ti.f32, ti.f64)):
                    bad = bad or ti.math.isnan(live[I]) or ti.math.isinf(live[I])
                    bad = bad or ti.math.isnan(saved[I]) or ti.math.isinf(saved[I])
            if bad:
                ti.atomic_add(self.coefficient_counts[slot], 1)

    @ti.kernel
    def compare_selected(
        self,
        live: ti.template(),
        saved: ti.template(),
        slot: ti.i32,
        indices: ti.template(),
        dofs: ti.template(),
    ):
        for k in range(indices.shape[0]):
            I = self.sd._unflatten(indices[k])
            j = k
            if ti.static(hasattr(dofs, "shape")):
                j = dofs[k]
            bad = live[j] != saved[j]
            if ti.static(live.dtype in (ti.f32, ti.f64)):
                bad = bad or ti.math.isnan(live[j]) or ti.math.isinf(live[j])
                bad = bad or ti.math.isnan(saved[j]) or ti.math.isinf(saved[j])
            if self.mask[I] and bad:
                ti.atomic_add(self.coefficient_counts[slot], 1)

    @ti.kernel
    def check_dynamic_a1(self, live: ti.template(), saved: ti.template(), slot: ti.i32):
        for k in live:
            bad = ti.math.isnan(live[k]) or ti.math.isinf(live[k]) or live[k] <= 0
            bad = bad or ti.math.isnan(saved[k]) or ti.math.isinf(saved[k]) or saved[k] <= 0
            if bad:
                ti.atomic_add(self.coefficient_counts[slot], 1)

    def measure_coefficients(self):
        """Count coefficient entries that moved since the last snapshot (records, never raises)."""
        self.coefficient_counts.fill(0)
        for slot, (live, saved, _) in enumerate(self.coefficient_snapshots):
            scope = self.coefficient_scopes[slot]
            if scope == "dynamic_a1":
                self.check_dynamic_a1(live, saved, slot)
            elif scope is None:
                self.compare(live, saved, slot)
            else:
                self.compare_selected(live, saved, slot, *scope)
        counts = self.coefficient_counts.to_numpy()
        self.coefficient_changes = [
            {"field": name, "changed_entries": int(count)}
            for name, count in zip(self.coefficient_names, counts, strict=True)
            if count
        ]
        return self.coefficient_changes

    def check_coefficients(self):
        if self.measure_coefficients():
            raise RuntimeError("reduced_cohesive_branch_or_coefficient_change")

    @ti.kernel
    def select_support(
        self, ad: ti.template(), rhs: ti.template(), a0: ti.f64, enter: ti.f64, leave: ti.f64
    ):
        """Rebuild the free set from the natural-map residual with enter/leave hysteresis.

        ``N = phi - proj_[lower, 1](phi - (A phi - b) / a0)``, the certificate's quantity; the
        cohesive base is unconditional.
        """
        self.support_count[0] = 0
        self.support_count[1] = 0
        for I in ti.grouped(self.phi):
            keep = 0
            if self.sd.domain_manager.pff_dof_map.voxel_to_dof[I] >= 0:
                d = self.phi[I]
                y = d - (ad[I] - rhs[I]) / a0
                n = ti.abs(d - ti.min(1.0, ti.max(self.lower[I], y)))
                admits = self.admissible[I] == 1
                joins = self.base_mask[I] == 1 or (admits and n >= enter)
                stays = admits and self.mask[I] == 1 and n >= leave
                if joins or stays:
                    keep = 1
            self.mask[I] = keep
            if keep == 1:
                ti.atomic_add(self.support_count[0], 1)
                if self.base_mask[I] == 0:
                    ti.atomic_add(self.support_count[1], 1)

    @ti.kernel
    def residual(self, ad: ti.template(), rhs: ti.template(), a0: ti.f64):
        for I in ti.grouped(self.phi):
            raw = self.x[I] / self.scale[I]
            self.F[I] = self.x[I] - self.scale[I] * self.anchor[I]
            if self.mask[I]:
                y = raw - (ad[I] - rhs[I]) / a0
                self.F[I] = (raw - ti.min(1.0, ti.max(self.lower[I], y))) / self.tol
                self.install_free[I] = ti.cast(raw >= self.lower[I] and raw <= 1.0, ti.i32)
                self.natural_free[I] = ti.cast(y > self.lower[I] and y < 1.0, ti.i32)

    def evaluate(self, *, guard=True):
        if self.evaluations >= self.max_evaluations:
            raise RuntimeError("reduced_cohesive_evaluation_budget")
        self.evaluations += 1
        self.b.restore_candidate_checkpoint(keep_open=True)
        self.install()
        self.b.gather_damage_from_full()
        self.b.update_history_for_domain()
        if guard:
            self.check_coefficients()
        if float(getattr(self.sd, "_pf_mass_scale", 1.0)) != 1.0:
            raise RuntimeError("reduced_cohesive_nonunit_mass_scale")
        state = self.b.pff_state_provider(self.step)
        self.pff._ensure_workspace(self.phi)
        self.apply = self.pff._operator_builder(state["stress"], state["strain"], self.phi)
        rhs = self.pff._rhs_builder(state["stress"], state["strain"], self.phi)
        ad = self.pff._apply_operator(self.apply, self.phi, True)
        self.a0 = self.pff._residual_scale(state["stress"], state["strain"], self.phi)
        if not math.isfinite(self.a0) or self.a0 <= 0:
            raise RuntimeError("reduced_cohesive_invalid_certificate_scale")
        if self.evaluations == 1:
            self.fixed_a0 = self.a0
        elif self.a0 != self.fixed_a0:
            raise RuntimeError("reduced_cohesive_certificate_scale_changed")
        # getattr: test fixtures build partial instances that bypass __init__.
        if self.evaluations == 1 and getattr(self, "support_enter", None) is not None:
            # Chosen once from the entry residual and frozen: Krylov needs a fixed set of unknowns.
            # ``pack`` already set anchor and x on the whole grid, so new voxels are well posed.
            self.select_support(
                ad, rhs, self.a0, self.support_enter * self.tol, self.support_exit * self.tol
            )
            counts = self.support_count.to_numpy()
            self.support_size = (int(counts[0]), int(counts[1]))
        self.residual(ad, rhs, self.a0)

    @ti.kernel
    def local_tangent(
        self,
        indices: ti.template(),
        stiffness: ti.template(),
        normals: ti.template(),
        acoustic: ti.template(),
        eta: ti.template(),
        kn: ti.template(),
        ks: ti.template(),
        a1: ti.template(),
        gc: ti.template(),
        contact: ti.template(),
        pf: ti.template(),
        strain: ti.template(),
        opening_a1: ti.template(),
        b_hist: ti.template(),
        h_env: ti.template(),
        a1_accepted: ti.template(),
        a1_locked_accepted: ti.template(),
        # Scalars, not the record: Taichi hashes template args and the composite record's hash walks
        # an unhashable dict. see lesson L286
        chain: ti.template(),
        # ``latched_cohesive_a1`` mode as int (0 live, 1 monotone), matching the History kernel.
        a1_latch_mode: ti.template(),
        sigma_n: ti.f64,
        sigma_s: ti.f64,
        gc_ic: ti.f64,
        kappa: ti.f64,
    ):
        for k in range(indices.shape[0]):
            I = self.sd._unflatten(indices[k])
            d = self.phi[I]
            h = self.sd._read_history_at(I)
            # Opening differentiated at the candidate-entry a1 (the chain term covers a1's motion).
            w = pf.degradation_local(d, opening_a1[k], kappa)
            wp = (1.0 - kappa) * pf.domega_a1(d, opening_a1[k])
            # Linearise about the strain the refresh used (strain_nr when staggered).
            # see lesson L284
            sig = self.sd._contract_composite_C_eff_p2(stiffness, k, strain[I])
            delta, delta_prime = cohesive_opening_derivative_ti(
                normals[k],
                acoustic[k],
                eta[k],
                kn[k],
                ks[k],
                w,
                wp,
                contact[k],
                sig @ normals[k],
            )
            hp = cohesive_drive_opening_derivative_ti(
                delta, delta_prime, normals[k], eta[k], kn[k], ks[k]
            )
            # a1 chain (a1 = 4 K_eff(B) G_c / f_t^2): d(omega')/da1 da1/dd H, equal toughness only.
            # see lesson L285
            ap = 0.0
            if ti.static(chain):
                ap = refreshed_a1_derivative_ti(
                    delta,
                    delta_prime,
                    normals[k],
                    kn[k],
                    ks[k],
                    w,
                    wp,
                    contact[k],
                    eta[k],
                    sigma_n,
                    sigma_s,
                    gc_ic,
                    b_hist[k],
                    h_env[k],
                    a1_accepted[k],
                    a1_locked_accepted[k],
                    a1_latch_mode,
                )
            raw, _, _, _ = pf.phase_tangent_coeffs_local_raw(d, h, gc[k], a1[k], kappa)
            floored, _, _, _ = pf.phase_tangent_coeffs_local(d, h, gc[k], a1[k], kappa)
            # Chain terms differentiate s0 = (1 - kappa) omega'(d; a1(d)) H: they carry (1 - kappa).
            # see lesson L311
            self.mass_delta[I] = (
                raw
                - floored
                + (1.0 - kappa)
                * (
                    pf.domega_a1(d, a1[k]) * hp
                    + h
                    * ap
                    * domega_coefficient_derivative_ti(
                        d, a1[k], pf.Params.m, pf.Params.a2, pf.Params.a3
                    )
                )
            )

    @ti.kernel
    def yarn_tangent(
        self,
        indices: ti.template(),
        coh: ti.template(),
        opening_a1: ti.template(),
        elastic: ti.template(),
        pf: ti.template(),
        strain: ti.template(),
        kappa: ti.f64,
    ):
        for k in range(indices.shape[0]):
            I = self.sd._unflatten(indices[k])
            d, h = self.phi[I], self.sd._read_history_at(I)
            w = pf.degradation_local(d, opening_a1[k], kappa)
            dw = (1.0 - kappa) * pf.domega_a1(d, opening_a1[k])
            n, eta, att, kn, ks = coh.plane_at(I, elastic.apply_C)
            stress = elastic.apply_C(strain[I])
            hp, ap = 0.0, 0.0
            if ti.static(coh.has_fiber):
                fib = coh.fiber
                nf, etaf, aff, atf, knf, ksf = fib.plane_at(I, n, elastic.apply_C)
                delta, derivative = two_plane_opening_derivative_ti(
                    n,
                    nf,
                    att,
                    aff,
                    atf,
                    eta,
                    etaf,
                    kn,
                    ks,
                    w,
                    dw,
                    coh.contact_state[k],
                    knf,
                    ksf,
                    fib.degradation_at_accepted(k),
                    fib.state.contact_state[fib.dof[k]],
                    stress @ n,
                    stress @ nf,
                )
                hp = cohesive_drive_opening_derivative_ti(delta, derivative, n, eta, kn, ks)
                if ti.static(coh.params["G_Ic"] == coh.params["G_IIc"]):
                    ap = refreshed_a1_derivative_ti(
                        delta,
                        derivative,
                        n,
                        kn,
                        ks,
                        w,
                        dw,
                        coh.contact_state[k],
                        eta,
                        coh.params["sigma_n"],
                        coh.params["sigma_s"],
                        coh.params["G_Ic"],
                        coh.B_hist[k],
                        coh.H_env[k],
                        coh.a1_accepted[k],
                        coh.a1_locked_accepted[k],
                        ti.static(coh.a1_latch_mode),
                    )
            else:
                hp = cohesive_drive_derivative_ti(
                    n,
                    att,
                    eta,
                    kn,
                    ks,
                    w,
                    dw,
                    coh.contact_state[k],
                    stress @ n,
                )
            raw, _, _, _ = pf.phase_tangent_coeffs_local_raw(
                d, h, coh.gc_scale[k], coh.a1[k], kappa
            )
            floored, _, _, _ = pf.phase_tangent_coeffs_local(
                d, h, coh.gc_scale[k], coh.a1[k], kappa
            )
            # (1 - kappa) on the chain terms as in ``local_tangent``.
            # see lesson L311
            self.mass_delta[I] = (
                raw
                - floored
                + (1.0 - kappa)
                * (
                    pf.domega_a1(d, coh.a1[k]) * hp
                    + h
                    * ap
                    * (
                        domega_coefficient_derivative_ti(
                            d, coh.a1[k], pf.Params.m, pf.Params.a2, pf.Params.a3
                        )
                    )
                )
            )

    @ti.kernel
    def admitted_tangent(
        self, indices: ti.template(), pf: ti.template(), a1: ti.f64, kappa: ti.f64
    ):
        """``raw - floored`` tangent correction for residual-admitted (non-cohesive) voxels.

        No a1 chain term (a1 is a material constant off the cohesive support), ``gc_scale = 1``
        and bulk ``kappa``.
        """
        for k in range(indices.shape[0]):
            I = self.sd._unflatten(indices[k])
            if self.mask[I] and self.base_mask[I] == 0:
                d = self.phi[I]
                h = self.sd._read_history_at(I)
                raw, _, _, _ = pf.phase_tangent_coeffs_local_raw(d, h, 1.0, a1, kappa)
                floored, _, _, _ = pf.phase_tangent_coeffs_local(d, h, 1.0, a1, kappa)
                self.mass_delta[I] = raw - floored

    def assemble(self):
        self.mass_delta.fill(0)
        for d in self.domains:
            coh = d.composite_cohesive
            self.local_tangent(
                d.voxel_indices,
                d.composite_data.C_eff_p2,
                coh.normal_unit,
                coh.acoustic_eff,
                coh.eta_Gamma,
                coh.K_n,
                coh.K_s,
                coh.a1,
                coh.gc_scale,
                coh.contact_state,
                d.composite_pf.PF_Spall,
                self.sd.strain_nr if self.sd.staggered else self.sd.strain,
                self.composite_opening_a1[d.mat_id],
                coh.B_hist,
                coh.H_env,
                coh.a1_accepted,
                coh.a1_locked_accepted,
                coh.params["G_Ic"] == coh.params["G_IIc"],
                coh.a1_latch_mode,
                coh.params["sigma_n"],
                coh.params["sigma_s"],
                coh.params["G_Ic"],
                coh.params["kappa_Gamma"],
            )

        for d in self.yarn_domains:
            cm = self.b.materials[d.mat_id]
            self.yarn_tangent(
                d.voxel_indices,
                d.yarn_cohesive,
                self.yarn_opening_a1[d.mat_id],
                cm.StressModel.elastic,
                cm.PF_Spall,
                self.sd.strain_nr if self.sd.staggered else self.sd.strain,
                d.yarn_cohesive.params["kappa_Gamma"],
            )

        if self.support_enter is not None:
            cohesive = {id(d) for d in self.domains} | {id(d) for d in self.yarn_domains}
            for d in self.pff_domains:
                if id(d) in cohesive:
                    continue  # already carries its full cohesive tangent above
                carrier = self.b.materials[d.mat_id].PF_Spall
                self.admitted_tangent(
                    d.voxel_indices,
                    carrier,
                    float(carrier.Params.a1),
                    float(carrier.Params.kappa),
                )

    @ti.kernel
    def direction(self, v: ti.template()):
        for I in ti.grouped(self.phi):
            self.input[I] = 0.0
            if self.mask[I] and self.install_free[I]:
                self.input[I] = v[I] / self.scale[I]

    @ti.kernel
    def finish_jvp(self, out: ti.template(), v: ti.template(), a0: ti.f64):
        for I in ti.grouped(self.phi):
            out[I] = v[I]
            if self.mask[I]:
                out[I] = v[I] / (self.scale[I] * self.tol)
                if self.natural_free[I]:
                    out[I] = (self.output[I] + self.mass_delta[I] * self.input[I]) / (a0 * self.tol)

    def jvp(self, out, v):
        self.direction(v)
        self.apply(self.output, self.input)
        self.finish_jvp(out, v, self.a0)

    def merit(self):
        values = [self.pff.evaluate_kkt(**self.b.pff_state_provider(self.step))["kkt_over_a0"]]
        values.extend(c.evaluate_kkt(self.step)["kkt_over_a0"] for c in self.b.fiber_channels)
        mechanical = self.b.mechanical_certificate()["final_true_residual"]
        self.last_certificate = {
            "primary_kkt": float(values[0]),
            "fiber_kkt_max": float(max(values[1:], default=0.0)),
            "mechanical_residual": float(mechanical),
            "mechanical_scale": self.mechanical_scale,
        }
        if (
            not all(math.isfinite(float(x)) for x in (*values, mechanical))
            or not self.b.channel_bounds_ok()
        ):
            return math.inf
        return max(max(values) / self.tol, mechanical / self.mechanical_scale)

    @ti.kernel
    def measure_progress(self):
        for I in ti.grouped(self.phi):
            if self.mask[I]:
                dchange = ti.abs(self.phi[I] - self.progress_reference[I])
                residual = ti.abs(self.F[I])
                if dchange != dchange or residual != residual or residual == float("inf"):
                    ti.atomic_add(self.progress_stats[4], 1.0)
                else:
                    ti.atomic_max(self.progress_stats[0], dchange)
                    ti.atomic_max(self.progress_stats[2], residual)
                    ti.atomic_add(self.progress_stats[3], residual * residual)

    @ti.kernel
    def measure_degradation(
        self, indices: ti.template(), a1: ti.template(), pf: ti.template(), kappa: ti.f64
    ):
        for k in range(indices.shape[0]):
            I = self.sd._unflatten(indices[k])
            if self.mask[I]:
                change = ti.abs(
                    pf.degradation_local(self.phi[I], a1[k], kappa)
                    - pf.degradation_local(self.progress_reference[I], a1[k], kappa)
                )
                if change != change or change == float("inf"):
                    ti.atomic_add(self.progress_stats[4], 1.0)
                else:
                    ti.atomic_max(self.progress_stats[1], change)

    def progress(self):
        self.progress_stats.fill(0)
        self.measure_progress()
        for domain in self.domains:
            coh = domain.composite_cohesive
            self.measure_degradation(
                domain.voxel_indices,
                coh.a1,
                domain.composite_pf.PF_Spall,
                coh.params["kappa_Gamma"],
            )
        for domain in getattr(self, "yarn_domains", ()):
            coh = domain.yarn_cohesive
            self.measure_degradation(
                domain.voxel_indices,
                coh.a1,
                self.b.materials[domain.mat_id].PF_Spall,
                coh.params["kappa_Gamma"],
            )
        values = [float(self.progress_stats[i]) for i in range(5)]
        return {
            "damage_delta_inf": values[0],
            "degradation_delta_inf": values[1],
            "participating_inf": values[2],
            "participating_l2": math.sqrt(values[3]),
            "finite": values[4] == 0 and all(math.isfinite(v) for v in values),
        }

    def attempt(self, step, dt=1.0, *, mechanics_only=False, collect_history=False):
        if not self.b.in_load_step_transaction:
            raise RuntimeError("Reduced correction requires a physical-substep transaction")
        if self.b.in_candidate_checkpoint:
            raise RuntimeError("Reduced correction cannot nest inside another candidate")
        self.step, self.evaluations = step, 0
        self.coefficient_changes = []
        self.stale_coefficient_changes = []
        self.b.allocate_candidate_checkpoint()
        self.b.begin_candidate_checkpoint()
        accepted = False
        try:
            self.mechanical_scale = float(self.b.mechanical_certificate()["residual_threshold"])
            if not math.isfinite(self.mechanical_scale) or self.mechanical_scale <= 0:
                return {"accepted": False, "reason": "invalid_mechanical_scale"}
            for d in self.domains:
                self.mark(d.voxel_indices, d.composite_cohesive.a1_accepted)
            for d in self.yarn_domains:
                self.mark(d.voxel_indices, d.yarn_cohesive.a1_accepted)
            self.pack()
            # Guard baseline taken after one refresh: production refreshes inside mechanics, before
            # FISTA, so a pre-refresh baseline rejects every attempt; that drift is only reported.
            # see lesson L282
            # The opening reference (candidate-entry a1) is taken once, here, never re-taken.
            self.take_candidate_snapshots()
            self.evaluate(guard=False)
            self.stale_coefficient_changes = list(self.measure_coefficients())
            self.rebaseline_guard()
            self.coefficient_changes = []
            # Coordinate round-trip rounding is not a Newton damage update.
            self.progress_reference.copy_from(self.phi)
            before_progress = self.progress()
            before = self.merit()
            before_certificate = dict(self.last_certificate)
            if not math.isfinite(before) or before <= 1:
                return {"accepted": False, "reason": "ineligible_or_already_certified"}
            result = {"status": "skipped", "iters": 0, "total_krylov_iters": 0}
            if not mechanics_only:
                result = self.solver.solve(
                    self.x, self.F, max_iters=3, tol=0.1, collect_history=collect_history
                )
            self.evaluate()
            damage_progress = self.progress()
            self.merit()
            damage_certificate = dict(self.last_certificate)
            # Re-equilibrate mechanics at the proposed damage before the joint test (reversible).
            mechanical = self.b.mech_reequilibrate(step, dt)
            self.b.update_history_for_domain()
            self.check_coefficients()
            after = self.merit()
            accepted = math.isfinite(after) and after < before
            applied = damage_progress["finite"] and damage_progress["damage_delta_inf"] > 0
            return {
                "accepted": accepted,
                "joint_candidate_accepted": accepted,
                "physical_step_accepted": False,
                "damage_correction_applied": applied,
                "fixed_strain_damage_progress": (
                    applied
                    and damage_progress["finite"]
                    and before_progress["finite"]
                    and damage_progress["participating_l2"] < before_progress["participating_l2"]
                ),
                "mechanics_only_fallback": accepted and not applied,
                "before_damage_progress": before_progress,
                "after_damage_progress": damage_progress,
                "before": before,
                "after": after,
                "support_size": self.support_size,
                # Staleness carried in from the stagger, not drift caused by this correction.
                "stale_coefficient_changes": self.stale_coefficient_changes,
                "evaluations": self.evaluations,
                "newton": result,
                "jvp_calls": 0 if mechanics_only else self.solver.jvp_calls,
                "scope": "fixed_strain_cohesive_primary",
                "opening_feedback": True,
                "before_certificates": before_certificate,
                "damage_candidate_certificates": damage_certificate,
                "after_certificates": dict(self.last_certificate),
                "mechanical_relaxation": mechanical,
            }
        except (FloatingPointError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and not str(exc).startswith("reduced_cohesive_"):
                raise
            return {
                "accepted": False,
                "reason": str(exc),
                "evaluations": self.evaluations,
                "coefficient_changes": self.coefficient_changes,
            }
        finally:
            if accepted:
                self.b.discard_candidate_checkpoint()
            else:
                self.b.abandon_candidate_checkpoint()
