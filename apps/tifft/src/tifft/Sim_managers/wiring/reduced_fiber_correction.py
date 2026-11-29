"""Experimental fixed-strain fiber-family damage correction (Newton-Krylov with FD JVP).

Every residual call rebuilds opening, trial drive and constituent strain from the same
candidate checkpoint.
"""

import math

import taichi as ti

from tisolvers.linear import GMRESSolverFusedV2
from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov


@ti.data_oriented
class ReducedFiberCorrection:
    def __init__(
        self, bridge, pff, channel, *, max_evaluations=90, fd_epsilon=1e-5, rms_tolerance=None
    ):
        self.b, self.pff, self.channel = bridge, pff, channel
        self.record = channel.record
        self.tol = channel.subsolver._cfg.kkt_tol
        if self.tol is None or not math.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("Fiber correction requires a positive KKT tolerance")
        if (
            bridge.sim_data.default_fp != ti.f64
            or bridge.sim_data.GOps.formulation != "small_strain"
        ):
            raise ValueError("Fiber correction requires small-strain f64")
        if bridge.sim_manager.mechanical_mode != "linear" or pff._cfg.viscosity is not None:
            raise ValueError("Fiber correction requires elastic nonviscous mechanics")
        if bridge.irreversibility_mode != "bounds" or pff._cfg.phi_solver.type != "fista":
            raise ValueError("Fiber correction requires bounded FISTA with live trial drive")
        if getattr(self.record, "formulation", "cohesive_plane") != "cohesive_plane":
            raise ValueError("This qualification is only for the existing cohesive-plane law")
        from tifft.domains.material_domain_manager import PHYS_PLASTIC

        if any(d.phys_flags & PHYS_PLASTIC for d in bridge.domain_manager.domains):
            raise ValueError("Fiber correction does not qualify plastic history")
        if max_evaluations < 3 or not math.isfinite(fd_epsilon) or fd_epsilon <= 0:
            raise ValueError("Invalid fiber correction evaluation budget or FD step")
        self.max_evaluations, self.fd_epsilon = int(max_evaluations), float(fd_epsilon)
        if rms_tolerance is not None and (not math.isfinite(rms_tolerance) or rms_tolerance <= 0):
            raise ValueError("Fiber RMS tolerance must be positive and finite")
        self.rms_tolerance = rms_tolerance
        self.phi, self.lower = self.record.damage, self.record.damage_prev
        shape = tuple(self.phi.shape)
        self.x = ti.field(ti.f64, shape=shape)
        self.F = ti.field(ti.f64, shape=shape)
        self.scale = ti.field(ti.f64, shape=shape)
        self.reference = ti.field(ti.f64, shape=shape)
        self.ad = ti.field(ti.f64, shape=shape)
        self.stats = ti.field(ti.f64, shape=4)
        layout = NonlinLayout.scalar(ndim=1, dims=shape)
        linear = GMRESSolverFusedV2(layout, dtype=ti.f64, restart=15)
        self.solver = NewtonKrylov(
            layout,
            dtype=ti.f64,
            linear_solver=linear,
            method="gmres",
            finite_diff_epsilon=self.fd_epsilon,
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
        self.evaluations = 0

    @ti.kernel
    def pack(self):
        for i in self.phi:
            self.scale[i] = ti.max(1.0, self.record.a1_accepted[i])
            self.x[i] = self.scale[i] * self.phi[i]
            self.reference[i] = self.phi[i]

    @ti.kernel
    def install(self):
        for i in self.phi:
            self.phi[i] = ti.min(1.0, ti.max(self.lower[i], self.x[i] / self.scale[i]))

    @ti.kernel
    def residual(self, rhs: ti.template(), a0: ti.f64):
        for i in self.phi:
            raw = self.x[i] / self.scale[i]
            projected = ti.min(1.0, ti.max(self.lower[i], raw - (self.ad[i] - rhs[i]) / a0))
            self.F[i] = (raw - projected) / self.tol

    def evaluate(self):
        if self.evaluations >= self.max_evaluations:
            raise RuntimeError("reduced_fiber_evaluation_budget")
        self.evaluations += 1
        self.b.restore_candidate_checkpoint(keep_open=True)
        self.install()
        # Refreshes strain condensation, plane openings and trial history at fixed global strain.
        self.b.update_history_for_domain()
        apply = self.channel._operator_builder(None, None, self.phi)
        rhs = self.channel._rhs_builder(None, None, self.phi)
        apply(self.ad, self.phi)
        a0 = self.channel._residual_scale_provider(None, None, self.phi)
        self.residual(rhs, a0)

    @ti.kernel
    def measure(self):
        for i in self.phi:
            f, change = ti.abs(self.F[i]), ti.abs(self.phi[i] - self.reference[i])
            if (
                ti.math.isnan(f)
                or ti.math.isinf(f)
                or ti.math.isnan(change)
                or ti.math.isinf(change)
            ):
                ti.atomic_add(self.stats[3], 1.0)
            else:
                ti.atomic_max(self.stats[0], f)
                ti.atomic_add(self.stats[1], f * f)
                ti.atomic_max(self.stats[2], change)

    def progress(self):
        self.stats.fill(0)
        self.measure()
        values = [float(self.stats[i]) for i in range(4)]
        return {
            "participating_inf": values[0],
            "participating_l2": math.sqrt(values[1]),
            "damage_delta_inf": values[2],
            "finite": values[3] == 0 and all(math.isfinite(v) for v in values),
        }

    def merit(self):
        primary = self.pff.evaluate_kkt(**self.b.pff_state_provider(self.step))
        fibers = {c.name: c.evaluate_kkt(self.step) for c in self.b.fiber_channels}
        mechanical = self.b.mechanical_certificate()
        self.last_certificate = {"primary": primary, "fibers": fibers, "mechanical": mechanical}
        values = [primary["kkt_over_a0"], *(c["kkt_over_a0"] for c in fibers.values())]
        mech = mechanical["final_true_residual"]
        if (
            not all(math.isfinite(float(x)) for x in (*values, mech))
            or not self.b.channel_bounds_ok()
        ):
            return math.inf
        # Intermediate progress only. Production retains its max AND RMS gate.
        return max(max(values) / self.tol, mech / self.mechanical_scale)

    def attempt(self, step, dt=1.0, *, collect_history=False):
        if not self.b.in_load_step_transaction:
            raise RuntimeError("Fiber correction requires a physical-substep transaction")
        if self.b.in_candidate_checkpoint:
            raise RuntimeError("Fiber correction cannot nest inside another candidate")
        self.step, self.evaluations = step, 0
        self.b.allocate_candidate_checkpoint()
        self.b.begin_candidate_checkpoint()
        accepted = False
        try:
            self.mechanical_scale = float(self.b.mechanical_certificate()["residual_threshold"])
            if not math.isfinite(self.mechanical_scale) or self.mechanical_scale <= 0:
                return {"accepted": False, "reason": "invalid_mechanical_scale"}
            self.pack()
            self.evaluate()
            self.reference.copy_from(self.phi)
            start = self.progress()
            before = self.merit()
            before_certificate = self.last_certificate
            # Do not spend Newton or mechanics work on an already solved family.
            family_pass = start["participating_inf"] <= 1 and (
                self.rms_tolerance is None
                or start["participating_l2"] * self.tol / math.sqrt(self.phi.shape[0])
                <= self.rms_tolerance
            )
            if not start["finite"] or family_pass or not math.isfinite(before):
                return {
                    "accepted": False,
                    "reason": "family_already_solved_or_nonfinite",
                    "progress": start,
                }
            result = self.solver.solve(
                self.x, self.F, max_iters=3, tol=0.1, collect_history=collect_history
            )
            self.evaluate()
            end = self.progress()
            self.merit()
            local_certificate = self.last_certificate
            applied = end["finite"] and end["damage_delta_inf"] > 0
            progress = applied and end["participating_l2"] < start["participating_l2"]
            if not progress:
                return {
                    "accepted": False,
                    "reason": "no_fixed_strain_progress",
                    "newton": result,
                    "before_damage_progress": start,
                    "after_damage_progress": end,
                    "evaluations": self.evaluations,
                }
            mechanical = self.b.mech_reequilibrate(step, dt)
            self.b.update_history_for_domain()
            after = self.merit()
            accepted = math.isfinite(after) and after < before
            return {
                "accepted": accepted,
                "joint_candidate_accepted": accepted,
                "physical_step_accepted": False,
                "damage_correction_applied": applied,
                "fixed_strain_damage_progress": progress,
                "mechanics_only_fallback": False,
                "before_damage_progress": start,
                "after_damage_progress": end,
                "before": before,
                "after": after,
                "evaluations": self.evaluations,
                "newton": result,
                "jvp_calls": self.solver.jvp_calls,
                "scope": "fixed_strain_fiber_family",
                "channel": self.channel.name,
                "tangent": "finite_difference_complete_refreshed_map",
                "fd_epsilon": self.fd_epsilon,
                "before_certificates": before_certificate,
                "damage_candidate_certificates": local_certificate,
                "after_certificates": self.last_certificate,
                "mechanical_relaxation": mechanical,
            }
        except RuntimeError as exc:
            if str(exc) != "reduced_fiber_evaluation_budget":
                raise
            return {"accepted": False, "reason": str(exc), "evaluations": self.evaluations}
        finally:
            if accepted:
                self.b.discard_candidate_checkpoint()
            else:
                self.b.abandon_candidate_checkpoint()
