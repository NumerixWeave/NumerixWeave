"""Coupled Newton passes of the bulk route: reduced Schur or monolithic block.

For ``[A B; C D][dx; dd] = -[R_m; R_d]`` (mechanics ``x``, bulk damage ``d``) one pass
linearizes the current equilibrated state and takes one globalized Newton step:

* ``schur``: tisolvers ``ReducedSchurNewton`` solves ``S dd = -R_d + C A^-1 R_m`` with
  ``S = D - C A^-1 B`` by GMRES (``A^-1`` by the mechanical sensitivity's own solve), then
  recovers ``dx``;
* ``monolithic``: tisolvers ``MonolithicBlockNewton`` runs GMRES on the packed pair.

``A`` is the mechanical tangent at the base (``SimDataBridge.mechanical_sensitivity``), ``B``
and ``C`` come from :class:`~tifft.domains.composite_bulk_pf_schur.BulkSchurCoupling`, and
``D`` is the unfloored fixed-mechanics damage Jacobian of the device closure. Rows of voxels
held at an active bound are masked (the PDAS free set). Every trial ``d + alpha dd`` (clipped
to the pass's bounds, with ``x + alpha dx`` only as the mechanical predictor) is evaluated from
the same base checkpoint and accepted when its gate measure drops below the base's; a pass
whose every trial is refused restores the base and fails the step. No preconditioner is
wired: both Krylov solves run unpreconditioned.
"""

import math

import numpy as np

from tifft.domains.composite_bulk_pf_schur import BulkSchurCoupling, FiberModalSchurBlocks
from tisolvers.linear.fgmres import FGMRESSolver
from tisolvers.linear.gmres import GMRESSolver
from tisolvers.nonlinear.monolithic_block import DamageBlock, MonolithicBlockNewton
from tisolvers.nonlinear.reduced_schur import ReducedSchurNewton, ReducedSchurOps, TrialOutcome
from tisolvers.utils.layout import Layout

__all__ = ["CoupledBulkNewton", "free_mask"]

#: Slack for "sits at a bound" in the free set and the trial-bounds check.
BOUND_TOL = 1.0e-12


def free_mask(d, residual, lower, upper) -> np.ndarray:
    """PDAS free set as a 0/1 lattice.

    A voxel is held at its lower bound when it sits there and the raw residual would push it
    lower (``S dd = -R_d`` with a positive diagonal moves ``d`` against the residual's sign),
    and at its upper bound when it sits there and the residual would push it higher.
    """
    d = np.asarray(d, dtype=np.float64)
    residual = np.asarray(residual, dtype=np.float64)
    at_lower = d <= np.asarray(lower, dtype=np.float64) + BOUND_TOL
    at_upper = d >= np.asarray(upper, dtype=np.float64) - BOUND_TOL
    active = (at_lower & (residual > 0.0)) | (at_upper & (residual < 0.0))
    return np.ascontiguousarray((~active).astype(np.float64))


class CoupledBulkNewton:
    """One Newton workspace per route; the Taichi workspaces are allocated once."""

    def __init__(self, route, kind: str, config) -> None:
        if kind not in ("schur", "monolithic"):
            raise ValueError(f"unknown coupled bulk route {kind!r}")
        self.route = route
        self.kind = kind
        self.config = config
        bridge = route.bridge
        sd = bridge.sim_data
        self.coupling = BulkSchurCoupling(bridge, route.device_closure, route.drive)
        self.sensitivity = bridge.mechanical_sensitivity()
        self.free = self.coupling.new_damage_field()
        self.free.from_numpy(np.ones(route.dims, dtype=np.float64))
        self.residual_d = self.coupling.new_damage_field()
        self.residual_x = self.coupling.new_mechanical_field()
        self.slot_derivative = route.drive.new_slot("schur_derivative")
        self.slot_trial = route.drive.new_slot("schur_trial")
        ops = ReducedSchurOps(
            apply_A=self.sensitivity.apply_A,
            solve_A=self.sensitivity.solve_A,
            apply_B=self.coupling.apply_B,
            apply_C=self.coupling.apply_C,
            apply_D=self._apply_D,
            free_mask=self.free,
        )
        layout = Layout(ndim=3, dims=route.dims, kind="scalar")
        common = {
            "make_x_field": self.coupling.new_mechanical_field,
            "make_d_field": self.coupling.new_damage_field,
            "dtype": sd.default_fp,
            "restart": int(config.krylov_restart),
            "krylov_maxiter": int(config.krylov_maxiter),
            "krylov_rtol": float(config.krylov_rtol),
            "trust_radius": float(config.trust_radius),
            "alpha_min": float(config.alpha_min),
            "alpha_min_unconverged": config.alpha_min_unconverged,
        }
        if kind == "schur":
            self.newton = ReducedSchurNewton(
                ops,
                layout,
                inner_tol=float(config.inner_atol),
                solver_cls=FGMRESSolver if config.linear_solver == "fgmres" else GMRESSolver,
                **common,
            )
        else:
            extra = []
            self.fiber_res = {}
            for fam in route.fiber.families if route.fiber is not None else ():
                blocks = FiberModalSchurBlocks(self.coupling, fam.channel, fam.drive, fam.law)
                self.fiber_res[fam.name] = self.coupling.new_damage_field()
                extra.append(
                    DamageBlock(
                        fam.name,
                        apply_B=blocks.apply_B,
                        apply_C=blocks.apply_C,
                        apply_D=blocks.apply_D,
                        free_mask=fam.channel.mask_full,
                    )
                )
            self.newton = MonolithicBlockNewton(
                ops, layout, mat_dim=int(sd.ndim), extra_blocks=tuple(extra), **common
            )
        self._base_slot = "tifft_bulk_pf_newton::base"
        bridge.allocate_named_checkpoint(self._base_slot)
        self.counts = {
            "newton_steps": 0,
            "krylov_iterations": 0,
            "trials": 0,
            "rejected_trials": 0,
        }
        self.step_log: list[dict] = []

    def _apply_D(self, out_d, v_d) -> None:
        """Unfloored fixed-mechanics damage Jacobian at the staged base ``d`` and drive."""
        r = self.route
        r.device_closure.apply_coupled_damage_jacobian(
            r.d, r.slot_mech.field, self.slot_derivative.field, v_d, out_d, r.device_operator
        )

    def eta(self, natural, certificate, fiber=None) -> float:
        """Worst gate residual over its own tolerance; ``< 1`` passes them all.

        ``fiber`` (per-family ``phi_F`` natural maps) is held to the bulk gates.
        """
        cfg = self.route.config
        if not certificate["interface"]["passed"]:
            return math.inf
        tol_max, tol_rms = float(cfg.natural_map_max), float(cfg.natural_map_rms)
        values = [
            float(natural["max"]) / tol_max,
            float(natural["rms"]) / tol_rms,
            float(certificate["mechanical"]["normalized_residual"])
            / float(self.route.mechanical_rtol),
        ]
        for nm in (fiber or {}).values():
            values += [float(nm["max"]) / tol_max, float(nm["rms"]) / tol_rms]
        # max() keeps a NaN only when it comes first.
        return max(values) if all(math.isfinite(v) for v in values) else math.inf

    def pass_once(
        self, *, step_idx: int, dt: float, d_c: np.ndarray, local_base: int, phi_c=None
    ) -> dict:
        """One Newton pass around the current state; returns the pass record.

        On acceptance the device holds the accepted trial and ``record["d"]`` is its damage.
        """
        r = self.route
        bridge = r.bridge
        bounds = r.bounds()
        r.drive.recover(r.slot_mech)
        r.drive.recover_derivative(self.slot_derivative)
        natural = r.natural_map_at(d_c, r.slot_mech, bounds.lower, bounds.upper)
        r_d = r.residual.to_numpy().copy()
        fiber = r.fiber
        fiber_bounds = fiber_natural = None
        if fiber is not None:
            fiber_bounds = fiber.bounds()
            fiber.recover()
            fiber_natural = fiber.natural_maps(phi_c, fiber_bounds)
            fiber_res = fiber.residuals()
        certificate = r.common_certificate(local_base)
        self.free.from_numpy(free_mask(d_c, r_d, bounds.lower, bounds.upper))
        if fiber is not None:
            for fam in fiber.families:
                lower, upper = fiber_bounds[fam.name]
                fam.channel.load_free_mask(
                    free_mask(phi_c[fam.name], fiber_res[fam.name], lower, upper)
                )
                fam.channel.scatter(self.fiber_res[fam.name], fam.channel.R)
        # After the certificate: B and C linearize the settled state the gate measured.
        self.coupling.refresh()
        base_gate = self.eta(natural, certificate, fiber_natural)
        record = {
            "route": self.kind,
            "base_gate": base_gate,
            "natural_map_max": float(natural["max"]),
            "natural_map_rms": float(natural["rms"]),
            "free_voxels": int(self.free.to_numpy().sum()),
            "d": d_c,
            "bounds": bounds,
            "natural": natural,
            "certificate": certificate,
            "stable": True,
            "phi": phi_c,
            "fiber_natural": fiber_natural,
        }
        if r.gate(natural, certificate, True, fiber_natural):
            record.update(passed=True, accepted=False, termination_reason="base_passes_gate")
            return record
        bridge.begin_named_checkpoint(self._base_slot)
        self.residual_d.from_numpy(np.ascontiguousarray(r_d))
        self.coupling.load_mechanical_residual(self.residual_x)
        state: dict = {}

        def evaluate_trial(alpha, delta_d, delta_x, delta_extra=None):
            bridge.restore_named_checkpoint(self._base_slot, keep_open=True)
            self.counts["trials"] += 1
            d_trial = np.clip(
                d_c + float(alpha) * np.asarray(delta_d.to_numpy(), dtype=np.float64),
                bounds.lower,
                bounds.upper,
            )
            r.install(d_trial, slopes=True)
            phi_trial = None
            if fiber is not None:
                phi_trial = {}
                for fam, delta in zip(fiber.families, delta_extra, strict=True):
                    lower, upper = fiber_bounds[fam.name]
                    flat = np.asarray(delta.to_numpy(), dtype=np.float64).reshape(-1)
                    phi_trial[fam.name] = np.clip(
                        phi_c[fam.name] + float(alpha) * flat[fam.channel.dof_to_flat],
                        lower,
                        upper,
                    )
                fiber.install(phi_trial)
            self.coupling.add_mechanical_predictor(float(alpha), delta_x)
            mech = bridge.mech_reequilibrate(step_idx, dt)
            if not bool(mech.get("converged", False)):
                self.counts["rejected_trials"] += 1
                return TrialOutcome(gate=math.inf, valid=False, info={"reason": "mechanics"})
            r.drive.recover(self.slot_trial)
            new_bounds = r.bounds()
            if np.any(d_trial > new_bounds.upper + BOUND_TOL) or np.any(
                d_trial < new_bounds.lower - BOUND_TOL
            ):
                # The cap tightened under the trial: shorten rather than reproject.
                self.counts["rejected_trials"] += 1
                return TrialOutcome(gate=math.inf, valid=False, info={"reason": "bounds"})
            trial_natural = r.natural_map_at(
                d_trial, self.slot_trial, new_bounds.lower, new_bounds.upper
            )
            trial_fiber = None
            if fiber is not None:
                fiber.recover()
                trial_fiber = fiber.natural_maps(phi_trial, fiber_bounds)
            trial_cert = r.common_certificate(local_base)
            stable = bool(
                np.array_equal(new_bounds.lower, bounds.lower)
                and np.array_equal(new_bounds.upper, bounds.upper)
                and np.array_equal(new_bounds.active, bounds.active)
            )
            state.update(
                d=d_trial,
                bounds=new_bounds,
                natural=trial_natural,
                certificate=trial_cert,
                stable=stable,
                mech=dict(mech),
                phi=phi_trial,
                fiber_natural=trial_fiber,
            )
            return TrialOutcome(gate=self.eta(trial_natural, trial_cert, trial_fiber), valid=True)

        extra = {}
        if fiber is not None:
            extra["residual_extra"] = [self.fiber_res[f.name] for f in fiber.families]
        step = self.newton.step(
            self.residual_d, self.residual_x, evaluate_trial, base_gate, **extra
        )
        self.counts["newton_steps"] += 1
        self.counts["krylov_iterations"] += int(step.get("krylov_iterations", 0) or 0)
        summary = {
            k: step.get(k)
            for k in (
                "termination_reason",
                "alpha",
                "gate",
                "krylov_iterations",
                "krylov_converged",
                "linear_residual",
                "step_inf",
            )
            if k in step
        }
        record["newton"] = summary
        if not step.get("accepted"):
            bridge.restore_named_checkpoint(self._base_slot, keep_open=True)
            if fiber is not None:
                # phi_F is host-owned: the device checkpoint does not carry its carriers.
                fiber.install(phi_c)
            record.update(
                passed=False, accepted=False, termination_reason=step["termination_reason"]
            )
            return record
        record.update(
            d=state["d"],
            bounds=state["bounds"],
            natural=state["natural"],
            certificate=state["certificate"],
            stable=state["stable"],
            mech=state["mech"],
            natural_map_max=float(state["natural"]["max"]),
            natural_map_rms=float(state["natural"]["rms"]),
            accepted=True,
            termination_reason="accepted",
            phi=state["phi"],
            fiber_natural=state["fiber_natural"],
            passed=r.gate(
                state["natural"], state["certificate"], state["stable"], state["fiber_natural"]
            ),
        )
        return record

    def summary(self) -> dict:
        return {"route": self.kind, **self.counts, "coupling_work": self.coupling.work()}
