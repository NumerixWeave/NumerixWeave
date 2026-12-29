"""Arc-length path following for ``QuasiStaticStrategy`` (``solver.path: arc_length``).

``PathFollower`` wires the strategy's assembly into ``tisolvers.ArcLengthSolver`` and runs
one accepted arc step per run-loop step. It holds no predictor, corrector, constraint or
step-size logic (INV-IMP-4): it calls ``arc.step``, ``recorder.add`` and ``arc.next_ds``.

The load parameter lambda is the solver's device scalar ``arc.lam``. ``LambdaDrive`` writes
the prescribed values and roller amplitudes from it before every residual.

Version 1 takes stateless elastic bulk materials only (plus a cohesive interface, whose
residual does not commit history), so a rejected trial leaves no field to restore beyond
what the solver restores (``Displacement`` and ``lam``) and what ``_PathTransaction.rollback``
re-derives from them.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import taichi as ti

from tifem.Sim_managers.strategies._material_trial import reset_failure_flags
from tifem.Sim_managers.strategies.base import StepResult

logger = logging.getLogger(__name__)


def find_rollers(bc_context: Any) -> Any:
    """The ``RollerContact`` among ``bc_context.loads``, or ``None``."""
    from tifem.bc_loads.roller import RollerContact

    for load in getattr(bc_context, "loads", None) or ():
        if isinstance(load, RollerContact):
            return load
    return None


#: Acceptance guards of the path solver: what a refusal means and the key that sets it.
_GUARDS = {
    "step_growth": (
        "max_step_growth",
        "the converged |Du| per unit arc length grew past that many times the previous "
        "step's: the corrector converged on another branch, away from the path",
    ),
    "measure_reversal": (
        "max_measure_reversal",
        "the control measure ran back by more than that many arc lengths, the load factor "
        "carrying the constraint: a jump to another branch",
    ),
    "residual_growth": (
        "max_residual_growth",
        "the corrector residual grew past that many times its predictor value: the "
        "iteration diverged",
    ),
}


def _guard_hint(record: Any, cfg: Any) -> str:
    """Hint for a failed step whose last attempt an acceptance guard or the dissipation
    control's admissibility refused, else ``""``."""
    hint = ""
    energy = record.get("energy_last_failure") or record.get("energy_failure")
    if energy:
        name = str(energy).rsplit(":", 1)[-1]
        hint = f". The energy-controlled attempt failed first ({energy})"
        if name in _ADMISSIBILITY:
            hint += f": {_ADMISSIBILITY[name]}"
        hint += "; the indirect control then failed from the same base"
    last = str(record.get("last_failure") or record.get("failure") or "")
    name = last.rsplit(":", 1)[-1]
    if name in _ADMISSIBILITY:
        return (
            hint + f". Refused by the dissipation control's admissibility: {_ADMISSIBILITY[name]}"
        )
    if name == "line_search_failed":
        return hint + (
            f". The corrector's line search (solver.arc_length.line_search = "
            f"{getattr(cfg, 'line_search', None)!r}) found no "
            "length along the Newton step that lowers the residual within its backtracks: "
            "the step is not a descent direction there (an inexact tangent, or a switch it "
            "crosses at every length)"
        )
    if name not in _GUARDS:
        return hint
    key, meaning = _GUARDS[name]
    return hint + (
        f". The acceptance guard {name} refused it (solver.arc_length.{key} = "
        f"{getattr(cfg, key)}): {meaning}. If every cut-back is refused down to ds_min, the "
        "path cannot be followed past this state with this control (an unstable branch it "
        "does not parametrise); loosening or disabling the guard (null) accepts the jump"
    )


class _PathTransaction:
    """``tisolvers.nonlinear.StepTransaction`` of one tifem path step."""

    def __init__(self, follower: PathFollower) -> None:
        self._f = follower

    def begin(self) -> None:
        sw = self._f.dissipation
        if sw is not None and sw.start_u is not None:
            sw.start_u.copy_from(self._f.sim.Displacement)

    def begin_attempt(self, ds: float) -> None:
        f = self._f
        f.attempt_dt = f._increment(ds)
        f._set_increment(f.attempt_dt)

    def check(self, record: Any) -> str | None:
        """Refuse a converged attempt with a material failure or a node on a roller axis."""
        f = self._f
        reason = f.strategy._read_material_failure(f.flags)
        if reason:
            return reason
        if f.rollers is not None and f.rollers.axis_hit_count() != 0:
            return "a node reached a roller axis (the roller penalty is too low)"
        return None

    def rollback(self, record: Any) -> None:
        """Re-derive the prescribed values from the restored lambda; drop trial-derived data."""
        f = self._f
        f.drive.apply(f.arc.lam)
        if f.constraints is not None:
            f.constraints.apply_state(f.sim.Displacement, None)
        if f.rollers is not None:
            f.rollers.mark_stale()
        if f.flags:
            reset_failure_flags(f.flags)

        f._set_increment(0.0)
        # The final step record can lose earlier refusals, especially after a switch.
        failure = {
            "step": f.step_index,
            "control": f.arc.constraint_kind,
            "ds": record.get("ds"),
            "dt": f.attempt_dt,
            "reason": record.get("last_failure") or "exception",
            "iterations": record.get("corrector_iters", 0),
            "force_residual": record.get("residual_norm"),
            "constraint_residual": record.get("constraint_residual"),
        }
        f.failed_attempts.append(failure)
        logger.warning("arc length attempt failed %s", failure)

    def commit(self, record: Any) -> None:
        """Read the roller output of the accepted state, then archive it, all or nothing.

        Everything that can fail without changing state (the roller output read) runs
        first. The archive overwrites the old-state copies and promotes the cohesive history;
        those fields are saved before it and put back if it raises partway, so the solver's
        restore of displacement and lambda leaves the whole base as it was.
        """
        from tifem.Sim_managers.strategies import _roller_history

        f = self._f
        # The arc-length solver commits only a converged corrector; the archive still asks
        # _keeps_step, the one archive rule of every implicit route. A refusal raises here,
        # before any state changes, and the solver restores displacement and lambda.
        if not f.strategy._keeps_step(solver_failed=False, converged=True):
            raise RuntimeError("arc length: the strategy's archive rule refused a converged step")
        snapshot = _roller_history.roller_snapshot(f.rollers) if f.rollers is not None else None
        # The step's dissipation and work rate, at the accepted state from the committed base.
        measures = f.dissipation.measure(snapshot) if f.dissipation is not None else None
        f.archive_backup.save()
        try:
            f.strategy._archive_state()
        except BaseException:
            f.archive_backup.restore()
            raise
        f.committed = snapshot
        f.step_measures = measures


#: Refusals of the roller admissibility callback under dissipation control, and their meaning.
#: Columns of roller_history.csv under dissipation control: the constraint of the step, the
#: step's external work (trapezoidal, ``1/2 (Q0 + Q1) dlambda``) and dissipation, their ratio,
#: and the running totals since the start of the path. The stored energy is not written: it
#: has no exact cheap form for the bulk cards in general (W - D is the stored energy up to the
#: trapezoidal error of the work).
ENERGY_HISTORY_FIELDS = (
    "constraint",
    "constraint_measure",
    "step_work",
    "step_dissipation",
    "ratio",
    "work_total",
    "dissipation_total",
)

VISCOUS_HISTORY_FIELDS = ("step_relaxation", "step_driven")

_ADMISSIBILITY = {
    "energy_travel": "absolute change in load factor exceeds max_energy_dlam",
    "driven_damage": "the driven damage increment of a cohesive point exceeds max_driven_damage",
    "relaxation_dominated": "held relaxation supplies most of the energy without positive work",
    "lambda_not_positive": "the load factor of the converged state is not positive",
    "actuator_load_not_positive": (
        "a driven roller carries no compressive load at the converged state (it has lifted off)"
    ),
}


class _DissipationSwitch:
    """``control.type: dissipation``: the deck's start control (``control.start``: indirect,
    load_factor or spherical), switched to the energy the cohesive interface dissipates in
    the step and back, between steps only.

    After an accepted step with ``r = dD / max(|dW|, E_floor)`` (``dD`` the dissipation of the
    step, ``dW`` its trapezoidal external work, ``E_floor = energy_floor_factor sum G_Ic dA`` over the
    quadrature points not fully failed at the start, ``G_Ic`` per region):

    - under the start control, enter energy control when ``r >= enter_ratio``, ``dD > E_floor``
      and the continuing secant from the new base dissipates more than ``E_floor``; the target
      and ``previous_measure`` are ``dD``, and the energy arc lengths stay in
      ``[0.01, 8] dD``;
    - under energy control, leave after an accepted step with ``r < exit_ratio``, or when an
      energy step fails after its cut-backs: the start constraint and the arc length of the
      last accepted step under it come back, and a failed step is retried from the same base
      under the start control.

    The constraint never changes inside a step.
    """

    def __init__(self, follower: PathFollower) -> None:
        from tifem.Sim_managers.strategies._dissipation_control import (
            InterfaceDissipation,
            energy_floor,
        )

        f = follower
        coh = getattr(f.sim, "cohesive_element", None)
        if coh is None:
            raise ValueError(
                "solver.arc_length.control type 'dissipation' needs a cohesive interface "
                "(mesh.cohesive_block or mesh.precrack_block)"
            )
        self.provider = InterfaceDissipation(
            coh,
            f.sim.position,
            f.sim.Displacement,
            constraints=f.constraints,
            u_ref=f.drive.u_ref if f.drive.has_dirichlet else None,
        )
        self.start_u = _twin(f.sim.Displacement) if f.viscous else None
        control = f.cfg.control
        self.max_energy_dlam = control.max_energy_dlam
        self.max_driven_damage = control.max_driven_damage
        self.driven_rejections = 0
        self.driven_capped = 0
        self._driven_last: float | None = None
        self.enter_ratio = float(control.enter_ratio)
        self.exit_ratio = float(control.exit_ratio)
        self.area = coh.reference_area(f.sim.position)
        # Per point G_Ic (regions) over the area that can still fail (pre-cracks left out).
        self.floor = energy_floor(coh, f.sim.position, float(control.energy_floor_factor))
        self.travel = None
        if f.rollers is not None:
            self.travel = np.asarray(f.rollers.travel.to_numpy(), dtype=np.float64)
        self._residual = None
        self.active = False
        self.ds_entry: float | None = None
        self.indirect_ds: float | None = None
        self.prev = (0.0, 0.0)  # (lambda, Q) of the last accepted state; seated and unloaded
        self.events: list[tuple[str, int, float]] = []
        self.last: dict[str, float] = {}
        self.work_total = 0.0
        self.dissipation_total = 0.0
        self._f = f

    # ------------------------------------------------------------------ measures

    def work_rate(self, snapshot: dict[str, Any] | None) -> float:
        """``Q = dW/dlambda`` at the accepted state: ``sum F_r . d_r`` of the driven rollers
        (forces on the specimen) plus the internal force on the driven Dirichlet DOFs dotted
        with their travel per unit lambda."""
        f = self._f
        q = 0.0
        if snapshot is not None and self.travel is not None:
            F = np.asarray(snapshot["reactions"], dtype=np.float64)
            q += float(np.sum(F * self.travel))
        if f.drive.has_dirichlet:
            if self._residual is None:
                d = f.sim.Displacement
                self._residual = ti.Vector.field(3, d.dtype, shape=d.shape)
            self._residual.fill(0.0)
            f.mech_op.assemble_residual(f.sim.Displacement, f.sim, self._residual)
            r = np.asarray(self._residual.to_numpy(), dtype=np.float64)
            q += float(np.sum(r * np.asarray(f.drive.u_ref.to_numpy(), dtype=np.float64)))
        return q

    def measure(self, snapshot: dict[str, Any] | None) -> dict[str, float]:
        """Dissipation and work rate of the accepted state, before its archive."""
        result = {"dD": self.provider.value(), "Q": self.work_rate(snapshot)}
        if self.start_u is not None:
            result["relaxation"] = self._held_work()
        return result

    def _held_work(self) -> float:
        p = self.provider
        return float(p.coh.held_dissipation(p.X, self.start_u, p.dt))

    def admissible(self, record: Any) -> str | None:
        """Check loading, roller contact and progress beyond held-opening relaxation."""
        lam = record.get("lam")
        if lam is not None and not lam > 0.0:
            return "lambda_not_positive"
        if self.max_energy_dlam is not None and abs(lam - self.prev[0]) > self.max_energy_dlam:
            return "energy_travel"
        if self.max_driven_damage is not None:
            p = self.provider
            driven = float(p.coh.driven_damage(p.X, p.U, p.dt).max())
            record["driven_damage"] = driven
            if driven > self.max_driven_damage:
                self.driven_rejections += 1
                return "driven_damage"
            self._driven_last = driven
        f = self._f
        if f.rollers is not None and f.rollers.driven_mask.any():
            # Every driven roller, not their sum: one can lift off while the others carry.
            driven = np.asarray(f.rollers.loads(), dtype=np.float64)[f.rollers.driven_mask]
            if not np.all(driven > 0.0):
                return "actuator_load_not_positive"
        if self.start_u is not None:
            from tifem.Sim_managers.strategies import _roller_history

            held = self._held_work()
            total = record["constraint_measure"]
            if held > 0.5 * total:
                snapshot = (
                    _roller_history.roller_snapshot(f.rollers) if f.rollers is not None else None
                )
                lam0, q0 = self.prev
                work = 0.5 * (q0 + self.work_rate(snapshot)) * (lam - lam0)
                if work <= 0.0:
                    return "relaxation_dominated"
        return None

    # ------------------------------------------------------------------ switching

    def _secant_dissipation(self) -> float:
        """The provider's ``M`` at the continuing-secant prediction from the new base."""
        f = self._f

        def derive() -> None:
            f.drive.apply(f.arc.lam)
            if f.constraints is not None:
                f.constraints.apply_state(f.sim.Displacement, None)

        try:
            with f.arc.secant_state(f.sim.Displacement):
                derive()
                return self.provider.value()
        finally:
            derive()

    def enter(self, dD: float, step: int, ratio: float) -> None:
        f = self._f
        f.arc.set_trial_constraint(
            self.provider, previous_measure=dD, admissible=self.admissible, units="J"
        )
        self.active = True
        self.ds_entry = dD
        f.ds = dD
        self.events.append(("enter", step, ratio))
        logger.info("arc length: dissipation control from step %d (r = %.3g)", step, ratio)

    def leave(self, why: str, step: int, ratio: float) -> None:
        f = self._f
        f.restore_start_constraint()
        self.active = False
        f.ds = self.indirect_ds if self.indirect_ds is not None else f.ds0
        self.events.append((why, step, ratio))
        logger.info("arc length: %s control again at step %d (%s)", f.start_kind, step, why)

    def ds_bounds(self) -> tuple[float, float]:
        if self.active:
            return 0.01 * self.ds_entry, 8.0 * self.ds_entry
        f = self._f
        return f.ds_min, f.ds_max

    def after_accept(self, record: dict[str, Any], measures: dict[str, float]) -> None:
        """Ratio of the accepted step, the next arc length, and the switch, in that order."""
        f = self._f
        lam = float(record["lam"])
        dD, q = measures["dD"], measures["Q"]
        lam0, q0 = self.prev
        dW = 0.5 * (q0 + q) * (lam - lam0)
        ratio = dD / max(abs(dW), self.floor)
        self.prev = (lam, q)
        self.work_total += dW
        self.dissipation_total += dD
        self.last = {
            "dissipation": dD,
            "work": dW,
            "ratio": ratio,
            "Q": q,
            "work_total": self.work_total,
            "dissipation_total": self.dissipation_total,
        }
        if "relaxation" in measures:
            held = measures["relaxation"]
            self.last.update(relaxation=held, driven=dD - held)
        lo, hi = self.ds_bounds()
        f.ds = f.arc.next_ds(record, float(record["ds"]), ds_min=lo, ds_max=hi)
        driven, self._driven_last = self._driven_last, None
        if self.active:
            if ratio < self.exit_ratio:
                # Leaving restores the start control and its arc length: no cap applies.
                self.leave("leave", f.step_index, ratio)
            elif driven is not None and driven > 0.0:
                # The driven increment grows about in proportion to the energy step.
                cap = max(float(record["ds"]) * self.max_driven_damage / driven, lo)
                if cap < f.ds:
                    f.ds = cap
                    self.driven_capped += 1
            return
        self.indirect_ds = float(record["ds"])
        if self.events and self.events[-1][:2] == ("leave_after_failure", f.step_index):
            return  # the indirect step that replaced a failed energy step: no entry on it
        if ratio >= self.enter_ratio and dD > self.floor:
            # The step is committed already: a look-ahead that raises must not report it as
            # failed (a retry would advance twice). secant_state has put the base back; the
            # control stays indirect and the reason is recorded.
            try:
                # Entry uses the last accepted dissipation as the first energy target.
                try:
                    f._set_increment(f._energy_increment(dD))
                    ahead = self._secant_dissipation()
                finally:
                    f._set_increment(0.0)
            except Exception as exc:  # any provider failure: the committed step stands
                reason = f"{type(exc).__name__}: {exc}"
                self.last["lookahead_failure"] = reason
                self.events.append(("lookahead_failed", f.step_index, ratio))
                logger.warning(
                    "arc length: step %d accepted; the dissipation look-ahead failed (%s), the "
                    "control stays indirect",
                    f.step_index,
                    reason,
                )
                return
            if ahead > self.floor:
                self.enter(dD, f.step_index, ratio)


class _FieldBackup:
    """Device copies of the fields an archive overwrites, to put back after a failed one."""

    def __init__(self, fields: list[Any]) -> None:
        self._pairs = [(field, _twin(field)) for field in fields]
        self._host: list[np.ndarray | None] = [None] * len(self._pairs)

    def save(self) -> None:
        for i, (field, twin) in enumerate(self._pairs):
            if twin is None:
                self._host[i] = np.array(field.to_numpy(), copy=True)
            else:
                twin.copy_from(field)

    def restore(self) -> None:
        for i, (field, twin) in enumerate(self._pairs):
            if twin is None:
                field.from_numpy(self._host[i])
            else:
                field.copy_from(twin)


def _twin(field: Any) -> Any:
    """A device field of the same kind, dtype and shape as ``field``; ``None`` for others."""
    from taichi.lang.field import ScalarField
    from taichi.lang.matrix import MatrixField

    if isinstance(field, MatrixField):
        if field.ndim == 1:
            return ti.Vector.field(field.n, field.dtype, shape=field.shape)
        return ti.Matrix.field(field.n, field.m, field.dtype, shape=field.shape)
    if isinstance(field, ScalarField):
        return ti.field(field.dtype, shape=field.shape)
    return None


class PathFollower:
    """One accepted arc-length step per call of :meth:`step`."""

    def __init__(self, strategy: Any) -> None:
        from tifem.bc_loads.lambda_drive import LambdaDrive
        from tifem.Sim_managers.factories.bc_factory import BCContextFactory
        from tisolvers.nonlinear import PathRecorder

        self.strategy = strategy
        config = strategy.config
        self.cfg = config.solver.arc_length
        self.arc = strategy.components.solvers.path
        if self.arc is None:
            raise RuntimeError("solver.path 'arc_length' needs components.solvers.path")
        self.sim = strategy._sim
        self.mech_op = strategy._mech_op
        self.constraints = strategy._get_constraints()
        self.rollers = find_rollers(getattr(self.mech_op, "bc_context", None))
        if self.rollers is not None:
            # An axis hit refuses the attempt (check) instead of raising inside the solver.
            self.rollers.raise_on_axis_hit = False

        # The loaded mesh (named node sets), not the VTU output view of ``_get_mesh``.
        self.mesh = strategy.components.mesh
        mesh = self.mesh
        pairs, v0, v1, regions = BCContextFactory.driven_displacement_pairs(
            config, mesh, self.sim.Nnodes
        )
        _refuse_driven_nodes_on_cohesive_faces(self.sim, regions)
        self.drive = LambdaDrive(
            self.constraints, pairs, v0, v1, self.rollers, self.sim.Displacement
        )
        if not self.drive.has_dirichlet and not (
            self.rollers is not None and self.rollers.driven_mask.any()
        ):
            raise ValueError(
                "solver.path 'arc_length' needs a driven roller or a ramped displacement"
            )

        self.flags = strategy._reset_material_flags()
        assemble_tangent, eval_residual, projected_jvp = strategy._newton_callbacks(
            self.constraints
        )

        viscosities = [
            card.Cohesive.eta_visc
            for card in config.materials
            if card.Cohesive is not None and card.Cohesive.eta_visc > 0
        ]
        self.viscous = bool(viscosities)
        self.time_per_energy = self.cfg.time_per_energy
        if self.viscous and self.cfg.eta_energy is not None:
            # A single increment serves all operators. Validation requires a shared viscosity.
            self.time_per_energy = viscosities[0] / self.cfg.eta_energy
        self.attempt_dt = 0.0
        self.failed_attempts: list[dict[str, Any]] = []

        def residual() -> None:
            if self.flags:
                reset_failure_flags(self.flags)
            self.drive.apply(self.arc.lam)
            if self.constraints is not None:
                self.constraints.apply_state(self.sim.Displacement, None)
            eval_residual()

        def load_derivative(out: Any) -> None:
            self.drive.dR_dlam(out, self.mech_op, self.sim)

        self._residual = residual
        self.arc.set_residual(residual)
        self.arc.set_jacobian_vector_product(projected_jvp)
        self.arc.set_tangent_assembler(assemble_tangent)
        self.arc.set_load_derivative(load_derivative)

        self.recorder = PathRecorder()
        targets = strategy._archive_targets()
        if targets is None:
            raise ValueError(
                "solver.path 'arc_length' cannot undo the state archive of this deck (a "
                "legacy Swap kernel or an operator that does not list its committed history)"
            )
        self.archive_backup = _FieldBackup(targets)
        self.transaction = _PathTransaction(self)
        self.dissipation: _DissipationSwitch | None = None
        self.step_measures: dict[str, float] | None = None
        self.committed: dict[str, Any] | None = None
        # The roller history row of the last accepted step (written by the run loop).
        self.history_row: dict[str, Any] | None = None

        self.arc.lam[None] = 0.0
        self.tol = self._tolerance()
        self._check_start_state()
        self._setup_constraint()
        self.ds_min = self.ds0 * self.cfg.ds_min_factor
        self.ds_max = self.ds0 * self.cfg.ds_max_factor
        self.peak_load = 0.0
        self.step_index = 0
        if self.cfg.control.type == "dissipation":
            self.dissipation = _DissipationSwitch(self)

    # ------------------------------------------------------------------ setup

    def _tolerance(self) -> float:
        """``max(atol, rtol ||R(u_0, dlam0)||)``: the residual with the first increment applied
        to the boundary and the interior left where it is; a trial restored in ``finally``."""
        mech = self.strategy.config.solver.mechanical
        try:
            self.arc.lam[None] = self.cfg.dlam0
            self._residual()
            r_plain = float(self.strategy._compute_residual_norm())
        finally:
            self.arc.lam[None] = 0.0
            self.drive.apply(self.arc.lam)
            if self.constraints is not None:
                self.constraints.apply_state(self.sim.Displacement, None)
            if self.flags:
                reset_failure_flags(self.flags)
            if self.rollers is not None:
                self.rollers.mark_stale()
        return max(mech.atol, mech.rtol * max(r_plain, 1e-30))

    def _check_start_state(self) -> None:
        """Every roller touches at lambda = 0 (smallest gap within the tangent band)."""
        if self.rollers is None:
            return
        self._residual()
        gap = self.rollers.diagnostics()["min_gap"]
        tol = self.rollers.gap_tolerances
        bad = [
            f"{name} (gap {g:.3e}, band {t:.1e})"
            for name, g, t in zip(self.rollers.names, gap, tol, strict=True)
            if abs(g) > t
        ]
        if bad:
            raise ValueError(
                "path following starts from a seated, unloaded state; these rollers do not "
                f"touch the specimen at lambda = 0: {', '.join(bad)}. Set seat: true."
            )

    def _setup_constraint(self) -> None:
        control = self.cfg.control
        # Under type dissipation the path starts with (and returns to) control.start.
        self.start_kind = control.start if control.type == "dissipation" else control.type
        self.spherical = self.start_kind == "spherical"
        if self.spherical:
            # Pure lambda control until the first accepted increment calibrates psi and ds.
            self.arc.set_linear_constraint(None, 1.0)
            self.ds0 = self.cfg.dlam0
            self.calibrated = False
        elif self.start_kind == "load_factor":
            # dlambda = ds: the arc length is the load-parameter increment.
            self.arc.set_linear_constraint(None, 1.0)
            self.ds0 = self.cfg.dlam0
            self.calibrated = True
        else:
            c = ti.Vector.field(3, self.sim.Displacement.dtype, shape=self.sim.Displacement.shape)
            c.from_numpy(self._indirect_weights(control).astype(_np_float(c.dtype)))
            c_lam = float(control.lambda_weight) + self.drive.fold_constraint(c)
            if not c_lam > 0.0:
                raise ValueError(
                    "the indirect control has a non-positive lambda weight after folding its "
                    f"constrained entries ({c_lam:.3e}); check plus/minus and the ramps"
                )
            self._c = c
            self._c_lam = c_lam
            self.arc.set_linear_constraint(c, c_lam)
            self.ds0 = c_lam * self.cfg.dlam0
            self.calibrated = True
        self.ds = self.ds0

    def restore_start_constraint(self) -> None:
        """Put back the constraint of the start control (after energy control)."""
        if self.start_kind == "indirect":
            self.arc.set_linear_constraint(self._c, self._c_lam)
        elif self.spherical and self.calibrated:
            self.arc.set_linear_constraint(None, 0.0)
        else:  # load_factor, or a sphere still waiting for its calibration
            self.arc.set_linear_constraint(None, 1.0)

    def _indirect_weights(self, control: Any) -> np.ndarray:
        """``c`` of ``m(u) = mean_plus(a . u) - mean_minus(a . u)`` as a nodal field."""
        from tifem.Sim_managers.factories.bc_factory import resolve_load_nodes

        mesh = self.mesh
        a = np.asarray(control.direction, dtype=np.float64)
        weights = np.zeros((self.sim.Nnodes, 3), dtype=np.float64)
        plus = np.unique(resolve_load_nodes(mesh, "arc_length control", control.plus))
        np.add.at(weights, plus, a / plus.size)
        if control.minus is not None:
            minus = np.unique(resolve_load_nodes(mesh, "arc_length control", control.minus))
            np.add.at(weights, minus, -a / minus.size)
        return weights

    # ------------------------------------------------------------------ stepping

    def _energy_increment(self, target: float) -> float:
        return target * self.time_per_energy if self.viscous else 0.0

    def _increment(self, ds: float) -> float:
        """Use fixed units within a control, including after a cut-back or load reversal."""
        if not self.viscous:
            return 0.0
        if self.dissipation is not None and self.dissipation.active:
            return self._energy_increment(ds)
        if self.cfg.time_per_length is None:
            return ds / self.ds0
        return ds * self.cfg.time_per_length

    def _set_increment(self, dt: float) -> None:
        if self.viscous:
            self.mech_op.set_time_increment(dt)
            if self.dissipation is not None:
                self.dissipation.provider.dt = dt

    def _arc_step(self) -> dict[str, Any]:
        sw = self.dissipation
        ds_min = sw.ds_bounds()[0] if sw is not None else self.ds_min
        try:
            record = self.arc.step(
                self.sim.Displacement,
                self.sim.Force,
                self.ds,
                tol=self.tol,
                tol_constraint=self.cfg.tol_constraint,
                ds_min=ds_min,
                step_idx=self.step_index,
                transaction=self.transaction,
            )
        finally:
            # Output reads the committed state without relaxing the damage again.
            self._set_increment(0.0)
        record["constraint_kind"] = self.arc.constraint_kind
        return record

    def step(self) -> StepResult:
        """One accepted arc step; raises when the solver gives up after its cut-backs.

        Under ``control.type: dissipation`` an energy step that fails after its cut-backs
        hands back to the indirect control, which retries from the same base.
        """
        strategy = self.strategy
        sw = self.dissipation
        record = self._arc_step()
        if not record.get("accepted") and sw is not None and sw.active:
            failed = record
            sw.leave("leave_after_failure", self.step_index, math.nan)
            record = self._arc_step()
            record["energy_failure"] = failed.get("failure")
            record["energy_last_failure"] = failed.get("last_failure")
        if not record.get("accepted"):
            raise RuntimeError(
                f"arc-length step {self.step_index} failed at lambda = "
                f"{float(self.arc.lam[None]):.6e}: {record.get('failure')}"
                + (
                    f" (last attempt: {record['last_failure']})"
                    if record.get("last_failure")
                    else ""
                )
                + _guard_hint(record, self.cfg)
                + self._failure_hint(record)
            )
        n_limit_points = len(self.recorder.limit_points)
        record = self.recorder.add(record)
        lam = float(record["lam"])
        t = strategy._step_end_time()

        snapshot = self.committed
        load = None if snapshot is None else float(snapshot["P"])
        self.history_row = {
            "lam": lam,
            "snapshot": snapshot,
            "turning": record.get("turning"),
            # A limit point found at this step belongs to the previous accepted step.
            "previous_is_limit_point": len(self.recorder.limit_points) > n_limit_points,
        }

        kind = record.get("constraint_kind")
        measure = record.get("constraint_measure")
        self.history_row["constraint_kind"] = kind
        self.history_row["constraint_measure"] = measure
        switch: dict[str, Any] = {}
        if sw is not None:
            sw.after_accept(record, self.step_measures)
            switch = {**sw.last, "events": [e for e in sw.events if e[1] == self.step_index]}
            self.history_row["extra"] = {
                "constraint": kind,
                "constraint_measure": measure,
                "step_work": sw.last["work"],
                "step_dissipation": sw.last["dissipation"],
                "ratio": sw.last["ratio"],
                "work_total": sw.last["work_total"],
                "dissipation_total": sw.last["dissipation_total"],
            }
            if self.viscous:
                self.history_row["extra"].update(
                    step_relaxation=sw.last["relaxation"], step_driven=sw.last["driven"]
                )
        else:
            self.ds = self.arc.next_ds(
                record, float(record["ds"]), ds_min=self.ds_min, ds_max=self.ds_max
            )
        if sw is None or not sw.active:
            # Energy control owns the constraint and the arc length while it is active.
            self._calibrate(record)
        self.step_index += 1
        self._stops(lam, load)

        return StepResult(
            step=strategy._step_count,
            time=t,
            dt=strategy._dt,
            converged=True,
            iterations=int(record.get("corrector_iters", 0)),
            residual_norm=float(record.get("residual_norm", 0.0)),
            metadata={
                "lam": lam,
                "arc_length": {
                    "ds": float(record["ds"]),
                    "attempt_dt": self.attempt_dt,
                    "cutbacks": int(record.get("cutbacks", 0)),
                    "load": load,
                    "limit_point": record.get("limit_point"),
                    "turning": record.get("turning"),
                    "constraint": kind,
                    "constraint_measure": measure,
                    **switch,
                },
            },
        )

    def _failure_hint(self, record: dict[str, Any]) -> str:
        """Why a failed step is expected under ``load_factor`` control, and what to use instead.

        Only for a step after the first whose predictor worked: a failed first step or a
        refused predictor solve has another cause than a limit point.
        """
        if self.start_kind != "load_factor" or self.step_index == 0:
            return ""
        if str(record.get("failure", "")).startswith("predictor_failed"):
            return ""
        sw = self.dissipation
        if sw is not None and sw.active:
            return ""  # an energy step failed: not the load control's limit point
        hint = (
            ". Control type 'load_factor' only lets lambda grow, so it cannot pass a limit "
            "point in lambda (a peak of the load under roller travel): near one, the cut-backs "
            "end with ds_below_min or with a failed corrector. To follow the path past the "
            "peak, use control type 'indirect' with a measure that keeps growing there"
        )
        if sw is not None:
            hint += (
                ". Under type 'dissipation' with start 'load_factor' the switch enters energy "
                "control only after an accepted step that dissipates at least enter_ratio of "
                "its work; where the peak is the damage onset, load control accepts no such "
                "step, so use start 'indirect'"
            )
        return hint

    def _calibrate(self, record: dict[str, Any]) -> None:
        """Spherical control with ``psi: auto``: set psi and ds from the first accepted increment
        that moved a free DOF; until then lambda control stays."""
        if self.calibrated:
            return
        du = float(record.get("du_norm") or 0.0)
        dlam = abs(float(record.get("dlam") or 0.0))
        if du <= 0.0 or dlam <= 0.0:
            return
        self.arc.psi = du / dlam
        self.arc.set_linear_constraint(None, 0.0)
        self.ds0 = math.sqrt(2.0) * du
        self.ds_min = self.ds0 * self.cfg.ds_min_factor
        self.ds_max = self.ds0 * self.cfg.ds_max_factor
        # The controller's proposal measured lambda only; the next step starts from ds0.
        self.ds = self.ds0
        self.calibrated = True

    def _stops(self, lam: float, load: float | None) -> None:
        if lam >= self.cfg.lam_max:
            logger.info("arc length: lambda = %.6e reached lam_max; stopping", lam)
            self.strategy._stop_requested = True
        drop = self.cfg.stop_load_drop
        if load is not None:
            if load > self.peak_load:
                self.peak_load = load
            if drop is not None and self.peak_load > 0.0 and load < drop * self.peak_load:
                logger.info(
                    "arc length: load %.6e fell below %.2f of its peak %.6e; stopping",
                    load,
                    drop,
                    self.peak_load,
                )
                self.strategy._stop_requested = True


def _np_float(dtype: Any) -> Any:
    return np.float32 if dtype == ti.f32 else np.float64


def _refuse_driven_nodes_on_cohesive_faces(sim: Any, regions: dict[str, np.ndarray]) -> None:
    """Refuse a driven Dirichlet node on a cohesive face: the assembled cohesive tangent is not
    consistent, so the analytic load derivative would be off there."""
    coh = getattr(sim, "cohesive_element", None)
    if coh is None or not regions:
        return
    conn = np.asarray(coh.connectivity.to_numpy()).reshape(-1)
    on_faces = np.zeros(int(sim.Nnodes), dtype=bool)
    on_faces[conn] = True
    bad = [name for name, nodes in regions.items() if on_faces[nodes].any()]
    if bad:
        raise ValueError(
            f"driven displacement node set(s) {bad} touch a cohesive face; under solver.path "
            "'arc_length' a driven node may not lie on a cohesive face"
        )
