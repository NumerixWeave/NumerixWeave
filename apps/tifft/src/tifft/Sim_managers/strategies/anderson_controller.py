"""Application-owned Anderson controller for the coupled damage iteration.

The mixer lives in tisolvers; this module owns evaluation scheduling, candidate
checkpoints, trial acceptance and the enabled-route state machine.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

EvaluateFn = Callable[..., dict[str, Any]]
VoidFn = Callable[[], None]
FieldsFn = Callable[[], Any]
InstallFn = Callable[[Any], None]
WorkSnapshotFn = Callable[[], dict[str, int]]


def anderson_config_enabled(damage_solver_config: Any | None) -> bool:
    """True only when the schema block is present and ``enabled``."""
    if damage_solver_config is None:
        return False
    aa = getattr(damage_solver_config, "anderson", None)
    return aa is not None and bool(getattr(aa, "enabled", False))


def evaluation_eligible(ev: dict[str, Any] | None) -> bool:
    """Mechanics and certificate passed, bounds held, finite, no contact flips."""
    if not ev:
        return False
    if not bool(ev.get("mechanics_converged", False)):
        return False
    mech = ev.get("mechanical") or {}
    if not bool(mech.get("evaluated", False)) or not bool(mech.get("converged", False)):
        return False
    if not bool(ev.get("bounds_ok", False)):
        return False
    if not bool(ev.get("finite", False)):
        return False
    if int(ev.get("contact_flips", 0)) != 0:
        return False
    k_inf = ev.get("k_inf")
    return k_inf is not None and math.isfinite(float(k_inf))


def intermediate_eligible(ev: dict[str, Any] | None) -> bool:
    """Allow post-history disequilibrium; see lesson L257."""
    if not ev:
        return False
    mech = ev.get("mechanical") or {}
    residual = mech.get("final_true_residual")
    damage = ev.get("k_inf")
    return bool(
        ev.get("mechanics_converged", False)
        and mech.get("evaluated", False)
        and ev.get("bounds_ok", False)
        and ev.get("finite", False)
        and int(ev.get("contact_flips", 0)) == 0
        and residual is not None
        and math.isfinite(float(residual))
        and float(residual) >= 0
        and damage is not None
        and math.isfinite(float(damage))
        and float(damage) >= 0
    )


def coupled_merit(ev: dict[str, Any], damage_scale: float, mechanical_scale: float) -> float:
    """Weighted-L2 joint residual with scales fixed for one load attempt.

    Damage channels use the mixer's ``1/n_c`` weights on their squared natural-map RMS, plus
    one dimensionless mechanical component. see lesson L305
    """
    if not all(math.isfinite(s) and s > 0 for s in (damage_scale, mechanical_scale)):
        raise ValueError("Anderson merit scales must be finite and positive.")
    if not intermediate_eligible(ev):
        return float("inf")
    channel_rms = []
    for diag in (ev.get("channels") or {}).values():
        value = diag.get("kkt_rms_over_a0")
        if value is None:
            continue
        value = float(value)
        if not math.isfinite(value) or value < 0:
            return float("inf")
        channel_rms.append(value)
    if channel_rms:
        damage_sq = sum((value / damage_scale) ** 2 for value in channel_rms)
    else:
        # Evaluators without per-channel RMS.
        damage_sq = (float(ev["k_inf"]) / damage_scale) ** 2
    mechanical = float(ev["mechanical"]["final_true_residual"]) / mechanical_scale
    return math.sqrt(damage_sq + mechanical * mechanical)


def trial_accepts(
    aa_ev: dict[str, Any],
    pk_ev: dict[str, Any],
    *,
    damage_scale: float = 1.0,
    mechanical_scale: float = 1.0,
) -> bool:
    """Accept a valid intermediate trial only for strictly smaller joint merit."""
    if not intermediate_eligible(aa_ev) or not intermediate_eligible(pk_ev):
        return False
    return coupled_merit(aa_ev, damage_scale, mechanical_scale) < coupled_merit(
        pk_ev, damage_scale, mechanical_scale
    )


def common_state_accepted(ev: dict[str, Any], kkt_tol: float | None) -> bool:
    """Existing common-state gate applied to a fresh evaluation of the retained state."""
    if not evaluation_eligible(ev):
        return False
    if kkt_tol is None:
        return bool(ev.get("increment_converged", False))
    return float(ev["k_inf"]) < float(kkt_tol)


@dataclass
class AndersonWorkCounters:
    ordinary_passes: int = 0
    baseline_evaluations: int = 0
    aa_evaluations: int = 0
    rejections: int = 0
    mechanical_operator_applications: int = 0
    phase_operator_applications: int = 0
    ffts: int = 0
    elapsed_s: float = 0.0

    def add_mech(self, mech: dict[str, Any] | None) -> None:
        if isinstance(mech, dict):
            self.mechanical_operator_applications += int(mech.get("operator_applications", 0) or 0)

    def add_phase(self, n: int) -> None:
        self.phase_operator_applications += max(int(n), 0)

    def add_ffts(self, n: int) -> None:
        self.ffts += max(int(n), 0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ordinary_passes": self.ordinary_passes,
            "baseline_evaluations": self.baseline_evaluations,
            "aa_evaluations": self.aa_evaluations,
            "rejections": self.rejections,
            "mechanical_operator_applications": self.mechanical_operator_applications,
            "phase_operator_applications": self.phase_operator_applications,
            "ffts": self.ffts,
            "elapsed_s": self.elapsed_s,
        }


@dataclass
class AndersonCoupledController:
    """Hooks the enabled Anderson route needs; constructed only when AA is on."""

    mixer: Any
    evaluate_at_damage: EvaluateFn
    begin_candidate_checkpoint: VoidFn
    restore_candidate_checkpoint: VoidFn
    discard_candidate_checkpoint: VoidFn
    snapshot_damage: FieldsFn
    live_damage: FieldsFn
    lower_bounds: FieldsFn
    install_damage: InstallFn
    abandon_candidate_checkpoint: VoidFn | None = None
    work_snapshot: WorkSnapshotFn | None = None
    max_evaluations: int | None = None
    memory_report: dict[str, Any] = field(default_factory=dict)
    counters: AndersonWorkCounters = field(default_factory=AndersonWorkCounters)

    def reset(self) -> None:
        self.mixer.reset()
        if self.abandon_candidate_checkpoint is not None:
            self.abandon_candidate_checkpoint()

    def observe(self, d_k: Any) -> None:
        self.mixer.observe(d_k, self.live_damage())

    def propose(self) -> Any:
        return self.mixer.propose(self.lower_bounds(), 1.0)


def _pff_diag_from_evaluation(ev: dict[str, Any]) -> dict[str, Any]:
    """Strategy-facing primary-channel payload from an evaluate_at_damage result."""
    primary = (ev.get("channels") or {}).get("primary") or {}
    kkt = primary.get("kkt_over_a0", ev.get("k_inf"))
    certified = bool(primary.get("kkt_converged_at_start", False))
    return {
        "converged": certified,
        "solver_converged": certified,
        "evaluation_only": True,
        "iterations": 0,
        "stop_reason": "evaluate_kkt",
        "kkt_start_over_a0": kkt,
        "kkt_end_over_a0": kkt,
        "kkt_converged_at_start": certified,
        "kkt_converged": certified,
        "relinearisations": int(primary.get("relinearisations", 1) or 1),
        "bounded_solves": 0,
        "line_search_failures": 0,
        "line_search_theta_min": None,
    }


def _secondary_diag_from_evaluation(ev: dict[str, Any]) -> dict[str, Any] | None:
    channels = {
        name: diag for name, diag in (ev.get("channels") or {}).items() if name != "primary"
    }
    if not channels:
        return None
    return {
        "max_abs": 0.0,
        "relative_l2": 0.0,
        "converged": all(bool(d.get("kkt_converged_at_start", False)) for d in channels.values()),
        "channels": channels,
    }


def _raise_if_mech_failed(mech_diag: Any, step_idx: int, where: str) -> None:
    if (
        isinstance(mech_diag, dict)
        and "converged" in mech_diag
        and not bool(mech_diag["converged"])
    ):
        raise RuntimeError(
            "MacroStrainStrategy: mechanical step "
            f"{step_idx} did not converge {where}; the entire load step was "
            "rolled back and the load schedule was stopped. "
            f"Diagnostics: {mech_diag!r}"
        )


# Clear the secant window on a nonfinite or rank-deficient propose; warm-up, empty-window
# and disabled are ordinary Picard fallbacks that keep retained pairs.
_WINDOW_RESET_REASONS = frozenset({"nonfinite", "rank_deficient", "zero_window"})


def _proposal_unusable_resets_window(proposal: Any) -> bool:
    if bool(getattr(proposal, "usable", False)):
        return False
    reason = str(getattr(proposal, "reason", "") or "")
    return reason in _WINDOW_RESET_REASONS


def run_anderson_coupled_step(
    strategy: Any,
    controller: AndersonCoupledController,
    *,
    step_idx: int,
    applied_strain: Any,
    max_stagger: int,
    kkt_tol: float | None,
    measure_outer_convergence: bool,
    stagger_phi_tol: float,
    stagger_strain_tol: float,
    stagger_norm: str,
    require_inner_convergence: bool,
    record_stagger: bool,
    record_viscosity: bool,
) -> dict[str, Any]:
    """Normative enabled-route state machine."""
    ctrl = controller
    mixer = ctrl.mixer
    counters = AndersonWorkCounters()
    ctrl.counters = counters
    t0 = time.perf_counter()
    mixer.reset()

    max_eval = ctrl.max_evaluations
    if max_eval is None:
        aa_cfg = getattr(strategy.damage_solver_config, "anderson", None)
        configured = getattr(aa_cfg, "max_evaluations", None) if aa_cfg is not None else None
        max_eval = int(configured) if configured is not None else 1 + 2 * int(max_stagger)

    def budget_left() -> bool:
        used = counters.baseline_evaluations + counters.aa_evaluations
        return used < int(max_eval)

    def _work_snap() -> dict[str, int]:
        if ctrl.work_snapshot is None:
            return {"phase_operator_applications": 0, "ffts": 0}
        snap = ctrl.work_snapshot() or {}
        return {
            "phase_operator_applications": int(snap.get("phase_operator_applications", 0) or 0),
            "ffts": int(snap.get("ffts", 0) or 0),
        }

    def _add_work_delta(before: dict[str, int], after: dict[str, int]) -> None:
        counters.add_phase(
            after["phase_operator_applications"] - before["phase_operator_applications"]
        )
        counters.add_ffts(after["ffts"] - before["ffts"])

    def _ingest_diag_ops(diag: Any) -> None:
        if not isinstance(diag, dict):
            return
        if "operator_applications" in diag:
            counters.add_phase(int(diag.get("operator_applications") or 0))
        else:
            counters.add_phase(int(diag.get("iterations") or 0))
        if isinstance(diag.get("channels"), dict):
            for ch in diag["channels"].values():
                _ingest_diag_ops(ch)

    def evaluate(*, apply_load: bool) -> dict[str, Any]:
        if not budget_left() and not apply_load:
            raise RuntimeError(
                f"MacroStrainStrategy: Anderson evaluation budget exhausted at step {step_idx}."
            )
        before = _work_snap()
        ev = ctrl.evaluate_at_damage(
            step_idx,
            strategy.dt,
            apply_load=apply_load,
            applied_strain=applied_strain if apply_load else None,
            pff_subsolver=strategy.pff_subsolver,
        )
        after = _work_snap()
        counters.add_mech(ev.get("mech"))
        if ctrl.work_snapshot is None:
            counters.add_phase(int(ev.get("phase_operator_applications", 0) or 0))
            counters.add_ffts(int(ev.get("ffts", 0) or 0))
        else:
            _add_work_delta(before, after)
        return ev

    # S_0: evaluate the initial loaded state; do not solve damage.
    s_ev = evaluate(apply_load=True)
    counters.baseline_evaluations += 1
    _raise_if_mech_failed(s_ev.get("mech"), step_idx, "during Anderson S_0 evaluation")
    damage_scale = float(kkt_tol) if kkt_tol is not None else float("nan")
    mechanical_scale = float((s_ev.get("mechanical") or {}).get("residual_threshold", float("nan")))
    merit_scales_valid = all(math.isfinite(s) and s > 0 for s in (damage_scale, mechanical_scale))
    trial_comparison = None
    last_latch = int(s_ev.get("initiation_locked", 0) or 0)

    stagger_history: list[dict[str, Any]] = []
    pff_diag = _pff_diag_from_evaluation(s_ev)
    secondary_diag = _secondary_diag_from_evaluation(s_ev)
    mech_diag = s_ev.get("mech") or {}
    outer_stagger_converged = False
    damage_kkt_over_a0 = s_ev.get("k_inf")
    damage_kkt_converged = bool(
        kkt_tol is not None and evaluation_eligible(s_ev) and float(s_ev["k_inf"]) < float(kkt_tol)
    )
    coupled_state_changes = s_ev.get("coupled_state_changes")
    coupled_state_consistent = bool(s_ev.get("eligible", False)) if coupled_state_changes else None
    phi_delta = 0.0
    phi_relative_l2 = 0.0
    strain_relative_l2: float | None = None
    strain_converged: bool | None = None
    strain_metric_available = True
    strain_metric_reason: str | None = None
    strain_criterion_satisfied = True
    phase_relative_l2_converged = True
    phase_max_abs_converged = True
    phase_converged = True
    phase_inner_converged = bool(pff_diag.get("converged", False))
    primary_solve_diag: dict[str, Any] | None = None
    mechanics_inner_converged = bool(s_ev.get("mechanics_converged", False))
    stagger_iters = 0

    def _pack_kkt_status(ev: dict[str, Any]) -> None:
        nonlocal damage_kkt_over_a0, damage_kkt_converged
        nonlocal coupled_state_changes, coupled_state_consistent
        damage_kkt_over_a0 = ev.get("k_inf")
        damage_kkt_converged = bool(
            kkt_tol is not None and evaluation_eligible(ev) and float(ev["k_inf"]) < float(kkt_tol)
        )
        coupled_state_changes = ev.get("coupled_state_changes")
        if coupled_state_changes is not None:
            coupled_state_changes = dict(coupled_state_changes)
            coupled_state_changes["mechanical_certificate"] = dict(ev.get("mechanical") or {})
            coupled_state_changes["consistent"] = bool(ev.get("eligible", False))
        coupled_state_consistent = bool(ev.get("eligible", False))

    def _record(ev: dict[str, Any], *, kind: str) -> None:
        observer = getattr(strategy, "stagger_progress_fn", None)
        if not record_stagger and observer is None:
            return
        rec: dict[str, Any] = {
            "stagger_iter": stagger_iters,
            "kind": kind,
            "mech": dict(ev.get("mech") or {}),
            "phase_iterations": int((primary_solve_diag or {}).get("iterations", 0)),
            "phase_stop_reason": (primary_solve_diag or {}).get("stop_reason", "evaluate_kkt"),
            "phase_inner_converged": phase_inner_converged,
            "primary_solve": dict(primary_solve_diag) if primary_solve_diag is not None else None,
            "mechanics_inner_converged": bool(ev.get("mechanics_converged", False)),
            "secondary": _secondary_diag_from_evaluation(ev),
            "phi_relative_l2": phi_relative_l2,
            "phi_delta": phi_delta,
            "strain_relative_l2": strain_relative_l2,
            "outer_stagger_converged": outer_stagger_converged,
            "k_inf": ev.get("k_inf"),
            "eligible": ev.get("eligible"),
            "anderson": dict(counters.as_dict()),
            "channels": dict(ev.get("channels") or {}),
            "intermediate_eligible": intermediate_eligible(ev),
            "coupled_merit": (
                coupled_merit(ev, damage_scale, mechanical_scale) if merit_scales_valid else None
            ),
            "coupled_merit_norm": "weighted_l2",
            "merit_damage_scale": damage_scale,
            "merit_mechanical_scale": mechanical_scale,
            "trial_comparison": trial_comparison,
        }
        if kkt_tol is not None:
            rec["damage_kkt_over_a0"] = damage_kkt_over_a0
            rec["damage_kkt_converged"] = damage_kkt_converged
            rec["coupled_state_consistent"] = coupled_state_consistent
            rec["coupled_state_changes"] = coupled_state_changes
        if record_viscosity and strategy.viscosity_diagnostics_fn is not None:
            rec["viscosity"] = strategy.viscosity_diagnostics_fn()
        if record_stagger:
            stagger_history.append(rec)
        if observer is not None:
            observer(step_idx, rec)

    def _transition(ev: dict[str, Any]) -> bool:
        latch = int(ev.get("initiation_locked", 0) or 0)
        contact = int(ev.get("contact_flips", 0) or 0)
        return contact != 0 or latch != last_latch

    def _commit_latch(ev: dict[str, Any]) -> None:
        nonlocal last_latch
        last_latch = int(ev.get("initiation_locked", 0) or 0)

    def _accept_retained(ev: dict[str, Any]) -> bool:
        _pack_kkt_status(ev)
        if kkt_tol is not None:
            return common_state_accepted(ev, kkt_tol)
        return bool(
            strain_criterion_satisfied
            and phase_converged
            and (mechanics_inner_converged or not require_inner_convergence)
        )

    _pack_kkt_status(s_ev)
    if _accept_retained(s_ev):
        outer_stagger_converged = True
        _record(s_ev, kind="s0")
        counters.elapsed_s = time.perf_counter() - t0
        return _step_result(
            mech_diag=mech_diag,
            pff_diag=pff_diag,
            secondary_diag=secondary_diag,
            s_ev=s_ev,
            counters=counters,
            stagger_iters=stagger_iters,
            stagger_history=stagger_history,
            outer_stagger_converged=True,
            damage_kkt_over_a0=damage_kkt_over_a0,
            damage_kkt_converged=damage_kkt_converged,
            coupled_state_changes=coupled_state_changes,
            coupled_state_consistent=coupled_state_consistent,
            phi_delta=phi_delta,
            phi_relative_l2=phi_relative_l2,
            strain_relative_l2=strain_relative_l2,
            strain_converged=strain_converged,
            strain_metric_available=strain_metric_available,
            strain_metric_reason=strain_metric_reason,
            strain_criterion_satisfied=strain_criterion_satisfied,
            phase_relative_l2_converged=phase_relative_l2_converged,
            phase_max_abs_converged=phase_max_abs_converged,
            phase_converged=phase_converged,
            phase_inner_converged=phase_inner_converged,
            mechanics_inner_converged=mechanics_inner_converged,
        )

    # An accepted zero-load S_0 needs no merit; every iterating attempt needs positive scales.
    coupled_merit(s_ev, damage_scale, mechanical_scale)
    prev_phi_snapshot = None
    prev_strain_snapshot = None
    if measure_outer_convergence and strategy.pff_state_provider is not None:
        state0 = strategy.pff_state_provider(step_idx)
        prev_phi_snapshot = strategy._snapshot_phi(state0["phi"])
        prev_strain_snapshot = strategy._snapshot_strain(state0.get("strain"))

    while stagger_iters < max_stagger:
        if not budget_left():
            break
        stagger_iters += 1
        trial_comparison = None
        counters.ordinary_passes += 1
        d_k = ctrl.snapshot_damage()

        if strategy.pff_state_provider is None:
            raise RuntimeError("Anderson route requires pff_state_provider.")
        state = strategy.pff_state_provider(step_idx)
        if strategy.phi_seed_fn is not None:
            strategy.phi_seed_fn()
        before_solve = _work_snap()
        pff_diag = strategy.pff_subsolver.solve(**state)
        # see lesson L264
        primary_solve_diag = dict(pff_diag)
        phase_inner_converged = bool(pff_diag.get("converged", False))
        if strategy.gather_damage_fn is not None:
            strategy.gather_damage_fn()
        secondary_diag = None
        if strategy.secondary_damage_solve_fn is not None:
            secondary_diag = strategy.secondary_damage_solve_fn(step_idx)
        strategy._check_phase_solves(step_idx, stagger_iters, pff_diag, secondary_diag)
        after_solve = _work_snap()
        if ctrl.work_snapshot is None:
            _ingest_diag_ops(pff_diag)
            _ingest_diag_ops(secondary_diag)
        else:
            _add_work_delta(before_solve, after_solve)

        p_ev = evaluate(apply_load=False)
        counters.baseline_evaluations += 1
        _raise_if_mech_failed(p_ev.get("mech"), step_idx, "during Anderson Picard evaluation")
        mech_diag = p_ev.get("mech") or mech_diag
        pff_diag = _pff_diag_from_evaluation(p_ev)
        secondary_diag = _secondary_diag_from_evaluation(p_ev) or secondary_diag
        mechanics_inner_converged = bool(p_ev.get("mechanics_converged", False))

        if measure_outer_convergence and prev_phi_snapshot is not None:
            post_state = strategy.pff_state_provider(step_idx)
            phi_relative_l2, phi_delta = strategy._phi_stagger_metrics(
                post_state["phi"], prev_phi_snapshot
            )
            if secondary_diag is not None:
                phi_relative_l2 = max(
                    phi_relative_l2, float(secondary_diag.get("relative_l2", 0.0))
                )
                phi_delta = max(phi_delta, float(secondary_diag.get("max_abs", 0.0)))
            if prev_strain_snapshot is None or post_state.get("strain") is None:
                strain_relative_l2 = None
                strain_converged = None
                strain_metric_available = False
                strain_metric_reason = (
                    "The caller-owned PFF state provider does not expose numeric "
                    "strain; the strain criterion is neutral for this override path."
                )
                strain_criterion_satisfied = True
            else:
                strain_relative_l2 = strategy._strain_relative_l2(
                    post_state["strain"], prev_strain_snapshot
                )
                strain_converged = strain_relative_l2 < stagger_strain_tol
                strain_metric_available = True
                strain_metric_reason = None
                strain_criterion_satisfied = strain_converged
            phase_relative_l2_converged = phi_relative_l2 < stagger_phi_tol
            phase_max_abs_converged = phi_delta < stagger_phi_tol
            if stagger_norm == "max_abs":
                phase_converged = phase_max_abs_converged
            elif stagger_norm == "relative_l2":
                phase_converged = phase_relative_l2_converged
            else:
                phase_converged = phase_relative_l2_converged or phase_max_abs_converged
            prev_phi_snapshot = strategy._snapshot_phi(post_state["phi"])
            prev_strain_snapshot = strategy._snapshot_strain(post_state.get("strain"))

        _pack_kkt_status(p_ev)
        if not intermediate_eligible(p_ev):
            # A transient mechanical/certificate miss adds no pair; keep older secants unless the
            # physical branch changed. see lesson L305
            if _transition(p_ev):
                mixer.reset()
            _commit_latch(p_ev)
            _record(p_ev, kind="picard_ineligible")
            continue
        if _accept_retained(p_ev):
            outer_stagger_converged = True
            if _transition(p_ev):
                mixer.reset()
            _commit_latch(p_ev)
            _record(p_ev, kind="picard")
            break
        if _transition(p_ev):
            mixer.reset()
            _commit_latch(p_ev)
            _record(p_ev, kind="picard")
            continue
        ctrl.observe(d_k)
        proposal = ctrl.propose()
        if bool(getattr(proposal, "usable", False)):
            if not budget_left():
                break
            ctrl.begin_candidate_checkpoint()
            trial_open = True
            try:
                ctrl.install_damage(mixer.candidate_fields())
                aa_ev = evaluate(apply_load=False)
                counters.aa_evaluations += 1
                trial_comparison = {
                    "picard_merit": coupled_merit(p_ev, damage_scale, mechanical_scale),
                    "aa_merit": coupled_merit(aa_ev, damage_scale, mechanical_scale),
                    "picard_k_inf": p_ev.get("k_inf"),
                    "aa_k_inf": aa_ev.get("k_inf"),
                    "picard_mechanical_residual": p_ev["mechanical"].get("final_true_residual"),
                    "aa_mechanical_residual": aa_ev["mechanical"].get("final_true_residual"),
                    "merit_norm": "weighted_l2",
                }
                if trial_accepts(
                    aa_ev, p_ev, damage_scale=damage_scale, mechanical_scale=mechanical_scale
                ):
                    mixer.accept()
                    ctrl.discard_candidate_checkpoint()
                    trial_open = False
                    pff_diag = _pff_diag_from_evaluation(aa_ev)
                    secondary_diag = _secondary_diag_from_evaluation(aa_ev) or secondary_diag
                    mech_diag = aa_ev.get("mech") or mech_diag
                    mechanics_inner_converged = bool(aa_ev.get("mechanics_converged", False))
                    _pack_kkt_status(aa_ev)
                    _record(aa_ev, kind="aa_accept")
                    if _transition(aa_ev):
                        mixer.reset()
                    _commit_latch(aa_ev)
                    if _accept_retained(aa_ev):
                        outer_stagger_converged = True
                        break
                    if measure_outer_convergence and strategy.pff_state_provider is not None:
                        post_state = strategy.pff_state_provider(step_idx)
                        prev_phi_snapshot = strategy._snapshot_phi(post_state["phi"])
                        prev_strain_snapshot = strategy._snapshot_strain(post_state.get("strain"))
                    continue
                ctrl.restore_candidate_checkpoint()
                trial_open = False
                mixer.discard_latest_observation()
                counters.rejections += 1
                _pack_kkt_status(p_ev)
                _record(p_ev, kind="aa_reject")
            finally:
                if trial_open:
                    if ctrl.abandon_candidate_checkpoint is not None:
                        ctrl.abandon_candidate_checkpoint()
                    else:
                        ctrl.restore_candidate_checkpoint()
        else:
            if _proposal_unusable_resets_window(proposal):
                mixer.reset()
            _record(p_ev, kind="picard")
        _commit_latch(p_ev)

    counters.elapsed_s = time.perf_counter() - t0
    return _step_result(
        mech_diag=mech_diag,
        pff_diag=pff_diag,
        secondary_diag=secondary_diag,
        s_ev=s_ev,
        counters=counters,
        stagger_iters=stagger_iters,
        stagger_history=stagger_history,
        outer_stagger_converged=outer_stagger_converged,
        damage_kkt_over_a0=damage_kkt_over_a0,
        damage_kkt_converged=damage_kkt_converged,
        coupled_state_changes=coupled_state_changes,
        coupled_state_consistent=coupled_state_consistent,
        phi_delta=phi_delta,
        phi_relative_l2=phi_relative_l2,
        strain_relative_l2=strain_relative_l2,
        strain_converged=strain_converged,
        strain_metric_available=strain_metric_available,
        strain_metric_reason=strain_metric_reason,
        strain_criterion_satisfied=strain_criterion_satisfied,
        phase_relative_l2_converged=phase_relative_l2_converged,
        phase_max_abs_converged=phase_max_abs_converged,
        phase_converged=phase_converged,
        phase_inner_converged=phase_inner_converged,
        mechanics_inner_converged=mechanics_inner_converged,
    )


def _step_result(**kwargs: Any) -> dict[str, Any]:
    counters: AndersonWorkCounters = kwargs["counters"]
    return {
        **kwargs,
        "anderson": {
            **counters.as_dict(),
            "memory": dict(kwargs.get("s_ev", {}).get("memory") or {}),
        },
        "max_stagger_exhausted": not bool(kwargs["outer_stagger_converged"]),
    }
