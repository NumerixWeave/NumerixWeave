"""Anderson-accelerated outer pass for the Chen21 bulk-damage problem, bridge-free and Taichi-free.

:class:`Chen21BulkDamageEvaluator` assesses any bulk damage (ordinary Picard ``d_P`` or an
Anderson proposal ``d_AA``) through the same install / re-equilibrate / certificate path and
never runs a bounded phase solve. :func:`run_ordinary_pass_with_optional_acceleration`
applies the safeguard. Every mutating operation is an injected :class:`Chen21EvaluationOps`
callable; checkpoints (:class:`CheckpointHandle`) are captured lazily, only when a trial is
actually evaluated. see lessons L239 and L240
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

__all__ = [
    "HISTORY_ACTIONS",
    "AndersonMixerOps",
    "AndersonPassOutcome",
    "CandidateEvaluation",
    "CheckpointHandle",
    "Chen21BulkDamageEvaluator",
    "Chen21EvaluationOps",
    "MutableField",
    "NumericalCheckpoint",
    "PhysicalAnchor",
    "SVE96SafeguardThresholds",
    "TrialDecision",
    "aa_observation_eligible",
    "branch_signature_from_state",
    "candidate_hard_gates_ok",
    "cap_regime_changed",
    "cap_signature_from_bounds",
    "decide_aa_trial",
    "merit_scores",
    "run_ordinary_pass_with_optional_acceleration",
]


class CheckpointHandle(Protocol):
    """Checkpoint contract shared by the host (:class:`NumericalCheckpoint`) and device backends."""

    def capture(self) -> CheckpointHandle: ...  # pragma: no cover - structural
    def restore(self) -> None: ...  # pragma: no cover - structural
    @property
    def captured(self) -> bool: ...  # pragma: no cover - structural
    @property
    def field_count(self) -> int: ...  # pragma: no cover - structural


class MutableField(Protocol):
    """One restorable carrier normalised to ``read()`` / ``write()`` (Taichi field or torch
    tensor).
    """

    def read(self) -> np.ndarray: ...  # pragma: no cover - structural protocol

    def write(self, values: np.ndarray) -> None: ...  # pragma: no cover - structural protocol


def _hash_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        a = np.ascontiguousarray(arr, dtype=np.float64)
        h.update(a.tobytes())
        h.update(repr(a.shape).encode())
    return h.hexdigest()


def cap_signature_from_bounds(bounds: Any) -> str:
    """``cap_signature`` hash of ``(bounds.active, bounds.anchor_conflict)``, as the evaluator
    computes.
    """
    return _hash_arrays(
        np.asarray(bounds.active, dtype=np.float64),
        np.asarray(bounds.anchor_conflict, dtype=np.float64),
    )


def branch_signature_from_state(state: Any) -> str:
    """Hash a candidate's discrete branch state (``Chen21EvaluationOps.branch_state``).

    The reduced map is branch-local: production encodes per pair voxel contact vs opening and
    advancing vs floored interface damage, so a branch change is detectable.
    """
    arr = np.ascontiguousarray(np.asarray(state, dtype=np.int64))
    return hashlib.sha256(arr.shape.__repr__().encode() + arr.tobytes()).hexdigest()


@dataclass(frozen=True)
class PhysicalAnchor:
    """Immutable accepted state ``S_n`` of one load attempt; ``digest()`` checks it is never
    written.
    """

    d_accepted: np.ndarray
    z_accepted: np.ndarray
    lam_current: float
    attempt_id: str

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(_hash_arrays(self.d_accepted, self.z_accepted).encode())
        h.update(repr(float(self.lam_current)).encode())
        h.update(str(self.attempt_id).encode())
        return h.hexdigest()


class NumericalCheckpoint:
    """Independently restorable host-side copy of the declared fields; instances never alias."""

    def __init__(self, fields: Sequence[MutableField]):
        self._fields: list[MutableField] = list(fields)
        self._values: list[np.ndarray] | None = None

    def capture(self) -> NumericalCheckpoint:
        """Snapshot every declared field's current value. Returns ``self``."""
        self._values = [np.array(f.read(), copy=True) for f in self._fields]
        return self

    def restore(self) -> None:
        """Write every declared field back to its captured value, exactly."""
        if self._values is None:
            raise RuntimeError(
                "NumericalCheckpoint.restore: capture() was never called on this checkpoint."
            )
        for f, v in zip(self._fields, self._values, strict=True):
            f.write(v)

    @property
    def captured(self) -> bool:
        return self._values is not None

    @property
    def field_count(self) -> int:
        return len(self._fields)


@dataclass(frozen=True)
class Chen21EvaluationOps:
    """Chen21-specific operations, curried by the caller onto one bridge, closure and operator."""

    #: ``d_trial: np.ndarray -> {"pair_voxels": int, ...}``
    install_bulk_damage: Callable[[np.ndarray], Mapping[str, Any]]
    #: ``(step_idx, dt) -> {"converged": bool, ...}``
    mech_reequilibrate: Callable[[int, float], Mapping[str, Any]]
    #: ``() -> drive`` recovered at the CURRENT installed damage/strain.
    recover_drive: Callable[[], np.ndarray]
    #: ``(*, accepted: bool) -> z`` lattice-shaped interface damage.
    interface_damage_lattice: Callable[..., np.ndarray]
    #: ``(d, drive) -> residual`` the raw (unprojected) bulk residual.
    bulk_raw_residual: Callable[[np.ndarray, np.ndarray], np.ndarray]
    #: ``() -> S_b`` the positive bulk residual scale.
    bulk_residual_scale: Callable[[], float]
    #: ``() -> {"mechanical": {...}, "interface": {...}, ...}``
    common_certificate: Callable[[], Mapping[str, Any]]
    #: ``(d_accepted, z, composite_mask) -> CapBounds``-like object with
    #: ``.lower``, ``.upper``, ``.active``, ``.anchor_conflict``.
    cap_bounds: Callable[[np.ndarray, np.ndarray, np.ndarray], Any]
    #: ``(d, residual, scale, lower, upper) -> {"max": ..., "rms": ..., ...}``
    natural_map: Callable[
        [np.ndarray, np.ndarray, float, np.ndarray, np.ndarray], Mapping[str, Any]
    ]
    # ``() -> Sequence[MutableField]``: the state a host checkpoint covers when
    # ``checkpoint_factory`` is not supplied.
    mutable_state_fields: Callable[[], Sequence[MutableField]]
    #: Discrete, candidate-local branch state; see
    #: :func:`branch_signature_from_state`. Recomputed by every evaluation.
    branch_state: Callable[[], Any]
    # Composite (pair) voxel mask on the ``d`` lattice; fixed for the attempt.
    pair_mask: np.ndarray
    # Optional ``(purpose) -> CheckpointHandle`` (e.g. named device slots); ``purpose`` is
    # ``"seed"``, ``"p_checkpoint"`` or ``"trial"`` so concurrently live checkpoints never alias.
    # Absent: a host :class:`NumericalCheckpoint` from ``mutable_state_fields``.
    checkpoint_factory: Callable[[str], CheckpointHandle] | None = None


@dataclass(frozen=True)
class CandidateEvaluation:
    """Result of one :meth:`Chen21BulkDamageEvaluator.evaluate_at_bulk_damage` call.

    ``checkpoint`` is ``None`` when the caller passed ``capture_checkpoint=False``.
    """

    candidate_id: str
    d: np.ndarray
    drive: np.ndarray
    bounds: Any
    natural_map: Mapping[str, Any]
    certificate: Mapping[str, Any]
    mechanics_converged: bool
    install_diagnostics: Mapping[str, Any]
    mechanics_diagnostics: Mapping[str, Any]
    branch_signature: str
    cap_signature: str
    checkpoint: CheckpointHandle | None


class Chen21BulkDamageEvaluator:
    """Authoritative candidate evaluator; never runs a bounded phase solve or mutates the anchor.

    Work counters are running totals and are never rolled back (rejected AA work stays counted).
    """

    def __init__(
        self,
        ops: Chen21EvaluationOps,
        *,
        step_idx: int,
        dt: float = 1.0,
    ) -> None:
        self._ops = ops
        self._step_idx = int(step_idx)
        self._dt = float(dt)
        self.mechanics_evaluations = 0
        self.installs_performed = 0

    def set_step(self, step_idx: int, *, dt: float | None = None) -> None:
        """Update ``(step_idx, dt)``; one evaluator and its counters may span load attempts."""
        self._step_idx = int(step_idx)
        if dt is not None:
            self._dt = float(dt)

    def snapshot_numerical_state(self, *, purpose: str = "seed") -> CheckpointHandle:
        """Capture an independently restorable copy of the live state.

        ``purpose`` is forwarded to ``ops.checkpoint_factory``; the host fallback ignores it.
        """
        factory = self._ops.checkpoint_factory
        if factory is not None:
            return factory(purpose)
        return NumericalCheckpoint(self._ops.mutable_state_fields()).capture()

    def restore_numerical_state_exactly(self, checkpoint: CheckpointHandle) -> None:
        """Restore a previously captured checkpoint. Does not touch work counters."""
        checkpoint.restore()

    def evaluate_at_bulk_damage(
        self,
        d_trial: np.ndarray,
        evaluation_seed: CheckpointHandle,
        physical_anchor: PhysicalAnchor,
        target: float,
        *,
        candidate_id: str,
        capture_checkpoint: bool = True,
    ) -> CandidateEvaluation:
        """Assess ``d_trial`` through the identical mechanics / CZM / certificate path.

        Restores ``evaluation_seed`` (captured after the load increment reaching ``target``,
        which is therefore not re-applied), installs ``d_trial``, re-equilibrates mechanics and
        the local CZM, then recomputes drive, cap bounds, raw residual, natural map and the common
        certificate. Raises if ``physical_anchor`` changed.
        """
        anchor_before = physical_anchor.digest()

        evaluation_seed.restore()

        d_arr = np.ascontiguousarray(d_trial, dtype=np.float64)
        install_diag = dict(self._ops.install_bulk_damage(d_arr))
        self.installs_performed += 1

        mech_diag = dict(self._ops.mech_reequilibrate(self._step_idx, self._dt))
        self.mechanics_evaluations += 1
        mechanics_converged = bool(mech_diag.get("converged", False))

        drive = self._ops.recover_drive()
        z = self._ops.interface_damage_lattice(accepted=False)
        bounds = self._ops.cap_bounds(physical_anchor.d_accepted, z, self._ops.pair_mask)
        residual = self._ops.bulk_raw_residual(d_arr, drive)
        scale = float(self._ops.bulk_residual_scale())
        natural = dict(self._ops.natural_map(d_arr, residual, scale, bounds.lower, bounds.upper))
        certificate = dict(self._ops.common_certificate())

        anchor_after = physical_anchor.digest()
        if anchor_after != anchor_before:
            raise RuntimeError(
                "Chen21BulkDamageEvaluator.evaluate_at_bulk_damage: physical_anchor "
                f"changed while evaluating candidate {candidate_id!r}. Accepted anchors "
                "must stay immutable throughout an attempt."
            )

        cap_signature = cap_signature_from_bounds(bounds)
        branch_signature = branch_signature_from_state(self._ops.branch_state())

        checkpoint = self.snapshot_numerical_state(purpose="trial") if capture_checkpoint else None

        return CandidateEvaluation(
            candidate_id=candidate_id,
            d=d_arr.copy(),
            drive=drive,
            bounds=bounds,
            natural_map=natural,
            certificate=certificate,
            mechanics_converged=mechanics_converged,
            install_diagnostics=install_diag,
            mechanics_diagnostics=mech_diag,
            branch_signature=branch_signature,
            cap_signature=cap_signature,
            checkpoint=checkpoint,
        )


def _mech_normalized_residual(certificate: Mapping[str, Any]) -> float:
    return float((certificate.get("mechanical") or {}).get("normalized_residual", float("nan")))


def _interface_passed(certificate: Mapping[str, Any]) -> bool:
    return bool((certificate.get("interface") or {}).get("passed", False))


def _finite_candidate(ev: CandidateEvaluation) -> bool:
    """Finite state and diagnostics (checked, not assumed)."""
    arrays = (
        np.asarray(ev.d, dtype=np.float64),
        np.asarray(ev.bounds.lower, dtype=np.float64),
        np.asarray(ev.bounds.upper, dtype=np.float64),
    )
    if not all(np.all(np.isfinite(a)) for a in arrays):
        return False
    # A device drive slot reduces its own finiteness, keeping the check off the host.
    drive_finite = getattr(ev.drive, "all_finite", None)
    if drive_finite is not None:
        if not bool(drive_finite()):
            return False
    elif not np.all(np.isfinite(np.asarray(ev.drive, dtype=np.float64))):
        return False
    nat = ev.natural_map
    scalars = (
        float(nat.get("max", float("nan"))),
        float(nat.get("rms", float("nan"))),
        _mech_normalized_residual(ev.certificate),
    )
    return all(math.isfinite(v) for v in scalars)


def _feasible_candidate(ev: CandidateEvaluation, *, tol: float = 1.0e-9) -> bool:
    """``d`` lies inside its own freshly recomputed cap bounds, to numerical tol."""
    lower = np.asarray(ev.bounds.lower, dtype=np.float64)
    upper = np.asarray(ev.bounds.upper, dtype=np.float64)
    d = np.asarray(ev.d, dtype=np.float64)
    return bool(np.all(d >= lower - tol) and np.all(d <= upper + tol))


def candidate_hard_gates_ok(ev: CandidateEvaluation) -> tuple[bool, str]:
    """Hard reject gates on one candidate: nonfinite, unconverged, interface-inconsistent,
    infeasible.
    """
    if not _finite_candidate(ev):
        return False, "nonfinite"
    if not bool(ev.mechanics_converged):
        return False, "mechanically_unconverged"
    if not _interface_passed(ev.certificate):
        return False, "interface_inconsistent"
    if not _feasible_candidate(ev):
        return False, "infeasible"
    return True, ""


def cap_regime_changed(baseline: CandidateEvaluation, trial: CandidateEvaluation) -> bool:
    """``True`` when the trial crossed the cap threshold somewhere relative to the same-pass P."""
    return trial.cap_signature != baseline.cap_signature


def aa_observation_eligible(
    P_eval: CandidateEvaluation,
    *,
    phase_subproblem_converged: bool,
    bounds_stable: bool,
) -> tuple[bool, str]:
    """Whether P may be used as an AA observation (weaker than the physical gate).

    Requires the hard gates, a converged phase subproblem and the caller's ``bounds_stable``.
    """
    ok, reason = candidate_hard_gates_ok(P_eval)
    if not ok:
        return False, reason
    if not bool(phase_subproblem_converged):
        return False, "phase_subproblem_unconverged"
    if not bool(bounds_stable):
        return False, "cap_regime_unstable"
    return True, ""


@dataclass(frozen=True)
class SVE96SafeguardThresholds:
    """Fixed normalisations of the ``E_b`` / ``Psi`` merit scores (not the driver's gates)."""

    bulk_max: float = 1.0e-5
    bulk_rms: float = 1.0e-6
    mech_norm: float = 1.0e-6


def merit_scores(
    ev: CandidateEvaluation,
    thresholds: SVE96SafeguardThresholds = SVE96SafeguardThresholds(),
) -> tuple[float, float]:
    """Merit scores ``(E_b, Psi)`` of ``ev``.

    ``E_b = max(N_max / b_max, N_rms / b_rms)``, ``Psi = sqrt((N_rms / b_rms)^2 + (r_mech / m)^2)``.

    Nonfinite inputs give ``(inf, inf)`` so a broken trial compares as strictly worse.
    """
    nat = ev.natural_map
    n_max = float(nat.get("max", float("nan")))
    n_rms = float(nat.get("rms", float("nan")))
    r_mech = _mech_normalized_residual(ev.certificate)
    if not all(math.isfinite(v) for v in (n_max, n_rms, r_mech)):
        return float("inf"), float("inf")
    e_b = max(n_max / thresholds.bulk_max, n_rms / thresholds.bulk_rms)
    psi = math.sqrt((n_rms / thresholds.bulk_rms) ** 2 + (r_mech / thresholds.mech_norm) ** 2)
    return e_b, psi


@dataclass(frozen=True)
class TrialDecision:
    """Verdict for one evaluated AA trial against its P."""

    retained: str  # "P" or "AA"
    committed: bool  # True only when the retained candidate also passes the physical gate
    reason: str
    e_bulk_baseline: float
    e_bulk_aa: float
    psi_baseline: float
    psi_aa: float


def decide_aa_trial(
    P_eval: CandidateEvaluation,
    AA_eval: CandidateEvaluation,
    *,
    physical_gate: Callable[[CandidateEvaluation], bool],
    thresholds: SVE96SafeguardThresholds = SVE96SafeguardThresholds(),
) -> TrialDecision:
    """Retain AA if it passes the hard, cap and branch gates and the physical gate or is strictly
    better.

    Assumes P itself failed ``physical_gate``. The comparison is strict, with no tolerance.
    """
    e_b_p, psi_p = merit_scores(P_eval, thresholds)
    ok, reason = candidate_hard_gates_ok(AA_eval)
    if ok and cap_regime_changed(P_eval, AA_eval):
        ok, reason = False, "cap_regime_change"
    if ok and AA_eval.branch_signature != P_eval.branch_signature:
        # Different discrete branch: merits are not comparable (the reduced map is branch-local).
        ok, reason = False, "branch_incompatible"
    if not ok:
        return TrialDecision("P", False, reason, e_b_p, float("inf"), psi_p, float("inf"))
    e_b_a, psi_a = merit_scores(AA_eval, thresholds)
    if physical_gate(AA_eval):
        return TrialDecision("AA", True, "aa_passes_physical_gate", e_b_p, e_b_a, psi_p, psi_a)
    if psi_a < psi_p and e_b_a <= e_b_p:
        return TrialDecision("AA", False, "aa_strictly_better", e_b_p, e_b_a, psi_p, psi_a)
    return TrialDecision("P", False, "aa_not_better", e_b_p, e_b_a, psi_p, psi_a)


@dataclass(frozen=True)
class AndersonMixerOps:
    """Minimal caller-owned mixer seam (NumPy in/out), keeping this module Taichi-free."""

    observe: Callable[[np.ndarray, np.ndarray], None]
    # Returns an object with at least ``.usable: bool`` and ``.reason: str``.
    propose: Callable[[], Any]
    read_candidate: Callable[[], np.ndarray]
    accept: Callable[[], None]
    discard_latest_observation: Callable[[], None]
    # Drop the whole window: after a branch transition every stored pair is on another map.
    reset: Callable[[], None]
    # Optional ``() -> int``: pairs in the window after this pass's history action.
    history_count: Callable[[], int] | None = None


# ``AndersonPassOutcome.history_action`` values.
HISTORY_ACTIONS = (
    "none",
    "reset:branch_transition",
    "reset:cap_regime_transition",
    "observe",
    "observe+accept",
    "observe+discard_latest",
)


@dataclass(frozen=True)
class AndersonPassOutcome:
    """Everything one :func:`run_ordinary_pass_with_optional_acceleration` call decided."""

    retained: str  # "P" or "AA"
    committed: bool
    reason: str
    aa_attempted: bool
    eligibility_reason: str
    proposal_usable: bool | None = None
    proposal_reason: str = ""
    aa_eval: CandidateEvaluation | None = None
    decision: TrialDecision | None = None
    # Entries ``project_candidate`` moved on the AA proposal and the largest shift; ``None``
    # when no hook was supplied or no trial was reached (see ``aa_attempted``).
    trust_region_clipped_entries: int | None = None
    trust_region_max_shift: float | None = None
    # Mixer-window diagnostics of the proposal (rank, depth, conditioning, ...).
    proposal_diagnostics: Mapping[str, Any] | None = None
    history_action: str = "none"
    observation_added: bool = False
    history_count: int | None = None
    # ``(E_b, Psi)`` of P on every pass past the physical gate with AA enabled.
    e_bulk_baseline: float | None = None
    psi_baseline: float | None = None


# ``AndersonProposal`` fields carried into a caller's trace (read by ``getattr``).
_PROPOSAL_DIAGNOSTIC_FIELDS = (
    "rank",
    "depth_used",
    "conditioning",
    "regularization",
    "coefficient_norm",
    # The unprojected extrapolation correction norm, despite the name.
    "projection_magnitude",
    # What the box projection itself moved.
    "clipping_change_norm",
)


def _proposal_diagnostics(proposal: Any) -> dict[str, Any]:
    """The proposal's window diagnostics, JSON-safe (nonfinite numbers become ``None``)."""
    out: dict[str, Any] = {}
    for name in _PROPOSAL_DIAGNOSTIC_FIELDS:
        value = getattr(proposal, name, None)
        if value is None:
            continue
        if isinstance(value, bool):
            out[name] = value
        elif isinstance(value, (int, np.integer)):
            out[name] = int(value)
        elif isinstance(value, (float, np.floating)):
            out[name] = float(value) if math.isfinite(float(value)) else None
        else:
            out[name] = value
    return out


def _history_count(mixer_ops: AndersonMixerOps) -> int | None:
    reader = getattr(mixer_ops, "history_count", None)
    return None if reader is None else int(reader())


def run_ordinary_pass_with_optional_acceleration(
    evaluator: Chen21BulkDamageEvaluator,
    mixer_ops: AndersonMixerOps,
    *,
    enabled: bool,
    d_k: np.ndarray,
    d_P: np.ndarray,
    P_eval: CandidateEvaluation,
    phase_subproblem_converged: bool,
    bounds_stable: bool,
    evaluation_seed: CheckpointHandle | None,
    physical_anchor: PhysicalAnchor,
    target: float,
    candidate_id: str,
    physical_gate: Callable[[CandidateEvaluation], bool],
    thresholds: SVE96SafeguardThresholds = SVE96SafeguardThresholds(),
    previous_branch: str | None = None,
    project_candidate: Callable[[np.ndarray], np.ndarray] | None = None,
) -> AndersonPassOutcome:
    """One outer pass's decision point, with P already evaluated by the same evaluator.

    Order: P passes ``physical_gate`` -> commit P; AA disabled or P ineligible -> keep P;
    unusable proposal -> keep P; otherwise capture P's checkpoint (lazily), evaluate the
    (optionally ``project_candidate``-projected) AA trial from ``evaluation_seed`` and decide
    via :func:`decide_aa_trial`. A rejected trial restores P exactly and discards only the newest
    observation; a branch or cap-regime transition on the ordinary path resets the whole window.
    ``evaluation_seed`` may be ``None`` only when no trial can be reached (raises otherwise).
    """
    if physical_gate(P_eval):
        return AndersonPassOutcome(
            retained="P",
            committed=True,
            reason="ordinary_passes_physical_gate",
            aa_attempted=False,
            eligibility_reason="",
        )
    if not enabled:
        return AndersonPassOutcome(
            retained="P",
            committed=False,
            reason="anderson_disabled",
            aa_attempted=False,
            eligibility_reason="",
        )
    e_b_p, psi_p = merit_scores(P_eval, thresholds)
    if previous_branch is not None and P_eval.branch_signature != previous_branch:
        # The ordinary path changed branch: every stored pair is on a map that no longer applies,
        # so reset the whole window and skip acceleration.
        mixer_ops.reset()
        return AndersonPassOutcome(
            retained="P",
            committed=False,
            reason="branch_transition",
            aa_attempted=False,
            eligibility_reason="branch_transition",
            history_action="reset:branch_transition",
            history_count=_history_count(mixer_ops),
            e_bulk_baseline=e_b_p,
            psi_baseline=psi_p,
        )
    eligible, elig_reason = aa_observation_eligible(
        P_eval,
        phase_subproblem_converged=phase_subproblem_converged,
        bounds_stable=bounds_stable,
    )
    if not eligible:
        action = "none"
        if not bool(bounds_stable):
            # A cap-regime change on the RETAINED ordinary path (plan section
            # Cap-regime change on the retained path: reset the window; checked independently of
            # ``elig_reason`` so a pass ineligible for another reason still prunes.
            mixer_ops.reset()
            action = "reset:cap_regime_transition"
        return AndersonPassOutcome(
            retained="P",
            committed=False,
            reason=elig_reason,
            aa_attempted=False,
            eligibility_reason=elig_reason,
            history_action=action,
            history_count=_history_count(mixer_ops),
            e_bulk_baseline=e_b_p,
            psi_baseline=psi_p,
        )

    mixer_ops.observe(d_k, d_P)
    proposal = mixer_ops.propose()
    proposal_diagnostics = _proposal_diagnostics(proposal)
    if not bool(getattr(proposal, "usable", False)):
        proposal_reason = str(getattr(proposal, "reason", "unusable"))
        return AndersonPassOutcome(
            retained="P",
            committed=False,
            reason=f"proposal_unusable:{proposal_reason}",
            aa_attempted=False,
            eligibility_reason=elig_reason,
            proposal_usable=False,
            proposal_reason=proposal_reason,
            proposal_diagnostics=proposal_diagnostics,
            history_action="observe",
            observation_added=True,
            history_count=_history_count(mixer_ops),
            e_bulk_baseline=e_b_p,
            psi_baseline=psi_p,
        )

    d_aa = np.ascontiguousarray(mixer_ops.read_candidate(), dtype=np.float64)
    trust_region_clipped: int | None = None
    trust_region_shift: float | None = None
    if project_candidate is not None:
        d_raw = d_aa
        d_aa = np.ascontiguousarray(project_candidate(d_raw), dtype=np.float64)
        if d_aa.shape != d_raw.shape:
            raise RuntimeError(
                "run_ordinary_pass_with_optional_acceleration: project_candidate "
                f"returned shape {d_aa.shape}, expected the proposal's own "
                f"{d_raw.shape}."
            )
        shift = d_aa - d_raw
        trust_region_clipped = int(np.count_nonzero(shift))
        trust_region_shift = float(np.max(np.abs(shift))) if shift.size else 0.0
    # Only capture point: an AA trial is certain to be evaluated here.
    p_checkpoint = P_eval.checkpoint
    if p_checkpoint is None:
        p_checkpoint = evaluator.snapshot_numerical_state(purpose="p_checkpoint")
    if evaluation_seed is None:
        raise RuntimeError(
            "run_ordinary_pass_with_optional_acceleration: an AA trial is being "
            "evaluated but evaluation_seed is None. The caller must supply a "
            "captured evaluation_seed whenever P fails the physical gate, AA is "
            "enabled, P is an eligible AA observation, and the mixer's proposal "
            "is usable -- exactly the conditions already checked above."
        )
    # The trial's own post-state is never read, so skip capturing it.
    aa_eval = evaluator.evaluate_at_bulk_damage(
        d_aa,
        evaluation_seed,
        physical_anchor,
        target,
        candidate_id=candidate_id,
        capture_checkpoint=False,
    )
    decision = decide_aa_trial(P_eval, aa_eval, physical_gate=physical_gate, thresholds=thresholds)
    if decision.retained == "AA":
        mixer_ops.accept()
        return AndersonPassOutcome(
            retained="AA",
            committed=decision.committed,
            reason=decision.reason,
            aa_attempted=True,
            eligibility_reason=elig_reason,
            proposal_usable=True,
            aa_eval=aa_eval,
            decision=decision,
            trust_region_clipped_entries=trust_region_clipped,
            trust_region_max_shift=trust_region_shift,
            proposal_diagnostics=proposal_diagnostics,
            history_action="observe+accept",
            observation_added=True,
            history_count=_history_count(mixer_ops),
            e_bulk_baseline=e_b_p,
            psi_baseline=psi_p,
        )

    # Rejected trial: restore P exactly and discard only the newest observation.
    evaluator.restore_numerical_state_exactly(p_checkpoint)
    mixer_ops.discard_latest_observation()
    return AndersonPassOutcome(
        retained="P",
        committed=False,
        reason=decision.reason,
        aa_attempted=True,
        eligibility_reason=elig_reason,
        proposal_usable=True,
        aa_eval=aa_eval,
        decision=decision,
        trust_region_clipped_entries=trust_region_clipped,
        trust_region_max_shift=trust_region_shift,
        proposal_diagnostics=proposal_diagnostics,
        history_action="observe+discard_latest",
        observation_added=True,
        history_count=_history_count(mixer_ops),
        e_bulk_baseline=e_b_p,
        psi_baseline=psi_p,
    )
