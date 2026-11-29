"""``run_ordinary_pass_with_optional_acceleration`` and its pure safeguard helpers.

Driven through a deterministic fake world implementing ``Chen21EvaluationOps``
and a fake mixer implementing ``AndersonMixerOps``: retention, rejection with
exact restore, hard gates, cap/branch transitions, window pruning, and lazy
checkpoint capture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pytest

from tifft.Sim_managers.strategies.chen21_anderson import (
    HISTORY_ACTIONS,
    AndersonMixerOps,
    CandidateEvaluation,
    Chen21BulkDamageEvaluator,
    Chen21EvaluationOps,
    NumericalCheckpoint,
    PhysicalAnchor,
    aa_observation_eligible,
    branch_signature_from_state,
    candidate_hard_gates_ok,
    cap_regime_changed,
    decide_aa_trial,
    merit_scores,
    run_ordinary_pass_with_optional_acceleration,
)
from tifft.Sim_managers.wiring.pf_czm_coupling import (
    CapPolicy,
    build_cap_bounds,
    bulk_natural_map,
)

N = 6
PAIR_MASK = np.array([True, True, False, False, True, False])
K_CAP = 0.999


class _NumpyField:
    def __init__(self, initial: np.ndarray) -> None:
        self.array = np.array(initial, dtype=np.float64, copy=True)

    def read(self) -> np.ndarray:
        return self.array

    def write(self, values: np.ndarray) -> None:
        self.array = np.array(values, dtype=np.float64, copy=True)


@dataclass
class _World:
    """Toy mechanics/local-CZM state; every scenario knob is read at call time."""

    d: _NumpyField
    z: _NumpyField
    z_accepted: _NumpyField
    strain: _NumpyField
    stress: _NumpyField
    cache_generation: _NumpyField
    target_d: np.ndarray | None = None
    residual_gain: float = 1.0
    residual_scale_value: float = 1.0
    mech_converged: bool = True
    mech_residual: float = 1.0e-8
    interface_passed: bool = True
    z_pair_value: float = 0.5  # < K_CAP: cap inactive by default
    z_other_value: float = 0.1
    mechanical_mode: str = "linear"
    install_calls: int = 0
    mech_calls: int = 0
    #: Discrete contact/loading branch state hashed by ``branch_signature_from_state``.
    branch: tuple[int, ...] = (0, 0, 0, 0, 0, 0)
    #: Purposes of every checkpoint the evaluator captured.
    checkpoint_calls: list[str] = field(default_factory=list)

    def fields(self) -> list[_NumpyField]:
        return [self.d, self.z, self.z_accepted, self.strain, self.stress, self.cache_generation]


def _build_world() -> _World:
    return _World(*(_NumpyField(np.zeros(N)) for _ in range(5)), _NumpyField(np.zeros(1)))


def _build_ops(world: _World) -> Chen21EvaluationOps:
    def install_bulk_damage(d_trial: np.ndarray) -> dict:
        world.install_calls += 1
        world.d.write(d_trial)
        world.cache_generation.write(world.cache_generation.read() + 1.0)
        return {"pair_voxels": int(PAIR_MASK.sum()), "install_call": world.install_calls}

    def mech_reequilibrate(step_idx: int, dt: float) -> dict:
        world.mech_calls += 1
        d = world.d.read()
        strain = 0.01 * (1.0 + d)
        world.strain.write(strain)
        world.stress.write((1.0 - 0.5 * d) * strain)
        z_trial = np.where(PAIR_MASK, world.z_pair_value, world.z_other_value)
        world.z.write(np.maximum(world.z_accepted.read(), z_trial))
        return {"converged": world.mech_converged, "mechanical_mode": world.mechanical_mode}

    def bulk_raw_residual(d: np.ndarray, drive: np.ndarray) -> np.ndarray:
        target = world.target_d if world.target_d is not None else d
        return world.residual_gain * (target - d)

    def common_certificate() -> dict:
        return {
            "mechanical": {
                "normalized_residual": world.mech_residual,
                "passed": bool(world.mech_residual <= 1.0e-6),
            },
            "interface": {"consistency": 1.0e-10, "passed": world.interface_passed},
        }

    def checkpoint_factory(purpose: str):
        world.checkpoint_calls.append(purpose)
        return NumericalCheckpoint(world.fields()).capture()

    return Chen21EvaluationOps(
        install_bulk_damage=install_bulk_damage,
        mech_reequilibrate=mech_reequilibrate,
        recover_drive=lambda: world.stress.read() ** 2,
        interface_damage_lattice=lambda *, accepted=False: (
            world.z_accepted.read() if accepted else world.z.read()
        ),
        bulk_raw_residual=bulk_raw_residual,
        bulk_residual_scale=lambda: world.residual_scale_value,
        common_certificate=common_certificate,
        cap_bounds=lambda d_acc, z, mask: build_cap_bounds(d_acc, z, mask, CapPolicy(k_cap=K_CAP)),
        natural_map=bulk_natural_map,
        mutable_state_fields=world.fields,
        branch_state=lambda: world.branch,
        pair_mask=PAIR_MASK,
        checkpoint_factory=checkpoint_factory,
    )


@pytest.fixture
def rig():
    world = _build_world()
    evaluator = Chen21BulkDamageEvaluator(_build_ops(world), step_idx=0, dt=1.0)
    anchor = PhysicalAnchor(
        d_accepted=np.zeros(N),
        z_accepted=world.z_accepted.read().copy(),
        lam_current=0.01,
        attempt_id="attempt-safeguard",
    )
    return world, evaluator, anchor


def _physical_gate(ev: CandidateEvaluation) -> bool:
    nat = ev.natural_map
    mech = ev.certificate["mechanical"]
    iface = ev.certificate["interface"]
    return bool(nat["max"] < 1.0e-5 and nat["rms"] < 1.0e-6 and mech["passed"] and iface["passed"])


@dataclass
class _FakeProposal:
    usable: bool
    reason: str = ""


class _FakeMixer:
    """Records every call; ``candidate`` is the trial the test wants proposed."""

    def __init__(self, *, usable: bool = True, reason: str = "", candidate=None):
        self.usable = usable
        self.reason = reason
        self.candidate = candidate
        self.observed: list[tuple[np.ndarray, np.ndarray]] = []
        self.proposed = 0
        self.accepted = 0
        self.discarded = 0
        self.window_resets = 0

    def observe(self, d_k: np.ndarray, d_p: np.ndarray) -> None:
        self.observed.append((np.array(d_k, copy=True), np.array(d_p, copy=True)))

    def propose(self):
        self.proposed += 1
        return _FakeProposal(usable=self.usable, reason=self.reason)

    def read_candidate(self) -> np.ndarray:
        return np.array(self.candidate, copy=True)

    def accept(self) -> None:
        self.accepted += 1

    def discard_latest_observation(self) -> None:
        self.discarded += 1

    def reset(self) -> None:
        self.window_resets += 1

    def ops(self) -> AndersonMixerOps:
        return AndersonMixerOps(
            observe=self.observe,
            propose=self.propose,
            read_candidate=self.read_candidate,
            accept=self.accept,
            discard_latest_observation=self.discard_latest_observation,
            reset=self.reset,
        )


class _CountingMixer(_FakeMixer):
    """``_FakeMixer`` plus a window count, so ``history_count`` is exercised."""

    def __init__(self, *, count=2, **kw):
        super().__init__(**kw)
        self.count = count

    def observe(self, d_k, d_p):
        super().observe(d_k, d_p)
        self.count += 1

    def discard_latest_observation(self):
        super().discard_latest_observation()
        self.count -= 1

    def reset(self):
        super().reset()
        self.count = 0

    def ops(self) -> AndersonMixerOps:
        base = super().ops()
        return AndersonMixerOps(
            observe=base.observe,
            propose=base.propose,
            read_candidate=base.read_candidate,
            accept=base.accept,
            discard_latest_observation=base.discard_latest_observation,
            reset=base.reset,
            history_count=lambda: self.count,
        )


class _NeverCalledMixer:
    """Any call is a test failure -- proves AA is never touched."""

    def _boom(self, *_args, **_kwargs):
        raise AssertionError("mixer must not be used on this path")

    def ops(self) -> AndersonMixerOps:
        return AndersonMixerOps(*(self._boom for _ in range(6)))


D_K = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
# Every component stays above the all-zero accepted lower bound after each
# scenario's largest subtraction, so no trial goes infeasible by accident.
D_P = np.array([0.30, 0.40, 0.25, 0.50, 0.25, 0.20])
D_AA_BETTER = D_P - 0.002


def _evaluate_p(
    world, evaluator, anchor, seed, *, target_d, mech_residual, d=None, capture_checkpoint=True
) -> CandidateEvaluation:
    world.target_d = target_d
    world.mech_residual = mech_residual
    world.z_pair_value = 0.5
    world.z_other_value = 0.1
    world.interface_passed = True
    world.mech_converged = True
    return evaluator.evaluate_at_bulk_damage(
        D_P if d is None else d,
        seed,
        anchor,
        target=0.01,
        candidate_id="P",
        capture_checkpoint=capture_checkpoint,
    )


def _failing_p(world, evaluator, anchor, seed, **kw) -> CandidateEvaluation:
    p_eval = _evaluate_p(
        world, evaluator, anchor, seed, target_d=D_P - 0.05, mech_residual=5.0e-3, **kw
    )
    assert not _physical_gate(p_eval)
    return p_eval


def _make_aa_better(world) -> None:
    """Retarget the world so an AA trial at ``D_AA_BETTER`` beats P on every scale."""
    world.target_d = D_AA_BETTER - 0.0005
    world.mech_residual = 5.0e-4


def _run(evaluator, mixer, p_eval, seed, anchor, **overrides):
    kwargs = {
        "enabled": True,
        "d_k": D_K,
        "d_P": D_P,
        "P_eval": p_eval,
        "phase_subproblem_converged": True,
        "bounds_stable": True,
        "evaluation_seed": seed,
        "physical_anchor": anchor,
        "target": 0.01,
        "candidate_id": "AA",
        "physical_gate": _physical_gate,
    }
    kwargs.update(overrides)
    return run_ordinary_pass_with_optional_acceleration(evaluator, mixer.ops(), **kwargs)


def _hand_built_eval(*, d, natural_map) -> CandidateEvaluation:
    size = len(d)

    class _Bounds:
        lower = np.zeros(size)
        upper = np.ones(size)
        active = np.zeros(size, dtype=bool)
        anchor_conflict = np.zeros(size, dtype=bool)

    return CandidateEvaluation(
        candidate_id="hand",
        d=np.asarray(d, dtype=np.float64),
        drive=np.zeros(size),
        bounds=_Bounds(),
        natural_map=natural_map,
        certificate={
            "mechanical": {"normalized_residual": 1.0e-8, "passed": True},
            "interface": {"passed": True},
        },
        mechanics_converged=True,
        install_diagnostics={},
        mechanics_diagnostics={},
        branch_signature="x",
        cap_signature="y",
        checkpoint=None,  # type: ignore[arg-type]
    )


# --- retention and commit --------------------------------------------------


def test_usable_aa_proposal_is_retained_with_one_lazy_checkpoint(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed, capture_checkpoint=False)
    assert p_eval.checkpoint is None
    world.checkpoint_calls.clear()
    _make_aa_better(world)
    mixer = _FakeMixer(usable=True, candidate=D_AA_BETTER)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor)

    assert outcome.retained == "AA"
    assert outcome.aa_attempted is True
    assert outcome.reason == "aa_strictly_better"
    assert len(mixer.observed) == 1
    assert np.array_equal(mixer.observed[0][0], D_K)
    assert np.array_equal(mixer.observed[0][1], D_P)
    assert mixer.accepted == 1
    assert mixer.discarded == 0
    assert np.array_equal(world.d.read(), D_AA_BETTER)
    assert outcome.aa_eval is not None
    assert np.array_equal(outcome.aa_eval.d, D_AA_BETTER)
    # Only P's checkpoint is captured, and only once a trial is certain to run.
    assert world.checkpoint_calls == ["p_checkpoint"]


def test_aa_trial_passing_full_gate_is_committed(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    d_aa = D_P.copy()
    world.target_d = d_aa  # zero residual: AA lands on its own fixed point
    world.mech_residual = 1.0e-8
    mixer = _FakeMixer(usable=True, candidate=d_aa)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor)

    assert outcome.retained == "AA"
    assert outcome.committed is True
    assert outcome.reason == "aa_passes_physical_gate"
    assert mixer.accepted == 1


def test_forced_rejection_restores_p_counts_the_trial_and_continuation_commits(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    p_d_snapshot = p_eval.d.copy()
    counts_before = (evaluator.mechanics_evaluations, evaluator.installs_performed)

    d_aa = D_P + 0.3  # pushed away from any fixed point
    world.target_d = d_aa - 0.20
    world.mech_residual = 2.0e-2
    mixer = _FakeMixer(usable=True, candidate=d_aa)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor)

    assert outcome.retained == "P"
    assert outcome.committed is False
    assert outcome.reason == "aa_not_better"
    assert outcome.aa_attempted is True
    assert mixer.accepted == 0
    assert mixer.discarded == 1
    assert np.array_equal(world.d.read(), p_d_snapshot)
    # The rejected trial still costs one mechanics call and one install.
    assert evaluator.mechanics_evaluations == counts_before[0] + 1
    assert evaluator.installs_performed == counts_before[1] + 1

    # The restored P is a valid seed for the next ordinary pass.
    seed2 = evaluator.snapshot_numerical_state()
    d_p2 = p_d_snapshot + 0.01
    p2_eval = _evaluate_p(
        world, evaluator, anchor, seed2, target_d=d_p2, mech_residual=1.0e-8, d=d_p2
    )
    outcome2 = _run(
        evaluator,
        _NeverCalledMixer(),
        p2_eval,
        seed2,
        anchor,
        d_k=p_d_snapshot,
        d_P=d_p2,
        target=0.02,
    )
    assert outcome2.retained == "P"
    assert outcome2.committed is True
    assert outcome2.reason == "ordinary_passes_physical_gate"


# --- hard gates --------------------------------------------------------------


@pytest.mark.parametrize(
    "break_gate,expected_reason",
    [
        ("mech_converged", "mechanically_unconverged"),
        ("interface_passed", "interface_inconsistent"),
    ],
)
def test_hard_gate_violation_is_never_retained(rig, break_gate, expected_reason):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    p_d_snapshot = p_eval.d.copy()
    world.target_d = D_AA_BETTER - 0.0001  # merit alone would look better than P
    world.mech_residual = 1.0e-9
    setattr(world, break_gate, False)
    mixer = _FakeMixer(usable=True, candidate=D_AA_BETTER)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor)

    assert outcome.retained == "P"
    assert outcome.committed is False
    assert outcome.reason == expected_reason
    assert mixer.accepted == 0
    assert mixer.discarded == 1
    assert np.array_equal(world.d.read(), p_d_snapshot)


def test_nonfinite_trial_is_rejected_by_hard_gates():
    ev = _hand_built_eval(d=[0.1, float("nan"), 0.2], natural_map={"max": 0.0, "rms": 0.0})
    assert candidate_hard_gates_ok(ev) == (False, "nonfinite")


def test_merit_scores_nonfinite_input_is_infinite():
    ev = _hand_built_eval(d=[0.0, 0.0], natural_map={"max": float("nan"), "rms": 0.0})
    assert merit_scores(ev) == (float("inf"), float("inf"))


# --- paths that never touch the mixer or capture a checkpoint ---------------


def test_baseline_physical_pass_skips_aa_entirely(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _evaluate_p(
        world, evaluator, anchor, seed, target_d=D_P, mech_residual=1.0e-8, capture_checkpoint=False
    )
    assert _physical_gate(p_eval)
    world.checkpoint_calls.clear()

    outcome = _run(evaluator, _NeverCalledMixer(), p_eval, seed, anchor)
    assert outcome.retained == "P"
    assert outcome.committed is True
    assert outcome.reason == "ordinary_passes_physical_gate"
    assert outcome.aa_attempted is False
    outcome_disabled = _run(evaluator, _NeverCalledMixer(), p_eval, seed, anchor, enabled=False)
    assert outcome_disabled.committed is True
    assert world.checkpoint_calls == []


def test_anderson_disabled_never_touches_mixer_even_when_p_fails(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed, capture_checkpoint=False)
    world.checkpoint_calls.clear()

    outcome = _run(evaluator, _NeverCalledMixer(), p_eval, seed, anchor, enabled=False)

    assert outcome.retained == "P"
    assert outcome.committed is False
    assert outcome.reason == "anderson_disabled"
    assert outcome.aa_attempted is False
    assert world.checkpoint_calls == []


def test_unusable_proposal_costs_nothing_extra(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed, capture_checkpoint=False)
    counts_before = (evaluator.mechanics_evaluations, evaluator.installs_performed)
    world.checkpoint_calls.clear()
    mixer = _FakeMixer(usable=False, reason="rank_deficient")

    outcome = _run(evaluator, mixer, p_eval, seed, anchor)

    assert outcome.retained == "P"
    assert outcome.reason == "proposal_unusable:rank_deficient"
    assert outcome.aa_attempted is False
    assert (evaluator.mechanics_evaluations, evaluator.installs_performed) == counts_before
    assert (mixer.proposed, mixer.accepted, mixer.discarded) == (1, 0, 0)
    assert world.checkpoint_calls == []
    # A mixer seam without ``history_count`` reports None, not 0.
    assert outcome.history_action == "observe"
    assert outcome.history_count is None


# --- cap regime --------------------------------------------------------------


def test_manufactured_cap_transition_falls_back_without_new_lower_bound(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    assert not bool(np.any(p_eval.bounds.active))
    p_d_snapshot = p_eval.d.copy()
    anchor_digest_before = anchor.digest()
    # Better on merit, but the pair-voxel interface damage crosses k_cap.
    _make_aa_better(world)
    world.z_pair_value = 0.9995
    mixer = _FakeMixer(usable=True, candidate=D_AA_BETTER)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor)

    assert outcome.retained == "P"
    assert outcome.committed is False
    assert outcome.reason == "cap_regime_change"
    assert outcome.aa_eval is not None
    assert bool(np.any(outcome.aa_eval.bounds.active))
    assert cap_regime_changed(p_eval, outcome.aa_eval)
    assert mixer.accepted == 0
    assert mixer.discarded == 1
    assert np.array_equal(world.d.read(), p_d_snapshot)
    assert anchor.digest() == anchor_digest_before
    assert np.array_equal(anchor.d_accepted, np.zeros(N))


def test_aa_observation_eligible_requires_stable_bounds_and_converged_phase(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    assert aa_observation_eligible(p_eval, phase_subproblem_converged=True, bounds_stable=True)[0]
    assert aa_observation_eligible(
        p_eval, phase_subproblem_converged=False, bounds_stable=True
    ) == (False, "phase_subproblem_unconverged")
    assert aa_observation_eligible(
        p_eval, phase_subproblem_converged=True, bounds_stable=False
    ) == (False, "cap_regime_unstable")


def test_decide_aa_trial_requires_strict_improvement_on_both_scales(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    # Smaller Psi than P but nearly the same natural-map max.
    d_aa = D_P - 0.049
    world.target_d = d_aa
    world.mech_residual = 1.0e-9
    aa_eval = evaluator.evaluate_at_bulk_damage(
        d_aa, seed, anchor, target=0.01, candidate_id="mixed"
    )
    decision = decide_aa_trial(p_eval, aa_eval, physical_gate=_physical_gate)
    e_b_p, psi_p = merit_scores(p_eval)
    e_b_a, psi_a = merit_scores(aa_eval)
    strictly_better = psi_a < psi_p and e_b_a <= e_b_p
    assert (decision.retained == "AA" and not decision.committed) == (
        strictly_better and not _physical_gate(aa_eval)
    )


# --- window history ----------------------------------------------------------


def test_a_retained_cap_transition_prunes_the_window(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    mixer = _CountingMixer(count=3, usable=True, candidate=D_AA_BETTER)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor, bounds_stable=False)

    assert outcome.retained == "P" and outcome.aa_attempted is False
    assert outcome.eligibility_reason == "cap_regime_unstable"
    assert outcome.history_action == "reset:cap_regime_transition"
    assert mixer.window_resets == 1
    assert mixer.discarded == 0 and mixer.observed == [] and mixer.proposed == 0
    assert outcome.observation_added is False
    assert outcome.history_count == 0


def test_a_cap_transition_prunes_even_when_another_gate_also_fails(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    mixer = _CountingMixer(count=3, usable=True, candidate=D_AA_BETTER)

    outcome = _run(
        evaluator,
        mixer,
        p_eval,
        seed,
        anchor,
        bounds_stable=False,
        phase_subproblem_converged=False,
    )

    assert outcome.eligibility_reason == "phase_subproblem_unconverged"
    assert outcome.history_action == "reset:cap_regime_transition"
    assert mixer.window_resets == 1


def test_temporary_ineligibility_keeps_the_window_and_captures_nothing(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed, capture_checkpoint=False)
    world.checkpoint_calls.clear()
    mixer = _CountingMixer(count=3, usable=True, candidate=D_AA_BETTER)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor, phase_subproblem_converged=False)

    assert outcome.eligibility_reason == "phase_subproblem_unconverged"
    assert outcome.history_action == "none"
    assert mixer.window_resets == 0 and mixer.observed == []
    assert outcome.history_count == 3
    assert world.checkpoint_calls == []


def test_every_exit_reports_its_history_action_and_p_merit(rig):
    world, evaluator, anchor = rig

    # unusable proposal: observed, nothing else
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    e_b_p, psi_p = merit_scores(p_eval)
    out = _run(
        evaluator,
        _CountingMixer(count=0, usable=False, reason="empty_window"),
        p_eval,
        seed,
        anchor,
    )
    assert out.history_action == "observe" and out.observation_added is True
    assert out.history_count == 1
    assert out.e_bulk_baseline == pytest.approx(e_b_p)
    assert out.psi_baseline == pytest.approx(psi_p)

    # retained AA: observe + accept, and the decision carries AA's merit
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    _make_aa_better(world)
    out = _run(evaluator, _CountingMixer(count=2, candidate=D_AA_BETTER), p_eval, seed, anchor)
    assert out.retained == "AA"
    assert out.history_action == "observe+accept" and out.history_count == 3
    assert out.decision is not None
    assert out.e_bulk_baseline == out.decision.e_bulk_baseline
    assert out.psi_baseline == out.decision.psi_baseline
    assert math.isfinite(out.decision.psi_aa) and out.decision.psi_aa < out.psi_baseline

    # rejected AA: observe + discard_latest, net window unchanged
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    world.target_d = D_P + 0.5
    world.mech_residual = 5.0e-2
    out = _run(evaluator, _CountingMixer(count=2, candidate=D_P + 0.3), p_eval, seed, anchor)
    assert out.retained == "P" and out.aa_attempted is True
    assert out.history_action == "observe+discard_latest" and out.history_count == 2

    for action in ("none", "observe", "observe+accept", "observe+discard_latest"):
        assert action in HISTORY_ACTIONS


def test_clipping_change_norm_rides_the_proposal_diagnostics(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)

    class _Proposal:
        usable = False
        reason = "rank_deficient"
        rank = 1
        depth_used = 2
        projection_magnitude = 0.25
        clipping_change_norm = 0.125
        conditioning = float("nan")

    class _Mixer(_FakeMixer):
        def propose(self):
            return _Proposal()

    diag = _run(evaluator, _Mixer(), p_eval, seed, anchor).proposal_diagnostics
    assert diag["projection_magnitude"] == 0.25
    assert diag["clipping_change_norm"] == 0.125
    assert diag["conditioning"] is None, "nan collapses to None for JSON"
    assert np.isfinite(diag["depth_used"])


# --- branch guard ------------------------------------------------------------


def test_branch_signature_is_stable_and_discriminating():
    a = branch_signature_from_state(np.array([0, 1, 2, 3], dtype=np.int8))
    assert a == branch_signature_from_state([0, 1, 2, 3])
    assert a != branch_signature_from_state([0, 1, 2, 2])
    assert a != branch_signature_from_state([0, 1, 2, 3, 0]), "shape must matter"
    assert branch_signature_from_state(np.zeros(0, dtype=np.int8))


def test_a_trial_on_another_branch_is_rejected(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    _make_aa_better(world)  # AA would win on merit ...
    world.branch = (1, 0, 0, 0, 0, 0)  # ... but it switched contact state
    mixer = _FakeMixer(usable=True, candidate=D_AA_BETTER)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor)

    assert outcome.retained == "P"
    assert outcome.aa_attempted is True, "the trial must still be evaluated and costed"
    assert outcome.decision is not None
    assert outcome.decision.reason == "branch_incompatible"
    assert mixer.accepted == 0
    assert mixer.discarded == 1, "one observation dropped, not the whole window"
    assert mixer.window_resets == 0


def test_an_ordinary_branch_transition_prunes_the_window_and_skips_aa(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    stale = branch_signature_from_state((9, 9, 9, 9, 9, 9))
    mixer = _FakeMixer(usable=True, candidate=D_AA_BETTER)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor, previous_branch=stale)

    assert outcome.retained == "P"
    assert outcome.committed is False
    assert outcome.reason == "branch_transition"
    assert outcome.aa_attempted is False, "no trial may be paid for across a transition"
    assert mixer.window_resets == 1, "the whole window is invalid, not the newest pair"
    assert mixer.discarded == 0
    assert mixer.proposed == 0
    assert mixer.observed == []


def test_a_matching_previous_branch_does_not_prune(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    _make_aa_better(world)
    mixer = _FakeMixer(usable=True, candidate=D_AA_BETTER)

    outcome = _run(evaluator, mixer, p_eval, seed, anchor, previous_branch=p_eval.branch_signature)

    assert outcome.retained == "AA"
    assert mixer.window_resets == 0


def test_the_branch_transition_check_precedes_eligibility(rig):
    world, evaluator, anchor = rig
    seed = evaluator.snapshot_numerical_state()
    p_eval = _failing_p(world, evaluator, anchor, seed)
    mixer = _FakeMixer(usable=False, reason="rank_deficient")

    outcome = _run(
        evaluator,
        mixer,
        p_eval,
        seed,
        anchor,
        previous_branch=branch_signature_from_state((7,) * 6),
    )

    assert outcome.reason == "branch_transition"
    assert outcome.proposal_usable is None, "the mixer must not even be consulted"
    assert mixer.proposed == 0
