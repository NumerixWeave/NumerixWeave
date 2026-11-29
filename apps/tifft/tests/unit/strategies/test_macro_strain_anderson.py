"""``AndersonCoupledController`` inside ``MacroStrainStrategy``: the safeguarded Anderson
state machine of the coupled damage iteration (mixing math stays in tisolvers).

The enabled plain-fallback schedule (warmup / unusable window ⇒ always Picard)
performs extra baseline evaluations versus the disabled path; that difference
is the evaluation schedule, not Anderson mixing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import DamageSolverConfig, PhiSolverConfig
from tifft.Sim_managers.strategies import MacroStrainStrategy
from tifft.Sim_managers.strategies.anderson_controller import (
    AndersonCoupledController,
    _proposal_unusable_resets_window,
    common_state_accepted,
    coupled_merit,
    evaluation_eligible,
    intermediate_eligible,
    trial_accepts,
)
from tisolvers.nonlinear import AndersonMixer
from tisolvers.utils.layout import Layout


class _Rejected(RuntimeError):
    """Driver-owned load rejection, matching the substep controller seam."""


class _PFF:
    def __init__(self, phi_step: float, certificates: list[float] | None = None) -> None:
        self.phi_step = float(phi_step)
        self.certificates = list(certificates or [1.0])
        self.solve_calls = 0
        self.evaluate_calls = 0

    def solve(self, *, stress, strain, phi, phi_prev):
        self.solve_calls += 1
        np.add(phi, self.phi_step, out=phi)
        np.maximum(phi, phi_prev, out=phi)
        np.minimum(phi, 1.0, out=phi)
        kkt = self.certificates[min(self.solve_calls - 1, len(self.certificates) - 1)]
        return {
            "converged": True,
            "iterations": 4,
            "operator_applications": 4,
            "stop_reason": "atol_state",
            "kkt_start_over_a0": kkt,
            "kkt_converged_at_start": False,
        }

    def evaluate_kkt(self, *, stress, strain, phi, phi_prev):
        self.evaluate_calls += 1
        d = np.asarray(phi)
        kkt = float(np.max(np.abs(d - 0.2)))
        return {
            "kkt_over_a0": kkt,
            "kkt_l2_over_a0": kkt,
            "kkt_rms_over_a0": kkt,
            "bounded_solves": 0,
            "relinearisations": 1,
            "iterations": 0,
            "kkt_converged_at_start": kkt < 1e-6,
        }


class _Tx:
    def __init__(self, *arrays: np.ndarray) -> None:
        self._arrays = arrays
        self._snap: list[np.ndarray] | None = None
        self.begins = 0
        self.rollbacks = 0
        self.commits = 0

    def begin(self) -> None:
        assert self._snap is None
        self._snap = [a.copy() for a in self._arrays]
        self.begins += 1

    def rollback(self) -> None:
        assert self._snap is not None
        for array, snap in zip(self._arrays, self._snap, strict=True):
            np.copyto(array, snap)
        self._snap = None
        self.rollbacks += 1

    def commit(self) -> None:
        assert self._snap is not None
        self._snap = None
        self.commits += 1


@dataclass
class _Proposal:
    usable: bool
    reason: str = ""
    rank: int = 1
    conditioning: float = 1.0
    regularization: float = 0.0
    coefficient_norm: float = 0.0
    projection_magnitude: float = 0.0
    depth_used: int = 0


class FakeMixer:
    """Mixer double matching the frozen tisolvers AndersonMixer lifecycle."""

    def __init__(
        self,
        *,
        usable: bool = True,
        reason: str = "warmup",
        candidate: np.ndarray | None = None,
        unusable_once: bool = False,
    ) -> None:
        self.usable = usable
        self.reason = reason
        self.candidate = candidate
        self.unusable_once = unusable_once
        self.observes: list[tuple[np.ndarray, np.ndarray]] = []
        self.propose_calls = 0
        self.accepts = 0
        self.rejects = 0
        self.discards = 0
        self.discard_sizes: list[int] = []
        self.resets = 0
        self.window: list[Any] = []
        self._candidate_fields: list[np.ndarray] = []

    def observe(self, d_k, d_P) -> None:
        dk = np.asarray(d_k[0]).copy()
        dp = np.asarray(d_P[0]).copy()
        self.observes.append((dk, dp))
        self.window.append((dk, dp))

    def propose(self, lower, upper=1.0) -> _Proposal:
        self.propose_calls += 1
        if self.unusable_once:
            self.unusable_once = False
            return _Proposal(usable=False, reason=self.reason, rank=0)
        if not self.usable or not self.window:
            return _Proposal(usable=False, reason=self.reason, rank=0)
        lb = np.asarray(lower[0])
        cand = (
            np.asarray(self.candidate, dtype=np.float64)
            if self.candidate is not None
            else np.asarray(self.observes[-1][1])
        )
        cand = np.clip(cand, lb, float(upper))
        self._candidate_fields = [cand.copy()]
        return _Proposal(usable=True, rank=1, depth_used=len(self.window))

    def candidate_fields(self) -> list[np.ndarray]:
        return self._candidate_fields

    def accept(self) -> None:
        self.accepts += 1

    def reject(self) -> None:
        self.rejects += 1
        self.window.clear()

    def discard_latest_observation(self) -> None:
        self.discards += 1
        if self.window:
            self.window.pop()
        self.discard_sizes.append(len(self.window))

    def reset(self) -> None:
        self.resets += 1
        self.window.clear()

    def memory_bytes(self) -> int:
        return 64


class _ArrayAndersonAdapter:
    """Drive the real field-based mixer from the NumPy controller fixture."""

    def __init__(self, n: int) -> None:
        layout = Layout(ndim=1, dims=(n,), kind="scalar")
        self._mixer = AndersonMixer(
            [layout], dtype=ti.f64, depth=3, beta=1.0, warmup=1, name="controller_linear"
        )
        self._d = ti.field(ti.f64, shape=(n,))
        self._p = ti.field(ti.f64, shape=(n,))
        self._lower = ti.field(ti.f64, shape=(n,))

    def observe(self, d_k, d_p) -> None:
        self._d.from_numpy(np.asarray(d_k[0], dtype=np.float64))
        self._p.from_numpy(np.asarray(d_p[0], dtype=np.float64))
        self._mixer.observe([self._d], [self._p])

    def propose(self, lower, upper=1.0):
        self._lower.from_numpy(np.asarray(lower[0], dtype=np.float64))
        return self._mixer.propose([self._lower], upper)

    def candidate_fields(self):
        return [self._mixer.candidate_fields()[0].to_numpy()]

    def accept(self) -> None:
        self._mixer.accept()

    def discard_latest_observation(self) -> None:
        self._mixer.discard_latest_observation()

    def reset(self) -> None:
        self._mixer.reset()

    def memory_bytes(self) -> int:
        return self._mixer.memory_bytes()


@dataclass
class _World:
    phi: np.ndarray
    phi_prev: np.ndarray
    history: np.ndarray
    contact: np.ndarray
    stiffness: np.ndarray
    latch: np.ndarray
    pff: _PFF
    mixer: FakeMixer
    mech_step_calls: int = 0
    mech_reeq_calls: int = 0
    evaluate_calls: int = 0
    evaluate_log: list[dict[str, Any]] = field(default_factory=list)
    ckpt: dict[str, np.ndarray] | None = None
    d_k: np.ndarray | None = None
    residual_threshold: float = 1e-8
    force_contact_on_high: bool = False
    force_nonfinite: bool = False
    force_latch_on_eval: int | None = None
    force_mech_fail_on_eval: int | None = None
    k_inf_override: dict[str, float] = field(default_factory=dict)
    scripted_k_inf: list[float] | None = None

    def snapshot_damage(self):
        self.d_k = self.phi.copy()
        return [self.d_k]

    def live_damage(self):
        return [self.phi]

    def lower_bounds(self):
        return [self.phi_prev]

    def install(self, fields) -> None:
        np.copyto(self.phi, np.clip(np.asarray(fields[0]), self.phi_prev, 1.0))

    def begin_ckpt(self) -> None:
        assert self.ckpt is None
        self.ckpt = {
            "phi": self.phi.copy(),
            "history": self.history.copy(),
            "contact": self.contact.copy(),
            "stiffness": self.stiffness.copy(),
            "latch": self.latch.copy(),
        }

    def restore_ckpt(self) -> None:
        assert self.ckpt is not None
        np.copyto(self.phi, self.ckpt["phi"])
        np.copyto(self.history, self.ckpt["history"])
        np.copyto(self.contact, self.ckpt["contact"])
        np.copyto(self.stiffness, self.ckpt["stiffness"])
        np.copyto(self.latch, self.ckpt["latch"])
        self.ckpt = None

    def discard_ckpt(self) -> None:
        assert self.ckpt is not None
        self.ckpt = None

    def abandon_ckpt(self) -> None:
        if self.ckpt is not None:
            self.restore_ckpt()

    def evaluate(self, step_idx, dt, *, apply_load, applied_strain=None, pff_subsolver=None):
        self.evaluate_calls += 1
        if apply_load:
            self.mech_step_calls += 1
        else:
            self.mech_reeq_calls += 1
        mech_ok = True
        if self.force_mech_fail_on_eval == self.evaluate_calls:
            mech_ok = False
        if self.force_latch_on_eval == self.evaluate_calls:
            self.latch[...] = 1
        # Candidate evaluation may raise history / latch / contact / stiffness.
        trial = self.ckpt is not None
        if trial:
            self.history[...] = np.maximum(self.history, 0.4)
            self.latch[...] = 1
            self.stiffness[...] = 2.0
            if self.force_contact_on_high and float(np.max(self.phi)) > 0.7:
                self.contact[...] = 1
        k_inf = float(np.max(np.abs(self.phi - 0.15)))
        if self.scripted_k_inf is not None:
            idx = min(self.evaluate_calls - 1, len(self.scripted_k_inf) - 1)
            k_inf = float(self.scripted_k_inf[idx])
        if self.k_inf_override:
            key = "trial" if trial else f"eval{self.evaluate_calls}"
            if key in self.k_inf_override:
                k_inf = float(self.k_inf_override[key])
        finite = True
        if self.force_nonfinite and trial:
            k_inf = float("nan")
            finite = False
        contact_flips = int(np.max(self.contact))
        bounds_ok = bool(
            np.all(self.phi >= self.phi_prev - 1e-15) and np.all(self.phi <= 1.0 + 1e-15)
        )
        certificate = {
            "evaluated": True,
            "converged": mech_ok and finite,
            "final_true_residual": 0.0 if mech_ok else 1.0,
            "residual_threshold": self.residual_threshold,
        }
        eligible = bool(
            mech_ok
            and certificate["converged"]
            and bounds_ok
            and finite
            and contact_flips == 0
            and np.isfinite(k_inf)
        )
        ev = {
            "eligible": eligible,
            "k_inf": k_inf,
            "channels": {
                "primary": {
                    "kkt_over_a0": k_inf,
                    "kkt_rms_over_a0": k_inf,
                    "kkt_converged_at_start": k_inf < 1e-6,
                    "bounded_solves": 0,
                    "relinearisations": 1,
                }
            },
            "mechanical": certificate,
            "mechanical_residual_threshold": self.residual_threshold,
            "coupled_state_changes": {
                "contact_flips": contact_flips,
                "a1_changes": 0,
                "gc_scale_changes": 0,
                "nonfinite_count": 0 if finite else 1,
            },
            "contact_flips": contact_flips,
            "nonfinite_count": 0 if finite else 1,
            "a1_changes": 0,
            "gc_scale_changes": 0,
            "bounds_ok": bounds_ok,
            "finite": finite,
            "mechanics_converged": mech_ok,
            "mech": {
                "converged": mech_ok,
                "operator_applications": 2,
                "residual_threshold": self.residual_threshold,
            },
            "initiation_locked": int(np.max(self.latch)),
            "apply_load": bool(apply_load),
            "phase_operator_applications": 1,
            "ffts": 2,
        }
        self.evaluate_log.append(
            {
                "phi": self.phi.copy(),
                "history": self.history.copy(),
                "k_inf": k_inf,
                "threshold": self.residual_threshold,
                "trial": trial,
            }
        )
        return ev


class _CfgProxy:
    def __init__(self, inner: DamageSolverConfig, anderson: Any) -> None:
        self._inner = inner
        self.anderson = anderson

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _anderson_block(**over) -> SimpleNamespace:
    payload = {
        "enabled": True,
        "depth": 3,
        "beta": 1.0,
        "warmup": 1,
        "rank_tol": None,
        "regularizer": 0.0,
        "max_evaluations": 20,
    }
    payload.update(over)
    return SimpleNamespace(**payload)


def _world(*, mixer=None, phi_step=0.25, **evaluate_over) -> tuple[_World, _Tx]:
    phi = np.zeros(4)
    phi_prev = np.zeros(4)
    history = np.zeros(4)
    contact = np.zeros(4, dtype=int)
    stiffness = np.ones(4)
    latch = np.zeros(4, dtype=int)
    tx = _Tx(phi, phi_prev, history, contact, stiffness, latch)
    world = _World(
        phi=phi,
        phi_prev=phi_prev,
        history=history,
        contact=contact,
        stiffness=stiffness,
        latch=latch,
        pff=_PFF(phi_step),
        mixer=mixer or FakeMixer(usable=False, reason="warmup"),
        **evaluate_over,
    )
    return world, tx


def _strategy(world: _World, tx: _Tx, *, anderson=True, accept_fn=None, **cfg_over):
    inner = DamageSolverConfig(
        phi_solver=PhiSolverConfig(type="fista"),
        stagger_phi_tol=1e-3,
        kkt_tol=1e-6,
        max_stagger=int(cfg_over.pop("max_stagger", 4)),
        **cfg_over,
    )
    cfg = _CfgProxy(inner, _anderson_block() if anderson else None)
    controller = None
    if anderson:
        controller = AndersonCoupledController(
            mixer=world.mixer,
            evaluate_at_damage=world.evaluate,
            begin_candidate_checkpoint=world.begin_ckpt,
            restore_candidate_checkpoint=world.restore_ckpt,
            discard_candidate_checkpoint=world.discard_ckpt,
            abandon_candidate_checkpoint=world.abandon_ckpt,
            snapshot_damage=world.snapshot_damage,
            live_damage=world.live_damage,
            lower_bounds=world.lower_bounds,
            install_damage=world.install,
            max_evaluations=20,
            memory_report={"mixer_bytes": 64},
        )
    return MacroStrainStrategy(
        analysis_type="quasi_static",
        damage_model="phase_field",
        n_steps=1,
        loading_fn=lambda k: np.eye(3) * 1e-3,
        mech_step=lambda i, e, dt: {"converged": True, "operator_applications": 3},
        mech_reequilibrate=lambda i, dt: {"converged": True, "operator_applications": 3},
        pff_subsolver=world.pff,
        pff_state_provider=lambda i: {
            "stress": None,
            "strain": np.zeros((2, 3, 3)),
            "phi": world.phi,
            "phi_prev": world.phi_prev,
        },
        damage_solver_config=cfg,
        snapshot_damage_prev_fn=lambda: np.copyto(world.phi_prev, world.phi),
        begin_load_step_fn=tx.begin,
        rollback_load_step_fn=tx.rollback,
        commit_load_step_fn=tx.commit,
        step_accept_fn=accept_fn,
        collect_stagger_diagnostics=True,
        mark_coupled_state_fn=lambda: None,
        coupled_state_changes_fn=lambda: {"contact_flips": 0, "consistent": True},
        mechanical_certificate_fn=lambda: {
            "converged": True,
            "evaluated": True,
            "residual_threshold": world.residual_threshold,
        },
        anderson_controller=controller,
    )


def test_disabled_path_does_not_call_evaluate_when_controller_absent():
    world, tx = _world(phi_step=1e-9)
    inner = DamageSolverConfig(
        phi_solver=PhiSolverConfig(type="fista"),
        max_stagger=3,
        stagger_phi_tol=1e-3,
    )
    strategy = MacroStrainStrategy(
        damage_model="phase_field",
        n_steps=1,
        loading_fn=lambda k: np.eye(3) * 1e-3,
        mech_step=lambda i, e, dt: {"converged": True},
        mech_reequilibrate=lambda i, dt: {"converged": True},
        pff_subsolver=world.pff,
        pff_state_provider=lambda i: {
            "stress": None,
            "strain": np.zeros((2, 3, 3)),
            "phi": world.phi,
            "phi_prev": world.phi_prev,
        },
        damage_solver_config=inner,
        snapshot_damage_prev_fn=lambda: np.copyto(world.phi_prev, world.phi),
        begin_load_step_fn=tx.begin,
        rollback_load_step_fn=tx.rollback,
        commit_load_step_fn=tx.commit,
    )
    list(strategy.execute())
    assert world.evaluate_calls == 0
    assert world.pff.evaluate_calls == 0


def test_enabled_warmup_schedule_differs_from_disabled_without_mixing():
    """Warm-up / unusable window always retains Picard; extra evals are the schedule."""
    disabled_world, disabled_tx = _world(phi_step=0.4)
    disabled = _strategy(disabled_world, disabled_tx, anderson=False)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(disabled.execute())

    enabled_world, enabled_tx = _world(phi_step=0.4, mixer=FakeMixer(usable=False, reason="warmup"))
    enabled = _strategy(enabled_world, enabled_tx, anderson=True)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(enabled.execute())

    assert enabled_world.mixer.accepts == 0
    assert enabled_world.evaluate_calls > 0
    assert disabled_world.evaluate_calls == 0
    assert enabled_world.pff.solve_calls == disabled_world.pff.solve_calls
    # The extra work is baseline evaluations of S_0 and each P_k, not AA trials.
    assert enabled_world.mixer.observes  # observe still records Picard pairs
    assert enabled_world.evaluate_log
    assert all(not rec["trial"] for rec in enabled_world.evaluate_log)


def test_live_observer_receives_unconverged_records_before_rollback():
    world, tx = _world(phi_step=0.4)
    strategy = _strategy(world, tx)
    strategy.collect_stagger_diagnostics = False
    records = []

    def observe(step, record):
        assert tx.rollbacks == 0
        records.append(record)

    strategy.stagger_progress_fn = observe
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert records
    assert all("anderson" in rec and "channels" in rec for rec in records)
    assert tx.rollbacks == 1


def test_aa_trial_with_larger_merit_discards_only_newest_pair():
    mixer = FakeMixer(usable=True, candidate=np.full(4, 0.9))
    world, tx = _world(mixer=mixer, phi_step=0.2)
    world.scripted_k_inf = [1.0, 0.4, 0.55]
    world.force_contact_on_high = False
    strategy = _strategy(world, tx)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert mixer.discards >= 1
    assert mixer.rejects == 0
    assert mixer.accepts == 0
    # Rejected trial must not remain as the live fallback.
    assert float(np.max(world.phi)) < 0.9
    assert world.ckpt is None


def test_ineligible_aa_does_not_spawn_extra_unbounded_solves():
    mixer = FakeMixer(usable=True, candidate=np.full(4, 0.85))
    world, tx = _world(mixer=mixer, phi_step=0.2, force_contact_on_high=True)
    world.scripted_k_inf = [1.0, 0.4, 0.1]
    strategy = _strategy(world, tx)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    # Contact-ineligible trial is rejected; Picard solves stay at the outer cap.
    assert mixer.discards >= 1
    assert world.pff.solve_calls == 4


def test_rejected_trial_restores_history_contact_stiffness_and_leaves_L():
    mixer = FakeMixer(usable=True, candidate=np.full(4, 0.8))
    world, tx = _world(mixer=mixer, phi_step=0.25, force_contact_on_high=True)
    world.scripted_k_inf = [1.0, 0.5, 0.2]
    lower_at_start = world.phi_prev.copy()
    strategy = _strategy(world, tx)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    # Lower bound is still the load-step-start snapshot (zeros).
    np.testing.assert_array_equal(world.phi_prev, lower_at_start)
    # Live fallback is Picard, not the rejected trial's history envelope.
    assert float(np.max(world.history)) == pytest.approx(0.0)
    assert int(np.max(world.contact)) == 0
    assert float(np.max(world.stiffness)) == pytest.approx(1.0)
    assert int(np.max(world.latch)) == 0


def test_reject_aa_then_reject_load_restores_pre_attempt_bounds_and_clears_window():
    mixer = FakeMixer(usable=True, candidate=np.full(4, 0.8))
    world, tx = _world(mixer=mixer, phi_step=0.25, force_contact_on_high=True)
    world.scripted_k_inf = [1.0, 0.5, 0.2]

    def reject(_idx, _diag):
        raise _Rejected("driver rejected the step")

    strategy = _strategy(world, tx, accept_fn=reject)
    with pytest.raises(_Rejected):
        list(strategy.execute())
    assert tx.rollbacks == 1 and tx.commits == 0
    np.testing.assert_array_equal(world.phi, 0.0)
    np.testing.assert_array_equal(world.phi_prev, 0.0)
    np.testing.assert_array_equal(world.history, 0.0)
    assert mixer.window == []
    assert mixer.resets >= 1


def test_mechanical_failure_does_not_commit():
    mixer = FakeMixer(usable=False, reason="warmup")
    world, tx = _world(mixer=mixer, force_mech_fail_on_eval=1)
    strategy = _strategy(world, tx)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert tx.commits == 0
    np.testing.assert_array_equal(world.phi, 0.0)


def test_nonfinite_certificate_does_not_commit_uncertified_candidate():
    mixer = FakeMixer(usable=True, candidate=np.full(4, 0.8))
    world, tx = _world(mixer=mixer, force_nonfinite=True)
    world.scripted_k_inf = [1.0, 0.4, float("nan")]
    strategy = _strategy(world, tx)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert mixer.accepts == 0
    assert tx.commits == 0 or float(np.max(world.phi)) < 0.8


def test_rank_failure_keeps_picard_and_clears_window():
    mixer = FakeMixer(usable=False, reason="rank_deficient")
    world, tx = _world(mixer=mixer, phi_step=0.3)
    strategy = _strategy(world, tx)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert mixer.accepts == 0
    assert mixer.resets >= 1
    assert mixer.window == []


def test_picard_ineligible_pass_skips_pair_without_clearing_older_window():
    mixer = FakeMixer(usable=False, reason="empty_window")
    world, tx = _world(mixer=mixer, phi_step=0.1)
    strategy = _strategy(world, tx, max_stagger=3)
    original = strategy.anderson_controller.evaluate_at_damage

    def evaluate(*args, **kwargs):
        ev = original(*args, **kwargs)
        if world.evaluate_calls == 3:  # S0, eligible P1, then ineligible P2
            ev["finite"] = False
            ev["eligible"] = False
            ev["nonfinite_count"] = 1
        return ev

    strategy.anderson_controller.evaluate_at_damage = evaluate
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())

    # Initial-attempt reset plus load-rollback reset only. The transient
    # ineligible pass does not erase the P1 pair, and P3 records a second pair.
    assert mixer.resets == 2
    assert len(mixer.observes) == 2


def test_slow_linear_map_converges_through_controller_in_about_fifteen_passes():
    """The repaired lifecycle exposes depth-3 AA to a rho=0.975 map."""
    n = 64
    rng = np.random.default_rng(7)
    spectrum = np.concatenate([[0.975, 0.6, 0.3], rng.uniform(0.0, 0.2, n - 3)])
    matrix = np.diag(spectrum)
    fixed = rng.uniform(0.2, 0.8, n)

    def fixed_point(x):
        return fixed + matrix @ (x - fixed)

    class _AffinePFF:
        def solve(self, *, stress, strain, phi, phi_prev):
            np.copyto(phi, np.clip(fixed_point(phi), phi_prev, 1.0))
            return {"converged": True, "iterations": 1, "operator_applications": 1}

    error = 0.05 * rng.random(n)
    error[0] = 0.15
    phi = fixed - error
    phi_prev = np.zeros(n)
    arrays = [
        phi,
        phi_prev,
        np.zeros(n),
        np.zeros(n, dtype=int),
        np.ones(n),
        np.zeros(n, dtype=int),
    ]
    world = _World(
        phi=arrays[0],
        phi_prev=arrays[1],
        history=arrays[2],
        contact=arrays[3],
        stiffness=arrays[4],
        latch=arrays[5],
        pff=_AffinePFF(),
        mixer=_ArrayAndersonAdapter(n),
    )
    strategy = _strategy(world, _Tx(*arrays), max_stagger=25)
    strategy.anderson_controller.max_evaluations = 60

    def evaluate(_step_idx, _dt, *, apply_load, **_kwargs):
        world.evaluate_calls += 1
        residual = fixed_point(world.phi) - world.phi
        k_inf = float(np.max(np.abs(residual)))
        rms = float(np.linalg.norm(residual) / np.sqrt(n))
        certificate = {
            "evaluated": True,
            "converged": True,
            "final_true_residual": 0.0,
            "residual_threshold": world.residual_threshold,
        }
        return {
            "eligible": True,
            "k_inf": k_inf,
            "channels": {"primary": {"kkt_over_a0": k_inf, "kkt_rms_over_a0": rms}},
            "mechanical": certificate,
            "coupled_state_changes": {"contact_flips": 0, "nonfinite_count": 0},
            "contact_flips": 0,
            "nonfinite_count": 0,
            "bounds_ok": True,
            "finite": True,
            "mechanics_converged": True,
            "mech": {"converged": True, "operator_applications": 1},
            "initiation_locked": 0,
            "apply_load": bool(apply_load),
        }

    strategy.anderson_controller.evaluate_at_damage = evaluate
    [result] = list(strategy.execute())
    pff = result.diagnostics["pff"]
    assert pff["stagger_converged"]
    assert pff["stagger_iterations"] <= 18
    assert pff["damage_kkt_over_a0"] < 1.0e-6


def test_budget_exhaustion_does_not_leave_checkpoint_blocking_retry():
    """S_0 + Picard consume the budget; AA must not open a nested checkpoint."""
    mixer = FakeMixer(usable=True, candidate=np.full(4, 0.8))
    world, tx = _world(mixer=mixer, phi_step=0.3)
    world.scripted_k_inf = [1.0, 0.5, 0.2]
    strategy = _strategy(world, tx)
    strategy.anderson_controller.max_evaluations = 2
    with pytest.raises(RuntimeError):
        list(strategy.execute())
    assert world.ckpt is None
    assert mixer.accepts == 0
    assert tx.commits == 0
    with pytest.raises(RuntimeError):
        list(strategy.execute())
    assert world.ckpt is None


def test_latch_transition_resets_before_propose():
    """A latch change on P_k must clear the window before mixing, not after."""
    mixer = FakeMixer(usable=True, candidate=np.full(4, 0.8))
    world, tx = _world(mixer=mixer, phi_step=0.25)
    world.force_latch_on_eval = 2
    world.scripted_k_inf = [1.0, 0.5]
    strategy = _strategy(world, tx, max_stagger=1)
    with pytest.raises(RuntimeError):
        list(strategy.execute())
    assert mixer.propose_calls == 0
    assert mixer.observes == []
    assert mixer.accepts == 0


def test_work_counters_include_phase_ops_and_ffts():
    mixer = FakeMixer(usable=False, reason="warmup")
    world, tx = _world(mixer=mixer, phi_step=0.3)
    strategy = _strategy(world, tx, max_stagger=1)
    with pytest.raises(RuntimeError):
        list(strategy.execute())
    c = strategy.anderson_controller.counters
    assert c.phase_operator_applications >= 6
    assert c.ffts >= 4
    assert c.mechanical_operator_applications >= 2


def test_each_certificate_belongs_to_its_damage_and_keeps_threshold():
    mixer = FakeMixer(usable=True, candidate=np.full(4, 0.9))
    world, tx = _world(mixer=mixer, phi_step=0.2)
    world.scripted_k_inf = [1.0, 0.4, 0.55]
    strategy = _strategy(world, tx)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert world.evaluate_log
    assert {rec["threshold"] for rec in world.evaluate_log} == {world.residual_threshold}


def test_observe_is_only_damage_and_bounds_hold():
    mixer = FakeMixer(usable=True, candidate=np.full(4, 1.2))
    world, tx = _world(mixer=mixer, phi_step=0.2)
    world.scripted_k_inf = [1.0, 0.4, 0.3]
    strategy = _strategy(world, tx)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert mixer.observes
    for d_k, d_p in mixer.observes:
        assert d_k.shape == world.phi.shape
        assert d_p.shape == world.phi.shape
    assert np.all(world.phi >= world.phi_prev)
    assert np.all(world.phi <= 1.0)


def test_unusable_propose_resets_only_rank_or_nonfinite_windows():
    """Warm-up and empty windows must keep retained pairs so mixing can start."""
    assert not _proposal_unusable_resets_window(_Proposal(usable=False, reason="warmup"))
    assert not _proposal_unusable_resets_window(_Proposal(usable=False, reason="empty_window"))
    assert not _proposal_unusable_resets_window(_Proposal(usable=False, reason="disabled"))
    assert not _proposal_unusable_resets_window(_Proposal(usable=True, reason="rank_deficient"))
    assert _proposal_unusable_resets_window(_Proposal(usable=False, reason="rank_deficient"))
    assert _proposal_unusable_resets_window(_Proposal(usable=False, reason="nonfinite"))
    assert _proposal_unusable_resets_window(_Proposal(usable=False, reason="zero_window"))


def test_default_evaluation_cap_when_max_evaluations_unset():
    world, tx = _world(mixer=FakeMixer(usable=False, reason="empty_window"))
    strategy = _strategy(world, tx)
    strategy.anderson_controller.max_evaluations = None
    strategy.damage_solver_config.anderson.max_evaluations = None
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert world.evaluate_calls > 0


def test_trial_accepts_requires_eligible_picard():
    base = {
        "mechanics_converged": True,
        "mechanical": {"evaluated": True, "converged": True},
        "bounds_ok": True,
        "finite": True,
        "contact_flips": 0,
        "k_inf": 0.4,
    }
    pk = {**base, "contact_flips": 3}
    aa = {**base, "k_inf": 0.1}
    assert not evaluation_eligible(pk)
    assert evaluation_eligible(aa)
    assert not trial_accepts(aa, pk)


def test_weighted_l2_merit_keeps_final_gate_and_fixed_comparison_scales():
    base = {
        "mechanics_converged": True,
        "bounds_ok": True,
        "finite": True,
        "contact_flips": 0,
        "k_inf": 2e-4,
        "mechanical": {
            "evaluated": True,
            "converged": False,
            "final_true_residual": 4e-5,
            "residual_threshold": 1e-6,
        },
    }
    better = {
        **base,
        "k_inf": 3e-4,
        "mechanical": {**base["mechanical"], "final_true_residual": 2e-5},
    }
    assert intermediate_eligible(base)
    assert not evaluation_eligible(base)
    assert coupled_merit(base, 1e-4, 1e-6) == pytest.approx(math.sqrt(40**2 + 2**2))
    assert trial_accepts(better, base, damage_scale=1e-4, mechanical_scale=1e-6)
    assert not common_state_accepted({**better, "k_inf": 0.0}, 1e-4)
    worse = {
        **base,
        "k_inf": 0.0,
        "mechanical": {
            **base["mechanical"],
            "final_true_residual": 8e-5,
            "residual_threshold": 1.0,
        },
    }
    assert not trial_accepts(worse, base, damage_scale=1e-4, mechanical_scale=1e-6)
    assert not trial_accepts(base, base, damage_scale=1e-4, mechanical_scale=1e-6)
    for value in (float("nan"), float("inf"), -1.0):
        invalid = {**base, "mechanical": {**base["mechanical"], "final_true_residual": value}}
        assert not intermediate_eligible(invalid)
    with pytest.raises(ValueError, match="finite and positive"):
        coupled_merit(base, 1e-4, 0.0)


def test_weighted_l2_merit_matches_mixer_channel_weights():
    base = {
        "mechanics_converged": True,
        "bounds_ok": True,
        "finite": True,
        "contact_flips": 0,
        "k_inf": 9.0,
        "channels": {
            "primary": {"kkt_rms_over_a0": 3.0},
            "fiber_m2": {"kkt_rms_over_a0": 4.0},
        },
        "mechanical": {
            "evaluated": True,
            "converged": False,
            "final_true_residual": 12.0,
        },
    }
    assert coupled_merit(base, 1.0, 1.0) == pytest.approx(13.0)


def test_post_history_disequilibrium_can_mix_but_cannot_commit():
    world, tx = _world(mixer=FakeMixer(usable=True), phi_step=0.02)
    original = world.evaluate

    def evaluate(*args, **kwargs):
        ev = original(*args, **kwargs)
        ev["mechanical"] = {
            **ev["mechanical"],
            "converged": False,
            "final_true_residual": 0.002 if world.ckpt is None else 0.001,
        }
        ev["eligible"] = False
        return ev

    world.evaluate = evaluate
    strategy = _strategy(world, tx)
    records = []
    strategy.stagger_progress_fn = lambda step, record: records.append(record)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert world.mixer.accepts > 0
    assert tx.commits == 0
    assert tx.rollbacks == 1
    assert world.ckpt is None
    assert len({r["merit_mechanical_scale"] for r in records}) == 1
    assert any(r["kind"] == "aa_accept" for r in records)


def test_failed_primary_solve_is_not_overwritten_by_evaluation():
    world, tx = _world(phi_step=0.4)
    strategy = _strategy(world, tx, max_stagger=1)
    world.pff.solve = lambda **kwargs: {
        "converged": False,
        "solver_converged": False,
        "iterations": 1500,
        "stop_reason": "maxiter",
        "line_search_failures": 1,
    }
    records = []
    strategy.stagger_progress_fn = lambda step, record: records.append(record)
    with pytest.raises(RuntimeError, match="did not converge"):
        list(strategy.execute())
    assert records[-1]["phase_inner_converged"] is False
    assert records[-1]["phase_iterations"] == 1500
    assert records[-1]["phase_stop_reason"] == "maxiter"
    assert records[-1]["primary_solve"]["line_search_failures"] == 1


def test_evaluation_only_primary_payload_does_not_claim_uncertified_success():
    from tifft.Sim_managers.strategies.anderson_controller import _pff_diag_from_evaluation

    diag = _pff_diag_from_evaluation(
        {
            "eligible": True,
            "channels": {
                "primary": {
                    "kkt_over_a0": 1.0,
                    "kkt_converged_at_start": False,
                }
            },
        }
    )
    assert diag["evaluation_only"]
    assert not diag["converged"]
    assert not diag["solver_converged"]
