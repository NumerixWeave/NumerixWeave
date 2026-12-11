"""``MacroStrainStrategy`` load-step loop: step emission, the PFF stagger gated by
``damage_enabled``, the KKT stagger criterion, coupled-state consistency, the Duvaut-Lions
viscous hooks, and pseudo-transient relaxation.

NumPy doubles stand in for the PFF sub-solver, mechanics and the load-step transaction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import (
    DamageSolverConfig,
    PhiSolverConfig,
    ViscosityConfig,
)
from tifft.Sim_managers.strategies import MacroStrainStrategy
from tifft.Sim_managers.strategies.base import StepResult

# ---------------------------------------------------------------------------
# Doubles
# ---------------------------------------------------------------------------


class _RecordingPFF:
    """PFF surrogate: ``phi += phi_step`` then ``phi = max(phi, phi_prev)`` per solve."""

    def __init__(self, phi_step: float) -> None:
        self.phi_step = float(phi_step)
        self.calls: list[dict] = []

    def solve(self, *, stress, strain, phi, phi_prev):
        self.calls.append({"stress": stress, "strain": strain, "phi_id": id(phi)})
        np.add(phi, self.phi_step, out=phi)
        np.maximum(phi, phi_prev, out=phi)
        return {"converged": True, "iterations": 1, "stop_reason": "test"}


class _RecordingMechStep:
    def __init__(self) -> None:
        self.calls: list[tuple[int, float]] = []

    def __call__(self, step_idx, applied_strain, dt) -> dict:
        self.calls.append((int(step_idx), float(np.linalg.norm(applied_strain))))
        return {"converged": True}


class _StateProvider:
    def __init__(self, phi: np.ndarray, phi_prev: np.ndarray) -> None:
        self._phi = phi
        self._phi_prev = phi_prev
        self._strain = np.zeros((2, 3, 3), dtype=np.float64)

    def __call__(self, step_idx: int) -> dict:
        return {
            "stress": f"stress@{step_idx}",
            "strain": self._strain,
            "phi": self._phi,
            "phi_prev": self._phi_prev,
        }


class _ArrayLoadTransaction:
    def __init__(self, *arrays: np.ndarray) -> None:
        self._arrays = arrays
        self._snapshot: list[np.ndarray] | None = None

    def begin(self) -> None:
        assert self._snapshot is None
        self._snapshot = [array.copy() for array in self._arrays]

    def rollback(self) -> None:
        assert self._snapshot is not None
        for array, snapshot in zip(self._arrays, self._snapshot, strict=True):
            np.copyto(array, snapshot)
        self._snapshot = None

    def commit(self) -> None:
        assert self._snapshot is not None
        self._snapshot = None


class _Log:
    """Ordered event log shared by the snapshot / viscous / relaxation hooks."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def snapshot(self, phi: np.ndarray, phi_prev: np.ndarray):
        def _snap() -> None:
            np.copyto(phi_prev, phi)  # re-anchor d_n <- d (and the box lower bound)
            self.events.append(("snapshot", None))

        return _snap

    def viscous_step(self):
        def _step(increment) -> dict:
            self.events.append(("viscous_step", np.array(increment, copy=True)))
            return {"dt": 0.1}

        return _step

    def relaxation(self, sequence: list[tuple[float, float]]):
        queue = list(sequence)

        def _relax() -> tuple[float, float]:
            value = queue.pop(0) if len(queue) > 1 else queue[0]
            self.events.append(("relaxation", value))
            return value

        return _relax

    def count(self, kind: str) -> int:
        return sum(1 for k, _ in self.events if k == kind)


def _cfg(
    *,
    max_stagger: int = 4,
    stagger_tol: float = 1e-4,
    stagger_norm: str = "both",
    viscosity: ViscosityConfig | None = None,
) -> DamageSolverConfig:
    return DamageSolverConfig(
        type="staggered_iteration",
        max_stagger=max_stagger,
        stagger_tol=stagger_tol,
        stagger_norm=stagger_norm,
        phi_solver=PhiSolverConfig(),
        viscosity=viscosity,
    )


def _run(
    *,
    cfg: DamageSolverConfig,
    n_steps: int = 1,
    phi_step: float = 0.0,
    log: _Log | None = None,
    relaxation_sequence: list[tuple[float, float]] | None = None,
    wire_viscous_step: bool = True,
    collect: bool = True,
    accept_records: list[dict] | None = None,
) -> tuple[list, _RecordingPFF, _RecordingMechStep]:
    n_voxels = 4
    phi = np.zeros(n_voxels, dtype=np.float64)
    phi_prev = np.zeros(n_voxels, dtype=np.float64)
    pff = _RecordingPFF(phi_step=phi_step)
    mech = _RecordingMechStep()
    transaction = _ArrayLoadTransaction(phi, phi_prev)
    hooks: dict[str, Any] = {}
    if log is not None:
        hooks["snapshot_damage_prev_fn"] = log.snapshot(phi, phi_prev)
        if wire_viscous_step:
            hooks["viscous_step_fn"] = log.viscous_step()
        if relaxation_sequence is not None:
            hooks["relaxation_increment_fn"] = log.relaxation(relaxation_sequence)
    if accept_records is not None:
        hooks["step_accept_fn"] = lambda step_idx, diag: accept_records.append(dict(diag))
    strategy = MacroStrainStrategy(
        damage_model="phase_field",
        n_steps=n_steps,
        loading_fn=lambda i: np.eye(3) * (1e-3 * (i + 1)),
        mech_step=mech,
        mech_reequilibrate=lambda step_idx, dt: mech(step_idx, np.zeros((3, 3)), dt),
        pff_subsolver=pff,
        pff_state_provider=_StateProvider(phi, phi_prev),
        damage_solver_config=cfg,
        begin_load_step_fn=transaction.begin,
        rollback_load_step_fn=transaction.rollback,
        commit_load_step_fn=transaction.commit,
        collect_stagger_diagnostics=collect,
        **hooks,
    )
    return list(strategy.execute()), pff, mech


# ---------------------------------------------------------------------------
# Step emission and PFF gating
# ---------------------------------------------------------------------------


def test_macro_strain_yields_step_result_per_step() -> None:
    n = 3
    results = list(
        MacroStrainStrategy(
            damage_model="none",
            n_steps=n,
            loading_fn=lambda i: np.zeros((3, 3)),
            mech_step=lambda i, eps, dt: {"converged": True},
            field_provider=lambda i: {"step": i},
            dt=0.5,
        ).execute()
    )
    assert len(results) == n
    assert all(isinstance(r, StepResult) for r in results)
    assert [r.step for r in results] == list(range(n))


def test_macro_strain_skips_pff_when_damage_disabled() -> None:
    pff = _RecordingPFF(phi_step=0.0)
    phi = np.zeros(4)
    list(
        MacroStrainStrategy(
            damage_model="none",
            n_steps=2,
            loading_fn=lambda i: np.zeros((3, 3)),
            mech_step=lambda i, eps, dt: {},
            pff_subsolver=pff,
            pff_state_provider=_StateProvider(phi, phi.copy()),
        ).execute()
    )
    assert pff.calls == []


# ---------------------------------------------------------------------------
# KKT stagger criterion
# ---------------------------------------------------------------------------


class _CertifyingPFF:
    """Moves phi by ``phi_step`` and reports a scripted per-pass certificate."""

    def __init__(self, phi_step: float, certificates: list[float]) -> None:
        self.phi_step = float(phi_step)
        self.certificates = list(certificates)
        self.calls = 0

    def solve(self, *, stress, strain, phi, phi_prev):
        kkt = self.certificates[min(self.calls, len(self.certificates) - 1)]
        self.calls += 1
        certified = kkt < 1e-6
        if not certified:
            np.add(phi, self.phi_step, out=phi)
            np.maximum(phi, phi_prev, out=phi)
        return {
            "converged": True,
            "iterations": 0 if certified else 5,
            "stop_reason": "kkt_converged" if certified else "atol_state",
            "kkt_start_over_a0": kkt,
            "kkt_converged_at_start": certified,
        }


def _kkt_strategy(
    pff, secondary=None, coupled=None, mark=None, **cfg_over
) -> tuple[MacroStrainStrategy, np.ndarray]:
    phi = np.zeros(4)
    phi_prev = np.zeros(4)
    tx = _ArrayLoadTransaction(phi, phi_prev)
    cfg = DamageSolverConfig(
        phi_solver=PhiSolverConfig(type="fista"),
        max_stagger=6,
        stagger_phi_tol=1e-3,
        **cfg_over,
    )
    strategy = MacroStrainStrategy(
        analysis_type="quasi_static",
        damage_model="phase_field",
        n_steps=1,
        loading_fn=lambda k: np.eye(3) * 1e-3,
        mech_step=lambda i, e, dt: {"converged": True},
        mech_reequilibrate=lambda i, dt: {"converged": True},
        pff_subsolver=pff,
        pff_state_provider=_StateProvider(phi, phi_prev),
        damage_solver_config=cfg,
        snapshot_damage_prev_fn=lambda: np.copyto(phi_prev, phi),
        begin_load_step_fn=tx.begin,
        rollback_load_step_fn=tx.rollback,
        commit_load_step_fn=tx.commit,
        secondary_damage_solve_fn=secondary,
        collect_stagger_diagnostics=True,
        mark_coupled_state_fn=mark,
        coupled_state_changes_fn=coupled,
    )
    return strategy, phi


def _kkt_run(strategy) -> dict[str, Any]:
    (result,) = list(strategy.execute())
    return result.diagnostics["pff"]


def test_converges_when_the_entry_state_is_certified_after_mechanics():
    # pass 1: not certified (moves), pass 2: certified (skipped) -> converged in 2
    pff = _CertifyingPFF(0.5, [1.0, 0.0])
    strategy, phi = _kkt_strategy(pff, kkt_tol=1e-6)
    diag = _kkt_run(strategy)
    assert pff.calls == 2
    assert diag["stagger_iterations"] == 2 and diag["stagger_converged"] is True
    assert diag["max_stagger_exhausted"] is False
    assert diag["stagger_criterion"] == "kkt"
    assert diag["damage_kkt_over_a0"] == 0.0 and diag["damage_kkt_converged"] is True
    hist = diag["stagger_history"]
    assert [h["damage_kkt_converged"] for h in hist] == [False, True]
    assert hist[0]["phase_kkt_start_over_a0"] == 1.0 and hist[1]["phase_kkt_converged_at_start"]
    np.testing.assert_array_equal(phi, 0.5)


def test_increment_test_alone_no_longer_converges_the_stagger():
    # the double moves phi by 1e-9 (passes stagger_phi_tol) but never certifies
    pff = _CertifyingPFF(1e-9, [1.0])
    strategy, _ = _kkt_strategy(pff, kkt_tol=1e-6)
    diag = _kkt_run(strategy)
    assert pff.calls == 6
    assert diag["stagger_converged"] is False and diag["max_stagger_exhausted"] is True
    assert diag["phase_converged"] is True  # reported, not decisive
    assert diag["damage_kkt_over_a0"] == 1.0 and diag["damage_kkt_converged"] is False


def test_without_the_knob_the_increment_test_decides_and_no_kkt_key_exists():
    pff = _CertifyingPFF(1e-9, [1.0])
    strategy, _ = _kkt_strategy(pff)
    diag = _kkt_run(strategy)
    assert pff.calls == 1 and diag["stagger_converged"] is True
    assert "stagger_criterion" not in diag and "damage_kkt_over_a0" not in diag
    # the strategy's own criterion keys are absent (the double's certificate
    # keys are still mirrored presence-based as ``phase_*`` diagnostics)
    assert not any(k.startswith("damage_kkt") for k in diag["stagger_history"][0])


def test_every_channel_must_certify():
    pff = _CertifyingPFF(0.5, [1.0, 0.0, 0.0])
    sec_certs = iter([1.0, 1.0, 0.0])

    def secondary(step_idx):
        kkt = next(sec_certs)
        return {
            "max_abs": 0.0,
            "relative_l2": 0.0,
            "converged": True,
            "channels": {
                "fiber_m1": {
                    "iterations": 0,
                    "max_abs": 0.0,
                    "kkt_start_over_a0": kkt,
                    "kkt_converged_at_start": kkt < 1e-6,
                }
            },
        }

    strategy, _ = _kkt_strategy(pff, secondary=secondary, kkt_tol=1e-6)
    diag = _kkt_run(strategy)
    # pass 2: primary certified, fiber not -> continue; pass 3: both -> converged
    assert diag["stagger_iterations"] == 3 and diag["stagger_converged"] is True
    assert [h["damage_kkt_over_a0"] for h in diag["stagger_history"]] == [1.0, 1.0, 0.0]


def test_a_channel_without_a_certificate_never_converges_the_stagger():
    pff = _CertifyingPFF(0.5, [0.0])

    def secondary(step_idx):  # legacy channel payload: no certificate keys
        return {"max_abs": 0.0, "relative_l2": 0.0, "converged": True, "channels": {"f": {}}}

    strategy, _ = _kkt_strategy(pff, secondary=secondary, kkt_tol=1e-6)
    diag = _kkt_run(strategy)
    assert diag["stagger_converged"] is False and diag["max_stagger_exhausted"] is True
    assert diag["damage_kkt_converged"] is False


class TestCoupledStateConsistency:
    """A certificate taken after a History update that flipped a contact or rewrote a
    mechanics coefficient says nothing about equilibrium under the committed inputs."""

    def test_an_update_that_changed_the_mechanics_inputs_blocks_the_certificate(self):
        pff = _CertifyingPFF(0.5, [1.0, 0.0, 0.0, 0.0])
        changes = iter(
            [
                {"contact_flips": 3, "a1_changes": 0, "gc_scale_changes": 0, "consistent": False},
                {"contact_flips": 0, "a1_changes": 2, "gc_scale_changes": 0, "consistent": False},
                {"contact_flips": 0, "a1_changes": 0, "gc_scale_changes": 0, "consistent": False},
                {"contact_flips": 0, "a1_changes": 0, "gc_scale_changes": 0, "consistent": True},
            ]
        )
        marks: list[str] = []
        strategy, _ = _kkt_strategy(
            pff, coupled=lambda: next(changes), mark=lambda: marks.append("mark"), kkt_tol=1e-6
        )
        diag = _kkt_run(strategy)
        # pass 1: not certified; pass 2: damage certified but a1 rewritten;
        # pass 3: certified but inconsistent; pass 4: consistent -> converged
        assert diag["stagger_iterations"] == 4 and diag["stagger_converged"] is True
        assert marks == ["mark"]  # once per load step, before the first pass
        hist = diag["stagger_history"]
        assert [h["coupled_state_consistent"] for h in hist] == [False, False, False, True]
        assert hist[0]["coupled_state_changes"]["contact_flips"] == 3
        assert hist[1]["coupled_state_changes"]["a1_changes"] == 2
        assert diag["coupled_state_consistent"] is True and diag["coupled_state_checked"] is True
        assert diag["coupled_state_changes"]["consistent"] is True

    def test_an_inconsistent_update_exhausts_the_stagger(self):
        pff = _CertifyingPFF(0.5, [0.0])
        strategy, _ = _kkt_strategy(pff, coupled=lambda: {"consistent": False}, kkt_tol=1e-6)
        diag = _kkt_run(strategy)
        assert diag["stagger_converged"] is False and diag["max_stagger_exhausted"] is True
        assert diag["damage_kkt_converged"] is True  # damage alone certified every pass
        assert diag["coupled_state_consistent"] is False

    def test_without_the_hook_the_consistency_is_reported_as_unchecked(self):
        pff = _CertifyingPFF(0.5, [0.0])
        strategy, _ = _kkt_strategy(pff, kkt_tol=1e-6)
        diag = _kkt_run(strategy)
        assert diag["stagger_converged"] is True
        assert diag["coupled_state_consistent"] is None and diag["coupled_state_checked"] is False

    def test_no_coupled_keys_without_the_kkt_knob(self):
        pff = _CertifyingPFF(0.5, [0.0])
        called: list[str] = []
        strategy, _ = _kkt_strategy(
            pff,
            coupled=lambda: called.append("x") or {"consistent": True},
            mark=lambda: called.append("m"),
        )
        diag = _kkt_run(strategy)
        assert called == []  # the hooks are consulted only under the KKT criterion
        assert "coupled_state_consistent" not in diag


def test_nan_certificate_never_converges():
    pff = _CertifyingPFF(0.5, [float("nan")])
    strategy, _ = _kkt_strategy(pff, kkt_tol=1e-6)
    diag = _kkt_run(strategy)
    assert diag["stagger_converged"] is False
    assert np.isnan(diag["damage_kkt_over_a0"])


def test_common_state_rejects_stale_mechanics_then_accepts_small_coefficient_changes():
    pff = _CertifyingPFF(0.5, [0.0, 0.0])
    strategy, _ = _kkt_strategy(
        pff,
        coupled=lambda: {
            "contact_flips": 0,
            "a1_changes": 4,
            "consistent": False,
        },
        kkt_tol=1e-6,
    )
    residuals = iter([0.5, 0.0])
    strategy.mechanical_certificate_fn = lambda: {
        "converged": next(residuals) < 1e-6,
        "evaluated": True,
    }
    diag = _kkt_run(strategy)
    assert diag["stagger_iterations"] == 2
    assert diag["coupled_state_consistent"]
    assert diag["stagger_history"][0]["outer_stagger_converged"] is False
    assert diag["coupled_state_changes"]["a1_changes"] == 4


def test_common_state_exhaustion_restores_damage_and_lower_bounds():
    strategy, phi = _kkt_strategy(_CertifyingPFF(0.1, [1.0]), kkt_tol=1e-6)
    strategy.mechanical_certificate_fn = lambda: {"converged": True}
    with pytest.raises(RuntimeError, match="candidate rejected before commit"):
        list(strategy.execute())
    np.testing.assert_array_equal(phi, 0.0)


def test_certificate_flag_cannot_hide_nan_or_a_nonzero_update():
    for value, iterations in [(float("nan"), 0), (float("inf"), 0), (0.0, 2)]:
        _, certified = MacroStrainStrategy._damage_kkt_status(
            {
                "kkt_converged_at_start": True,
                "kkt_start_over_a0": value,
                "iterations": iterations,
            },
            None,
        )
        assert not certified


def test_progress_observer_receives_uncertified_staggers_before_rollback():
    pff = _CertifyingPFF(0.01, [1.0])
    strategy, phi = _kkt_strategy(pff, kkt_tol=1e-6)
    strategy.collect_stagger_diagnostics = False
    strategy.mechanical_certificate_fn = lambda: {"converged": True, "evaluated": True}
    seen = []
    strategy.stagger_progress_fn = lambda step, rec: seen.append(
        (step, rec["stagger_iter"], rec["damage_kkt_over_a0"], phi.copy())
    )
    with pytest.raises(RuntimeError, match="coupled step"):
        list(strategy.execute())
    assert len(seen) == 6
    assert [row[1] for row in seen] == list(range(1, 7))
    assert all(row[0] == 0 and row[2] == 1.0 for row in seen)
    assert np.all(seen[-1][3] > 0)
    np.testing.assert_array_equal(phi, 0)  # logging preceded transaction rollback


# ---------------------------------------------------------------------------
# viscous_step_fn
# ---------------------------------------------------------------------------


def test_viscous_step_fn_receives_the_increment_once_per_load_step_after_the_snapshot():
    log = _Log()
    results, _pff, _mech = _run(cfg=_cfg(viscosity=ViscosityConfig(tau=3.0)), n_steps=3, log=log)
    assert len(results) == 3
    assert log.count("viscous_step") == 3
    assert log.count("snapshot") == 3
    kinds = [k for k, _ in log.events]
    assert kinds == ["snapshot", "viscous_step"] * 3
    increments = [v for k, v in log.events if k == "viscous_step"]
    for i, inc in enumerate(increments):
        np.testing.assert_array_equal(inc, np.eye(3) * (1e-3 * (i + 1)))


# ---------------------------------------------------------------------------
# Pseudo-transient relaxation
# ---------------------------------------------------------------------------


def test_relaxation_runs_cycles_reanchors_and_stops_on_the_stationary_test():
    log = _Log()
    visc = ViscosityConfig(tau=3.0, relax_to_stationary=True, max_relax_cycles=5)
    accept: list[dict] = []
    # cycle 0 -> (0.5, 0.5): not stationary; cycle 1 -> (0.05, 0.05): not;
    # cycle 2 -> (1e-6, 1e-6) < tol: stationary.
    results, pff, mech = _run(
        cfg=_cfg(viscosity=visc, stagger_tol=1e-4),
        log=log,
        relaxation_sequence=[(0.5, 0.5), (0.05, 0.05), (1e-6, 1e-6)],
        accept_records=accept,
    )
    payload = results[0].diagnostics["pff"]
    assert payload["relax_cycles"] == 3
    assert payload["relax_converged"] is True
    assert payload["relax_exhausted"] is False
    assert payload["stagger_converged"] is True
    assert payload["max_stagger_exhausted"] is False
    # phi_step=0 -> every cycle's stagger converges on its first pass, and
    # stagger_iters keeps counting across cycles.
    assert payload["stagger_iterations"] == 3
    assert len(pff.calls) == 3
    # The increment is applied once (mech_step), every later pass — the
    # relaxation cycles included — re-equilibrates at the fixed load.
    assert [norm > 0.0 for _, norm in mech.calls] == [True, False, False]
    # One snapshot at load-step start + one re-anchor per non-final cycle.
    assert log.count("snapshot") == 3
    assert log.count("relaxation") == 3
    kinds = [k for k, _ in log.events]
    assert kinds == [
        "snapshot",
        "viscous_step",
        "relaxation",
        "snapshot",
        "relaxation",
        "snapshot",
        "relaxation",
    ]
    history = payload["stagger_history"]
    assert [rec["relax_cycle"] for rec in history] == [0, 1, 2]
    assert [rec["stagger_iter"] for rec in history] == [1, 2, 3]
    # step_accept_fn sees the same relax report
    assert accept[0]["relax_cycles"] == 3
    assert accept[0]["relax_converged"] is True
    assert accept[0]["relax_exhausted"] is False


def test_relaxation_exhaustion_at_max_relax_cycles_is_reported():
    log = _Log()
    visc = ViscosityConfig(tau=3.0, relax_to_stationary=True, max_relax_cycles=3)
    results, pff, _mech = _run(
        cfg=_cfg(viscosity=visc, stagger_tol=1e-4),
        log=log,
        relaxation_sequence=[(1.0, 1.0)],
    )
    payload = results[0].diagnostics["pff"]
    assert payload["relax_cycles"] == 3
    assert payload["relax_converged"] is False
    assert payload["relax_exhausted"] is True
    # exhaustion of the relaxation is NOT stagger exhaustion
    assert payload["stagger_converged"] is True
    assert payload["max_stagger_exhausted"] is False
    assert payload["stagger_iterations"] == 3
    assert len(pff.calls) == 3
    # no re-anchor after the last cycle
    assert log.count("snapshot") == 1 + 2
    assert log.count("relaxation") == 3


def test_nonconverged_stagger_ends_the_step_without_relaxation_or_reanchor():
    log = _Log()
    visc = ViscosityConfig(tau=3.0, relax_to_stationary=True, max_relax_cycles=5)
    # constant phi_step with an impossible tolerance: the stagger never
    # converges, hits max_stagger, and relaxation must not start.
    results, pff, _mech = _run(
        cfg=_cfg(viscosity=visc, stagger_tol=1e-300, max_stagger=2),
        phi_step=0.1,
        log=log,
        relaxation_sequence=[(0.0, 0.0)],
    )
    payload = results[0].diagnostics["pff"]
    assert payload["max_stagger_exhausted"] is True
    assert payload["stagger_converged"] is False
    assert payload["stagger_iterations"] == 2
    assert len(pff.calls) == 2
    assert payload["relax_cycles"] == 1
    assert payload["relax_converged"] is None
    assert payload["relax_exhausted"] is False
    assert log.count("relaxation") == 0
    assert log.count("snapshot") == 1


@pytest.mark.parametrize(
    ("stagger_norm", "increment", "stationary"),
    [
        ("max_abs", (1e-6, 1.0), True),
        ("max_abs", (1.0, 1e-6), False),
        ("relative_l2", (1.0, 1e-6), True),
        ("relative_l2", (1e-6, 1.0), False),
        ("both", (1.0, 1e-6), True),
        ("both", (1.0, 1.0), False),
    ],
)
def test_relaxation_stop_uses_the_phase_test_stagger_norm_selects(
    stagger_norm, increment, stationary
):
    log = _Log()
    visc = ViscosityConfig(tau=3.0, relax_to_stationary=True, max_relax_cycles=2)
    results, _pff, _mech = _run(
        cfg=_cfg(viscosity=visc, stagger_tol=1e-4, stagger_norm=stagger_norm),
        log=log,
        relaxation_sequence=[increment],
    )
    payload = results[0].diagnostics["pff"]
    if stationary:
        assert payload["relax_cycles"] == 1
        assert payload["relax_converged"] is True
        assert payload["relax_exhausted"] is False
    else:
        assert payload["relax_cycles"] == 2
        assert payload["relax_converged"] is False
        assert payload["relax_exhausted"] is True


def test_relaxation_certifies_stationarity_on_the_kkt_residual_not_the_increment():
    """A three-value hook: ``mu |d - d_n| / a0`` decides, the increment does not.

    Increments far below the tolerance with a residual above it are NOT
    stationary (the damped map stopped moving, the rate-independent problem is
    not solved); increments above the tolerance with a residual below it ARE.
    """
    log = _Log()
    visc = ViscosityConfig(tau=3.0, relax_to_stationary=True, max_relax_cycles=3)
    # tiny increments, residual 5e-3 a0 > stagger_phi_tol = 1e-4: exhaust
    results, _pff, _mech = _run(
        cfg=_cfg(viscosity=visc, stagger_tol=1e-4),
        log=log,
        relaxation_sequence=[(1e-7, 1e-7, 5e-3)],
    )
    payload = results[0].diagnostics["pff"]
    assert payload["relax_cycles"] == 3
    assert payload["relax_converged"] is False
    assert payload["relax_exhausted"] is True
    assert payload["relax_kkt_over_a0"] == pytest.approx(5e-3)
    assert [rec["relax_cycle"] for rec in payload["relax_history"]] == [0, 1, 2]
    assert all(rec["kkt_over_a0"] == pytest.approx(5e-3) for rec in payload["relax_history"])
    assert all(rec["stationary"] is False for rec in payload["relax_history"])

    # large increments, residual 1e-6 a0 < tol: stationary on the first cycle
    log2 = _Log()
    accept: list[dict] = []
    results2, _pff2, _mech2 = _run(
        cfg=_cfg(viscosity=visc, stagger_tol=1e-4),
        log=log2,
        relaxation_sequence=[(0.5, 0.5, 1e-6)],
        accept_records=accept,
    )
    payload2 = results2[0].diagnostics["pff"]
    assert payload2["relax_cycles"] == 1
    assert payload2["relax_converged"] is True
    assert payload2["relax_exhausted"] is False
    assert payload2["relax_kkt_over_a0"] == pytest.approx(1e-6)
    assert payload2["relax_history"] == [
        {
            "relax_cycle": 0,
            "max_abs": 0.5,
            "relative_l2": 0.5,
            "kkt_over_a0": pytest.approx(1e-6),
            "stationary": True,
        }
    ]
    assert accept[0]["relax_kkt_over_a0"] == pytest.approx(1e-6)
    assert log2.count("snapshot") == 1  # no re-anchor needed


def test_relax_kkt_tol_overrides_the_stagger_tolerance_for_the_certificate():
    log = _Log()
    # residual 5e-3 a0 is above stagger_phi_tol = 1e-4 but below relax_kkt_tol
    visc = ViscosityConfig(
        tau=3.0, relax_to_stationary=True, max_relax_cycles=3, relax_kkt_tol=1e-2
    )
    results, _pff, _mech = _run(
        cfg=_cfg(viscosity=visc, stagger_tol=1e-4),
        log=log,
        relaxation_sequence=[(1e-7, 1e-7, 5e-3)],
    )
    payload = results[0].diagnostics["pff"]
    assert payload["relax_cycles"] == 1
    assert payload["relax_converged"] is True
    assert payload["relax_history"][0]["stationary"] is True


def test_two_value_hook_falls_back_to_the_increment_test_and_records_no_certificate():
    log = _Log()
    visc = ViscosityConfig(tau=3.0, relax_to_stationary=True, max_relax_cycles=2)
    results, _pff, _mech = _run(
        cfg=_cfg(viscosity=visc, stagger_tol=1e-4),
        log=log,
        relaxation_sequence=[(1e-6, 1e-6)],
    )
    payload = results[0].diagnostics["pff"]
    assert payload["relax_converged"] is True
    assert payload["relax_kkt_over_a0"] is None
    assert payload["relax_history"][0]["kkt_over_a0"] is None


def test_relax_to_stationary_off_runs_a_single_cycle_and_never_consults_the_increment():
    log = _Log()
    visc = ViscosityConfig(tau=3.0, relax_to_stationary=False)
    results, _pff, _mech = _run(
        cfg=_cfg(viscosity=visc),
        log=log,
        relaxation_sequence=[(1.0, 1.0)],
    )
    payload = results[0].diagnostics["pff"]
    assert payload["relax_cycles"] == 1
    assert payload["relax_converged"] is None
    assert payload["relax_exhausted"] is False
    assert log.count("relaxation") == 0
    assert log.count("snapshot") == 1


# ---------------------------------------------------------------------------
# Neutrality without the block
# ---------------------------------------------------------------------------


def test_payload_without_the_block_equals_the_hookless_strategy():
    accept_plain: list[dict] = []
    results_plain, _p, _m = _run(cfg=_cfg(), accept_records=accept_plain)
    log = _Log()
    accept_hooked: list[dict] = []
    # hooks wired (as a driver might) but no viscosity block: the relaxation
    # hook is never consulted and no relax key appears anywhere.
    results_hooked, _p2, _m2 = _run(
        cfg=_cfg(),
        log=log,
        wire_viscous_step=False,
        relaxation_sequence=[(1.0, 1.0)],
        accept_records=accept_hooked,
    )
    plain = results_plain[0].diagnostics
    hooked = results_hooked[0].diagnostics
    assert plain == hooked
    for key in ("relax_cycles", "relax_converged", "relax_exhausted"):
        assert key not in plain["pff"]
        assert key not in accept_plain[0]
        assert key not in accept_hooked[0]
    for rec in plain["pff"]["stagger_history"]:
        assert "viscosity" not in rec
        assert rec["relax_cycle"] == 0
    assert accept_plain == accept_hooked
    assert log.count("relaxation") == 0


def test_stagger_history_carries_the_viscosity_record_only_with_the_block():
    calls: list[int] = []

    def _diag() -> dict:
        calls.append(1)
        return {"primary": {"visc_mu": 1.0}, "dt": 0.1}

    def _build(cfg: DamageSolverConfig) -> dict:
        phi = np.zeros(4)
        phi_prev = np.zeros(4)
        transaction = _ArrayLoadTransaction(phi, phi_prev)
        mech = _RecordingMechStep()
        strategy = MacroStrainStrategy(
            damage_model="phase_field",
            n_steps=1,
            loading_fn=lambda i: np.eye(3) * 1e-3,
            mech_step=mech,
            mech_reequilibrate=lambda step_idx, dt: mech(step_idx, np.zeros((3, 3)), dt),
            pff_subsolver=_RecordingPFF(phi_step=0.0),
            pff_state_provider=_StateProvider(phi, phi_prev),
            damage_solver_config=cfg,
            begin_load_step_fn=transaction.begin,
            rollback_load_step_fn=transaction.rollback,
            commit_load_step_fn=transaction.commit,
            collect_stagger_diagnostics=True,
            viscosity_diagnostics_fn=_diag,
        )
        return next(iter(strategy.execute())).diagnostics["pff"]

    without = _build(_cfg())
    assert calls == []
    assert all("viscosity" not in rec for rec in without["stagger_history"])

    with_block = _build(_cfg(viscosity=ViscosityConfig(tau=1.0)))
    assert len(calls) == len(with_block["stagger_history"]) == 1
    assert with_block["stagger_history"][0]["viscosity"] == {
        "primary": {"visc_mu": 1.0},
        "dt": 0.1,
    }


# ---------------------------------------------------------------------------
# on_stagger_failure: a phase solve that stops unconverged fails the pass
# ---------------------------------------------------------------------------

_CAPPED = {
    "solver": "fista",
    "stop_reason": "maxiter",
    "iterations": 300,
    "maxiter": 300,
    "residual": 2.5e-3,
    "tolerance": 1e-6,
    "test": "projected-gradient residual",
    "bounded_solve": 1,
}


class _FailingPFF(_RecordingPFF):
    """Reports a failed phase solve on the passes listed in ``fail_on`` (1-based calls)."""

    def __init__(self, phi_step: float, fail_on: set[int]) -> None:
        super().__init__(phi_step)
        self.fail_on = fail_on

    def solve(self, *, stress, strain, phi, phi_prev):
        out = super().solve(stress=stress, strain=strain, phi=phi, phi_prev=phi_prev)
        failed = len(self.calls) in self.fail_on
        out["phase_solve_converged"] = not failed
        out["phase_solve_failure"] = dict(_CAPPED) if failed else None
        return out


def _policy_run(policy: str | None, *, fail_on: set[int], n_steps: int = 2):
    cfg = _cfg(max_stagger=2)
    if policy is not None:
        cfg = cfg.model_copy(update={"on_stagger_failure": policy})
    phi = np.zeros(4)
    phi_prev = np.zeros(4)
    pff = _FailingPFF(phi_step=0.05, fail_on=fail_on)
    transaction = _ArrayLoadTransaction(phi, phi_prev)
    events: list[str] = []

    def commit() -> None:
        events.append("commit")
        transaction.commit()

    def rollback() -> None:
        events.append("rollback")
        transaction.rollback()

    strategy = MacroStrainStrategy(
        damage_model="phase_field",
        n_steps=n_steps,
        loading_fn=lambda i: np.diag([2e-3, 0.0, 0.0]),
        mech_step=lambda i, eps, dt: {"converged": True},
        mech_reequilibrate=lambda i, dt: {"converged": True},
        pff_subsolver=pff,
        pff_state_provider=_StateProvider(phi, phi_prev),
        damage_solver_config=cfg,
        begin_load_step_fn=transaction.begin,
        rollback_load_step_fn=rollback,
        commit_load_step_fn=commit,
    )
    results: list[StepResult] = []
    return strategy, results, events, phi


def test_default_policy_raises_names_the_step_and_rolls_the_step_back() -> None:
    assert DamageSolverConfig().on_stagger_failure == "raise"
    # Step 0 takes passes 1-2; the first pass of step 1 (call 3) fails.
    strategy, results, events, phi = _policy_run(None, fail_on={3})
    with pytest.raises(RuntimeError) as err:
        for result in strategy.execute():
            results.append(result)
    message = str(err.value)
    assert (
        "Phase-field solve did not converge at step 1 (macro strain eps_xx=4.0000e-03)" in message
    )
    assert "in stagger pass 1" in message
    assert "fista stopped after 300 iterations (maxiter 300, maxiter)" in message
    assert "2.500e-03 against 1.000e-06" in message
    assert "solver.damage.on_stagger_failure: raise" in message
    assert "a1 = 2, a2 = -0.5" in message
    assert [r.step for r in results] == [0]  # step 1 is never yielded (never written)
    assert events == ["commit", "rollback"]
    np.testing.assert_allclose(phi, 0.1)  # step 0's two passes; step 1's pass rolled back


def test_accept_last_keeps_the_iterate_warns_and_records_the_failure() -> None:
    strategy, results, events, _ = _policy_run("accept_last", fail_on={3})
    with pytest.warns(RuntimeWarning, match="unconverged iterate is kept"):
        results = list(strategy.execute())
    assert events == ["commit", "commit"]
    assert "phase_solve_failures" not in results[0].diagnostics["pff"]
    (failure,) = results[1].diagnostics["pff"]["phase_solve_failures"]
    assert failure["stagger_pass"] == 1 and failure["field"] == "phase field"
    assert failure["iterations"] == 300


def test_a_failed_fiber_channel_solve_fails_the_pass() -> None:
    strategy, _, events, _ = _policy_run(None, fail_on=set(), n_steps=1)
    strategy.secondary_damage_solve_fn = lambda step_idx: {
        "max_abs": 0.0,
        "relative_l2": 0.0,
        "converged": False,
        "channels": {"F1": {"converged": False, "phase_solve_failure": dict(_CAPPED)}},
    }
    with pytest.raises(RuntimeError, match="fiber channel F1: fista stopped after 300"):
        list(strategy.execute())
    assert events == ["rollback"]
