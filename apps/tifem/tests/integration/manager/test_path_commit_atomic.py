"""The commit of an accepted arc-length step is all-or-nothing.

``_PathTransaction.commit`` archives the state (old-state copies and cohesive history) and
reads the roller output of it. A failure in either must leave the base intact: the retry from
the same base reproduces a clean run bitwise (displacement, load, committed quadrature
history, old-state archive, the solver's previous increment and the next step).
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.cohesive_two_blocks import build_two_block_manager as _manager
from _helpers.cohesive_two_blocks import cohesive_card as _cohesive
from _helpers.cohesive_two_blocks import two_block_raw as _raw
from _helpers.roller_decks import elastic, fixed, ramp, sim_of

from tifem.Sim_managers.strategies import _roller_history

_STROKE = 4.0e-4
# Steps before the injected failure: the interface is past onset, so the commit moves damage.
_BASE_STEPS = 8


def _deck(tmp_path):
    from _helpers.cohesive_two_blocks import E

    raw = _raw(
        tmp_path,
        materials=[elastic(0, [1, 2], E, nu=0.0), _cohesive()],
        dirichlet=[fixed("bottom"), fixed("top", ("z",), ramp(0.0, _STROKE))],
        rtol=1.0e-10,
        atol=1.0e-14,
    )
    raw["solver"]["path"] = "arc_length"
    raw["solver"]["arc_length"] = {
        "dlam0": 0.05,
        "max_steps": 40,
        "lam_max": 1.0,
        "control": {
            "type": "indirect",
            "plus": "iface_upper",
            "minus": "iface_lower",
            "direction": [0.0, 0.0, 1.0],
            "lambda_weight": 5.0e-6,
        },
        "predictor": "secant",
        "step_control": "iterations",
        "max_cutbacks": 8,
        "ds_max_factor": 4.0,
        "krylov_rtol": 1.0e-10,
        "tol_constraint": 1.0e-10,
    }
    return raw


class _Rollers:
    """Stands in for a ``RollerContact`` whose output read fails once (``roller_snapshot``)."""

    def __init__(self) -> None:
        self.fail = 0

    def axis_hit_count(self) -> int:
        return 0

    def mark_stale(self) -> None:
        return None


def _state(manager):
    strategy = manager.strategy
    sim = sim_of(manager)
    arc = strategy._path_follower.arc
    coh = sim.cohesive_element
    return {
        "u": sim.Displacement.to_numpy().copy(),
        "u_old": sim.Displacement0.to_numpy().copy(),
        "lam": float(arc.lam[None]),
        "max_delta": coh.max_delta.to_numpy().copy(),
        "damage": coh.damage.to_numpy().copy(),
        "du_prev": arc.du_prev.to_numpy().copy(),
        "dlam_prev": float(arc.dlam_prev[None]),
        "ds": strategy._path_follower.ds,
    }


def _assert_same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key


def _start(tmp_path, name, *, fake_rollers):
    path = tmp_path / name
    path.mkdir()
    manager = _manager(_deck(path))
    manager.strategy.initialize()
    if fake_rollers:
        manager.strategy._path_follower.rollers = _Rollers()
    for step in range(_BASE_STEPS):
        assert manager.strategy._advance_execution_step(step).converged
    damage = sim_of(manager).cohesive_element.damage.to_numpy()
    assert damage.max() > 0.0  # past onset: the next commit moves the history
    return manager


def _two_more(manager):
    states = []
    for step in (_BASE_STEPS, _BASE_STEPS + 1):
        assert manager.strategy._advance_execution_step(step).converged
        states.append(_state(manager))
    return states


@pytest.fixture
def snapshot_fails_once(monkeypatch):
    """``roller_snapshot`` of the stand-in rollers: raises on the first call after arming."""
    clean = {"P": 1.0, "reactions": None}

    def snapshot(rollers):
        if rollers.fail:
            rollers.fail -= 1
            raise RuntimeError("injected roller output failure")
        return clean

    monkeypatch.setattr(_roller_history, "roller_snapshot", snapshot)


def test_a_failed_roller_read_leaves_the_base_and_the_replay_clean(
    fresh_taichi_cpu_runtime_per_test, tmp_path, snapshot_fails_once
):
    clean = _start(tmp_path, "clean", fake_rollers=True)
    reference = _two_more(clean)

    run = _start(tmp_path, "failed", fake_rollers=True)
    base = _state(run)
    run.strategy._path_follower.rollers.fail = 1
    with pytest.raises(RuntimeError, match="injected roller output failure"):
        run.strategy._advance_execution_step(_BASE_STEPS)
    _assert_same(_state(run), base)
    replay = _two_more(run)
    for got, want in zip(replay, reference, strict=True):
        _assert_same(got, want)


def test_an_archive_failing_partway_leaves_the_base_and_the_replay_clean(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    clean = _start(tmp_path, "clean", fake_rollers=False)
    reference = _two_more(clean)

    run = _start(tmp_path, "failed", fake_rollers=False)
    base = _state(run)
    mech = run.strategy._mech_op
    commit_step = mech.commit_step
    calls = {"n": 0}

    def promote_then_fail(state=None):
        # The worst place: displacement archived and cohesive history promoted, then a raise.
        commit_step(state)
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("injected archive failure")

    mech.commit_step = promote_then_fail
    with pytest.raises(RuntimeError, match="injected archive failure"):
        run.strategy._advance_execution_step(_BASE_STEPS)
    _assert_same(_state(run), base)
    replay = _two_more(run)
    for got, want in zip(replay, reference, strict=True):
        _assert_same(got, want)
