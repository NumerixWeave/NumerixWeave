"""Adiabatic thermal-expansion drive (thermal PDE off): restart, cut-back, TL dynamics, EOS card.

Same setting as ``test_eigenstrain_adiabatic_drive.py``: a perfectly plastic Johnson-Cook card
insensitive to rate and temperature, a laterally clamped bar pulled axially with every node
prescribed (uniaxial strain), plastic-work heating ``chi A dp / (rho c_p)`` per step and the
expansion of a step driven by the temperature committed at the end of the previous step
(``El_Temp0``). The reference is an independent NumPy return map of exactly that lagged scheme.
With every node prescribed the inertia of an implicit-dynamic run does not enter the stress.

- Total Lagrangian under implicit dynamics, single card and a two-card grouped bar (quasi-static
  and implicit dynamic) with an owner-swap check; the corotational route integrates the midpoint
  rate ``2 (l1 - l0) / (l1 + l0)`` per step.
- A card with an EOS block: these routes take the pressure from the elastic bulk modulus, so the
  same reference holds.
- A forced failed step, rolled back and retried with a cut dt (quasi-static and implicit
  dynamic): the reference is integrated over the sub-steps actually accepted, so a rejected
  attempt that left its heating or its eigenstrain temperature behind would show.
- A restart from a mid-run checkpoint restores ``El_Temp0`` and ``EigTemp0`` and continues to
  the uninterrupted result.

Quasi-static runs with the thermal PDE on use the thermo-mechanical stagger, which has no
cut-back (``StaggeredMultiPhysicsStrategy._supports_cutback``); the quasi-static cut-back
exercised here is the mechanics-only strategy that the adiabatic drive runs on.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb
from _helpers.eigenstrain_adiabatic import (
    CARD,
    E_STEP,
    GROUPED,
    GRUNEISEN,
    OWNERS,
    N,
    reference,
    tl_increments,
)
from _helpers.eigenstrain_adiabatic import card as _card
from _helpers.eigenstrain_adiabatic import raw as _raw

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10


def _check_stress(stress, ref, c=CARD):
    np.testing.assert_allclose(
        stress, np.broadcast_to(ref, stress.shape), rtol=RTOL, atol=RTOL * c["A"]
    )


def _check_single(mgr, increments, c=CARD):
    ref, peeq, T_end, T_drive = reference(c, increments)
    _check_stress(mgr.fields.to_original_numpy("Stress"), ref, c)
    np.testing.assert_allclose(mgr.fields.to_original_numpy("PEEQ"), peeq, rtol=1e-9)
    np.testing.assert_allclose(mgr.fields.to_original_numpy("El_Temp0"), T_end, rtol=1e-13)
    np.testing.assert_allclose(mgr.fields.to_original_numpy("EigTemp0"), T_drive, rtol=1e-13)
    # The expansion is a real part of the stress here.
    no_eig, *_ = reference(dict(c, alpha=0.0), increments)
    assert np.abs(ref - no_eig).max() > 0.05 * c["A"]
    assert T_end - T_drive > 1.0


def test_total_lagrangian_implicit_dynamic(tmp_path):
    mgr = eb.run(
        _raw(tmp_path, [_card()], (0,), formulation="total_lagrangian", analysis="implicit_dynamic")
    )
    _check_single(mgr, tl_increments(1.0 + E_STEP * np.arange(N + 1)))


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
def test_grouped_total_lagrangian_reads_each_owner(tmp_path, analysis):
    cards = [_card(mid, c) for mid, c in GROUPED.items()]
    raw = _raw(tmp_path, cards, OWNERS, formulation="total_lagrangian", analysis=analysis)
    mgr = eb.run(raw)
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    increments = tl_increments(1.0 + E_STEP * np.arange(N + 1))
    refs = {mid: reference(c, increments) for mid, c in GROUPED.items()}
    stress = mgr.fields.to_original_numpy("Stress")
    eig_temp = mgr.fields.to_original_numpy("EigTemp0")
    swap = {7: 101, 101: 7}
    for e, owner in enumerate(OWNERS):
        ref, _p, _T, T_drive = refs[owner]
        _check_stress(stress[e], ref)
        np.testing.assert_allclose(eig_temp[e], T_drive, rtol=1e-13)
        other = refs[swap[owner]][0]
        assert not np.allclose(stress[e], np.broadcast_to(other, stress[e].shape), rtol=1e-6)


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
def test_eos_card_takes_the_laggedreference(tmp_path, analysis):
    mgr = eb.run(_raw(tmp_path, [_card(eos=GRUNEISEN)], (0,), analysis=analysis))
    assert mgr.components.fe_operators["mechanical"].integrator._eig_on
    _check_single(mgr, [E_STEP] * N)


def _cutback_run(tmp_path, monkeypatch, analysis, fail_call):
    """Run with the ``fail_call``-th step attempt (1-based) reported as a failed Newton solve.

    The real step runs first (it writes and, on convergence, archives every field), so the
    rollback has to undo an accepted-looking state. Returns the final state and the dt of
    every accepted attempt.
    """
    raw = _raw(tmp_path, [_card()], (0,), analysis=analysis)
    raw["solver"]["time"]["cutback"] = {"enabled": True}
    mgr = eb.build(raw)
    strategy_cls = type(mgr.strategy)
    real_step = strategy_cls._step
    attempts = []

    def step(self):
        attempts.append(self._dt)
        result = real_step(self)
        if len(attempts) == fail_call:
            return dataclasses.replace(result, converged=False, solver_failed=True)
        return result

    monkeypatch.setattr(strategy_cls, "_step", step)
    try:
        mgr.run()
    finally:
        monkeypatch.undo()
    accepted = [dt for k, dt in enumerate(attempts, 1) if k != fail_call]
    state = {n: mgr.fields.to_original_numpy(n) for n in ("Stress", "PEEQ", "El_Temp0", "EigTemp0")}
    return state, attempts, accepted


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
def test_failed_step_rollback_restores_the_adiabatic_drive(tmp_path, monkeypatch, analysis):
    state, attempts, accepted = _cutback_run(tmp_path, monkeypatch, analysis, fail_call=N)
    assert attempts[:N] == [1.0] * N
    assert attempts[N:] == pytest.approx([0.5, 0.5])
    assert sum(accepted) == pytest.approx(float(N))
    # The prescribed motion is linear in time: each accepted sub-step takes E_STEP * dt.
    ref, peeq, T_end, T_drive = reference(CARD, [E_STEP * dt for dt in accepted])
    _check_stress(state["Stress"], ref)
    np.testing.assert_allclose(state["PEEQ"], peeq, rtol=1e-9)
    np.testing.assert_allclose(state["El_Temp0"], T_end, rtol=1e-13)
    np.testing.assert_allclose(state["EigTemp0"], T_drive, rtol=1e-13)
    # The last step is the one cut, so its expansion is driven by the temperature committed
    # half-way through it: the uncut run ends differently, and a retry that kept the rejected
    # attempt's heating or eigenstrain temperature would match neither.
    uncut, _p, _T, uncut_drive = reference(CARD, [E_STEP] * N)
    assert T_drive - uncut_drive > 0.1
    assert np.abs(ref - uncut).max() > 1e-3 * CARD["A"]


def test_restart_restores_the_adiabatic_state(tmp_path):
    directory = tmp_path / "ckpt"
    full = _raw(tmp_path / "full", [_card()], (0,))
    full["restart"] = {"checkpoint_frequency": 2, "checkpoint_directory": str(directory)}
    full_stress = eb.run(full).fields.to_original_numpy("Stress")
    with np.load(directory / "step_00000002" / "fields.npz") as data:
        saved = {name: data[name].copy() for name in ("El_Temp0", "EigTemp0", "Stress")}
    # Checkpoint 2 holds the state after three accepted steps (the loop counts from 0).
    _r, _p, T3, T_drive3 = reference(CARD, [E_STEP] * 3)
    np.testing.assert_allclose(saved["El_Temp0"], T3, rtol=1e-13)
    np.testing.assert_allclose(saved["EigTemp0"], T_drive3, rtol=1e-13)
    assert T3 - T_drive3 > 1.0

    resumed = _raw(tmp_path / "resumed", [_card()], (0,))
    resumed["restart"] = {"restart_from": str(directory), "restart_step": 2}
    mgr = eb.build(resumed)
    mgr.strategy.initialize()
    assert mgr.strategy._checkpoint_load()[0] == 2
    sim = eb.mech_sim(mgr)
    for name, value in (("El_Temp0", saved["El_Temp0"]), ("EigTemp0", saved["EigTemp0"])):
        np.testing.assert_array_equal(getattr(sim, name).to_numpy(), value, err_msg=name)
    np.testing.assert_array_equal(sim.Stress0.to_numpy(), saved["Stress"])

    mgr = eb.run(resumed)
    _check_single(mgr, [E_STEP] * N)
    np.testing.assert_allclose(
        mgr.fields.to_original_numpy("Stress"), full_stress, rtol=RTOL, atol=RTOL * CARD["A"]
    )
