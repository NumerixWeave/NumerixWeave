"""Thermal expansion driven by the adiabatic Gauss-point temperature (thermal PDE off).

Without ``physics.thermal`` the rate-form plastic routes heat ``El_Temp`` by plastic work in
the return map. The eigenstrain reads the COMMITTED value ``El_Temp0`` (the heating accepted up
to the end of the previous step), never the current iterate, so the expansion of step ``n`` is
``alpha (T_{n-1} - T_sf)``: a one-step lag. The references below are independent NumPy return
maps that integrate exactly that lagged scheme.

The card is perfectly plastic and insensitive to rate and temperature (Johnson-Cook with
``B = C = 0`` and ``T_ref`` above every temperature reached), so the radial return is exact in
one Newton step and the heating per step is ``chi A dp / (rho c_p)``. A small specific heat
makes the heating, and so the thermal stress, large.

- Laterally clamped bar pulled axially (uniaxial strain, every node prescribed): the deviator
  sits on the yield surface, so the expansion only shifts the pressure, by
  ``-3 K alpha (T_{n-1} - T_sf)`` of the previous step's committed temperature. Small strain
  (quasi-static and implicit dynamic), corotational TL (quasi-static and implicit dynamic; the
  route integrates the midpoint rate ``2 (l1 - l0) / (l1 + l0)`` per step), and two-card grouped
  bars with an owner-swap check (small strain quasi-static, corotational TL quasi-static and
  implicit dynamic). With every node prescribed the inertia of an implicit-dynamic run does not
  enter the stress.
- A card with an EOS block: these routes take the pressure from the elastic bulk modulus, so the
  same reference holds.
- Free bar pulled axially (uniaxial stress): the axial stress stays at the yield stress; the
  expansion appears as strain and feeds back into the plastic flow and the heating.
- Refining the step: the lagged result converges to the un-lagged one (expansion at the
  end-of-step temperature) at first order.
- With no eigenstrain listed the runs are bitwise those with the switch on and a zero
  coefficient.
- A forced failed step, rolled back and retried with a cut dt (quasi-static and implicit
  dynamic): the reference is integrated over the sub-steps actually accepted, so a rejected
  attempt that left its heating or its eigenstrain temperature behind would show.
- A restart from a mid-run checkpoint restores ``El_Temp0`` and ``EigTemp0`` and continues to
  the uninterrupted result.

Quasi-static runs with the thermal PDE on use the thermo-mechanical stagger, whose cut-back is
tested in ``integration/manager/test_step_cutback_rollback.py``; the quasi-static cut-back
exercised here is that of the mechanics-only strategy that the adiabatic drive runs on.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from _helpers import eigenstrain_adiabatic as ea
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


def _scale(c=CARD):
    return c["A"]


def _small_strain_increments(steps=N, e_step=E_STEP):
    return [e_step] * steps


def _tl_increments(steps=N, e_step=E_STEP):
    """Rate the corotational route integrates: ``2 (l1 - l0) / (l1 + l0)`` per step."""
    return tl_increments(1.0 + e_step * np.arange(steps + 1))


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


@pytest.mark.parametrize(
    ("formulation", "analysis"),
    [
        ("small_strain", "quasi_static"),
        ("small_strain", "implicit_dynamic"),
        ("total_lagrangian", "quasi_static"),
    ],
)
def test_laterally_clamped_bar_against_the_lagged_reference(tmp_path, formulation, analysis):
    raw = _raw(
        tmp_path,
        [_card()],
        (0,),
        formulation=formulation,
        analysis=analysis,
    )
    mgr = eb.run(raw)
    increments = _small_strain_increments() if formulation == "small_strain" else _tl_increments()
    ref, peeq, T_end, T_drive = reference(CARD, increments)
    stress = mgr.fields.to_original_numpy("Stress")
    np.testing.assert_allclose(
        stress, np.broadcast_to(ref, stress.shape), rtol=RTOL, atol=RTOL * _scale()
    )
    np.testing.assert_allclose(mgr.fields.to_original_numpy("PEEQ"), peeq, rtol=1e-9)
    np.testing.assert_allclose(mgr.fields.to_original_numpy("El_Temp0"), T_end, rtol=1e-13)
    # The expansion of the last step used the previous step's committed temperature.
    np.testing.assert_allclose(mgr.fields.to_original_numpy("EigTemp0"), T_drive, rtol=1e-13)
    assert T_end - T_drive > 1.0
    # The thermal contribution is the pressure shift -3 K alpha (T_{N-1} - T_sf).
    no_eig, *_ = reference(dict(CARD, alpha=0.0), increments)
    bulk = CARD["young"] / (3.0 * (1.0 - 2.0 * CARD["nu"]))
    shift = -3.0 * bulk * CARD["alpha"] * (T_drive - CARD["t_sf"])
    assert abs(shift) > 0.05 * CARD["A"]
    np.testing.assert_allclose(
        stress[0, 0] - no_eig, [shift] * 3 + [0.0] * 3, rtol=1e-8, atol=1e-8 * abs(shift)
    )


def test_grouped_laterally_clamped_bar_reads_each_owner(tmp_path):
    cards = [_card(mid, c) for mid, c in GROUPED.items()]
    mgr = eb.run(_raw(tmp_path, cards, OWNERS))
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    refs = {mid: reference(c, _small_strain_increments()) for mid, c in GROUPED.items()}
    stress = mgr.fields.to_original_numpy("Stress")
    eig_temp = mgr.fields.to_original_numpy("EigTemp0")
    swap = {7: 101, 101: 7}
    for e, owner in enumerate(OWNERS):
        ref, _p, _T, T_drive = refs[owner]
        np.testing.assert_allclose(
            stress[e], np.broadcast_to(ref, stress[e].shape), rtol=RTOL, atol=RTOL * _scale()
        )
        np.testing.assert_allclose(eig_temp[e], T_drive, rtol=1e-13)
        other = refs[swap[owner]][0]
        assert not np.allclose(stress[e], np.broadcast_to(other, stress[e].shape), rtol=1e-6)


def _uniaxial_stress_reference(c, axial_strains):
    """1-D uniaxial stress, perfect plasticity, lagged expansion: ``(sigma, eps_lateral, T)``."""
    sigma, eps_p, p, T, theta, e_prev = 0.0, 0.0, 0.0, ea.T_INIT, 0.0, 0.0
    for e in axial_strains:
        theta = c["alpha"] * (T - c["t_sf"])  # committed temperature of the previous step
        trial = c["young"] * (e - theta - eps_p)
        if abs(trial) > c["A"]:
            dp = (abs(trial) - c["A"]) / c["young"]
            eps_p += np.sign(trial) * dp
            p += dp
            trial = np.sign(trial) * c["A"]
            T += c["chi"] * dp * c["A"] / (eb.RHO * c["cp"])
        sigma = trial
        e_prev = e
    lateral = -c["nu"] * sigma / c["young"] - 0.5 * eps_p + theta
    return sigma, lateral, T, e_prev, theta


def test_free_bar_keeps_its_stress_and_takes_the_lagged_expansion_as_strain(tmp_path):
    e_end = E_STEP * N
    ramp = {"type": "ramp", "start": 0.0, "end": e_end, "t_start": 0.0, "t_end": float(N)}
    bcs = [
        *eb.dirichlet("free", 1),
        {"field": "displacement", "region": "x1", "components": ["x"], "value": ramp},
    ]
    mgr = eb.run(_raw(tmp_path, [_card()], (0,), bcs))
    sigma, lateral, T_end, e_last, theta = _uniaxial_stress_reference(
        CARD, E_STEP * np.arange(1, N + 1)
    )
    stress = mgr.fields.to_original_numpy("Stress")
    expected = np.array([sigma, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(
        stress, np.broadcast_to(expected, stress.shape), rtol=RTOL, atol=RTOL * _scale()
    )
    strain = mgr.fields.to_original_numpy("Strain")
    np.testing.assert_allclose(strain[..., 0], e_last, rtol=1e-12)
    np.testing.assert_allclose(strain[..., 1], lateral, rtol=1e-9)
    np.testing.assert_allclose(strain[..., 2], lateral, rtol=1e-9)
    # Plastic flow is isochoric: the volume change beyond the elastic one is 3 theta.
    vol = strain[..., :3].sum(axis=-1) - (1 - 2 * CARD["nu"]) * sigma / CARD["young"]
    np.testing.assert_allclose(vol, 3.0 * theta, rtol=1e-8)
    assert theta > 1e-5
    np.testing.assert_allclose(mgr.fields.to_original_numpy("El_Temp0"), T_end, rtol=1e-13)


def test_refining_the_step_converges_to_the_unlagged_expansion_at_first_order(tmp_path):
    errors = {}
    for steps in (N, 2 * N):
        e_step = E_STEP * N / steps
        raw = _raw(
            tmp_path / str(steps),
            [_card()],
            (0,),
            steps=steps,
            e_step=e_step,
        )
        stress = eb.run(raw).fields.to_original_numpy("Stress")
        increments = _small_strain_increments(steps, e_step)
        lagged, *_ = reference(CARD, increments)
        unlagged, *_ = reference(CARD, increments, lagged=False)
        np.testing.assert_allclose(
            stress, np.broadcast_to(lagged, stress.shape), rtol=RTOL, atol=RTOL * _scale()
        )
        errors[steps] = np.abs(stress[0, 0] - unlagged).max()
    assert errors[N] > 1e-3 * CARD["A"]
    np.testing.assert_allclose(errors[N] / errors[2 * N], 2.0, rtol=1e-6)


@pytest.mark.bit_identity
def test_switch_off_is_bitwise_the_zero_coefficient_run(tmp_path):
    """Quasi-static; implicit dynamics runs the same return map and eigenstrain kernels."""
    results = {}
    for label, eigenstrains in (("off", ()), ("zero", ("thermal",))):
        raw = _raw(
            tmp_path / label,
            [_card(alpha=0.0)],
            (0,),
            eigenstrains=eigenstrains,
        )
        mgr = eb.run(raw)
        results[label] = {n: mgr.fields.to_original_numpy(n) for n in ("Stress", "PEEQ", "El_Temp")}
    assert results["off"]["PEEQ"].max() > 1e-3
    for name, value in results["off"].items():
        np.testing.assert_array_equal(results["zero"][name], value, err_msg=name)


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


def test_eos_card_takes_the_lagged_reference(tmp_path):
    """These routes take the pressure from the elastic bulk modulus, so the same reference holds.

    The route never reads the EOS, under implicit dynamics no more than quasi-statically.
    """
    mgr = eb.run(_raw(tmp_path, [_card(eos=GRUNEISEN)], (0,)))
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
