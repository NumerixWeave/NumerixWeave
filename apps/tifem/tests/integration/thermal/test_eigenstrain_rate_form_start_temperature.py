"""Rate-form eigenstrain increments from the committed per-point start temperature ``EigTemp0``.

The rate-form plastic integrator forms ``eps*(T) - eps*(EigTemp0)``: ``T`` is the temperature the
mechanics sees now, ``EigTemp0`` the temperature the accepted stress was computed with,
initialised to the card's stress-free temperature and committed only on step acceptance.

- Implicit dynamics (one mechanical solve per step, before the thermal step): the mechanics of
  step ``n`` sees the temperature at the end of step ``n - 1``, so under a prescribed ramp on a
  clamped bar the stress after every step ``n`` is ``-3 K alpha (T(t_{n-1}) - T_sf)`` and the
  displacement stays zero (the same lag as the elastic routes), with ``T_sf`` below the initial
  temperature so the initial eigenstrain enters too.
- Quasi-static stagger with conduction over several steps: the rate form carries exactly the
  eigenstrain of the temperature its last pass used, as the total-form elastic route does, so
  the two agree at every Gauss point with no drift.
- Initial temperature above the stress-free one: the initial eigenstrain enters through the
  return map on the first step. Free body: zero stress, strain ``alpha (T_init - T_sf)``;
  clamped: ``-3 K alpha dT``; uniaxially clamped and large enough to yield, then cooled until it
  yields in reverse: an independent 1-D return map (linear isotropic hardening).
- A forced failed step, rolled back and retried with a cut dt, and a mid-run restart from a
  checkpoint: neither commits an increment twice.
- Two-card grouped bars (distinct moduli, coefficients and stress-free temperatures) under
  implicit dynamics and with initial temperatures away from the stress-free ones, with an
  owner-swap check. The initial-temperature case runs two steps of a ramp, so every group
  also commits its start temperature and takes a second increment from it; one owner there is
  a Johnson-Cook card with an EOS block (these routes never read the EOS, so it takes the full
  eigenstrain).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ALPHA = 1.2e-5
RTOL = 1e-10
# Yield stress far above every thermal stress here: the return map stays elastic.
ELASTIC_POWER_LAW = {
    "sigma0": 5.0e10,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}


def _plastic_card(mid=0, *, plastic=None, kind="PowerLawModel", **kw):
    card = eb.card(mid, kind=kind, plastic=dict(plastic or ELASTIC_POWER_LAW), **kw)
    card["Thermal"]["QT_factor"] = 0.0
    return card


def _assert_close(got, expected):
    expected = np.broadcast_to(np.asarray(expected, dtype=float), got.shape)
    scale = np.abs(expected).max()
    assert scale > 1e6
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=RTOL * scale)


def _pressure(p):
    return [p, p, p, 0.0, 0.0, 0.0]


# Implicit dynamics: T 300 -> 450 K over three 1 s steps on every node, stress-free at 280 K.
RAMP = (300.0, 450.0)
STEPS = 3
T_SEEN = RAMP[0] + (RAMP[1] - RAMP[0]) * (STEPS - 1) / STEPS  # T(t_{N-1}) = 400 K
T_SF_DYN = 280.0


def _dynamic_raw(tmp_path, cards, owners, formulation="small_strain", steps=STEPS, ramp=RAMP):
    mesh = eb.write_bar(tmp_path / "bar.inp", owners)
    return eb.bar_config(
        mesh,
        tmp_path / "out",
        cards,
        eb.dirichlet("clamped", len(owners)),
        t0=ramp[0],
        formulation=formulation,
        analysis="implicit_dynamic",
        steps=steps,
        temperature_ramp=ramp,
    )


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_implicit_dynamic_sees_the_previous_step_temperature(tmp_path, monkeypatch, formulation):
    """Clamped (F = I), so the corotational route has no rotation and the same closed form.

    Each step ``n`` carries the eigenstress of ``T(t_{n-1})`` and the body never moves: checked
    after every step, not only the last.
    """
    record = eb.record_mechanical_steps(monkeypatch)
    raw = _dynamic_raw(tmp_path, [_plastic_card(t_sf=T_SF_DYN)], (0, 0), formulation)
    mgr = eb.run(raw)
    assert sorted(record) == list(range(1, STEPS + 1))
    scale = 3.0 * eb.BULK * ALPHA * (RAMP[1] - T_SF_DYN)
    for n in range(1, STEPS + 1):
        u, stress, _x = record[n]
        assert not np.any(u)
        t_seen = RAMP[0] + (RAMP[1] - RAMP[0]) * (n - 1) / STEPS
        expected = np.array(_pressure(-3.0 * eb.BULK * ALPHA * (t_seen - T_SF_DYN)))
        np.testing.assert_allclose(
            stress, np.broadcast_to(expected, stress.shape), rtol=0.0, atol=RTOL * scale
        )
    sim = eb.mech_sim(mgr)
    np.testing.assert_allclose(sim.Temperature.to_numpy(), RAMP[1], rtol=1e-12)
    _assert_close(
        mgr.fields.to_original_numpy("Stress"),
        _pressure(-3.0 * eb.BULK * ALPHA * (T_SEEN - T_SF_DYN)),
    )
    # The committed start temperature is the one the last accepted mechanics used.
    np.testing.assert_allclose(mgr.fields.to_original_numpy("EigTemp0"), T_SEEN, rtol=1e-14)
    assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)


def test_quasi_static_conduction_has_no_drift_against_the_total_form(tmp_path):
    """Rate form and total-form elastic route, same conduction history over six steps.

    The thermal problem does not depend on the mechanics (no heat source), so both runs see the
    same temperatures pass for pass. The rate form telescopes to ``eps*(T_last) - eps*(T_sf)``
    and must match the elastic route's ``eps*(T_last) - eps*(T_sf)`` at every Gauss point.
    """
    t0, t_hot, nx, t_sf = 300.0, 500.0, 4, 290.0
    stresses, temperatures = {}, {}
    for label in ("rate_form", "elastic"):
        mesh = eb.write_bar(tmp_path / label / "bar.inp", (0,) * nx)
        card = _plastic_card(t_sf=t_sf) if label == "rate_form" else eb.card(0, t_sf=t_sf)
        raw = eb.bar_config(
            mesh, tmp_path / label / "out", [card], eb.dirichlet("clamped", nx), t0=t0, steps=6
        )
        raw["boundary_conditions"]["dirichlet"].append(
            {"field": "temperature", "region": "x0", "value": t_hot}
        )
        raw["solver"]["time"] = {"total": 6.0e4, "dt": 1.0e4}
        mgr = eb.run(raw)
        stresses[label] = mgr.fields.to_original_numpy("Stress")
        temperatures[label] = mgr.fields.to_original_numpy("Temperature")
        if label == "rate_form":
            np.testing.assert_array_equal(
                mgr.fields.to_original_numpy("EigTemp0"), mgr.fields.to_original_numpy("EigTemp")
            )
    np.testing.assert_array_equal(temperatures["rate_form"], temperatures["elastic"])
    T = temperatures["elastic"]
    assert T.max() - T.min() > 50.0  # conduction made the field non-uniform
    ref = stresses["elastic"]
    assert np.ptp(ref[:, :, 0]) > 1e6
    _assert_close(stresses["rate_form"], ref)


T_INIT, T_SF = 400.0, 300.0
THETA0 = ALPHA * (T_INIT - T_SF)


def _start_raw(tmp_path, case, cards=None, owners=(0, 0), steps=1, **kw):
    mesh = eb.write_bar(tmp_path / "bar.inp", owners)
    return eb.bar_config(
        mesh,
        tmp_path / "out",
        cards or [_plastic_card(t_sf=T_SF)],
        eb.dirichlet(case, len(owners)),
        t0=T_INIT,
        steps=steps,
        **kw,
    )


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_initial_eigenstrain_free_body(tmp_path, formulation):
    mgr = eb.run(_start_raw(tmp_path, "free", formulation=formulation))
    stress = mgr.fields.to_original_numpy("Stress")
    np.testing.assert_allclose(stress, 0.0, atol=RTOL * eb.E_PA * THETA0)
    strain = mgr.fields.to_original_numpy("Strain")
    if formulation == "small_strain":
        expected = THETA0
    else:
        # Green-Lagrange strain of the free stretch. The corotational rate form integrates the
        # midpoint rate 2 (l1 - l0) / (l1 + l0) = theta, so the stretch is (1 + theta/2)/(1 - theta/2).
        stretch = (1.0 + THETA0 / 2.0) / (1.0 - THETA0 / 2.0)
        expected = 0.5 * (stretch**2 - 1.0)
    np.testing.assert_allclose(strain[..., :3], expected, rtol=RTOL)
    np.testing.assert_allclose(strain[..., 3:], 0.0, atol=RTOL * THETA0)
    np.testing.assert_allclose(mgr.fields.to_original_numpy("EigTemp0"), T_INIT, rtol=1e-14)


def test_initial_eigenstrain_clamped(tmp_path):
    mgr = eb.run(_start_raw(tmp_path, "clamped"))
    _assert_close(mgr.fields.to_original_numpy("Stress"), _pressure(-3.0 * eb.BULK * THETA0))


# Linear isotropic hardening without rate or temperature sensitivity (T stays below T_ref):
# R(p) = A + B max(p, 1e-12).
HARDENING = {
    "A": 1.5e8,
    "B": 1.0e9,
    "n": 1.0,
    "C": 0.0,
    "m": 1.0,
    "edot0": 1.0,
    "T_ref": 2000.0,
    "T_melt": 3000.0,
}
# Temperature path: held at T_INIT for the first step, then cooled to 250 K.
T_TABLE = [[0.0, T_INIT], [1.0, T_INIT], [4.0, 250.0]]


def _uniaxial_reference(temperatures, t_sf=T_SF, young=eb.E_PA, A=HARDENING["A"], B=HARDENING["B"]):
    """Uniaxial stress, zero axial strain, J2 linear isotropic hardening, 1-D return map.

    ``sigma = E (-theta - eps_p)``; the stress-free start (theta = 0 at ``t_sf``) takes the
    first step's eigenstrain as one increment.
    """
    sigma, p, eps_p, theta = 0.0, 0.0, 0.0, 0.0
    out = []
    for T in temperatures:
        theta_new = ALPHA * (T - t_sf)
        trial = sigma - young * (theta_new - theta)
        theta = theta_new
        f = abs(trial) - (A + B * max(p, 1e-12))
        if f > 0.0:
            dp = (abs(trial) - A - B * p) / (young + B)
            p += dp
            eps_p += np.sign(trial) * dp
            trial -= np.sign(trial) * young * dp
        sigma = trial
        out.append((sigma, p))
    return out


def test_initial_eigenstrain_yields_then_reverses_against_a_1d_return_map(tmp_path):
    card = _plastic_card(kind="JohnsonCook", plastic=HARDENING, t_sf=T_SF)
    raw = _start_raw(tmp_path, "uniaxial", cards=[card], steps=4)
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "temperature", "region": "all", "value": {"type": "tabular", "table": T_TABLE}}
    )
    mgr = eb.run(raw)
    temps = [T_INIT, 350.0, 300.0, 250.0]
    history = _uniaxial_reference(temps)
    sigma, p = history[-1]
    # The reference really yields on the first step and again in reverse.
    assert history[0][1] > 1e-4 and history[-1][1] > history[1][1] + 1e-5
    stress = mgr.fields.to_original_numpy("Stress")
    # rtol 1e-9: the hardening return map and the lateral equilibrium iterate to about 2e-10.
    np.testing.assert_allclose(stress[..., 0], sigma, rtol=1e-9)
    np.testing.assert_allclose(stress[..., 1:], 0.0, atol=1e-8 * abs(sigma))
    np.testing.assert_allclose(mgr.fields.to_original_numpy("PEEQ"), p, rtol=1e-9)
    np.testing.assert_allclose(mgr.fields.to_original_numpy("EigTemp0"), 250.0, rtol=1e-14)


def _cutback_run(tmp_path, monkeypatch, fail_step):
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

    raw = _dynamic_raw(
        tmp_path, [_plastic_card(t_sf=T_SF_DYN)], (0, 0), steps=4, ramp=(300.0, 500.0)
    )
    mgr = eb.build(raw)
    strategy = mgr.strategy
    calls = []
    real_step = MechanicalSubSolver.step

    def step(self, t, dt):
        index = strategy._step_count
        first = not any(c == index for c, _ in calls)
        calls.append((index, dt))
        result = real_step(self, t, dt)
        # The real solve ran (and wrote EigTemp, Stress, ...) before the failure is reported.
        return (
            dataclasses.replace(result, converged=False) if index == fail_step and first else result
        )

    monkeypatch.setattr(MechanicalSubSolver, "step", step)
    try:
        mgr.run()
    finally:
        monkeypatch.undo()
    # Read now: the next build resets the Taichi runtime.
    state = {name: mgr.fields.to_original_numpy(name) for name in ("Stress", "EigTemp0")}
    return state, calls


def test_failed_step_rollback_commits_no_increment_twice(tmp_path, monkeypatch):
    plain, plain_calls = _cutback_run(tmp_path / "plain", monkeypatch, fail_step=-1)
    cut, cut_calls = _cutback_run(tmp_path / "cut", monkeypatch, fail_step=3)
    assert [dt for _s, dt in plain_calls] == [1.0] * 4
    assert [dt for s, dt in cut_calls if s == 3] == pytest.approx([1.0, 0.5, 0.5])
    # The last mechanics (step 4) sees T(3) = 450 K on both grids.
    expected = _pressure(-3.0 * eb.BULK * ALPHA * (450.0 - T_SF_DYN))
    for state in (plain, cut):
        _assert_close(state["Stress"], expected)
        np.testing.assert_allclose(state["EigTemp0"], 450.0, rtol=1e-14)
    np.testing.assert_allclose(cut["Stress"], plain["Stress"], rtol=RTOL, atol=RTOL * 1e8)


def test_restart_restores_the_committed_start_temperature(tmp_path):
    directory = tmp_path / "ckpt"

    def raw_for(label):
        raw = _start_raw(tmp_path / label, "clamped", steps=4, temperature_ramp=(T_INIT, 520.0))
        return raw

    full = raw_for("full")
    full["restart"] = {"checkpoint_frequency": 2, "checkpoint_directory": str(directory)}
    reference = eb.run(full).fields.to_original_numpy("Stress")  # before the next reset
    with np.load(directory / "step_00000002" / "fields.npz") as data:
        saved = data["EigTemp0"].copy()
        saved_stress = data["Stress"].copy()
    # The run loop counts steps from 0: checkpoint 2 holds the state after three accepted
    # steps, whose committed temperature is T(3) = 490 K, not the stress-free one.
    np.testing.assert_allclose(saved, 490.0, rtol=1e-14)

    resumed = raw_for("resumed")
    resumed["restart"] = {"restart_from": str(directory), "restart_step": 2}
    mgr = eb.build(resumed)
    mgr.strategy.initialize()
    assert mgr.strategy._checkpoint_load()[0] == 2
    np.testing.assert_array_equal(eb.mech_sim(mgr).EigTemp0.to_numpy(), saved)
    np.testing.assert_array_equal(eb.mech_sim(mgr).Stress0.to_numpy(), saved_stress)

    resumed_stress = eb.run(resumed).fields.to_original_numpy("Stress")
    expected = _pressure(-3.0 * eb.BULK * ALPHA * (520.0 - T_SF))
    for stress in (reference, resumed_stress):
        _assert_close(stress, expected)
    np.testing.assert_allclose(
        resumed_stress, reference, rtol=RTOL, atol=RTOL * eb.E_PA * ALPHA * 220.0
    )


# Grouped: three elements owned (7, 101, 7).
OWNERS = (7, 101, 7)
CARDS = {
    7: {"young": 2.0e11, "nu": 0.30, "alpha": 1.2e-5, "t_sf": 280.0},
    101: {"young": 7.0e10, "nu": 0.33, "alpha": 2.3e-5, "t_sf": 350.0},
}


def _grouped_cards():
    return [
        _plastic_card(mid, alpha=c["alpha"], t_sf=c["t_sf"], young=c["young"], nu=c["nu"])
        for mid, c in CARDS.items()
    ]


def _check_owners(stress, pressure_of):
    def rows(cards):
        return np.array([_pressure(pressure_of(cards[o])) for o in OWNERS])

    expected = rows(CARDS)
    swapped = rows({7: CARDS[101], 101: CARDS[7]})
    scale = np.abs(expected).max()
    for gp in range(stress.shape[1]):
        np.testing.assert_allclose(stress[:, gp, :], expected, rtol=RTOL, atol=RTOL * scale)
        assert not np.allclose(stress[:, gp, :], swapped, rtol=1e-6, atol=1e-6 * scale)


def _bulk(c):
    return c["young"] / (3.0 * (1.0 - 2.0 * c["nu"]))


def test_grouped_implicit_dynamic_reads_each_owner(tmp_path):
    mgr = eb.run(_dynamic_raw(tmp_path, _grouped_cards(), OWNERS))
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _check_owners(
        mgr.fields.to_original_numpy("Stress"),
        lambda c: -3.0 * _bulk(c) * c["alpha"] * (T_SEEN - c["t_sf"]),
    )


# An elastic-regime Johnson-Cook card with a Gruneisen EOS block. These routes take the pressure
# from the elastic bulk modulus and never read the EOS, so the card takes the full eigenstrain.
JOHNSON_COOK = {
    "A": 5.0e10,
    "B": 2.75e8,
    "n": 0.36,
    "C": 0.022,
    "m": 1.0,
    "edot0": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}
GRUNEISEN = {"eos_type": "Gruneisen", "rho0": eb.RHO, "C0": 4570.0, "S1": 1.49, "gamma0": 1.93}


def test_grouped_initial_eigenstrain_reads_each_owner(tmp_path):
    """Owner 101 is a Johnson-Cook card with an EOS block, owner 7 a power-law card.

    Two steps of a ramp from the initial temperature: the first takes each owner's initial
    eigenstrain, the second an increment from the committed ``EigTemp0`` of every group.
    """
    t_end = T_INIT + 50.0
    c = CARDS[101]
    cards = [
        _grouped_cards()[0],
        _plastic_card(
            101,
            kind="JohnsonCook",
            plastic=JOHNSON_COOK,
            eos=dict(GRUNEISEN),
            alpha=c["alpha"],
            t_sf=c["t_sf"],
            young=c["young"],
            nu=c["nu"],
        ),
    ]
    raw = _start_raw(
        tmp_path, "clamped", cards=cards, owners=OWNERS, steps=2, temperature_ramp=(T_INIT, t_end)
    )
    mgr = eb.run(raw)
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    t0 = mgr.fields.to_original_numpy("EigTemp0")
    np.testing.assert_allclose(t0, t_end, rtol=1e-14)
    _check_owners(
        mgr.fields.to_original_numpy("Stress"),
        lambda c: -3.0 * _bulk(c) * c["alpha"] * (t_end - c["t_sf"]),
    )
    assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)


def test_grouped_start_temperature_is_each_owner_stress_free_temperature(tmp_path):
    """Before any step, each element's ``EigTemp0`` is its own card's stress-free temperature."""
    mgr = eb.build(_start_raw(tmp_path, "clamped", cards=_grouped_cards(), owners=OWNERS))
    t0 = mgr.fields.to_original_numpy("EigTemp0")
    expected = np.array([CARDS[o]["t_sf"] for o in OWNERS])[:, None]
    np.testing.assert_array_equal(t0, np.broadcast_to(expected, t0.shape))
    swapped = np.array([CARDS[{7: 101, 101: 7}[o]]["t_sf"] for o in OWNERS])[:, None]
    assert not np.array_equal(t0, np.broadcast_to(swapped, t0.shape))


# Flag-off: with no eigenstrain listed the rate-form run is bitwise what it was with the switch
# on and every coefficient zero (same kernels, the new fields unused). A flowing small-strain
# quasi-static stagger; the corotational, implicit-dynamic and grouped routes run the same
# eigenstrain kernels and are checked against references elsewhere in this file and in
# test_eigenstrain_adiabatic_drive.py.
FLOWING = {
    "sigma0": 3.0e8,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}


@pytest.mark.bit_identity
def test_switch_off_is_bitwise_the_zero_coefficient_run(tmp_path):
    results = {}
    for label, eigenstrains in (("off", ()), ("zero", ("thermal",))):
        card = eb.card(0, kind="PowerLawModel", plastic=dict(FLOWING), alpha=0.0, t_sf=None)
        card["Elastic"]["E"] = 2.0e11
        mesh = eb.write_bar(tmp_path / label / "bar.inp", (0, 0))
        raw = eb.bar_config(
            mesh,
            tmp_path / label / "out",
            [card],
            eb.dirichlet("pulled", 2, end=0.008),
            eigenstrains=eigenstrains,
            t0=300.0,
            steps=2,
        )
        mgr = eb.run(raw)
        results[label] = {
            name: mgr.fields.to_original_numpy(name) for name in ("Stress", "PEEQ", "El_Temp")
        }
    assert results["off"]["PEEQ"].max() > 1e-3  # it flowed
    for name, value in results["off"].items():
        np.testing.assert_array_equal(results["zero"][name], value, err_msg=name)
