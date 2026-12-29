"""Cohesive ``eta_visc`` from the config through ``UnifiedSimManager`` (quasi-static route).

Demo 24 (two elastic HEX8 columns bonded by a cohesive quad4 interface) with a strength low
enough that the interface softens within the ramp: ``eta_visc > 0`` needs the experimental
opt-in, is reported in ``run_metadata.json``, is refused off the quasi-static route, changes
the result, and commits the backward-Euler recurrence over the substeps of a cut-back; with
``eta_visc = 0`` the result does not depend on the time increment the strategy hands the law.

The last test runs an inviscid interface with the thermal PDE at constant temperature: its
committed history is that of the run without it.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest
import taichi as ti
import yaml
from pydantic import ValidationError

from nw_capabilities.experimental import ExperimentalOptionWarning
from tifem.capabilities.authoring_data.source_inventory import find_repo_root
from tifem.Sim_managers.config.schema import SimConfig

_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

EXPERIMENTAL = "materials[1].Cohesive.eta_visc"
FRACTION = "solver.time.cutback.max_cohesive_damage_fraction"


@pytest.fixture(autouse=True)
def ti_scope():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)


def _raw(tmp_path, eta_visc: float, *, opt_in: bool) -> dict:
    """Demo 24 with sigma_n = 1 MPa and G_Ic = 100 J/m^2.

    The arms (series stiffness about 1e11 N/m) bring the interface to onset near a far-field
    opening of 1e-5 m, the first of ten steps of the 1e-4 m ramp, and its softening slope
    (about 5e9 N/m) stays far below the arm stiffness, so displacement control follows the
    softening branch without snap-back.
    """
    demo = find_repo_root() / "examples" / "fem" / "demos" / "24_cohesive_interface"
    raw = yaml.safe_load((demo / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(demo / raw["mesh"]["file"])
    raw["output"]["directory"] = str(tmp_path / f"out_{eta_visc:g}")
    cohesive = raw["materials"][1]["Cohesive"]
    cohesive.update(sigma_n=1.0e6, G_Ic=100.0, eta_visc=eta_visc)
    if opt_in:
        raw["allow_experimental"] = True
    return raw


def _run(raw: dict) -> tuple[np.ndarray, np.ndarray]:
    """Run the manager; return the final displacement and the committed cohesive damage."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.run()
    sim = manager.strategy._mech_op.sim
    return sim.Displacement.to_numpy(), sim.cohesive_element.damage.to_numpy()


def test_viscosity_needs_the_opt_in(tmp_path):
    with pytest.raises(ValidationError) as caught:
        SimConfig(**_raw(tmp_path, 0.05, opt_in=False))
    assert EXPERIMENTAL in str(caught.value)
    assert "allow_experimental: true" in str(caught.value)


def test_damage_limit_requires_opt_in_viscosity_and_retries(tmp_path):
    for opt_in, eta, enabled in [(False, 0.05, True), (True, 0.0, True), (True, 0.05, False)]:
        raw = _raw(tmp_path, eta, opt_in=opt_in)
        raw["solver"]["time"]["cutback"] = {
            "enabled": enabled,
            "max_cohesive_damage_fraction": 0.35,
        }
        with pytest.raises(ValidationError) as caught:
            SimConfig(**raw)
        assert FRACTION in str(caught.value)


@pytest.mark.parametrize("etas", [(0.0, 0.05), (0.05, 0.0), (0.01, 0.05)])
def test_damage_limit_checks_all_cohesive_cards(tmp_path, etas):
    raw = _raw(tmp_path, etas[0], opt_in=True)
    extra = _raw(tmp_path, etas[1], opt_in=True)["materials"][1]
    raw["materials"].append(dict(extra, id=2, regions=[101]))
    raw["solver"]["time"]["cutback"] = {"max_cohesive_damage_fraction": 0.073}
    if all(etas):
        assert SimConfig(**raw).solver.time.cutback.max_cohesive_damage_fraction == 0.073
    else:
        with pytest.raises(ValidationError, match="every cohesive card"):
            SimConfig(**raw)


def test_damage_limit_retries_before_commit(tmp_path, monkeypatch):
    from tifem.Elements.CohesiveInterface import CohesiveInterface

    cap = 0.35
    raw = _raw(tmp_path, 0.05, opt_in=True)
    raw["solver"]["time"]["cutback"] = {"max_cohesive_damage_fraction": cap}
    check = CohesiveInterface.exceeds_damage_fraction
    attempts = []

    def record(self, X, U, dt, limit):
        rejected = check(self, X, U, dt, limit)
        attempts.append((self.damage.to_numpy(), self.damage_new.to_numpy(), dt, rejected))
        return rejected

    monkeypatch.setattr(CohesiveInterface, "exceeds_damage_fraction", record)
    with pytest.warns(ExperimentalOptionWarning, match=FRACTION):
        _, final = _run(raw)
    metadata = json.loads((tmp_path / "out_0.05" / "run_metadata.json").read_text())
    assert FRACTION in metadata["experimental_options"]
    committed = np.zeros_like(final)
    elapsed = 0.0
    cuts = 0
    for old, trial, dt, rejected in attempts:
        np.testing.assert_array_equal(old, committed)
        if rejected:
            assert np.any(trial - old > cap * (1 - old))
            cuts += 1
        else:
            assert np.all(trial - old <= cap * (1 - old) + 1e-15)
            committed = trial
            elapsed += dt
    assert cuts > 0
    assert elapsed == pytest.approx(1.0)
    np.testing.assert_array_equal(final, committed)


def test_damage_limit_exhaustion_names_the_cause(tmp_path):
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    raw = _raw(tmp_path, 0.05, opt_in=True)
    raw["solver"]["time"]["cutback"] = {"max_cohesive_damage_fraction": 1e-5, "max_cuts": 1}
    with (
        pytest.warns(ExperimentalOptionWarning),
        pytest.raises(CutbackBudgetExhausted, match="max_cohesive_damage_fraction"),
    ):
        _run(raw)


def test_viscosity_changes_the_result_and_is_reported(tmp_path):
    u_ri, d_ri = _run(_raw(tmp_path, 0.0, opt_in=False))
    raw = _raw(tmp_path, 0.05, opt_in=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        u_v, d_v = _run(raw)

    # The ramp softens the interface; with eta_visc = dt / 2 each step closes two thirds of the
    # gap to the rate-independent damage, so the viscous damage lags it.
    assert d_ri.max() > 0.5
    assert 0.0 < d_v.max() < d_ri.max()
    assert not np.array_equal(u_v, u_ri)

    reported = [w for w in caught if issubclass(w.category, ExperimentalOptionWarning)]
    assert len(reported) == 1 and EXPERIMENTAL in str(reported[0].message)
    metadata = json.loads((tmp_path / "out_0.05" / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["experimental_options"] == [EXPERIMENTAL]


def test_zero_viscosity_does_not_read_the_time_increment(tmp_path, monkeypatch):
    """eta_visc = 0 gives the same result, bit for bit, as a run whose cohesive law sees dt = 0."""
    from tifem.fe_operators.adapters import MechanicalOperatorPartial

    u, d = _run(_raw(tmp_path, 0.0, opt_in=False))
    assert d.max() > 0.5

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    monkeypatch.setattr(MechanicalOperatorPartial, "set_time_increment", lambda self, dt: None)
    raw = _raw(tmp_path, 0.0, opt_in=False)
    raw["output"]["directory"] += "_dt0"
    u0, d0 = _run(raw)
    np.testing.assert_array_equal(u, u0)
    np.testing.assert_array_equal(d, d0)


@pytest.mark.parametrize("route", ["explicit_dynamic", "implicit_dynamic", "thermal"])
def test_viscosity_is_refused_off_the_quasi_static_route(tmp_path, route):
    """Explicit dynamics (also with phase field or GTN), implicit dynamics and the
    thermo-mechanical stagger do not hand the law a step's increment: a positive eta_visc fails."""
    raw = _raw(tmp_path, 0.05, opt_in=True)
    if route == "thermal":
        raw["physics"]["thermal"] = {"enabled": True}
    else:
        raw["physics"]["mechanics"]["analysis_type"] = route
    with pytest.raises(ValidationError) as caught:
        SimConfig(**raw)
    assert f"{EXPERIMENTAL}=0.05 is admitted only on the quasi-static" in str(caught.value)


@pytest.mark.parametrize("tangent", ["assembled", "matrix_free"])
def test_cut_back_substeps_commit_the_backward_euler_recurrence(tmp_path, monkeypatch, tangent):
    """A forced cut-back gives unequal accepted substeps; each commit is
    d_{k+1} = d_k + w_k (d_ri - d_k), w_k = dt_k / (eta + dt_k), with dt_k that substep's length.

    The fifth Newton solve is reported failed: that attempt commits nothing and is retried at
    0.3 of the step, which then grows. d_ri is the rate-independent damage at the committed
    displacement, from the same element with a step long enough that w = 1.
    """
    from tifem.fe_operators.adapters import MechanicalOperatorPartial
    from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    eta = 0.05
    raw = _raw(tmp_path, eta, opt_in=True)
    raw["mesh"]["cohesive_tangent"] = tangent
    raw["solver"]["time"]["cutback"] = {"enabled": True, "factor": 0.3}

    solves = {"n": 0}
    newton_solve = QuasiStaticStrategy._newton_solve

    def failing_once(self, r_ref=None):
        converged, iters, r_norm = newton_solve(self, r_ref=r_ref)
        solves["n"] += 1
        if solves["n"] == 5:
            self._last_newton_diagnostics["status"] = "failed"
            return False, iters, r_norm
        return converged, iters, r_norm

    commits = []
    commit_step = MechanicalOperatorPartial.commit_step

    def recording(self, state=None):
        sim = state if state is not None else self.sim
        coh = self._cohesive
        dt = self._time_increment
        d_k = coh.damage.to_numpy().copy()
        coh._force_pass1(sim.position, sim.Displacement, 1.0e300)
        d_ri = coh.damage_new.to_numpy().copy()
        commit_step(self, state)
        commits.append((dt, d_k, d_ri, coh.damage.to_numpy().copy()))

    monkeypatch.setattr(QuasiStaticStrategy, "_newton_solve", failing_once)
    monkeypatch.setattr(MechanicalOperatorPartial, "commit_step", recording)
    manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.run()

    assert len(commits) == solves["n"] - 1
    dts = np.array([c[0] for c in commits])
    np.testing.assert_allclose(dts.sum(), 1.0, rtol=1e-12)
    cut = dts[dts < 0.1 * (1.0 - 1e-9)]
    assert cut.size >= 3 and cut.max() - cut.min() > 0.005
    nontrivial = 0
    for dt, d_k, d_ri, d_next in commits:
        w = dt / (eta + dt)
        np.testing.assert_allclose(d_next, d_k + w * (d_ri - d_k), rtol=1e-12, atol=1e-15)
        nontrivial += dt < 0.1 * (1.0 - 1e-9) and (d_ri - d_k).max() > 0.01
    assert nontrivial >= 2
    # The increment belongs to an attempt: between steps no time passes.
    assert manager.strategy._mech_op._time_increment == 0.0


def test_a_shorter_last_step_reaches_the_ramp_end_and_restarts(tmp_path, monkeypatch):
    """``dt`` = 0.08 does not divide the ramp time 1.0: 12 steps and one of 0.04.

    The ramp reaches its end value, the last commit follows the backward-Euler recurrence of
    the viscous law with w = 0.04 / (eta + 0.04), and a run restarted from the middle ends in
    the same state.
    """
    from tifem.fe_operators.adapters import MechanicalOperatorPartial
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    eta = 0.05
    checkpoints = tmp_path / "checkpoints"
    raw = _raw(tmp_path, eta, opt_in=True)
    raw["solver"]["time"] = {"total": 1.0, "dt": 0.08}
    raw["restart"] = {"checkpoint_frequency": 6, "checkpoint_directory": str(checkpoints)}

    commits = []
    commit_step = MechanicalOperatorPartial.commit_step

    def recording(self, state=None):
        sim = state if state is not None else self.sim
        coh = self._cohesive
        dt = self._time_increment
        d_k = coh.damage.to_numpy().copy()
        coh._force_pass1(sim.position, sim.Displacement, 1.0e300)
        d_ri = coh.damage_new.to_numpy().copy()
        commit_step(self, state)
        commits.append((dt, d_k, d_ri, coh.damage.to_numpy().copy()))

    with monkeypatch.context() as patched:
        patched.setattr(MechanicalOperatorPartial, "commit_step", recording)
        manager = UnifiedSimManager(config=SimConfig(**raw))
        manager.run()

    assert manager.strategy.step_count == 13 and manager.strategy.time == 1.0
    np.testing.assert_allclose([c[0] for c in commits], [0.08] * 12 + [0.04], rtol=1e-12)
    dt, d_k, d_ri, d_next = commits[-1]
    w = dt / (eta + dt)
    assert (d_ri - d_k).max() > 1e-9
    np.testing.assert_allclose(d_next, d_k + w * (d_ri - d_k), rtol=1e-12, atol=1e-15)
    sim = manager.strategy._mech_op.sim
    u, d = sim.Displacement.to_numpy(), sim.cohesive_element.damage.to_numpy()
    assert u[:, 2].max() == pytest.approx(1.0e-4, rel=1e-12)

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    raw["output"]["directory"] += "_restart"
    raw["restart"] = {"restart_from": str(checkpoints), "restart_step": 6}
    manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.run()
    assert manager.strategy.step_count == 13 and manager.strategy.time == 1.0
    sim = manager.strategy._mech_op.sim
    np.testing.assert_allclose(sim.Displacement.to_numpy(), u, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(sim.cohesive_element.damage.to_numpy(), d, rtol=0.0, atol=1e-8)


DRIVEN = "solver.time.cutback.max_cohesive_driven_damage"


def test_driven_bound_needs_the_opt_in_and_enabled_cutbacks(tmp_path):
    for opt_in, enabled in [(False, True), (True, False)]:
        raw = _raw(tmp_path, 0.05, opt_in=opt_in)
        raw["solver"]["time"]["cutback"] = {"enabled": enabled, "max_cohesive_driven_damage": 0.2}
        with pytest.raises(ValidationError) as caught:
            SimConfig(**raw)
        assert DRIVEN in str(caught.value)
    # Without viscosity the driven increment is the damage increment: admitted.
    raw = _raw(tmp_path, 0.0, opt_in=True)
    raw["solver"]["time"]["cutback"] = {"max_cohesive_driven_damage": 0.2}
    assert SimConfig(**raw).solver.time.cutback.max_cohesive_driven_damage == 0.2


@pytest.mark.parametrize("route", ["explicit_dynamic", "implicit_dynamic", "thermal"])
def test_driven_bound_is_refused_on_routes_that_do_not_enforce_it(tmp_path, route):
    """Only the stepped quasi-static strategy checks the bound; elsewhere it would be ignored."""
    raw = _raw(tmp_path, 0.0, opt_in=True)
    raw["solver"]["time"]["cutback"] = {"max_cohesive_driven_damage": 0.15}
    SimConfig(**raw)
    if route == "thermal":
        raw["physics"]["thermal"] = {"enabled": True}
    else:
        raw["physics"]["mechanics"]["analysis_type"] = route
    with pytest.raises(ValidationError) as caught:
        SimConfig(**raw)
    message = str(caught.value)
    assert DRIVEN in message and "enforced only by the quasi-static" in message
    assert ("thermo-mechanical stagger" if route == "thermal" else repr(route)) in message


def test_driven_bound_exhaustion_names_the_cause_and_keeps_the_committed_state(
    tmp_path, monkeypatch
):
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    history = ("damage", "max_delta", "opening_n", "opening_s")
    check = CohesiveInterface.driven_damage
    starts = []

    def record(self, X, U, dt):
        starts.append({name: getattr(self, name).to_numpy().copy() for name in history})
        return check(self, X, U, dt)

    monkeypatch.setattr(CohesiveInterface, "driven_damage", record)
    raw = _raw(tmp_path, 0.0, opt_in=True)
    raw["solver"]["time"]["cutback"] = {"max_cohesive_driven_damage": 1e-5, "max_cuts": 1}
    with (
        pytest.warns(ExperimentalOptionWarning, match=DRIVEN),
        pytest.raises(CutbackBudgetExhausted, match="max_cohesive_driven_damage=1e-05"),
    ):
        manager = UnifiedSimManager(config=SimConfig(**raw))
        manager.run()
    assert manager.strategy.cohesive_driven_rejections == 2  # the step and its one cut
    coh = manager.strategy._mech_op.sim.cohesive_element
    assert np.any(starts[-1]["opening_n"] != 0.0)  # an earlier step was committed
    for name in history:
        np.testing.assert_array_equal(getattr(coh, name).to_numpy(), starts[-1][name], name)


@pytest.mark.parametrize(
    ("demo", "solver_hash"),
    [
        ("24_cohesive_interface", "7e513b6b7bf5854a"),
        ("30_curved_beam_four_point", "5ec814ed94fb8886"),
    ],
)
def test_a_config_without_the_newer_solver_keys_keeps_its_solver_hash(tmp_path, demo, solver_hash):
    """The hashes were written before the driven bounds and ``solver.monolithic`` existed; an
    unset key is not hashed."""
    from tifem.Sim_managers.strategies.checkpoint import CheckpointLayout
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    path = find_repo_root() / "examples" / "fem" / "demos" / demo / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if demo.startswith("30"):  # its mesh is generated, not tracked
        mesh = tmp_path / "elbow_intact.inp"
        subprocess.run(
            [sys.executable, str(path.parent / "gen_mesh.py"), "--out", str(mesh)], check=True
        )
    else:
        mesh = path.parent / raw["mesh"]["file"]
    raw["mesh"]["file"] = str(mesh)
    raw["output"]["directory"] = str(tmp_path / "out")

    def hashed(raw):
        manager = UnifiedSimManager(config=SimConfig(**raw))
        return CheckpointLayout.from_components(manager.config, manager.components).identity[
            "solver_hash"
        ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        assert hashed(raw) == solver_hash
        if demo.startswith("24"):
            # A set bound is a solver setting like any other.
            raw["allow_experimental"] = True
            raw["solver"]["time"]["cutback"] = {"max_cohesive_driven_damage": 0.2}
            assert hashed(raw) != solver_hash


def test_driven_bound_off_is_never_evaluated_and_an_inert_bound_changes_nothing(
    tmp_path, monkeypatch
):
    from tifem.Elements.CohesiveInterface import CohesiveInterface

    check = CohesiveInterface.driven_damage

    def refuse(self, X, U, dt):
        raise AssertionError("the driven damage is evaluated with the bound off")

    monkeypatch.setattr(CohesiveInterface, "driven_damage", refuse)
    raw = _raw(tmp_path / "off", 0.05, opt_in=True)
    raw["restart"] = {"checkpoint_frequency": 5, "checkpoint_directory": str(tmp_path / "ck_off")}
    u_off, d_off = _run(raw)

    calls = []

    def count(self, X, U, dt):
        calls.append(dt)
        return check(self, X, U, dt)

    monkeypatch.setattr(CohesiveInterface, "driven_damage", count)
    raw = _raw(tmp_path / "on", 0.05, opt_in=True)
    raw["restart"] = {"checkpoint_frequency": 5, "checkpoint_directory": str(tmp_path / "ck_on")}
    raw["solver"]["time"]["cutback"] = {"max_cohesive_driven_damage": 1.0}
    with pytest.warns(ExperimentalOptionWarning, match=DRIVEN):
        u_on, d_on = _run(raw)
    assert len(calls) == 10
    np.testing.assert_array_equal(u_on, u_off)
    np.testing.assert_array_equal(d_on, d_off)
    metadata = json.loads((tmp_path / "on" / "out_0.05" / "run_metadata.json").read_text())
    assert metadata["cohesive_driven_damage"] == {
        "route": "stepped",
        "limit": 1.0,
        "rejected_attempts": 0,
    }
    # The bound adds no history: the checkpoints hold the same fields and values.
    for step in sorted(p.name for p in (tmp_path / "ck_off").iterdir()):
        with (
            np.load(tmp_path / "ck_off" / step / "fields.npz") as a,
            np.load(tmp_path / "ck_on" / step / "fields.npz") as b,
        ):
            assert sorted(a.files) == sorted(b.files)
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name], err_msg=name)


def test_driven_bound_holds_on_every_accepted_step(tmp_path, monkeypatch):
    from tifem.Elements.CohesiveInterface import CohesiveInterface

    bound = 0.05
    raw = _raw(tmp_path, 0.05, opt_in=True)
    raw["solver"]["time"]["cutback"] = {"max_cohesive_driven_damage": bound}
    check = CohesiveInterface.driven_damage
    attempts = []

    def record(self, X, U, dt):
        driven = check(self, X, U, dt)
        attempts.append((float(driven.max()), dt))
        return driven

    monkeypatch.setattr(CohesiveInterface, "driven_damage", record)
    with pytest.warns(ExperimentalOptionWarning, match=DRIVEN):
        _run(raw)
    rejected = [a for a in attempts if a[0] > bound]
    accepted = [a for a in attempts if a[0] <= bound]
    assert rejected and max(a[0] for a in accepted) > 0.5 * bound
    assert sum(dt for _, dt in accepted) == pytest.approx(1.0)
    metadata = json.loads((tmp_path / "out_0.05" / "run_metadata.json").read_text())
    assert metadata["cohesive_driven_damage"]["rejected_attempts"] == len(rejected)


# Prescribed opening at the end of each step [m]: into softening twice, unload, reload below the
# largest opening, reload past it.
_OPENING = (0.0, 4.0e-6, 8.0e-6, 2.0e-6, 6.0e-6, 1.1e-5)


def _interface_history(tmp_path, *, thermal: bool, linear_solver: str):
    """Committed damage and largest opening after each step of two blocks pulled apart."""
    from _helpers import cohesive_two_blocks as blocks
    from _helpers.roller_decks import elastic, fixed, sim_of

    tmp_path.mkdir(parents=True)
    steps = len(_OPENING) - 1
    pull = {"type": "tabular", "table": [[t, u] for t, u in enumerate(_OPENING)]}
    # Blocks far stiffer than the softening slope sigma_n^2 / (2 G_Ic): the prescribed travel is
    # the opening and the tangent stays positive definite (a test value, not a material).
    materials = [elastic(0, [1, 2], 1.0e15, nu=0.0), blocks.cohesive_card()]
    raw = blocks.two_block_raw(
        tmp_path,
        materials=materials,
        dirichlet=[fixed("bottom"), fixed("top", ("z",), pull)],
        rtol=1.0e-10,
        atol=1.0e-6,  # about 3e-14 of the peak force
        n_steps=steps,
        total=float(steps),
        dt=1.0,
    )
    mech = raw["solver"]["mechanical"]
    mech["linear_solver"] = linear_solver
    if linear_solver == "direct":
        mech["preconditioner"] = "none"
    if thermal:
        mech["stagger_tol"] = 1.0e-10
        materials[1]["Physical"] = {"rho": 1.0}
        for card in materials:
            card["Thermal"] = {"specific_heat": 1.0, "conductivity": 1.0}
        raw["physics"]["thermal"] = {
            "enabled": True,
            "coupling": "staggered",
            "initial_temperature": 300.0,
        }
        raw["solver"]["thermal"] = {"type": "implicit", "rtol": 1.0e-13, "maxiter": 2000}
        raw["solver"]["damage"] = {"max_stagger": 50}
    manager = blocks.build_two_block_manager(raw)
    strategy = manager.strategy
    strategy.initialize()
    cohesive = sim_of(manager).cohesive_element
    history = []
    for step in range(steps):
        result = strategy._advance_execution_step(step)
        assert result.converged, result
        strategy._time = result.time
        strategy._finish_execution_step()
        history.append((cohesive.damage.to_numpy().copy(), cohesive.max_delta.to_numpy().copy()))
    return history


def test_the_thermal_stagger_commits_the_interface_history(tmp_path):
    reference = _interface_history(tmp_path / "mechanical", thermal=False, linear_solver="gmres")
    damage = [d.min() for d, _ in reference]
    assert 0.5 < damage[0] < damage[1] < damage[4] < 1.0
    np.testing.assert_allclose(damage[2:4], damage[1], rtol=1.0e-9)
    for linear_solver in ("cg", "direct"):
        coupled = _interface_history(
            tmp_path / linear_solver, thermal=True, linear_solver=linear_solver
        )
        for (d, delta), (d_ref, delta_ref) in zip(coupled, reference, strict=True):
            np.testing.assert_allclose(d, d_ref, rtol=0.0, atol=1.0e-8)
            np.testing.assert_allclose(delta, delta_ref, rtol=1.0e-7)
