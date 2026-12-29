"""Load steps with ``physics.coupling_mode: monolithic`` on a two-element column.

The uniform bar has a closed form through its peak stress. The clamped column, whose strain is
not uniform, is compared with a tightly converged staggered run on the bounded damage solver.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
from _helpers.monolithic_column import (
    LENGTH,
    damage_column,
    march,
    uniform_damage,
    uniform_stress,
)
from _helpers.roller_decks import sim_of

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

# Largest strain 1.5e-3, where the uniform bar has a damage of about 0.6; then unloading.
_PULL = (0.0, 0.6e-3, 1.2e-3, 1.8e-3, 2.4e-3, 3.0e-3, 1.0e-3)
# A long internal length keeps the uniform solution stable past the peak.
_ELL = 2.0
_GC = {"at2": 0.25, "at1": 0.40}


def _top_force(sim):
    """Force on the top face along z: the internal force on its held displacements."""
    top = np.isclose(sim.position.to_numpy()[:, 2], LENGTH)
    return float(sim.Force.to_numpy()[top, 2].sum())


@pytest.mark.parametrize("element", ["hex8", "hex20"])
@pytest.mark.parametrize("law", ["at1", "at2"])
def test_uniform_bar_has_its_closed_form_through_the_peak(tmp_path, law, element):
    manager = damage_column(
        tmp_path, element=element, law=law, Gc=_GC[law], ell=_ELL, pull=_PULL, uniform=True
    )
    strategy, sim = manager.strategy, sim_of(manager)
    strategy.initialize()
    stresses, damages, largest = [], [], 0.0
    for step, pull in enumerate(_PULL[1:]):
        result = strategy._advance_execution_step(step)
        assert result.converged, result
        strategy._time = result.time
        strategy._finish_execution_step()
        strain = pull / LENGTH
        largest = max(largest, strain)
        damage = uniform_damage(law, largest, _GC[law], _ELL)
        stress = uniform_stress(strain, damage)
        np.testing.assert_allclose(sim.Phi.to_numpy(), damage, rtol=0.0, atol=1.0e-6)
        z = sim.position.to_numpy()[:, 2]
        np.testing.assert_allclose(
            sim.Displacement.to_numpy()[:, 2], strain * z, rtol=0.0, atol=1.0e-6 * max(_PULL)
        )
        # The cross-section is one.
        assert _top_force(sim) == pytest.approx(stress, rel=1.0e-5)
        stresses.append(stress)
        damages.append(damage)
    peak = int(np.argmax(stresses[:-1]))
    assert 0 < peak < len(stresses) - 2  # the load rises, then falls while the strain grows
    assert damages[-2] > 0.4 and damages[-1] == damages[-2]
    if law == "at1":
        assert damages[0] == 0.0  # below the threshold every node stays at its lower bound


# Each Gc gives a largest damage of about one half: past the peak, with one solution. HEX20 holds
# the lateral displacement of two planes, so its volumetric drive is larger.
_CASES = {
    "spall": {"pf_type": "spall", "Gc": 0.04},
    "spall_at1": {"pf_type": "spall", "law": "at1", "Gc": 0.05},
    "spall_hex20": {"pf_type": "spall", "element": "hex20", "Gc": 0.06},
    "spectral": {"pf_type": "spectral", "degradation": "spectral", "Gc": 0.3},
    "modal_amor": {"pf_type": "modal_amor", "degradation": "modal_amor", "Gc": 0.3},
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_coupled_steps_agree_with_converged_staggered_steps(tmp_path, case):
    """Loading and unloading: same fields, damage within its bounds and never decreasing."""
    options = {**_CASES[case], "ell": 1.0, "pull": (0.0, 1.0e-3, 2.0e-3, 3.0e-3, 1.0e-3)}
    steps = len(options["pull"]) - 1
    coupled = damage_column(tmp_path / "coupled", **options)
    states, results = march(coupled, steps)
    staggered = damage_column(tmp_path / "staggered", monolithic=False, **options)
    reference, _ = march(staggered, steps)

    before = np.zeros_like(states[0][1])
    for (u, d), (u_ref, d_ref), result in zip(states, reference, results, strict=True):
        np.testing.assert_allclose(u, u_ref, rtol=0.0, atol=1.0e-5 * np.abs(u_ref).max())
        np.testing.assert_allclose(d, d_ref, rtol=0.0, atol=1.0e-5)
        assert np.all(d >= before) and d.max() <= 1.0
        before = d
        report = result.metadata["monolithic"]
        assert all(report["residual_norms"][k] <= report["tolerances"][k] for k in ("u", "d"))
    assert states[-2][1].max() > 0.25
    np.testing.assert_array_equal(states[-1][1], states[-2][1])  # kept in the unloading
    assert results[-1].metadata["monolithic"]["active"] == states[-1][1].size


def test_a_spectral_column_from_compression_into_tension(tmp_path):
    """The split changes its branch within the second step, which starts in compression."""
    options = {**_CASES["spectral"], "ell": 1.0, "pull": (0.0, -1.0e-3, 2.0e-3, 3.0e-3)}
    states, _ = march(damage_column(tmp_path / "coupled", **options), 3)
    reference, _ = march(damage_column(tmp_path / "staggered", monolithic=False, **options), 3)
    for (u, d), (u_ref, d_ref) in zip(states, reference, strict=True):
        np.testing.assert_allclose(u, u_ref, rtol=0.0, atol=1.0e-5 * np.abs(u_ref).max())
        np.testing.assert_allclose(d, d_ref, rtol=0.0, atol=1.0e-5)
    assert states[-1][1].max() > 0.25


def test_the_mode_selects_its_strategy_and_reports_its_work(tmp_path):
    from tifem.Sim_managers.strategies import QuasiStaticMonolithicStrategy

    manager = damage_column(tmp_path, pull=(0.0, 1.0e-3))
    assert isinstance(manager.strategy, QuasiStaticMonolithicStrategy)
    solvers = manager.components.solvers
    assert solvers.monolithic is not None and solvers.nonlinear is None
    _states, (result,) = march(manager, 1)
    counts = manager.strategy.run_counters()["monolithic"]
    assert (counts["accepted_steps"], counts["rejected_attempts"]) == (1, 0)
    assert counts["newton_iterations"] == result.iterations
    # The first solve of a step moves the prescribed displacement.
    assert counts["linear_solves"] == result.iterations + 1
    with pytest.raises(NotImplementedError, match="monolithic"):
        manager.strategy.solve_static()


def _allow_iterations(manager, count):
    """Limit the Newton iterations from now on.

    The strain of the clamped column is not uniform, so its coupled equations are nonlinear and
    one or two iterations do not solve a step to the tolerances.
    """
    solver = manager.components.solvers.monolithic.solver
    solver.settings = dataclasses.replace(solver.settings, max_iters=count)


# The clamped column, past its peak in two steps, with one solution.
_CLAMPED = {"Gc": 0.04, "ell": 1.0, "pull": (0.0, 1.5e-3, 3.0e-3)}


def test_a_step_that_does_not_converge_is_cut(tmp_path, monkeypatch):
    """The first attempt gets one iteration, the later ones as many as they need."""
    reference, _ = march(damage_column(tmp_path / "uncut", **_CLAMPED), 1)
    manager = damage_column(tmp_path / "cut", cutback={"max_cuts": 6}, **_CLAMPED)
    solver, attempts = manager.components.solvers.monolithic.solver, []
    solve = solver.solve

    def limited(*args):
        attempts.append(1)
        _allow_iterations(manager, 1 if len(attempts) == 1 else 30)
        return solve(*args)

    monkeypatch.setattr(solver, "solve", limited)
    ((_u, damage),), (result,) = march(manager, 1)
    assert result.time == 1.0
    cuts = result.metadata["cutback"]
    counts = manager.strategy.run_counters()["monolithic"]
    assert cuts["cuts"] == counts["rejected_attempts"] >= 1
    assert cuts["substeps"] == counts["accepted_steps"] > 1
    np.testing.assert_allclose(damage, reference[0][1], rtol=0.0, atol=1.0e-6)


def test_the_fallback_comes_before_the_cut(tmp_path, caplog, monkeypatch):
    """With two iterations no coupled solve ends; the passes do, without a cut."""
    from tifem.Sim_managers.factories import solver_factory

    made, create = {}, solver_factory._create_direct_solver

    def recorded(layout, ti_type, name):
        made[name] = create(layout, ti_type, name)
        return made[name]

    monkeypatch.setattr(solver_factory, "_create_direct_solver", recorded)
    reference, _ = march(damage_column(tmp_path / "coupled", **_CLAMPED), 2)
    assert set(made) == {"MonolithicDirect"}
    manager = damage_column(
        tmp_path / "fallback", cutback={"max_cuts": 6}, **_CLAMPED,
        options={"max_iters": 2, "fallback": {"kind": "staggered"}},
    )  # fmt: skip
    assert set(made) == {"MonolithicDirect"}  # those of single fields wait for the first pass
    with caplog.at_level("WARNING"):
        states, results = march(manager, 2)
    for (_u, damage), (_u_ref, expected), result in zip(states, reference, results, strict=True):
        assert result.metadata["cutback"]["cuts"] == 0
        report = result.metadata["monolithic"]["fallback"]
        assert report["trigger"] in ("line_search", "stalled", "max_iters")
        assert report["reason"] == "converged"
        np.testing.assert_allclose(damage, expected, rtol=0.0, atol=1.0e-6)

    counts = manager.strategy.run_counters()["monolithic"]
    assert (counts["accepted_steps"], counts["rejected_attempts"]) == (2, 0)
    totals = counts["fallback"]
    assert (totals["runs"], totals["failed"]) == (2, 0)
    assert sum(totals["triggers"].values()) == 2
    assert set(totals["iterations"]) == {"u", "d"}
    assert 0 < totals["factorisations"] == totals["linear_solves"] <= counts["linear_solves"]
    # One solver per field, on the values of that field, makes every solve of a pass.
    nodes = sim_of(manager).Phi.shape[0]
    assert set(made) == {"MonolithicDirect", "MonolithicDirect_u", "MonolithicDirect_d"}
    for name, size in (("u", 3 * nodes), ("d", nodes)):
        solver = made[f"MonolithicDirect_{name}"]
        assert (solver.ndof, solver.n_analyses) == (size, 1)
        assert solver.n_factorizations == totals["iterations"][name] > 0
    json.dumps(totals)  # written to run_metadata.json as it is
    warnings = [r for r in caplog.records if "staggered fallback took over" in r.getMessage()]
    assert len(warnings) == 1


# A long column stores far more elastic energy than a crack takes, so its damage jumps at the
# clamp within one load step. Four coupled iterations cannot follow; the last pull is past the
# peak of the uniform column.
_LONG = {"layers": 12, "Gc": 0.02, "ell": 0.4}


def test_a_jump_of_the_damage_is_passed_like_the_staggered_run_passes_it(tmp_path):
    options = {**_LONG, "pull": tuple(2.0e-3 * k for k in range(9))}
    steps = len(options["pull"]) - 1
    plan = {"max_iters": 4, "fallback": {"kind": "staggered", "max_passes": 3000}}
    coupled = damage_column(tmp_path / "coupled", options=plan, **options)
    states, results = march(coupled, steps)
    staggered = damage_column(tmp_path / "staggered", monolithic=False, **options)
    reference, _ = march(staggered, steps)

    largest = [0.0, *(float(d.max()) for _u, d in reference)]
    jumps = np.diff(largest)
    assert jumps.max() > 0.4, largest
    report = results[int(np.argmax(jumps))].metadata["monolithic"]
    assert report["fallback"]["trigger"] in ("line_search", "stalled", "max_iters")
    assert report["fallback"]["reason"] == "converged"
    for (u, d), (u_ref, d_ref), result in zip(states, reference, results, strict=True):
        np.testing.assert_allclose(u, u_ref, rtol=0.0, atol=1.0e-5 * np.abs(u_ref).max())
        np.testing.assert_allclose(d, d_ref, rtol=0.0, atol=1.0e-5)
        solved = result.metadata["monolithic"]
        assert all(solved["residual_norms"][k] <= solved["tolerances"][k] for k in ("u", "d"))


def test_a_failed_fallback_is_followed_by_the_cut(tmp_path):
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    manager = damage_column(
        tmp_path, **_LONG, pull=(0.0, 32.0e-3), cutback={"max_cuts": 1},
        options={"max_iters": 1, "fallback": {"kind": "staggered", "max_passes": 1}},
    )  # fmt: skip
    manager.strategy.initialize()
    with pytest.raises(CutbackBudgetExhausted, match="then 1 staggered passes"):
        manager.strategy._advance_execution_step(0)
    totals = manager.strategy.run_counters()["monolithic"]["fallback"]
    assert totals["runs"] == totals["failed"] == 2


def _step_state(manager):
    """Fields a step changes, live and archived, and the prescribed displacements."""
    sim = sim_of(manager)
    names = {"Displacement", "Phi", "Phi0", "Stress", "Strain", "Force"}
    for pair in manager.strategy._archive_pairs():
        names.update(name for name in pair if getattr(sim, name, None) is not None)
    state = {name: getattr(sim, name).to_numpy().copy() for name in sorted(names)}
    state["prescribed"] = manager.strategy._get_constraints().xD.to_numpy().copy()
    return state


def _assert_same_state(manager, expected):
    for name, values in _step_state(manager).items():
        np.testing.assert_array_equal(values, expected[name], err_msg=name)


@pytest.mark.parametrize("cutback", [{"enabled": False}, {"max_cuts": 1}], ids=["no_cut", "cut"])
@pytest.mark.parametrize("fallback", ["none", "staggered"])
def test_a_failed_step_leaves_the_last_accepted_state(tmp_path, fallback, cutback):
    """The second step jumps; one iteration and one pass cannot follow it."""
    manager = damage_column(
        tmp_path, **_LONG, pull=(0.0, 1.0e-3, 33.0e-3), cutback=cutback,
        options={"fallback": {"kind": fallback, "max_passes": 1}},
    )  # fmt: skip
    march(manager, 1)
    _allow_iterations(manager, 1)
    accepted = _step_state(manager)
    assert np.abs(accepted["Displacement"]).max() == pytest.approx(1.0e-3)
    assert accepted["Phi"].max() > 0.0
    with pytest.raises(RuntimeError, match="coupled solve"):
        manager.strategy._advance_execution_step(1)
    _assert_same_state(manager, accepted)
    counts = manager.strategy.run_counters()["monolithic"]
    attempts = 2 if "max_cuts" in cutback else 1
    assert (counts["accepted_steps"], counts["rejected_attempts"]) == (1, attempts)
    assert counts["fallback"]["failed"] == (attempts if fallback == "staggered" else 0)


def test_an_error_in_the_solve_leaves_the_last_accepted_state(tmp_path, monkeypatch):
    manager = damage_column(tmp_path, pull=(0.0, 1.0e-3, 2.0e-3), cutback={"enabled": False})
    march(manager, 1)
    accepted = _step_state(manager)

    def broken(state, _references, _accepted):
        state["u"].fill(1.0)
        state["d"].fill(0.5)
        raise FloatingPointError("broken solve")

    monkeypatch.setattr(manager.components.solvers.monolithic.solver, "solve", broken)
    with pytest.raises(FloatingPointError, match="broken solve"):
        manager.strategy._advance_execution_step(1)
    _assert_same_state(manager, accepted)
    counts = manager.strategy.run_counters()["monolithic"]
    assert (counts["accepted_steps"], counts["rejected_attempts"]) == (1, 1)


@pytest.mark.parametrize("cutback", [{"enabled": False}, {"max_cuts": 2}], ids=["no_cut", "cut"])
@pytest.mark.parametrize("where", ["stress", "archive"])
def test_an_error_after_the_solve_leaves_the_last_accepted_state(
    tmp_path, monkeypatch, where, cutback
):
    """The solve has converged; the evaluation of the stress or the archive then fails."""
    manager = damage_column(tmp_path, pull=(0.0, 1.0e-3, 2.0e-3), cutback=cutback)
    march(manager, 1)
    accepted = _step_state(manager)
    strategy, solver = manager.strategy, manager.components.solvers.monolithic.solver
    solve, solved = solver.solve, []

    def tracked(*args):
        outcome = solve(*args)
        solved.append(outcome.converged)
        return outcome

    if where == "stress":
        owner, name = strategy._mech_op, "assemble_residual"
    else:
        owner, name = strategy, "_archive_state"
    original = getattr(owner, name)

    def broken(*args, **kwargs):
        # All its fields are written when it fails.
        out = original(*args, **kwargs)
        if solved:
            raise OSError("broken commit")
        return out

    monkeypatch.setattr(solver, "solve", tracked)
    monkeypatch.setattr(owner, name, broken)
    with pytest.raises(OSError, match="broken commit"):
        strategy._advance_execution_step(1)
    assert solved == [True]
    _assert_same_state(manager, accepted)
    counts = strategy.run_counters()["monolithic"]
    assert (counts["accepted_steps"], counts["rejected_attempts"]) == (1, 1)


# The same column in N and mm, and in N and m.
_UNITS = {
    "N-mm": {"modulus": 1.0e5, "Gc": 0.04, "ell": 1.0, "scale": 1.0},
    "SI": {"modulus": 1.0e11, "Gc": 40.0, "ell": 1.0e-3, "scale": 1.0e-3},
}


def test_a_load_path_with_holds_in_two_unit_systems(tmp_path):
    """Holds at zero and at constant load, a small increment at a large load, and unloading."""
    large = 1.5e-3
    small = large * (1.0 + 1.0e-4)
    pull = (0.0, 0.0, large, small, small, small, 0.0, 0.0)
    holds = (0, 3, 4, 6)
    runs = {}
    for name, rtol in (("N-mm", 1.0e-6), ("SI", 1.0e-6), ("tight", 1.0e-8)):
        units = _UNITS["N-mm" if name == "tight" else name]
        length = units["scale"]
        manager = damage_column(
            tmp_path / name, pull=tuple(length * u for u in pull), rtol=rtol, **units
        )
        states, results = march(manager, len(pull) - 1)
        for step, result in enumerate(results):
            assert result.metadata["cutback"]["cuts"] == 0
            solves = result.metadata["monolithic"]["linear_solves"]
            assert (solves == 0) is (step in holds), (name, step)
        for u, _d in states[-2:]:
            assert np.abs(u).max() <= 1.0e-9 * length * large
        runs[name] = states

    for (u, d), (u_si, d_si) in zip(runs["N-mm"], runs["SI"], strict=True):
        np.testing.assert_allclose(1.0e3 * u_si, u, rtol=0.0, atol=1.0e-9 * large)
        np.testing.assert_allclose(d_si, d, rtol=0.0, atol=1.0e-9)
    # The small increment is solved for itself: its error is small against the increment.
    (u, d), (u_tight, d_tight) = runs["N-mm"][2], runs["tight"][2]
    change = np.abs(d_tight - runs["tight"][1][1]).max()
    np.testing.assert_allclose(u, u_tight, rtol=0.0, atol=1.0e-2 * (small - large))
    np.testing.assert_allclose(d, d_tight, rtol=0.0, atol=1.0e-2 * change)


@pytest.mark.parametrize("force_atol", [None, 1.0e-6], ids=["left_out", "set"])
def test_a_dumped_configuration_runs_with_the_same_force_tolerance(tmp_path, force_atol):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    manager = damage_column(tmp_path, pull=(0.0, 1.0e-3), options={"force_atol": force_atol})
    _states, (first,) = march(manager, 1)
    config = SimConfig.model_validate(manager.config.model_dump(mode="json"))
    _states, (second,) = march(UnifiedSimManager(config=config), 1)
    first, second = (r.metadata["monolithic"]["tolerances"] for r in (first, second))
    assert second["u"] == pytest.approx(first["u"], rel=1.0e-9)
    assert second["d"] == pytest.approx(first["d"], rel=1.0e-9)


def test_the_default_force_tolerance_follows_the_unit_of_force(tmp_path):
    """The same column in N and in kN; its last step holds the displacement."""
    pull = (0.0, 1.5e-3, 1.5e-3)
    runs = {}
    for name, unit in (("N", 1.0), ("kN", 1.0e-3)):
        manager = damage_column(
            tmp_path / name, Gc=0.04 * unit, ell=1.0, modulus=1.0e5 * unit, pull=pull
        )
        runs[name] = march(manager, 2)
    (states, results), (states_k, results_k) = runs["N"], runs["kN"]
    for (u, d), (u_k, d_k), a, b in zip(states, states_k, results, results_k, strict=True):
        np.testing.assert_allclose(u_k, u, rtol=0.0, atol=1.0e-9 * np.abs(u).max())
        np.testing.assert_allclose(d_k, d, rtol=0.0, atol=1.0e-9)
        limit, limit_k = (r.metadata["monolithic"]["tolerances"]["u"] for r in (a, b))
        assert 0.0 < limit_k == pytest.approx(1.0e-3 * limit, rel=1.0e-6)


def test_a_force_tolerance_of_the_deck_is_used_as_given(tmp_path):
    manager = damage_column(tmp_path, pull=(0.0, 1.0e-3), options={"force_atol": 1.0e-3})
    _states, (result,) = march(manager, 1)
    assert result.metadata["monolithic"]["tolerances"]["u"] == 1.0e-3


def test_a_failed_run_writes_its_counters(tmp_path):
    from nw_capabilities.experimental import ExperimentalOptionWarning
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    manager = damage_column(tmp_path, **_CLAMPED, options={"max_iters": 1}, cutback={"max_cuts": 1})
    with (
        pytest.warns(ExperimentalOptionWarning),
        pytest.raises(CutbackBudgetExhausted, match="coupled solve"),
    ):
        manager.run()
    metadata = json.loads((tmp_path / "out" / "run_metadata.json").read_text())
    counts = metadata["monolithic"]
    assert (counts["accepted_steps"], counts["rejected_attempts"]) == (0, 2)
    assert counts["newton_iterations"] == 2 and counts["linear_solves"] == 4
    assert metadata["experimental_options"]
    assert metadata["failure"]["step"] == 1
    assert metadata["failure"]["error"].startswith("CutbackBudgetExhausted: ")


def test_the_run_stops_when_the_cuts_are_used_up(tmp_path):
    """Without a fallback; the fields are those of the last accepted step."""
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    manager = damage_column(tmp_path, **_CLAMPED, options={"max_iters": 1}, cutback={"max_cuts": 1})
    strategy, sim = manager.strategy, sim_of(manager)
    strategy.initialize()
    with pytest.raises(CutbackBudgetExhausted, match="coupled solve"):
        strategy._advance_execution_step(0)
    assert strategy.run_counters()["monolithic"]["accepted_steps"] == 0
    for name in ("Phi", "Phi0", "Displacement"):
        assert np.all(getattr(sim, name).to_numpy() == 0.0), name
