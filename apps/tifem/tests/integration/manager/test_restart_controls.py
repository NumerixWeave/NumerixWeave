"""Time stepping, counters, diagnostics files and boundary records of a restarted run.

Real runs of a 1 x 1 x 3 HEX8 bar through ``UnifiedSimManager.run()``, each against the
uninterrupted run or a run that takes the same steps directly:

* quasi-static, implicit dynamic, and the thermo-mechanical stagger on both: restarted with
  another ``dt``, ``n_steps`` or ``total`` the run takes the steps left from the restored time
  and ends on ``solver.time.total``;
* explicit, with and without the thermal equation: a smaller ``dt`` cap or ``cfl_factor`` lowers
  the restored step, a looser one never raises it, and one below the dt floor stops the restart;
  the run ends at ``total`` or after ``n_steps``, whichever comes first;
* every route: unchanged settings repeat the uninterrupted steps, ``step_count`` and the step
  numbers are one-based counts, and a restart with no step left writes nothing;
* the diagnostics files continue without the rows after the checkpoint, and a refused restart
  leaves every file of the earlier run byte for byte;
* a restart from an earlier checkpoint renames the later ones, which no restart then takes;
* a node set with other members under the same name is refused by name; a checkpoint that does
  not record the members loads with one warning.

The runs are on the CPU, also in a GPU lane, and fast math is off, so a restart with unchanged
settings is compared bit for bit. Every manager gets a Taichi program of its own (``_manager``).
"""

from __future__ import annotations

import csv
import gc
import json
import logging
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = [
    pytest.mark.bit_identity,
    pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test"),
]

LAYERS = 3
SIDE = 1.0e-3  # element edge [m]
STEPS = 6
FIXED_ROUTES = (
    "quasi_static",
    "implicit_dynamic",
    "quasi_static_thermal",
    "implicit_dynamic_thermal",
)
EXPLICIT_ROUTES = ("explicit_dynamic", "explicit_dynamic_thermal")
EXPLICIT_TOTAL = 4.0e-6  # [s], about 40 steps; the face velocity cuts dt well before step 15
EXPLICIT_CHECKPOINT = 15
STATE = ("Displacement", "Velocity", "Acceleration", "Stress", "PEEQ", "El_Temp", "Temperature")
ELASTIC = {"E": 200.0e9, "nu": 0.3, "rho": 7850.0}


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch):
    """Bits are compared, and a sum on a GPU has no fixed order. ``TI_ARCH``, which a GPU lane
    sets, would override the ``arch`` of ``ti.init``."""
    monkeypatch.delenv("TI_ARCH", raising=False)


def _dt(route):
    # The waves of the elastic bar are resolved in implicit dynamics; the other fixed-step runs
    # are slow against them.
    return 1.0e-7 if route == "implicit_dynamic" else 1.0e-2


def _write_mesh(path, drop=None):
    """The bar with the node sets ``all``, ``x1`` (a side face) and ``z0`` to ``z3`` (the
    layers). The set ``drop`` lacks its last node, a corner of the top face."""
    nodes = [(i, j, k) for k in range(LAYERS + 1) for j in range(2) for i in range(2)]
    number = {node: n for n, node in enumerate(nodes, 1)}
    lines = ["*NODE"] + [f"{number[n]}, {n[0]}.0, {n[1]}.0, {n[2]}.0" for n in nodes]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(LAYERS):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(number[c]) for c in conn))
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(LAYERS))]
    sets = {"all": nodes, "x1": [n for n in nodes if n[0] == 1]}
    sets |= {f"z{k}": [n for n in nodes if n[2] == k] for k in range(LAYERS + 1)}
    for name, members in sets.items():
        ids = sorted(number[n] for n in members)
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, ids[:-1] if name == drop else ids))]
    path.write_text("\n".join(lines) + "\n")
    return path


def _fixed(region, *components):
    return {
        "field": "displacement",
        "region": region,
        "components": list(components),
        "value": 0.0,
    }


def _material(route):
    if route == "law":
        params = {"sigma0": 200.0e6, "Q": 100.0e6, "b": 10.0}
        params["backstress"] = [{"C": 60.0e9, "gamma": 600.0}]
        return {
            "type": "Law",
            "Physical": {"rho": ELASTIC["rho"]},
            "Elastic": {"E": ELASTIC["E"], "nu": ELASTIC["nu"]},
            "Law": {"name": "Chaboche", "params": params},
        }
    thermal = {
        "thermal_expansion": 0.0,
        "specific_heat": 460.0,
        "QT_factor": 0.9,
        "conductivity": 45.0,
    }
    if route == "implicit_dynamic":
        return {"type": "Elastic", "Elastic": dict(ELASTIC), "Thermal": thermal}
    explicit = route in EXPLICIT_ROUTES
    plastic = {
        "sigma0": 50.0e6 if explicit else 350.0e6,
        "eps0": 1.0e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 0.0 if explicit else 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    }
    card = {"type": "PowerLawModel", "Elastic": dict(ELASTIC), "Plastic": plastic}
    return dict(card, Thermal=thermal)


def _dirichlet(route):
    if route in EXPLICIT_ROUTES:
        push = {"field": "velocity", "region": "z3", "components": ["z"], "value": -200.0}
        return [_fixed("z0", "x", "y", "z"), push]
    end = 5.0e-3 * LAYERS * SIDE if route != "implicit_dynamic" else 1.0e-3 * LAYERS * SIDE

    def pull(layer):
        ramp = {"type": "ramp", "start": 0.0, "end": end * layer / LAYERS}
        ramp.update(t_start=0.0, t_end=STEPS * _dt(route))
        return {**_fixed(f"z{layer}", "z"), "value": ramp}

    # The stagger's bar is held at every node: its state is the plastic and thermal history.
    driven = range(1, LAYERS + 1) if route.endswith("_thermal") else [LAYERS]
    return [_fixed("all", "x"), _fixed("all", "y"), _fixed("z0", "z"), *map(pull, driven)]


def _raw(tmp_path, route, *, time=None, restart=None, loads=(), folder="run"):
    """The configuration of ``route``; outputs, checkpoints and diagnostics go to ``folder``."""
    thermal = route.endswith("_thermal")
    analysis = "quasi_static" if route == "law" else route.removesuffix("_thermal")
    explicit = route in EXPLICIT_ROUTES
    root = tmp_path / folder
    mesh = tmp_path / "bar.inp"
    if not mesh.exists():
        _write_mesh(mesh)
    if time is None:
        dt = _dt(route)
        time = {"total": STEPS * dt, "dt": dt}
        if explicit:
            time = {"total": EXPLICIT_TOTAL, "dt": "auto"}
    mechanical = {
        "type": "newton_krylov",
        "linear_solver": "gmres",
        "preconditioner": "diagonal",
        "rtol": 1.0e-10,
        "atol": 1.0e-9,
        "nk_krylov_maxiter": 400,
    }
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": "small_strain" if route == "law" else "total_lagrangian",
            "analysis_type": analysis,
        }
    }
    solver = {
        "time": {"cfl_factor": 0.8, **time} if explicit else dict(time),
        "mechanical": {"type": "explicit_central_diff"} if explicit else mechanical,
    }
    if thermal:
        physics["thermal"] = {
            "enabled": True,
            "coupling": "staggered",
            "initial_temperature": 293.15,
        }
        solver["thermal"] = {
            "type": "implicit",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1.0e-13,
            "maxiter": 2000,
        }
    return {
        "name": f"restart_controls_{route}",
        "allow_experimental": route == "law",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "scale_factor": SIDE},
        "physics": physics,
        "materials": [{"id": 0, "regions": [0], **_material(route)}],
        "boundary_conditions": {"dirichlet": _dirichlet(route), "loads": list(loads)},
        "solver": solver,
        "output": {
            "directory": str(root / "out"),
            "frequency": 10_000_000,
            "fields": ["displacement"],
        },
        "debug": {
            "step_diagnostics_csv": str(root / "diagnostics" / "steps.csv"),
            "solver_iteration_csv": str(root / "diagnostics" / "iterations.csv"),
        },
        "restart": {
            "checkpoint_directory": str(root / "checkpoints"),
            "keep_last": 1000,
            **(restart or {}),
        },
        "optimization": {"ti_type": "f64"},
    }


def _manager(raw):
    """The manager of ``raw`` in a new Taichi program.

    The keys of the offline cache hold the numbers of the fields a kernel uses. In a program of
    its own a manager repeats those of the one before, so it finds the kernels compiled.
    """
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    # Without the control-flow optimization the kernels compile several times as fast.
    ti.init(default_fp=ti.f64, arch=ti.cpu, cfg_optimization=False)
    return UnifiedSimManager(config=SimConfig(**deepcopy(raw)))


def _state(strategy):
    sim = strategy._get_sim()
    return {name: getattr(sim, name).to_numpy().copy() for name in STATE if hasattr(sim, name)}


def _run(raw):
    """Run ``raw``; ``steps`` lists the number, end time and dt of every accepted step."""
    manager = _manager(raw)
    strategy = manager.strategy
    steps = []
    advance = strategy._advance_execution_step

    def recorded(index):
        result = advance(index)
        steps.append((result.step, result.time, result.dt))
        return result

    strategy._advance_execution_step = recorded
    manager.run()
    return SimpleNamespace(
        steps=steps, time=strategy.time, count=strategy.step_count, state=_state(strategy)
    )


def _files(root):
    return {p.relative_to(root): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _assert_same_state(actual, expected, rtol):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        atol = rtol * np.abs(value).max()
        np.testing.assert_allclose(actual[name], value, rtol=0.0, atol=atol, err_msg=name)


def _assert_same_bits(actual, expected):
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype, name
        assert actual[name].tobytes() == value.tobytes(), name


def _csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# -- step settings of the fixed-step routes -------------------------------------------------


@pytest.mark.parametrize("route", FIXED_ROUTES)
def test_a_restart_with_other_step_settings_ends_on_the_end_time(tmp_path, route):
    """Restarted after 3 of 6 steps. ``ends`` are the end times of the steps left, in units of
    the first run's dt."""
    dt = _dt(route)
    total = STEPS * dt
    checkpoint = {"restart_from": str(tmp_path / "run" / "checkpoints"), "restart_step": 2}
    full = _run(_raw(tmp_path, route, restart={"checkpoint_frequency": 1}))
    assert [number for number, *_ in full.steps] == [1, 2, 3, 4, 5, 6]
    assert full.count == STEPS and full.time == total

    same = _run(_raw(tmp_path, route, restart=checkpoint, folder="same"))
    assert same.steps == full.steps[3:]
    assert (same.time, same.count) == (full.time, full.count)
    _assert_same_bits(same.state, full.state)

    halved = {"total": total, "dt": dt / 2}
    # ``n_steps`` overrides ``dt``; in implicit dynamics also one that contradicts it.
    unused_dt = dt / 5 if route.startswith("implicit_dynamic") else "auto"
    for name, time, ends in (
        ("halved", halved, [3.5, 4.0, 4.5, 5.0, 5.5, 6.0]),
        ("count", {"total": total, "dt": unused_dt, "n_steps": 4}, [4.5, 6.0]),
        ("doubled", {"total": total, "dt": 2 * dt}, [5.0, 6.0]),
        ("longer", {"total": 8 * dt, "dt": dt}, [4.0, 5.0, 6.0, 7.0, 8.0]),
    ):
        resumed = _run(_raw(tmp_path, route, time=time, restart=checkpoint, folder=name))
        assert [end / dt for _, end, _ in resumed.steps] == pytest.approx(ends, rel=1e-10), name
        assert resumed.time == time["total"], name
        numbers = list(range(4, 4 + len(ends)))
        assert [number for number, *_ in resumed.steps] == numbers, name
        assert resumed.count == numbers[-1], name
        if name == "halved":
            restarted = resumed.state

    # The state is that of a run which takes three whole and six half steps directly. The two sum
    # the time in other steps, so they agree to the tolerance of the solves (rtol 1e-10).
    direct = _manager(_raw(tmp_path, route, time=halved, folder="direct")).strategy
    direct.initialize()
    for index, step_dt in enumerate([dt] * 3 + [dt / 2] * 6):
        direct.dt = step_dt
        result = direct._advance_execution_step(index)
        assert result.converged
        direct._time = result.time
    _assert_same_state(restarted, _state(direct), 1.0e-9)


# -- explicit step limits -------------------------------------------------------------------


@pytest.mark.parametrize("route", EXPLICIT_ROUTES)
def test_a_stricter_explicit_limit_wins_after_a_restart(tmp_path, route):
    checkpoint = {
        "restart_from": str(tmp_path / "run" / "checkpoints"),
        "restart_step": EXPLICIT_CHECKPOINT,
    }
    saves = {"checkpoint_frequency": EXPLICIT_CHECKPOINT}
    full = _run(_raw(tmp_path, route, restart=saves))
    left = full.steps[EXPLICIT_CHECKPOINT + 1 :]
    restored_dt = left[0][2]
    assert restored_dt < full.steps[0][2]  # the deformed mesh has cut the step
    assert full.time == EXPLICIT_TOTAL

    same = _run(_raw(tmp_path, route, restart=checkpoint, folder="same"))
    assert same.steps == left
    _assert_same_bits(same.state, full.state)

    cap = 0.3 * restored_dt
    capped = {"total": EXPLICIT_TOTAL, "dt": cap}
    resumed = _run(_raw(tmp_path, route, time=capped, restart=checkpoint, folder="cap"))
    assert resumed.steps[0][2] == pytest.approx(cap, rel=1e-12)
    assert max(dt for *_, dt in resumed.steps) <= cap * (1.0 + 1.0e-12)
    assert resumed.time == EXPLICIT_TOTAL

    # Half the Courant number the first run was limited to, or less.
    factor = {"total": EXPLICIT_TOTAL, "dt": "auto", "cfl_factor": 0.35}
    resumed = _run(_raw(tmp_path, route, time=factor, restart=checkpoint, folder="factor"))
    assert max(dt for *_, dt in resumed.steps) < 0.7 * restored_dt
    assert resumed.time == EXPLICIT_TOTAL


@pytest.mark.parametrize("route", EXPLICIT_ROUTES)
def test_a_looser_explicit_limit_does_not_raise_the_restored_step(tmp_path, route):
    cap, total = 3.0e-8, 1.0e-6
    raw = _raw(
        tmp_path,
        route,
        time={"total": total, "dt": cap},
        restart={"checkpoint_frequency": EXPLICIT_CHECKPOINT},
    )
    full = _run(raw)
    assert full.steps[0][2] == pytest.approx(cap, rel=1e-12)
    resumed = _run(
        _raw(
            tmp_path,
            route,
            time={"total": total, "dt": "auto"},
            restart={
                "restart_from": str(tmp_path / "run" / "checkpoints"),
                "restart_step": EXPLICIT_CHECKPOINT,
            },
            folder="looser",
        )
    )
    assert resumed.steps == full.steps[EXPLICIT_CHECKPOINT + 1 :]


@pytest.mark.parametrize("route", EXPLICIT_ROUTES)
def test_an_explicit_run_ends_at_the_end_time_or_after_n_steps(tmp_path, route):
    """Whichever comes first, in a new run and after a restart."""

    def run(folder, restart=None, **changes):
        time = {"total": 1.0e-6, "dt": 3.0e-8, "n_steps": 50, **changes}
        return _run(_raw(tmp_path, route, time=time, restart=restart, folder=folder))

    full = run("run", {"checkpoint_frequency": EXPLICIT_CHECKPOINT})
    assert full.time == 1.0e-6
    assert EXPLICIT_CHECKPOINT + 1 < full.count < 50
    short = run("short", n_steps=5)
    assert short.steps == full.steps[:5]

    checkpoint = {
        "restart_from": str(tmp_path / "run" / "checkpoints"),
        "restart_step": EXPLICIT_CHECKPOINT,
    }
    assert run("same", checkpoint).steps == full.steps[EXPLICIT_CHECKPOINT + 1 :]
    # The end time is now that of the checkpoint.
    ended = run("ended", checkpoint, total=full.steps[EXPLICIT_CHECKPOINT][1])
    assert (ended.steps, ended.count) == ([], EXPLICIT_CHECKPOINT + 1)


@pytest.mark.parametrize("route", EXPLICIT_ROUTES)
def test_a_restart_below_the_dt_floor_stops_before_its_first_step(tmp_path, route):
    """The restored mesh is shorter than ``min_dt_ratio`` of the start mesh allows. The changed
    ``cfl_factor`` puts the restored step above the limit of that mesh."""
    from tifem.Sim_managers.strategies.base import ExplicitDtCollapse

    _run(_raw(tmp_path, route, restart={"checkpoint_frequency": EXPLICIT_CHECKPOINT}))
    before = _files(tmp_path / "run")
    time = {"total": EXPLICIT_TOTAL, "dt": "auto", "cfl_factor": 0.35, "min_dt_ratio": 0.97}
    again = {
        "checkpoint_frequency": EXPLICIT_CHECKPOINT,
        "restart_from": str(tmp_path / "run" / "checkpoints"),
        "restart_step": EXPLICIT_CHECKPOINT,
    }
    manager = _manager(_raw(tmp_path, route, time=time, restart=again))
    where = rf"at step {EXPLICIT_CHECKPOINT + 1} \(t = [1-9]"
    with pytest.raises(ExplicitDtCollapse, match=where):
        manager.run()
    assert _files(tmp_path / "run") == before


@pytest.mark.parametrize("route", EXPLICIT_ROUTES)
def test_an_explicit_run_restarts_inside_the_ramps_of_its_conditions(tmp_path, route):
    """The prescribed velocity and displacement at the checkpoint, from which the first step takes
    their rates, are evaluated again."""

    def raw(restart, folder):
        config = _raw(tmp_path, route, restart=restart, folder=folder)
        window = {"type": "cosine_ramp", "start": 0.0, "t_start": 5.0e-7, "t_end": 3.0e-6}
        base, push = config["boundary_conditions"]["dirichlet"]
        push["value"] = {**window, "end": push["value"]}
        base["components"] = ["x", "y"]
        lift = {**base, "components": ["z"], "value": {**window, "end": 2.0e-7}}
        config["boundary_conditions"]["dirichlet"].append(lift)
        return config

    full = _run(raw({"checkpoint_frequency": EXPLICIT_CHECKPOINT}, "run"))
    assert 5.0e-7 < full.steps[EXPLICIT_CHECKPOINT][1] < 3.0e-6 < full.time
    checkpoint = {
        "restart_from": str(tmp_path / "run" / "checkpoints"),
        "restart_step": EXPLICIT_CHECKPOINT,
    }
    same = _run(raw(checkpoint, "same"))
    assert same.steps == full.steps[EXPLICIT_CHECKPOINT + 1 :]
    _assert_same_bits(same.state, full.state)


# -- counters and files ---------------------------------------------------------------------


@pytest.mark.parametrize("route", (*FIXED_ROUTES, *EXPLICIT_ROUTES))
def test_a_restart_from_the_final_checkpoint_keeps_the_count_and_every_file(tmp_path, route):
    full = _run(_raw(tmp_path, route, restart={"checkpoint_frequency": 1}))
    assert [number for number, *_ in full.steps] == list(range(1, full.count + 1))
    before = _files(tmp_path / "run")
    assert before
    again = {"checkpoint_frequency": 1, "restart_from": str(tmp_path / "run" / "checkpoints")}
    resumed = _run(_raw(tmp_path, route, restart=again))
    assert resumed.steps == []
    assert (resumed.count, resumed.time) == (full.count, full.time)
    assert _files(tmp_path / "run") == before


@pytest.mark.parametrize("route", ["quasi_static", "quasi_static_thermal", "explicit_dynamic"])
def test_the_diagnostics_continue_without_the_rows_after_the_checkpoint(tmp_path, route):
    step = EXPLICIT_CHECKPOINT if route in EXPLICIT_ROUTES else 2
    _run(_raw(tmp_path, route, restart={"checkpoint_frequency": 1}))
    folder = tmp_path / "run" / "diagnostics"
    steps, iterations = folder / "steps.csv", folder / "iterations.csv"
    before = steps.read_text().splitlines()
    rows = _csv_rows(steps)
    solves = [row["step"] for row in _csv_rows(iterations)] if iterations.exists() else []
    assert solves or route != "quasi_static"
    assert [int(row["step"]) for row in rows] == list(range(1, len(rows) + 1))

    checkpoint = {"restart_from": str(tmp_path / "run" / "checkpoints"), "restart_step": step}
    _run(_raw(tmp_path, route, restart=checkpoint))
    after = steps.read_text().splitlines()
    # The header and the rows up to the checkpoint stay; those after it are written once.
    assert after[: step + 2] == before[: step + 2]
    for column in ("step", "time", "dt"):
        assert [row[column] for row in _csv_rows(steps)] == [row[column] for row in rows], column
    if iterations.exists():
        assert [row["step"] for row in _csv_rows(iterations)] == solves
    assert not list(folder.glob("*.partial"))


@pytest.mark.parametrize("route", (*FIXED_ROUTES, *EXPLICIT_ROUTES, "law"))
def test_a_refused_restart_leaves_the_folder_byte_for_byte(tmp_path, route):
    """The node set ``z3`` of the moved face loses a node under the same name."""
    _run(_raw(tmp_path, route, restart={"checkpoint_frequency": 2}))
    before = _files(tmp_path / "run")
    names = {path.name for path in before}
    assert {"steps.csv", "metadata.json"} <= names
    assert ("run_metadata.json" in names) == (route == "law")

    _write_mesh(tmp_path / "bar.inp", drop="z3")
    again = {"checkpoint_frequency": 2, "restart_from": str(tmp_path / "run" / "checkpoints")}
    manager = _manager(_raw(tmp_path, route, restart=again))
    named = r"Checkpoint boundary nodes differ .*the nodes of boundary_conditions\.dirichlet\["
    with pytest.raises(ValueError, match=named + r"\d+\] \(\w+, region 'z3'\) differ"):
        manager.run()
    assert _files(tmp_path / "run") == before


def test_a_restart_from_an_earlier_checkpoint_sets_the_later_ones_aside(tmp_path):
    """The revised run ends at a lower step number than the first; the next default restart takes
    its last checkpoint, not one of the first run."""
    route = "quasi_static"
    folder = tmp_path / "run" / "checkpoints"
    _run(_raw(tmp_path, route, restart={"checkpoint_frequency": 1}))
    before = _files(folder)

    doubled = {"total": STEPS * _dt(route), "dt": 2 * _dt(route)}
    again = {"checkpoint_frequency": 1, "restart_from": str(folder)}
    revised = _run(_raw(tmp_path, route, time=doubled, restart={**again, "restart_step": 2}))
    assert revised.count == 5
    names = [f"step_{step:08d}" for step in (1, 2, 3, 4)]
    names += [f"superseded_{step:08d}" for step in (3, 4, 5)]
    assert sorted(path.name for path in folder.iterdir()) == names
    after = _files(folder)
    for step in (3, 4, 5):
        for name in ("fields.npz", "metadata.json"):
            kept = after[Path(f"superseded_{step:08d}") / name]
            assert kept == before[Path(f"step_{step:08d}") / name]

    default = _run(_raw(tmp_path, route, time=doubled, restart=again))
    assert (default.steps, default.count) == ([], revised.count)


def test_a_new_run_sets_the_checkpoints_of_the_earlier_one_aside(tmp_path):
    """They would be the latest for the next restart. A run that writes none leaves them."""
    route = "quasi_static"
    folder = tmp_path / "run" / "checkpoints"
    _run(_raw(tmp_path, route, restart={"checkpoint_frequency": 1}))
    before = _files(folder)
    _run(_raw(tmp_path, route))
    assert _files(folder) == before

    shorter = {"total": 2 * _dt(route), "dt": _dt(route)}
    _run(_raw(tmp_path, route, time=shorter, restart={"checkpoint_frequency": 1}))
    names = ["step_00000001", *(f"superseded_{step:08d}" for step in range(1, STEPS))]
    assert sorted(path.name for path in folder.iterdir()) == names
    after = _files(folder)
    for path, content in before.items():
        step, name = path.parts
        assert after[Path(step.replace("step_", "superseded_")) / name] == content


def test_a_new_run_in_a_used_vtu_directory_keeps_what_is_not_the_old_dump(tmp_path):
    """The checkpoints and the diagnostics lie in the output directory, whose old dump the first
    output of the second run clears. A restart then goes on with the second run's files."""
    route = "quasi_static"
    out = tmp_path / "run" / "out"
    folder = out / "checkpoints"

    def run(steps, **restart):
        time = {"total": steps * _dt(route), "dt": _dt(route)}
        raw = _raw(tmp_path, route, time=time, restart={"checkpoint_frequency": 1, **restart})
        raw["output"].update(format="vtu", frequency=1)
        raw["restart"]["checkpoint_directory"] = str(folder)
        raw["debug"]["step_diagnostics_csv"] = str(out / "steps.csv")
        raw["debug"]["solver_iteration_csv"] = str(out / "diagnostics" / "iterations.csv")
        return _run(raw)

    def numbers(name):
        return sorted({int(row["step"]) for row in _csv_rows(out / name)})

    run(4)
    before = _files(folder)
    assert (out / "step_000003").is_dir()
    run(3)
    assert not (out / "step_000003").exists()
    after = _files(folder)
    for path, content in before.items():
        step, name = path.parts
        assert after[Path(step.replace("step_", "superseded_")) / name] == content
    assert sorted(path.name for path in folder.glob("step_*")) == ["step_00000001", "step_00000002"]
    for name in ("steps.csv", "diagnostics/iterations.csv"):
        assert numbers(name) == [1, 2, 3]

    run(5, restart_from=str(folder))
    for name in ("steps.csv", "diagnostics/iterations.csv"):
        assert numbers(name) == [1, 2, 3, 4, 5]


# -- what the conditions act on -------------------------------------------------------------


def test_an_initial_velocity_on_other_nodes_under_the_same_name_is_refused(tmp_path, caplog):
    route = "explicit_dynamic"

    def raw(restart):
        time = {"total": 4.0e-7, "dt": "auto"}
        config = _raw(tmp_path, route, time=time, restart=restart)
        start = {"region": "x1", "components": ["y"], "value": 1.0}
        config["boundary_conditions"]["initial_velocity"] = [start]
        return config

    _run(raw({"checkpoint_frequency": 1}))
    _write_mesh(tmp_path / "bar.inp", drop="x1")
    checkpoints = tmp_path / "run" / "checkpoints"
    again = {"restart_from": str(checkpoints), "restart_step": 1}
    named = r"the nodes of boundary_conditions\.initial_velocity\[0\] \(.*region 'x1'\) differ"
    with pytest.raises(ValueError, match=named):
        _manager(raw(again)).run()

    # Not recorded, as in a checkpoint of an earlier version: it loads, with one warning.
    path = checkpoints / "step_00000001" / "metadata.json"
    metadata = json.loads(path.read_text())
    assert len(metadata["identity"].pop("roller_and_start_bindings")) == 1
    path.write_text(json.dumps(metadata))
    with caplog.at_level(logging.WARNING):
        assert _run(raw(again)).steps
    warned = [r for r in caplog.records if "does not record the nodes" in r.getMessage()]
    assert len(warned) == 1


def test_a_pressure_on_other_faces_under_the_same_name_is_refused(tmp_path):
    route = "explicit_dynamic"
    loads = [{"type": "pressure", "region": "x1", "value": 1.0e6}]
    time = {"total": 4.0e-7, "dt": "auto"}
    _run(_raw(tmp_path, route, time=time, loads=loads, restart={"checkpoint_frequency": 1}))
    _write_mesh(tmp_path / "bar.inp", drop="x1")  # two of the three faces are left
    again = {"restart_from": str(tmp_path / "run" / "checkpoints")}
    manager = _manager(_raw(tmp_path, route, time=time, loads=loads, restart=again))
    named = r"the faces of boundary_conditions\.loads\[0\] \(pressure, region 'x1'\) differ"
    with pytest.raises(ValueError, match=named):
        manager.run()


@pytest.mark.parametrize("route", ["quasi_static", "implicit_dynamic_thermal", "explicit_dynamic"])
def test_a_checkpoint_without_the_nodes_loads_with_one_warning(tmp_path, caplog, route):
    """As written before runs recorded what their conditions act on and which controls they
    wrote."""
    step = EXPLICIT_CHECKPOINT if route in EXPLICIT_ROUTES else 2
    full = _run(_raw(tmp_path, route, restart={"checkpoint_frequency": 1}))
    checkpoints = tmp_path / "run" / "checkpoints"
    path = checkpoints / f"step_{step:08d}" / "metadata.json"
    metadata = json.loads(path.read_text())
    assert len(metadata["identity"].pop("boundary_bindings")) >= 2
    assert metadata.pop("control_names") == sorted(metadata["controls"])
    path.write_text(json.dumps(metadata))

    checkpoint = {"restart_from": str(checkpoints), "restart_step": step}
    with caplog.at_level(logging.WARNING):
        resumed = _run(_raw(tmp_path, route, restart=checkpoint, folder="resumed"))
    warned = [r for r in caplog.records if "does not record the nodes" in r.getMessage()]
    assert len(warned) == 1
    assert resumed.steps == full.steps[step + 1 :]
    _assert_same_bits(resumed.state, full.state)
