"""Checked grouped mechanics and Fourier heat on the ordinary manager route."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.thermal_steps import observe_thermal_step
from taichi.lang import impl

from ticonstit.EVP_Uni import constitutive_model
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_spec = importlib.util.spec_from_file_location(
    "_single_owner_heat_fixture", Path(__file__).with_name("test_plastic_heat_source.py")
)
assert _spec is not None and _spec.loader is not None
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)
pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

DT = 0.01
STEPS = 5
OWNERS = [7, 101]
HEATING = np.array([0.35, 0.85])
DENSITY = np.array([7850.0, 7900.0])
HEAT_CAPACITY = np.array([460.0, 530.0])
CONDUCTIVITY = np.array([45.0, 11.0])
YIELD = np.array([330.0e6, 450.0e6])
T0 = fixture.T0


def _configure(tmp_path, order, *, owner_sequence=OWNERS, steps=STEPS, restart=None):
    restarting = restart is not None
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = tmp_path / "bar.inp"
    nelm = len(owner_sequence)
    fixture._write_bar_mesh(mesh, nx=nelm, n_hot=nelm)
    old = "*ELSET, ELSET=0\n" + ", ".join(str(e + 1) for e in range(nelm)) + "\n"
    regions = "".join(
        f"*ELSET, ELSET={owner}\n"
        + ", ".join(str(e + 1) for e, value in enumerate(owner_sequence) if value == owner)
        + "\n"
        for owner in OWNERS
    )
    contents = mesh.read_text()
    assert contents.count(old) == 1
    mesh.write_text(contents.replace(old, regions))
    raw = fixture._raw(
        "implicit_dynamic",
        "small_strain",
        mesh,
        tmp_path / "out",
        held=False,
        conductivity=45.0,
    )
    cards = {}
    for i, owner in enumerate(OWNERS):
        card = fixture._material(owner, float(YIELD[i]), float(CONDUCTIVITY[i]))
        card["Elastic"]["rho"] = float(DENSITY[i])
        card["Thermal"]["specific_heat"] = float(HEAT_CAPACITY[i])
        card["Thermal"]["QT_factor"] = float(HEATING[i])
        cards[owner] = card
    raw["materials"] = [cards[owner] for owner in order]
    raw["optimization"] = {
        "field_allocation": "global",
        "ti_type": "f64",
        "enable_permutation": list(order) != OWNERS,
        "enable_morton_sort": list(order) != OWNERS,
    }
    raw["solver"]["time"].update(
        dt=DT,
        n_steps=steps,
        total=DT * steps,
        cutback={"enabled": False},
    )
    raw["solver"]["thermal"]["rtol"] = 1.0e-13
    raw["output"].update(format="npz", mode="time_interval", time_interval=1.0e6)
    for bc in raw["boundary_conditions"]["dirichlet"]:
        if bc["region"] == "z1":
            bc["value"]["t_end"] = (STEPS + 1) * DT
    if nelm > 2:
        raw["restart"] = {
            "checkpoint_frequency": int(not restarting),
            "checkpoint_directory": str(tmp_path / "checkpoints"),
            "restart_from": str(restart) if restarting else None,
        }
    path = tmp_path / "coupled.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path, mesh


def _thermal_reference(owners):
    ndof = len(owners) + 1
    capacity = np.zeros(ndof)
    stiffness = np.zeros((ndof, ndof))
    length = fixture.H_MM * 1.0e-3
    area = length**2
    for e, owner in enumerate(owners):
        card = OWNERS.index(owner)
        rows = np.s_[e : e + 2]
        capacity[rows] += DENSITY[card] * HEAT_CAPACITY[card] * length * area / 2.0
        stiffness[rows, rows] += CONDUCTIVITY[card] * area / length * np.array([[1, -1], [-1, 1]])
    return capacity, np.diag(capacity) + DT * stiffness


@ti.func
def _limit_selected_cpp(self, inp: ti.template()):
    if ti.static(self._test_cpp_failure_enabled):
        if self._test_cpp_failure[None]:
            inp.max_iter = -1
    return self._test_original_cpp(inp)


def _state(manager):
    names = (
        "Displacement",
        "Displacement0",
        "Velocity",
        "Velocity0",
        "Acceleration",
        "Stress",
        "Stress0",
        "Strain",
        "Strain0",
        "PEEQ",
        "PEEQ0",
        "EPrate",
        "EPrate0",
        "Temperature",
        "Temperature0",
        "dTemperature",
        "T_GP",
        "Heat_Source",
        "El_Temp",
        "El_Temp0",
        "Force",
    )
    return {
        name: getattr(manager, name).to_numpy() for name in names if manager.fields.has_field(name)
    }


def _thermal_oracle(manager, owners):
    x = manager.position.to_numpy()[:, 0] / (fixture.H_MM * 1.0e-3)
    levels = np.rint(x).astype(int)
    np.testing.assert_array_equal(np.unique(levels), np.arange(len(owners) + 1))
    quadrature = manager.element.GPs.to_numpy()
    weight = manager.Vol0.to_numpy() * quadrature[:, 3]
    fraction = 0.5 * (1.0 + quadrature[:, 0])
    capacity, effective = _thermal_reference(owners)
    heat_fraction = HEATING[[OWNERS.index(owner) for owner in owners], None]
    reference = np.full(len(owners) + 1, T0)
    peeq_old = manager.PEEQ.to_numpy()
    total_heat = 0.0

    def check():
        nonlocal reference, peeq_old, total_heat
        peeq = manager.PEEQ.to_numpy()
        vm = fixture._von_mises(manager.Stress.to_numpy())
        power = heat_fraction * vm * (peeq - peeq_old) / DT
        np.testing.assert_allclose(manager.Heat_Source.to_numpy(), power, rtol=5.0e-8, atol=1.0e-3)
        load = np.zeros_like(capacity)
        for e, local_power in enumerate(power * weight):
            load[e] += np.dot(1.0 - fraction, local_power)
            load[e + 1] += np.dot(fraction, local_power)
        old_reference = reference
        reference = np.linalg.solve(effective, capacity * old_reference + DT * load)
        actual = manager.Temperature.to_numpy()
        np.testing.assert_allclose(actual, reference[levels], atol=1.0e-8, rtol=0.0)
        np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual)
        np.testing.assert_allclose(
            manager.dTemperature.to_numpy(),
            (reference - old_reference)[levels],
            atol=1.0e-8,
            rtol=0.0,
        )
        heat = (power * weight).sum(axis=1) * DT
        total_heat += float(heat.sum())
        actual_heat = (actual - T0) @ (capacity[levels] / 4.0)
        np.testing.assert_allclose(actual_heat, total_heat, rtol=5.0e-8, atol=1.0e-12)
        gp = np.stack(
            [
                (1.0 - fraction) * reference[e] + fraction * reference[e + 1]
                for e in range(len(owners))
            ]
        )
        for name in ("T_GP", "El_Temp", "El_Temp0"):
            np.testing.assert_allclose(getattr(manager, name).to_numpy(), gp, atol=1.0e-8, rtol=0.0)
        peeq_old = peeq
        return actual, heat

    return check


@pytest.mark.parametrize("reverse", [False, True])
def test_grouped_coupled_fourier_rejects_and_retries_one_step(
    tmp_path, monkeypatch, record_property, reverse
):
    order = OWNERS[::-1] if reverse else OWNERS
    path, _ = _configure(tmp_path, order)
    manager = UnifiedSimManager(config_path=path)
    strategy = manager.strategy
    thermal_op = manager.components.fe_operators["thermal"]
    assert thermal_op.integrator.has_checked_trial
    switch = ti.field(ti.i32, shape=())
    cpp = constitutive_model._Closest_Point_Projection_impl
    monkeypatch.setattr(constitutive_model, "_test_original_cpp", cpp, raising=False)
    monkeypatch.setattr(constitutive_model, "_Closest_Point_Projection_impl", _limit_selected_cpp)
    for owner, material in manager._materials.items():
        monkeypatch.setattr(material, "_test_cpp_failure", switch, raising=False)
        monkeypatch.setattr(material, "_test_cpp_failure_enabled", owner == 101, raising=False)
    check = _thermal_oracle(manager, OWNERS)
    advance = strategy._advance
    traces = []
    history = []
    heat = []

    def capture():
        if len(history) < 2:
            result = advance()
        else:
            with observe_thermal_step(callsites=True) as events:
                result = advance()
            traces.append(dict(events))
        assert result.converged
        values, power = check()
        history.append(values)
        heat.append(power)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(strategy, "_advance", capture)
        manager.run()
    assert manager.strategy.step_count == len(history) == STEPS
    assert np.all(np.sum(heat, axis=0) > 0.0)
    assert strategy.time == pytest.approx(STEPS * DT)
    for counts in traces:
        assert counts.get("to_numpy", 0) == counts.get("from_numpy", 0) == 0
        # Two scalar reads per step: the checked thermal increment norm, and the implicit
        # Newmark start's predictor-shift norm (compared with the predictor residual).
        assert counts["kernel_result:checked_increment_norm"] == 1
        assert counts["kernel_result:_scaled_mass_delta_norm"] == 1
        assert counts["sync"] == 2

    accepted = _state(manager)
    fixed = manager.components.fe_operators["mechanical"].bc_context.get_constraints("displacement")
    accepted_bc = fixed.xD.to_numpy()
    old_time = strategy.time
    strategy._step_count += 1
    accepted_controls = (
        strategy.step_count,
        strategy.dt,
        strategy._checkpoint_controls(),
        strategy._cutback_dt,
        strategy._cutback_successes,
        strategy._cut_landing,
    )
    snapshot = strategy._cutback_snapshot
    heat_names = ("Heat_Source", "dTemperature", "T_GP")
    assert set(heat_names) <= set(snapshot.names)
    heat_copies = [snapshot._copies[name] for name in heat_names]
    scratch = manager._execution_storage.thermal_trial_scratch(manager.Nnodes, manager.default_fp)
    assert scratch.increment is thermal_op.integrator.trial_increment
    assert scratch.payload_bytes == 8 * manager.Nnodes + 4
    resident = (*heat_copies, scratch.increment, scratch.source_status)
    snode_ids = tuple(field.snode.ptr.id for field in resident)
    tree_count = impl.get_runtime().prog.get_snode_tree_size()
    failures = {}
    thermal = strategy._thermal_sub
    solver = manager.components.solvers.thermal
    solve = solver.solve
    observed = []

    def record_solve(*args, **kwargs):
        result = solve(*args, **kwargs)
        observed.append(result)
        return result

    def reject(label, pattern):
        with (
            observe_thermal_step(callsites=True) as events,
            pytest.raises(RuntimeError, match=pattern),
        ):
            advance()
        failures[label] = dict(events)
        assert strategy.time == old_time
        assert (
            strategy.step_count,
            strategy.dt,
            strategy._checkpoint_controls(),
            strategy._cutback_dt,
            strategy._cutback_successes,
            strategy._cut_landing,
        ) == accepted_controls
        np.testing.assert_array_equal(fixed.xD.to_numpy(), accepted_bc)
        assert not thermal_op.is_transient
        assert strategy._cutback_snapshot is snapshot
        assert (
            manager._execution_storage.thermal_trial_scratch(manager.Nnodes, manager.default_fp)
            is scratch
        )
        assert tuple(field.snode.ptr.id for field in resident) == snode_ids
        assert impl.get_runtime().prog.get_snode_tree_size() == tree_count
        for name, value in _state(manager).items():
            np.testing.assert_array_equal(value, accepted[name], err_msg=name)

    with monkeypatch.context() as patch:
        patch.setattr(thermal, "_maxiter", 1)
        patch.setattr(solver, "solve", record_solve)
        reject("finite_thermal_exhaustion", r"CG failed.*info=1, iterations=1")
    assert len(observed) == 1 and observed[0][:2] == (1, 1)

    archive = strategy._archive_state

    def fail_after_archive():
        archive()
        raise RuntimeError("coupled failure after archive publication")

    with monkeypatch.context() as patch:
        patch.setattr(strategy, "_archive_state", fail_after_archive)
        reject("post_publish", "coupled failure after archive publication")

    thermal_calls = []

    def record_thermal(*args, **kwargs):
        thermal_calls.append((args, kwargs))
        raise AssertionError("thermal solve ran after mechanics failure")

    switch[None] = 1
    with monkeypatch.context() as patch:
        patch.setattr(thermal, "step", record_thermal)
        reject("mechanical_cpp", "return map failed in material group")
    switch[None] = 0
    mechanical = strategy._solve_mechanical

    def fail_after_mechanics(*args, **kwargs):
        result = mechanical(*args, **kwargs)
        assert result.converged
        result.converged = False
        result.metadata["status"] = "max_iters"
        return result

    with monkeypatch.context() as patch:
        patch.setattr(thermal, "step", record_thermal)
        patch.setattr(strategy, "_solve_mechanical", fail_after_mechanics)
        reject("mechanical_status", "Grouped mechanical solve did not converge")
    assert not thermal_calls

    result = advance()
    assert result.converged and result.time == pytest.approx((STEPS + 1) * DT)
    retry, _ = check()
    record_property("step_observations", json.dumps(traces, sort_keys=True))
    record_property("failed_observations", json.dumps(failures, sort_keys=True))
    record_property("rejected_thermal_cg", json.dumps(list(observed[0])))
    record_property("thermal_trial_scratch_bytes", scratch.payload_bytes)
    record_property(
        "additional_coupled_snapshot_bytes", sum(accepted[name].nbytes for name in heat_names)
    )
    record_property("stable_snode_tree_count", tree_count)
    np.savez(
        tmp_path / "coupled_reference.npz",
        temperature=history,
        generated_heat_by_owner=heat,
        retry=retry,
    )


def test_grouped_coupled_fourier_restart_validates_heat_state_before_upload(
    tmp_path, record_property
):
    owners = [7, 101, 7]
    path, _ = _configure(tmp_path / "writer", OWNERS, owner_sequence=owners, steps=2)
    writer = UnifiedSimManager(config_path=path)
    assert writer.components.fe_operators["thermal"].integrator.has_checked_trial
    writer.run()
    assert writer.strategy.time == pytest.approx(2 * DT)
    before_restart = _state(writer)
    original_checkpoint = tmp_path / "writer/checkpoints/step_00000001"
    original_meta = json.loads((original_checkpoint / "metadata.json").read_text())
    required = ("Heat_Source", "dTemperature", "T_GP")
    assert original_meta["layout_version"] == 2
    assert set(required) <= set(original_meta["field_names"])

    path, _ = _configure(
        tmp_path / "reader",
        OWNERS[::-1],
        owner_sequence=owners,
        steps=4,
        restart=original_checkpoint.parent,
    )
    reader = UnifiedSimManager(config_path=path)
    assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
    assert reader.components.fe_operators["thermal"].integrator.has_checked_trial
    reader.strategy.initialize()
    reader_checkpoint = reader.strategy._checkpoint_mgr
    reader.Heat_Source.fill(17.0)
    reader.dTemperature.fill(-0.25)
    reader.T_GP.fill(777.0)
    expected = _state(reader)
    with np.load(original_checkpoint / "fields.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}

    for name in required:
        damaged = tmp_path / f"missing_{name}" / original_checkpoint.name
        shutil.copytree(original_checkpoint, damaged)
        reduced = {field: data for field, data in arrays.items() if field != name}
        np.savez(damaged / "fields.npz", **reduced)
        metadata = {**original_meta, "field_names": sorted(reduced), "n_fields": len(reduced)}
        (damaged / "metadata.json").write_text(json.dumps(metadata))
        reader_checkpoint._config.restart_from = damaged.parent
        with (
            observe_thermal_step() as events,
            pytest.raises(ValueError, match=rf"missing=\['{name}'\]"),
        ):
            reader.strategy._checkpoint_load()
        assert events.get("from_numpy", 0) == 0
        for field, value in _state(reader).items():
            np.testing.assert_array_equal(value, expected[field], err_msg=field)

    reader_checkpoint._config.restart_from = original_checkpoint.parent
    assert reader.strategy._checkpoint_load() == (1, pytest.approx(2 * DT), DT)
    for name, value in _state(reader).items():
        np.testing.assert_array_equal(value, before_restart[name], err_msg=name)
    reader.run()
    assert reader.strategy.step_count == 4
    assert reader.strategy.time == pytest.approx(4 * DT)

    path, _ = _configure(tmp_path / "continuous", OWNERS, owner_sequence=owners, steps=4)
    continuous = UnifiedSimManager(config_path=path)
    continuous.run()
    reference = _state(continuous)
    for name, value in _state(reader).items():
        np.testing.assert_allclose(value, reference[name], rtol=1.0e-11, atol=1.0e-10, err_msg=name)
    record_property("writer_permutation", json.dumps(writer.domain_manager.perm2orig.tolist()))
    record_property("reader_permutation", json.dumps(reader.domain_manager.perm2orig.tolist()))
    record_property("missing_fields_rejected_before_upload", json.dumps(required))


def test_grouped_coupled_fourier_setup_checks_each_displacement_component(tmp_path):
    path, _ = _configure(tmp_path, OWNERS)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["boundary_conditions"]["dirichlet"] = [
        bc for bc in raw["boundary_conditions"]["dirichlet"] if bc["region"] != "z1"
    ]
    path.write_text(yaml.safe_dump(raw))
    manager = UnifiedSimManager(config_path=path)
    assert not manager.components.fe_operators["thermal"].integrator.has_checked_trial


def test_three_grouped_fourier_cards_keep_the_checked_heat_balance(tmp_path, monkeypatch):
    """A third owner with its own density, capacity, conductivity, strength and heating."""
    module = sys.modules[__name__]
    for name, third in (
        ("HEATING", 0.6),
        ("DENSITY", 7700.0),
        ("HEAT_CAPACITY", 490.0),
        ("CONDUCTIVITY", 25.0),
        ("YIELD", 390.0e6),
    ):
        monkeypatch.setattr(module, name, np.append(getattr(module, name), third))
    owners = [7, 101, 205]
    monkeypatch.setattr(module, "OWNERS", owners)
    path, _ = _configure(tmp_path, owners, owner_sequence=owners)
    manager = UnifiedSimManager(config_path=path)
    assert manager.components.fe_operators["thermal"].integrator.has_checked_trial
    assert len(manager.components.fe_operators["mechanical"].group_operators) == 3
    strategy = manager.strategy
    check = _thermal_oracle(manager, owners)
    advance = strategy._advance
    heat = []

    def capture():
        result = advance()
        assert result.converged
        heat.append(check()[1])
        return result

    monkeypatch.setattr(strategy, "_advance", capture)
    manager.run()
    assert len(heat) == STEPS and strategy.time == pytest.approx(STEPS * DT)
    assert np.all(np.sum(heat, axis=0) > 0.0)


@pytest.mark.parametrize(
    "options",
    [
        {"mechanical": {"linear_solver": "gmres", "preconditioner": "none"}},
        {"thermal": {"linear_solver": "bicgstab"}},
        {"thermal": {"linear_solver": "cg", "preconditioner": "none"}},
        {"thermal": {"linear_solver": "bicgstab", "preconditioner": "none"}},
        {"newmark": {"beta": 0.3025, "gamma": 0.6}},
        {"cutback": {"enabled": True, "max_cuts": 2}},
    ],
    ids=[
        "mechanical_gmres",
        "thermal_bicgstab",
        "thermal_cg_none",
        "thermal_bicgstab_none",
        "damped_newmark",
        "cutback",
    ],
)
def test_grouped_coupled_fourier_options_keep_the_checked_heat_balance(
    tmp_path, monkeypatch, options
):
    path, _ = _configure(tmp_path, OWNERS)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    solver = raw["solver"]
    solver["mechanical"].update(options.get("mechanical", {}))
    solver["thermal"].update(options.get("thermal", {}))
    if "newmark" in options:
        solver["newmark"] = options["newmark"]
    if "cutback" in options:
        solver["time"]["cutback"] = options["cutback"]
    path.write_text(yaml.safe_dump(raw))
    manager = UnifiedSimManager(config_path=path)
    assert manager.components.fe_operators["thermal"].integrator.has_checked_trial
    strategy = manager.strategy
    check = _thermal_oracle(manager, OWNERS)
    advance = strategy._advance
    heat = []

    def capture():
        result = advance()
        assert result.converged
        heat.append(check()[1])
        return result

    monkeypatch.setattr(strategy, "_advance", capture)
    manager.run()
    assert len(heat) == STEPS and strategy.time == pytest.approx(STEPS * DT)
    assert np.all(np.sum(heat, axis=0) > 0.0)
