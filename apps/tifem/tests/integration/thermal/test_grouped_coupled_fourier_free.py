"""Check one free mechanical displacement coupled to a Fourier step."""

import gc
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers import coupled_free_reference as oracle
from _helpers.thermal_steps import observe_thermal_step
from taichi.lang import impl

from tifem.Sim_managers.strategies.checkpoint import CheckpointManager
from tifem.Sim_managers.unified_manager import UnifiedSimManager


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fixture = _module(
    "_grouped_coupled_fixture", Path(__file__).with_name("test_grouped_coupled_fourier.py")
)
_FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/material_domain_thermal"
REFERENCE = json.loads((_FIXTURES / "references/coupled_free_reference.json").read_text())
BOUNDS = json.loads((_FIXTURES / "references/coupled_free_acceptance_bounds.json").read_text())


@pytest.fixture
def fresh_taichi_cpu_runtime(taichi_initialized):
    """Reset the native runtime between independent manager fixtures."""
    ti = taichi_initialized
    if ti is None:
        pytest.skip("Taichi not available")
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    try:
        yield ti
    finally:
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)


pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")


def _configure(tmp_path, *, reverse=False, steps=oracle.STEPS, restart=None, free=oracle.FREE):
    path, mesh = fixture._configure(
        tmp_path,
        fixture.OWNERS[::-1] if reverse else fixture.OWNERS,
        owner_sequence=oracle.OWNERS,
        steps=steps,
        restart=restart,
    )
    mesh_text = mesh.read_text()
    held = [i + 1 for i in np.flatnonzero(oracle.REFERENCE_NODES[:, 2] == oracle.SIDE)]
    old = "*NSET, NSET=z1\n" + ", ".join(map(str, held)) + "\n"
    assert mesh_text.count(old) == 1
    held.remove(free + 1)
    mesh.write_text(mesh_text.replace(old, "*NSET, NSET=z1\n" + ", ".join(map(str, held)) + "\n"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["solver"]["time"].update(dt=oracle.DT, total=steps * oracle.DT, n_steps=steps)
    for bc in raw["boundary_conditions"]["dirichlet"]:
        if bc["region"] == "z1":
            bc["value"].update(end=oracle.END_U, t_end=(oracle.STEPS + 1) * oracle.DT)
    path.write_text(yaml.safe_dump(raw))
    return path, mesh


def _geometry(manager):
    positions = manager.position.to_numpy()
    np.testing.assert_array_equal(positions, oracle.REFERENCE_NODES)
    gauss = manager.element.GPs.to_numpy()
    differences = np.linalg.norm(gauss[:, None, :3] - oracle.POINTS[None, :, :], axis=-1)
    gp_order = np.argmin(differences, axis=1)
    np.testing.assert_array_equal(np.sort(gp_order), np.arange(8))
    assert differences.min(axis=1).max() < 1e-14
    weights = manager.Vol0.to_numpy() * gauss[:, 3]
    np.testing.assert_allclose(weights, oracle.VOLUME / 8, rtol=3e-15, atol=0)
    return gp_order, weights


def _compare(actual, expected, key):
    value = np.asarray(actual)
    assert np.isfinite(value).all(), key
    np.testing.assert_allclose(value, expected, rtol=0.0, atol=BOUNDS[key], err_msg=key)
    return float(np.max(np.abs(value - expected)))


def _run(manager, monkeypatch, *, start=0, end=oracle.STEPS):
    strategy = manager.strategy
    gp_order, weights = _geometry(manager)
    errors = {}
    traces = []
    diagnostics = []
    arrays = []
    advance = strategy._advance
    capacity = np.asarray(REFERENCE["capacity_J_K"])
    initial = manager.Temperature.to_numpy()
    np.testing.assert_array_equal(manager.Temperature0.to_numpy(), initial)
    if start == 0:
        np.testing.assert_array_equal(initial, oracle.INITIAL_K)
    accumulated_heat = float(capacity @ (initial - oracle.INITIAL_K))

    def capture():
        nonlocal accumulated_heat
        index = start + len(arrays)
        expected = REFERENCE["steps"][index]
        if index >= 2:
            with observe_thermal_step(callsites=True) as events:
                result = advance()
            traces.append(dict(events))
        else:
            result = advance()
        assert result.converged, result
        meta = result.metadata["solver_diagnostics"]["mechanical"]
        assert meta["history_rows"]
        diagnostics.append(meta)
        np.testing.assert_allclose(result.time, expected["time_s"], rtol=1e-15, atol=0)
        state = fixture._state(manager)
        for name, key, bound in (
            ("Displacement", "u_z_m", "absolute_displacement_m"),
            ("Velocity", "v_z_m_s", "absolute_velocity_m_s"),
            ("Acceleration", "a_z_m_s2", "absolute_acceleration_m_s2"),
        ):
            np.testing.assert_array_equal(state[name][:, :2], 0.0)
            errors.setdefault(name, []).append(_compare(state[name][:, 2], expected[key], bound))
        for name, key, bound in (
            ("Stress", "stress_Pa", "absolute_stress_Pa"),
            ("Strain", "strain", "absolute_total_strain"),
            ("PEEQ", "peeq", "absolute_PEEQ"),
            ("EPrate", "plastic_rate_s_inv", "absolute_EPrate_per_s"),
            ("Heat_Source", "heat_source_W_m3", "absolute_heat_source_W_m3"),
            ("T_GP", "gp_temperature_K", "absolute_temperature_K"),
            ("El_Temp", "gp_temperature_K", "absolute_temperature_K"),
            ("El_Temp0", "gp_temperature_K", "absolute_temperature_K"),
        ):
            expected_gp = np.asarray(expected[key])[:, gp_order]
            errors.setdefault(name, []).append(_compare(state[name], expected_gp, bound))
        for name, key, bound in (
            ("Temperature", "temperature_K", "absolute_temperature_K"),
            ("Temperature0", "temperature_K", "absolute_temperature_K"),
            ("dTemperature", "temperature_increment_K", "absolute_temperature_increment_K"),
        ):
            errors.setdefault(name, []).append(_compare(state[name], expected[key], bound))
        free_inertia = (
            REFERENCE["lumped_mass_kg"][oracle.FREE] * state["Acceleration"][oracle.FREE, 2]
        )
        _compare(
            free_inertia,
            expected["free_inertial_force_N"],
            "absolute_independent_projected_balance_N",
        )
        _compare(state["Force"][oracle.FREE, 2], 0.0, "absolute_actual_projected_residual_N")
        source_heat = (state["Heat_Source"] * weights).sum(axis=1) * oracle.DT
        owner_heat = [
            float(source_heat[np.asarray(oracle.OWNERS) == o].sum()) for o in oracle.CARDS
        ]
        _compare(owner_heat, expected["owner_heat_J"], "absolute_owner_heat_J")
        accumulated_heat += float(np.sum(source_heat))
        heat = float(capacity @ (state["Temperature"] - oracle.INITIAL_K))
        _compare(heat, expected["cumulative_heat_J"], "absolute_cumulative_heat_J")
        _compare(heat, accumulated_heat, "absolute_actual_source_vs_temperature_energy_J")
        arrays.append(state)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(strategy, "_advance", capture)
        manager.run()
    assert len(arrays) == end - start
    assert end == strategy.step_count
    assert strategy.time == pytest.approx(end * oracle.DT)
    assert (
        max(s["max_conduction_effect_K"] for s in REFERENCE["steps"][2:])
        > BOUNDS["minimum_warmed_conduction_effect_K"]
    )
    assert (
        min(abs(s["free_inertial_force_N"]) for s in REFERENCE["steps"])
        > BOUNDS["minimum_free_inertial_force_N"]
    )
    return traces, diagnostics, arrays, {name: max(values) for name, values in errors.items()}


def _build(tmp_path, **kwargs):
    path, _ = _configure(tmp_path, **kwargs)
    manager = UnifiedSimManager(config_path=path)
    assert manager.components.fe_operators["thermal"].integrator.has_checked_trial
    return manager


@pytest.mark.parametrize("reverse", [False, True])
def test_one_free_dof_fourier_step_checks_equilibrium_and_rejects_failures(
    tmp_path, monkeypatch, record_property, reverse
):
    manager = _build(tmp_path, reverse=reverse)
    traces, diagnostics, states, errors = _run(manager, monkeypatch)
    strategy = manager.strategy
    assert strategy._checked_coupled_trial
    for trace in traces:
        assert trace.get("to_numpy", 0) == trace.get("from_numpy", 0) == 0
        # Two scalar reads per step: the checked thermal increment norm, and the implicit
        # Newmark start's predictor-shift norm (compared with the predictor residual).
        assert trace["kernel_result:checked_increment_norm"] == 1
        assert trace["kernel_result:_scaled_mass_delta_norm"] == 1
        assert trace["sync"] == 2
    for meta in diagnostics:
        assert len(meta["history_rows"]) > 1
        assert all(row["linear_iters"] == 1 for row in meta["history_rows"])

    accepted = fixture._state(manager)
    strategy._step_count += 1
    controls = strategy.time, strategy.dt, strategy.step_count, strategy._checkpoint_controls()
    operators = manager.components.fe_operators
    fixed = operators["mechanical"].bc_context.get_constraints("displacement")
    fixed_values = fixed.xD.to_numpy()
    thermal = strategy._thermal_sub
    snapshot = strategy._cutback_snapshot
    scratch = manager._execution_storage.thermal_trial_scratch(manager.Nnodes, manager.default_fp)
    assert scratch.increment is operators["thermal"].integrator.trial_increment
    assert scratch.payload_bytes == 8 * manager.Nnodes + 4
    extras = ("Heat_Source", "dTemperature", "T_GP")
    resident = [
        scratch.increment,
        scratch.source_status,
        *(snapshot._copies[name] for name in extras),
    ]
    storage_ids = [field.snode.ptr.id for field in resident]
    trees = impl.get_runtime().prog.get_snode_tree_size()
    failures = {}

    def reject(label, pattern):
        with (
            observe_thermal_step(callsites=True) as events,
            pytest.raises(RuntimeError, match=pattern),
        ):
            strategy._advance()
        failures[label] = dict(events)
        assert strategy._cutback_snapshot is snapshot
        assert (
            strategy.time,
            strategy.dt,
            strategy.step_count,
            strategy._checkpoint_controls(),
        ) == controls
        np.testing.assert_array_equal(fixed.xD.to_numpy(), fixed_values)
        for name, value in fixture._state(manager).items():
            np.testing.assert_array_equal(value, accepted[name], err_msg=name)
        assert not operators["thermal"].is_transient
        assert impl.get_runtime().prog.get_snode_tree_size() == trees
        assert [field.snode.ptr.id for field in resident] == storage_ids

    cg_results = []
    solver = manager.components.solvers.thermal
    solve = solver.solve

    def observe_cg(*args, **kwargs):
        result = solve(*args, **kwargs)
        cg_results.append(result)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(thermal, "_maxiter", 1)
        patch.setattr(solver, "solve", observe_cg)
        reject("thermal_cg", r"CG failed.*info=1, iterations=1")
    assert len(cg_results) == 1 and cg_results[0][:2] == (1, 1)

    mechanical = strategy._solve_mechanical
    mechanical_results = []

    def observe_mechanics(*args, **kwargs):
        result = mechanical(*args, **kwargs)
        mechanical_results.append(result)
        return result

    def forbidden_thermal(*args, **kwargs):
        raise AssertionError("Rejected mechanical solve reached the thermal step")

    with monkeypatch.context() as patch:
        patch.setattr(strategy._mech_sub, "_maxiter", 1)
        patch.setattr(strategy, "_solve_mechanical", observe_mechanics)
        patch.setattr(thermal, "step", forbidden_thermal)
        reject("mechanical_newton", "Grouped mechanical solve did not converge")
    assert len(mechanical_results) == 1
    failed_mech = mechanical_results[0]
    assert not failed_mech.converged and failed_mech.iterations == 1
    assert failed_mech.metadata["status"] == "max_iters"

    archive = strategy._archive_state

    def fail_after_archive():
        archive()
        raise RuntimeError("coupled state publication failed")

    with monkeypatch.context() as patch:
        patch.setattr(strategy, "_archive_state", fail_after_archive)
        reject("post_archive", "coupled state publication failed")

    retry = strategy._advance()
    assert retry.converged and retry.time == pytest.approx((oracle.STEPS + 1) * oracle.DT)
    retried = fixture._state(manager)
    assert np.any(retried["PEEQ"] > accepted["PEEQ"])
    assert np.max(retried["Temperature"] - accepted["Temperature"]) > 0.0
    np.testing.assert_allclose(
        retried["Temperature"] - accepted["Temperature"],
        retried["dTemperature"],
        rtol=0.0,
        atol=6e-14,
    )
    np.testing.assert_array_equal(retried["T_GP"], retried["El_Temp"])
    np.testing.assert_array_equal(retried["T_GP"], retried["El_Temp0"])
    record_property("step_observations", json.dumps(traces, sort_keys=True))
    record_property("maximum_absolute_errors", json.dumps(errors, sort_keys=True))
    record_property("mechanical_solver_diagnostics", json.dumps(diagnostics, sort_keys=True))
    record_property("failed_step_observations", json.dumps(failures, sort_keys=True))
    record_property("failed_thermal_cg", json.dumps(cg_results[0]))
    record_property("failed_mechanical_residual_N", failed_mech.residual_norm)
    record_property("trial_workspace_bytes", scratch.payload_bytes)
    record_property("thermal_snapshot_bytes", sum(accepted[name].nbytes for name in extras))
    record_property("stable_snode_trees", trees)
    np.savez(
        tmp_path / "free_coupled_trajectory.npz",
        **{name: [s[name] for s in states] for name in states[0]},
        **{f"retry_{name}": value for name, value in retried.items()},
    )


def _reject_before_upload(reader, root, monkeypatch, *, match):
    before = fixture._state(reader)

    def unexpected(*args, **kwargs):
        raise AssertionError("Rejected checkpoint reached field uploads")

    monkeypatch.setattr(CheckpointManager, "_upload_state", unexpected)
    reader.strategy._checkpoint_mgr._config.restart_from = root
    with observe_thermal_step() as events, pytest.raises(ValueError, match=match):
        reader.strategy._checkpoint_load()
    assert events.get("from_numpy", 0) == 0
    for name, values in fixture._state(reader).items():
        np.testing.assert_array_equal(values, before[name], err_msg=name)


def test_free_dof_reordered_restart_preserves_original_state(
    tmp_path, monkeypatch, record_property
):
    writer = _build(tmp_path / "writer", steps=2)
    _run(writer, monkeypatch, end=2)
    archive = tmp_path / "writer/checkpoints/step_00000001"
    saved = fixture._state(writer)
    meta = json.loads((archive / "metadata.json").read_text())
    assert meta["layout_version"] == 2
    (top,) = [
        row for row in meta["identity"]["coupled_displacement_dirichlet"] if row["region"] == "z1"
    ]
    assert top["components"] == [2]
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    assert top["original_node_ids"] == identity_array_digest(
        [
            i
            for i, coord in enumerate(oracle.REFERENCE_NODES)
            if coord[2] == oracle.SIDE and i != oracle.FREE
        ]
    )

    reader = _build(
        tmp_path / "reader",
        reverse=True,
        restart=archive.parent,
    )
    assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
    reader.strategy.initialize()
    assert reader.strategy._checkpoint_load() == (1, pytest.approx(2 * oracle.DT), oracle.DT)
    for name, values in fixture._state(reader).items():
        np.testing.assert_array_equal(values, saved[name], err_msg=name)
    _run(reader, monkeypatch, start=2)
    record_property("writer_permutation", json.dumps(writer.domain_manager.perm2orig.tolist()))
    record_property("reader_permutation", json.dumps(reader.domain_manager.perm2orig.tolist()))

    baseline = _FIXTURES / "legacy_checkpoints/coupled_free"
    old_archive = tmp_path / "legacy/step_00000004"
    old_archive.mkdir(parents=True)
    shutil.copyfile(baseline / "metadata.json", old_archive / "metadata.json")
    shutil.copyfile(baseline / "fields.npz.data", old_archive / "fields.npz")
    assert (
        "coupled_displacement_dirichlet"
        not in json.loads((old_archive / "metadata.json").read_text())["identity"]
    )
    _reject_before_upload(
        reader,
        old_archive.parent,
        monkeypatch,
        match="Checkpoint layout mismatch for coupled_displacement_dirichlet",
    )


def test_free_dof_same_named_constraint_rebind_rejects_before_upload(
    tmp_path, monkeypatch, record_property
):
    writer = _build(tmp_path / "writer", steps=2)
    writer.run()
    archive = tmp_path / "writer/checkpoints"
    rebound = _build(
        tmp_path / "reader",
        free=oracle.FREE + 2,
        restart=archive,
    )
    with (archive / "step_00000001/metadata.json").open() as f:
        meta = json.load(f)
    from tifem.Sim_managers.strategies.checkpoint import wire_identity

    identity = wire_identity(rebound.strategy._checkpoint_mgr._layout.identity)
    assert identity["mesh_sha256"] == meta["identity"]["mesh_sha256"]
    assert identity["boundary_hash"] == meta["identity"]["boundary_hash"]
    assert (
        identity["coupled_displacement_dirichlet"]
        != meta["identity"]["coupled_displacement_dirichlet"]
    )
    _reject_before_upload(
        rebound,
        archive,
        monkeypatch,
        match="Checkpoint layout mismatch for coupled_displacement_dirichlet",
    )


def test_free_dof_authored_owner_initialization_still_refuses(tmp_path):
    path, _ = _configure(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["materials"][0]["Thermal"]["initial_temperature"] = 350.0
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(NotImplementedError, match="held displacement constraints covering all"):
        UnifiedSimManager(config_path=path)
