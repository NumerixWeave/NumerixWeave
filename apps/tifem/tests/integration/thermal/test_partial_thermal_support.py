"""Partial explicit Fourier support, insulation, accepted state and restart."""

from __future__ import annotations

import gc
import json

import numpy as np
import pytest
import yaml
from _helpers.thermal_steps import advance_thermal_step, observe_thermal_step
from _helpers.tiny_hex8_mesh import hex8_box
from taichi.lang import impl

from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.config.material_traits import resolve_material_traits
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")


@pytest.fixture
def fresh_taichi_cpu_runtime(taichi_initialized):
    """Keep each case's fields in one runtime and reset between cases."""
    ti = taichi_initialized
    if ti is None:
        pytest.skip("Taichi not available")
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    try:
        yield ti
    finally:
        gc.collect()
        ti.reset()
        ti.init(default_fp=ti.f64, arch=ti.cpu)


OWNERS = [7, 101, 103, 103, 7]
ACTIVE = [0, 1, 4]
INACTIVE = [2, 3]
ACTIVE_LEVELS = [0, 1, 2, 4, 5]
INITIAL = np.array([290.0, 310.0, 295.0, 307.0, 280.0, 315.0])
RETAINED = 307.0
DT = 0.05


def _mesh(tmp_path, *, partial=True):
    path = tmp_path / "column.inp"
    mesh = hex8_box((1, 1, 5), (1.0, 1.0, 5.0), {})
    xyz = mesh.XYZnp
    connectivity = mesh.get_connectivity_per_type()[0]
    owners = np.asarray(OWNERS)
    if not partial:
        connectivity = connectivity[ACTIVE]
        active_nodes = np.unique(connectivity)
        xyz = xyz[active_nodes]
        connectivity = np.searchsorted(active_nodes, connectivity)
        owners = owners[ACTIVE]
    lines = ["*NODE"]
    lines.extend(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(xyz, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(connectivity, 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    for owner in sorted(set(owners)):
        lines.extend(
            (
                f"*ELSET, ELSET={owner}",
                ", ".join(str(i) for i, v in enumerate(owners, 1) if v == owner),
            )
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def _config(
    path, mesh_path, *, permute, order, steps, checkpoint=False, restart=None, scheme="explicit"
):
    cards = {
        7: {
            "id": 7,
            "regions": [7],
            "type": "Elastic",
            "Elastic": {"E": 100.0, "nu": 0.25, "rho": 2.0},
            "Thermal": {"conductivity": 2.0, "specific_heat": 3.0},
        },
        101: {
            "id": 101,
            "regions": [101],
            "type": "Elastic",
            "Elastic": {"E": 100.0, "nu": 0.25, "rho": 5.0},
            "Thermal": {"conductivity": 11.0, "specific_heat": 7.0},
        },
        103: {
            "id": 103,
            "regions": [103],
            "type": "Elastic",
            "Elastic": {"E": 100.0, "nu": 0.25, "rho": 17.0},
            "Thermal": {"enabled": False},
        },
    }
    thermal_solver = {"type": scheme}
    if scheme == "implicit":
        thermal_solver.update(
            linear_solver="cg", preconditioner="diagonal", rtol=1e-12, maxiter=100
        )
    raw = {
        "name": "partial_insulated_column",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full", "dim": 3},
        "physics": {
            "mechanics": {"enabled": False},
            "thermal": {"enabled": True, "initial_temperature": RETAINED},
        },
        "materials": [cards[material] for material in order],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {
                "total": steps * DT,
                "n_steps": steps,
                "dt": DT,
                "cutback": {"enabled": False},
            },
            "thermal": thermal_solver,
        },
        "optimization": {
            "field_allocation": "global",
            "enable_permutation": permute,
            "enable_morton_sort": permute,
        },
        "output": {
            "directory": str(path.with_suffix("")),
            "fields": ["temperature"],
            "format": "npz",
        },
        "restart": {
            "checkpoint_frequency": int(checkpoint),
            "checkpoint_directory": str(path.parent / "checkpoints"),
            "restart_from": str(restart) if restart else None,
        },
    }
    path.write_text(yaml.safe_dump(raw))
    return raw


def _reference():
    stiffness = np.zeros((6, 6))
    capacity = np.zeros(6)
    for row, k, c in [(0, 2.0, 6.0), (1, 11.0, 35.0), (4, 2.0, 6.0)]:
        section = np.s_[row : row + 2]
        stiffness[section, section] += k * np.array([[1.0, -1.0], [-1.0, 1.0]])
        capacity[section] += c / 2
    return (
        stiffness[np.ix_(ACTIVE_LEVELS, ACTIVE_LEVELS)],
        capacity[ACTIVE_LEVELS],
        INITIAL[ACTIVE_LEVELS].copy(),
    )


def _start(manager):
    support = manager.fields.thermal_support
    coordinates = manager.position.to_numpy()
    levels = np.rint(coordinates[:, 2]).astype(int)
    nodes = np.flatnonzero(np.isin(levels, ACTIVE_LEVELS))
    np.testing.assert_array_equal(support.dofs.dof2node, nodes)
    np.testing.assert_array_equal(support.original_element_ids, ACTIVE)
    assert manager.Temperature.shape == manager.Residual_T.shape == (20,)
    assert manager.Nnodes == 24
    assert manager.K_thermal.shape == manager.M_thermal.shape == (3, 8, 8)
    thermal_op = manager.components.fe_operators["thermal"]
    assert thermal_op.ndof() == 20
    assert (
        thermal_op._work_fext.shape
        == thermal_op._work_Kext.shape
        == thermal_op._T_old.shape
        == (20,)
    )
    assert thermal_op.bc_context.get_constraints("temperature") is None
    assert manager.components.solvers.layouts["thermal"].dims == (20,)
    assert support.retained.initial_kelvin == RETAINED
    assert not support.retained.adiabatic_heating
    retained_bindings = [
        binding for binding in manager.domain_bindings if binding.material_id == 103
    ]
    retained_card = next(card for card in manager.config.materials if card.id == 103)
    assert (
        resolve_material_traits(retained_card, manager.config.physics).retained_temperature
        == support.retained
    )
    assert sum(len(binding.elements.original) for binding in retained_bindings) == 2
    np.testing.assert_array_equal(manager.T_GP.to_numpy()[INACTIVE], RETAINED)
    manager.Temperature.from_numpy(INITIAL[levels[nodes]])
    manager.Temperature0.copy_from(manager.Temperature)
    return levels, nodes


def _assert_temperature(manager, reference, levels, nodes, capacity):
    indices = np.searchsorted(ACTIVE_LEVELS, levels[nodes])
    actual = manager.Temperature.to_numpy()
    np.testing.assert_allclose(actual, reference[indices], rtol=1e-11, atol=1e-10)
    np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual)
    actual_capacity = manager.Lumped_Capacity.to_numpy()
    np.testing.assert_allclose(actual_capacity, capacity[indices] / 4, rtol=1e-12)
    # Check each disconnected thermal component's heat, including at the inactive interface.
    low = levels[nodes] <= 2
    initial = INITIAL[ACTIVE_LEVELS]
    np.testing.assert_allclose(
        actual_capacity[low] @ actual[low], capacity[:3] @ initial[:3], rtol=1e-12
    )
    np.testing.assert_allclose(
        actual_capacity[~low] @ actual[~low], capacity[3:] @ initial[3:], rtol=1e-12
    )
    full = np.full(manager.Nnodes, RETAINED)
    full[nodes] = actual
    np.testing.assert_array_equal(manager.strategy._get_output_fields()["temperature"], full)
    np.testing.assert_array_equal(manager.fields.to_original_numpy("Temperature"), full)
    np.testing.assert_array_equal(manager.fields.to_original_numpy("Temperature0"), full)
    full_capacity = np.zeros(manager.Nnodes)
    full_capacity[nodes] = actual_capacity
    np.testing.assert_array_equal(
        manager.fields.to_original_numpy("Lumped_Capacity"), full_capacity
    )
    full_matrix = manager.fields.to_original_numpy("M_thermal")
    assert full_matrix.shape == (5, 8, 8)
    np.testing.assert_array_equal(full_matrix[INACTIVE], 0.0)
    row_order = manager.fields.thermal_support.storage_to_checkpoint
    np.testing.assert_array_equal(full_matrix[ACTIVE], manager.M_thermal.to_numpy()[row_order])
    gp = manager.T_GP.to_numpy()
    np.testing.assert_array_equal(gp[INACTIVE], RETAINED)
    # Average of the eight physical quadrature temperatures is the midpoint value.
    for element, left, right in [(0, 0, 1), (1, 1, 2), (4, 3, 4)]:
        np.testing.assert_allclose(gp[element].mean(), (reference[left] + reference[right]) / 2)
    return actual


@pytest.mark.parametrize("permute,order", [(False, (7, 101, 103)), (True, (103, 101, 7))])
def test_partial_fourier_insulates_and_rejects_nonfinite_trial(
    tmp_path, record_property, permute, order
):
    mesh_path = _mesh(tmp_path)
    config_path = tmp_path / "case.yaml"
    _config(config_path, mesh_path, permute=permute, order=order, steps=6)
    manager = UnifiedSimManager(config_path=config_path)
    levels, nodes = _start(manager)
    strategy = manager.strategy
    strategy.initialize()
    trial = manager.fields.thermal_support.trial_increment
    assert trial.shape == (20,)
    assert trial is not manager.dTemperature
    trial_snode = trial.snode.ptr.id
    runtime = impl.get_runtime()
    snode_trees = runtime.prog.get_snode_tree_size()
    stiff, capacity, reference = _reference()
    history, reference_history, observations = [], [], []
    source = np.zeros(manager.Heat_Source.shape)
    source[INACTIVE] = 1e10
    manager.Heat_Source.from_numpy(source)

    for step in range(5):
        reference -= DT * (stiff @ reference) / capacity
        if step < 2:
            advance_thermal_step(strategy)
        else:
            with observe_thermal_step() as events:
                advance_thermal_step(strategy)
            observations.append(dict(events))
        history.append(_assert_temperature(manager, reference, levels, nodes, capacity))
        reference_history.append(reference.copy())

    accepted_time = strategy.time
    accepted = {
        name: getattr(manager, name).to_numpy()
        for name in ("Temperature", "Temperature0", "T_GP", "dTemperature")
    }
    assert np.linalg.norm(accepted["dTemperature"]) > 0.0
    failures = {}
    for label, invalid in [("nan", np.nan), ("inf", np.inf), ("-inf", -np.inf)]:
        source[1, 0] = invalid
        manager.Heat_Source.from_numpy(source)
        with (
            observe_thermal_step() as failed_events,
            pytest.raises(RuntimeError, match="Nonfinite compact thermal trial"),
        ):
            strategy._advance()
        failures[label] = dict(failed_events)
        assert strategy.time == accepted_time
        np.testing.assert_array_equal(manager.Residual_T.to_numpy(), 0.0)
        np.testing.assert_array_equal(trial.to_numpy(), 0.0)
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
        for name, data in accepted.items():
            np.testing.assert_array_equal(getattr(manager, name).to_numpy(), data)
    source[1, 0] = 0.0
    manager.Heat_Source.from_numpy(source)
    with observe_thermal_step() as retry_events:
        advance_thermal_step(strategy)
    reference -= DT * (stiff @ reference) / capacity
    history.append(_assert_temperature(manager, reference, levels, nodes, capacity))
    reference_history.append(reference.copy())

    assert manager.fields.thermal_support.trial_increment is trial
    assert trial.snode.ptr.id == trial_snode
    assert runtime.prog.get_snode_tree_size() == snode_trees
    for event in [*observations, *failures.values(), retry_events]:
        assert event["kernel_result:explicit_update"] == 1
        assert event["sync"] == 1
        for transfer in ("to_numpy", "from_numpy", "__getitem__", "__setitem__"):
            assert event.get(transfer, 0) == 0
    np.savez(
        tmp_path / "thermal_reference.npz",
        temperatures=history,
        reference=reference_history,
        capacity=capacity,
        levels=levels,
        node_ids=nodes,
    )
    record_property("step_observations", json.dumps(observations, sort_keys=True))
    record_property("failed_observations", json.dumps(failures, sort_keys=True))
    record_property("retry_observations", json.dumps(dict(retry_events), sort_keys=True))


def _verify_checkpoint(tmp_path, scheme):
    mesh_path = _mesh(tmp_path)
    first_path = tmp_path / "first.yaml"
    _config(
        first_path,
        mesh_path,
        permute=False,
        order=(7, 101, 103),
        steps=2,
        checkpoint=True,
        scheme=scheme,
    )
    first = UnifiedSimManager(config_path=first_path)
    levels, nodes = _start(first)
    first.run()
    assert first.strategy.step_count == 2
    assert first.strategy.time == pytest.approx(2 * DT)
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint = checkpoint_dir / "step_00000001"
    meta_path = checkpoint / "metadata.json"
    meta = json.loads(meta_path.read_text())
    (tmp_path / "verified_checkpoint_metadata.json").write_text(meta_path.read_text())
    assert meta["layout_version"] == 2
    assert meta["identity"]["storage"] == "compact-thermal"
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    assert meta["identity"]["thermal_support"] == {
        "original_node_ids": identity_array_digest(nodes),
        "original_element_ids": identity_array_digest(ACTIVE),
        "inactive_gp_temperature": {"policy": "retained_initial", "initial_kelvin": RETAINED},
    }
    assert {"Temperature", "Temperature0", "T_GP"} <= set(meta["field_schema"])
    written = np.load(tmp_path / "first" / "step_00000001" / "temperature.npy")
    assert written.shape == (24,)
    np.testing.assert_array_equal(written[levels == 3], RETAINED)

    resume_path = tmp_path / "resume.yaml"
    _config(
        resume_path,
        mesh_path,
        permute=True,
        order=(103, 101, 7),
        steps=4,
        restart=checkpoint_dir,
        scheme=scheme,
    )
    resumed = UnifiedSimManager(config_path=resume_path)
    assert not np.array_equal(first.domain_manager.perm2orig, resumed.domain_manager.perm2orig)
    resumed.run()
    stiff, capacity, reference = _reference()
    for _ in range(4):
        if scheme == "implicit":
            reference = np.linalg.solve(np.diag(capacity) + DT * stiff, capacity * reference)
        else:
            reference -= DT * (stiff @ reference) / capacity
    _assert_temperature(resumed, reference, levels, nodes, capacity)
    assert resumed.strategy.step_count == 4
    assert resumed.strategy.time == pytest.approx(4 * DT)

    # The manifest still matches the archive, so the production state-schema check must reject it.
    arrays_path = checkpoint / "fields.npz"
    with np.load(arrays_path) as data:
        arrays = {name: data[name] for name in data.files if name != "T_GP"}
    np.savez(arrays_path, **arrays)
    meta["field_names"] = sorted(arrays)
    meta["n_fields"] = len(arrays)
    meta_path.write_text(json.dumps(meta))
    resumed.strategy.initialize()
    before = {
        name: getattr(resumed, name).to_numpy()
        for name in ("Temperature", "Temperature0", "T_GP", "dTemperature", "Heat_Source")
    }
    with pytest.raises(ValueError, match=r"missing=\['T_GP'\]"):
        resumed.strategy._checkpoint_load()
    for name, expected in before.items():
        np.testing.assert_array_equal(getattr(resumed, name).to_numpy(), expected)


def test_partial_fourier_checkpoints_across_permutation_and_rejects_missing_state(
    tmp_path,
):
    _verify_checkpoint(tmp_path, "explicit")


def test_partial_backward_euler_checkpoints_across_permutation(tmp_path):
    _verify_checkpoint(tmp_path, "implicit")


@pytest.mark.parametrize(
    "variant", ["mcv", "zero_active", "coupling", "loaded", "cutback", "adaptive"]
)
def test_partial_fourier_refuses_unproven_routes(tmp_path, variant):
    """Reject unsupported methods and inactive boundary targets. See lesson L20261112-jt44."""
    mesh_path = _mesh(tmp_path)
    config_path = tmp_path / "case.yaml"
    raw = _config(config_path, mesh_path, permute=False, order=(7, 101, 103), steps=1)
    if variant == "mcv":
        raw["solver"]["thermal"]["type"] = "implicit_mcv"
        raw["allow_experimental"] = True  # implicit_mcv is experimental
        for card in raw["materials"][:2]:
            card["Thermal"]["tau_relaxation"] = 0.1
    elif variant == "zero_active":
        for card in raw["materials"]:
            card["Thermal"]["enabled"] = False
    elif variant == "coupling":
        raw["physics"]["thermal"]["coupling"] = "staggered"
    elif variant in {"cutback", "adaptive"}:
        raw["solver"]["time"][variant] = {"enabled": True}
    else:
        raw["boundary_conditions"]["dirichlet"] = [
            {"field": "temperature", "region": "all", "value": 310.0}
        ]
    config_path.write_text(yaml.safe_dump(raw))
    error, message = (
        (RuntimeError, "Prescribed temperature includes an inactive thermal node")
        if variant == "loaded"
        else (NotImplementedError, r"material ID (7|103).*Thermal.enabled=False")
    )
    with pytest.raises(error, match=message):
        UnifiedSimManager(config_path=config_path)


def test_partial_fourier_rejects_nonfinite_active_properties(tmp_path):
    mesh_path = _mesh(tmp_path)
    config_path = tmp_path / "case.yaml"
    raw = _config(config_path, mesh_path, permute=False, order=(7, 101, 103), steps=1)
    raw["materials"][0]["Thermal"]["conductivity"] = np.inf
    config_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="Active thermal material id=7 requires finite"):
        UnifiedSimManager(config_path=config_path)


@pytest.mark.parametrize("permute,order", [(False, (7, 101, 103)), (True, (103, 101, 7))])
def test_partial_backward_euler_preserves_state_on_failed_cg_and_nonfinite_source(
    tmp_path, record_property, monkeypatch, permute, order
):
    mesh_path = _mesh(tmp_path)
    config_path = tmp_path / "case.yaml"
    _config(config_path, mesh_path, permute=permute, order=order, steps=6, scheme="implicit")
    manager = UnifiedSimManager(config_path=config_path)
    levels, nodes = _start(manager)
    strategy = manager.strategy
    strategy.initialize()
    op = manager.components.fe_operators["thermal"]
    support = manager.fields.thermal_support
    trial = support.trial_increment
    assert trial.shape == (20,)
    assert trial is not manager.dTemperature
    trial_snode = trial.snode.ptr.id
    runtime = impl.get_runtime()
    stiffness, capacity, reference = _reference()
    effective = np.diag(capacity) + DT * stiffness
    source = np.zeros(manager.Heat_Source.shape)
    source[INACTIVE] = 1e10
    manager.Heat_Source.from_numpy(source)

    history = []
    reference_history = []
    for _ in range(2):
        advance_thermal_step(strategy)
        reference = np.linalg.solve(effective, capacity * reference)
        history.append(_assert_temperature(manager, reference, levels, nodes, capacity))
        reference_history.append(reference.copy())
    snode_trees = runtime.prog.get_snode_tree_size()

    observations = []
    for _ in range(3):
        with observe_thermal_step(callsites=True) as events:
            result = advance_thermal_step(strategy)
        observations.append(dict(events))
        assert (
            result.metadata["solver_diagnostics"]["thermal"]["analysis_type"] == "thermal_implicit"
        )
        reference = np.linalg.solve(effective, capacity * reference)
        history.append(_assert_temperature(manager, reference, levels, nodes, capacity))
        reference_history.append(reference.copy())
        assert manager.fields.thermal_support.trial_increment is trial
        assert trial.snode.ptr.id == trial_snode
        assert runtime.prog.get_snode_tree_size() == snode_trees

    accepted_time = strategy.time
    accepted = {
        name: getattr(manager, name).to_numpy()
        for name in ("Temperature", "Temperature0", "T_GP", "dTemperature")
    }
    assert np.linalg.norm(accepted["dTemperature"]) > 0.0
    failures = {}
    thermal = strategy._thermal_sub
    maxiter = thermal._maxiter
    thermal._maxiter = 1
    with (
        observe_thermal_step(callsites=True) as failed_events,
        pytest.raises(RuntimeError, match=r"CG failed.*info=1, iterations=1"),
    ):
        strategy._advance()
    failures["finite_cg_exhaustion"] = dict(failed_events)
    assert strategy.time == accepted_time
    assert not op.is_transient
    for name, expected in accepted.items():
        np.testing.assert_array_equal(getattr(manager, name).to_numpy(), expected)
    np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
    thermal._maxiter = maxiter

    for label, invalid in (("nan", np.nan), ("inf", np.inf), ("-inf", -np.inf)):
        source[1, 0] = invalid
        manager.Heat_Source.from_numpy(source)
        with (
            observe_thermal_step(callsites=True) as failed_events,
            pytest.raises(RuntimeError, match="Nonfinite compact thermal residual"),
        ):
            strategy._advance()
        failures[label] = dict(failed_events)
        assert strategy.time == accepted_time
        assert not op.is_transient
        for name, expected in accepted.items():
            np.testing.assert_array_equal(getattr(manager, name).to_numpy(), expected)
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
        np.testing.assert_array_equal(trial.to_numpy(), 0.0)
        np.testing.assert_array_equal(manager.Residual_T.to_numpy(), 0.0)
        assert manager.fields.thermal_support.trial_increment is trial
        assert trial.snode.ptr.id == trial_snode
        assert runtime.prog.get_snode_tree_size() == snode_trees

    source[1, 0] = 0.0
    manager.Heat_Source.from_numpy(source)
    solver = manager.components.solvers.thermal
    solve = solver.solve

    corruptions = []
    for label, invalid in (("nan", np.nan), ("inf", np.inf), ("-inf", -np.inf)):

        def corrupt_increment(rhs, trial_field, *args, invalid=invalid, **kwargs):
            result = solve(rhs, trial_field, *args, **kwargs)
            assert result[0] == 0
            trial_field[0] = invalid
            return result

        # Exercise the checked-increment boundary after an otherwise converged solve.
        with (
            monkeypatch.context() as patch,
            pytest.raises(RuntimeError, match="Nonfinite compact thermal trial"),
        ):
            patch.setattr(solver, "solve", corrupt_increment)
            strategy._advance()
        corruptions.append(label)
        assert strategy.time == accepted_time
        assert not op.is_transient
        for name, expected in accepted.items():
            np.testing.assert_array_equal(getattr(manager, name).to_numpy(), expected)
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
        np.testing.assert_array_equal(trial.to_numpy(), 0.0)
        assert runtime.prog.get_snode_tree_size() == snode_trees

    with observe_thermal_step(callsites=True) as retry_events:
        advance_thermal_step(strategy)
    reference = np.linalg.solve(effective, capacity * reference)
    history.append(_assert_temperature(manager, reference, levels, nodes, capacity))
    reference_history.append(reference.copy())
    assert runtime.prog.get_snode_tree_size() == snode_trees
    np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
    for counts in [*observations, retry_events]:
        assert counts["to_numpy"] == 1
        assert counts.get("from_numpy", 0) == 0
        assert counts["kernel_result:checked_increment_norm"] == 1
    for counts in failures.values():
        assert counts["to_numpy"] == 1
        assert counts.get("from_numpy", 0) == 0
        assert counts.get("kernel_result:checked_increment_norm", 0) == 0

    record_property("step_observations", json.dumps(observations, sort_keys=True))
    record_property("failed_observations", json.dumps(failures, sort_keys=True))
    record_property("retry_observations", json.dumps(dict(retry_events), sort_keys=True))
    record_property("corrupted_candidate_rejections", json.dumps(corruptions))
    record_property("trial_workspace_bytes", trial.shape[0] * np.dtype(np.float64).itemsize)
    record_property("warmed_snode_trees", snode_trees)
    record_property("trial_snode", trial_snode)
    np.savez(
        tmp_path / "thermal_reference.npz",
        temperatures=history,
        reference=reference_history,
        levels=levels,
        node_ids=nodes,
        capacity=capacity,
    )


def test_fully_active_backward_euler_warmed_communication_on_matched_support(
    tmp_path, record_property
):
    mesh_path = _mesh(tmp_path, partial=False)
    config_path = tmp_path / "case.yaml"
    _config(config_path, mesh_path, permute=False, order=(7, 101), steps=5, scheme="implicit")
    manager = UnifiedSimManager(config_path=config_path)
    assert manager.fields.thermal_support is None
    assert manager.Nnodes == 20
    levels = np.rint(manager.position.to_numpy()[:, 2]).astype(int)
    manager.Temperature.from_numpy(INITIAL[levels])
    manager.Temperature0.copy_from(manager.Temperature)
    strategy = manager.strategy
    strategy.initialize()
    stiffness, capacity, reference = _reference()
    effective = np.diag(capacity) + DT * stiffness
    observations = []
    for step in range(5):
        if step < 2:
            advance_thermal_step(strategy)
        else:
            with observe_thermal_step(callsites=True) as events:
                advance_thermal_step(strategy)
            observations.append(dict(events))
        reference = np.linalg.solve(effective, capacity * reference)
        np.testing.assert_allclose(
            manager.Temperature.to_numpy(),
            reference[np.searchsorted(ACTIVE_LEVELS, levels)],
            rtol=1e-11,
            atol=1e-10,
        )
    for counts in observations:
        assert counts.get("to_numpy", 0) == counts.get("from_numpy", 0) == 0
        assert counts["kernel_result:checked_increment_norm"] == 1
        assert (
            sum(
                value
                for key, value in counts.items()
                if key.startswith("site:__getitem__:") and key.endswith(":norm2_checked")
            )
            == 1
        )
    record_property("step_observations", json.dumps(observations, sort_keys=True))


@pytest.mark.parametrize(
    "solver,preconditioner",
    [("gmres", "diagonal"), ("bicgstab", "diagonal"), ("cg", "none"), ("bicgstab", "none")],
)
def test_partial_backward_euler_solver_options_match_reference(tmp_path, solver, preconditioner):
    mesh_path = _mesh(tmp_path)
    config_path = tmp_path / "case.yaml"
    raw = _config(
        config_path, mesh_path, permute=False, order=(7, 101, 103), steps=3, scheme="implicit"
    )
    raw["solver"]["thermal"].update(linear_solver=solver, preconditioner=preconditioner)
    config_path.write_text(yaml.safe_dump(raw))
    manager = UnifiedSimManager(config_path=config_path)
    levels, nodes = _start(manager)
    strategy = manager.strategy
    strategy.initialize()
    stiffness, capacity, reference = _reference()
    effective = np.diag(capacity) + DT * stiffness
    # The same column with the owners 7 and 101 exchanged; the run must not match it.
    swapped = reference.copy()
    swapped_k, swapped_c = _reference_with_cards({0: (11.0, 35.0), 1: (2.0, 6.0), 4: (11.0, 35.0)})
    swapped_effective = np.diag(swapped_c) + DT * swapped_k
    indices = np.searchsorted(ACTIVE_LEVELS, levels[nodes])
    for _ in range(3):
        advance_thermal_step(strategy)
        reference = np.linalg.solve(effective, capacity * reference)
        swapped = np.linalg.solve(swapped_effective, swapped_c * swapped)
        actual = manager.Temperature.to_numpy()
        np.testing.assert_allclose(actual, reference[indices], rtol=1e-10, atol=1e-9)
        assert np.max(np.abs(actual - swapped[indices])) > 1e-3


def _reference_with_cards(cards):
    """Stiffness and capacity of the column with active element rows mapped to (k, rho * c)."""
    stiffness = np.zeros((6, 6))
    capacity = np.zeros(6)
    for row in (0, 1, 4):
        k, c = cards[row]
        section = np.s_[row : row + 2]
        stiffness[section, section] += k * np.array([[1.0, -1.0], [-1.0, 1.0]])
        capacity[section] += c / 2
    return stiffness[np.ix_(ACTIVE_LEVELS, ACTIVE_LEVELS)], capacity[ACTIVE_LEVELS]


def _regional_config(path, mesh_path, *, partial, permute, steps, scheme, restart=None):
    order = (7, 101, 103) if partial else (7, 101)
    if permute:
        order = order[::-1]
    raw = _config(
        path,
        mesh_path,
        permute=permute,
        order=order,
        steps=steps,
        checkpoint=partial and restart is None,
        restart=restart,
        scheme=scheme,
    )
    temperatures = {7: 290.0, 101: 330.0, 103: 460.0, 109: 520.0}
    if partial:
        cards = raw["materials"]
        card = next(card for card in cards if card["id"] == 103)
        inactive = {**card, "id": 109, "regions": [109], "Thermal": card["Thermal"].copy()}
        cards.insert(0 if permute else len(cards), inactive)
        raw["output"]["fields"].append("temperature_gp")
    for card in raw["materials"]:
        card["Thermal"]["initial_temperature"] = temperatures[card["id"]]
    path.write_text(yaml.safe_dump(raw))
    return raw


@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
@pytest.mark.parametrize("partial", [False, True])
def test_material_temperature_projection_and_owner_retention(tmp_path, scheme, partial):
    from tifem.Sim_managers.config.schema import SimConfig

    mesh_path = _mesh(tmp_path, partial=partial)
    if partial:
        original = mesh_path.read_text()
        assert original.count("*ELSET, ELSET=103\n3, 4\n") == 1
        mesh_path.write_text(
            original.replace(
                "*ELSET, ELSET=103\n3, 4\n", "*ELSET, ELSET=103\n3\n*ELSET, ELSET=109\n4\n"
            )
        )
    path = tmp_path / "regional.yaml"
    _regional_config(path, mesh_path, partial=partial, permute=False, steps=2, scheme=scheme)
    manager = UnifiedSimManager(config_path=path)
    normalized = manager.config.model_dump(mode="json")
    assert SimConfig.model_validate(normalized).model_dump(mode="json") == normalized

    support = manager.fields.thermal_support
    assert (support is not None) == partial
    levels = np.rint(manager.position.to_numpy()[:, 2]).astype(int)
    active = np.isin(levels, ACTIVE_LEVELS)
    node_levels = levels[active]
    lookup = np.searchsorted(ACTIVE_LEVELS, node_levels)
    stiffness, capacity, _ = _reference()
    interface = (6 * 290.0 + 35 * 330.0) / (6 + 35)
    initial = np.array([290.0, interface, 330.0, 290.0, 290.0])
    authored_energy = 2 * 6 * 290.0 + 35 * 330.0
    np.testing.assert_allclose(manager.Temperature.to_numpy(), initial[lookup], atol=1e-12)
    np.testing.assert_array_equal(manager.Temperature0.to_numpy(), manager.Temperature.to_numpy())
    np.testing.assert_allclose(manager.Lumped_Capacity.to_numpy(), capacity[lookup] / 4, atol=1e-12)
    assert manager.Temperature.to_numpy() @ manager.Lumped_Capacity.to_numpy() == pytest.approx(
        authored_energy, rel=1e-13
    )
    gp = manager.T_GP.to_numpy()
    indices = ACTIVE if partial else [0, 1, 2]
    np.testing.assert_allclose(
        gp[indices].mean(axis=1), [(290 + interface) / 2, (interface + 330) / 2, 290.0], atol=1e-12
    )
    if partial:
        np.testing.assert_array_equal(gp[2], 460.0)
        np.testing.assert_array_equal(gp[3], 520.0)
        np.testing.assert_array_equal(
            manager.fields.to_original_numpy("Temperature")[~active], RETAINED
        )

    manager.run()
    assert manager.strategy.step_count == 2
    assert manager.strategy.time == pytest.approx(2 * DT)
    expected = initial.copy()
    for _ in range(2):
        if scheme == "implicit":
            expected = np.linalg.solve(np.diag(capacity) + DT * stiffness, capacity * expected)
        else:
            expected -= DT * (stiffness @ expected) / capacity
    np.testing.assert_allclose(manager.Temperature.to_numpy(), expected[lookup], atol=1e-10)
    assert capacity @ expected == pytest.approx(authored_energy, rel=1e-13)

    if not partial:
        return
    output = tmp_path / "regional" / "step_00000001"
    np.testing.assert_array_equal(np.load(output / "temperature_active.npy"), active)
    np.testing.assert_array_equal(np.load(output / "temperature.npy")[~active], RETAINED)
    written_gp = np.load(output / "temperature_gp.npy")
    np.testing.assert_array_equal(written_gp[2], 460.0)
    np.testing.assert_array_equal(written_gp[3], 520.0)
    checkpoint = tmp_path / "checkpoints"
    meta = json.loads((checkpoint / "step_00000001" / "metadata.json").read_text())
    assert meta["identity"]["thermal_support"]["inactive_gp_temperature"] == {
        "policy": "retained_owner_initial",
        "initial_kelvin": RETAINED,
        "owner_initial_kelvin": [[103, 460.0], [109, 520.0]],
    }
    resumed_path = tmp_path / "regional_resumed.yaml"
    _regional_config(
        resumed_path,
        mesh_path,
        partial=True,
        permute=True,
        steps=3,
        scheme=scheme,
        restart=checkpoint,
    )
    resumed = UnifiedSimManager(config_path=resumed_path)
    assert not np.array_equal(manager.domain_manager.perm2orig, resumed.domain_manager.perm2orig)
    resumed.run()
    assert resumed.strategy.step_count == 3
    assert resumed.strategy.time == pytest.approx(3 * DT)
    if scheme == "implicit":
        expected = np.linalg.solve(np.diag(capacity) + DT * stiffness, capacity * expected)
    else:
        expected -= DT * (stiffness @ expected) / capacity
    np.testing.assert_allclose(resumed.Temperature.to_numpy(), expected[lookup], atol=1e-10)
    gp = resumed.T_GP.to_numpy()
    np.testing.assert_array_equal(gp[2], 460.0)
    np.testing.assert_array_equal(gp[3], 520.0)


@pytest.mark.parametrize("route", ["mcv", "f32", "thermal_disabled"])
def test_material_temperature_refuses_unproven_routes(tmp_path, route):
    mesh_path = _mesh(tmp_path, partial=False)
    path = tmp_path / "regional.yaml"
    raw = _regional_config(
        path, mesh_path, partial=False, permute=False, steps=1, scheme="implicit"
    )
    if route == "mcv":
        raw["solver"]["thermal"]["type"] = "implicit_mcv"
        raw["allow_experimental"] = True  # implicit_mcv is experimental
        for card in raw["materials"]:
            card["Thermal"]["tau_relaxation"] = 0.1
    elif route == "f32":
        raw["optimization"]["ti_type"] = "f32"
    else:
        raw["physics"]["thermal"]["enabled"] = False
        raw["physics"]["mechanics"]["enabled"] = True
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(NotImplementedError, match=r"Thermal\.initial_temperature requires"):
        UnifiedSimManager(config_path=path)


def _heat_flux_mesh(tmp_path, *, partial):
    path = _mesh(tmp_path, partial=partial)
    lines = path.read_text().splitlines()
    node_rows = [
        line.split(", ")
        for line in lines[
            1 : next(i for i, line in enumerate(lines) if line.startswith("*ELEMENT"))
        ]
    ]
    nodes = [(int(row[0]), float(row[2]), float(row[3])) for row in node_rows]
    inlet = [idx for idx, _, z in nodes if z == 0]
    outlet = [idx for idx, _, z in nodes if z == 5]
    interface = [idx for idx, _, z in nodes if z == 2]
    inactive = [idx for idx, y, z in nodes if y == 0 and z in {2, 3}]
    sets = {"inlet": inlet, "outlet": outlet, "point": inlet[:1]}
    if partial:
        sets.update(
            interface=interface,
            inactive=inactive,
            mixed=inlet + interface,
            mixed_owners=inlet + inactive,
            inactive_stray=inlet + [idx for idx, _, z in nodes if z == 3][:1],
            active_stray=inlet + outlet[:1],
        )
    for label, ids in sets.items():
        lines.extend([f"*NSET, NSET={label}", ", ".join(map(str, ids))])
    path.write_text("\n".join(lines) + "\n")
    return path


def _exterior_flux_loads():
    return [
        {"type": "heat_flux", "region": "inlet", "value": 20.0},
        {"type": "heat_flux", "region": "outlet", "value": -6.0},
    ]


def _heat_flux_config(
    path, mesh_path, *, partial, permute, steps, scheme, restart=None, checkpoint=False
):
    order = (7, 101, 103) if partial else (7, 101)
    if permute:
        order = order[::-1]
    raw = _config(
        path,
        mesh_path,
        permute=permute,
        order=order,
        steps=steps,
        scheme=scheme,
        restart=restart,
        checkpoint=checkpoint,
    )
    raw["boundary_conditions"]["loads"] = _exterior_flux_loads()
    path.write_text(yaml.safe_dump(raw))
    return raw


def _loaded_thermal_reference(scheme, steps, initial=None):
    stiffness, capacity, _ = _reference()
    source = np.array([20.0, 0.0, 0.0, 0.0, -6.0])
    reference = [np.full(len(capacity), RETAINED) if initial is None else initial]
    for _ in range(steps):
        current = reference[-1]
        if scheme == "implicit":
            result = np.linalg.solve(
                np.diag(capacity) + DT * stiffness, capacity * current + DT * source
            )
        else:
            result = current + DT * (source - stiffness @ current) / capacity
        reference.append(result)
    return capacity, source, reference


def _assert_loaded_temperature_state(
    manager, lookup, reference, step, gp_fraction, retained=RETAINED
):
    actual = manager.Temperature.to_numpy()
    np.testing.assert_allclose(actual, reference[step][lookup], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual)
    expected_increment = (
        np.zeros_like(actual)
        if step == 0
        else reference[step][lookup] - reference[step - 1][lookup]
    )
    np.testing.assert_allclose(
        manager.dTemperature.to_numpy(), expected_increment, atol=1e-10, rtol=0
    )
    partial = manager.fields.thermal_support is not None
    gp = manager.T_GP.to_numpy()
    for element, (left, right) in zip(
        ACTIVE if partial else [0, 1, 2], [(0, 1), (1, 2), (3, 4)], strict=True
    ):
        expected = (1.0 - gp_fraction) * reference[step][left] + gp_fraction * reference[step][
            right
        ]
        np.testing.assert_allclose(gp[element], expected, atol=1e-10, rtol=0)
    if partial:
        expected_retained = np.broadcast_to(np.asarray(retained).reshape(-1, 1), gp[INACTIVE].shape)
        np.testing.assert_array_equal(gp[INACTIVE], expected_retained)
    return actual


@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
@pytest.mark.parametrize("partial", [False, True])
def test_exterior_heat_flux_trajectory_and_energy(
    tmp_path, record_property, monkeypatch, scheme, partial
):
    mesh_path = _heat_flux_mesh(tmp_path, partial=partial)
    path = tmp_path / "heat_flux.yaml"
    _heat_flux_config(path, mesh_path, partial=partial, permute=partial, steps=6, scheme=scheme)
    manager = UnifiedSimManager(config_path=path)
    levels = np.rint(manager.position.to_numpy()[:, 2]).astype(int)
    support = manager.fields.thermal_support
    assert (support is not None) == partial
    if partial:
        levels = levels[support.dofs.dof2node]
    lookup = np.searchsorted(ACTIVE_LEVELS, levels)
    capacity, source, reference = _loaded_thermal_reference(scheme, 6)
    gp_fraction = (1.0 + manager.element.GPs.to_numpy()[:, 2]) / 2.0
    op = manager.components.fe_operators["thermal"]
    assert set(manager.components.fe_operators) == {"thermal"}
    assert not manager.components.time_bcs
    (load,) = op.bc_context.loads
    ids, values = load.idx.to_numpy(), load.vals.to_numpy()
    np.testing.assert_array_equal(ids, np.flatnonzero(np.isin(levels, [0, 5])))
    np.testing.assert_allclose(values, source[lookup[ids]] / 4.0, rtol=0, atol=1e-13)
    manager.strategy.initialize()
    observations = []
    for step in range(1, 6):
        if step <= 2:
            advance_thermal_step(manager.strategy)
        else:
            with observe_thermal_step(callsites=True) as events:
                advance_thermal_step(manager.strategy)
            observations.append(dict(events))
        actual = _assert_loaded_temperature_state(manager, lookup, reference, step, gp_fraction)
        for component in (levels <= 2, levels >= 4):
            selected = lookup[component]
            assert capacity[selected] @ (actual[component] - RETAINED) / 4 == pytest.approx(
                step * DT * source[selected].sum() / 4, abs=1e-10
            )

    if partial:
        accepted_time = manager.strategy.time
        accepted = {
            name: getattr(manager, name).to_numpy()
            for name in ("Temperature", "Temperature0", "dTemperature", "T_GP")
        }
        heat = np.zeros(manager.Heat_Source.shape)
        heat[1, 0] = np.nan
        manager.Heat_Source.from_numpy(heat)
        with (
            observe_thermal_step(callsites=True) as failed,
            pytest.raises(RuntimeError, match="Nonfinite compact thermal"),
        ):
            manager.strategy._advance()
        assert manager.strategy.time == accepted_time
        for name, expected in accepted.items():
            np.testing.assert_array_equal(getattr(manager, name).to_numpy(), expected)
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), heat)
        manager.Heat_Source.fill(0.0)
        record_property("failed_observations", json.dumps(dict(failed), sort_keys=True))
    else:
        failures = _full_support_trial_failures(manager, op, monkeypatch, scheme)
        record_property("failed_observations", json.dumps(failures, sort_keys=True))
    with observe_thermal_step(callsites=True) as final_events:
        advance_thermal_step(manager.strategy)
    _assert_loaded_temperature_state(manager, lookup, reference, 6, gp_fraction)
    observations.append(dict(final_events))
    for event in observations:
        assert not any(
            key.startswith("site:") and ("bc_factory.py" in key or "bc_loads/" in key)
            for key in event
        )
        if scheme == "explicit":
            assert event["kernel_result:explicit_update"] == 1
            assert event["sync"] == 1
            assert all(
                event.get(key, 0) == 0
                for key in ("to_numpy", "from_numpy", "__getitem__", "__setitem__")
            )
        else:
            assert event["kernel_result:checked_increment_norm"] == 1
            assert event.get("to_numpy", 0) == int(partial)
            assert event.get("from_numpy", 0) == event.get("__setitem__", 0) == 0
            checked_norm_reads = sum(
                count
                for key, count in event.items()
                if key.startswith("site:__getitem__:") and key.endswith(":norm2_checked")
            )
            assert checked_norm_reads == int(not partial)
    record_property("step_observations", json.dumps(observations, sort_keys=True))
    np.savez(
        tmp_path / "thermal_reference.npz",
        capacity=capacity,
        source=source,
        reference=reference,
        active_levels=levels,
        last_temperature=manager.Temperature.to_numpy(),
    )


def _full_support_trial_failures(manager, op, monkeypatch, scheme, *, advance=None):
    advance = manager.strategy._advance if advance is None else advance
    integrator = op.integrator
    trial = integrator.trial_increment
    assert trial.shape == (manager.Nnodes,)
    assert trial is not manager.dTemperature
    (source_status,) = integrator.residual_failure_flags
    storage = manager._execution_storage
    scratch = storage.thermal_trial_scratch(manager.Nnodes, manager.default_fp)
    assert scratch.increment is trial and scratch.source_status is source_status
    assert scratch.payload_bytes == 8 * manager.Nnodes + 4
    with pytest.raises(ValueError, match="nodal layout or dtype"):
        storage.thermal_trial_scratch(manager.Nnodes + 1, manager.default_fp)
    identities = (trial.snode.ptr.id, source_status.snode.ptr.id)
    runtime = impl.get_runtime()
    snode_trees = runtime.prog.get_snode_tree_size()
    accepted_time = manager.strategy.time
    accepted = {
        name: getattr(manager, name).to_numpy()
        for name in ("Temperature", "Temperature0", "dTemperature", "T_GP")
    }
    assert np.linalg.norm(accepted["dTemperature"]) > 0.0
    assert np.linalg.norm(accepted["T_GP"] - RETAINED) > 0.0
    valid_source = manager.Heat_Source.to_numpy()
    source = valid_source.copy()
    failures = {}

    def assert_rejected(label, message, *, trace=True):
        if trace:
            with (
                observe_thermal_step(callsites=True) as events,
                pytest.raises(RuntimeError, match=message),
            ):
                advance()
            failures[label] = dict(events)
        else:
            with pytest.raises(RuntimeError, match=message):
                advance()
            failures[label] = "rejected"
        assert manager.strategy.time == accepted_time
        assert not op.is_transient
        for name, value in accepted.items():
            np.testing.assert_array_equal(getattr(manager, name).to_numpy(), value)
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
        np.testing.assert_array_equal(manager.Residual_T.to_numpy(), 0.0)
        np.testing.assert_array_equal(trial.to_numpy(), 0.0)
        assert integrator.trial_increment is trial
        assert integrator.residual_failure_flags[0] is source_status
        assert storage.thermal_trial_scratch(manager.Nnodes, manager.default_fp) is scratch
        assert identities == (trial.snode.ptr.id, source_status.snode.ptr.id)
        assert runtime.prog.get_snode_tree_size() == snode_trees

    for label, invalid in (("nan", np.nan), ("inf", np.inf), ("-inf", -np.inf)):
        source[1, 0] = invalid
        manager.Heat_Source.from_numpy(source)
        target = "trial" if scheme == "explicit" else "residual"
        assert_rejected(f"source_{label}", f"Nonfinite full-support thermal {target}")
    source[:] = valid_source
    manager.Heat_Source.from_numpy(source)
    if scheme == "explicit":
        for counts in failures.values():
            assert counts["kernel_result:explicit_update"] == counts["sync"] == 1
            assert all(
                counts.get(k, 0) == 0
                for k in ("to_numpy", "from_numpy", "__getitem__", "__setitem__")
            )
        return failures

    thermal = manager.strategy._thermal_sub
    with monkeypatch.context() as patch:
        patch.setattr(thermal, "_maxiter", 1)
        assert_rejected(
            "finite_cg_exhaustion",
            r"Full-support thermal backward-Euler CG failed.*info=1, iterations=1",
        )

    solver = manager.components.solvers.thermal
    solve = solver.solve
    assemble = op.assemble_residual
    for label, invalid in (("nan", np.nan), ("inf", np.inf), ("-inf", -np.inf)):

        def corrupt_rhs(*args, invalid=invalid, **kwargs):
            assemble(*args, **kwargs)
            manager.Residual_T[0] = invalid

        def corrupt_increment(rhs, increment, *args, invalid=invalid, **kwargs):
            result = solve(rhs, increment, *args, **kwargs)
            assert result[0] == 0
            increment[0] = invalid
            return result

        with monkeypatch.context() as patch:
            patch.setattr(op, "assemble_residual", corrupt_rhs)
            assert_rejected(f"rhs_{label}", "Nonfinite full-support thermal residual", trace=False)
        with monkeypatch.context() as patch:
            patch.setattr(solver, "solve", corrupt_increment)
            assert_rejected(
                f"increment_{label}", "Nonfinite full-support thermal trial", trace=False
            )

    def raise_after_solve(rhs, increment, *args, **kwargs):
        result = solve(rhs, increment, *args, **kwargs)
        assert result[0] == 0
        raise RuntimeError("failure after the solver wrote the trial")

    with monkeypatch.context() as patch:
        patch.setattr(solver, "solve", raise_after_solve)
        assert_rejected("exception_after_solve", "failure after the solver wrote the trial")
    for counts in failures.values():
        if isinstance(counts, dict):
            assert all(counts.get(k, 0) == 0 for k in ("to_numpy", "from_numpy", "__setitem__"))
            assert (
                sum(
                    value
                    for key, value in counts.items()
                    if key.startswith("site:__getitem__:") and key.endswith(":norm2_checked")
                )
                == 1
            )
    return failures


@pytest.mark.parametrize(
    ("region", "message"),
    [
        ("point", "complete exterior"),
        ("interface", "non-exterior"),
        ("mixed", "non-exterior"),
        ("inactive", "inactive thermal domain"),
        ("mixed_owners", "inactive thermal domain"),
        ("inactive_stray", "inactive thermal node"),
        ("active_stray", "outside complete exterior HEX8 faces"),
    ],
)
def test_heat_flux_rejects_unsupported_face_targets(tmp_path, region, message):
    mesh_path = _heat_flux_mesh(tmp_path, partial=True)
    path = tmp_path / "heat_flux.yaml"
    raw = _heat_flux_config(path, mesh_path, partial=True, permute=True, steps=1, scheme="explicit")
    raw["boundary_conditions"]["loads"] = [{"type": "heat_flux", "region": region, "value": 1.0}]
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(RuntimeError, match=message):
        UnifiedSimManager(config_path=path)


@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
@pytest.mark.parametrize("partial", [False, True])
def test_exterior_heat_flux_restarts_across_permutation(tmp_path, monkeypatch, scheme, partial):
    mesh_path = _heat_flux_mesh(tmp_path, partial=partial)
    first_path = tmp_path / "loaded_first.yaml"
    _heat_flux_config(
        first_path,
        mesh_path,
        partial=partial,
        permute=False,
        steps=2,
        scheme=scheme,
        checkpoint=True,
    )
    first = UnifiedSimManager(config_path=first_path)
    first.run()
    assert first.strategy.step_count == 2
    assert first.strategy.time == pytest.approx(2 * DT)
    mask = tmp_path / "loaded_first" / "step_00000001" / "temperature_active.npy"
    assert mask.is_file() == partial
    checkpoint = tmp_path / "checkpoints" / "step_00000001"
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    assert metadata["identity"]["storage"] == ("compact-thermal" if partial else "global-original")
    assert {"Temperature", "Temperature0", "dTemperature", "T_GP"} <= set(metadata["field_names"])

    resumed_path = tmp_path / "loaded_resume.yaml"
    _heat_flux_config(
        resumed_path,
        mesh_path,
        partial=partial,
        permute=True,
        steps=4,
        scheme=scheme,
        restart=tmp_path / "checkpoints",
    )
    resumed = UnifiedSimManager(config_path=resumed_path)
    assert not np.array_equal(first.domain_manager.perm2orig, resumed.domain_manager.perm2orig)
    resumed.run()
    assert resumed.strategy.step_count == 4
    assert resumed.strategy.time == pytest.approx(4 * DT)
    levels = np.rint(resumed.position.to_numpy()[:, 2]).astype(int)
    support = resumed.fields.thermal_support
    if support is not None:
        levels = levels[support.dofs.dof2node]
        np.testing.assert_array_equal(resumed.T_GP.to_numpy()[INACTIVE], RETAINED)
    lookup = np.searchsorted(ACTIVE_LEVELS, levels)
    _, _, reference = _loaded_thermal_reference(scheme, 4)
    gp_fraction = (1.0 + resumed.element.GPs.to_numpy()[:, 2]) / 2.0
    _assert_loaded_temperature_state(resumed, lookup, reference, 4, gp_fraction)

    missing = tmp_path / "missing_state" / checkpoint.name
    missing.mkdir(parents=True)
    with np.load(checkpoint / "fields.npz", allow_pickle=False) as arrays:
        reduced = {name: arrays[name] for name in arrays.files if name != "T_GP"}
    np.savez(missing / "fields.npz", **reduced)
    metadata["field_names"] = sorted(reduced)
    metadata["n_fields"] = len(reduced)
    (missing / "metadata.json").write_text(json.dumps(metadata))
    accepted = {
        name: getattr(resumed, name).to_numpy()
        for name in ("Temperature", "Temperature0", "dTemperature", "T_GP", "Heat_Source")
    }
    monkeypatch.setattr(resumed.config.restart, "restart_from", missing.parent)
    with (
        observe_thermal_step() as events,
        pytest.raises(ValueError, match=r"missing=\['T_GP'\]"),
    ):
        resumed.strategy._checkpoint_load()
    assert events.get("from_numpy", 0) == 0
    for name, expected in accepted.items():
        np.testing.assert_array_equal(getattr(resumed, name).to_numpy(), expected)


@pytest.mark.parametrize("variant", ["mcv", "prescribed", "mechanical_load", "regional_prescribed"])
def test_heat_flux_refuses_other_boundary_and_coupling_routes(tmp_path, variant):
    mesh_path = _heat_flux_mesh(tmp_path, partial=False)
    path = tmp_path / "heat_flux.yaml"
    raw = _heat_flux_config(
        path, mesh_path, partial=False, permute=False, steps=1, scheme="explicit"
    )
    message = "heat_flux requires"
    if variant == "mcv":
        raw["solver"]["thermal"]["type"] = "implicit_mcv"
        raw["allow_experimental"] = True  # implicit_mcv is experimental
        for card in raw["materials"]:
            card["Thermal"]["tau_relaxation"] = 0.1
    elif variant == "prescribed":
        raw["boundary_conditions"]["dirichlet"] = [
            {"field": "temperature", "region": "inlet", "value": 310.0}
        ]
    elif variant == "mechanical_load":
        raw["boundary_conditions"]["loads"].append(
            {"type": "traction", "region": "inlet", "value": [1.0, 0.0, 0.0]}
        )
    else:
        raw["materials"][0]["Thermal"]["initial_temperature"] = 350.0
        raw["boundary_conditions"]["dirichlet"] = [
            {"field": "temperature", "region": "inlet", "value": 310.0}
        ]
        message = "Thermal.initial_temperature requires"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(NotImplementedError, match=message):
        UnifiedSimManager(config_path=path)


def test_heat_flux_requires_finite_full_active_properties(tmp_path):
    mesh_path = _heat_flux_mesh(tmp_path, partial=False)
    path = tmp_path / "heat_flux.yaml"
    raw = _heat_flux_config(
        path, mesh_path, partial=False, permute=False, steps=1, scheme="explicit"
    )
    raw["materials"][0]["Thermal"]["conductivity"] = np.inf
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ConfigError, match="Active thermal material id=7 requires finite"):
        UnifiedSimManager(config_path=path)


def _regional_flux_config(path, mesh, *, partial, permute, steps, scheme, restart=None):
    raw = _regional_config(
        path, mesh, partial=partial, permute=permute, steps=steps, scheme=scheme, restart=restart
    )
    raw["boundary_conditions"]["loads"] = _exterior_flux_loads()
    raw["restart"]["checkpoint_frequency"] = int(restart is None)
    path.write_text(yaml.safe_dump(raw))
    return raw


@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
@pytest.mark.parametrize("partial", [False, True])
def test_owner_temperature_and_exterior_flux_conserve_heat_through_restart(
    tmp_path, record_property, monkeypatch, scheme, partial
):
    mesh = _heat_flux_mesh(tmp_path, partial=partial)
    if partial:
        source = mesh.read_text()
        original = "*ELSET, ELSET=103\n3, 4\n"
        assert source.count(original) == 1
        mesh.write_text(source.replace(original, "*ELSET, ELSET=103\n3\n*ELSET, ELSET=109\n4\n"))
    path = tmp_path / "regional_flux.yaml"
    _regional_flux_config(path, mesh, partial=partial, permute=False, steps=5, scheme=scheme)
    first = UnifiedSimManager(config_path=path)
    all_levels = np.rint(first.position.to_numpy()[:, 2]).astype(int)
    support = first.fields.thermal_support
    assert (support is not None) == partial
    levels = all_levels if support is None else all_levels[support.dofs.dof2node]
    lookup = np.searchsorted(ACTIVE_LEVELS, levels)
    interface = (6 * 290.0 + 35 * 330.0) / (6 + 35)
    initial = np.array([290.0, interface, 330.0, 290.0, 290.0])
    retained = (460.0, 520.0)
    capacity, source, reference = _loaded_thermal_reference(scheme, 6, initial)
    gp_fraction = (1.0 + first.element.GPs.to_numpy()[:, 2]) / 2.0
    np.testing.assert_allclose(
        first.Lumped_Capacity.to_numpy(), capacity[lookup] / 4, atol=1e-12, rtol=0
    )
    history = []

    def check_state(manager, step):
        state = _assert_loaded_temperature_state(
            manager, lookup, reference, step, gp_fraction, retained
        )
        for component in (levels <= 2, levels >= 4):
            c = capacity[lookup[component]] / 4
            energy = float(c @ state[component])
            initial_heat = float(c @ initial[lookup[component]])
            rate = float(source[lookup[component]].sum() / 4)
            assert energy == pytest.approx(initial_heat + step * DT * rate, abs=1e-9, rel=0)
        assert capacity[lookup] @ state / 4 == pytest.approx(
            15030.0 + step * DT * 14.0, abs=1e-9, rel=0
        )
        history.append(state)

    check_state(first, 0)
    advance = first.strategy._advance
    observations = []
    rejected = {}

    def measured_step():
        step = first.strategy.step_count
        if step == 5:
            names = ("Temperature", "Temperature0", "dTemperature", "T_GP")
            accepted = {name: getattr(first, name).to_numpy() for name in names}
            before = first.strategy.time
            heat = np.zeros(first.Heat_Source.shape)
            heat[1, 0] = np.nan
            first.Heat_Source.from_numpy(heat)
            with (
                observe_thermal_step(callsites=True) as events,
                pytest.raises(RuntimeError, match=r"Nonfinite .*thermal"),
            ):
                advance()
            rejected.update(events)
            assert first.strategy.time == before
            for name, value in accepted.items():
                np.testing.assert_array_equal(getattr(first, name).to_numpy(), value)
            np.testing.assert_array_equal(first.Heat_Source.to_numpy(), heat)
            first.Heat_Source.fill(0.0)
        if step <= 2:
            result = advance()
        else:
            with observe_thermal_step(callsites=True) as events:
                result = advance()
            observations.append(dict(events))
        check_state(first, step)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(first.strategy, "_advance", measured_step)
        first.run()
    assert first.strategy.step_count == 5
    assert first.strategy.time == pytest.approx(5 * DT)
    assert len(observations) == 3
    assert rejected
    for counts in observations:
        assert counts.get("from_numpy", 0) == counts.get("__setitem__", 0) == 0
        if scheme == "explicit":
            assert counts["kernel_result:explicit_update"] == counts["sync"] == 1
            assert counts.get("to_numpy", 0) == counts.get("__getitem__", 0) == 0
        else:
            assert counts.get("to_numpy", 0) == int(partial)
            assert counts["kernel_result:checked_increment_norm"] == 1
            checked_rhs = sum(
                count
                for key, count in counts.items()
                if key.startswith("site:__getitem__:") and key.endswith(":norm2_checked")
            )
            assert checked_rhs == int(not partial)

    checkpoint = tmp_path / "checkpoints"
    metadata = json.loads((checkpoint / "step_00000004" / "metadata.json").read_text())
    assert {"Temperature", "Temperature0", "dTemperature", "T_GP"} <= set(metadata["field_names"])
    resumed_path = tmp_path / "regional_flux_resume.yaml"
    _regional_flux_config(
        resumed_path,
        mesh,
        partial=partial,
        permute=True,
        steps=6,
        scheme=scheme,
        restart=checkpoint,
    )
    resumed = UnifiedSimManager(config_path=resumed_path)
    assert not np.array_equal(first.domain_manager.perm2orig, resumed.domain_manager.perm2orig)
    if partial:
        _assert_thermal_element_rows(first, ACTIVE)
        _assert_thermal_element_rows(resumed, [0, 4, 1])
    resumed.run()
    assert resumed.strategy.step_count == 6
    assert resumed.strategy.time == pytest.approx(6 * DT)
    check_state(resumed, 6)
    if partial:
        output = tmp_path / "regional_flux_resume" / "step_00000005"
        active = np.isin(all_levels, ACTIVE_LEVELS)
        np.testing.assert_array_equal(np.load(output / "temperature_active.npy"), active)
        np.testing.assert_array_equal(np.load(output / "temperature.npy")[~active], RETAINED)
        np.testing.assert_array_equal(
            np.load(output / "temperature_gp.npy")[INACTIVE],
            np.broadcast_to(np.array(retained)[:, None], (2, 8)),
        )
    record_property("step_observations", json.dumps(observations, sort_keys=True))
    record_property("failed_observations", json.dumps(rejected, sort_keys=True))
    np.savez(
        tmp_path / "thermal_reference.npz",
        temperature=history,
        reference=reference,
        capacity=capacity,
        source=source,
        levels=levels,
    )


def _assert_thermal_element_rows(manager, storage_order):
    support = manager.fields.thermal_support
    domains = manager.domain_manager
    native = support.storage_original_element_ids
    np.testing.assert_array_equal(support.original_element_ids, ACTIVE)
    np.testing.assert_array_equal(native, storage_order)
    np.testing.assert_array_equal(support.elements.to_numpy(), native)
    np.testing.assert_array_equal(support.original_to_storage[native], np.arange(len(ACTIVE)))
    np.testing.assert_array_equal(support.original_to_storage[INACTIVE], -1)
    np.testing.assert_array_equal(
        support.permuted_to_storage, support.original_to_storage[domains.perm2orig]
    )
    np.testing.assert_array_equal(native[support.storage_to_checkpoint], ACTIVE)
    np.testing.assert_array_equal(np.asarray(ACTIVE)[support.checkpoint_to_storage], native)
    np.testing.assert_array_equal(
        support.connectivity.to_numpy(), support.dofs.node2dof[manager.ICON.to_numpy()[native]]
    )
    for array in (
        native,
        support.original_to_storage,
        support.permuted_to_storage,
        support.storage_to_checkpoint,
        support.checkpoint_to_storage,
    ):
        assert not array.flags.writeable
    return support


@pytest.mark.parametrize(("scheme", "writer_permuted"), [("explicit", True), ("implicit", False)])
def test_permuted_thermal_element_rows_preserve_checkpoint_wire(
    tmp_path, record_property, scheme, writer_permuted
):
    from tifem.Sim_managers.allocation.field_registry import COMPACT_THERMAL_ELEMENT_FIELDS

    mesh = _heat_flux_mesh(tmp_path, partial=True)
    path = tmp_path / "permuted_thermal_writer.yaml"
    _heat_flux_config(
        path, mesh, partial=True, permute=writer_permuted, steps=2, scheme=scheme, checkpoint=True
    )
    writer = UnifiedSimManager(config_path=path)
    nonidentity = [0, 4, 1]
    native_order = nonidentity if writer_permuted else ACTIVE
    support = _assert_thermal_element_rows(writer, native_order)
    prec = (np.asarray(ACTIVE, dtype=float)[:, None] + 1.0) * np.ones((1, 8)) + np.arange(8) / 8
    writer.Thermal_PreC.from_numpy(support.checkpoint_rows(prec, from_original=True))
    writer.run()
    assert writer.strategy.step_count == 2
    assert writer.strategy.time == pytest.approx(2 * DT)
    expected_stiffness = np.array([2.0, 11.0, 2.0]) * 8.0 / 3.0
    expected_capacity = np.array([6.0, 35.0, 6.0])
    np.testing.assert_allclose(
        np.trace(writer.fields.to_original_numpy("K_thermal")[ACTIVE], axis1=1, axis2=2),
        expected_stiffness,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        writer.fields.to_original_numpy("M_thermal")[ACTIVE].sum(axis=(1, 2)),
        expected_capacity,
        rtol=1e-12,
    )
    expected_fields = {"K_thermal", "M_thermal", "Thermal_PreC"}
    assert expected_fields == COMPACT_THERMAL_ELEMENT_FIELDS
    for name in COMPACT_THERMAL_ELEMENT_FIELDS:
        np.testing.assert_array_equal(writer.fields.to_original_numpy(name)[INACTIVE], 0.0)
    np.testing.assert_array_equal(writer.fields.to_original_numpy("Thermal_PreC")[ACTIVE], prec)
    checkpoint = tmp_path / "checkpoints" / "step_00000001"
    meta = json.loads((checkpoint / "metadata.json").read_text())
    from tifem.Sim_managers.strategies.checkpoint import identity_array_digest

    support = meta["identity"]["thermal_support"]
    assert support["original_element_ids"] == identity_array_digest(ACTIVE)
    with np.load(checkpoint / "fields.npz", allow_pickle=False) as archive:
        arrays = {
            name: archive[name]
            for name in (*sorted(COMPACT_THERMAL_ELEMENT_FIELDS), "Heat_Source", "T_GP")
        }
    for name in COMPACT_THERMAL_ELEMENT_FIELDS:
        np.testing.assert_array_equal(arrays[name], writer.fields.to_original_numpy(name)[ACTIVE])
    for name in ("Heat_Source", "T_GP"):
        np.testing.assert_array_equal(arrays[name], getattr(writer, name).to_numpy())

    resume = tmp_path / "permuted_thermal_reader.yaml"
    _heat_flux_config(
        resume,
        mesh,
        partial=True,
        permute=not writer_permuted,
        steps=4,
        scheme=scheme,
        restart=checkpoint.parent,
    )
    reader = UnifiedSimManager(config_path=resume)
    new_support = _assert_thermal_element_rows(reader, ACTIVE if writer_permuted else nonidentity)
    reader.strategy.initialize()
    reader.strategy._checkpoint_load()
    for name in COMPACT_THERMAL_ELEMENT_FIELDS:
        np.testing.assert_array_equal(
            getattr(reader, name).to_numpy(),
            new_support.checkpoint_rows(arrays[name], from_original=True),
        )
    for name in ("Heat_Source", "T_GP"):
        np.testing.assert_array_equal(getattr(reader, name).to_numpy(), arrays[name])
    reader.run()
    levels = np.rint(reader.position.to_numpy()[:, 2]).astype(int)[new_support.dofs.dof2node]
    lookup = np.searchsorted(ACTIVE_LEVELS, levels)
    _, _, reference = _loaded_thermal_reference(scheme, 4)
    gp_fraction = (1.0 + reader.element.GPs.to_numpy()[:, 2]) / 2.0
    _assert_loaded_temperature_state(reader, lookup, reference, 4, gp_fraction)
    np.testing.assert_array_equal(reader.fields.to_original_numpy("Thermal_PreC")[ACTIVE], prec)
    assert reader.strategy.step_count == 4
    assert reader.strategy.time == pytest.approx(4 * DT)
    record_property("writer_native_rows", json.dumps(native_order))
    record_property(
        "reader_native_rows", json.dumps(new_support.storage_original_element_ids.tolist())
    )


def test_thermal_checkpoint_row_maps_round_trip_a_three_cycle(tmp_path):
    mesh = _heat_flux_mesh(tmp_path, partial=True)
    lines = mesh.read_text().splitlines()
    start = lines.index("*ELEMENT, TYPE=C3D8") + 1
    first_id, first_nodes = lines[start].split(", ", 1)
    last_id, last_nodes = lines[start + 4].split(", ", 1)
    assert (first_id, last_id) == ("1", "5")
    lines[start], lines[start + 4] = f"1, {last_nodes}", f"5, {first_nodes}"
    mesh.write_text("\n".join(lines) + "\n")
    path = tmp_path / "three_cycle.yaml"
    _heat_flux_config(path, mesh, partial=True, permute=True, steps=1, scheme="explicit")
    manager = UnifiedSimManager(config_path=path)
    support = _assert_thermal_element_rows(manager, [4, 0, 1])
    np.testing.assert_array_equal(support.storage_to_checkpoint, [1, 2, 0])
    np.testing.assert_array_equal(support.checkpoint_to_storage, [2, 0, 1])
    native = np.array([440.0, 70.0, 110.0])
    canonical = support.checkpoint_rows(native, from_original=False)
    np.testing.assert_array_equal(canonical, [70.0, 110.0, 440.0])
    np.testing.assert_array_equal(support.checkpoint_rows(canonical, from_original=True), native)


@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
@pytest.mark.parametrize("regional", [False, True])
def test_standalone_full_fourier_rejects_failed_trials_and_restarts(
    tmp_path, record_property, monkeypatch, scheme, regional
):
    mesh = _mesh(tmp_path, partial=False)
    path = tmp_path / "insulated.yaml"
    _insulated_full_config(path, mesh, scheme, regional, steps=5)
    manager = UnifiedSimManager(config_path=path)
    op = manager.components.fe_operators["thermal"]
    assert getattr(op, "thermal_flux_integration", None) is None
    assert op.integrator.has_checked_trial
    assert manager.fields.thermal_support is None
    source = _insulated_test_source(manager, regional)
    capacity, reference = _insulated_test_reference(scheme, regional, steps=6)
    levels = np.rint(manager.position.to_numpy()[:, 2]).astype(int)
    lookup = np.searchsorted(ACTIVE_LEVELS, levels)
    gp_fraction = (1.0 + manager.element.GPs.to_numpy()[:, 2]) / 2.0
    observations = []
    failures = {}
    history = []
    advance = manager.strategy._advance

    def capture_step():
        accepted = len(history)
        if accepted == 4:
            failures.update(
                _full_support_trial_failures(manager, op, monkeypatch, scheme, advance=advance)
            )
        if accepted < 2:
            result = advance()
        else:
            with observe_thermal_step(callsites=True) as events:
                result = advance()
            observations.append(dict(events))
        assert result.converged
        history.append(
            _assert_loaded_temperature_state(manager, lookup, reference, accepted + 1, gp_fraction)
        )
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(manager.strategy, "_advance", capture_step)
        manager.run()
    assert len(history) == manager.strategy.step_count == 5
    assert manager.strategy.time == pytest.approx(5 * DT)
    assert len(failures) == (3 if scheme == "explicit" else 11)
    for counts in observations:
        assert counts.get("from_numpy", 0) == counts.get("to_numpy", 0) == 0
        assert counts.get("__setitem__", 0) == 0
        if scheme == "explicit":
            assert counts["kernel_result:explicit_update"] == counts["sync"] == 1
            assert counts.get("__getitem__", 0) == 0
        else:
            assert counts["kernel_result:checked_increment_norm"] == 1
            assert (
                sum(
                    value
                    for key, value in counts.items()
                    if key.startswith("site:__getitem__:") and key.endswith(":norm2_checked")
                )
                == 1
            )

    metadata = json.loads((tmp_path / "checkpoints/step_00000004/metadata.json").read_text())
    assert metadata["layout_version"] == 2
    assert "thermal_flux_integration" not in metadata["identity"]
    assert {"Temperature", "Temperature0", "dTemperature", "T_GP", "Heat_Source"} <= set(
        metadata["field_names"]
    )
    resume = tmp_path / "insulated_resume.yaml"
    _insulated_full_config(
        resume, mesh, scheme, regional, steps=6, restart=tmp_path / "checkpoints"
    )
    resumed = UnifiedSimManager(config_path=resume)
    resumed.strategy.initialize()
    assert resumed.strategy._checkpoint_load() == (4, pytest.approx(5 * DT), DT)
    _assert_loaded_temperature_state(resumed, lookup, reference, 5, gp_fraction)
    np.testing.assert_array_equal(resumed.Heat_Source.to_numpy(), source)
    resumed.run()
    history.append(_assert_loaded_temperature_state(resumed, lookup, reference, 6, gp_fraction))
    assert resumed.strategy.step_count == 6
    assert resumed.strategy.time == pytest.approx(6 * DT)
    record_property("step_observations", json.dumps(observations, sort_keys=True))
    record_property("failed_observations", json.dumps(failures, sort_keys=True))
    np.savez(
        tmp_path / "thermal_reference.npz",
        temperature=history,
        capacity=capacity,
        reference=reference,
        levels=levels,
    )


def _insulated_full_config(path, mesh, scheme, regional, *, steps, restart=None):
    if regional:
        raw = _regional_config(
            path,
            mesh,
            partial=False,
            permute=restart is not None,
            steps=steps,
            scheme=scheme,
            restart=restart,
        )
    else:
        order = (7, 101) if restart is None else (101, 7)
        raw = _config(
            path,
            mesh,
            permute=restart is not None,
            order=order,
            steps=steps,
            scheme=scheme,
            restart=restart,
        )
    raw["restart"]["checkpoint_frequency"] = int(restart is None)
    raw["output"]["fields"].append("temperature_gp")
    path.write_text(yaml.safe_dump(raw))


def _insulated_test_source(manager, regional):
    source = np.zeros(manager.Heat_Source.shape)
    if not regional:
        source[0] = 5.0
        source[2] = -1.0
        manager.Heat_Source.from_numpy(source)
    return source


def _insulated_test_reference(scheme, regional, *, steps):
    stiffness, capacity, _ = _reference()
    if regional:
        initial = np.array([290.0, (6 * 290.0 + 35 * 330.0) / (6 + 35), 330.0, 290.0, 290.0])
        load = np.zeros_like(initial)
    else:
        initial = np.full(5, RETAINED)
        load = np.array([2.5, 2.5, 0.0, -0.5, -0.5])
    reference = [initial]
    for _ in range(steps):
        current = reference[-1]
        if scheme == "implicit":
            result = np.linalg.solve(
                np.diag(capacity) + DT * stiffness, capacity * current + DT * load
            )
        else:
            result = current + DT * (load - stiffness @ current) / capacity
        reference.append(result)
    expected_heat = capacity @ initial + np.arange(steps + 1) * DT * load.sum()
    np.testing.assert_allclose(np.asarray(reference) @ capacity, expected_heat, atol=1e-9, rtol=0)
    return capacity, reference


@pytest.mark.parametrize(("scheme", "loaded"), [("explicit", False), ("implicit", True)])
def test_standalone_full_fourier_writes_requested_original_gauss_temperature(
    tmp_path, monkeypatch, scheme, loaded
):
    mesh = _heat_flux_mesh(tmp_path, partial=False) if loaded else _mesh(tmp_path, partial=False)
    path = tmp_path / "output.yaml"
    if loaded:
        raw = _regional_flux_config(path, mesh, partial=False, permute=True, steps=2, scheme=scheme)
        raw["output"]["fields"].append("temperature_gp")
        path.write_text(yaml.safe_dump(raw))
        initial = _insulated_test_reference(scheme, True, steps=0)[1][0]
        _, _, reference = _loaded_thermal_reference(scheme, 2, initial)
    else:
        _insulated_full_config(path, mesh, scheme, True, steps=2)
        _, reference = _insulated_test_reference(scheme, True, steps=2)
    manager = UnifiedSimManager(config_path=path)
    assert manager.fields.thermal_support is None
    levels = np.rint(manager.position.to_numpy()[:, 2]).astype(int)
    lookup = np.searchsorted(ACTIVE_LEVELS, levels)
    gp_fraction = (1.0 + manager.element.GPs.to_numpy()[:, 2]) / 2.0
    manager.run()
    _assert_loaded_temperature_state(manager, lookup, reference, 2, gp_fraction)

    output = tmp_path / "output" / "step_00000001"
    expected_gp = manager.T_GP.to_numpy()
    written = np.load(output / "temperature_gp.npy")
    assert written.shape == (3, 8)
    np.testing.assert_array_equal(written, expected_gp)
    assert not (output / "temperature_active.npy").exists()

    strategy = manager.strategy
    read_original = manager.fields.to_original_numpy
    fields_read = []
    gp_field = manager.T_GP
    field_type = type(gp_field)
    to_numpy = field_type.to_numpy
    gp_downloads = []

    def record_download(field, *args, **kwargs):
        if field is gp_field:
            gp_downloads.append(field)
        return to_numpy(field, *args, **kwargs)

    def record_read(name):
        fields_read.append(name)
        return read_original(name)

    with monkeypatch.context() as patch:
        patch.setattr(manager.fields, "to_original_numpy", record_read)
        patch.setattr(field_type, "to_numpy", record_download)
        requested = strategy._collect_output_fields()
        # The nodal Temperature goes through the same mesh-order reader, an identity on the
        # full mesh; each field is read once.
        assert fields_read == ["Temperature", "T_GP"]
        assert len(gp_downloads) == 1
        np.testing.assert_array_equal(requested["temperature_gp"], expected_gp)
        fields_read.clear()
        gp_downloads.clear()
        patch.setattr(strategy.output_manager, "_output_fields", {"temperature"})
        unrequested = strategy._collect_output_fields()
        assert "temperature_gp" not in unrequested
        assert fields_read == ["Temperature"]
        assert not gp_downloads


@pytest.mark.parametrize("permute,order", [(False, (7, 101, 103)), (True, (103, 101, 7))])
def test_partial_support_writes_nodal_temperature_by_original_node(
    tmp_path, monkeypatch, permute, order
):
    """Each active node's temperature lands on that node, read from the device once."""
    mesh_path = _mesh(tmp_path)
    config_path = tmp_path / "case.yaml"
    _config(config_path, mesh_path, permute=permute, order=order, steps=1)
    manager = UnifiedSimManager(config_path=config_path)
    _levels, nodes = _start(manager)
    manager.strategy.initialize()
    coordinates = manager.position.to_numpy()
    # Distinct per node, so any order other than the support's node map shows.
    by_node = 300.0 + coordinates @ np.array([1.0, 10.0, 100.0])
    dof2node = manager.fields.thermal_support.dofs.dof2node
    manager.Temperature.from_numpy(by_node[dof2node])

    nodal = manager.Temperature
    field_type = type(nodal)
    to_numpy = field_type.to_numpy
    downloads = []

    def record_download(field, *args, **kwargs):
        if field is nodal:
            downloads.append(field)
        return to_numpy(field, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(field_type, "to_numpy", record_download)
        written = manager.strategy._collect_output_fields()["temperature"]
    assert len(downloads) == 1
    expected = np.full(manager.Nnodes, RETAINED)
    expected[nodes] = by_node[nodes]
    assert written.shape == (24,)
    np.testing.assert_array_equal(written, expected)


@pytest.mark.parametrize(("scheme", "partial"), [("explicit", False), ("implicit", True)])
def test_checked_fourier_default_raw_writer_appends_same_root_restart(
    tmp_path, record_property, scheme, partial
):
    from tiprpo.post.fast_dump import FastDumpManager

    root = tmp_path / "same_root"
    checkpoint = root / "checkpoints"
    mesh = _heat_flux_mesh(tmp_path, partial=True) if partial else _mesh(tmp_path, partial=False)
    owners = [7, 101, 7]
    if partial:
        mesh.write_text(
            mesh.read_text().replace(
                "*ELSET, ELSET=103\n3, 4\n", "*ELSET, ELSET=103\n3\n*ELSET, ELSET=109\n4\n"
            )
        )
        owners = [7, 101, 103, 109, 7]
    path = tmp_path / "raw_writer.yaml"
    resume = tmp_path / "raw_resume.yaml"

    def configure(path, *, steps, restart=False):
        if partial:
            raw = _regional_flux_config(
                path,
                mesh,
                partial=True,
                permute=restart,
                steps=steps,
                scheme=scheme,
                restart=checkpoint if restart else None,
            )
        else:
            _insulated_full_config(
                path,
                mesh,
                scheme,
                True,
                steps=steps,
                restart=checkpoint if restart else None,
            )
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        del raw["output"]["format"]
        raw["output"]["directory"] = str(root)
        raw["restart"]["checkpoint_directory"] = str(checkpoint)
        raw["restart"]["checkpoint_frequency"] = 1
        path.write_text(yaml.safe_dump(raw))

    def all_bytes():
        return {
            path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()
        }

    _, reference = _insulated_test_reference(scheme, True, steps=4)
    if partial:
        _, _, reference = _loaded_thermal_reference(scheme, 4, reference[0])
    configure(path, steps=2)
    writer = UnifiedSimManager(config_path=path)
    assert writer.config.output.format == "vtu"
    writer.run()
    assert writer.strategy.step_count == 2
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["version"] == 1 and manifest["format"] == "raw-f32-le"
    assert manifest["steps"] == [0, 1]
    assert manifest["Ne"] == len(owners)
    assert manifest["nGP"] == manifest["nverts"] == 8
    assert not list(root.glob("step_*/metadata.npz"))
    assert (checkpoint / "step_00000001" / "fields.npz").is_file()
    sentinel = root / "notes.txt"
    sentinel.write_text("preserve unrelated output\n")
    before = all_bytes()

    configure(resume, steps=4, restart=True)
    reader = UnifiedSimManager(config_path=resume)
    reader.run()
    assert reader.strategy.step_count == 4
    assert reader.strategy.time == pytest.approx(4 * DT)
    after = all_bytes()
    assert all(after[name] == data for name, data in before.items() if name.name != "manifest.json")
    assert json.loads((root / "manifest.json").read_text()) == {**manifest, "steps": [0, 1, 2, 3]}
    assert not list(root.glob("step_*/metadata.npz"))

    support = reader.fields.thermal_support
    assert (support is not None) == partial
    all_levels = np.rint(reader.position.to_numpy()[:, 2]).astype(int)
    levels = all_levels if support is None else all_levels[support.dofs.dof2node]
    lookup = np.searchsorted(ACTIVE_LEVELS, levels)
    fraction = (1.0 + reader.element.GPs.to_numpy()[:, 2]) / 2.0
    retained = [460.0, 520.0] if partial else RETAINED
    _assert_loaded_temperature_state(reader, lookup, reference, 4, fraction, retained)

    step = root / "step_000003"
    meta = json.loads((step / "meta.json").read_text())
    assert meta["fields"]["temperature_gp"] == {
        "shape": [len(owners), 8],
        "dtype": "float32",
        "location": "point",
    }
    gp = FastDumpManager.load_field(step, "temperature_gp", meta)
    temperature = FastDumpManager.load_field(step, "temperature", meta)
    np.testing.assert_array_equal(gp, reader.T_GP.to_numpy().astype(np.float32))
    np.testing.assert_array_equal(
        temperature, reader.fields.to_original_numpy("Temperature").astype(np.float32)
    )
    conn = np.fromfile(root / "conn.bin", dtype=np.int32).reshape(len(owners), 8)
    np.testing.assert_array_equal(conn, reader.ICON.to_numpy())
    if partial:
        assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
        mask = FastDumpManager.load_field(step, "temperature_active", meta)
        np.testing.assert_array_equal(mask, support.dofs.node2dof >= 0)
        np.testing.assert_array_equal(temperature[mask == 0], RETAINED)
        np.testing.assert_array_equal(
            gp[INACTIVE], np.broadcast_to(np.array(retained)[:, None], (2, 8))
        )
    else:
        assert "temperature_active" not in meta["fields"]
    record_property("raw_output_format", manifest["format"])
    record_property("raw_output_preserved_files", len(before) - 1)


def test_checked_fourier_refuses_occupied_numpy_output_before_raw_write(tmp_path):
    mesh = _mesh(tmp_path, partial=False)
    path = tmp_path / "mixed_writer.yaml"
    _insulated_full_config(path, mesh, "explicit", True, steps=1)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    del raw["output"]["format"]
    path.write_text(yaml.safe_dump(raw))
    root = tmp_path / "mixed_writer"
    old_step = root / "step_00000000"
    old_step.mkdir(parents=True)
    np.save(old_step / "temperature_gp.npy", np.full((3, 8), 307.0))
    sentinel = root / "notes.txt"
    sentinel.write_text("preserve existing files\n")
    before = {
        item.relative_to(root): item.read_bytes() for item in root.rglob("*") if item.is_file()
    }

    manager = UnifiedSimManager(config_path=path)
    with pytest.raises(ValueError, match=r"Existing NumPy output.*output.format='npz'"):
        manager.run()
    after = {
        item.relative_to(root): item.read_bytes() for item in root.rglob("*") if item.is_file()
    }
    assert after == before
    assert not (root / "manifest.json").exists()
