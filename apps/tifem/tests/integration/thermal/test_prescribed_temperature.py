"""Fixed positive temperatures on full and compact forward-Euler Fourier support."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.thermal_steps import (
    advance_thermal_step,
    observe_thermal_step,
)
from taichi.lang import impl

from tifem.Sim_managers.strategies.checkpoint import CheckpointManager
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_spec = importlib.util.spec_from_file_location(
    "_partial_thermal_fixture", Path(__file__).with_name("test_partial_thermal_support.py")
)
assert _spec is not None and _spec.loader is not None
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
LEGACY = (
    Path(__file__).resolve().parents[2]
    / "fixtures/material_domain_thermal/legacy_checkpoints/prescribed_temperature"
)


def _add_node_set(mesh, level, name):
    nodes = []
    for line in mesh.read_text().splitlines()[1:]:
        if line.startswith("*"):
            break
        node, _, _, z = line.split(",")
        if float(z) == level:
            nodes.append(int(node))
    assert len(nodes) == 4
    with mesh.open("a") as stream:
        stream.write(f"*NSET, NSET={name}\n" + ", ".join(map(str, nodes)) + "\n")
    return nodes


def _configure(
    root, partial, *, permute=False, reverse=False, steps=5, checkpoint=False, restart=None, level=0
):
    root.mkdir(parents=True, exist_ok=True)
    mesh = fixture._mesh(root, partial=partial)
    expected = {level: 350.0}
    if partial:
        expected.update({4: 330.0, 5: 280.0})
    dirichlet = []
    for z, value in expected.items():
        name = "heated_end" if z == level else f"held_end_{z}"
        _add_node_set(mesh, z, name)
        dirichlet.append({"field": "temperature", "region": name, "value": value})
    path = root / "prescribed.yaml"
    order = [7, 101, 103] if partial else [7, 101]
    raw = fixture._config(
        path,
        mesh,
        permute=permute,
        order=order[::-1] if reverse else order,
        steps=steps,
        checkpoint=checkpoint,
        restart=restart,
    )
    raw["boundary_conditions"]["dirichlet"] = dirichlet
    path.write_text(yaml.safe_dump(raw))
    return path, mesh, expected


def _reference(manager, prescribed):
    all_levels = np.rint(manager.position.to_numpy()[:, 2]).astype(int)
    support = manager.fields.thermal_support
    if support is None:
        nodes = np.arange(len(all_levels))
        active_elements = np.arange(manager.NELM)
    else:
        nodes = support.dofs.dof2node
        active_elements = support.original_element_ids
        assert support.dofs.ndof == 20
        assert support.dofs.node2dof[nodes[-1]] != nodes[-1]
    columns = np.searchsorted(fixture.ACTIVE_LEVELS, all_levels[nodes])
    expected = np.full(len(fixture.ACTIVE_LEVELS), fixture.RETAINED)
    fixed = []
    for level, value in prescribed.items():
        index = np.searchsorted(fixture.ACTIVE_LEVELS, level)
        expected[index] = value
        fixed.append(index)
    matrix, capacity, _ = fixture._reference()
    xi = manager.element.GPs.to_numpy()[:, 2]
    element_base = all_levels[manager.ICON.to_numpy()].min(axis=1)
    lower = np.searchsorted(fixture.ACTIVE_LEVELS, element_base[active_elements])
    assert np.array_equal(np.asarray(fixture.ACTIVE_LEVELS)[lower], element_base[active_elements])
    return expected, np.array(fixed), columns, matrix, capacity, xi, active_elements, lower


def _assert_temperature(manager, reference, value):
    _, _, columns, _, _, xi, active_elements, lower = reference
    actual = manager.Temperature.to_numpy()
    np.testing.assert_allclose(actual, value[columns], rtol=0.0, atol=2e-12)
    np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual)
    gp = np.full(manager.T_GP.shape, fixture.RETAINED)
    gp[active_elements] = value[lower, None] * (1 - xi) / 2 + value[lower + 1, None] * (1 + xi) / 2
    np.testing.assert_allclose(manager.T_GP.to_numpy(), gp, rtol=0.0, atol=2e-12)
    return actual


def _state(manager):
    return {
        name: getattr(manager, name).to_numpy()
        for name in ("Temperature", "Temperature0", "dTemperature", "T_GP")
    }


def _checked_reference_step(column, fixed, matrix, capacity):
    force = matrix @ column
    dt = fixture.DT
    supplied = dt * force[fixed]
    increment = -dt * force / capacity
    increment[fixed] = 0.0
    return column + increment, supplied


@pytest.mark.parametrize("partial", [False, True])
def test_held_temperature_checks_state_and_boundary_heat(tmp_path, record_property, partial):
    path, _, prescribed = _configure(tmp_path, partial, permute=True, reverse=True, steps=6)
    manager = UnifiedSimManager(config_path=path)
    op = manager.components.fe_operators["thermal"]
    assert op.integrator.has_checked_trial
    assert manager.components.time_bcs == []
    if partial:
        support = manager.fields.thermal_support
        assert op.integrator.trial_increment is support.trial_increment
        assert op.integrator.residual_failure_flags == (support.source_status,)
        assert support.source_status.shape == ()
        assert support.source_status.dtype == ti.i32
    fixed_field = op.bc_context.get_constraints("temperature")
    assert fixed_field.mask.shape == manager.Temperature.shape == fixed_field.xD.shape
    reference = _reference(manager, prescribed)
    column, fixed, columns, matrix, capacity, _, _, _ = reference
    initial = _assert_temperature(manager, reference, column)
    np.testing.assert_array_equal(manager.dTemperature.to_numpy(), 0.0)
    energy = float(capacity @ column)
    initial_heat = float(capacity @ (column - fixture.RETAINED))
    np.testing.assert_allclose(
        initial_heat, np.dot(capacity[fixed], column[fixed] - fixture.RETAINED)
    )

    observations = []
    heat = []
    trajectory = []
    previous = initial
    manager.strategy.initialize()
    snode_trees = None
    for index in range(5):
        if index < 2:
            advance_thermal_step(manager.strategy)
        else:
            with observe_thermal_step(callsites=True) as events:
                advance_thermal_step(manager.strategy)
            observations.append(dict(events))
        if index == 1:
            snode_trees = impl.get_runtime().prog.get_snode_tree_size()
        column, boundary_heat = _checked_reference_step(column, fixed, matrix, capacity)
        actual = _assert_temperature(manager, reference, column)
        delta = manager.dTemperature.to_numpy()
        np.testing.assert_allclose(delta, actual - previous, rtol=0.0, atol=2e-12)
        np.testing.assert_array_equal(delta[np.isin(columns, fixed)], 0.0)
        energy += float(boundary_heat.sum())
        observed_energy = float(actual @ (capacity[columns] / 4))
        np.testing.assert_allclose(observed_energy, energy, rtol=0.0, atol=6e-12)
        heat.append(boundary_heat)
        trajectory.append(actual)
        previous = actual
    for trace in observations:
        assert trace["kernel_result:explicit_update"] == trace["sync"] == 1
        for name in ("to_numpy", "from_numpy", "__getitem__", "__setitem__"):
            assert trace.get(name, 0) == 0

    accepted = _state(manager)
    t_before = manager.strategy.time
    manager.strategy._step_count += 1
    zero = np.zeros(manager.Heat_Source.shape)
    for bad in (np.nan, np.inf, -np.inf):
        source = zero.copy()
        # The last compact active element has all eight nodes held. Its
        # projected residual cannot carry a failure to the free-node update.
        source[-1 if partial else 0, 0] = bad
        manager.Heat_Source.from_numpy(source)
        with (
            observe_thermal_step(callsites=True) as events,
            pytest.raises(RuntimeError, match=r"Nonfinite .* thermal trial"),
        ):
            manager.strategy._advance()
        assert events["kernel_result:explicit_update"] == events["sync"] == 1
        assert manager.strategy.time == t_before
        for name, value in _state(manager).items():
            np.testing.assert_array_equal(value, accepted[name], err_msg=name)
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
    manager.Heat_Source.from_numpy(zero)
    retry = manager.strategy._advance()
    assert retry.converged and retry.time == pytest.approx(t_before + fixture.DT)
    column, boundary_heat = _checked_reference_step(column, fixed, matrix, capacity)
    actual = _assert_temperature(manager, reference, column)
    np.testing.assert_allclose(manager.dTemperature.to_numpy(), actual - previous, atol=2e-12)
    assert impl.get_runtime().prog.get_snode_tree_size() == snode_trees
    record_property("stable_snode_trees", snode_trees)
    record_property("additional_compact_source_status_bytes", 4 if partial else 0)
    record_property("setup_reservoir_heat_J", initial_heat)
    record_property("step_observations", json.dumps(observations, sort_keys=True))
    record_property("fixed_values_original_nodes", json.dumps(op.held_temperature_values))
    record_property("nonfinite_projected_held_source_rejected", partial)
    np.savez(
        tmp_path / "prescribed_reference.npz",
        initial=initial,
        temperature=trajectory,
        boundary_heat=heat,
        retry=actual,
    )


@pytest.mark.parametrize("partial", [False, True])
def test_held_temperature_restarts_and_validates_bound_nodes_before_upload(
    tmp_path, monkeypatch, record_property, partial
):
    path, _, prescribed = _configure(tmp_path / "writer", partial, steps=2, checkpoint=True)
    writer = UnifiedSimManager(config_path=path)
    writer.run()
    accepted = _state(writer)
    checkpoint = tmp_path / "writer/checkpoints"
    archive = checkpoint / "step_00000001"
    meta = json.loads((archive / "metadata.json").read_text())
    marker = meta["identity"]["thermal_dirichlet"]
    assert marker["wire_axis"] == ("original_active_nodes" if partial else "original_nodes")
    assert marker["node_values_kelvin"] == [
        list(pair) for pair in writer.components.fe_operators["thermal"].held_temperature_values
    ]
    record_property("held_checkpoint_identity", json.dumps(marker))
    path, _, _ = _configure(
        tmp_path / "reader", partial, steps=4, permute=True, reverse=True, restart=checkpoint
    )
    reader = UnifiedSimManager(config_path=path)
    assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
    reader.strategy.initialize()
    assert reader.strategy._checkpoint_load() == (1, pytest.approx(2 * fixture.DT), fixture.DT)
    for name, value in _state(reader).items():
        np.testing.assert_array_equal(value, accepted[name], err_msg=name)
    reader.run()
    assert reader.strategy.step_count == 4
    reference = _reference(reader, prescribed)
    column, fixed, _, matrix, capacity, _, _, _ = reference
    for _ in range(4):
        column, _ = _checked_reference_step(column, fixed, matrix, capacity)
    _assert_temperature(reader, reference, column)

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("invalid checkpoint reached state upload")

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointManager, "_upload_state", unexpected_upload)
        if partial:
            # Corrupt one held entry whose compact wire index differs from its original node ID.
            fields = archive / "fields.npz"
            with np.load(fields, allow_pickle=False) as data:
                values = {name: data[name] for name in data.files}
            node = marker["node_values_kelvin"][-1][0]
            layout = reader.strategy._checkpoint_mgr._layout
            idx = layout.identity["thermal_support"]["original_node_ids"].index(node)
            assert idx != node
            alias = meta["aliases"].get("Temperature0", "Temperature0")
            values[alias][idx] -= 1.0
            np.savez(fields, **values)
            with pytest.raises(
                ValueError, match="Checkpoint Temperature0 violates held temperature"
            ):
                reader.strategy._checkpoint_load()
        else:
            # Replace the membership of the same named boundary, preserving mesh coordinates
            # and element connectivity, and prove that route identity changes before upload.
            changed_path, _, _ = _configure(
                tmp_path / "changed",
                False,
                steps=4,
                permute=True,
                reverse=True,
                restart=checkpoint,
                level=1,
            )
            changed = UnifiedSimManager(config_path=changed_path)
            with pytest.raises(
                ValueError, match="Checkpoint layout mismatch for thermal_dirichlet"
            ):
                changed.strategy._checkpoint_load()


def test_legacy_checkpoint_requires_resolved_temperature_identity(tmp_path, monkeypatch):
    path, _, _ = _configure(
        tmp_path, False, permute=True, reverse=True, steps=6, restart=tmp_path / "legacy"
    )
    step = tmp_path / "legacy/step_00000004"
    step.mkdir(parents=True)
    shutil.copyfile(LEGACY / "metadata.json", step / "metadata.json")
    shutil.copyfile(LEGACY / "fields.npz.data", step / "fields.npz")
    manager = UnifiedSimManager(config_path=path)

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("legacy checkpoint reached state upload")

    monkeypatch.setattr(CheckpointManager, "_upload_state", unexpected_upload)
    with pytest.raises(ValueError, match="Checkpoint layout mismatch for thermal_dirichlet"):
        manager.strategy._checkpoint_load()


@pytest.mark.parametrize("mode", ["inactive", "empty", "conflict", "ramp", "nonpositive"])
def test_compact_temperature_refuses_invalid_or_unproven_boundaries(tmp_path, mode):
    path, mesh, _ = _configure(tmp_path, True)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    boundaries = raw["boundary_conditions"]["dirichlet"]
    if mode == "inactive":
        _add_node_set(mesh, 3, "inactive")
        boundaries[0]["region"] = "inactive"
        error = "includes an inactive thermal node"
    elif mode == "empty":
        boundaries[0]["region"] = "missing"
        error = "has no nodes"
    elif mode == "conflict":
        boundaries.append(dict(boundaries[0], value=400.0))
        error = "Conflicting prescribed temperatures"
    elif mode == "ramp":
        boundaries[0]["value"] = {"type": "ramp", "start": 350.0, "end": 400.0, "t_end": 1.0}
        error = "requires domain-restricted thermal assembly"
    else:
        boundaries[0]["value"] = 0.0
        error = "requires domain-restricted thermal assembly"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(RuntimeError, match=error):
        UnifiedSimManager(config_path=path)
