"""Held temperatures and checked backward Euler on full and compact support."""

from __future__ import annotations

import importlib.util
import json
import shutil
from functools import partial as bind_arguments
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.thermal_steps import advance_thermal_step, observe_thermal_step
from taichi.lang import impl

from tifem.Sim_managers.strategies.checkpoint import CheckpointManager
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_spec = importlib.util.spec_from_file_location(
    "_prescribed_temperature_fixture", Path(__file__).with_name("test_prescribed_temperature.py")
)
assert _spec is not None and _spec.loader is not None
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)
pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")
DT = fixture.fixture.DT
LEGACY = (
    Path(__file__).resolve().parents[2]
    / "fixtures/material_domain_thermal/legacy_checkpoints/prescribed_backward_euler"
)


def _configure(root, partial, *, fully_held=False, **options):
    path, mesh, held = fixture._configure(root, partial, **options)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["solver"]["thermal"] = {
        "type": "implicit",
        "linear_solver": "cg",
        "preconditioner": "diagonal",
        "rtol": 1e-12,
        "maxiter": 100,
    }
    if fully_held:
        for level, value in ((1, 300.0), (2, 320.0)):
            name = f"held_end_{level}"
            fixture._add_node_set(mesh, level, name)
            held[level] = value
            raw["boundary_conditions"]["dirichlet"].append(
                {"field": "temperature", "region": name, "value": value}
            )
    path.write_text(yaml.safe_dump(raw))
    return path, mesh, held


def _reference_step(column, fixed, matrix, capacity):
    free = np.setdiff1d(np.arange(len(column)), fixed)
    cdt = capacity[free] / DT
    reduced = matrix[np.ix_(free, free)] + np.diag(cdt)
    rhs = cdt * column[free] - matrix[np.ix_(free, fixed)] @ column[fixed]
    updated = column.copy()
    updated[free] = np.linalg.solve(reduced, rhs)
    return updated, DT * (matrix @ updated)[fixed]


@pytest.mark.parametrize("partial", [False, True])
def test_prescribed_backward_euler_checks_trial_and_energy(
    tmp_path, monkeypatch, record_property, partial
):
    path, _, held = _configure(tmp_path, partial, permute=True, reverse=True, steps=6)
    manager = UnifiedSimManager(config_path=path)
    op = manager.components.fe_operators["thermal"]
    assert op.integrator.has_checked_trial
    assert op.integrator.residual_failure_flags
    constraint = op.bc_context.get_constraints("temperature")
    assert op.integrator._held_temperature_mask is constraint.mask
    reference = fixture._reference(manager, held)
    column, fixed, columns, matrix, capacity, *_ = reference
    actual = fixture._assert_temperature(manager, reference, column)
    np.testing.assert_array_equal(manager.dTemperature.to_numpy(), 0.0)
    initial_heat = float(capacity @ (column - fixture.fixture.RETAINED))
    energy = float(capacity @ column)
    previous = actual
    trace = []
    trajectory = []
    reaction_heat = []
    snode_trees = None
    manager.strategy.initialize()
    for step in range(5):
        if step < 2:
            advance_thermal_step(manager.strategy)
        else:
            with observe_thermal_step(callsites=True) as events:
                advance_thermal_step(manager.strategy)
            trace.append(dict(events))
        if step == 1:
            snode_trees = impl.get_runtime().prog.get_snode_tree_size()
        column, heat = _reference_step(column, fixed, matrix, capacity)
        actual = fixture._assert_temperature(manager, reference, column)
        energy += float(heat.sum())
        np.testing.assert_allclose(actual @ (capacity[columns] / 4), energy, atol=1e-10, rtol=0.0)
        delta = manager.dTemperature.to_numpy()
        np.testing.assert_allclose(delta, actual - previous, atol=2e-12, rtol=0.0)
        np.testing.assert_array_equal(delta[np.isin(columns, fixed)], 0.0)
        previous = actual
        trajectory.append(actual)
        reaction_heat.append(heat)

    for events in trace:
        assert events["kernel_result:checked_increment_norm"] == events["sync"] == 1
        assert events.get("to_numpy", 0) == events.get("from_numpy", 0) == 0
        assert events.get("__setitem__", 0) == 0
        assert (
            sum(n for site, n in events.items() if site.startswith("site:__getitem__:"))
            == events["__getitem__"]
        )

    accepted = fixture._state(manager)
    time = manager.strategy.time
    manager.strategy._step_count += 1
    thermal = manager.strategy._thermal_sub
    solver = thermal._solver_set.thermal
    zero = np.zeros(manager.Heat_Source.shape)

    def assert_rejected(pattern):
        with pytest.raises(RuntimeError, match=pattern):
            manager.strategy._advance()
        assert manager.strategy.time == time
        assert not op.is_transient
        for name, value in fixture._state(manager).items():
            np.testing.assert_array_equal(value, accepted[name], err_msg=name)
        np.testing.assert_array_equal(op.integrator.trial_increment.to_numpy(), 0.0)

    with monkeypatch.context() as patch:
        patch.setattr(thermal, "_maxiter", 1)
        assert_rejected(r"CG failed.*info=1, iterations=1")

    for bad in (np.nan, np.inf, -np.inf):
        source = zero.copy()
        # On compact support this element has all eight nodes held.
        source[-1 if partial else 0, 0] = bad
        manager.Heat_Source.from_numpy(source)
        assert_rejected(r"Nonfinite .* thermal residual")
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), source)
    manager.Heat_Source.from_numpy(zero)

    actual_solve = solver.solve
    fixed_nodes = np.flatnonzero(constraint.mask.to_numpy())
    held_index = int(fixed_nodes[-1])
    if partial:
        assert held_index != manager.fields.thermal_support.dofs.dof2node[held_index]

    def corrupt_after_convergence(invalid_increment, rhs, trial, *args, **kwargs):
        result = actual_solve(rhs, trial, *args, **kwargs)
        assert result[0] == 0
        trial[held_index] = invalid_increment
        return result

    for invalid_increment in (0.125, np.nan, np.inf, -np.inf):
        with monkeypatch.context() as patch:
            patch.setattr(
                solver, "solve", bind_arguments(corrupt_after_convergence, invalid_increment)
            )
            assert_rejected(r"Invalid held-temperature .* thermal trial")

    retry = manager.strategy._advance()
    assert retry.converged and retry.time == pytest.approx(time + DT)
    column, heat = _reference_step(column, fixed, matrix, capacity)
    actual = fixture._assert_temperature(manager, reference, column)
    np.testing.assert_allclose(manager.dTemperature.to_numpy(), actual - previous, atol=2e-12)
    assert impl.get_runtime().prog.get_snode_tree_size() == snode_trees
    record_property("stable_snode_trees", snode_trees)
    record_property("setup_reservoir_heat_J", initial_heat)
    record_property("step_observations", json.dumps(trace, sort_keys=True))
    record_property("same_time_retry", True)
    record_property("all_held_source_rejected", partial)
    np.savez(
        tmp_path / "prescribed_be_reference.npz",
        temperature=trajectory,
        boundary_heat=reaction_heat,
        retry=actual,
    )


@pytest.mark.parametrize("partial", [False, True])
def test_prescribed_backward_euler_restores_checkpoint_across_permutation(
    tmp_path, record_property, partial
):
    path, _, held = _configure(tmp_path / "writer", partial, steps=2, checkpoint=True)
    writer = UnifiedSimManager(config_path=path)
    writer.run()
    accepted = fixture._state(writer)
    checkpoint = tmp_path / "writer/checkpoints"
    path, _, _ = _configure(
        tmp_path / "reader", partial, permute=True, reverse=True, steps=4, restart=checkpoint
    )
    reader = UnifiedSimManager(config_path=path)
    assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
    reader.strategy.initialize()
    assert reader.strategy._checkpoint_load() == (1, pytest.approx(2 * DT), DT)
    for name, value in fixture._state(reader).items():
        np.testing.assert_array_equal(value, accepted[name], err_msg=name)
    reader.run()
    assert reader.strategy.step_count == 4
    reference = fixture._reference(reader, held)
    column, fixed, _, matrix, capacity, *_ = reference
    for _ in range(4):
        column, _ = _reference_step(column, fixed, matrix, capacity)
    fixture._assert_temperature(reader, reference, column)
    record_property("writer_permutation", json.dumps(writer.domain_manager.perm2orig.tolist()))
    record_property("reader_permutation", json.dumps(reader.domain_manager.perm2orig.tolist()))


def test_prescribed_backward_euler_with_no_free_active_nodes(tmp_path, monkeypatch):
    path, _, held = _configure(tmp_path, True, fully_held=True)
    manager = UnifiedSimManager(config_path=path)
    reference = fixture._reference(manager, held)
    initial = fixture._assert_temperature(manager, reference, reference[0])
    manager.strategy.initialize()
    thermal = manager.strategy._thermal_sub
    solver = thermal._solver_set.thermal
    actual_solve = solver.solve
    results = []

    def record_solve(*args, **kwargs):
        result = actual_solve(*args, **kwargs)
        results.append(result)
        return result

    monkeypatch.setattr(solver, "solve", record_solve)
    advance_thermal_step(manager.strategy)
    assert results == [(0, 0, 0.0)]
    np.testing.assert_array_equal(manager.Temperature.to_numpy(), initial)
    np.testing.assert_array_equal(manager.dTemperature.to_numpy(), 0.0)


def test_prescribed_backward_euler_rejects_old_archive_before_upload(tmp_path, monkeypatch):
    path, _, _ = _configure(
        tmp_path, False, permute=True, reverse=True, steps=7, restart=tmp_path / "legacy"
    )
    step = tmp_path / "legacy/step_00000005"
    step.mkdir(parents=True)
    shutil.copyfile(LEGACY / "metadata.json", step / "metadata.json")
    shutil.copyfile(LEGACY / "fields.npz.data", step / "fields.npz")
    manager = UnifiedSimManager(config_path=path)

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("legacy checkpoint reached state upload")

    monkeypatch.setattr(CheckpointManager, "_upload_state", unexpected_upload)
    with pytest.raises(ValueError, match="Checkpoint layout mismatch for thermal_dirichlet"):
        manager.strategy._checkpoint_load()
