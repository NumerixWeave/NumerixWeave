"""Authored mean-face radiation through one checked linearized backward-Euler solve."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.thermal_steps import (
    advance_thermal_step,
    observe_thermal_step,
)
from taichi.lang import impl

from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.strategies.checkpoint import CheckpointManager
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_spec = importlib.util.spec_from_file_location(
    "_partial_thermal_fixture", Path(__file__).with_name("test_partial_thermal_support.py")
)
assert _spec is not None and _spec.loader is not None
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)
pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")
REFERENCES = Path(__file__).resolve().parents[2] / "fixtures/material_domain_thermal/references"
REFERENCE = json.loads((REFERENCES / "radiation_reference.json").read_text())
BOUNDS = json.loads((REFERENCES / "radiation_acceptance_bounds.json").read_text())
OWNERS = [7, 101, 7]
DT = REFERENCE["dt_s"]


def _radiative_loads():
    return [
        {
            "type": "radiation",
            "region": item["region"],
            "value": {
                key: item[key] for key in ("emissivity", "view_factor", "ambient_temperature")
            },
        }
        for item in REFERENCE["faces"]
    ]


def _configure(root, *, permute=False, partial=False, steps=6, checkpoint=False, restart=None):
    root.mkdir(parents=True, exist_ok=True)
    mesh = fixture._heat_flux_mesh(root, partial=partial)
    path = root / "radiation.yaml"
    order = (7, 101, 103) if partial else (7, 101)
    raw = fixture._config(
        path,
        mesh,
        permute=permute,
        order=order[::-1] if permute else order,
        steps=steps,
        scheme="implicit",
        checkpoint=checkpoint,
        restart=restart,
    )
    raw["physics"]["thermal"]["initial_temperature"] = REFERENCE["initial_K"]
    raw["boundary_conditions"]["loads"] = _radiative_loads()
    path.write_text(yaml.safe_dump(raw))
    return path, mesh


def _state(manager):
    return {
        name: getattr(manager, name).to_numpy()
        for name in ("Temperature", "Temperature0", "dTemperature", "T_GP")
    }


def _lookup(manager):
    level = np.rint(manager.position.to_numpy()[:, 2]).astype(int)
    return np.searchsorted(REFERENCE["levels"], level)


def _assert_reference(manager, step, lookup):
    expected = REFERENCE["steps"][step - 1]
    temperature = np.asarray(expected["temperature_K"])
    actual = manager.Temperature.to_numpy()
    np.testing.assert_allclose(
        actual, temperature[lookup], atol=BOUNDS["absolute_nodal_temperature_K"], rtol=0.0
    )
    np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual)
    np.testing.assert_allclose(
        manager.dTemperature.to_numpy(),
        np.asarray(expected["increment_K"])[lookup],
        atol=BOUNDS["absolute_accepted_increment_K"],
        rtol=0.0,
    )
    gp_fraction = (1.0 + manager.element.GPs.to_numpy()[:, 2]) / 2.0
    actual_gp = manager.T_GP.to_numpy()
    for row, (left, right) in enumerate(((0, 1), (1, 2), (3, 4))):
        gp = temperature[left] * (1.0 - gp_fraction) + temperature[right] * gp_fraction
        np.testing.assert_allclose(
            actual_gp[row],
            gp,
            atol=BOUNDS["absolute_gauss_temperature_K"],
            rtol=0.0,
        )
    assert np.all(actual > 0.0)
    return actual


def _discrete_heat(previous, current, lookup):
    heat = []
    sigma = REFERENCE["stefan_boltzmann_W_m2_K4"]
    for face in REFERENCE["faces"]:
        selected = lookup == face["row"]
        face_T = float(previous[selected].mean())
        face_increment = float((current[selected] - previous[selected]).mean())
        factor = face["area_m2"] * face["emissivity"] * face["view_factor"] * sigma
        q = factor * (face_T**4 - face["ambient_temperature"] ** 4)
        h = 4.0 * factor * face_T**3
        heat.append(-DT * (q + h * face_increment))
    return np.array(heat)


@pytest.mark.parametrize("permute", [False, True])
def test_authored_radiation_checks_mean_face_linearized_step(
    tmp_path, monkeypatch, record_property, permute
):
    path, _ = _configure(tmp_path, permute=permute)
    manager = UnifiedSimManager(config_path=path)
    thermal_op = manager.components.fe_operators["thermal"]
    integrator = thermal_op.integrator
    assert integrator.has_checked_trial and integrator.require_positive_temperature
    assert thermal_op.thermal_radiation_faces == (
        ("inlet", ((0, (0, 1, 2, 3)),)),
        ("outlet", ((2, (16, 17, 18, 19)),)),
    )
    np.testing.assert_allclose(thermal_op.bc_context.loads[0].face_area.to_numpy(), 1.0, atol=2e-15)
    manager.strategy.initialize()
    np.testing.assert_allclose(
        manager.T_GP.to_numpy(),
        REFERENCE["initial_K"],
        atol=BOUNDS["absolute_gauss_temperature_K"],
        rtol=0.0,
    )
    lookup = _lookup(manager)
    capacity = np.asarray(REFERENCE["lumped_capacity_J_K"])[lookup] / 4
    previous = manager.Temperature.to_numpy()
    sensible_heat = float(previous @ capacity)
    assert sensible_heat == REFERENCE["initial_sensible_heat_J"]
    trace = []
    trajectory = []
    heat_history = []
    trees = None
    for index in range(1, 6):
        if index < 3:
            advance_thermal_step(manager.strategy)
        else:
            with observe_thermal_step(callsites=True) as events:
                advance_thermal_step(manager.strategy)
            trace.append(dict(events))
        if index == 2:
            trees = impl.get_runtime().prog.get_snode_tree_size()
        actual = _assert_reference(manager, index, lookup)
        heat = _discrete_heat(previous, actual, lookup)
        assert heat[0] < 0.0 < heat[1]
        accepted_energy = float(actual @ capacity)
        np.testing.assert_allclose(
            accepted_energy,
            REFERENCE["steps"][index - 1]["sensible_heat_J"],
            atol=BOUNDS["absolute_sensible_heat_J"],
            rtol=0.0,
        )
        np.testing.assert_allclose(
            accepted_energy - sensible_heat,
            heat.sum(),
            atol=BOUNDS["absolute_discrete_boundary_heat_balance_J"],
            rtol=0.0,
        )
        trajectory.append(actual)
        heat_history.append(heat)
        sensible_heat = accepted_energy
        previous = actual
    for events in trace:
        assert events["kernel_result:checked_increment_norm"] == events["sync"] == 1
        assert all(events.get(key, 0) == 0 for key in ("to_numpy", "from_numpy", "__setitem__"))

    accepted = _state(manager)
    time = manager.strategy.time
    manager.strategy._step_count += 1
    thermal = manager.strategy._thermal_sub

    def reject(pattern):
        with pytest.raises(RuntimeError, match=pattern):
            manager.strategy._advance()
        assert manager.strategy.time == time
        assert not thermal_op.is_transient
        for name, value in _state(manager).items():
            np.testing.assert_array_equal(value, accepted[name], err_msg=name)

    with monkeypatch.context() as patch:
        patch.setattr(thermal, "_maxiter", 1)
        reject(r"CG failed.*info=1, iterations=1")

    for bad in (np.nan, np.inf, -np.inf):
        heat = np.zeros(manager.Heat_Source.shape)
        heat[0, 0] = bad
        manager.Heat_Source.from_numpy(heat)
        reject(r"Nonfinite .* thermal residual")
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), heat)

    solver = thermal._solver_set.thermal
    solve = solver.solve
    statuses = []

    def inspect_actual_solve(*args, **kwargs):
        result = solve(*args, **kwargs)
        statuses.append(result)
        return result

    manager.Heat_Source.fill(-1e8)
    with monkeypatch.context() as patch:
        patch.setattr(solver, "solve", inspect_actual_solve)
        reject(r"Invalid radiation temperature in .* thermal trial")
    assert len(statuses) == 1 and statuses[0][0] == 0
    np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), -1e8)
    manager.Heat_Source.fill(0.0)
    retry = manager.strategy._advance()
    assert retry.converged and retry.time == pytest.approx(time + DT)
    actual = _assert_reference(manager, 6, lookup)
    assert impl.get_runtime().prog.get_snode_tree_size() == trees
    record_property("step_observations", json.dumps(trace, sort_keys=True))
    record_property("stable_snode_trees", trees)
    record_property(
        "negative_temperature_cg",
        json.dumps([int(statuses[0][0]), int(statuses[0][1]), float(statuses[0][2])]),
    )
    np.savez(
        tmp_path / "radiation_reference.npz",
        accepted=trajectory,
        boundary_heat=heat_history,
        retry=actual,
    )


def test_radiation_restart_validates_resolved_faces_and_positive_state(
    tmp_path, monkeypatch, record_property
):
    path, _ = _configure(tmp_path / "writer", steps=2, checkpoint=True)
    writer = UnifiedSimManager(config_path=path)
    writer.run()
    saved = _state(writer)
    checkpoint = tmp_path / "writer/checkpoints"
    archive = checkpoint / "step_00000001"
    metadata = json.loads((archive / "metadata.json").read_text())
    radiation = metadata["identity"]["thermal_radiation"]
    assert radiation["rule"] == "mean_face_linearized_backward_euler"
    assert [row["region"] for row in radiation["regions"]] == ["inlet", "outlet"]

    path, _ = _configure(tmp_path / "reader", steps=4, permute=True, restart=checkpoint)
    reader = UnifiedSimManager(config_path=path)
    assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
    reader.strategy.initialize()
    assert reader.strategy._checkpoint_load() == (1, pytest.approx(2 * DT), DT)
    for name, value in _state(reader).items():
        np.testing.assert_array_equal(value, saved[name], err_msg=name)
    reader.run()
    assert reader.strategy.step_count == 4
    _assert_reference(reader, 4, _lookup(reader))

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("unverified radiation archive reached state upload")

    monkeypatch.setattr(CheckpointManager, "_upload_state", unexpected_upload)
    fields = archive / "fields.npz"
    original = fields.read_bytes()
    with np.load(fields, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    canonical = metadata["aliases"].get("Temperature", "Temperature")
    arrays[canonical][0] = 0.0
    try:
        np.savez(fields, **arrays)
        with pytest.raises(ValueError, match="must contain positive finite Kelvin"):
            reader.strategy._checkpoint_load()
    finally:
        fields.write_bytes(original)

    changed_path, changed_mesh = _configure(
        tmp_path / "changed", steps=4, permute=True, restart=checkpoint
    )
    lines = changed_mesh.read_text().splitlines()
    inlet = lines.index("*NSET, NSET=inlet") + 1
    outlet = lines.index("*NSET, NSET=outlet") + 1
    lines[inlet], lines[outlet] = lines[outlet], lines[inlet]
    changed_mesh.write_text("\n".join(lines) + "\n")
    changed = UnifiedSimManager(config_path=changed_path)
    with pytest.raises(ValueError, match="Checkpoint layout mismatch for thermal_radiation"):
        changed.strategy._checkpoint_load()
    record_property("resolved_radiation_identity", json.dumps(radiation))


@pytest.mark.parametrize(
    "mode", ["compact", "forward_euler", "mixed", "staggered", "nonpositive_ambient", "warped"]
)
def test_radiation_rejects_unsupported_boundaries(tmp_path, mode):
    path, mesh = _configure(tmp_path, partial=mode == "compact")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    error = RuntimeError
    message = "Radiation requires fully active standalone"
    if mode == "forward_euler":
        raw["solver"]["thermal"]["type"] = "explicit"
    elif mode == "mixed":
        raw["boundary_conditions"]["loads"].append(
            {"type": "heat_flux", "region": "outlet", "value": 20.0}
        )
    elif mode == "staggered":
        raw["physics"]["thermal"]["coupling"] = "staggered"
    elif mode == "nonpositive_ambient":
        raw["boundary_conditions"]["loads"][0]["value"]["ambient_temperature"] = 0.0
        error = ConfigError
        message = "ambient_temperature"
    elif mode == "warped":
        lines = mesh.read_text().splitlines()
        assert lines[1].split(",")[-1].strip() == "0.0"
        node, x, y, _ = lines[1].split(",")
        lines[1] = f"{node},{x},{y},0.02"
        mesh.write_text("\n".join(lines) + "\n")
        message = "needs finite positive convex planar face geometry"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(error, match=message):
        UnifiedSimManager(config_path=path)


@pytest.mark.parametrize("initial_kelvin", [np.nan, np.inf, -np.inf, 0.0, -10.0])
def test_radiation_rejects_invalid_initial_kelvin_at_setup(tmp_path, initial_kelvin):
    path, _ = _configure(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["physics"]["thermal"]["initial_temperature"] = float(initial_kelvin)
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(RuntimeError, match="positive finite initial Kelvin"):
        UnifiedSimManager(config_path=path)
