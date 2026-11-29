"""Old-Gauss-temperature conductivity tables through the checked Fourier route."""

from __future__ import annotations

import gc
import importlib.util
import json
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

from ticonstit.Thermal import FourierConduction
from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.strategies.checkpoint import CheckpointManager
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_spec = importlib.util.spec_from_file_location(
    "_partial_thermal_fixture", Path(__file__).with_name("test_partial_thermal_support.py")
)
assert _spec is not None and _spec.loader is not None
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)
pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")
REFERENCES = Path(__file__).resolve().parents[2] / "fixtures/material_domain_thermal/references"
REFERENCE = json.loads((REFERENCES / "conductivity_reference.json").read_text())
MIXED = json.loads((REFERENCES / "conductivity_mixed_reference.json").read_text())
BOUNDS = json.loads((REFERENCES / "conductivity_acceptance_bounds.json").read_text())
DT = REFERENCE["dt_s"]


@pytest.fixture
def fresh_taichi_cpu_runtime(taichi_initialized):
    # Independent simulations share a process but need separate runtime trees. See lesson L20261111-xcsy.
    if taichi_initialized is None:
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


def _configure(
    root, *, permute=False, mixed=False, partial=False, steps=6, checkpoint=False, restart=None
):
    root.mkdir(parents=True, exist_ok=True)
    mesh = fixture._mesh(root, partial=partial)
    path = root / "conductivity.yaml"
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
    for card in raw["materials"]:
        owner = str(card["id"])
        if owner not in REFERENCE["tables"]:
            continue
        card["Thermal"]["initial_temperature"] = REFERENCE["owner_initial_K"][owner]
        if not mixed or owner == "7":
            card["Thermal"]["conductivity"] = REFERENCE["tables"][owner]
    path.write_text(yaml.safe_dump(raw))
    return path, mesh


def _state(manager):
    return {
        name: getattr(manager, name).to_numpy()
        for name in ("Temperature", "Temperature0", "dTemperature", "T_GP")
    }


def _geometry(manager):
    positions = manager.position.to_numpy()[:, 2]
    lookup = np.searchsorted(REFERENCE["levels"], np.rint(positions).astype(int))
    z = positions[manager.ICON.to_numpy()]
    axial = z - z.min(axis=1)[:, None]
    gp = manager.element.GPs.to_numpy()[:, 2]
    return lookup, axial, np.searchsorted(np.unique(gp), gp)


def _check_accepted(manager, expected, lookup, gp_columns):
    values = _state(manager)
    reduced = np.asarray(expected["temperature_K"])
    np.testing.assert_allclose(
        values["Temperature"],
        reduced[lookup],
        atol=BOUNDS["absolute_initial_and_accepted_temperature_K"],
        rtol=0.0,
    )
    np.testing.assert_array_equal(values["Temperature0"], values["Temperature"])
    np.testing.assert_allclose(
        values["dTemperature"],
        np.array(expected["increment_K"])[lookup],
        atol=BOUNDS["absolute_accepted_increment_K"],
        rtol=0.0,
    )
    fraction = 0.5 * (1.0 + np.array([-1.0, 1.0]) / np.sqrt(3.0))
    for row, left in enumerate((0, 1, 3)):
        expected_gp = reduced[left] * (1.0 - fraction) + reduced[left + 1] * fraction
        np.testing.assert_allclose(
            values["T_GP"][row],
            expected_gp[gp_columns],
            atol=BOUNDS["absolute_accepted_gp_temperature_K"],
            rtol=0.0,
        )
    return values["Temperature"]


@pytest.mark.parametrize(("permute", "mixed"), [(False, False), (True, False), (True, True)])
def test_authored_k_tables_use_old_gauss_temperature_and_preserve_heat(
    tmp_path, monkeypatch, record_property, permute, mixed
):
    path, _ = _configure(tmp_path, permute=permute, mixed=mixed)
    manager = UnifiedSimManager(config_path=path)
    law = manager.Constit_Thermal
    assert isinstance(law, FourierConduction)
    assert law.max_table_entries == 4
    assert law.nphases == 2
    flags = law.use_k_table.to_numpy()
    np.testing.assert_array_equal(
        flags, [not mixed or card.id == 7 for card in manager.config.materials]
    )
    for name in ("T_table_k", "k_table", "T_table_Cp", "rho_Cp_table"):
        field = getattr(law, name)
        assert field.shape == (2, 4) and field.dtype == ti.f64
    for name in ("table_size_k", "table_size_Cp"):
        field = getattr(law, name)
        assert field.shape == (2,) and field.dtype == ti.i32
    for name in ("use_k_table", "use_Cp_table"):
        field = getattr(law, name)
        assert field.shape == (2,) and field.dtype == ti.i8

    lookup, axial, gp_columns = _geometry(manager)
    capacity = np.asarray(REFERENCE["lumped_capacity_J_K"])[lookup] / 4.0
    np.testing.assert_allclose(
        manager.Temperature.to_numpy(),
        np.array(REFERENCE["initial_temperature_K"])[lookup],
        atol=BOUNDS["absolute_initial_and_accepted_temperature_K"],
        rtol=0.0,
    )
    op = manager.components.fe_operators["thermal"]
    assert op.integrator.has_checked_trial
    manager.strategy.initialize()
    expected = MIXED["steps"] if mixed else REFERENCE["tabulated"]
    observations = []
    trajectory = []
    conductances = []
    actual_regions = {str(card.id): set() for card in manager.config.materials}
    trees = None
    for i, step in enumerate(expected[:5]):
        old_gp = manager.T_GP.to_numpy()
        for row, q in enumerate(step["quadrature"]):
            expected_gp = np.asarray(q["old_gauss_temperature_K"])[gp_columns]
            np.testing.assert_allclose(
                old_gp[row],
                expected_gp,
                atol=BOUNDS["absolute_accepted_gp_temperature_K"],
                rtol=0.0,
            )
            if q["table_region"]:
                owner = str(q["owner_id"])
                knots = REFERENCE["tables"][owner]["T"]
                regions = np.searchsorted(knots, old_gp[row], side="right")
                np.testing.assert_array_equal(regions, np.array(q["table_region"])[gp_columns])
                actual_regions[owner].update(regions.tolist())

        if i < 2:
            advance_thermal_step(manager.strategy)
        else:
            with observe_thermal_step(callsites=True) as events:
                advance_thermal_step(manager.strategy)
            observations.append(dict(events))
        if i == 1:
            trees = impl.get_runtime().prog.get_snode_tree_size()
        actual = _check_accepted(manager, step, lookup, gp_columns)
        np.testing.assert_allclose(
            actual @ capacity,
            REFERENCE["initial_sensible_heat_J"],
            atol=BOUNDS["absolute_active_sensible_heat_J"],
            rtol=0.0,
        )
        assembled = manager.K_thermal.to_numpy()
        coefficients = np.einsum("ni,nij,nj->n", axial, assembled, axial)
        np.testing.assert_allclose(
            coefficients,
            [q["integrated_axial_conductance_W_K"] for q in step["quadrature"]],
            atol=BOUNDS["absolute_integrated_conductance_W_K"],
            rtol=0.0,
        )
        trajectory.append(actual)
        conductances.append(coefficients)
    assert actual_regions["7"] == {0, 1, 2, 3, 4}
    assert actual_regions["101"] == (set() if mixed else {0, 1, 3, 4})
    for trace in observations:
        assert trace["kernel_result:checked_increment_norm"] == trace["sync"] == 1
        assert all(trace.get(key, 0) == 0 for key in ("to_numpy", "from_numpy", "__setitem__"))

    if not permute:
        accepted = _state(manager)
        t = manager.strategy.time
        manager.strategy._step_count += 1
        thermal = manager.strategy._thermal_sub
        solver = thermal._solver_set.thermal
        solve = solver.solve

        def reject(pattern):
            with pytest.raises(RuntimeError, match=pattern):
                manager.strategy._advance()
            assert manager.strategy.time == t
            for name, value in _state(manager).items():
                np.testing.assert_array_equal(value, accepted[name], err_msg=name)

        with monkeypatch.context() as patch:
            patch.setattr(thermal, "_maxiter", 1)
            reject(r"CG failed.*info=1, iterations=1")
        heat = np.zeros(manager.Heat_Source.shape)
        heat[0, 0] = np.nan
        manager.Heat_Source.from_numpy(heat)
        reject(r"Nonfinite .* thermal residual")
        np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), heat)
        manager.Heat_Source.fill(0.0)

        def corrupt(rhs, trial, *args, **kwargs):
            result = solve(rhs, trial, *args, **kwargs)
            assert result[0] == 0
            trial[0] = np.nan
            return result

        with monkeypatch.context() as patch:
            patch.setattr(solver, "solve", corrupt)
            reject(r"Nonfinite .* thermal trial")
        retry = manager.strategy._advance()
        assert retry.converged and retry.time == pytest.approx(t + DT)
        _check_accepted(manager, expected[5], lookup, gp_columns)
    assert impl.get_runtime().prog.get_snode_tree_size() == trees
    assert manager.Constit_Thermal is law
    record_property("table_regions", json.dumps({k: sorted(v) for k, v in actual_regions.items()}))
    record_property("step_observations", json.dumps(observations, sort_keys=True))
    record_property("additional_table_payload_bytes", 276)
    record_property("stable_snode_trees", trees)
    np.savez(
        tmp_path / "conductivity_reference.npz",
        accepted=trajectory,
        integrated_conductance=conductances,
    )


def test_k_table_restart_preserves_state_and_refuses_changed_knots(tmp_path, monkeypatch):
    path, _ = _configure(tmp_path / "writer", steps=2, checkpoint=True)
    writer = UnifiedSimManager(config_path=path)
    writer.run()
    saved = _state(writer)
    checkpoint = tmp_path / "writer/checkpoints"
    path, _ = _configure(tmp_path / "reader", steps=4, permute=True, restart=checkpoint)
    reader = UnifiedSimManager(config_path=path)
    assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
    reader.strategy.initialize()
    assert reader.strategy._checkpoint_load() == (1, pytest.approx(2 * DT), DT)
    for name, value in _state(reader).items():
        np.testing.assert_array_equal(value, saved[name], err_msg=name)
    reader.run()
    assert reader.strategy.step_count == 4
    lookup, _, gp_columns = _geometry(reader)
    _check_accepted(reader, REFERENCE["tabulated"][3], lookup, gp_columns)

    path, _ = _configure(tmp_path / "changed", steps=4, permute=True, restart=checkpoint)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["materials"][0]["Thermal"]["conductivity"]["T"][1] += 1.0
    path.write_text(yaml.safe_dump(raw))
    changed = UnifiedSimManager(config_path=path)

    def unexpected_upload(*args, **kwargs):
        raise AssertionError("changed conductivity table reached checkpoint upload")

    monkeypatch.setattr(CheckpointManager, "_upload_state", unexpected_upload)
    with pytest.raises(ValueError, match="Checkpoint layout mismatch for constitutive_hash"):
        changed.strategy._checkpoint_load()


@pytest.mark.parametrize(
    "variant",
    [
        "explicit",
        "compact",
        "staggered",
        "radiation",
        "no_owner_ic",
        "capacity_table",
        "descending",
        "mismatched",
        "nonfinite",
        "zero",
    ],
)
def test_k_tables_refuse_unsupported_routes_and_invalid_tables(tmp_path, variant):
    path, _ = _configure(tmp_path, partial=variant == "compact")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    card = raw["materials"][0]["Thermal"]
    table = card["conductivity"]
    error = RuntimeError
    message = "Tabulated conductivity requires fully active standalone"
    if variant == "explicit":
        raw["solver"]["thermal"]["type"] = "explicit"
    elif variant == "staggered":
        raw["physics"]["thermal"]["coupling"] = "staggered"
    elif variant == "radiation":
        raw["boundary_conditions"]["loads"] = [
            {
                "type": "radiation",
                "region": "inlet",
                "value": {
                    "ambient_temperature": 300.0,
                    "emissivity": 1.0,
                },
            }
        ]
        message = "Radiation requires|Tabulated conductivity requires"
    elif variant == "no_owner_ic":
        for material in raw["materials"]:
            material["Thermal"].pop("initial_temperature", None)
    elif variant == "capacity_table":
        card["specific_heat"] = table
        error, message = ConfigError, "specific_heat"
    elif variant in {"descending", "mismatched", "nonfinite", "zero"}:
        error, message = ConfigError, "conductivity"
        if variant == "descending":
            table["T"][1] = table["T"][0]
        elif variant == "mismatched":
            table["values"].pop()
        elif variant == "nonfinite":
            table["T"][1] = float("inf")
        else:
            table["values"][0] = 0.0
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(error, match=message):
        UnifiedSimManager(config_path=path)
