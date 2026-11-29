"""Owner temperatures on the checked grouped mechanics–Fourier route."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.thermal_steps import observe_thermal_step

from tifem.FE_integrators.FE_integrator_Thermal import ThermalIntegrator
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_spec = importlib.util.spec_from_file_location(
    "_grouped_fourier_fixture", Path(__file__).with_name("test_grouped_coupled_fourier.py")
)
assert _spec is not None and _spec.loader is not None
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)

_REFERENCES = Path(__file__).resolve().parents[2] / "fixtures/material_domain_thermal/references"
_REFERENCE = json.loads((_REFERENCES / "coupled_owner_ic_reference.json").read_text())[
    "reference_regional"
]
_BOUNDS = json.loads((_REFERENCES / "coupled_owner_ic_acceptance_bounds.json").read_text())
OWNER_T = {7: 293.15, 101: 500.0}
pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")


def _configure(
    tmp_path, order, *, owners=fixture.OWNERS, steps=fixture.STEPS, restart=None, authored=True
):
    path, mesh = fixture._configure(
        tmp_path, order, owner_sequence=owners, steps=steps, restart=restart
    )
    if authored:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        for card in raw["materials"]:
            card["Thermal"]["initial_temperature"] = OWNER_T[card["id"]]
        path.write_text(yaml.safe_dump(raw))
    return path, mesh


def _geometry(manager):
    levels = np.rint(manager.position.to_numpy()[:, 0] / (fixture.fixture.H_MM * 1.0e-3)).astype(
        int
    )
    gp = manager.element.GPs.to_numpy()
    weight = manager.Vol0.to_numpy() * gp[:, 3]
    abscissa = np.unique(gp[:, 0])
    columns = np.searchsorted(abscissa, gp[:, 0])
    return levels, columns, weight


def _observe_five_steps(manager, monkeypatch, *, verify_setup_projection):
    thermal = manager.components.fe_operators["thermal"]
    assert thermal.integrator.has_checked_trial
    levels, columns, weight = _geometry(manager)
    capacity, _ = fixture._thermal_reference(fixture.OWNERS)
    initial = np.asarray(_REFERENCE["initial_nodal_K"])
    expected_gp = np.asarray(_REFERENCE["steps"][0]["mechanical_T_in_gp_K"])[:, columns]
    actual_initial = manager.Temperature.to_numpy()
    atol_initial = _BOUNDS["initial_temperature_at_nodes_and_gp_absolute_K"]
    np.testing.assert_allclose(actual_initial, initial[levels], rtol=0.0, atol=atol_initial)
    np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual_initial)
    if verify_setup_projection:
        np.testing.assert_allclose(
            manager.T_GP.to_numpy(), expected_gp, rtol=0.0, atol=atol_initial
        )
    energy_initial = float(actual_initial @ (capacity[levels] / 4.0))
    np.testing.assert_allclose(
        energy_initial,
        _REFERENCE["initial_sensible_heat_J"],
        rtol=0.0,
        atol=_BOUNDS["initial_active_sensible_heat_absolute_J"],
    )
    np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), 0.0)

    strategy = manager.strategy
    initialize = strategy.initialize
    advance = strategy._advance
    current_heat = 0.0
    p_old = manager.PEEQ.to_numpy()
    previous_temperature = actual_initial
    observations = []
    trajectory = []
    owner_heat_history = []
    errors = {
        "stress_Pa": [],
        "PEEQ": [],
        "temperature_K": [],
        "owner_heat_J": [],
        "total_heat_J": [],
    }

    def initialize_and_inspect():
        initialize()
        for name in ("T_GP", "El_Temp", "El_Temp0"):
            np.testing.assert_allclose(
                getattr(manager, name).to_numpy(), expected_gp, rtol=0.0, atol=atol_initial
            )

    def compare(actual, expected, name, bound):
        errors[name].append(float(np.max(np.abs(actual - expected))))
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=_BOUNDS[bound])

    def capture():
        nonlocal p_old, current_heat, previous_temperature
        index = len(trajectory)
        if index < 2:
            result = advance()
        else:
            with observe_thermal_step(callsites=True) as events:
                result = advance()
            observations.append(dict(events))
        assert result.converged
        expected = _REFERENCE["steps"][index]
        vm = fixture.fixture._von_mises(manager.Stress.to_numpy())
        p = manager.PEEQ.to_numpy()
        actual = manager.Temperature.to_numpy()
        compare(
            vm,
            np.asarray(expected["equivalent_stress_Pa"])[:, columns],
            "stress_Pa",
            "independent_accepted_equivalent_stress_absolute_Pa",
        )
        compare(
            p,
            np.asarray(expected["plastic_eq_strain"])[:, columns],
            "PEEQ",
            "independent_accepted_PEEQ_absolute",
        )
        compare(
            actual,
            np.asarray(expected["nodal_temperature_K"])[levels],
            "temperature_K",
            "independent_accepted_temperature_absolute_K",
        )
        actual_source = manager.Heat_Source.to_numpy()
        actual_q = fixture.HEATING[:, None] * vm * (p - p_old) / fixture.DT
        np.testing.assert_allclose(actual_source, actual_q, rtol=5e-8, atol=1e-3)
        owner_heat = (weight * actual_source).sum(axis=1) * fixture.DT
        compare(
            owner_heat,
            np.asarray(expected["generated_owner_heat_J"]),
            "owner_heat_J",
            "independent_owner_heat_per_step_absolute_J",
        )
        current_heat += float(owner_heat.sum())
        total = float(actual @ (capacity[levels] / 4.0))
        compare(
            total,
            expected["sensible_heat_J"],
            "total_heat_J",
            "independent_total_sensible_heat_absolute_J",
        )
        np.testing.assert_allclose(
            total,
            energy_initial + current_heat,
            rtol=0.0,
            atol=_BOUNDS["conditional_discrete_heat_conservation_absolute_J"],
        )
        np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual)
        np.testing.assert_allclose(
            manager.dTemperature.to_numpy(), actual - previous_temperature, atol=1e-12, rtol=0.0
        )
        np.testing.assert_array_equal(manager.T_GP.to_numpy(), manager.El_Temp.to_numpy())
        np.testing.assert_array_equal(manager.El_Temp0.to_numpy(), manager.El_Temp.to_numpy())
        p_old = p
        previous_temperature = actual
        trajectory.append(actual)
        owner_heat_history.append(owner_heat)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(strategy, "initialize", initialize_and_inspect)
        patch.setattr(strategy, "_advance", capture)
        manager.run()
    assert strategy.step_count == len(trajectory) == fixture.STEPS
    assert len(observations) == 3
    return observations, np.array(trajectory), np.array(owner_heat_history), errors


@pytest.mark.parametrize("reverse", [False, True])
def test_owner_initialization_drives_grouped_stress_heat_and_fourier(
    tmp_path, monkeypatch, record_property, reverse
):
    order = fixture.OWNERS[::-1] if reverse else fixture.OWNERS
    path, _ = _configure(tmp_path / "authored", order)
    manager = UnifiedSimManager(config_path=path)
    authored_initial = manager.Temperature.to_numpy()
    observations, trajectory, owner_heat, errors = _observe_five_steps(
        manager, monkeypatch, verify_setup_projection=True
    )
    record_property("step_observations", json.dumps(observations, sort_keys=True))
    record_property("independent_absolute_errors", json.dumps(errors, sort_keys=True))
    np.savez(
        tmp_path / "regional_coupled_reference.npz", temperature=trajectory, owner_heat=owner_heat
    )
    if reverse:
        return

    path, _ = _configure(tmp_path / "matched", order, authored=False)
    matched = UnifiedSimManager(config_path=path)
    matched.Temperature.from_numpy(authored_initial)
    matched.Temperature0.copy_from(matched.Temperature)
    comparator = _observe_five_steps(matched, monkeypatch, verify_setup_projection=False)
    assert observations == comparator[0]
    np.testing.assert_array_equal(trajectory, comparator[1])
    np.testing.assert_array_equal(owner_heat, comparator[2])
    record_property("matched_step_observations", json.dumps(comparator[0], sort_keys=True))

    accepted = fixture._state(manager)
    time = manager.strategy.time
    manager.strategy._step_count += 1
    thermal = manager.strategy._thermal_sub
    with monkeypatch.context() as patch:
        patch.setattr(thermal, "_maxiter", 1)
        with pytest.raises(RuntimeError, match=r"CG failed.*info=1, iterations=1"):
            manager.strategy._advance()
    assert manager.strategy.time == time
    for name, value in fixture._state(manager).items():
        np.testing.assert_array_equal(value, accepted[name], err_msg=name)
    retry = manager.strategy._advance()
    assert retry.converged and retry.time == pytest.approx(time + fixture.DT)
    matched.strategy._step_count += 1
    control_retry = matched.strategy._advance()
    assert control_retry.converged and control_retry.time == retry.time
    for name, value in fixture._state(manager).items():
        np.testing.assert_array_equal(value, fixture._state(matched)[name], err_msg=name)
    record_property("regional_same_time_retry", True)


def test_owner_initialization_survives_grouped_checkpoint_permutation(tmp_path, record_property):
    owners = [7, 101, 7]
    path, _ = _configure(tmp_path / "writer", fixture.OWNERS, owners=owners, steps=2)
    writer = UnifiedSimManager(config_path=path)
    writer.run()
    stored = fixture._state(writer)
    checkpoint = tmp_path / "writer/checkpoints"
    path, _ = _configure(
        tmp_path / "reader",
        fixture.OWNERS[::-1],
        owners=owners,
        steps=4,
        restart=checkpoint,
    )
    reader = UnifiedSimManager(config_path=path)
    assert not np.array_equal(writer.domain_manager.perm2orig, reader.domain_manager.perm2orig)
    reader.strategy.initialize()
    assert reader.strategy._checkpoint_load() == (1, pytest.approx(2 * fixture.DT), fixture.DT)
    for name, value in fixture._state(reader).items():
        np.testing.assert_array_equal(value, stored[name], err_msg=name)
    reader.run()
    assert reader.strategy.step_count == 4
    path, _ = _configure(tmp_path / "continuous", fixture.OWNERS, owners=owners, steps=4)
    continuous = UnifiedSimManager(config_path=path)
    continuous.run()
    expected = fixture._state(continuous)
    for name, value in fixture._state(reader).items():
        np.testing.assert_allclose(value, expected[name], rtol=1e-11, atol=1e-10, err_msg=name)
    record_property("writer_permutation", json.dumps(writer.domain_manager.perm2orig.tolist()))
    record_property("reader_permutation", json.dumps(reader.domain_manager.perm2orig.tolist()))


@pytest.mark.parametrize("cause", ["uncovered_displacement", "sequential"])
def test_owner_initialization_refuses_outside_checked_coupling_before_projection(
    tmp_path, monkeypatch, cause
):
    path, _ = _configure(tmp_path, fixture.OWNERS)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if cause == "uncovered_displacement":
        raw["boundary_conditions"]["dirichlet"] = [
            bc for bc in raw["boundary_conditions"]["dirichlet"] if bc["region"] != "z1"
        ]
        error = NotImplementedError
        message = "held displacement constraints covering all mechanical DOFs"
    else:
        raw["physics"]["thermal"]["coupling"] = "sequential"
        error = RuntimeError
        message = "Thermal.initial_temperature requires standalone Fourier or fully prescribed"
    path.write_text(yaml.safe_dump(raw))

    def unexpected(*args, **kwargs):
        raise AssertionError("owner temperature projection ran before binding validation")

    monkeypatch.setattr(ThermalIntegrator, "initialize_temperature_by_material", unexpected)
    with pytest.raises(error, match=message):
        UnifiedSimManager(config_path=path)
