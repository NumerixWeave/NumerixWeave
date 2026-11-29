"""Independent insulated-column references for fully active thermal domains."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
import yaml
from _helpers.thermal_steps import advance_thermal_step, observe_thermal_step
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.allocation.field_allocator import FieldAllocator
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")

OWNERS = (7, 101, 7)
PROPERTIES = {7: (2.0, 3.0, 2.0, 0.2), 101: (5.0, 7.0, 11.0, 0.07)}
INITIAL = np.array([290.0, 310.0, 295.0, 305.0])
COMMON_TAU = 0.2
CELLS_PER_LAYER = 4
COMMON_STEPS = 12
DT = 0.05
BETA = 0.25
GAMMA = 0.5


def _build_manager(tmp_path, scheme, permute, *, common_tau=None):
    common_mcv = common_tau is not None
    cells_per_layer = CELLS_PER_LAYER if common_mcv else 1
    owners = np.repeat(OWNERS, cells_per_layer)
    mesh = hex8_box((1, 1, len(owners)), (1.0, 1.0, 3.0), {})
    mesh_path = tmp_path / "column.inp"
    lines = ["*NODE"]
    lines.extend(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    for owner in (7, 101):
        lines.extend(
            (f"*ELSET, ELSET={owner}", ", ".join(map(str, np.flatnonzero(owners == owner) + 1)))
        )
    mesh_path.write_text("\n".join(lines) + "\n")

    materials = []
    card_order = (7, 101) if common_mcv and not permute else (101, 7)
    for owner in card_order:
        rho, cp, conductivity, tau = PROPERTIES[owner]
        thermal = {"specific_heat": cp, "conductivity": conductivity}
        if scheme == "implicit_mcv":
            thermal["tau_relaxation"] = common_tau if common_mcv else tau
        materials.append(
            {
                "id": owner,
                "regions": [owner],
                "type": "Elastic",
                "Elastic": {"E": 100.0, "nu": 0.25, "rho": rho},
                "Thermal": thermal,
            }
        )
    raw = {
        "name": f"dissimilar_{scheme}",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full", "dim": 3},
        "physics": {
            "mechanics": {"enabled": False},
            "thermal": {"enabled": True, "initial_temperature": 300.0},
        },
        "materials": materials,
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": (
                {
                    "total": DT * COMMON_STEPS,
                    "dt": DT,
                    "n_steps": COMMON_STEPS,
                    "cutback": {"enabled": False},
                }
                if common_mcv
                else {"total": DT * 5, "dt": DT}
            ),
            "thermal": {
                "type": scheme,
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1e-12,
                "maxiter": 100,
            },
        },
        "optimization": {
            "field_allocation": "global",
            "enable_permutation": permute,
            "enable_morton_sort": permute and not common_mcv,
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 10000, "fields": []},
        "restart": {"checkpoint_frequency": 0},
    }
    if scheme == "implicit_mcv":
        raw["allow_experimental"] = True  # implicit_mcv is experimental
    config_path = tmp_path / "case.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    return UnifiedSimManager(config_path=config_path), mesh_path


def _reference_matrices(owners=OWNERS, spacing=1.0):
    """Consistent 1D operators for a unit-area column with plane-uniform fields."""
    stiffness = np.zeros((len(owners) + 1, len(owners) + 1))
    capacity = np.zeros_like(stiffness)
    for element, owner in enumerate(owners):
        rho, cp, conductivity, _ = PROPERTIES[owner]
        section = np.s_[element : element + 2, element : element + 2]
        capacity[section] += rho * cp * spacing / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
        stiffness[section] += conductivity / spacing * np.array([[1.0, -1.0], [-1.0, 1.0]])
    return stiffness, capacity


@pytest.mark.parametrize("scheme", ["explicit"])
@pytest.mark.parametrize("permute", [False, True])
def test_dissimilar_transient_preserves_heat_and_trajectory(
    tmp_path, record_property, scheme, permute
):
    manager, _ = _build_manager(tmp_path, scheme, permute)
    coords = manager.position.to_numpy()
    levels = np.rint(coords[:, 2]).astype(int)
    elements = manager.ICON.to_numpy()
    original_element_ids = np.min(levels[elements], axis=1)
    permuted_owners = np.asarray(OWNERS)[original_element_ids]
    rows = manager.material.to_numpy()
    np.testing.assert_array_equal(
        np.array([101, 7])[rows], np.broadcast_to(permuted_owners[:, None], rows.shape)
    )

    stiffness, capacity = _reference_matrices()
    lumped = capacity.sum(axis=1)
    temperature = INITIAL.copy()
    manager.Temperature.from_numpy(temperature[levels])
    manager.Temperature0.from_numpy(temperature[levels])
    initial_heat = lumped @ temperature

    strategy = manager.strategy
    strategy.initialize()
    actual_history, reference_history, heat_history, observations = [], [], [], []
    for step in range(5):
        temperature -= DT * (stiffness @ temperature) / lumped

        if step >= 2:
            with observe_thermal_step() as counts:
                result = advance_thermal_step(strategy)
            observations.append(dict(counts))
        else:
            result = advance_thermal_step(strategy)
        assert (
            result.metadata["solver_diagnostics"]["thermal"]["analysis_type"] == "thermal_explicit"
        )
        actual = manager.Temperature.to_numpy()
        np.testing.assert_allclose(actual, temperature[levels], rtol=1e-11, atol=1e-10)
        np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual)
        actual_lumped = manager.Lumped_Capacity.to_numpy()
        np.testing.assert_allclose(actual_lumped, lumped[levels] / 4, rtol=1e-12)
        heat = actual_lumped @ actual
        np.testing.assert_allclose(heat, initial_heat, rtol=1e-12)
        actual_history.append(actual)
        reference_history.append(temperature.copy())
        heat_history.append(heat)

    assert np.max(np.abs(temperature - INITIAL)) > 0.5
    np.savez(
        tmp_path / "thermal_reference.npz",
        actual=actual_history,
        reference=reference_history,
        heat=heat_history,
        initial_heat=initial_heat,
        coordinates=coords,
        ownership=permuted_owners,
        capacity=capacity,
        stiffness=stiffness,
    )
    for key, value in {
        "scheme": scheme,
        "permute": permute,
        "step_observations": json.dumps(observations, sort_keys=True),
        "max_temperature_error": np.max(
            np.abs(np.asarray(actual_history) - np.asarray(reference_history)[:, levels])
        ),
        "max_heat_error": np.max(np.abs(np.asarray(heat_history) - initial_heat)),
    }.items():
        record_property(key, value)


def test_dissimilar_thermal_relaxation_is_refused(tmp_path, monkeypatch):
    def unexpected_allocation(*args, **kwargs):
        pytest.fail("Unequal active relaxation reached solution field allocation")

    monkeypatch.setattr(FieldAllocator, "allocate", unexpected_allocation)
    with pytest.raises(
        NotImplementedError, match=r"common Thermal\.tau_relaxation.*heat-flux/interface"
    ):
        _build_manager(tmp_path, "implicit_mcv", True)


@pytest.mark.parametrize("order", ["original", "reversed_permuted"])
def test_common_mcv_preserves_physical_heat_and_trajectory(tmp_path, record_property, order):
    permute = order == "reversed_permuted"
    manager, _ = _build_manager(tmp_path, "implicit_mcv", permute, common_tau=COMMON_TAU)
    owners = np.repeat(OWNERS, CELLS_PER_LAYER)
    coords = manager.position.to_numpy()
    levels = np.rint(coords[:, 2] * CELLS_PER_LAYER).astype(int)
    elements = manager.ICON.to_numpy()
    permuted_owners = owners[np.min(levels[elements], axis=1)]
    rows = manager.material.to_numpy()
    card_ids = np.array([card.id for card in manager.config.materials])
    np.testing.assert_array_equal(card_ids[manager.domain_manager.mat_id_orig], owners)
    expected_permutation = np.r_[0:4, 8:12, 4:8] if permute else np.arange(len(owners))
    np.testing.assert_array_equal(manager.domain_manager.perm2orig, expected_permutation)
    np.testing.assert_array_equal(
        card_ids[rows], np.broadcast_to(permuted_owners[:, None], rows.shape)
    )

    stiffness, capacity = _reference_matrices(owners, 1.0 / CELLS_PER_LAYER)
    relaxation = COMMON_TAU * capacity
    lumped = capacity.sum(axis=1)
    temperature = np.full(len(lumped), 300.0)
    temperature[CELLS_PER_LAYER // 2] += 20.0
    rate = np.zeros_like(temperature)
    acceleration = np.linalg.solve(relaxation, -stiffness @ temperature)
    np.testing.assert_allclose(lumped @ acceleration, 0.0, atol=1e-10)
    initial_heat = lumped @ temperature
    initial_state = np.stack((temperature, rate, acceleration))
    for field, values in zip(
        (
            manager.Temperature,
            manager.Temperature0,
            manager.Temperature_dot,
            manager.Temperature_ddot,
        ),
        (temperature, temperature, rate, acceleration),
        strict=True,
    ):
        field.from_numpy(values[levels])
    np.testing.assert_array_equal(manager.Heat_Source.to_numpy(), 0.0)

    dt = manager.config.solver.time.total / COMMON_STEPS
    effective = relaxation + GAMMA * dt * capacity + BETA * dt**2 * stiffness
    actual_history, reference_history, heat_history, observations = [], [], [], []
    strategy = manager.strategy
    advance = strategy._advance

    def observe_advance():
        nonlocal temperature, rate, acceleration
        step = len(actual_history)
        if step >= 2:
            with observe_thermal_step() as counts:
                result = advance()
            observations.append(dict(counts))
        else:
            result = advance()
        assert result.converged
        assert result.time == pytest.approx((step + 1) * dt)
        assert (
            result.metadata["solver_diagnostics"]["thermal"]["analysis_type"]
            == "thermal_implicit_mcv"
        )

        predictor = temperature + dt * rate + (0.5 - BETA) * dt**2 * acceleration
        rate_predictor = rate + (1 - GAMMA) * dt * acceleration
        acceleration = np.linalg.solve(
            effective, -stiffness @ predictor - capacity @ rate_predictor
        )
        temperature = predictor + BETA * dt**2 * acceleration
        rate = rate_predictor + GAMMA * dt * acceleration

        actual = np.stack(
            (
                manager.Temperature.to_numpy(),
                manager.Temperature_dot.to_numpy(),
                manager.Temperature_ddot.to_numpy(),
            )
        )
        reference = np.stack((temperature, rate, acceleration))
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, reference[:, levels], rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(manager.Temperature0.to_numpy(), actual[0])
        actual_lumped = manager.Lumped_Capacity.to_numpy()
        np.testing.assert_allclose(actual_lumped, lumped[levels] / 4, rtol=1e-12)
        heat = actual_lumped @ actual[0]
        np.testing.assert_allclose(heat, initial_heat, rtol=1e-12)
        actual_history.append(actual)
        reference_history.append(reference)
        heat_history.append(heat)
        return result

    strategy._advance = observe_advance
    manager.run()
    assert len(actual_history) == COMMON_STEPS
    mtau_rows = np.zeros(len(coords))
    np.add.at(mtau_rows, elements.ravel(), manager.M_tau_thermal.to_numpy().sum(axis=2).ravel())
    np.testing.assert_allclose(mtau_rows, relaxation.sum(axis=1)[levels] / 4, rtol=1e-12)
    assert np.max(np.abs(temperature[CELLS_PER_LAYER + 1 : 2 * CELLS_PER_LAYER] - 300.0)) > 0.1

    seed_path = tmp_path / "thermal_initial_state.npy"
    np.save(seed_path, initial_state)
    np.savez(
        tmp_path / "thermal_reference.npz",
        actual=actual_history,
        reference=reference_history,
        heat=heat_history,
        initial_heat=initial_heat,
        coordinates=coords,
        ownership=permuted_owners,
        capacity=capacity,
        relaxation=relaxation,
        stiffness=stiffness,
    )
    errors = np.max(
        np.abs(np.asarray(actual_history) - np.asarray(reference_history)[:, :, levels]),
        axis=(0, 2),
    )
    for key, value in {
        "initial_state_sha256": hashlib.sha256(seed_path.read_bytes()).hexdigest(),
        "order": order,
        "step_observations": json.dumps(observations, sort_keys=True),
        "max_temperature_error": errors[0],
        "max_temperature_rate_error": errors[1],
        "max_temperature_acceleration_error": errors[2],
        "max_physical_heat_error": np.max(np.abs(np.asarray(heat_history) - initial_heat)),
    }.items():
        record_property(key, value)
