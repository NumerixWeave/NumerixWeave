"""Dissimilar fully active thermal domains against independent one-dimensional assembly."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")


@pytest.mark.parametrize("first,permute", [(7, False), (101, True)])
def test_dissimilar_fourier_domains_preserve_heat_and_transient(
    tmp_path, record_property, first, permute
):
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {})
    mesh_path = tmp_path / "column.inp"
    lines = ["*NODE"]
    lines.extend(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    lines.extend(("*ELSET, ELSET=7", "1, 3", "*ELSET, ELSET=101", "2"))
    mesh_path.write_text("\n".join(lines) + "\n")
    cards = {
        7: {
            "id": 7,
            "regions": [7],
            "type": "Elastic",
            "Elastic": {"E": 100.0, "nu": 0.25, "rho": 2.0},
            "Thermal": {"specific_heat": 3.0, "conductivity": 2.0},
        },
        101: {
            "id": 101,
            "regions": [101],
            "type": "Elastic",
            "Elastic": {"E": 100.0, "nu": 0.25, "rho": 5.0},
            "Thermal": {"specific_heat": 7.0, "conductivity": 11.0},
        },
    }
    dt, steps = 0.05, 3
    raw = {
        "name": "dissimilar_fourier",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {"enabled": False},
            "thermal": {"enabled": True, "initial_temperature": 300.0},
        },
        "materials": [cards[first], cards[101 if first == 7 else 7]],
        "boundary_conditions": {"dirichlet": []},
        "solver": {
            "time": {"total": dt * steps, "dt": dt},
            "thermal": {
                "type": "implicit",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1e-12,
                "maxiter": 100,
            },
        },
        "optimization": {
            "field_allocation": "global",
            "enable_permutation": permute,
            "enable_morton_sort": permute,
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "frequency": 10000,
            "format": "npz",
            "fields": ["temperature"],
        },
    }
    config_path = tmp_path / "case.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    config = SimConfig(**yaml.safe_load(config_path.read_text(encoding="utf-8")))
    manager = UnifiedSimManager(config=config)
    operator = manager.components.fe_operators["thermal"]
    sim = operator.sim
    owner_rows = [0, 1, 0] if first == 7 else [1, 0, 1]
    np.testing.assert_array_equal(
        sim.material.to_numpy(), np.repeat(np.array(owner_rows)[:, None], 8, axis=1)
    )
    assert sim.material.to_numpy().dtype == np.int32
    coordinates = sim.position.to_numpy()
    levels = np.rint(coordinates[:, 2]).astype(int)
    initial = np.array([290.0, 310.0, 295.0, 305.0])
    sim.Temperature.from_numpy(initial[levels])
    sim.Temperature0.from_numpy(initial[levels])

    # Unit area and length give each end half the element's heat capacity.
    stiffness = np.zeros((4, 4))
    capacity = np.zeros(4)
    for element, (conductivity, rho_cp) in enumerate(((2.0, 6.0), (11.0, 35.0), (2.0, 6.0))):
        sl = np.s_[element : element + 2]
        stiffness[sl, sl] += conductivity * np.array([[1.0, -1.0], [-1.0, 1.0]])
        capacity[sl] += rho_cp / 2.0
    reference = initial.copy()
    for _ in range(steps):
        reference = np.linalg.solve(np.diag(capacity) + dt * stiffness, capacity * reference)

    manager.run()
    actual = sim.Temperature.to_numpy()
    np.savez(
        tmp_path / "thermal_reference.npz",
        actual=actual,
        reference=reference,
        coordinates=coordinates,
        capacity=sim.Lumped_Capacity.to_numpy(),
        material=sim.material.to_numpy(),
        conductivity=sim.Constit_Thermal.conductivity.to_numpy(),
        heat_capacity=sim.Constit_Thermal.heat_capacity.to_numpy(),
        steps=manager.strategy._step_count,
        archived=sim.Temperature0.to_numpy(),
    )
    np.testing.assert_allclose(actual, reference[levels], rtol=1e-10, atol=1e-12)
    actual_capacity = sim.Lumped_Capacity.to_numpy()
    np.testing.assert_allclose(actual_capacity, capacity[levels] / 4.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual_capacity @ actual, capacity @ initial, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sim.Temperature0.to_numpy(), actual, rtol=1e-10, atol=1e-12)
    assert manager.strategy._step_count == steps
    record_property("reference", "independent 1D lumped-capacity backward Euler, insulated ends")
    record_property("rtol", "1e-10")
    record_property("atol", "1e-12")
