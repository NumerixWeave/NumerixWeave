"""The HEX20 wall re-reads sim.Mass only after the erosion driver changes it."""

import sys

import meshio
import numpy as np
from _helpers.erosion_bar import config, damage_element_nodes, hex20_column, manager, run_steps

import tifem.bc_loads.contact as contact_module


def test_wall_downloads_mass_once_per_erosion(tmp_path):
    path = hex20_column(tmp_path / "column.inp", 2)
    mesh = meshio.read(path)
    mesh.point_sets["impact_face"] = np.flatnonzero(mesh.points[:, 2] == 0)
    meshio.write(path, mesh, file_format="abaqus")
    raw = config("hex20", path, {"enabled": True, "field": "spall"})
    raw["boundary_conditions"] = {
        "initial_velocity": [{"region": "all", "components": ["z"], "value": -200.0}],
        "dirichlet": [
            {
                "field": "velocity",
                "region": "impact_face",
                "components": ["z"],
                "value": {
                    "type": "cosine_ramp",
                    "start": -200.0,
                    "end": 0.0,
                    "t_start": 0.0,
                    "t_end": 0.02e-6,
                },
                "after_ramp": "contact",
            }
        ],
    }
    strategy = manager(raw, None, tmp_path, threads=2).strategy
    strategy.initialize()
    sim = strategy._get_sim()
    (contact,) = strategy._get_contacts()
    step = 0
    while not contact.active and step < 100:
        run_steps(strategy, step, 1)
        step += 1
    assert contact.active and contact.face_nodes is not None

    # Count only the downloads issued by the wall; the driver reads the mass itself.
    wall_downloads = []
    to_numpy = sim.Mass.to_numpy

    def counted():
        if sys._getframe(1).f_code.co_filename == contact_module.__file__:
            wall_downloads.append(1)
        return to_numpy()

    sim.Mass.to_numpy = counted
    pressure_steps = 0
    for _ in range(5):
        run_steps(strategy, step, 1)
        step += 1
        pressure_steps += contact.pressure_impulse is not None
    assert wall_downloads == []

    old_mass = to_numpy()
    damage_element_nodes(sim, [0])
    run_steps(strategy, step, 1)
    step += 1
    assert strategy._erosion.mech.erosion_mask().tolist() == [True, False]
    ids = contact.nodes[contact.face_nodes]
    assert np.all(to_numpy()[ids] < old_mass[ids])
    assert len(wall_downloads) == 1
    np.testing.assert_array_equal(contact._face_mass, to_numpy()[ids])

    for k in range(step, step + 200):
        run_steps(strategy, k, 1)
        pressure_steps += contact.pressure_impulse is not None
    assert len(wall_downloads) == 1
    assert pressure_steps > 0, "the face pressure solve never ran"
