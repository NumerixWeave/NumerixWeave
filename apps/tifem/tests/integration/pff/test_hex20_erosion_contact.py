"""Two-element HEX20 impact: surface handoff through the real erosion/energy driver."""

import meshio
import numpy as np
from _helpers.erosion_bar import config, damage_element_nodes, hex20_column, manager, run_steps

from tifem.bc_loads._contact_surface import _HEX20_FACES


def test_hex20_eroded_layer_hands_contact_to_survivor(tmp_path):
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
    mgr = manager(raw, None, tmp_path, threads=2)
    strategy = mgr.strategy
    strategy.initialize()
    sim = strategy._get_sim()
    (contact,) = strategy._get_contacts()
    step = 0
    while not contact.active and step < 100:
        run_steps(strategy, step, 1)
        step += 1
    assert contact.active
    conn = sim.ICON.to_numpy()
    np.testing.assert_array_equal(contact.quad8_faces, conn[0, _HEX20_FACES[4]][None])
    op, plane = contact._face_op, contact.wall_plane
    old_mass = sim.Mass.to_numpy()
    damage_element_nodes(sim, [0])
    run_steps(strategy, step, 1)
    step += 1
    assert strategy._erosion.mech.erosion_mask().tolist() == [True, False]
    np.testing.assert_array_equal(contact.quad8_faces, conn[1, _HEX20_FACES[4]][None])
    assert contact._face_op is op and contact.wall_plane == plane
    ids = contact.nodes[contact.face_nodes]
    assert np.all(sim.Mass.to_numpy()[ids] < old_mass[ids]), (
        ids,
        old_mass[ids],
        sim.Mass.to_numpy()[ids],
        conn,
        sim.position.to_numpy()[ids],
    )
    np.testing.assert_array_equal(contact._face_mass, sim.Mass.to_numpy()[ids])
    assert not contact.touching.any(), (
        contact.wall_plane,
        contact.gap(sim.Displacement.to_numpy()),
        contact.touching,
        sim.position.to_numpy()[ids],
    )
    touched = released = False
    for k in range(step, step + 3000):
        run_steps(strategy, k, 1)
        touched |= bool(contact.touching.any())
        released |= touched and not contact.touching.any()
        assert np.min(contact.gap(sim.Displacement.to_numpy())) >= -1e-12
        if released or strategy._time >= 8e-6:
            break
    assert touched and released, (
        strategy._time,
        contact.gap(sim.Displacement.to_numpy()),
        sim.Velocity.to_numpy()[contact.nodes, 2],
    )
    energy = strategy._erosion.energies()
    ke0 = strategy._erosion.KE0
    assert energy["E_wall"] > 0
    assert abs(energy["balance"]) < 1e-10 * ke0, energy
    assert abs(energy["E_kin_other"]) < 1e-10 * ke0
