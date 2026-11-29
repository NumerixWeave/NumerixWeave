"""HEX20 erosion topology, state synchronization and persistent pressure storage."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

from tifem.bc_loads._contact_surface import _HEX20_FACES, Hex20ContactSurface
from tifem.bc_loads.contact import Quad8FaceMass, RigidWallContact, quad8_face_quadrature


class ArrayField:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float).copy()

    def to_numpy(self):
        return self.values.copy()

    def from_numpy(self, values):
        self.values[:] = values


@pytest.fixture
def column():
    # Two conforming unit HEX20 cells, stacked along z; independent mesh construction.
    corners = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=float,
    )
    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    ref = np.vstack([corners, [(corners[a] + corners[b]) / 2 for a, b in edges]])
    points, lookup, conn = [], {}, []
    for z in [0, 1]:
        element = []
        for point in ref + np.array([0, 0, z]):
            key = tuple(point)
            if key not in lookup:
                lookup[key] = len(points)
                points.append(point)
            element.append(lookup[key])
        conn.append(element)
    return np.array(points), np.array(conn)


def wall(column, **kwargs):
    xyz, conn = column
    face = conn[0, _HEX20_FACES[4]][None]
    sim = SimpleNamespace(
        position=ArrayField(xyz),
        Displacement=ArrayField(np.zeros_like(xyz)),
        Velocity=ArrayField(np.full_like(xyz, -2)),
        Acceleration=ArrayField(np.zeros_like(xyz)),
        Mass=ArrayField(np.ones(len(xyz))),
    )
    contact = RigidWallContact(np.unique(face), 2, 1, quad8_faces=face, xyz=xyz, **kwargs)
    contact.activate(sim)
    return contact, sim


def refresh(contact, sim, conn, state, pressure_only=False):
    contact.refresh_after_erosion(
        connectivity=conn, erosion_state=np.array(state), sim=sim, pressure_only=pressure_only
    )


@pytest.mark.parametrize("pressure_only", [False, True])
def test_exposure_and_pressure_only(column, pressure_only):
    xyz, conn = column
    surface = Hex20ContactSurface(conn)
    assert len(surface.exposed(np.array([0, 0]))) == 10
    state = np.array([1, 0])
    faces = surface.wall_faces(state, xyz, 2, 1, pressure_only=pressure_only)
    np.testing.assert_array_equal(faces, conn[0 if pressure_only else 1, _HEX20_FACES[4]][None])
    faces = surface.wall_faces(np.array([2, 0]), xyz, 2, 1, pressure_only=pressure_only)
    np.testing.assert_array_equal(faces, conn[1, _HEX20_FACES[4]][None])
    assert len(surface.exposed(np.array([2, 2]))) == 0


def test_nonmanifold_rejected(column):
    _, conn = column
    with pytest.raises(ValueError, match="Nonmanifold"):
        Hex20ContactSurface(np.repeat(conn[:1], 3, axis=0))


def test_new_face_gap_mass_hold_and_release(column):
    xyz, conn = column
    contact, sim = wall(column)
    op = contact._face_op
    before = sim.Velocity.to_numpy()
    sim.Mass.from_numpy(np.full(len(xyz), 0.4))
    refresh(contact, sim, conn, [2, 0])
    np.testing.assert_array_equal(contact.quad8_faces, conn[1, _HEX20_FACES[4]][None])
    np.testing.assert_array_equal(sim.Velocity.to_numpy(), before)
    assert not contact.touching.any()
    assert contact.wall_plane == 0
    assert contact._face_op is op
    np.testing.assert_allclose(contact._face_mass, 0.4)
    u = sim.Displacement.to_numpy()
    u[contact.nodes, 2] = -1.1  # close the one-unit gap, including predictor penetration
    sim.Displacement.from_numpy(u)
    contact.project_displacement(sim.Displacement)
    np.testing.assert_allclose(contact.gap(sim.Displacement.to_numpy()), 0, atol=1e-15)
    assert contact.touching.all()
    # Uniform compressive impulse density has negative corner impulses. All 8 must hold.
    for pressure in [3.5, -3.5]:
        v = sim.Velocity.to_numpy()
        impulse = pressure * contact.face_area
        v[contact.nodes[contact.face_nodes], 2] = -impulse / 0.4
        sim.Velocity.from_numpy(v)
        contact.enforce_velocity(sim.Velocity, sim.Acceleration)
        np.testing.assert_allclose(contact.pressure_impulse, pressure, rtol=1e-12)
        assert contact.face_resultant[0] == pytest.approx(pressure)
        mids = contact.nodes[contact.face_nodes][contact.face_area > 0]
        if pressure > 0:
            np.testing.assert_array_equal(sim.Velocity.to_numpy()[contact.nodes, 2], 0)
        else:
            assert np.all(sim.Velocity.to_numpy()[mids, 2] > 0)


def test_mass_changes_without_topology_and_without_refresh(column):
    contact, sim = wall(column)
    op, solve = contact._face_op, contact._face_solve
    refresh(contact, sim, column[1], [1, 0], pressure_only=True)
    assert contact.topology_version == 0 and contact._face_solve == solve
    sim.Mass.from_numpy(np.full(len(column[0]), 0.25))
    contact.invalidate_mass()
    vn = -2 * contact.face_area / 0.25
    contact._compressive_on_faces(vn)
    np.testing.assert_allclose(contact.pressure_impulse, 2, atol=1e-12)
    assert contact._face_op is op


def test_cached_face_mass_is_used_until_invalidated(column):
    contact, sim = wall(column)
    sim.Mass.from_numpy(np.full(len(column[0]), 0.25))
    vn = -2 * contact.face_area / 0.25
    contact._compressive_on_faces(vn)
    # The wall still holds the mass of activation (1.0), not the rewritten 0.25.
    np.testing.assert_allclose(contact.pressure_impulse, 2 / 0.25, atol=1e-12)
    contact.invalidate_mass()
    contact._compressive_on_faces(vn)
    np.testing.assert_allclose(contact.pressure_impulse, 2, atol=1e-12)


def test_set_state_drops_cached_mass(column):
    contact, _ = wall(column)
    contact.set_state(contact.get_state())
    assert contact._face_mass is None
    contact._compressive_on_faces(np.zeros(contact.face_nodes.shape[0]))
    np.testing.assert_array_equal(contact._face_mass, 1.0)


def test_invalidate_mass_is_a_noop_without_faces():
    contact = RigidWallContact(np.arange(3), 2, 1)
    contact.invalidate_mass()
    assert contact._face_mass is None


def test_pressure_steps_do_not_download_mass(column):
    xyz, _ = column
    contact, sim = wall(column)
    downloads = []
    to_numpy = sim.Mass.to_numpy
    sim.Mass.to_numpy = lambda: downloads.append(1) or to_numpy()
    for _ in range(5):
        contact.enforce_velocity(sim.Velocity, sim.Acceleration)
        # The nodes sit at rest on the wall, so the face solve runs every step.
        assert contact.pressure_impulse is not None
    assert downloads == []
    sim.Mass.from_numpy(np.full(len(xyz), 0.4))
    contact.invalidate_mass()
    for _ in range(5):
        contact.enforce_velocity(sim.Velocity, sim.Acceleration)
        assert contact.pressure_impulse is not None
    assert len(downloads) == 1
    np.testing.assert_allclose(contact._face_mass, 0.4)


def reference(local, da, shape, n):
    matrix = np.einsum("fq,qa,qb->fab", da, shape, shape)
    return csc_matrix(
        (matrix.ravel(), (np.repeat(local, 8, axis=1).ravel(), np.tile(local, (1, 8)).ravel())),
        shape=(n, n),
    )


def test_repacked_padding_storage_and_overflow(column):
    xyz, conn = column
    faces = conn[:, _HEX20_FACES[4]]
    nodes = np.unique(faces)
    local, da, shape, _ = quad8_face_quadrature(faces, xyz, nodes)
    op = Quad8FaceMass(local, da, shape, len(nodes), face_capacity=3, node_capacity=24)
    storage = {key: value for key, value in vars(op).items() if hasattr(value, "snode")}
    solver = op._solver
    rng = np.random.default_rng(9)
    import taichi as ti

    runtime = ti.lang.impl.get_runtime()
    for i in range(300):
        current = faces[:1] if i % 2 else faces
        ids = np.unique(current)
        local, da, shape, area = quad8_face_quadrature(current, xyz, ids)
        op.update_topology(local, da, shape, len(ids))
        np.testing.assert_array_equal(op.x.to_numpy(), 0)
        rhs = rng.normal(size=len(ids))
        pressure = op.solve(rhs)
        expected = splu(reference(local, da, shape, len(ids))).solve(rhs)
        np.testing.assert_allclose(pressure, expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            (area * pressure[local]).sum(1), (area * expected[local]).sum(1), rtol=1e-10, atol=1e-10
        )
        if i == 2:
            trees = runtime.prog.get_snode_tree_size()
            compiled = runtime.get_num_compiled_functions()
        elif i > 2:
            assert runtime.prog.get_snode_tree_size() == trees
            assert runtime.get_num_compiled_functions() == compiled
        assert np.all(op.diag.to_numpy() > 0)
        np.testing.assert_array_equal(op.x.to_numpy()[len(ids) :], 0)
    assert all(getattr(op, key) is value for key, value in storage.items())
    assert op._solver is solver
    with pytest.raises(ValueError, match="capacity exceeded"):
        op.update_topology(np.tile(local, (4, 1)), np.tile(da, (4, 1)), shape, len(ids))
    op.update_topology(np.empty((0, 8), dtype=int), np.empty((0, 9)), shape, 0)
    assert op.solve(np.array([])).size == 0
    assert np.all(op.diag.to_numpy() > 0)


def test_all_deleted_and_reintroduced_same_workspace(column):
    contact, sim = wall(column)
    op = contact._face_op
    refresh(contact, sim, column[1], [2, 2])
    assert contact.nodes.size == 0 and contact._face_solve is None
    contact.enforce_velocity(sim.Velocity, sim.Acceleration)
    refresh(contact, sim, column[1], [2, 0])
    assert contact._face_op is op
    assert contact.face_backend == "pcg"


def test_overflow_falls_back_without_allocating(column):
    xyz, conn = column
    contact, sim = wall(column)
    op = contact._face_op
    # A second disconnected column exposes two bottom faces instead of one.
    shifted = xyz + np.array([3, 0, 0])
    conn2 = np.vstack([conn, conn + len(xyz)])
    sim.position = ArrayField(np.vstack([xyz, shifted]))
    sim.Displacement = ArrayField(np.zeros((2 * len(xyz), 3)))
    sim.Mass = ArrayField(np.ones(2 * len(xyz)))
    refresh(contact, sim, conn2, [0, 0, 0, 0])
    assert contact.face_backend == "scipy" and contact._face_op is op
    assert len(contact.quad8_faces) == 2
    np.testing.assert_allclose(contact._face_solve(3 * contact.face_area), 3, atol=1e-12)
    solve = contact._face_solve
    refresh(contact, sim, conn2, [0, 0, 1, 0], pressure_only=True)
    assert contact._face_solve == solve


def test_remote_deletion_preserves_factorization_and_surviving_state(column):
    contact, sim = wall(column)
    solve = contact._face_solve
    contact.touching[0] = False
    contact.pressure_impulse = np.ones(8)
    pressure = contact.pressure_impulse
    refresh(contact, sim, column[1], [0, 2])
    assert contact.topology_version == 0
    assert contact._face_solve == solve and contact.pressure_impulse is pressure
    assert not contact.touching[0]


def test_wall_classification_uses_deformed_geometry_and_normal_sign(column):
    xyz, conn = column
    # Rotate the column so its former +z face now points toward a wall with inward -x.
    geometry = xyz[:, [2, 1, 0]].copy()
    surface = Hex20ContactSurface(conn)
    faces = surface.wall_faces(np.array([0, 0]), geometry, 0, -1)
    np.testing.assert_array_equal(faces, conn[1, _HEX20_FACES[5]][None])
    assert len(np.unique(np.sort(faces, axis=1), axis=0)) == len(faces)


def test_pressure_only_wall_is_replaced_only_on_deletion(column):
    contact, sim = wall(column)
    original = contact.quad8_faces.copy()
    refresh(contact, sim, column[1], [1, 0], pressure_only=True)
    np.testing.assert_array_equal(contact.quad8_faces, original)
    assert contact.topology_version == 0
    before = sim.Velocity.to_numpy()
    refresh(contact, sim, column[1], [2, 0], pressure_only=True)
    np.testing.assert_array_equal(contact.quad8_faces, column[1][1, _HEX20_FACES[4]][None])
    assert contact.topology_version == 1
    np.testing.assert_array_equal(sim.Velocity.to_numpy(), before)


def test_failed_host_factorization_keeps_previous_contact_state(column, monkeypatch):
    from scipy.sparse import linalg

    xyz, conn = column
    contact, sim = wall(column)
    old_nodes, old_wall, old_faces = contact.nodes, contact.wall, contact.quad8_faces
    old_solve = contact._face_solve
    sim.position = ArrayField(np.vstack([xyz, xyz + np.array([3, 0, 0])]))
    sim.Displacement = ArrayField(np.zeros((2 * len(xyz), 3)))
    sim.Mass = ArrayField(np.ones(2 * len(xyz)))

    def fail(_matrix):
        raise RuntimeError("factorization failed")

    monkeypatch.setattr(linalg, "splu", fail)
    with pytest.raises(RuntimeError, match="factorization failed"):
        refresh(contact, sim, np.vstack([conn, conn + len(xyz)]), [0, 0, 0, 0])
    assert contact.nodes is old_nodes and contact.wall is old_wall
    assert contact.quad8_faces is old_faces and contact._face_solve == old_solve
    assert contact.topology_version == 0
