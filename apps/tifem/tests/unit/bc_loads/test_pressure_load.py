"""``PressureLoad`` / ``hex8_boundary_faces``: follower pressure on HEX8 boundary faces.

The nodal forces of a uniform pressure sum to ``-p`` times the (current) area vector of the
loaded surface, split equally over a flat rectangle's corners; the faces come out ordered
outward whatever the element orientation, and only boundary faces in the node set are loaded.
Bound to an erosion latch, the load drops the face of a deleted element.
"""

import numpy as np
import pytest
import taichi as ti

from tifem.bc_loads import PressureLoad, hex8_boundary_faces
from tifem.bc_loads.pressure import hex8_face_owners

# Unit-cube HEX8, bottom counter-clockwise then top.
_CUBE = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float64,
)


class _Sim:
    def __init__(self, xyz, u=None):
        n = xyz.shape[0]
        self.position = ti.Vector.field(3, ti.f64, shape=n)
        self.Displacement = ti.Vector.field(3, ti.f64, shape=n)
        self.position.from_numpy(xyz)
        self.Displacement.from_numpy(np.zeros_like(xyz) if u is None else u)


def _force(load, sim, n):
    out = ti.Vector.field(3, ti.f64, shape=n)
    load.assemble_fext(sim, out, add=False)
    return out.to_numpy()


@pytest.mark.parametrize("inverted", [False, True])
def test_top_face_of_a_cube_is_found_outward(inverted):
    conn = np.arange(8)[None, :]
    if inverted:  # mirrored node order: negative Jacobian, the face order must flip back
        conn = conn[:, [4, 5, 6, 7, 0, 1, 2, 3]]
    faces = hex8_boundary_faces(conn, _CUBE, np.array([4, 5, 6, 7]))
    assert faces.shape == (1, 4)
    p = _CUBE[faces[0]]
    assert np.cross(p[2] - p[0], p[3] - p[1])[2] > 0.0


def test_uniform_pressure_on_a_flat_face():
    conn = np.arange(8)[None, :]
    faces = hex8_boundary_faces(conn, _CUBE, np.array([4, 5, 6, 7]))
    load = PressureLoad(faces, lambda t: 2.0e9 * t)
    assert load.set_time(0.5) == 1.0e9
    f = _force(load, _Sim(_CUBE), 8)
    np.testing.assert_allclose(f[4:, 2], -0.25e9, rtol=1e-12)  # -p A / 4 per corner
    np.testing.assert_allclose(f[:4], 0.0, atol=1e-6)
    np.testing.assert_allclose(f[4:, :2], 0.0, atol=1e-6)


def test_follower_load_uses_the_current_configuration():
    """Stretching the face doubles its area; tilting it turns the force with the normal."""
    conn = np.arange(8)[None, :]
    faces = hex8_boundary_faces(conn, _CUBE, np.array([4, 5, 6, 7]))
    load = PressureLoad(faces, lambda t: 1.0e6)
    u = np.zeros_like(_CUBE)
    u[:, 0] = _CUBE[:, 0]  # x stretch 2
    total = _force(load, _Sim(_CUBE, u), 8).sum(axis=0)
    np.testing.assert_allclose(total, [0.0, 0.0, -2.0e6], rtol=1e-12, atol=1e-6)
    u = np.zeros_like(_CUBE)
    u[:, 2] = _CUBE[:, 0] * _CUBE[:, 2]  # top face rises with x: normal (-1, 0, 1)/sqrt 2
    total = _force(load, _Sim(_CUBE, u), 8).sum(axis=0)
    np.testing.assert_allclose(total, [1.0e6, 0.0, -1.0e6], rtol=1e-12, atol=1e-6)


def test_internal_faces_are_not_loaded():
    """Two stacked cubes: the shared z = 1 face is interior even though its nodes are in the set."""
    xyz = np.vstack([_CUBE, _CUBE[4:] + np.array([0.0, 0.0, 1.0])])
    conn = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9, 10, 11]])
    faces = hex8_boundary_faces(conn, xyz, np.arange(4, 12))
    # the top face (z = 2) and the four side faces of the upper cube, not the shared one
    assert faces.shape[0] == 5
    assert not any(set(f) == {4, 5, 6, 7} for f in faces.tolist())
    with pytest.raises(ValueError, match="no boundary HEX8 face"):
        hex8_boundary_faces(conn, xyz, np.array([4, 5, 6]))


def test_subtract_from_internal_force_is_minus_fext():
    conn = np.arange(8)[None, :]
    faces = hex8_boundary_faces(conn, _CUBE, np.array([4, 5, 6, 7]))
    load = PressureLoad(faces, lambda t: 3.0e6)
    sim = _Sim(_CUBE)
    force = ti.Vector.field(3, ti.f64, shape=8)
    load.subtract_from_internal_force(sim, force)
    np.testing.assert_allclose(force.to_numpy(), -_force(load, sim, 8), rtol=1e-12)


# Two cubes side by side along x.
_PAIR = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)], dtype=np.float64)
_PAIR_CONN = np.array([[0, 1, 4, 3, 6, 7, 10, 9], [1, 2, 5, 4, 7, 8, 11, 10]])


def test_every_boundary_face_knows_its_element():
    faces = hex8_boundary_faces(_PAIR_CONN, _PAIR, np.arange(12))
    owners = hex8_face_owners(_PAIR_CONN, faces)
    assert len(faces) == 10
    assert np.bincount(owners).tolist() == [5, 5]
    for face, owner in zip(faces, owners, strict=True):
        assert np.isin(face, _PAIR_CONN[owner]).all()


def test_a_face_of_two_elements_or_of_none_has_no_owner():
    for quad in ([1, 4, 10, 7], [0, 1, 4, 9]):
        with pytest.raises(ValueError, match="exactly one HEX8 element"):
            hex8_face_owners(_PAIR_CONN, np.array([quad]))


def test_the_load_on_a_face_ends_when_the_latch_of_its_element_says_deleted():
    top = np.flatnonzero(_PAIR[:, 2] == 1.0)
    faces = hex8_boundary_faces(_PAIR_CONN, _PAIR, top)
    sim = _Sim(_PAIR)
    latch = ti.field(ti.i8, shape=2)
    owners = hex8_face_owners(_PAIR_CONN, faces)
    # (latch of the two elements, first deleted value) -> loaded elements
    for state, deleted_from, loaded in (
        ([0, 0], 1, [0, 1]),
        ([0, 1], 1, [0]),
        ([0, 1], 2, [0, 1]),  # compression_only: 1 is pressure-only and stays loaded
        ([2, 1], 2, [1]),
        ([1, 1], 1, []),
    ):
        load = PressureLoad(faces, lambda t: 4.0, owners=owners)
        load.end_with_element(latch, deleted_from)
        latch.from_numpy(np.array(state, dtype=np.int8))
        expected = np.zeros((12, 3))
        for element in loaded:
            expected[np.intersect1d(_PAIR_CONN[element], top), 2] -= 1.0  # -p A / 4
        np.testing.assert_allclose(_force(load, sim, 12), expected, atol=1e-14)


def test_a_load_without_owners_cannot_follow_an_erosion_latch():
    faces = hex8_boundary_faces(_PAIR_CONN, _PAIR, np.arange(6, 12))
    with pytest.raises(ValueError, match="does not know the elements"):
        PressureLoad(faces, lambda t: 1.0).end_with_element(ti.field(ti.i8, shape=2), 1)
