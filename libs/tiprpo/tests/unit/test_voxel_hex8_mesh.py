"""Voxel HEX8 mesh writer: numbering, Jacobian sign, boundary sets and the meshio round trip."""

from __future__ import annotations

import numpy as np
import pytest

from tiprpo.pre.mesh.voxel_hex8 import (
    BOUNDARY_SET_AXES,
    voxel_hex8_mesh,
    write_voxel_hex8_mesh,
)

SHAPE = (4, 3, 2)
SPACING = (0.5, 1.25, 2.0)

# d(N_a)/d(xi) of the trilinear HEX8 at the element centre, corner signs in connectivity order.
_XI = np.array(
    [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ],
    dtype=np.float64,
)


def _labels():
    rng = np.random.default_rng(7)
    return rng.integers(0, 3, size=SHAPE)


def _mesh():
    return voxel_hex8_mesh(_labels(), SPACING, origin=(1.0, -2.0, 0.5))


def test_counts_numbering_and_regions():
    labels = _labels()
    mesh = voxel_hex8_mesh(labels, SPACING, origin=(1.0, -2.0, 0.5))
    nx, ny, nz = SHAPE
    assert mesh.n_elem == nx * ny * nz
    assert mesh.n_nodes == (nx + 1) * (ny + 1) * (nz + 1)
    assert all(len(set(row)) == 8 for row in mesh.cells.tolist())
    # Element e = ix + nx * (iy + ny * iz) sits at block (ix, iy, iz) and carries its label.
    centroids = mesh.points[mesh.cells].mean(axis=1)
    for e in (0, 5, mesh.n_elem - 1):
        ix, iy, iz = e % nx, (e // nx) % ny, e // (nx * ny)
        expect = np.array([1.0, -2.0, 0.5]) + (np.array([ix, iy, iz]) + 0.5) * SPACING
        np.testing.assert_allclose(centroids[e], expect, rtol=0, atol=1e-14)
        assert mesh.mat_id[e] == labels[ix, iy, iz]
    np.testing.assert_array_equal(mesh.mat_id, labels.ravel(order="F"))


def test_every_element_has_a_positive_jacobian_and_the_volume_sums():
    mesh = _mesh()
    X = mesh.points[mesh.cells]  # (n, 8, 3)
    dN = _XI / 8.0  # derivatives at xi = 0
    J = np.einsum("ad,nai->nid", dN, X)
    det = np.linalg.det(J)
    np.testing.assert_allclose(det, np.prod(SPACING) / 8.0, rtol=1e-14)
    total = 8.0 * det.sum()
    np.testing.assert_allclose(total, np.prod(SHAPE) * np.prod(SPACING), rtol=1e-14)


@pytest.mark.parametrize("name", list(BOUNDARY_SET_AXES))
def test_boundary_node_and_face_sets(name):
    mesh = _mesh()
    axis, side = BOUNDARY_SET_AXES[name]
    lo = mesh.points[:, axis].min()
    hi = mesh.points[:, axis].max()
    target = lo if side == 0 else hi
    nodes = mesh.point_sets[name]
    np.testing.assert_allclose(mesh.points[nodes, axis], target, rtol=0, atol=1e-14)
    assert nodes.size == np.count_nonzero(np.abs(mesh.points[:, axis] - target) < 1e-12)

    faces = mesh.face_sets[name]
    others = [a for a in range(3) if a != axis]
    assert faces.shape == (SHAPE[others[0]] * SHAPE[others[1]], 4)
    assert set(faces.ravel().tolist()) == set(nodes.tolist())
    p = mesh.points[faces]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 3] - p[:, 0])
    expect = np.zeros(3)
    expect[axis] = -1.0 if side == 0 else 1.0
    unit = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    np.testing.assert_allclose(unit, np.broadcast_to(expect, unit.shape), atol=1e-14)
    # Each face belongs to the element that owns it.
    for f, e in zip(faces, mesh.face_elements[name]):
        assert set(f.tolist()) <= set(mesh.cells[e].tolist())


def test_rejects_bad_labels_and_spacing():
    with pytest.raises(ValueError, match="3-D"):
        voxel_hex8_mesh(np.zeros((2, 2)), 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        voxel_hex8_mesh(-np.ones((1, 1, 1), dtype=int), 1.0)
    with pytest.raises(ValueError, match="spacing"):
        voxel_hex8_mesh(np.zeros((1, 1, 1), dtype=int), (1.0, 0.0, 1.0))


@pytest.mark.parametrize("face_cells", [False, True])
def test_abaqus_round_trip_keeps_regions_and_node_sets(tmp_path, face_cells):
    meshio = pytest.importorskip("meshio")
    mesh = _mesh()
    path = write_voxel_hex8_mesh(tmp_path / "vox.inp", mesh, face_cells=face_cells)
    back = meshio.read(path)
    np.testing.assert_allclose(back.points, mesh.points, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(back.cells_dict["hexahedron"], mesh.cells)
    for name, nodes in mesh.point_sets.items():
        np.testing.assert_array_equal(np.sort(back.point_sets[name]), nodes)
    sets = back.cell_sets_dict
    for rid in np.unique(mesh.mat_id):
        got = np.sort(sets[str(int(rid))]["hexahedron"])
        np.testing.assert_array_equal(got, np.flatnonzero(mesh.mat_id == rid))
    if face_cells:
        quads = back.cells_dict["quad"]
        for name in BOUNDARY_SET_AXES:
            np.testing.assert_array_equal(quads[np.sort(sets[name]["quad"])], mesh.face_sets[name])
