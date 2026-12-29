"""Centroid-slab pieces of HEX8, HEX20, TET4 and TET10 meshes.

Ownership and exchange rows follow from which elements list a node, so the pieces of every
element family must hold exactly the nodes their elements touch, mid-side nodes included. The
oracle is geometric: on the two-rank cut the shared nodes are the nodes on the plane
``x = 1``, and on the three-rank mesh the nodes on the edge ``x = 0.5, y = 1`` are held by all
three ranks. A partition that saw only the corner nodes misses the mid-side nodes on the cut,
and the oracle tells it apart.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.parallel_family import CELL_TYPES, FAMILIES, family_mesh, write_mesh

from tifem.Mesh.partition import ELEMENT_NODES, exterior_faces
from tifem.parallel.decomposition import centroid_slab
from tifem.parallel.local_mesh import GlobalMesh, build_local_mesh

SHARED_ON_CUT = {"hex8": 4, "hex20": 8, "tet4": 4, "tet10": 9}
"""Nodes on the plane x = 1 of the two-rank mesh: one brick face, its two triangles for tets."""


def _pieces(tmp_path, family, size):
    points, conn, loaded = family_mesh(family, size)
    path = tmp_path / f"{family}.inp"
    write_mesh(path, family, points, conn, loaded)
    mesh = GlobalMesh.read(path)
    slabs = centroid_slab(
        mesh.points, mesh.connectivity, size, "x", nodes_per_element=ELEMENT_NODES[family]
    )
    return mesh, slabs


@pytest.mark.parametrize("family", FAMILIES)
def test_two_ranks_share_exactly_the_nodes_on_the_cut(tmp_path, family):
    mesh, slabs = _pieces(tmp_path, family, 2)
    pieces = [slabs.pieces[r] for r in range(2)]
    shared = np.intersect1d(pieces[0].node_ids, pieces[1].node_ids)
    on_cut = np.flatnonzero(mesh.points[:, 0] == 1.0)
    np.testing.assert_array_equal(shared, on_cut)
    assert len(on_cut) == SHARED_ON_CUT[family]
    owners = np.concatenate([p.node_ids[p.owned_mask] for p in pieces])
    np.testing.assert_array_equal(np.sort(owners), np.arange(len(mesh.points)))
    # The lower rank owns the cut; the upper rank ghosts it and receives it from rank 0.
    ghosts = pieces[1].node_ids[~pieces[1].owned_mask]
    np.testing.assert_array_equal(ghosts, on_cut)
    if family in ("hex20", "tet10"):
        corners = ELEMENT_NODES["hex8" if family == "hex20" else "tet4"]
        corner_only = [
            np.unique(mesh.connectivity[slabs.labels == r][:, :corners]) for r in range(2)
        ]
        assert len(np.intersect1d(*corner_only)) < len(on_cut)


@pytest.mark.parametrize("family", FAMILIES)
def test_three_ranks_hold_the_common_edge(tmp_path, family):
    mesh, slabs = _pieces(tmp_path, family, 3)
    held = [set(slabs.pieces[r].node_ids.tolist()) for r in range(3)]
    edge = np.flatnonzero((mesh.points[:, 0] == 0.5) & (mesh.points[:, 1] == 1.0))
    assert len(edge) == (3 if family in ("hex20", "tet10") else 2)
    assert set(edge.tolist()) <= set.intersection(*held)
    counts = np.zeros(len(mesh.points), dtype=int)
    for r in range(3):
        counts[slabs.pieces[r].node_ids[slabs.pieces[r].owned_mask]] += 1
    np.testing.assert_array_equal(counts, 1)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("size", [2, 3])
def test_local_meshes_are_in_piece_order(tmp_path, family, size):
    mesh, slabs = _pieces(tmp_path, family, size)
    exterior = 0
    for piece in slabs.pieces.values():
        local = build_local_mesh(mesh, piece, size=size, owned_only_sets=("loaded",))
        built = local.to_meshio()
        (block,) = built.cells
        assert block.type == CELL_TYPES[family]
        np.testing.assert_array_equal(block.data, local.connectivity)
        np.testing.assert_array_equal(built.points, local.points)
        np.testing.assert_array_equal(local.points, mesh.points[local.node_ids])
        np.testing.assert_array_equal(
            local.node_ids[local.connectivity], mesh.connectivity[local.element_ids]
        )
        assert len(local.exterior_faces) > 0
        exterior += len(local.exterior_faces)
    # The pieces' exterior faces are those of the whole mesh: none is on a cut.
    assert exterior == np.count_nonzero(exterior_faces(mesh.connectivity))


def test_a_declared_node_count_refuses_another_family(tmp_path):
    points, conn, _ = family_mesh("hex20", 2)
    with pytest.raises(ValueError, match="eight integer node IDs"):
        centroid_slab(points, conn, 2, "x")
    with pytest.raises(ValueError, match="ten integer node IDs"):
        centroid_slab(points, conn, 2, "x", nodes_per_element=10)
    pieces = centroid_slab(points, conn, 2, "x", nodes_per_element=20).pieces
    assert sorted(pieces) == [0, 1]
