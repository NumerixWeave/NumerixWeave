"""A HEX8 laminate split by tiprpo's cohesive insertion, loaded by tifem from the written file.

Two plies of 3 x 2 unit cells are stacked along z with their interface at z = 0. tiprpo's
``insert_cohesive_interface`` splits the interface nodes and marks faces as pre-cracked;
``write_cohesive_mesh`` writes the Abaqus file with one volume set per ply. tifem reads it
with ``mesh.cohesive_block`` and ``mesh.precrack_block``. Checked here: the face counts, the
pairing of bottom and top rows, the ply regions, which rows start failed, and the tractions
that follow. The same for a laminate whose faces are all pre-cracked: its file holds the
pre-crack sets only and is read with ``mesh.precrack_block`` alone.

A cohesive interface runs beside one active bulk card, so one bulk card lists both ply
regions here; a bulk card per ply is refused by name.
"""

import numpy as np
import pytest
from _helpers.roller_decks import deck, elastic, fixed, sim_of, unprojected_residual

from tiprpo.pre.mesh import insert_cohesive_interface, voxel_hex8_mesh, write_cohesive_mesh

NX, NY = 3, 2  # cells per ply; every interface face is a unit square
N_FACES = NX * NY
E = 200.0e9
SIGMA_N, SIGMA_S = 30.0e6, 60.0e6
G_IC, G_IIC = 280.0, 800.0
K_N, K_S = 1.0e14, 4.0e13
ONSET_N = SIGMA_N / K_N

BOTH_BLOCKS = {"cohesive_block": "COH", "precrack_block": "COH_PRE"}
PRECRACK_ONLY = {"precrack_block": "COH_PRE"}


def _first_column(centroids):
    """Pre-crack selection: the faces of the cell column at x < 1."""
    return centroids[:, 0] < 1.0


def _every_face(centroids):
    return np.ones(centroids.shape[0], dtype=bool)


def _laminate(tmp_path, precrack):
    """Write the split laminate; return the file, the insertion and the ply of each cell."""
    labels = np.broadcast_to(np.arange(2), (NX, NY, 2))
    voxels = voxel_hex8_mesh(labels, 1.0, origin=(0.0, 0.0, -1.0))
    ply = voxels.mat_id.astype(np.int64)
    insertion = insert_cohesive_interface(voxels.points, voxels.cells, ply, [1], precrack=precrack)
    path = tmp_path / "laminate.inp"
    write_cohesive_mesh(
        path,
        insertion,
        cell_regions=ply,
        point_sets={"bottom": voxels.point_sets["bottom"], "top": voxels.point_sets["top"]},
    )
    return path, insertion, ply


def _cohesive_card():
    return {
        "id": 1,
        "regions": [9],
        "type": "Cohesive",
        "Cohesive": {
            "law": "bk",
            "sigma_n": SIGMA_N,
            "sigma_s": SIGMA_S,
            "G_Ic": G_IC,
            "G_IIc": G_IIC,
            "K_n": K_N,
            "K_s": K_S,
            "bk_eta": 1.45,
        },
    }


def _raw(tmp_path, path, blocks, *, materials=None):
    """Quasi-static deck over the written file; one bulk card over both ply regions."""
    if materials is None:
        materials = [elastic(0, [0, 1], E, nu=0.0), _cohesive_card()]
    raw = deck(tmp_path, rollers=None, dirichlet=[fixed("bottom")], materials=materials)
    raw["mesh"] = {
        "file": str(path),
        "element_type": "hex8",
        "dim": 3,
        "integration": "full",
        "cohesive_quadrature": "newton_cotes",
        **blocks,
    }
    return raw


def _manager(raw):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    return UnifiedSimManager(config=SimConfig(**raw))


def _initialized(raw):
    manager = _manager(raw)
    manager.strategy.initialize()
    return manager


def _messages(error):
    """Messages of an exception and of everything it was raised from."""
    out, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        out.append(str(error))
        error = error.__cause__ or error.__context__
    return " | ".join(out)


def _paired(insertion, rows):
    """Cohesive connectivity of the selected faces: bottom nodes, then the paired top nodes."""
    return np.hstack([insertion.bottom_faces[rows], insertion.top_faces[rows]])


def _history(coh):
    return {
        name: np.asarray(getattr(coh, name).to_numpy(), dtype=np.float64)
        for name in ("max_delta", "damage", "max_delta_new", "damage_new")
    }


def _interface_forces(manager, insertion, ply, dz):
    """Residual after a rigid shift ``dz`` of the upper ply along z; the bulk stays unstrained.

    Returns the full residual and its resultants on the upper-side and lower-side interface
    nodes.
    """
    u = np.zeros((insertion.points.shape[0], 3))
    u[np.unique(insertion.cells[ply == 1]), 2] = dz
    sim_of(manager).Displacement.from_numpy(u)
    force = unprojected_residual(manager)
    upper = force[np.unique(insertion.top_faces)].sum(axis=0)
    lower = force[np.unique(insertion.bottom_faces)].sum(axis=0)
    return force, upper, lower


def test_partly_precracked_laminate_loads_with_the_precrack_rows_seeded(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    path, insertion, ply = _laminate(tmp_path, _first_column)
    cracked = insertion.precrack
    intact = ~cracked
    assert (int(intact.sum()), int(cracked.sum())) == (4, 2)
    points = insertion.points

    manager = _initialized(_raw(tmp_path, path, BOTH_BLOCKS))
    mesh = manager.components.mesh

    # Twelve interface nodes are split; each ply is one material region.
    assert mesh.Nnodes == points.shape[0] == 48
    regions = mesh.El_dict["hexahedron"]["cell_sets"]
    assert sorted(regions) == [0, 1]
    for region in (0, 1):
        np.testing.assert_array_equal(np.sort(regions[region]), np.flatnonzero(ply == region))

    # Face sets as written: four intact faces and two pre-cracked ones, bottom and top.
    assert mesh.surfaces["COH"].shape == mesh.surfaces["COH_top"].shape == (4, 4)
    assert mesh.surfaces["COH_PRE"].shape == mesh.surfaces["COH_PRE_top"].shape == (2, 4)
    np.testing.assert_array_equal(mesh.El_dict["COH"]["connectivity"], _paired(insertion, intact))
    np.testing.assert_array_equal(
        mesh.El_dict["COH_PRE"]["connectivity"], _paired(insertion, cracked)
    )

    # One element: the intact rows, then the pre-cracked rows; every top node lies on its
    # bottom node.
    coh = sim_of(manager).cohesive_element
    assert coh.n_elements == N_FACES
    connectivity = coh.connectivity.to_numpy()
    np.testing.assert_array_equal(
        connectivity, np.vstack([_paired(insertion, intact), _paired(insertion, cracked)])
    )
    np.testing.assert_array_equal(points[connectivity[:, :4]], points[connectivity[:, 4:]])

    # Only the pre-cracked rows start failed.
    history = _history(coh)
    for name in ("max_delta", "max_delta_new"):
        np.testing.assert_array_equal(history[name], 0.0)
    for name in ("damage", "damage_new"):
        np.testing.assert_array_equal(history[name][:4], 0.0)
        np.testing.assert_array_equal(history[name][4:], 1.0)

    # Opened below onset, the four intact unit faces carry the penalty traction and the two
    # pre-cracked ones nothing. A face normal pointing the wrong way would read the opening
    # as a closure and load the pre-cracked faces as well.
    opening = 0.5 * ONSET_N
    bonded = K_N * opening * 4.0
    force, upper, lower = _interface_forces(manager, insertion, ply, opening)
    np.testing.assert_allclose(upper, [0.0, 0.0, bonded], rtol=1e-9, atol=1e-9 * bonded)
    np.testing.assert_allclose(lower, [0.0, 0.0, -bonded], rtol=1e-9, atol=1e-9 * bonded)
    # The interface nodes at x = 0 touch pre-cracked faces only.
    interface_nodes = np.unique(connectivity)
    crack_edge = interface_nodes[points[interface_nodes, 0] == 0.0]
    assert crack_edge.size == 2 * (NY + 1)
    assert np.abs(force[crack_edge]).max() <= 1e-9 * bonded
    # Nothing off the interface: the plies are unstrained.
    assert np.abs(np.delete(force, interface_nodes, axis=0)).max() <= 1e-9 * bonded

    # Closed, all six faces carry the normal penalty.
    closing = -2.0 * ONSET_N
    contact = K_N * closing * N_FACES
    _, upper, lower = _interface_forces(manager, insertion, ply, closing)
    np.testing.assert_allclose(upper, [0.0, 0.0, contact], rtol=1e-9, atol=1e-9 * abs(contact))
    np.testing.assert_allclose(lower, [0.0, 0.0, -contact], rtol=1e-9, atol=1e-9 * abs(contact))


def test_fully_precracked_laminate_loads_with_precrack_block_alone(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """Every face pre-cracked: the file holds ``COH_PRE`` and ``COH_PRE_top`` only."""
    path, insertion, ply = _laminate(tmp_path, _every_face)
    assert insertion.precrack.all() and insertion.precrack.size == N_FACES
    every = np.ones(N_FACES, dtype=bool)

    manager = _initialized(_raw(tmp_path, path, PRECRACK_ONLY))
    mesh = manager.components.mesh
    assert "COH" not in mesh.surfaces and "COH_top" not in mesh.surfaces
    assert "COH" not in mesh.El_dict
    assert mesh.surfaces["COH_PRE"].shape == mesh.surfaces["COH_PRE_top"].shape == (N_FACES, 4)

    coh = sim_of(manager).cohesive_element
    assert coh.n_elements == N_FACES
    np.testing.assert_array_equal(coh.connectivity.to_numpy(), _paired(insertion, every))

    # Every row starts failed.
    history = _history(coh)
    for name in ("max_delta", "max_delta_new"):
        np.testing.assert_array_equal(history[name], 0.0)
    for name in ("damage", "damage_new"):
        np.testing.assert_array_equal(history[name], 1.0)

    # Opened, the plies do not hold each other; closed, they bear on all six faces.
    opening = 0.5 * ONSET_N
    force, _, _ = _interface_forces(manager, insertion, ply, opening)
    assert np.abs(force).max() <= 1e-9 * K_N * opening
    closing = -2.0 * ONSET_N
    contact = K_N * closing * N_FACES
    _, upper, lower = _interface_forces(manager, insertion, ply, closing)
    np.testing.assert_allclose(upper, [0.0, 0.0, contact], rtol=1e-9, atol=1e-9 * abs(contact))
    np.testing.assert_allclose(lower, [0.0, 0.0, -contact], rtol=1e-9, atol=1e-9 * abs(contact))


def test_intact_block_named_for_a_fully_precracked_file_is_refused(
    fresh_taichi_cpu_runtime_per_test, tmp_path
):
    """A block named in the config must exist in the mesh; the file has no ``COH`` sets."""
    path, _, _ = _laminate(tmp_path, _every_face)
    with pytest.raises(Exception) as info:
        _manager(_raw(tmp_path, path, BOTH_BLOCKS))
    text = _messages(info.value)
    assert "config.mesh.cohesive_block='COH' is set, but the block could not be resolved" in text


@pytest.mark.parametrize(
    ("precrack", "blocks", "named"),
    [
        (_first_column, BOTH_BLOCKS, "mesh.cohesive_block='COH'"),
        (_every_face, PRECRACK_ONLY, "mesh.precrack_block='COH_PRE'"),
    ],
    ids=["partly_precracked", "fully_precracked"],
)
def test_a_bulk_card_per_ply_is_refused_by_name(
    fresh_taichi_cpu_runtime_per_test, tmp_path, precrack, blocks, named
):
    """The route that assembles the interface binds one bulk law, with or without intact faces."""
    path, _, _ = _laminate(tmp_path, precrack)
    materials = [elastic(0, [0], E, nu=0.0), elastic(2, [1], 0.5 * E, nu=0.0), _cohesive_card()]
    with pytest.raises(Exception) as info:
        _manager(_raw(tmp_path, path, blocks, materials=materials))
    text = _messages(info.value)
    assert f"{named} runs with one bulk material card only" in text
    assert "id 0 (Elastic)" in text and "id 2 (Elastic)" in text
