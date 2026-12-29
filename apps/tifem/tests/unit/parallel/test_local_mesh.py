"""Local meshes in piece order: set mapping, owned-only nodal loads, the mesh built from a piece
against the one read from a file of it, and the order check."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from _helpers import wedge_mesh
from _helpers.law_package import law_packages
from _helpers.parallel_pieces import (
    BLOCK_FAMILIES,
    assert_same_mesh,
    block_mesh,
    decompose,
    write_piece,
)
from _helpers.parallel_programs import global_mesh, scatter_program

from tidist.testing import RankFailure, run_ranks
from tifem.parallel.decomposition import centroid_slab
from tifem.parallel.local_mesh import (
    GlobalMesh,
    LocalMesh,
    build_local_mesh,
    local_config,
    mesh_order_problem,
    nodal_load_regions,
    rank_directory,
    surface_faces,
)


def _locals(size=3, owned_only=("loaded",)):
    mesh = global_mesh()
    slab = centroid_slab(mesh.points, mesh.connectivity, size, "x")
    pieces = [
        build_local_mesh(mesh, slab.pieces[r], size=size, owned_only_sets=owned_only)
        for r in range(size)
    ]
    return mesh, pieces


def test_arrays_follow_piece_order():
    mesh, pieces = _locals()
    for local in pieces:
        assert np.array_equal(local.points, mesh.points[local.node_ids])
        assert np.array_equal(
            local.node_ids[local.connectivity], mesh.connectivity[local.element_ids]
        )
        assert np.all(np.diff(local.node_ids) > 0)


def test_element_sets_map_to_local_rows():
    mesh, pieces = _locals()
    for local in pieces:
        for region, rows in local.element_sets.items():
            expected = np.intersect1d(mesh.element_sets[region], local.element_ids)
            assert np.array_equal(local.element_ids[rows], expected)


def test_node_sets_keep_their_listed_order_and_all_local_members():
    mesh, pieces = _locals()
    for local in pieces:
        for name in ("held", "top"):
            members = local.node_ids[local.point_sets[name]]
            listed = mesh.point_sets[name]
            assert np.array_equal(members, listed[np.isin(listed, local.node_ids)])


def test_nodal_load_sets_are_kept_only_where_owned():
    mesh, pieces = _locals()
    seen = []
    for local in pieces:
        rows = local.point_sets["loaded"]
        assert np.all(local.owned_mask[rows])
        listed = mesh.point_sets["loaded"]
        local_listed = listed[np.isin(listed, local.node_ids[local.owned_mask])]
        assert np.array_equal(local.node_ids[rows], local_listed)
        seen.extend(local.node_ids[rows].tolist())
    assert sorted(seen) == sorted(mesh.point_sets["loaded"].tolist())
    # The same set without the owned-only rule is replicated on every incident piece.
    _, replicated = _locals(owned_only=())
    assert sum(len(p.point_sets["loaded"]) for p in replicated) > len(seen)


def test_save_and_load_round_trip(tmp_path):
    _, pieces = _locals()
    local = pieces[1]
    loaded = LocalMesh.load(local.save(tmp_path / "piece.npz"))
    for name in ("points", "connectivity", "node_ids", "element_ids", "node_owners"):
        assert np.array_equal(getattr(loaded, name), getattr(local, name)), name
    assert (loaded.rank, loaded.size) == (1, 3)
    for key in ("owned_rows_by_peer", "ghost_rows_by_owner", "element_sets", "point_sets"):
        a, b = getattr(loaded, key), getattr(local, key)
        assert a.keys() == b.keys(), key
        assert all(np.array_equal(a[k], b[k]) for k in a), key
    assert loaded.piece.peers == (0, 2)


def _built(local, factor=None, table=None):
    from tifem.Mesh.Mesh_base import MeshClass_base

    return MeshClass_base("global.inp", factor=factor, table=table, mesh=local.to_meshio())


def _read(path, factor=None, table=None):
    from tifem.Mesh.Mesh_base import MeshClass_base

    return MeshClass_base(str(path), factor=factor, table=table)


def _wedge_table(order):
    """The example package's wedge with its nodes renumbered by ``order``."""
    from ticonstit.user_law.element_table import ElementTable

    path = law_packages.root_of(law_packages.ELEMENT_PROJECT) / "elements/wedge6.json"
    document = wedge_mesh.relabelled_document(json.loads(path.read_text("utf-8")), order)
    return ElementTable.from_bytes(json.dumps(document).encode(), name="wedge6")


CASES = [(family, None) for family in BLOCK_FAMILIES if family != "wedge6"]
CASES += [("wedge6", tuple(range(6))), ("wedge6", wedge_mesh.ROTATION)]


@pytest.mark.parametrize(("family", "order"), CASES)
def test_the_mesh_built_from_a_piece_is_the_mesh_read_from_its_file(tmp_path, family, order):
    mesh = block_mesh(family)
    table = None if order is None else _wedge_table(order)
    for rank, piece in decompose(mesh, 3, "recursive_bisection").pieces.items():
        local = build_local_mesh(mesh, piece, size=3, owned_only_sets=("loaded",))
        kept = local.points.copy()
        built = _built(local, 1e-3, table)
        assert_same_mesh(built, _read(write_piece(tmp_path / f"{rank}.inp", local), 1e-3, table))
        assert mesh_order_problem(built, local, scale_factor=1e-3) is None
        # The scale factor is applied to a copy: the piece keeps the units of the file.
        np.testing.assert_array_equal(local.points, kept)


def test_the_wedge_faces_are_those_of_the_example_table():
    from tifem.Mesh.partition import FACE_TYPES, element_faces

    listed = [(face[0], tuple(face[1])) for face in _wedge_table(tuple(range(6))).faces]
    assert sorted(listed) == sorted((FACE_TYPES[len(face)], face) for face in element_faces(6))


def test_set_names_reach_the_mesh_as_themselves(tmp_path):
    mesh = global_mesh()
    top = mesh.point_sets["top"]
    names = ["load,top", "Left Side", "Top", "TOP", "LeftSide2", "x-min.1"]
    named = GlobalMesh(
        points=mesh.points,
        connectivity=mesh.connectivity,
        element_sets=mesh.element_sets,
        point_sets={name: top[k : k + 3] for k, name in enumerate(names)},
    )
    slab = centroid_slab(named.points, named.connectivity, 1, "x")
    local = build_local_mesh(named, slab.pieces[0], size=1, owned_only_sets=())
    built = _built(local)
    assert list(built.point_sets) == names
    for name in names:
        assert np.array_equal(built.point_sets[name], local.point_sets[name]), name
    assert_same_mesh(built, _read(write_piece(tmp_path / "mesh.inp", local)))


def test_sets_reach_the_mesh_with_their_order_and_repeats(tmp_path):
    mesh = global_mesh()
    region, rows = next(iter(mesh.element_sets.items()))
    top = mesh.point_sets["top"]
    kept = GlobalMesh(
        points=mesh.points,
        connectivity=mesh.connectivity,
        element_sets={region: np.r_[rows[1], rows[0], rows[1]], region + 50: np.sort(rows)},
        point_sets={"pair": np.r_[top[1], top[2], top[1]], "back": top[1::-1], "up": top[:3]},
    )
    slab = centroid_slab(kept.points, kept.connectivity, 1, "x")
    local = build_local_mesh(kept, slab.pieces[0], size=1, owned_only_sets=())
    built = _built(local)
    regions = built.El_dict["hexahedron"]["cell_sets"]
    assert len(regions[region]) == 3 and len(built.point_sets["pair"]) == 3
    assert regions.keys() == local.element_sets.keys()
    for key in local.element_sets:
        assert np.array_equal(regions[key], local.element_sets[key]), key
    for name in local.point_sets:
        assert np.array_equal(built.point_sets[name], local.point_sets[name]), name
    assert_same_mesh(built, _read(write_piece(tmp_path / "mesh.inp", local)))


def test_the_order_check_compares_rows_and_coordinates_to_the_bit():
    mesh = global_mesh()
    # Coordinates that need all 17 digits.
    scaled = GlobalMesh(
        points=mesh.points * (1.0 / 3.0) + 1e-7,
        connectivity=mesh.connectivity,
        element_sets=mesh.element_sets,
        point_sets=mesh.point_sets,
    )
    slab = centroid_slab(scaled.points, scaled.connectivity, 3, "x")
    local = build_local_mesh(scaled, slab.pieces[1], size=3, owned_only_sets=())

    factor = 1e-3
    loaded = _built(local, factor)
    assert mesh_order_problem(loaded, local, scale_factor=factor) is None
    other = build_local_mesh(scaled, slab.pieces[2], size=3, owned_only_sets=())
    assert mesh_order_problem(loaded, other, scale_factor=factor) is not None
    blocks = loaded.get_connectivity_per_type()
    reordered = SimpleNamespace(
        get_connectivity_per_type=lambda: {k: v[::-1] for k, v in blocks.items()},
        XYZnp=loaded.XYZnp,
    )
    assert "connectivity" in mesh_order_problem(reordered, local, scale_factor=factor)
    shifted = SimpleNamespace(
        get_connectivity_per_type=loaded.get_connectivity_per_type,
        XYZnp=np.nextafter(loaded.XYZnp, np.inf),
    )
    assert "coordinates" in mesh_order_problem(shifted, local, scale_factor=factor)


def test_local_config_drops_conditions_on_empty_sets(tmp_path):
    from tifem.Sim_managers.config.schema import SimConfig

    raw = {
        "name": "local",
        "mesh": {"file": "global.inp", "element_type": "hex8", "dim": 3},
        "physics": {"mechanics": {"analysis_type": "explicit_dynamic"}},
        "materials": [
            {
                "id": 0,
                "regions": [0, 1],
                "type": "Elastic",
                "Elastic": {"E": 1.0e8, "nu": 0.3, "rho": 1000.0},
            }
        ],
        "boundary_conditions": {
            "initial_velocity": [{"region": "all", "value": 1.0}],
            "dirichlet": [
                {"field": "displacement", "region": "held", "value": 0.0},
                {"field": "displacement", "region": "missing", "value": 0.0},
            ],
            "loads": [{"type": "body_force", "region": "loaded", "value": [0.0, 0.0, 1.0]}],
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.1},
            "mechanical": {"type": "explicit_central_diff"},
        },
    }
    config = SimConfig(**raw)
    assert nodal_load_regions(config) == frozenset({"loaded"})
    _, pieces = _locals()
    upper = pieces[2]  # touches no held node; owns no loaded node of the lower ranks
    assert len(upper.point_sets["held"]) == 0
    cfg = local_config(config, upper, output_directory=tmp_path / "rank0002")
    assert cfg.mesh.file == config.mesh.file
    assert cfg.output.directory == tmp_path / "rank0002"
    assert [d.region for d in cfg.boundary_conditions.dirichlet] == ["missing"]
    assert [v.region for v in cfg.boundary_conditions.initial_velocity] == ["all"]
    expected_loads = ["loaded"] if len(upper.point_sets["loaded"]) else []
    assert [load.region for load in cfg.boundary_conditions.loads] == expected_loads
    # The original is untouched.
    assert config.mesh.file.name == "global.inp"
    assert len(config.boundary_conditions.dirichlet) == 2


def test_local_config_localizes_orientation_regions_and_the_debug_csvs(tmp_path):
    from tifem.Sim_managers.config.schema import SimConfig

    turn = {"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": 0.5}
    identity = {"input_form": "axis_angle", "axis": [0.0, 0.0, 1.0], "angle": 0.0}
    raw = {
        "name": "local",
        "mesh": {"file": "global.inp", "element_type": "hex8", "dim": 3},
        "physics": {"mechanics": {"analysis_type": "explicit_dynamic"}},
        "materials": [
            {
                "id": 0,
                "regions": [0, 1],
                "type": "Elastic",
                "Elastic": {"E": 1.0e8, "nu": 0.3, "rho": 1000.0},
                "orientation": {
                    "palette": [identity, turn],
                    "assignments": [
                        {"orient_id": 1, "regions": [0]},
                        {"orient_id": 0, "regions": [0, 1, 7]},
                    ],
                },
            }
        ],
        "boundary_conditions": {},
        "solver": {
            "time": {"total": 1.0, "dt": 0.1},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "debug": {
            "step_diagnostics_csv": "diagnostics/steps.csv",
            "solver_iteration_csv": "diagnostics/iterations.csv",
        },
    }
    config = SimConfig(**raw)
    _, pieces = _locals()
    lower, upper = pieces[0], pieces[2]
    assert len(upper.element_sets[0]) == 0 and len(upper.element_sets[1])
    assert len(lower.element_sets[0]) and len(lower.element_sets[1]) == 0

    def assignments(piece, rank):
        directory = rank_directory(tmp_path, rank)
        cfg = local_config(config, piece, output_directory=directory)
        assert cfg.debug.step_diagnostics_csv == directory / "steps.csv"
        assert cfg.debug.solver_iteration_csv == directory / "iterations.csv"
        return [(a.orient_id, a.regions) for a in cfg.materials[0].orientation.assignments]

    # Region 7 is not in the global mesh, so it stays and is still reported as missing.
    assert assignments(upper, 2) == [(0, [1, 7])]
    assert assignments(lower, 0) == [(1, [0]), (0, [0, 7])]
    # The original is untouched.
    original = config.materials[0].orientation.assignments
    assert [a.regions for a in original] == [[0], [0, 1, 7]]
    assert str(config.debug.step_diagnostics_csv) == "diagnostics/steps.csv"
    assert str(config.debug.solver_iteration_csv) == "diagnostics/iterations.csv"


def test_rank_directories_are_zero_padded(tmp_path):
    assert rank_directory(tmp_path, 7) == tmp_path / "rank0007"


def test_scatter_gives_every_rank_its_piece(tmp_path):
    results = run_ranks(3, scatter_program, str(tmp_path), False, init_taichi=False, timeout=120)
    _, pieces = _locals()
    for rank, (result, local) in enumerate(zip(results, pieces, strict=True)):
        assert result["rank"] == rank
        assert result["node_ids"] == local.node_ids.tolist()
        assert result["element_ids"] == local.element_ids.tolist()
        assert result["owned"] == local.owned_mask.tolist()
        assert result["loaded"] == local.node_ids[local.point_sets["loaded"]].tolist()
        assert (rank_directory(tmp_path, rank) / "piece.npz").is_file()


def test_a_failed_build_on_rank_0_raises_on_every_rank(tmp_path):
    with pytest.raises(RankFailure) as caught:
        run_ranks(3, scatter_program, str(tmp_path), True, init_taichi=False, timeout=120)
    report = str(caught.value)
    assert report.count("rank 0: ValueError: the global mesh could not be read") >= 3


def test_a_region_without_elements_is_known_on_every_rank(tmp_path):
    from tifem.Sim_managers.allocation.mat_phys_id_builder import check_card_regions

    path = tmp_path / "two.inp"
    nodes = [(x, y, z) for x in (0, 1, 2) for y, z in ((0, 0), (1, 0), (1, 1), (0, 1))]
    path.write_text(
        "*NODE\n"
        + "".join(f"{i}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(nodes, 1))
        + "*ELEMENT, TYPE=C3D8\n1, 1, 5, 6, 2, 4, 8, 7, 3\n2, 5, 9, 10, 6, 8, 12, 11, 7\n"
        + "*ELSET, ELSET=region_1\n1\n*ELSET, ELSET=2\n2\n*ELSET, ELSET=region_9\n"
    )
    mesh = GlobalMesh.read(path)
    assert mesh.region_names == {1: "region_1", 2: "2"} and mesh.empty_regions == {9: "region_9"}
    slab = centroid_slab(mesh.points, mesh.connectivity, 2, "x")
    first = build_local_mesh(mesh, slab.pieces[0], size=2, owned_only_sets=())
    assert {k: len(v) for k, v in first.element_sets.items()} == {1: 1, 2: 0, 9: 0}

    def card(*regions):
        return SimpleNamespace(materials=[SimpleNamespace(id=0, regions=list(regions))])

    check_card_regions(card(1, 2, 9), mesh.region_names, mesh.empty_regions)
    with pytest.raises(ValueError, match="no region 3; the closest is 2"):
        check_card_regions(card(1, 2, 3), mesh.region_names, mesh.empty_regions)


def test_a_set_the_piece_does_not_touch_is_an_empty_array(tmp_path):
    _, pieces = _locals()
    upper = pieces[2]
    held = upper.point_sets["held"]
    assert held.dtype == np.int64 and held.shape == (0,)
    loaded = LocalMesh.load(upper.save(tmp_path / "piece.npz"))
    assert loaded.point_sets["held"].shape == (0,)
    assert "held" not in upper.to_meshio().point_sets


def _global_faces(local, faces):
    return {tuple(sorted(local.node_ids[f].tolist())) for f in faces}


@pytest.mark.parametrize("set_name", ["top", "all"])
def test_pressure_faces_are_global_exterior_faces_each_on_one_rank(set_name):
    from tifem.bc_loads.pressure import hex8_boundary_faces

    mesh, pieces = _locals()
    if set_name == "all":
        members = np.arange(len(mesh.points))
        for local in pieces:
            local.point_sets["all"] = np.arange(len(local.node_ids))
    else:
        members = mesh.point_sets[set_name]
    serial = hex8_boundary_faces(mesh.connectivity, mesh.points, members)
    union: list[tuple[int, ...]] = []
    ordered: list[np.ndarray] = []
    for local in pieces:
        faces = surface_faces(local, local.point_sets[set_name])["quad4"]
        union.extend(_global_faces(local, faces))
        ordered.extend(local.node_ids[faces])
    assert len(union) == len(set(union)) == len(serial)
    assert set(union) == {tuple(sorted(f.tolist())) for f in serial}
    # Same outward orientation as the serial search, face for face.
    by_key = {tuple(sorted(f.tolist())): f.tolist() for f in serial}
    for face in ordered:
        assert face.tolist() == by_key[tuple(sorted(face.tolist()))]
    if set_name == "all":
        # The piece's own connectivity would take the cut faces for boundary faces.
        naive = hex8_boundary_faces(
            pieces[1].connectivity, pieces[1].points, np.arange(len(pieces[1].points))
        )
        assert len(_global_faces(pieces[1], naive) - set(union)) > 0


def test_a_piece_without_a_matching_face_gets_none():
    _, pieces = _locals()
    upper = pieces[2]
    faces = surface_faces(upper, upper.point_sets["held"])
    assert list(faces) == ["quad4"] and faces["quad4"].shape == (0, 4)
