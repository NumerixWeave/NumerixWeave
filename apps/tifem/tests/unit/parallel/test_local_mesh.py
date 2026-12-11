"""Local meshes in piece order: set mapping, owned-only nodal loads, files, and the order check."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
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
    pressure_faces,
    rank_directory,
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


def test_abaqus_file_reads_back_bitwise_and_passes_the_order_check(tmp_path):
    from tifem.Mesh.Mesh_base import MeshClass_base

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
    path = local.write_abaqus(tmp_path / "mesh.inp")

    reread = GlobalMesh.read(path)
    assert np.array_equal(reread.points, local.points)
    assert np.array_equal(reread.connectivity, local.connectivity)
    assert reread.element_sets.keys() == {r for r, v in local.element_sets.items() if len(v)}
    for name, rows in local.point_sets.items():
        if len(rows):
            assert np.array_equal(reread.point_sets[name], rows), name

    factor = 1e-3
    loaded = MeshClass_base(str(path), factor=factor, dim=3)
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
    cfg = local_config(
        config, upper, mesh_file=tmp_path / "mesh.inp", output_directory=tmp_path / "rank0002"
    )
    assert cfg.mesh.file == tmp_path / "mesh.inp"
    assert cfg.output.directory == tmp_path / "rank0002"
    assert [d.region for d in cfg.boundary_conditions.dirichlet] == ["missing"]
    assert [v.region for v in cfg.boundary_conditions.initial_velocity] == ["all"]
    expected_loads = ["loaded"] if len(upper.point_sets["loaded"]) else []
    assert [load.region for load in cfg.boundary_conditions.loads] == expected_loads
    # The original is untouched.
    assert config.mesh.file.name == "global.inp"
    assert len(config.boundary_conditions.dirichlet) == 2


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


def test_a_set_the_piece_does_not_touch_is_an_empty_array(tmp_path):
    _, pieces = _locals()
    upper = pieces[2]
    held = upper.point_sets["held"]
    assert held.dtype == np.int64 and held.shape == (0,)
    loaded = LocalMesh.load(upper.save(tmp_path / "piece.npz"))
    assert loaded.point_sets["held"].shape == (0,)
    path = upper.write_abaqus(tmp_path / "mesh.inp")
    assert "NSET=held" not in path.read_text()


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
        faces = pressure_faces(local, local.point_sets[set_name])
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
    assert pressure_faces(upper, upper.point_sets["held"]).shape == (0, 4)
