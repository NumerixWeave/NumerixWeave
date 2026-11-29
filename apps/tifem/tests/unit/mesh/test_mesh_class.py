"""MeshClass_base reads a meshio mesh, groups Gauss points into (etype, material) domains
and bridges to DomainManager; MeshClass_Cyl adds named top/bottom surfaces."""

import logging
from pathlib import Path
from unittest.mock import patch

import meshio
import numpy as np
import pytest

from tifem.Mesh.DomainManager import DomainManager
from tifem.Mesh.Mesh_base import MeshClass_base, _resolve_region_id

pytestmark = pytest.mark.taichi

_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        [2.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [2.0, 0.0, 1.0],
        [2.0, 1.0, 1.0],
    ]
)
_HEXES = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [1, 8, 9, 2, 5, 10, 11, 6]])

# elem_id, material id at each of the 8 Gauss points
_GP_MATERIALS = [[0, 1, 1, 1, 1, 2, 2, 2, 2], [1, 2, 2, 2, 2, 2, 2, 2, 2]]


@pytest.fixture(autouse=True)
def _taichi(skip_if_no_taichi):
    return skip_if_no_taichi


@pytest.fixture
def hex_mesh_file(tmp_path):
    """Two unit HEX8 elements side by side along x."""
    path = tmp_path / "two_hex.msh"
    meshio.write(str(path), meshio.Mesh(_POINTS, [("hexahedron", _HEXES)]))
    return str(path)


def _gp_file(tmp_path: Path, rows, suffix=".csv") -> str:
    path = tmp_path / f"gp_materials{suffix}"
    if suffix == ".npy":
        np.save(path, np.array(rows))
    else:
        np.savetxt(path, np.array(rows), delimiter=",", fmt="%d")
    return str(path)


@pytest.fixture
def mesh_with_domains(hex_mesh_file, tmp_path):
    mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    mesh.build_domains_from_gp_csv(_gp_file(tmp_path, _GP_MATERIALS))
    return mesh


def test_read_hex_mesh(hex_mesh_file):
    mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    assert (mesh.Nnodes, mesh.NELM, mesh.N_el_types) == (12, 2, 1)
    assert "hexahedron" in mesh.el_type_names
    assert mesh.El_dict["hexahedron"]["num_els"] == 2
    assert mesh.El_dict["hexahedron"]["el_nverts"] == 8
    assert list(mesh.el_type_of_elem) == ["hexahedron", "hexahedron"]
    assert len(mesh.el_type_idx_of_elem) == 2
    assert isinstance(mesh.El_dict["hexahedron"]["cell_sets"], dict)


def test_scaling_factor_applies_to_coordinates(hex_mesh_file):
    mesh = MeshClass_base(hex_mesh_file, factor=1e-3)
    assert np.isclose(mesh.XYZnp.max(), 2.0e-3)


def test_domains_from_csv_count_gauss_points(mesh_with_domains):
    assert mesh_with_domains.domains[("hexahedron", 1)]["size"] == 4
    assert mesh_with_domains.domains[("hexahedron", 2)]["size"] == 12


def test_domains_from_npy(hex_mesh_file, tmp_path):
    rows = [[0, 1, 1, 1, 1, 2, 2, 2, 2], [1, 3, 3, 3, 3, 3, 3, 3, 3]]
    mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    mesh.build_domains_from_gp_csv(_gp_file(tmp_path, rows, suffix=".npy"))
    assert set(mesh.domains) == {("hexahedron", 1), ("hexahedron", 2), ("hexahedron", 3)}


def test_negative_material_ids_mark_unused_gauss_points(hex_mesh_file, tmp_path):
    rows = [[0, 1, 1, -1, -1, -1, -1, -1, -1], [1, 2, 2, 2, 2, -1, -1, -1, -1]]
    mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    mesh.build_domains_from_gp_csv(_gp_file(tmp_path, rows))
    assert set(mesh.domains) == {("hexahedron", 1), ("hexahedron", 2)}
    assert mesh.domains[("hexahedron", 1)]["size"] == 2
    assert mesh.domains[("hexahedron", 2)]["size"] == 4


@pytest.mark.parametrize(
    ("first_ids", "match"),
    [
        ((0, 5), "Element IDs in file are out of range"),
        ((-1, 1), "Element IDs in file are out of range"),
        ((0, 0), "duplicate element IDs"),
    ],
    ids=["too_high", "negative", "duplicate"],
)
def test_gp_file_with_bad_element_ids_is_rejected(hex_mesh_file, tmp_path, first_ids, match):
    rows = [[first_ids[0], *[1] * 8], [first_ids[1], *[2] * 8]]
    mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    with pytest.raises(ValueError, match=match):
        mesh.build_domains_from_gp_csv(_gp_file(tmp_path, rows))


def test_domain_queries(mesh_with_domains):
    mesh = mesh_with_domains
    elem_idx, gp_idx, size = mesh.get_domain_handle("hexahedron", 1)
    assert elem_idx is not None and gp_idx is not None and size == 4
    assert mesh.get_domain_handle("hexahedron", 999) == (None, None, 0)
    assert mesh.get_material_ids() == [1, 2]
    assert mesh.get_material_ids("hexahedron") == [1, 2]
    assert mesh.get_material_ids("tetrahedron") == []
    assert mesh.get_element_types_with_domains() == ["hexahedron"]
    assert mesh.get_domain_element_count("hexahedron", 1) == 1
    assert mesh.get_domain_element_count("hexahedron", 2) == 2
    assert mesh.get_domain_element_count("hexahedron", 999) == 0
    assert mesh.has_domain("hexahedron", 2) is True
    assert mesh.has_domain("tetrahedron", 1) is False
    domains = list(mesh.iter_domains())
    assert sorted((et, mid) for et, mid, _ in domains) == [("hexahedron", 1), ("hexahedron", 2)]
    assert all({"elem_idx", "gp_idx", "size"} <= set(dom) for _, _, dom in domains)


def test_queries_on_mesh_without_domains(hex_mesh_file, capsys):
    mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    assert mesh.get_material_ids() == []
    assert mesh.get_element_types_with_domains() == []
    assert mesh.get_domain_element_count("hexahedron", 1) == 0
    assert mesh.has_domain("hexahedron", 1) is False
    assert list(mesh.iter_domains()) == []
    assert mesh.domain_stats() == {}
    mesh.print_domain_summary()
    assert "No domains found" in capsys.readouterr().out


def test_domain_stats(mesh_with_domains, capsys):
    stats = mesh_with_domains.domain_stats(use_cache=False)
    mat1 = stats["hexahedron"][1]
    assert {"pairs", "num_elements", "sample_elems", "sample_pairs"} <= set(mat1)
    assert (mat1["pairs"], mat1["num_elements"]) == (4, 1)
    mesh_with_domains.print_domain_summary()
    out = capsys.readouterr().out
    assert "DOMAIN SUMMARY" in out
    assert "GLOBAL TOTALS" in out


def test_domain_stats_cache_and_invalidation(mesh_with_domains, tmp_path):
    mesh = mesh_with_domains
    stats1 = mesh.domain_stats(use_cache=True)
    assert mesh.domain_stats(use_cache=True) is stats1
    assert mesh.domain_stats(use_cache=False) is not stats1

    mesh._invalidate_domain_cache()
    assert not hasattr(mesh, "_cached_domain_stats")

    mesh.domain_stats(use_cache=True)
    mesh.build_domains_from_gp_csv(_gp_file(tmp_path, _GP_MATERIALS))
    assert not hasattr(mesh, "_cached_domain_stats")


def test_domain_manager_bridge_arrays(hex_mesh_file):
    mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    conn_per_type = mesh.get_connectivity_per_type()
    assert list(conn_per_type) == [0]
    np.testing.assert_array_equal(conn_per_type[0], mesh.El_dict["hexahedron"]["connectivity"])
    etype_id = mesh.get_etype_id_array()
    assert etype_id.dtype == np.int32
    np.testing.assert_array_equal(etype_id, [0, 0])
    centroids = mesh.compute_centroids()
    assert centroids.dtype == np.float64
    np.testing.assert_allclose(centroids, [[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]], atol=1e-10)


def test_build_domain_manager(hex_mesh_file):
    mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    mat_id = np.array([0, 1], dtype=np.int32)
    phys_id = np.full(mesh.NELM, DomainManager.PHYS_ELASTIC, dtype=np.int32)

    dm = mesh.build_domain_manager(mat_id, phys_id)
    assert mesh.domain_manager is dm
    assert (dm.NELM, dm.Nnodes) == (mesh.NELM, mesh.Nnodes)
    assert dm._validated is True
    assert len(dm.domains) == 2
    assert all(dm.get_domain_conn(d.did).shape[1] == 8 for d in dm.domains)

    dm = mesh.build_domain_manager(
        mat_id, phys_id, enable_permutation=False, enable_morton_sort=False
    )
    assert dm.enable_permutation is False
    assert dm.enable_morton_sort is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("0", 0),
        ("42", 42),
        ("region_3", 3),
        ("Region_5", 5),
        ("gmsh:physical:7", 7),
        ("GMSH:PHYSICAL:12", 12),
        ("Physical_2", 2),
        ("Surface_4_bottom", 4),
        ("Volume_9", 9),
    ],
)
def test_resolve_region_id_parses_name(name, expected):
    assert _resolve_region_id(name, 99) == expected


def test_resolve_region_id_falls_back_to_index_with_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="tifem.Mesh.Mesh_base"):
        assert _resolve_region_id("some_weird_name", 5) == 5
        assert _resolve_region_id("mystery_set", 0) == 0
    assert any("Falling back" in r.message for r in caplog.records)


def test_cell_sets_keyed_by_integer_region(hex_mesh_file):
    fake = meshio.Mesh(
        _POINTS, [meshio.CellBlock("hexahedron", _HEXES)], cell_sets={"1": [np.array([0, 1])]}
    )
    with patch("tifem.Mesh.Mesh_base.meshio.read", return_value=fake):
        mesh = MeshClass_base(hex_mesh_file, factor=1.0)
    cs = mesh.El_dict["hexahedron"]["cell_sets"]
    assert list(cs) == [1]
    assert cs[1].dtype == np.int32
    np.testing.assert_array_equal(np.sort(cs[1]), [0, 1])


def test_cell_set_names_colliding_on_region_id_raise(hex_mesh_file):
    fake = meshio.Mesh(
        _POINTS[:8],
        [meshio.CellBlock("hexahedron", _HEXES[:1])],
        cell_sets={"1": [np.array([0])], "region_1": [np.array([0])]},
    )
    with (
        patch("tifem.Mesh.Mesh_base.meshio.read", return_value=fake),
        pytest.raises(ValueError, match="same integer region ID"),
    ):
        MeshClass_base(hex_mesh_file, factor=1.0)


@pytest.fixture
def cylinder_mesh_file(tmp_path):
    """Two HEX8 stacked along z (z in [0, 2]) with bottom/top quad faces."""
    nodes = np.array(
        [[x, y, z] for z in (0.0, 1.0, 2.0) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))],
        dtype=np.float64,
    )
    hexes = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [4, 5, 6, 7, 8, 9, 10, 11]], dtype=np.int32)
    quads = np.array([[0, 1, 2, 3], [8, 9, 10, 11]], dtype=np.int32)
    path = tmp_path / "cylinder.vtk"
    meshio.vtk.write(str(path), meshio.Mesh(nodes, [("quad", quads), ("hexahedron", hexes)]))
    return str(path)


@pytest.mark.parametrize(
    ("kwargs", "z_max"), [({"factor": 0.5}, 1.0), ({"factor": 1.0}, 2.0), ({}, 2e-3)]
)
def test_cylinder_factor_scales_coordinates(cylinder_mesh_file, kwargs, z_max):
    from tifem.Mesh.Mesh_scripts.Mesh_class_cylinder import MeshClass_Cyl

    m = MeshClass_Cyl(cylinder_mesh_file, **kwargs)
    assert np.isclose(m.XYZnp[:, 2].max(), z_max, atol=1e-10)
    assert np.isclose(m.XYZnp[:, 2].min(), 0.0, atol=1e-10)


def test_cylinder_surfaces_and_face_connectivity(cylinder_mesh_file):
    from tifem.Mesh.Mesh_scripts.Mesh_class_cylinder import MeshClass_Cyl

    m = MeshClass_Cyl(cylinder_mesh_file, factor=1.0)
    assert isinstance(m, MeshClass_base)
    assert (m.Nnodes, m.NELM) == (12, 2)
    assert set(m.surfaces["bottom"].tolist()) == {0, 1, 2, 3}
    assert set(m.surfaces["top"].tolist()) == {8, 9, 10, 11}
    for key in ("top", "bottom"):
        if key in m.face_connectivity:
            assert m.face_connectivity[key].shape[1] == 4
    if "top" in m.face_connectivity:
        np.testing.assert_allclose(m.XYZnp[m.face_connectivity["top"].ravel(), 2], 2.0, atol=1e-6)
