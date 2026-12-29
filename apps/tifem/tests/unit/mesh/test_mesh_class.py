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


def test_blocks_of_one_element_type_are_joined(tmp_path: Path) -> None:
    """An Abaqus file with one *ELEMENT block per part holds the elements of both parts."""
    path = tmp_path / "parts.inp"
    nodes = "".join(f"{i}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(_POINTS, start=1))
    parts = "".join(
        f"*ELEMENT, TYPE=C3D8, ELSET={part}\n{part}, {', '.join(str(n + 1) for n in row)}\n"
        for part, row in enumerate(_HEXES, start=1)
    )
    path.write_text(f"*NODE\n{nodes}{parts}")
    mesh = MeshClass_base(str(path))
    assert mesh.NELM == 2 and mesh.el_type_names == ["hexahedron"]
    entry = mesh.El_dict["hexahedron"]
    np.testing.assert_array_equal(entry["connectivity"], _HEXES)
    assert {name: ids.tolist() for name, ids in entry["cell_sets"].items()} == {1: [0], 2: [1]}


def test_the_boundary_tags_of_a_gmsh_file_are_no_region(tmp_path: Path) -> None:
    """Meshio returns the tags of the faces around a Gmsh volume as if they were a cell set."""
    mesh = meshio.Mesh(
        _POINTS,
        [("hexahedron", _HEXES)],
        cell_sets={"matrix": [np.array([0, 1])], "gmsh:bounding_entities": [np.array([-5, 4])]},
    )
    with patch("tifem.Mesh.Mesh_base.read_mesh_file", return_value=mesh):
        read = MeshClass_base("cell.msh")
    assert list(read.El_dict["hexahedron"]["cell_sets"]) == [0]
    assert read.El_dict["hexahedron"]["cell_sets"][0].tolist() == [0, 1]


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
    with patch("tifem.Mesh.Mesh_base.read_mesh_file", return_value=fake):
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
        patch("tifem.Mesh.Mesh_base.read_mesh_file", return_value=fake),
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


# --- face sets of more than one face type --------------------------------------------------
# Two HEX20 elements stacked in z, each with its own nodes, so the top face of the lower one
# and the bottom face of the upper one coincide: a cohesive seam authored as two face sets.
_HEX20_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                (0, 4), (1, 5), (2, 6), (3, 7)]  # fmt: skip
_UNIT = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)] * 2, float) + np.repeat(
    [[0, 0, 0], [0, 0, 1]], 4, axis=0
)


def _hex20_points(z0):
    corners = _UNIT + np.array([0.0, 0.0, z0])
    return np.vstack([corners, [0.5 * (corners[a] + corners[b]) for a, b in _HEX20_EDGES]])


def _seam_file(tmp_path, bottom_extra=False, top_extra=True, top_name="seam_top", top=None,
               bottom=None):  # fmt: skip
    """Abaqus file of the two HEX20 elements; ``seam`` is the lower element's top face (S8R),
    ``top_name`` the upper element's bottom face; ``*_extra`` adds an S3 triangle to a set.
    ``top`` and ``bottom`` replace the member lines of a set; element 6 is an S9R5 face."""
    points = np.vstack([_hex20_points(0.0), _hex20_points(1.0)])
    lower, upper = np.arange(20) + 1, np.arange(20, 40) + 1
    lines = ["*NODE"] + [f"{i + 1}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(points)]
    lines += ["*ELEMENT, TYPE=C3D20"]
    lines += [f"{e + 1}, " + ", ".join(map(str, c)) for e, c in enumerate((lower, upper))]
    seam_face = [lower[a] for a in (4, 5, 6, 7, 12, 13, 14, 15)]
    seam_top_face = [upper[a] for a in (0, 1, 2, 3, 8, 9, 10, 11)]
    lines += ["*ELEMENT, TYPE=S8R", "3, " + ", ".join(map(str, seam_face))]
    lines += ["4, " + ", ".join(map(str, seam_top_face))]
    lines += ["*ELEMENT, TYPE=S3", f"5, {upper[4]}, {upper[5]}, {upper[6]}"]
    lines += ["*ELEMENT, TYPE=S9R5", "6, " + ", ".join(map(str, upper[:9]))]
    lines += ["*ELSET, ELSET=region_1", "1, 2"]
    lines += ["*ELSET, ELSET=seam", *(bottom or ["3, 5" if bottom_extra else "3"])]
    lines += [f"*ELSET, ELSET={top_name}", *(top or ["4, 5" if top_extra else "4"])]
    path = tmp_path / "seam.inp"
    path.write_text("\n".join(lines) + "\n")
    return str(path), seam_face, seam_top_face


def test_a_seam_of_one_face_type_pairs_its_quad8_faces(tmp_path):
    path, seam_face, seam_top_face = _seam_file(tmp_path, top_extra=False)
    mesh = MeshClass_base(path, factor=1.0)
    assert mesh.populate_cohesive_block("seam") is True
    expected = np.array([seam_face + seam_top_face]) - 1
    np.testing.assert_array_equal(mesh.El_dict["seam"]["connectivity"], expected)


@pytest.mark.parametrize(
    ("bottom_extra", "top_extra", "top_name", "refused"),
    [
        (False, True, "seam_top", "top face set 'seam_top'"),
        (False, True, "SEAM_TOP", "top face set 'seam_top'"),
        (True, False, "seam_top", "bottom face set 'seam'"),
    ],
    ids=["top", "top in other case", "bottom"],
)
def test_a_cohesive_face_set_of_two_face_types_is_refused_by_name(
    tmp_path, bottom_extra, top_extra, top_name, refused
):
    """A mixed set is not in ``surfaces``: it must not pass as missing, and a missing top set
    must not leave the 8-node bottom set to pass as an already paired quad4 interface."""
    path, _, _ = _seam_file(tmp_path, bottom_extra, top_extra, top_name)
    mesh = MeshClass_base(path, factor=1.0)
    found = top_name if top_extra else "seam"
    assert set(mesh.mixed_surfaces[found]) == {"quad8", "triangle"}
    with pytest.raises(RuntimeError, match=rf"{refused}.*\(1 quad8, 1 triangle\)") as error:
        mesh.populate_cohesive_block("seam")
    assert repr(found) in str(error.value)
    assert "seam" not in mesh.El_dict


# a set the file defines without members
_HIDDEN = ["** upper interface"]


@pytest.mark.parametrize(
    ("top", "bottom", "refused"),
    [
        (_HIDDEN, None, r"top face set 'seam_top'.*defines the set 'seam_top', but it holds no "
                        r"faces"),
        (["4, 6"], None, r"top face set 'seam_top'.*a type tifem does not read \(1 quad9\)"),
        (["6"], None, r"top face set 'seam_top'.*a type tifem does not read \(1 quad9\)"),
        (None, ["** lower interface"], r"bottom face set 'seam'.*holds no faces"),
        (None, ["3, 6"], r"bottom face set 'seam'.*a type tifem does not read \(1 quad9\)"),
    ],
    ids=["top empty", "top with a quad9", "top of a quad9", "bottom empty",
         "bottom with a quad9"],
)  # fmt: skip
def test_a_cohesive_face_set_read_short_is_refused_by_name(tmp_path, top, bottom, refused):
    """Not the pre-paired fallback: the 8-node bottom set alone would pass as an already paired
    quad4 interface, and a set with a quad9 would lose that face."""
    path, _, _ = _seam_file(tmp_path, top_extra=False, top=top, bottom=bottom)
    mesh = MeshClass_base(path, factor=1.0)
    with pytest.raises(RuntimeError, match=refused):
        mesh.populate_cohesive_block("seam")
    assert "seam" not in mesh.El_dict


def test_a_cohesive_block_the_file_does_not_define_is_not_found(tmp_path):
    path, _, _ = _seam_file(tmp_path, top_extra=False)
    mesh = MeshClass_base(path, factor=1.0)
    assert mesh.populate_cohesive_block("crack") is False


def test_an_interface_region_of_two_face_types_is_refused_by_name(tmp_path):
    from types import SimpleNamespace

    from tifem.Sim_managers.factories.cohesive_regions import select_rows

    path, _, _ = _seam_file(tmp_path, bottom_extra=True, top_extra=False)
    mesh = MeshClass_base(path, factor=1.0)
    region = SimpleNamespace(name="weak", selector="element_set", element_set="SEAM")
    with pytest.raises(ValueError, match=r"face set 'seam' .* \(1 quad8, 1 triangle\)"):
        select_rows(
            0,
            region,
            connectivity=np.arange(16)[None, :],
            coords=mesh.XYZnp,
            surfaces=mesh.surfaces,
            point_sets=mesh.point_sets,
            mixed_surfaces=mesh.mixed_surfaces,
        )


def test_a_radiation_surface_of_two_face_types_is_refused_by_name(tmp_path):
    from tifem.bc_loads.radiation import RadiationBC

    path, _, _ = _seam_file(tmp_path)
    mesh = MeshClass_base(path, factor=1.0)
    with pytest.raises(ValueError, match=r"'seam_top' holds faces of more than one type"):
        RadiationBC().set_bc_from_surface(mesh, "seam_top")


# --- Abaqus files -------------------------------------------------------------------------------
_NODES = "*NODE\n" + "".join(
    f"{i + 1}, {x}, {y}, {z}\n" for i, (x, y, z) in enumerate(_POINTS.tolist())
)
_HEX_ROWS = "".join(f"{e + 1}, " + ", ".join(str(a + 1) for a in h) + "\n" for e, h in
                    enumerate(_HEXES))  # fmt: skip
_QUAD = "3, 1, 2, 3, 4\n"
_TET = "4, 2, 9, 10, 11\n"


def _inp(tmp_path, text, name="sets.inp"):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


# --- volume cells the run cannot use ----------------------------------------------------------
_WEDGE_ROWS = "21, 9, 10, 2, 11, 12, 6\n"  # a wedge beside the hexahedra (nodes 1-based)


@pytest.mark.parametrize(
    ("volume", "extra", "members", "found"),
    [
        ("*ELEMENT, TYPE=C3D8\n" + _HEX_ROWS, "*ELEMENT, TYPE=C3D6\n" + _WEDGE_ROWS
         + "22, 9, 10, 3, 11, 12, 7\n", "1, 2, 21", "2 wedge"),
        ("*ELEMENT, TYPE=C3D4\n" + _TET, "*ELEMENT, TYPE=C3D6\n" + _WEDGE_ROWS, "4, 21",
         "1 wedge"),
    ],
    ids=["hex8 and wedges", "tet4 and a wedge"],
)  # fmt: skip
def test_volume_cells_the_run_cannot_use_are_refused_by_type_and_count(
    tmp_path, volume, extra, members, found
):
    path = _inp(tmp_path, _NODES + volume + extra + f"*ELSET, ELSET=1\n{members}\n")
    with pytest.raises(ValueError) as error:
        MeshClass_base(path, factor=1.0)
    message = str(error.value)
    assert f"holds volume cells this run cannot use: {found}; they would be left out" in message
    assert "runs on tetrahedron, tetrahedron10, hexahedron, hexahedron20 cells" in message
    assert "mesh.element_type: wedge6" in message


def test_face_line_and_point_cells_beside_the_volume_cells_are_kept(tmp_path):
    body = ("*ELEMENT, TYPE=C3D8RH\n" + _HEX_ROWS + "*ELEMENT, TYPE=CAX4P\n" + _QUAD
            + "*ELEMENT, TYPE=S4\n5, 5, 6, 7, 8\n*ELEMENT, TYPE=T3D2\n6, 1, 2\n"
            + "*ELSET, ELSET=1\n1, 2\n*ELSET, ELSET=lid\n5\n")  # fmt: skip
    mesh = MeshClass_base(_inp(tmp_path, _NODES + body), factor=1.0)
    assert mesh.el_type_names == ["hexahedron"] and mesh.NELM == 2
    np.testing.assert_array_equal(mesh.surfaces["lid"], [[4, 5, 6, 7]])
