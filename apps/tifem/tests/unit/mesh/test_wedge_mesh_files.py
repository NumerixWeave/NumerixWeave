"""Wedge meshes read from files reach the element in the table's node order.

Files of known geometry are written by hand (``_helpers.wedge_mesh``), never with meshio:

* meshio hands every wedge over in the Abaqus order (base counter-clockwise seen from the top),
  from Abaqus ``.inp`` and Gmsh ``.msh`` 2.2 and 4.1. This pins the order the reader relies
  on, per format. VTK ``.vtk`` and ``.vtu`` files carry no element sets and are refused at
  validation;
* the element sets of each format, Gmsh's named and unnamed physical volumes with and without
  bounding entities among them, reach the materials of a validated Law configuration through
  the material assignment;
* the reader gives every element its nodes in the table's order, for the example table and for
  the same element with its nodes numbered from another corner, and every Jacobian is
  positive; node labels in the file other than 1..n change nothing;
* node sets, element sets and side sets (mixed triangles and quadrilaterals) keep their
  members;
* an inverted or degenerate element is refused by its number, also where ``det J`` is negative
  or zero only between the corners and integration points; the exact smallest ``det J`` agrees
  with dense sampling on random wedges. A mesh with another volume cell is refused, and so is
  a file format whose wedge order is not established.
"""

from __future__ import annotations

import json

import meshio
import numpy as np
import pytest
from _helpers import wedge_mesh as wm
from _helpers.law_package import install_elements, law_packages
from pydantic import ValidationError

from ticonstit.user_law.element_table import ElementTable
from tifem.capabilities.mesh_check import mesh_findings
from tifem.capabilities.support.mesh import probe
from tifem.Mesh.Mesh_base import MeshClass_base, resolve_regions, table_cell_sets
from tifem.Mesh.table_cells import (
    file_format_problem,
    jacobian_determinants,
    shape_problems,
    smallest_determinants,
    table_order,
)
from tifem.Sim_managers.allocation import mat_phys_id_builder
from tifem.Sim_managers.config.schema import SimConfig

WEDGE6_FILE = law_packages.root_of(law_packages.ELEMENT_PROJECT) / "elements/wedge6.json"
FORMATS = ["inp", "msh-2.2", "msh-4.1"]
# A local renumbering of the wedge: new node a is the example table's node ROTATION[a].
ROTATION = [2, 0, 1, 5, 3, 4]


@pytest.fixture(scope="module")
def table():
    return ElementTable.from_file(WEDGE6_FILE)


def _rotated_table():
    """The example wedge with its nodes numbered from another corner of each triangle."""
    document = json.loads(WEDGE6_FILE.read_text("utf-8"))
    inverse = [ROTATION.index(a) for a in range(6)]
    document["node_coords"] = [document["node_coords"][a] for a in ROTATION]
    for rule in document["rules"].values():
        rule["N"] = [[row[a] for a in ROTATION] for row in rule["N"]]
        rule["dN"] = [[row[a] for a in ROTATION] for row in rule["dN"]]
    document["faces"] = [
        {**f, "nodes": [inverse[a] for a in f["nodes"]]} for f in document["faces"]
    ]
    document["edges"] = [[inverse[a] for a in e] for e in document["edges"]]
    for key in ("vtk", "abaqus"):
        document[key]["permutation"] = [inverse[a] for a in document[key]["permutation"]]
    return ElementTable.from_bytes(json.dumps(document).encode(), name="wedge6_rotated")


def _write(fmt, folder, nodes, wedges, **sets):
    suffix, _, version = fmt.partition("-")
    path = folder / f"mesh.{suffix}"
    if suffix == "msh":
        return wm.write_msh(path, nodes, wedges, version=version)
    if suffix == "inp":
        return wm.write_inp(path, nodes, wedges, **sets)
    return wm.WRITERS[f".{suffix}"](path, nodes, wedges)


def _read(path, table):
    return MeshClass_base(str(path), factor=None, table=table)


@pytest.mark.parametrize("fmt", FORMATS)
def test_meshio_hands_wedges_over_in_the_abaqus_order(tmp_path, fmt):
    # one wedge whose nodes the file lists in a scrambled order: position i holds corner
    # SCRAMBLE[i] of the Abaqus wedge (0, 0, 0), (1, 0, 0), (0, 1, 0), then z = 1
    corners = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)], float)
    scramble = [4, 0, 5, 2, 1, 3]
    nodes = corners[scramble]
    abaqus = [[scramble.index(c) for c in range(6)]]
    mesh = meshio.read(str(_write(fmt, tmp_path, nodes, abaqus)))
    (cell,) = mesh.cells_dict["wedge"]
    np.testing.assert_array_equal(mesh.points[cell], corners)


def _mesh(seed=3):
    return wm.wedge_grid(2, 2, 1, size=(2.0e-3, 2.0e-3, 1.0e-3), perturb=0.12, seed=seed)


@pytest.mark.parametrize("rotated", [False, True], ids=["example table", "rotated table"])
@pytest.mark.parametrize("fmt", FORMATS)
def test_the_reader_gives_each_element_its_nodes_in_the_table_order(tmp_path, table, fmt, rotated):
    if rotated:
        table = _rotated_table()
    nodes, wedges, _ = _mesh()
    mesh = _read(_write(fmt, tmp_path, nodes, wedges), table)
    assert mesh.el_type_names == ["wedge"] and mesh.NELM == len(wedges) == 8
    conn = mesh.El_dict["wedge"]["connectivity"]
    np.testing.assert_array_equal(mesh.XYZnp, nodes)
    # the table's node a sits at the corner of its own reference coordinates
    expected = wedges[:, ROTATION] if rotated else wedges
    np.testing.assert_array_equal(table_order(table), ROTATION if rotated else np.arange(6))
    np.testing.assert_array_equal(conn, expected)
    assert jacobian_determinants(mesh.XYZnp, conn, table).min() > 0.0


def test_node_labels_of_the_file_are_not_taken_for_positions(tmp_path, table):
    nodes, wedges, _ = _mesh()
    labels = np.random.default_rng(2).permutation(len(nodes)) * 7 + 101
    mesh = _read(wm.write_inp(tmp_path / "labels.inp", nodes, wedges, node_ids=labels), table)
    np.testing.assert_array_equal(mesh.XYZnp, nodes)
    np.testing.assert_array_equal(mesh.El_dict["wedge"]["connectivity"], wedges)


@pytest.mark.parametrize("rotated", [False, True], ids=["example table", "rotated table"])
def test_node_element_and_side_sets_keep_their_members(tmp_path, table, rotated):
    if rotated:
        table = _rotated_table()
    nodes, wedges, labels = _mesh()
    nsets = {"bottom": np.flatnonzero(labels[:, 2] == 0), "corner": np.array([0, 5])}
    elsets = {"7": np.array([1, 2, 6])}
    # side set: the top triangles of two wedges and one side quadrilateral
    top = [list(wedges[0, 3:]), list(wedges[5, 3:])]
    side = [[wedges[0, 0], wedges[0, 1], wedges[0, 4], wedges[0, 3]]]
    surfaces = {"skin": top + side, "lid": top}
    path = wm.write_inp(tmp_path / "sets.inp", nodes, wedges, nsets=nsets, elsets=elsets,
                        surfaces=surfaces)  # fmt: skip
    mesh = _read(path, table)
    for name, ids in nsets.items():
        np.testing.assert_array_equal(np.sort(mesh.point_sets[name]), np.sort(ids))
    cell_sets = mesh.El_dict["wedge"]["cell_sets"]
    np.testing.assert_array_equal(cell_sets[0], np.arange(len(wedges)))
    np.testing.assert_array_equal(cell_sets[7], elsets["7"])
    np.testing.assert_array_equal(mesh.surfaces["lid"], top)
    skin = mesh.mixed_surfaces["skin"]
    np.testing.assert_array_equal(skin["triangle"], top)
    np.testing.assert_array_equal(skin["quad"], side)
    # the elements of a set are the same elements, now in the table's order
    conn = mesh.El_dict["wedge"]["connectivity"]
    for e in elsets["7"]:
        assert sorted(conn[e]) == sorted(wedges[e])


def _two_bricks():
    nodes, wedges, _ = wm.wedge_grid(2, 1, 1, size=(2.0, 1.0, 1.0))
    return nodes, wedges


@pytest.mark.parametrize("fmt", ["inp", "msh-4.1"])
def test_an_inverted_element_is_refused_by_its_number(tmp_path, table, fmt):
    nodes, wedges = _two_bricks()
    wedges = wedges.copy()
    wedges[2] = wedges[2][list(wm.REVERSED_BASE)]  # its base runs the other way round
    with pytest.raises(ValueError, match=r"1 inverted wedge element\(s\) .* mesh file order: 2 "):
        _read(_write(fmt, tmp_path, nodes, wedges), table)


def test_a_degenerate_element_is_refused_by_its_number(tmp_path, table):
    nodes, wedges = _two_bricks()
    nodes = np.vstack([nodes, nodes[wedges[3, :3]]])  # a copy of the base of wedge 3 ...
    wedges = wedges.copy()
    wedges[3, 3:] = len(nodes) - 3 + np.arange(3)  # ... is its top: no height
    with pytest.raises(ValueError, match=r"1 degenerate wedge element\(s\) .*: 3 \(det J <="):
        _read(wm.write_inp(tmp_path / "flat.inp", nodes, wedges), table)


# Abaqus order. The top triangle leans out so far that det J is negative around mid-height,
# while it is positive at the six corners and at the six points of the rule.
_BULGE = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1.5, 0, 1), (0, -0.7, 1)]
# The same with -1 for both: det J is exactly 0 on the whole mid-height cross-section.
_PINCH = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1.0, 0, 1), (0, -1.0, 1)]


def _dense_minimum(nodes, conn, table, n_side=16, n_height=201, chunk=50):
    """Smallest det J over a grid of the triangle (corners and edges included) x heights."""
    tri = [(i / n_side, j / n_side) for i in range(n_side + 1) for j in range(n_side + 1 - i)]
    heights = np.linspace(-1.0, 1.0, n_height)
    points = np.array([(a, b, z) for a, b in tri for z in heights])
    _, dN = table.shape_functions(points)
    x = np.asarray(nodes, dtype=float)[np.asarray(conn)]
    return np.concatenate(
        [
            np.linalg.det(np.einsum("eai,pak->epik", x[i : i + chunk], dN)).min(axis=1)
            for i in range(0, len(x), chunk)
        ]
    )


@pytest.mark.parametrize(
    ("corners", "kind"), [(_BULGE, "inverted"), (_PINCH, "degenerate")],
    ids=["negative inside", "zero inside"],
)  # fmt: skip
def test_det_j_between_the_sampled_points_decides(tmp_path, table, corners, kind):
    nodes = np.asarray(corners, dtype=float)
    conn = np.arange(6)[None, :]
    assert jacobian_determinants(nodes, conn, table).min() > 0.15  # the samples see nothing
    smallest = smallest_determinants(nodes, conn, table)[0]
    dense = _dense_minimum(nodes, conn, table)[0]
    if kind == "inverted":
        # the stationary point lies just off mid-height, where det J = -0.01875; the grid of
        # heights 0.01 apart misses the minimum by less than 1e-5
        assert smallest < -0.01875 and smallest <= dense < smallest + 1e-5
    else:
        assert smallest == pytest.approx(0.0, abs=1e-15) and dense == pytest.approx(0.0, abs=1e-15)
    (problem,) = shape_problems(nodes, conn, table)
    assert problem.startswith(f"1 {kind} wedge element(s)")
    with pytest.raises(ValueError, match=rf"1 {kind} wedge element\(s\) .* order: 0 \("):
        _read(wm.write_inp(tmp_path / "bad.inp", nodes, [list(range(6))]), table)


def test_the_exact_smallest_det_j_agrees_with_dense_sampling(table):
    # unit wedges whose top nodes move mostly sideways: many fold through their height
    rng = np.random.default_rng(11)
    unit = np.array([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)], float)
    n = 400
    move = rng.normal(0.0, 0.8, (n, 6, 3))
    move[:, :, 2] *= 0.2
    move[:, :3] *= 0.2
    nodes = (unit[None] + move).reshape(-1, 3)
    conn = np.arange(6 * n).reshape(n, 6)
    exact = smallest_determinants(nodes, conn, table)
    dense = _dense_minimum(nodes, conn, table)
    sampled = jacobian_determinants(nodes, conn, table).min(axis=1)
    scale = np.abs(dense).max()
    # the exact minimum lies below every sample, and the dense grid comes close to it
    assert np.all(exact <= dense + 1e-12 * scale)
    assert np.all(exact <= sampled + 1e-12 * scale)
    assert np.max(dense - exact) < 1e-4 * scale
    assert np.array_equal(exact < -1e-4 * scale, dense < -1e-4 * scale)
    # inverted elements in the search that corners and rule points pass
    assert np.count_nonzero((exact < 0.0) & (sampled > 0.0)) >= 3


def test_many_bad_elements_are_counted_and_the_first_named(tmp_path, table):
    nodes, wedges, _ = wm.wedge_grid(4, 2, 1)
    wedges = wedges[:, list(wm.REVERSED_BASE)]
    with pytest.raises(ValueError, match=r"16 inverted .*: 0, 1, 2, 3, 4 and 11 more"):
        _read(wm.write_inp(tmp_path / "all.inp", nodes, wedges), table)


def test_a_mesh_with_another_volume_cell_is_refused(tmp_path, table):
    nodes, wedges = _two_bricks()
    path = wm.write_inp(tmp_path / "mixed.inp", nodes, wedges)
    _, hexes, _ = wm.hex_grid(2, 1, 1, size=(2.0, 1.0, 1.0))
    text = path.read_text().replace("*ELSET, ELSET=0", "*ELEMENT, TYPE=C3D8\n" + "\n".join(
        f"{100 + e}, " + ", ".join(str(a + 1) for a in h) for e, h in enumerate(hexes)
    ) + "\n*ELSET, ELSET=0")  # fmt: skip
    path.write_text(text)
    with pytest.raises(ValueError, match=r"holds \['hexahedron'\] cells beside its wedge cells"):
        _read(path, table)


def test_a_format_without_an_established_wedge_order_is_refused(tmp_path, table):
    assert file_format_problem("mesh.inp") is None and file_format_problem("A.MSH") is None
    problem = file_format_problem("mesh.med")
    assert "established for .inp, .msh files only (got '.med')" in problem
    nodes, wedges = _two_bricks()
    path = wm.write_inp(tmp_path / "mesh.inp", nodes, wedges)
    target = tmp_path / "mesh.abq"
    target.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match=r"files only \(got '\.abq'\)"):
        MeshClass_base(str(target), factor=None, table=table)


# --- element sets of each format, through the material assignment ---------------------------

LAW = {"name": "Chaboche", "params": {"sigma0": 200.0e6, "Q": 100.0e6, "b": 10.0,
                                      "backstress": [{"C": 60.0e9, "gamma": 600.0}]}}  # fmt: skip


def _config(mesh_file, regions, folder):
    card = {"id": 0, "regions": list(regions), "type": "Law", "Physical": {"rho": 7850.0},
            "Elastic": {"E": 200.0e9, "nu": 0.3}, "Law": LAW}  # fmt: skip
    return {
        "name": "wedge_regions",
        "allow_experimental": True,
        "mesh": {"file": str(mesh_file), "element_type": "wedge6", "table_element": "wedge6"},
        "physics": {"mechanics": {"enabled": True, "formulation": "small_strain",
                                  "analysis_type": "quasi_static"}},
        "materials": [card],
        "boundary_conditions": {"dirichlet": [], "loads": []},
        "solver": {"time": {"total": 1.0, "dt": 0.1, "n_steps": 10},
                   "mechanical": {"type": "newton_krylov", "linear_solver": "gmres",
                                  "preconditioner": "diagonal"}},
        "output": {"directory": str(folder / "out"), "fields": [], "format": "npz"},
        "optimization": {"ti_type": "f64"},
    }  # fmt: skip


# (writer, its options, the region IDs of the left and the right brick)
REGION_FILES = {
    "inp": ("inp", {}, (1, 2)),
    "msh-2.2 named": ("msh", {"version": "2.2"}, (1, 2)),
    "msh-2.2 unnamed": ("msh", {"version": "2.2", "names": False}, (1, 2)),
    "msh-4.1 named": ("msh", {"version": "4.1", "bounding": 6}, (1, 2)),
    "msh-4.1 unnamed": ("msh", {"version": "4.1", "names": False, "bounding": 6}, (1, 2)),
    # names that are no number: IDs by order, as for Abaqus element sets
    "msh-4.1 words": ("msh", {"version": "4.1", "names": {1: "steel", 2: "alu"}, "bounding": 6},
                      (0, 1)),
    "msh-2.2 words": ("msh", {"version": "2.2", "names": {1: "steel", 2: "alu"}}, (0, 1)),
    # IDs in the order $PhysicalNames lists the names, not by tag, in both versions
    "msh-2.2 words out of tag order": ("msh", {"version": "2.2", "names": {2: "steel", 1: "alu"}},
                                       (1, 0)),
    "msh-4.1 words out of tag order": ("msh", {"version": "4.1", "names": {2: "steel", 1: "alu"},
                                               "bounding": 6}, (1, 0)),
    # a name of the author's that starts with gmsh: is a set like any other
    "msh-4.1 a gmsh: name": ("msh", {"version": "4.1", "names": {1: "gmsh:steel", 2: "alu"},
                                     "bounding": 6}, (0, 1)),
    "msh-2.2 a gmsh: name": ("msh", {"version": "2.2", "names": {1: "gmsh:steel", 2: "alu"}},
                             (0, 1)),
}  # fmt: skip


@pytest.mark.parametrize("case", list(REGION_FILES))
def test_the_element_sets_of_each_format_reach_the_materials(tmp_path, monkeypatch, table, case):
    install_elements(tmp_path / "site", monkeypatch)
    writer, options, (left, right) = REGION_FILES[case]
    nodes, wedges = _two_bricks()  # wedges 0, 1 fill the brick x < 1, wedges 2, 3 the other
    brick = np.array([1, 1, 2, 2])
    if writer == "inp":
        path = wm.write_inp(tmp_path / "m.inp", nodes, wedges,
                            elsets={"1": np.array([0, 1]), "2": np.array([2, 3])})  # fmt: skip
    else:
        path = wm.write_msh(tmp_path / "m.msh", nodes, wedges, physical=brick, **options)
    mesh = _read(path, table)
    centre_x = mesh.XYZnp[mesh.El_dict["wedge"]["connectivity"]].mean(axis=1)[:, 0]
    # the one Law card takes both regions: every element; the left one alone: the left brick
    mat_id, _ = mat_phys_id_builder.build(SimConfig(**_config(path, [left, right], tmp_path)), mesh)
    np.testing.assert_array_equal(mat_id, np.zeros(4))
    right_brick = np.flatnonzero(centre_x > 1.0).tolist()
    assert len(right_brick) == 2
    with pytest.raises(mat_phys_id_builder.ConfigError) as info:
        mat_phys_id_builder.build(SimConfig(**_config(path, [left], tmp_path)), mesh)
    assert (
        f"2 element(s) have no material assignment. First unassigned element indices: {right_brick}"
        in str(info.value)
    )
    # gmsh's metadata is no element set, and the capability inspection gives the reader's IDs
    regions = {left, right} | ({0} if writer == "inp" else set())  # the writer's set 0: all
    assert set(mesh.El_dict["wedge"]["cell_sets"]) == regions
    assert not any(str(k).startswith("gmsh:bounding") for k in mesh.surfaces)
    assert probe(path).volume_tags == sorted(regions)
    # nor does the check of a case against its mesh object to the element type or the regions
    findings = mesh_findings(SimConfig(**_config(path, [left, right], tmp_path)))
    assert [f.code for f in findings] == ["tifem.mesh.not_held"]


def test_gmsh_sets_of_a_table_mesh_leave_out_the_bounding_entities_only():
    """Every set but ``gmsh:bounding_entities`` stays, physical surfaces among them, whatever
    its name; the volume groups come in the order of ``$PhysicalNames``, the blocks of one
    group joined."""
    cells = [meshio.CellBlock("wedge", np.zeros((2, 6), int)),
             meshio.CellBlock("triangle", np.zeros((1, 3), int)),
             meshio.CellBlock("wedge", np.zeros((3, 6), int))]  # fmt: skip
    field_data = {"gmsh:base": np.array([5, 2]), "upper": np.array([9, 3]),
                  "lower": np.array([4, 3])}  # fmt: skip
    cell_sets = {
        "gmsh:base": [np.arange(0), np.arange(1), np.arange(0)],
        "upper": [np.arange(0), np.arange(0), np.arange(3)],
        "lower": [np.arange(2), np.arange(0), np.arange(0)],
        "gmsh:bounding_entities": [np.array([1, 2]), np.array([3]), np.array([4, 5])],
    }
    physical = [np.full(2, 4), np.full(1, 5), np.full(3, 9)]
    mesh = meshio.Mesh(np.zeros((6, 3)), cells, cell_data={"gmsh:physical": physical},
                       field_data=field_data, cell_sets=cell_sets)  # fmt: skip
    sets = table_cell_sets(mesh, "m.msh")
    assert list(sets) == ["gmsh:base", "upper", "lower"]
    assert {k: {et: v.tolist() for et, v in by.items()} for k, by in sets.items()} == {
        "gmsh:base": {"triangle": [0]},
        "upper": {"wedge": [2, 3, 4]},
        "lower": {"wedge": [0, 1]},
    }
    assert resolve_regions(sets, {"wedge"}) == {"upper": 0, "lower": 1}
    # version 2.2: no cell sets from meshio, the same sets from the tags in the same order
    mesh.cell_sets = {}
    sets = table_cell_sets(mesh, "m.msh")
    assert list(sets) == ["gmsh:base", "upper", "lower"]
    assert sets["gmsh:base"]["triangle"].tolist() == [0]
    assert sets["upper"]["wedge"].tolist() == [2, 3, 4]
    assert sets["lower"]["wedge"].tolist() == [0, 1]


# (version, names of the volume groups, the surface tag, its name, the face set's name)
SURFACE_FILES = {
    "2.2 named": ("2.2", True, 7, "lid", "lid"),
    "2.2 unnamed": ("2.2", False, 7, None, "gmsh:physical:7"),
    "4.1 named": ("4.1", True, 7, "lid", "lid"),
    "4.1 unnamed": ("4.1", False, 7, None, "gmsh:physical:7"),
    # Gmsh numbers the groups of each dimension on their own: surface 2 beside volume 2
    "2.2 unnamed, the tag of a volume": ("2.2", False, 2, None, "gmsh:physical:2"),
    "4.1 unnamed, the tag of a volume": ("4.1", False, 2, None, "gmsh:physical:2"),
}


@pytest.mark.parametrize("case", list(SURFACE_FILES))
def test_gmsh_surface_groups_of_a_table_mesh_are_face_sets(tmp_path, table, case):
    """The triangles and quadrilaterals of a physical surface group, named or not, in both
    versions, are a face set of the table mesh, which a pressure takes; the volume groups
    stay the regions."""
    from types import SimpleNamespace

    from tifem.Sim_managers.factories.bc_factory import table_pressure_faces

    version, names, tag, name, face_set = SURFACE_FILES[case]
    nodes, wedges = _two_bricks()
    top = [list(w[3:]) for w in wedges]
    side = [[wedges[0, 0], wedges[0, 1], wedges[0, 4], wedges[0, 3]]]
    path = wm.write_msh(tmp_path / "m.msh", nodes, wedges, version=version,
                        physical=np.array([1, 1, 2, 2]), names=names, faces=top + side,
                        face_physical=tag, face_names=None if name is None else {tag: name})  # fmt: skip
    mesh = _read(path, table)
    assert set(mesh.El_dict["wedge"]["cell_sets"]) == {1, 2}
    faces = mesh.mixed_surfaces[face_set]
    np.testing.assert_array_equal(faces["triangle"], top)
    np.testing.assert_array_equal(faces["quad"], side)
    owned = table_pressure_faces(SimpleNamespace(type="pressure", region=face_set), mesh)
    assert sum(len(nodes) for nodes, _owner in owned.values()) == len(top) + len(side)


@pytest.mark.parametrize("suffix", [".vtk", ".vtu"])
def test_vtk_files_of_wedges_are_refused_at_validation(tmp_path, monkeypatch, suffix):
    install_elements(tmp_path / "site", monkeypatch)
    nodes, wedges = _two_bricks()
    path = wm.WRITERS[suffix](tmp_path / f"m{suffix}", nodes, wedges)
    with pytest.raises(ValidationError) as info:
        SimConfig(**_config(path, [0], tmp_path))
    text = str(info.value)
    assert f"a {suffix} file carries no element sets" in text
    assert "a Law card needs a region" in text and "write the mesh as .inp or .msh" in text
