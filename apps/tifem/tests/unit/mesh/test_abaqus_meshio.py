"""tifem's Abaqus reader against meshio 5.3: the same mesh where meshio reads a file right, and
the right mesh or a refusal where meshio misreads it.

Same mesh (points, cell blocks and their order, set names, their order and members): the
committed example meshes, meshes written by ``tools/gen_fem_meshes.py``, by tiprpo's voxel and
cohesive writers, by Gmsh and by meshio itself, and the wedge files of the wedge tests. Among
them are files with a set on every ``*ELEMENT`` line and files with several ``*ELEMENT``
blocks. Gmsh's second-order files use CPS6, which meshio does not know: they are compared
with meshio on a copy that names the same cell STRI65. On random files of one part, one
instance and element sets in both scopes that meshio reads right, the region IDs are the same
or tifem refuses the file.

Misread: each test shows meshio's wrong result from the file, so that a meshio that reads the
file right is noticed, and then what tifem's reader makes of it.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import meshio
import numpy as np
import pytest
from _helpers import wedge_mesh as wm
from _helpers.abaqus_files import mesh_differences

from tifem.Mesh.abaqus import AbaqusInputError, read_abaqus

PUBLIC = Path(__file__).resolve().parents[5]
EXAMPLE_MESHES = [
    PUBLIC / "examples/fem/demos" / name
    for name in (
        "22_layered_ply_orientation/meshes/layered_ply_4.inp",
        "23_oriented_fibre_hgo/meshes/hgo_block.inp",
        "24_cohesive_interface/meshes/two_block_cohesive.inp",
    )
]


def _agree(path):
    read, expected = read_abaqus(path), meshio.read(path)
    assert mesh_differences(read, expected) == [], path
    return read


def _write(tmp_path, lines, name="mesh.inp"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


# --- same mesh ------------------------------------------------------------------------------


@pytest.mark.parametrize("path", EXAMPLE_MESHES, ids=lambda p: p.name)
def test_the_committed_example_meshes(path):
    mesh = _agree(path)
    assert len(mesh.points) and mesh.cells


@pytest.fixture(scope="module")
def gmsh():
    """gmsh, initialized without the user's option files and finalized after the module."""
    try:
        import gmsh
    except (ImportError, OSError):  # OSError: a system library of the wheel is missing
        if os.environ.get("NW_REQUIRE_GMSH") == "1":
            pytest.fail("NW_REQUIRE_GMSH=1 but gmsh cannot be imported", pytrace=False)
        pytest.skip("gmsh missing; set NW_REQUIRE_GMSH=1 to make this a failure")
    if not gmsh.isInitialized():
        gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    yield gmsh
    if gmsh.isInitialized():
        gmsh.finalize()


@pytest.fixture(scope="module")
def generator(gmsh):
    sys.path.insert(0, str(PUBLIC / "tools"))
    try:
        yield importlib.import_module("gen_fem_meshes")
    finally:
        sys.path.remove(str(PUBLIC / "tools"))


@pytest.mark.parametrize(
    ("geometry", "kwargs"),
    [("gen_block", {"h_mm": 8.0}), ("gen_notched_bar", {"h_mm": 0.25, "n_z": 2}),
     ("gen_impact_bar", {"h_mm": 2.5, "n_z": 6}), ("gen_block_eighth", {"h_mm": 8.0})],
)  # fmt: skip
def test_meshes_of_gen_fem_meshes(tmp_path, generator, geometry, kwargs):
    path = tmp_path / f"{geometry}.inp"
    getattr(generator, geometry)(out_inp=path, **kwargs)
    mesh = _agree(path)
    assert mesh.cell_sets and mesh.point_sets


def _gmsh_box(gmsh, order, hexes):
    gmsh.clear()
    gmsh.model.add("box")
    box = gmsh.model.occ.addBox(0, 0, 0, 1, 2, 1)
    gmsh.model.occ.synchronize()
    if hexes:
        for _dim, tag in gmsh.model.getEntities(1):
            gmsh.model.mesh.setTransfiniteCurve(tag, 3)
        for _dim, tag in gmsh.model.getEntities(2):
            gmsh.model.mesh.setTransfiniteSurface(tag)
            gmsh.model.mesh.setRecombine(2, tag)
        gmsh.model.mesh.setTransfiniteVolume(box)
    gmsh.model.addPhysicalGroup(3, [box], name="body")
    gmsh.model.addPhysicalGroup(2, [1, 2], name="ends")
    gmsh.model.addPhysicalGroup(2, [3], name="side")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.6)
    gmsh.option.setNumber("Mesh.SaveGroupsOfNodes", 1)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)  # 20-node hexahedra
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.setOrder(order)


@pytest.mark.parametrize(
    ("order", "hexes"), [(1, False), (1, True), (2, False), (2, True)],
    ids=["tet4", "hex8", "tet10", "hex20"],
)  # fmt: skip
def test_meshes_written_by_gmsh(tmp_path, gmsh, order, hexes):
    """A set on every *ELEMENT line, several *ELEMENT blocks, node sets of the groups."""
    _gmsh_box(gmsh, order, hexes)
    path = tmp_path / "gmsh.inp"
    gmsh.write(str(path))
    text = path.read_text()
    assert text.count("*ELEMENT") >= 4 and text.count("ELSET=") >= text.count("*ELEMENT")
    if "type=CPS6" in text or "type=CPS8" in text:
        with pytest.raises(SystemExit):  # meshio exits when a reader fails
            meshio.read(path)
        read = read_abaqus(path)
        renamed = _write(tmp_path, [text.replace("type=CPS6", "type=STRI65").replace(
            "type=CPS8", "type=S8R")], "renamed.inp")  # fmt: skip
        assert mesh_differences(read, meshio.read(renamed)) == []
    else:
        read = _agree(path)
    assert {"body", "ends", "side"} <= set(read.cell_sets) and read.point_sets


def test_meshes_written_by_tiprpo(tmp_path):
    from tiprpo.pre.mesh import (
        insert_cohesive_interface,
        point_set_box,
        voxel_hex8_mesh,
        write_cohesive_mesh,
        write_voxel_hex8_mesh,
    )

    labels = np.zeros((2, 3, 4), dtype=int)
    labels[:, :, 2:] = 1
    voxels = voxel_hex8_mesh(labels, spacing=(1.0, 0.5, 0.25))
    for face_cells in (False, True):
        path = write_voxel_hex8_mesh(tmp_path / f"voxels_{face_cells}.inp", voxels,
                                     face_cells=face_cells)  # fmt: skip
        mesh = _agree(path)
        assert len(mesh.cells) == (2 if face_cells else 1)

    z = voxels.points[voxels.cells].mean(axis=1)[:, 2]
    layer = np.searchsorted(np.unique(z), z)
    ins = insert_cohesive_interface(voxels.points, voxels.cells, layer, [2])
    fix = point_set_box(ins.points, (-1, -1, -0.1), (9, 9, 0.1))
    path = tmp_path / "cohesive.inp"
    write_cohesive_mesh(path, ins, point_sets={"fix": fix}, cell_regions=layer)
    mesh = _agree(path)
    assert [c.type for c in mesh.cells] == ["hexahedron", "quad"]
    assert {"COH", "COH_top", "0", "3"} <= set(mesh.cell_sets)


def test_meshes_written_by_meshio(tmp_path):
    rng = np.random.default_rng(4)
    points = rng.random((30, 3))
    cells = [("hexahedron", rng.integers(0, 30, (5, 8))), ("quad", rng.integers(0, 30, (4, 4))),
             ("triangle", rng.integers(0, 30, (3, 3))), ("tetra10", rng.integers(0, 30, (2, 10)))]  # fmt: skip
    empty = np.zeros(0, dtype=int)
    cell_sets = {
        "1": [np.array([0, 2, 4]), empty, empty, empty],
        "2": [np.array([1, 3]), empty, empty, empty],
        "lid": [empty, np.array([0, 3]), empty, empty],
        "tris": [empty, empty, np.array([2, 0]), empty],
        "quadratic": [empty, empty, empty, np.array([1])],
    }
    point_sets = {"fix": np.array([0, 5, 9]), "pull": np.array([29])}
    path = tmp_path / "meshio.inp"
    meshio.write(path, meshio.Mesh(points, cells, point_sets=point_sets, cell_sets=cell_sets),
                 file_format="abaqus")  # fmt: skip
    mesh = _agree(path)
    assert list(mesh.cell_sets) == ["1", "2", "lid", "tris", "quadratic"]


def test_the_wedge_files_of_the_wedge_tests(tmp_path):
    nodes, wedges, _ = wm.wedge_grid(2, 2, 1)
    top = [list(map(int, w[3:])) for w in wedges[:3]]
    side = [[0, 1, 10, 9], [1, 2, 11, 10]]
    path = wm.write_inp(tmp_path / "w.inp", nodes, wedges, nsets={"base": [0, 1, 2, 3]},
                        elsets={"left": [0, 1, 2], "right": [5, 6, 7]},
                        surfaces={"lid": top + side})  # fmt: skip
    mesh = _agree(path)
    assert [c.type for c in mesh.cells] == ["wedge", "triangle", "quad"]
    labels = wm.write_inp(tmp_path / "labels.inp", nodes, wedges, node_ids=np.arange(len(nodes)) * 7 + 3)  # fmt: skip
    _agree(labels)


def test_a_set_on_every_element_line_and_several_blocks_of_one_type(tmp_path):
    nodes = ["*NODE"] + [f"{k + 1}, {k}, {k % 3}, {k % 2}" for k in range(12)]
    lines = [*nodes, "*ELEMENT, TYPE=C3D8, ELSET=lower", "1, 1, 2, 3, 4, 5, 6, 7, 8"]
    lines += ["*ELEMENT, TYPE=C3D8, ELSET=upper", "2, 5, 6, 7, 8, 9, 10, 11, 12"]
    lines += ["*ELEMENT, TYPE=S4, ELSET=bottom", "3, 1, 2, 3, 4", "*ELEMENT, TYPE=S4, ELSET=top"]
    lines += ["4, 9, 10, 11, 12", "*ELSET, ELSET=body", "1, 2"]
    mesh = _agree(_write(tmp_path, lines))
    assert list(mesh.cell_sets) == ["body", "lower", "upper", "bottom", "top"]


_LAYOUT_NAMES = ["region_0", "region_1", "Region_2", "1", "3", "Core", "Skin", "CORE"]


def _layout_file(rng, path):
    """A random file of one part, one instance and element sets in both scopes, and the sets
    it means for Abaqus: ``{(scope, name key): (first spelling, element numbers)}``."""
    n = 6
    lines = ["*Part, name=P", "*Node"]
    labels = 1
    for z in (0.0, 1.0):
        for y in (0.0, 1.0):
            for x in range(n + 1):
                lines.append(f"{labels}, {x}., {y}, {z}")
                labels += 1

    def hexes(e):  # element e of a row of unit cubes along x, nodes numbered as above
        a = e  # first node of the element in the row of nodes
        row = n + 1
        return [
            a,
            a + 1,
            a + 1 + row,
            a + row,
            *(k + 2 * row for k in (a, a + 1, a + 1 + row, a + row)),
        ]

    sets: dict[tuple[str, str], tuple[str, set[int]]] = {}

    def add(scope, name, members):
        sets.setdefault((scope, name.upper()), (name, set()))[1].update(members)

    cuts = sorted(rng.choice(np.arange(1, n), size=int(rng.integers(1, 3)), replace=False))
    for first, last in zip([0, *cuts], [*cuts, n], strict=True):
        members = list(range(first + 1, last + 1))
        name = _LAYOUT_NAMES[rng.integers(len(_LAYOUT_NAMES))] if rng.random() < 0.6 else None
        lines.append("*Element, type=C3D8" + (f", elset={name}" if name else ""))
        lines += [f"{e}, " + ", ".join(map(str, hexes(e))) for e in members]
        if name:
            add("part", name, members)
    for _ in range(int(rng.integers(0, 4))):
        name = _LAYOUT_NAMES[rng.integers(len(_LAYOUT_NAMES))]
        members = sorted(
            rng.choice(np.arange(1, n + 1), size=int(rng.integers(1, 4)), replace=False)
        )
        lines += [f"*Elset, elset={name}", ", ".join(map(str, members))]
        add("part", name, members)
    lines += ["*End Part", "*Assembly, name=A", "*Instance, name=I, part=P", "*End Instance"]
    for _ in range(int(rng.integers(1, 4))):
        name = _LAYOUT_NAMES[rng.integers(len(_LAYOUT_NAMES))]
        same = sets.get(("part", name.upper()))
        if same and rng.random() < 0.6:
            members = sorted(same[1])  # the members of the part's set: one set
        else:
            members = sorted(
                rng.choice(np.arange(1, n + 1), size=int(rng.integers(1, 4)), replace=False)
            )
        lines += [f"*Elset, elset={name}, instance=I", ", ".join(map(str, members))]
        add("assembly", name, members)
    path.write_text("\n".join([*lines, "*End Assembly"]) + "\n")
    return sets


def _meshio_is_right(expected, sets):
    """Whether meshio's element sets are those the file means: one set per name, as meshio
    has no scopes, under the same spelling and with the same members."""
    by_key: dict[str, tuple[str, set[int]]] = {}
    for (_, key), (spelling, members) in sets.items():
        other = by_key.setdefault(key, (spelling, members))
        if other[1] != members or other[0] != spelling:
            return False  # two sets for Abaqus, or one under two spellings for meshio
    meant = {spelling: {e - 1 for e in members} for spelling, members in by_key.values()}
    starts = np.cumsum([0, *(len(c.data) for c in expected.cells)])
    found = {}
    for name, blocks in expected.cell_sets.items():
        found[name] = {int(starts[k] + r) for k, rows in enumerate(blocks) for r in rows}
    return found == meant


def _regions(mesh):
    from tifem.Mesh.Mesh_base import resolve_regions

    try:
        return resolve_regions(mesh.cell_sets_dict, {"hexahedron"})
    except ValueError as error:  # two names of one region number
        return str(error)


def test_region_ids_of_part_and_assembly_files_that_meshio_reads_right(tmp_path):
    # where meshio reads such a file right, its region IDs (which decide the materials) are
    # tifem's, or tifem refuses the file
    compared = refused = 0
    for seed in range(500):
        path = tmp_path / f"layout_{seed}.inp"
        sets = _layout_file(np.random.default_rng(seed), path)
        expected = meshio.read(path)
        if not _meshio_is_right(expected, sets):
            continue
        try:
            read = read_abaqus(path)
        except AbaqusInputError:
            refused += 1
            continue
        assert _regions(read) == _regions(expected), (seed, path.read_text())
        compared += 1
    assert compared >= 100 and refused <= compared // 10, (compared, refused)


# --- misread by meshio ------------------------------------------------------------------------

NODES = ["*NODE"] + [f"{k + 1}, {k}.0, {k % 3}.0, {k % 2}.0" for k in range(16)]
HEX = ["1, 1, 2, 3, 4, 5, 6, 7, 8", "2, 5, 6, 7, 8, 9, 10, 11, 12",
       "3, 9, 10, 11, 12, 13, 14, 15, 16"]  # fmt: skip


def test_a_comment_inside_an_element_block(tmp_path):
    path = _write(tmp_path, [*NODES, "*ELEMENT, TYPE=C3D8", HEX[0], "** the next two", *HEX[1:]])
    assert len(meshio.read(path).cells[0].data) == 1  # meshio ends the block at the comment
    assert len(read_abaqus(path).cells[0].data) == 3


def test_a_comment_inside_a_node_set(tmp_path):
    path = _write(tmp_path, [*NODES, "*NSET, NSET=fix", "1, 2", "** and two more", "3, 4"])
    assert meshio.read(path).point_sets["fix"].tolist() == [0, 1]
    assert read_abaqus(path).point_sets["fix"].tolist() == [0, 1, 2, 3]


def test_a_set_named_on_an_element_line_after_an_unnamed_block(tmp_path):
    lines = [*NODES, "*ELEMENT, TYPE=C3D8", HEX[0], "*ELEMENT, TYPE=C3D8, ELSET=lid", *HEX[1:]]
    path = _write(tmp_path, lines)
    # meshio gives the set to the first block, the unnamed one
    assert [s.tolist() for s in meshio.read(path).cell_sets["lid"]] == [[0, 1], []]
    assert [s.tolist() for s in read_abaqus(path).cell_sets["lid"]] == [[], [0, 1]]


def test_a_set_named_on_two_element_lines(tmp_path):
    lines = [
        *NODES,
        "*ELEMENT, TYPE=C3D8, ELSET=body",
        HEX[0],
        "*ELEMENT, TYPE=S4",
        "4, 1, 2, 3, 4",
    ]
    lines += ["*ELEMENT, TYPE=C3D8, ELSET=BODY", *HEX[1:]]
    path = _write(tmp_path, lines)
    found = meshio.read(path).cell_sets
    assert sorted(found) == ["BODY", "body"]  # two sets, the second on the wrong block
    assert [s.tolist() for s in found["BODY"]] == [[], [0, 1], []]
    assert [s.tolist() for s in read_abaqus(path).cell_sets["body"]] == [[0], [], [0, 1]]


PART = ["*Part, name=P", *NODES, "*Element, type=C3D8", *HEX, "*End Part", "*Assembly, name=A"]


def test_two_instances_and_their_element_sets(tmp_path):
    lines = [*PART, "*Instance, name=I1, part=P", "*End Instance", "*Instance, name=I2, part=P"]
    lines += ["0., 0., 10.", "*End Instance", "*Elset, elset=upper, instance=I2", "3"]
    lines += ["*End Assembly"]
    path = _write(tmp_path, lines)
    mesh = meshio.read(path)  # one copy of the part, and the set of the second on it
    assert len(mesh.points) == 16 and [s.tolist() for s in mesh.cell_sets["upper"]] == [[2]]
    with pytest.raises(AbaqusInputError, match=r"line 27: a second \*INSTANCE"):
        read_abaqus(path)


def test_an_instance_moved_by_a_translation(tmp_path):
    path = _write(tmp_path, [*PART, "*Instance, name=I, part=P", "5., 0., 0.", "*End Instance",
                             "*End Assembly"])  # fmt: skip
    assert meshio.read(path).points[0].tolist() == [0.0, 0.0, 0.0]  # not moved
    with pytest.raises(AbaqusInputError, match="line 26: the instance has a translation"):
        read_abaqus(path)


def test_numbers_of_an_instance_in_an_assembly_set(tmp_path):
    lines = [*PART, "*Instance, name=I, part=P", "*End Instance", "*Nset, nset=fix"]
    lines += ["I.1, I.2", "*Elset, elset=two, instance=I", "1, 2", "*End Assembly"]
    path = _write(tmp_path, lines)
    assert meshio.read(path).point_sets["fix"].tolist() == []  # taken for a set name and lost
    mesh = read_abaqus(path)
    assert mesh.point_sets["fix"].tolist() == [0, 1]
    assert [s.tolist() for s in mesh.cell_sets["two"]] == [[0, 1]]


def test_element_sets_inside_an_included_file(tmp_path):
    _write(tmp_path, [*NODES, "*ELEMENT, TYPE=C3D8", *HEX, "*ELSET, ELSET=upper", "2, 3"], "in.inp")
    path = _write(tmp_path, ["*HEADING", "*INCLUDE, INPUT=in.inp"])
    assert "upper" not in meshio.read(path).cell_sets
    assert [s.tolist() for s in read_abaqus(path).cell_sets["upper"]] == [[1, 2]]


def test_two_set_names_on_one_line(tmp_path):
    lines = [*NODES, "*ELEMENT, TYPE=C3D8", *HEX, "*ELSET, ELSET=A", "1", "*ELSET, ELSET=B", "3"]
    lines += ["*ELSET, ELSET=both", "A, B"]
    path = _write(tmp_path, lines)
    # meshio nests the members of A, a list per block, as one entry, and leaves B out
    (nested,) = meshio.read(path).cell_sets["both"]
    assert [a.tolist() for a in nested] == [[0]]
    assert [s.tolist() for s in read_abaqus(path).cell_sets["both"]] == [[0, 2]]


def test_node_sets_of_set_names(tmp_path):
    path = _write(tmp_path, [*NODES, "*NSET, NSET=a", "1, 2", "*NSET, NSET=b", "a, 5"])
    assert meshio.read(path).point_sets["b"].tolist() == []  # the line is taken for a name
    assert read_abaqus(path).point_sets["b"].tolist() == [0, 1, 4]


def test_a_repeated_set_definition(tmp_path):
    path = _write(tmp_path, [*NODES, "*NSET, NSET=fix", "1, 2", "*NSET, NSET=fix", "7"])
    assert meshio.read(path).point_sets["fix"].tolist() == [6]  # the second replaces the first
    assert read_abaqus(path).point_sets["fix"].tolist() == [0, 1, 6]


def test_a_set_over_two_blocks_written_by_meshio(tmp_path):
    rng = np.random.default_rng(1)
    cells = [("hexahedron", rng.integers(0, 20, (3, 8))), ("hexahedron", rng.integers(0, 20, (2, 8)))]  # fmt: skip
    sets = {"1": [np.array([0, 2]), np.array([1])]}
    written = meshio.Mesh(rng.random((20, 3)), cells, cell_sets=sets)
    path = tmp_path / "two.inp"
    meshio.write(path, written, file_format="abaqus")  # two *ELSET, ELSET=1 keywords
    assert [s.tolist() for s in meshio.read(path).cell_sets["1"]] == [[], [1]]
    assert mesh_differences(read_abaqus(path), written) == []


def test_two_node_blocks(tmp_path):
    path = _write(tmp_path, [*NODES[:9], "*NODE", *NODES[9:], "*ELEMENT, TYPE=C3D8", HEX[2]])
    assert len(meshio.read(path).points) == 8  # the second block replaces the first
    assert len(read_abaqus(path).points) == 16


def test_a_node_set_on_the_node_line(tmp_path):
    path = _write(tmp_path, ["*NODE, NSET=all", *NODES[1:]])
    assert meshio.read(path).point_sets == {}
    assert read_abaqus(path).point_sets["all"].tolist() == list(range(16))


def test_an_element_set_naming_an_element_that_does_not_exist(tmp_path):
    path = _write(tmp_path, [*NODES, "*ELEMENT, TYPE=C3D8", *HEX, "*ELSET, ELSET=e", "2, 9"])
    assert [s.tolist() for s in meshio.read(path).cell_sets["e"]] == [[1]]  # 9 dropped
    with pytest.raises(AbaqusInputError, match="line 23: the element set 'e' names the element 9"):
        read_abaqus(path)


# --- every reader of tifem ----------------------------------------------------------------------


@pytest.mark.taichi
def test_every_reader_of_tifem_takes_inp_files_from_the_abaqus_reader(tmp_path, skip_if_no_taichi):
    """A comment inside the element block hides two of the three elements from meshio."""
    from tifem.capabilities.results import _mesh_file
    from tifem.capabilities.support.mesh import probe
    from tifem.Mesh.Mesh_base import MeshClass_base
    from tifem.Mesh.Mesh_scripts.Mesh_class_cylinder import MeshClass_Cyl
    from tifem.parallel.local_mesh import GlobalMesh

    lines = [*NODES, "*ELEMENT, TYPE=C3D8", HEX[0], "** the next two", *HEX[1:]]
    lines += ["*ELSET, ELSET=1", "1, 2, 3", "*ELEMENT, TYPE=S4, ELSET=bottom", "4, 1, 2, 3, 4"]
    lines += ["*ELEMENT, TYPE=S4, ELSET=top", "5, 13, 14, 15, 16"]
    path = _write(tmp_path, lines)
    assert len(meshio.read(path).cells[0].data) == 1
    assert MeshClass_base(str(path), factor=None).NELM == 3
    assert MeshClass_Cyl(str(path), factor=None).NELM == 3
    assert len(GlobalMesh.read(path).connectivity) == 3
    assert probe(path).elements == {"hex8": 3}
    assert len(_mesh_file(path).cells[0].data) == 3
