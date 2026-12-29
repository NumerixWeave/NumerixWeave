"""tifem's reader of Abaqus input files: what it reads and what it refuses by file and line.

Files are written by hand. Each feature is checked against the mesh the file describes:
comments and blank lines anywhere, case, spaces, quoted names, continued keyword and element
lines, node and element numbers out of order and with gaps, node and element sets (numbers,
names of earlier sets, GENERATE, repeated definitions, two spellings of one name), includes,
data lines from INPUT= files, one part with one instance, the element types, Latin-1 and
UTF-8 comments, and data parsed in chunks. Every refusal names the file and the line.
"""

from __future__ import annotations

import meshio
import numpy as np
import pytest
from _helpers.abaqus_files import mesh_differences

from tifem.Mesh import abaqus
from tifem.Mesh.abaqus import ELEMENT_TYPES, REFUSED_KEYWORDS, AbaqusInputError, read_abaqus
from tifem.Mesh.mesh_files import read_mesh_file

# two unit cubes side by side along x, nodes 1..12 (x fastest, then y, then z)
CUBE_NODES = [(x, y, z) for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)]
HEXES = [[1, 2, 5, 4, 7, 8, 11, 10], [2, 3, 6, 5, 8, 9, 12, 11]]


def _nodes(labels=None):
    labels = labels or range(1, 13)
    return ["*NODE"] + [f"{n}, {x}, {y}, {z}" for n, (x, y, z) in zip(labels, CUBE_NODES)]


def _hexes(numbers=(1, 2)):
    return ["*ELEMENT, TYPE=C3D8"] + [
        f"{e}, " + ", ".join(map(str, h)) for e, h in zip(numbers, HEXES, strict=True)
    ]


def _write(tmp_path, lines, name="mesh.inp"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def _read(tmp_path, lines, name="mesh.inp"):
    return read_abaqus(_write(tmp_path, lines, name))


def _refused(tmp_path, lines, line, match, name="mesh.inp"):
    path = _write(tmp_path, lines, name)
    with pytest.raises(AbaqusInputError, match=match) as error:
        read_abaqus(path)
    assert str(error.value).startswith(f"{path}, line {line}: "), str(error.value)
    return str(error.value)


def _sets(mesh):
    cells = {k: [np.asarray(v).tolist() for v in b] for k, b in mesh.cell_sets.items()}
    return cells, {k: np.asarray(v).tolist() for k, v in mesh.point_sets.items()}


def test_a_plain_file_gives_the_mesh_it_lists(tmp_path):
    mesh = _read(tmp_path, [*_nodes(), *_hexes(), "*NSET, NSET=left", "1, 4, 7, 10"])
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    assert mesh.points.dtype == np.float64
    (block,) = mesh.cells
    assert block.type == "hexahedron" and block.data.dtype == np.int64
    np.testing.assert_array_equal(block.data, np.array(HEXES) - 1)
    assert _sets(mesh) == ({}, {"left": [0, 3, 6, 9]})
    assert mesh.point_sets["left"].dtype == np.int32


def test_comments_blank_lines_case_spaces_and_continued_lines(tmp_path):
    lines = [
        "** a heading comment", "", "*heading", "a title line", "*Node",
        "1 , 0.0 , 0.0 , 0.0", "** inside the block", "", *_nodes()[2:7],
        "   ", *_nodes()[7:],
        "  *element ,  type = c3d8r ,", "  ELSET = Left Block",
        f"1, {', '.join(map(str, HEXES[0][:4]))},", "** a comment inside an element",
        f"   {', '.join(map(str, HEXES[0][4:]))}",
        "*ELEMENT, TYPE=C3D8,", "** a comment between a keyword line and its end",
        'ELSET="right block, quoted"', f"2, {', '.join(map(str, HEXES[1]))}",
        "*nset, nset = Bottom, generate", "1, 6", "*NSET, NSET=\"a set\"", "1,", "2,",
    ]  # fmt: skip
    mesh = _read(tmp_path, lines)
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    assert [c.type for c in mesh.cells] == ["hexahedron", "hexahedron"]
    np.testing.assert_array_equal(np.concatenate([c.data for c in mesh.cells]), np.array(HEXES) - 1)
    assert _sets(mesh) == (
        {"Left Block": [[0], []], "right block, quoted": [[], [0]]},
        {"Bottom": [0, 1, 2, 3, 4, 5], "a set": [0, 1]},
    )


def test_missing_coordinates_are_zero_and_blank_ones_too(tmp_path):
    lines = ["*NODE", "1", "2, 1.5", "3, 1.5, 2.5", "4, 1, , 3", "5, 1, 2, 3,", "*NODE", "6,,,"]
    mesh = _read(tmp_path, lines)
    np.testing.assert_array_equal(
        mesh.points, [[0, 0, 0], [1.5, 0, 0], [1.5, 2.5, 0], [1, 0, 3], [1, 2, 3], [0, 0, 0]]
    )


def test_node_and_element_numbers_in_any_order_and_with_gaps(tmp_path):
    labels = [90, 3, 41, 7, 1000, 2, 55, 8, 12, 600, 31, 4]
    renumber = dict(zip(range(1, 13), labels, strict=True))
    lines = [*_nodes(labels), "*ELEMENT, TYPE=C3D8"]
    lines += [f"{e}, " + ", ".join(str(renumber[a]) for a in h) for e, h in zip((70, 5), HEXES)]
    lines += ["*ELSET, ELSET=second", "5", "*NSET, NSET=s", "1000, 90"]
    mesh = _read(tmp_path, lines)
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    np.testing.assert_array_equal(mesh.cells[0].data, np.array(HEXES) - 1)
    assert _sets(mesh) == ({"second": [[1]]}, {"s": [4, 0]})


def test_an_element_may_continue_over_lines(tmp_path):
    corners = [1, 2, 5, 4, 7, 8, 11, 10]
    lines = _nodes() + ["*NODE"] + [f"{100 + k}, {k}, 9, 9" for k in range(12)]
    mids = list(range(100, 112))
    nodes = corners + mids
    lines += ["*ELEMENT, TYPE=C3D20R", "1, " + ", ".join(map(str, nodes[:15])) + ","]
    lines += [", ".join(map(str, nodes[15:]))]
    lines += ["2, " + ", ".join(map(str, nodes[:7]))]  # no trailing comma
    lines += [", ".join(map(str, nodes[7:14])), ", ".join(map(str, nodes[14:]))]
    lines += ["3, " + ", ".join(map(str, nodes))]  # all on one line, as meshio writes
    mesh = _read(tmp_path, lines)
    (block,) = mesh.cells
    rows = [k - 1 for k in corners] + list(range(12, 24))
    np.testing.assert_array_equal(block.data, [rows] * 3)


def test_sets_by_name_generate_flags_and_repeated_definitions(tmp_path):
    lines = [*_nodes(), *_hexes((10, 20))]
    lines += ["*NSET, NSET=A, INTERNAL", "9, 3, 3, 1", "*NSET, NSET=a", "2, 9"]
    lines += ["*NSET, NSET=B, GENERATE", "4, 8, 2", "11, 12", "*NSET, NSET=C", "B, 1, a"]
    lines += ["*ELSET, ELSET=E1, GENERATE", "10, 20, 10", "*ELSET, ELSET=E2", "20"]
    lines += ["*ELSET, ELSET=e2", "E2, E1"]
    cells, nodes = _sets(_read(tmp_path, lines))
    # spelling of the first definition, members once at their first place, in file order
    assert nodes == {"A": [8, 2, 0, 1], "B": [3, 5, 7, 10, 11], "C": [3, 5, 7, 10, 11, 0, 8, 2, 1]}
    assert cells == {"E1": [[0, 1]], "E2": [[1, 0]]}


def test_unsorted_sets_keep_their_order_and_repeats(tmp_path):
    # Abaqus keeps an UNSORTED set as listed, repeats included (a node paired twice)
    lines = [*_nodes(), *_hexes(), "*NSET, NSET=pair, UNSORTED", "1, 2, 1", "*NSET, NSET=Pair"]
    lines += ["3, 1", "*NSET, NSET=sorted", "pair, 2", "*NSET, NSET=again, UNSORTED", "pair, 2"]
    lines += ["*ELSET, ELSET=faces, UNSORTED", "2, 1, 2", "*ELSET, ELSET=f, UNSORTED, GENERATE"]
    lines += ["1, 2", "1, 2"]
    lines[lines.index("*NSET, NSET=Pair")] = "*NSET, NSET=Pair, UNSORTED"
    cells, nodes = _sets(_read(tmp_path, lines))
    assert nodes == {
        "pair": [0, 1, 0, 2, 0], "sorted": [0, 1, 2], "again": [0, 1, 0, 2, 0, 1]
    }  # fmt: skip
    assert cells == {"faces": [[1, 0, 1]], "f": [[0, 1, 0, 1]]}


def test_an_unsorted_element_set_that_goes_back_across_blocks_is_refused(tmp_path):
    # two bottom faces in two blocks and their top faces in one: the mesh keeps the members of
    # a set block by block, so 12, 11 would become 11, 12 and pair each face with the wrong one
    lines = ["*NODE", *(f"{k}, {k % 3}., {k // 3 % 3}., {k // 9}." for k in range(1, 13))]
    lines += ["*ELEMENT, TYPE=S3", "11, 1, 2, 3", "*ELEMENT, TYPE=S3", "12, 4, 5, 6"]
    lines += ["*ELEMENT, TYPE=S3", "21, 1, 2, 3", "22, 4, 5, 6"]
    top = ["*ELSET, ELSET=joint_top, UNSORTED", "22, 21"]
    _refused(
        tmp_path, [*lines, "*ELSET, ELSET=joint, UNSORTED", "12, 11", *top], 21,
        "set 'joint' is UNSORTED .* takes the element 11 of an earlier \\*ELEMENT block after "
        "the element 12; tifem keeps the members of a set block by block",
    )  # fmt: skip
    # sorted by number across the blocks the other way: element 5 in the second block
    swapped = [*lines[:13], "*ELEMENT, TYPE=S3", "11, 1, 2, 3", "*ELEMENT, TYPE=S3", "5, 4, 5, 6"]
    mixed = ["*ELSET, ELSET=m, UNSORTED", "11", "*ELSET, ELSET=m", "5"]
    _refused(tmp_path, [*swapped, *mixed], 18, "'m' is UNSORTED \\(or sorted by number", "m.inp")
    # in the order of the blocks, repeats included, an UNSORTED set is kept
    good = [*lines, "*ELSET, ELSET=joint, UNSORTED", "11, 11, 12, 22, 21", *top]
    assert _sets(_read(tmp_path, good, "good.inp"))[0] == {
        "joint": [[0, 0], [0], [1, 0]], "joint_top": [[], [], [1, 0]]
    }  # fmt: skip
    # a set without UNSORTED keeps the order of the file in each block, as meshio does
    plain = [*lines, "*ELSET, ELSET=joint", "12, 11"]
    assert _sets(_read(tmp_path, plain, "plain.inp"))[0] == {"joint": [[0], [0], []]}


def test_a_set_defined_with_and_without_unsorted_is_sorted_without_repeats(tmp_path):
    # Abaqus sorts a set that has a definition without UNSORTED, repeats left out; nodes and
    # elements numbered out of order show that it sorts by number, not by row
    nodes = _nodes([12, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1])
    lines = [*nodes, "*ELEMENT, TYPE=C3D8, ELSET=E", "20, 12, 2, 5, 4, 7, 8, 11, 10"]
    lines += ["10, 2, 3, 6, 5, 8, 9, 1, 11", "*NSET, NSET=S, UNSORTED", "2, 1, 2"]
    lines += ["*NSET, NSET=S", "1, 2, 3", "*NSET, NSET=N, UNSORTED", "5, 3, 5"]
    lines += ["*NODE, NSET=n", "13, 0, 0, 0", "*NSET, NSET=keep, UNSORTED", "S, 4, 4"]
    lines += ["*ELSET, ELSET=f, UNSORTED", "20, 10, 20", "*ELSET, ELSET=f", "20"]
    lines += ["*ELSET, ELSET=E, UNSORTED", "10, 20", "*NSET, NSET=plain", "3, 1, 3, 2"]
    lines += ["*NSET, NSET=plain", "1, 5", "*NSET, NSET=late, UNSORTED", "4, 2, 4"]
    lines += ["*NSET, NSET=early, UNSORTED", "late", "*NSET, NSET=late", "3"]
    cells, nodes = _sets(_read(tmp_path, lines))
    # rows: node 1 is row 11, node 12 row 0; element 20 is row 0, element 10 row 1
    assert nodes == {
        "S": [11, 1, 2], "N": [2, 4, 12], "keep": [11, 1, 2, 3, 3], "plain": [2, 11, 1, 4],
        "late": [1, 2, 3], "early": [3, 1, 3],
    }  # fmt: skip
    assert cells == {"f": [[1, 0]], "E": [[1, 0]]}


def test_nested_sets_do_not_grow(tmp_path, monkeypatch):
    # each level names the one below twice: without sharing the members of a level, the set
    # at level 40 would hold 2**40 copies of its one node
    lines = [*_nodes(), "*NSET, NSET=A0", "1"]
    for k in range(1, 41):
        lines += [f"*NSET, NSET=A{k}", f"A{k - 1}, A{k - 1}"]
    lines += ["*NSET, NSET=U, UNSORTED", "A40, A40, A40"]
    sizes = []
    members = abaqus._Reader.members

    def spy(self, s, upto=None, defs=None):
        rows = members(self, s, upto, defs)
        sizes.append(len(rows))
        return rows

    monkeypatch.setattr(abaqus._Reader, "members", spy)
    nodes = _sets(_read(tmp_path, lines))[1]
    assert nodes["A40"] == [0] and nodes["U"] == [0, 0, 0] and max(sizes) == 3
    # an UNSORTED set grows as the file says; past what an int32 row can count it is refused
    lines = [*_nodes(), "*NSET, NSET=B0, UNSORTED", "1"]
    for k in range(1, 33):
        lines += [f"*NSET, NSET=B{k}, UNSORTED", f"B{k - 1}, B{k - 1}"]
    _refused(tmp_path, lines, 76, "'B31' holds 2147483648 members, more than 2\\*\\*31 - 1")


TETS_POINTS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 1.0)]
TETS = ["*NODE", *(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(TETS_POINTS, 1))]
TETS += ["*ELEMENT, TYPE=C3D4", "1, 1, 2, 3, 4", "2, 2, 3, 4, 5"]


def test_quoted_names_keep_case_and_blanks_and_other_names_do_not(tmp_path):
    from tifem.Mesh.Mesh_base import resolve_regions

    # Abaqus compares a quoted name exactly and any other without case and blanks: "Mat" and
    # "mat" are two element sets and so two materials, Mat A and MatA one set
    lines = [*TETS, '*ELSET, ELSET="Mat"', "1", '*ELSET, ELSET="mat"', "2"]
    lines += ["*ELSET, ELSET=Two A", "1", "*ELSET, ELSET=twoa", "2", '*NSET, NSET="a b"', "1"]
    lines += ['*NSET, NSET=" a b"', "2", "*NSET, NSET=all", '"a b", " a b", 3']
    mesh = _read(tmp_path, lines)
    assert _sets(mesh) == (
        {"Mat": [[0]], "mat": [[1]], "Two A": [[0, 1]]},
        {"a b": [0], " a b": [1], "all": [0, 1, 2]},
    )
    assert resolve_regions(mesh.cell_sets_dict, {"tetrahedron"}) == {"Mat": 0, "mat": 1, "Two A": 2}
    # a name without quotes is kept in upper case by Abaqus: "MAT" is mat, "mat" is not
    same = [*TETS, "*ELSET, ELSET=Mat", "1", '*ELSET, ELSET="MAT"', "2"]
    assert _sets(_read(tmp_path, same))[0] == {"Mat": [[0, 1]]}
    two = [*TETS, "*ELSET, ELSET=mat", "1", '*ELSET, ELSET="mat"', "2"]
    message = _refused(tmp_path, two, 12, "are two sets for Abaqus .* both be kept as 'mat'")
    assert "line 10 are two sets" in message


def test_quoted_region_names_give_the_region_of_the_name(tmp_path):
    from tifem.Mesh.Mesh_base import resolve_regions

    # meshio kept the quotes, so its names fell back to their place: region 0 for "region_1"
    lines = [*TETS, '*ELSET, ELSET="region_1"', "1", '*ELSET, ELSET="region_0"', "2"]
    path = _write(tmp_path, lines)
    assert list(meshio.read(path).cell_sets) == ['"region_1"', '"region_0"']
    mesh = read_abaqus(path)
    assert resolve_regions(mesh.cell_sets_dict, {"tetrahedron"}) == {"region_1": 1, "region_0": 0}


def test_quoted_names_in_set_lines_and_instance_names(tmp_path):
    lines = [*PART[:-1], '*Nset, nset="part set"', "3, 4", "*End Part", "*Assembly, name=A"]
    lines += ['*Instance, name="Block 1", part=block', "*End Instance"]
    lines += ['*Nset, nset=q, instance="Block 1"', "5", "*Nset, nset=both"]
    lines += ['"Block 1"."part set", "Block 1".6, q', "*End Assembly"]
    nodes = _sets(_read(tmp_path, lines))[1]
    assert nodes["both"] == [2, 3, 5, 4] and nodes["part set"] == [2, 3]
    wrong = [*lines[:-2], '"block 1"."part set"', "*End Assembly"]
    _refused(tmp_path, wrong, len(wrong) - 1, 'set "block 1"."part set" is not defined')


def test_the_mesh_inspection_reports_the_region_ids_of_the_solver(tmp_path):
    from tifem.capabilities.support.mesh import probe
    from tifem.Mesh.Mesh_base import MeshClass_base

    # a volume set named region_7 and a face set named 9: the solver's only region is 7
    lines = [*TETS, "*ELEMENT, TYPE=S3", "10, 1, 2, 3", "*ELSET, ELSET=region_7", "1, 2"]
    lines += ["*ELSET, ELSET=9", "10", '*ELSET, ELSET="Mat"', "1", '*ELSET, ELSET="mat"', "2"]
    path = _write(tmp_path, lines[:-4])
    assert probe(path).volume_tags == [7]
    solver = MeshClass_base(str(path), factor=None)
    assert list(solver.El_dict["tetrahedron"]["cell_sets"]) == [7]
    # two quoted names of one spelling but another case are two regions, as for the solver
    path = _write(tmp_path, [*lines[:9], *lines[-4:]], "quoted.inp")
    assert probe(path).volume_tags == [0, 1]
    # a Gmsh file without element sets: the physical volume groups, as before
    msh = tmp_path / "mesh.msh"
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    meshio.write(
        msh,
        meshio.Mesh(
            np.array(TETS_POINTS), [("tetra", tets)],
            cell_data={"gmsh:physical": [np.array([3, 3])], "gmsh:geometrical": [np.array([1, 1])]},
            field_data={"steel": np.array([3, 3])},
        ),
        file_format="gmsh22", binary=False,
    )  # fmt: skip
    assert not meshio.read(msh).cell_sets
    assert probe(msh).volume_tags == [3]


def test_a_set_takes_the_members_its_named_sets_have_at_that_line(tmp_path):
    lines = [*_nodes(), "*NSET, NSET=A", "1", "*NSET, NSET=B", "A", "*NSET, NSET=A", "2"]
    lines += ["*NSET, NSET=A", "A, 3"]
    assert _sets(_read(tmp_path, lines))[1] == {"A": [0, 1, 2], "B": [0]}


def test_a_set_naming_a_set_defined_later_or_nowhere_is_refused(tmp_path):
    later = [*_nodes(), "*NSET, NSET=B", "A", "*NSET, NSET=A", "1"]
    _refused(tmp_path, later, 15, r"node set A is not defined before this line")
    nowhere = [*_nodes(), *_hexes(), "*ELSET, ELSET=all", "1, ghost"]
    _refused(tmp_path, nowhere, 18, r"element set ghost is not defined before this line")
    itself = [*_nodes(), "*NSET, NSET=A", "A, 1"]
    _refused(tmp_path, itself, 15, r"node set A is not defined before")


def test_sets_on_node_and_element_lines(tmp_path):
    lines = ["*NODE, NSET=all", *_nodes()[1:], "*ELEMENT, TYPE=C3D8, ELSET=one", _hexes()[1]]
    lines += ["*ELEMENT, TYPE=C3D8", _hexes()[2], "*ELEMENT, TYPE=C3D8, ELSET=ONE", "3, " + ", ".join(map(str, HEXES[0]))]  # fmt: skip
    lines += ["*ELSET, ELSET=two", "2"]
    cells, nodes = _sets(_read(tmp_path, lines))
    assert nodes == {"all": list(range(12))}
    # *ELSET sets first, then those named on *ELEMENT lines only, as meshio orders them
    assert cells == {"two": [[], [0], []], "one": [[0], [], [0]]}


def test_includes_are_read_in_place_relative_to_the_including_file(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "deeper").mkdir()
    # data lines only: they go on the *NODE block of the including file, and so do the
    # nodes of the second include
    _write(tmp_path, _nodes()[1:7], "sub/first_nodes.inp")
    _write(tmp_path, ["** more nodes", *_nodes()[7:]], "sub/more.inp")
    _write(tmp_path, ["*INCLUDE, INPUT=deeper/elements.inp"], "sub/elements_link.inp")
    _write(tmp_path, [*_hexes(), "*ELSET, ELSET=both", "1, 2"], "sub/deeper/elements.inp")
    lines = ["*NODE", "*INCLUDE, INPUT=sub/first_nodes.inp", "*include,", " input=sub/more.inp"]
    lines += ["*INCLUDE, INPUT=sub/elements_link.inp", "*NSET, NSET=n", "1"]
    mesh = _read(tmp_path, lines)
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    np.testing.assert_array_equal(mesh.cells[0].data, np.array(HEXES) - 1)
    assert _sets(mesh) == ({"both": [[0, 1]]}, {"n": [0]})


def test_a_relative_include_is_looked_up_in_the_folder_of_the_first_file(tmp_path):
    # main.inp includes sub/entry.inp, which includes mesh.inp: Abaqus takes mesh.inp from
    # the folder it runs in, that of main.inp, before the one beside entry.inp
    (tmp_path / "sub").mkdir()
    _write(tmp_path, ["*INCLUDE, INPUT=sub/entry.inp"], "main.inp")
    _write(tmp_path, ["*INCLUDE, INPUT=mesh.inp"], "sub/entry.inp")
    _write(tmp_path, [*_nodes(), *_hexes()], "mesh.inp")
    moved = [_nodes()[0], "1, 9., 0., 0.", *_nodes()[2:], *_hexes()]
    assert read_abaqus(tmp_path / "main.inp").points[0].tolist() == [0.0, 0.0, 0.0]
    _write(tmp_path, moved, "sub/mesh.inp")
    with pytest.raises(
        AbaqusInputError,
        match=r"entry\.inp, line 1: 'mesh\.inp' is both .*mesh\.inp', beside the file given to "
        r"tifem, and .*sub/mesh\.inp', beside this file, and they are different files",
    ):
        read_abaqus(tmp_path / "main.inp")
    # one file under two names is one file
    (tmp_path / "sub" / "mesh.inp").unlink()
    (tmp_path / "sub" / "mesh.inp").symlink_to(tmp_path / "mesh.inp")
    assert read_abaqus(tmp_path / "main.inp").points[0].tolist() == [0.0, 0.0, 0.0]
    # a file beside the including file only is taken from there
    (tmp_path / "mesh.inp").rename(tmp_path / "sub" / "real.inp")
    (tmp_path / "sub" / "mesh.inp").unlink()
    _write(tmp_path, moved, "sub/mesh.inp")
    assert read_abaqus(tmp_path / "main.inp").points[0].tolist() == [9.0, 0.0, 0.0]


def test_an_include_cycle_and_a_missing_include_are_refused(tmp_path):
    _write(tmp_path, ["*INCLUDE, INPUT=b.inp"], "a.inp")
    _write(tmp_path, ["** b", "*INCLUDE, INPUT=a.inp"], "b.inp")
    with pytest.raises(AbaqusInputError, match=r"b\.inp, line 2: the files include each other"):
        read_abaqus(tmp_path / "a.inp")
    _refused(tmp_path, [*_nodes(), "*INCLUDE, INPUT=gone.inp"], 14, r"gone\.inp' does not exist")


def test_data_lines_from_input_files(tmp_path):
    _write(tmp_path, _nodes()[1:], "nodes.txt")
    _write(tmp_path, _hexes()[1:], "elements.txt")
    _write(tmp_path, ["3", "4"], "members.txt")
    lines = ["*NODE, INPUT=nodes.txt", "*ELEMENT, TYPE=C3D8, INPUT=elements.txt"]
    lines += ["*NSET, NSET=s, INPUT=members.txt"]
    mesh = _read(tmp_path, lines)
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    assert _sets(mesh)[1] == {"s": [2, 3]}
    _refused(
        tmp_path, ["*NODE, INPUT=nodes.txt", "13, 5, 5, 5"], 2, "data line after a keyword that"
    )
    _write(tmp_path, ["1, 0, 0, 0", "*ELEMENT, TYPE=C3D8"], "bad.txt")
    with pytest.raises(AbaqusInputError, match=r"bad\.txt, line 2: a file named by INPUT="):
        _read(tmp_path, ["*NODE, INPUT=bad.txt"])


PART = ["*Heading", "*Part, name=Block", *_nodes()[0:1], *_nodes()[1:], *_hexes()]
PART += ["*Nset, nset=part_set", "1, 2", "*Solid Section, elset=E, material=steel", ",", "*End Part"]  # fmt: skip


def test_one_part_with_one_instance_reads_as_a_flat_mesh_with_the_assembly_sets(tmp_path):
    lines = [*PART, "*Assembly, name=Assembly", "*Instance, name=Block-1, part=BLOCK"]
    lines += ["*Nset, nset=instance_set", "3", "*End Instance"]
    lines += ["*Nset, nset=fix, instance=Block-1, generate", " 1, 12, 11"]
    lines += ["*Elset, elset=right, instance=block-1", " 2,", "*Nset, nset=qualified"]
    lines += ["Block-1.5, Block-1.6", "*Nset, nset=named", "Block-1.part_set, fix"]
    lines += ["*Surface, type=ELEMENT, name=surf", "right, S2", "*End Assembly"]
    lines += ["*Material, name=steel", "*Elastic", "200e3, 0.3", "*Step", "*Static", "*End Step"]
    mesh = _read(tmp_path, lines)
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    assert _sets(mesh) == (
        {"right": [[1]]},
        {"part_set": [0, 1], "instance_set": [2], "fix": [0, 11], "qualified": [4, 5],
         "named": [0, 1, 11]},
    )  # fmt: skip
    # a part that no instance places is the mesh too
    assert len(_read(tmp_path, PART, "part.inp").points) == 12


@pytest.mark.parametrize(
    ("extra", "line", "match"),
    [
        (["*Instance, name=I, part=Block", "1., 0., 0.", "*End Instance"], 26, "a translation"),
        (["*Instance, name=I, part=Block", "0, 0, 0", "0, 0, 0, 0, 0, 1, 30", "*End Instance"],
         27, "a rotation"),
        (["*Instance, name=I, part=Block", "*End Instance", "*Instance, name=J, part=Block"], 27,
         "a second \\*INSTANCE"),
        (["*Instance, name=I, part=Other"], 25, "part 'Other', which is not defined"),
        (["*Node", "1, 0, 0, 0", "*Element, type=C3D8", "1, 1, 1, 1, 1, 1, 1, 1, 1"], 27,
         "\\*ELEMENT in the assembly outside the instance"),
        (["*Instance, name=I, part=Block", "*Node", "13, 0, 0, 0"], 26,
         "\\*NODE in an instance of a part with nodes and elements of its own \\(at .*line 3\\)"),
        (["*Instance, name=I, part=Block", "*End Instance", "*Elset, elset=e", "1"], 28,
         "numbers in an element set of the assembly without INSTANCE= name elements"),
        (["*Node", "1, 0, 0, 0", "*Nset, nset=rp", "2"], 28,
         "node set 'rp' names the assembly node 2, which is not defined"),
        (["*Node", "1, 0, 0, 0", "1, 1, 0, 0"], 27,
         "the node of the assembly 1 is defined twice"),
        (["*Nset, nset=x, instance=I", "1"], 25, "no instance 'I' before this line"),
    ],
    ids=["translation", "rotation", "two instances", "unknown part", "assembly element",
         "nodes in an instance of a meshed part", "assembly element numbers",
         "unknown assembly node", "assembly node twice", "unknown instance"],
)  # fmt: skip
def test_what_a_part_file_may_not_hold_is_refused(tmp_path, extra, line, match):
    _refused(tmp_path, [*PART, "*Assembly, name=A", *extra, "*End Assembly"], line, match)


def test_zero_translation_and_rotation_are_read(tmp_path):
    lines = [*PART, "*Assembly, name=A", "*Instance, name=I, part=Block", "0., 0., 0."]
    lines += ["0, 0, 0, 0, 0, 1, 0", "*End Instance", "*End Assembly"]
    np.testing.assert_array_equal(_read(tmp_path, lines).points, CUBE_NODES)


def test_parts_without_an_instance_and_nodes_outside_the_part_are_refused(tmp_path):
    _refused(tmp_path, [*PART, "*Part, name=B", "*End Part"], 24, "2 parts and no \\*INSTANCE")
    _refused(tmp_path, [*PART, "*Part, name=block", "*End Part"], 24, "a second \\*PART 'block'")
    _refused(tmp_path, [*_nodes(), *PART[1:]], 14, "\\*PART in a file with nodes or elements")
    _refused(tmp_path, [*PART, *_nodes()], 24, "\\*NODE outside the part")


@pytest.mark.parametrize(
    ("lines", "line", "match"),
    [
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "1, 1, 2, 5, 4, 7, 8, 11"], 15,
         "does not have the 8 nodes of TYPE=C3D8"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "1, 1, 2, 5, 4, 7, 8, 11, 10, 12"], 15,
         "does not have the 8 nodes"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "1, 1, 2, 5, 4,", "7, 8, 11, 10, 2, 2, 3, 6, 5, 8"],
         15, "does not have the 8 nodes"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "1, 1, 2, 5, 4, 7, 8, 11, 99"], 15,
         "element 1 names the node 99, which is not defined"),
        ([*_nodes(), "7, 5, 5, 5"], 14, "the node 7 is defined twice \\(first at .*line 8\\)"),
        ([*_nodes(), *_hexes(), "*ELEMENT, TYPE=C3D4", "2, 1, 2, 3, 7"], 18,
         "the element 2 is defined twice"),
        ([*_nodes(), "*NSET, NSET=s", "1, 2", "3, 13"], 16, "node set 's' names the node 13"),
        ([*_nodes(), *_hexes(), "*ELSET, ELSET=e, GENERATE", "1, 3"], 18,
         "element set 'e' generates 3 numbers from 1 to 3, but fewer elements"),
        ([*_nodes(), "*ELEMENT, TYPE=COH3D8", "1, 1, 2, 5, 4, 7, 8, 11, 10"], 14,
         "element type COH3D8 has no cell in tifem"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D15", "1, " + ", ".join(map(str, range(1, 13))) + ", 1, 2, 3"],
         14, "element type C3D15 has no cell in tifem"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "1, 1, 2, 5, 4, 7, 8, 11, -"], 15,
         "'-' on an element line is not a whole number"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "1, 1, 2, 5, 4, 7, 8, 11, 0"], 15,
         "'0' on an element line is not a whole number"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "1, 1, 2, 5, 4, 7, 8, 11, 1.5"], 15,
         "'1.5' on an element line is not a whole number"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "1, 1, 2, 5, 4, , 8, 11, 10"], 15,
         "'' on an element line is not a whole number from 1"),
        (["*NODE", "1, 0, 0, 0, 1, 0, 0"], 2, "at most three coordinates; this one holds 7"),
        (["*NODE", "1, 0, x, 0"], 2, "'x' on a node line is not a number"),
        (["*NODE", "1, 0, nan, 0"], 2, "a coordinate is not a finite number"),
        (["*NODE", "1.5, 0, 0, 0"], 2, "node number '1.5' is not a whole number"),
        (["*NODE, SYSTEM=C", "1, 1, 0, 0"], 1, "SYSTEM=C gives coordinates that are not rect"),
        (["*NODE, NSET=a, FOO=1", "1, 1, 0, 0"], 1, "parameter FOO is not read"),
        (["*NSET, NSET=a, ELSET=b"], 1, "parameter ELSET is not read"),
        (["*NSET, NSET=a, NSET=b"], 1, "parameter NSET is given twice"),
        (["*NSET"], 1, "\\*NSET needs NSET="),
        (["1, 0, 0, 0"], 1, "a data line that follows no keyword"),
        ([*_nodes(), "*NSET, NSET=g, GENERATE", "5, 1"], 15, "0 < first <= last"),
        ([*_nodes(), "*NSET, NSET=g, GENERATE", "1, 5, 1, 2"], 15, "first, last and step"),
        ([*_nodes(), "*NSET, NSET=g, GENERATE", "1, a"], 15, "first, last and step"),
        (["*NODE,", "*ELEMENT"], 2, "ends with a comma, but this line is a keyword"),
    ],
    ids=["short element", "long element", "element over lines", "unknown node", "node twice",
         "element twice", "node set member", "element set member", "element type", "C3D15",
         "lone sign in an element", "zero in an element",
         "fraction in an element", "blank in an element", "node with seven values",
         "word in a node", "nan coordinate", "fraction node number", "cylindrical system",
         "unknown parameter", "nset of an elset", "parameter twice", "no set name",
         "data before keywords", "generate backwards", "generate with four", "generate a word",
         "keyword after a comma"],
)  # fmt: skip
def test_refused_by_line(tmp_path, lines, line, match):
    _refused(tmp_path, lines, line, match)


@pytest.mark.parametrize("keyword", sorted(REFUSED_KEYWORDS))
def test_keywords_that_make_or_move_nodes_or_elements_are_refused(tmp_path, keyword):
    written = keyword.title() if " " in keyword else keyword
    message = _refused(tmp_path, [*_nodes(), f"*{written}, X=1", "1, 2"], 14, f"\\*{keyword} ")
    assert "tifem does not read" in message


@pytest.mark.parametrize(
    ("line", "match"),
    [
        ("*Adjust, node set=Tip, surface=Plane", "\\*ADJUST moves nodes onto a surface"),
        ("*Imperfection, file=buckle, step=1", "\\*IMPERFECTION moves nodes by an imperfection"),
        ("*Tie, name=t", "\\*TIE, ADJUST=YES moves nodes .*; set ADJUST=NO"),
        ("*Tie, name=t, adjust=yes", "\\*TIE, ADJUST=yes moves nodes"),
        ("*Tie, name=t, adj=yes", "\\*TIE, ADJUST=yes moves nodes"),
        ("*Contact Pair, interaction=i, adjust=0.01", "\\*CONTACT PAIR, ADJUST=0.01 moves .*leave out"),
        ("*Clearance, slave=s, master=m, value=0., adjust=YES", "\\*CLEARANCE, ADJUST=YES moves"),
        ("*Initial Conditions, type=node ref coordinate", "NODE REF COORDINATE gives the nodes a"),
        ("*Contact Initialization Data, name=d", "moves contact nodes to close gaps"),
    ],
    ids=["adjust", "imperfection", "tie", "tie adjust", "tie abbreviated", "contact pair",
         "clearance", "reference coordinates", "contact initialization"],
)  # fmt: skip
def test_keywords_and_parameters_that_move_nodes_are_refused(tmp_path, line, match):
    # *ADJUST moves the tip of a pyramid onto the plane of its base, z = -0.1 to z = 0, for
    # example; tifem would keep z = -0.1 without a word
    _refused(tmp_path, [*_nodes(), *_hexes(), line, "Plane, base"], 17, match)


def test_the_same_keywords_that_leave_the_nodes_alone_are_skipped(tmp_path):
    lines = ["*Tie, name=t, adjust=NO", "a, b", "*Contact Pair, interaction=i", "a, b"]
    lines += ["*Clearance, slave=s, master=m, value=0.", "*Clearance, adjust=no, value=0."]
    lines += ["*Initial Conditions, type=STRESS", "1, 0.", "*Contact", "*Contact Inclusions"]
    lines += [", ", "*Contact Property Assignment", "*Matrix Input, name=m", "*Embedded Element"]
    mesh = _read(tmp_path, [*_nodes(), *_hexes(), *lines])
    assert len(mesh.points) == 12 and len(mesh.cells[0].data) == 2


@pytest.mark.parametrize(
    ("lines", "line", "match"),
    [
        (["*SYSTE", "10., 0., 0.", "*NODE", "1, 0, 0, 0"], 1, "\\*SYSTE is an abbreviation of \\*SYSTEM;"),
        ([*_nodes(), "*INCLUD, INPUT=b.inp"], 14, "of \\*INCLUDE;"),
        ([*_nodes(), "*NSE, NSET=fix", "1"], 14, "\\*NSE is an abbreviation of \\*NSET;"),
        ([*_nodes(), "*Elem, type=C3D8"], 14, "of \\*ELEMENT;"),
        ([*_nodes(), "*N", "1, 2"], 14, "\\*N is an abbreviation of \\*NODE or \\*NSET or .*\\*NGEN"),
        (["*Part, name=P", "*End Par"], 2, "\\*ENDPAR is an abbreviation of \\*END PART;"),
        (["*Symmetric Model", "1"], 1, "of \\*SYMMETRIC MODEL GENERATION;"),
        (["*NODE, NS=all", "1, 0, 0, 0"], 1, "parameter NS is an abbreviation of NSET;"),
        ([*_nodes(), "*ELEMENT, TYP=C3D8"], 14, "parameter TYP is an abbreviation of TYPE;"),
        ([*_nodes(), "*NSET, NSET=g, GEN", "1, 5"], 14, "GEN is an abbreviation of GENERATE;"),
        ([*_nodes(), "*NSET, NSET=g, IN=x"], 14, "IN is an abbreviation of INPUT or INSTANCE or INTERNAL"),
        ([*_nodes(), "*INCLUDE, INP=b.inp"], 14, "INP is an abbreviation of INPUT;"),
        (["*Assembly, nam=A"], 1, "NAM is an abbreviation of NAME;"),
    ],
    ids=["system", "include", "nset", "element", "ambiguous", "end part", "symmetric model",
         "nset parameter", "type parameter", "generate flag", "ambiguous parameter",
         "include parameter", "assembly parameter"],
)  # fmt: skip
def test_abbreviations_of_keywords_and_parameters_read_or_refused_are_refused(
    tmp_path, lines, line, match
):
    # Abaqus takes abbreviated keywords; skipping these would lose the system, the included
    # elements or the set without a word
    _write(tmp_path, ["*ELEMENT, TYPE=C3D8", *_hexes()[1:]], "b.inp")
    _refused(tmp_path, lines, line, match)


def test_keywords_of_the_manual_that_begin_with_a_read_keyword_are_skipped(tmp_path):
    # real keywords that start like *NODE, *ELEMENT, *INSTANCE, *SYMMETRIC MODEL GENERATION,
    # *PART, *IMPORT or *PARAMETER; each is longer than the keyword it starts like
    skipped = ["*NODE PRINT, NSET=left", "U", "*NODE OUTPUT", "U, RF", "*NODE FILE", "U",
               "*ELEMENT OUTPUT, DIRECTIONS=YES", "S, E",
               "*ELEMENT MATRIX OUTPUT, ELSET=x", "*EL PRINT", "S", "*EL FILE", "S",
               "*INITIAL CONDITIONS, TYPE=TEMPERATURE", "all, 20.", "*INERTIA RELIEF",
               "*INCREMENTATION OUTPUT", "*INTEGRATED OUTPUT", "*INTERACTION, NAME=i",
               "*SYMMETRIC RESULTS TRANSFER, STEP=1", "*PARAMETER TABLE, TYPE=t", "1, 2",
               "*PARTICLE GENERATOR, NAME=g", "*IMPORT CONTROLS", "*NODAL THICKNESS",
               "*ELASTIC", "1, 2", "*END STEP"]  # fmt: skip
    mesh = _read(tmp_path, [*_nodes(), *_hexes(), *skipped])
    assert len(mesh.points) == 12 and len(mesh.cells[0].data) == 2


def test_keywords_that_do_not_change_the_mesh_are_skipped_with_their_data_lines(tmp_path):
    lines = [*_nodes(), "*MATERIAL, NAME=steel", "*ELASTIC", "1, 2", "*BOUNDARY", "left, 1, 3"]
    lines += [*_hexes(), "*SURFACE, NAME=s", "1, S1", "*STEP", "*STATIC", "1., 1.", "*END STEP"]
    mesh = _read(tmp_path, lines)
    assert len(mesh.points) == 12 and len(mesh.cells[0].data) == 2


def test_latin1_and_utf8_comments_and_windows_line_ends(tmp_path):
    text = "\r\n".join(["** Pr\xfcfk\xf6rper, 20 \xb0C", *_nodes(), *_hexes()]) + "\r\n"
    path = tmp_path / "latin.inp"
    path.write_bytes(text.encode("latin-1") + "** gr\u00fc\u00dfe \u2013 utf-8\r\n".encode())
    mesh = read_abaqus(path)
    assert len(mesh.points) == 12 and len(mesh.cells[0].data) == 2


def test_fortran_exponents_are_read(tmp_path, monkeypatch):
    lines = ["*NODE", "1, 1.D+00, -2.5d-1, 3D2", "2, 1.5D0", "3, .5d+1, 1e1, 2.0", "4, 7, , 1.D0"]
    for size in (1, 65536):  # the chunk parser and the reading line by line
        monkeypatch.setattr(abaqus, "CHUNK_LINES", size)
        np.testing.assert_array_equal(
            _read(tmp_path, lines).points,
            [[1.0, -0.25, 300.0], [1.5, 0, 0], [5.0, 10.0, 2.0], [7.0, 0.0, 1.0]],
        )
    _refused(tmp_path, ["*NODE", "1, 1.0d"], 2, "'1.0d' on a node line is not a number")


def test_a_utf8_byte_order_mark_is_stripped_in_every_file(tmp_path):
    bom = b"\xef\xbb\xbf"
    (tmp_path / "elements.inp").write_bytes(bom + "\n".join(_hexes()).encode() + b"\n")
    text = "\n".join(["*Heading", "title", *_nodes(), "*INCLUDE, INPUT=elements.inp"]) + "\n"
    (tmp_path / "mesh.inp").write_bytes(bom + text.encode())
    mesh = read_abaqus(tmp_path / "mesh.inp")
    assert len(mesh.points) == 12 and len(mesh.cells[0].data) == 2


def test_a_generate_step_that_does_not_reach_the_last_number_is_refused(tmp_path):
    # Abaqus: last - first must be a multiple of the increment
    _refused(tmp_path, [*_nodes(), "*NSET, NSET=g, GENERATE", "1, 4, 2"], 15, "does not reach 4")
    assert _sets(_read(tmp_path, [*_nodes(), "*NSET, NSET=g, GENERATE", "1, 5, 2", "7, 7"])) == (
        {},
        {"g": [0, 2, 4, 6]},
    )


class _SmallArrays:
    """numpy for the reader, failing a test that makes an array of more than a million numbers
    with ``arange`` or ``repeat``."""

    LIMIT = 10**6

    def __getattr__(self, name):
        return getattr(np, name)

    def arange(self, *args, **kwargs):
        assert len(range(*map(int, args))) <= self.LIMIT, "arange of a huge range"
        return np.arange(*args, **kwargs)

    def repeat(self, a, repeats, *args, **kwargs):
        assert np.sum(repeats) <= self.LIMIT, "repeat to a huge array"
        return np.repeat(a, repeats, *args, **kwargs)


@pytest.mark.parametrize(
    ("generate", "match"),
    [
        ("1, 999999999, 1", "generates 999999999 numbers from 1 to 999999999, but fewer nodes"),
        ("1000000000, 1999999999", "generates 1000000000 numbers from 1000000000 to"),
        ("2, 4000000002, 2", "generates 2000000001 numbers from 2 to 4000000002"),
    ],
    ids=["from the first node", "past the last node", "by a step"],
)
def test_a_generate_range_past_the_mesh_is_refused_before_it_is_made(
    tmp_path, monkeypatch, generate, match
):
    monkeypatch.setattr(abaqus, "np", _SmallArrays())
    lines = [*_nodes(), "*NSET, NSET=g, GENERATE", "1, 3", generate]
    _refused(tmp_path, lines, 16, match)
    # the same check holds where numbers are not 1, 2, 3, ...
    gaps = [*_nodes(range(2, 26, 2)), "*NSET, NSET=g, GENERATE", "2, 24, 2", generate]
    _refused(tmp_path, gaps, 16, match, "gaps.inp")
    assert _sets(_read(tmp_path, gaps[:-1], "fine.inp"))[1] == {"g": list(range(12))}


@pytest.mark.parametrize(
    ("lines", "line", "match"),
    [
        (["*NODE", "9007199254740993, 0, 0, 0"], 2, "node number .* from 1 to 2\\*\\*53 - 1"),
        (["*NODE", "9007199254740992, 0, 0, 0"], 2, "node number .* from 1 to 2\\*\\*53 - 1"),
        ([*_nodes(), "*ELEMENT, TYPE=C3D8", "99999999999999999999, 1, 2, 5, 4, 7, 8, 11, 10"],
         15, "not a whole number from 1 to 2\\*\\*53 - 1"),
        ([*_nodes(), "*NSET, NSET=s", "9007199254740993"], 15, "not below 2\\*\\*53"),
        ([*_nodes(), "*NSET, NSET=s", "1, 9007199254740993, A"], 15, "not below 2\\*\\*53"),
        ([*_nodes(), "*NSET, NSET=s, GENERATE", "1, 9007199254740993"], 15, "from 1 to 2"),
    ],
    ids=["node above", "node at", "element", "set", "set with a name", "generate"],
)  # fmt: skip
def test_numbers_from_2_to_the_53_are_refused(tmp_path, lines, line, match):
    # a float64 holds whole numbers exactly below 2**53 only: 2**53 + 1 would read as 2**53
    _refused(tmp_path, lines, line, match)


def test_meshio_types_are_all_read_and_the_variants_it_lacks_too():
    expected = dict(meshio.abaqus._abaqus.abaqus_to_meshio_type)
    # meshio names a cell it does not have for C3D4H and then fails on it
    assert expected.pop("C3D4H") == "tetra4" and ELEMENT_TYPES["C3D4H"] == "tetra"
    # meshio makes the 2-node cubic beams 3-node lines (test_b33_beams_have_two_nodes)
    assert expected.pop("B33") == expected.pop("B33H") == "line3"
    expected_15 = expected.pop("C3D15")
    assert {k: ELEMENT_TYPES.get(k) for k in expected} == expected
    for name, cell in {"C3D8T": "hexahedron", "C3D20RT": "hexahedron20", "C3D10MT": "tetra10",
                       "C3D4T": "tetra", "C3D6T": "wedge", "CPS6": "triangle6",
                       "CPS8": "quad8", "DC3D8": "hexahedron"}.items():  # fmt: skip
        assert ELEMENT_TYPES[name] == cell
    assert set(ELEMENT_TYPES.values()) <= set(abaqus.CELL_NODES)
    # meshio names C3D15 "wedge15", a cell its own CellBlock refuses: tifem refuses it by name
    assert expected_15 == "wedge15" and "C3D15" not in ELEMENT_TYPES


def _cell_file(tmp_path, abaqus_type, n_nodes):
    lines = ["*NODE"] + [f"{k + 1}, {k}.0, {k % 3}.5, {k % 5}.25" for k in range(n_nodes + 3)]
    lines += [f"*ELEMENT, TYPE={abaqus_type}"]
    lines += [f"{e + 1}, " + ", ".join(str((e + a) % (n_nodes + 3) + 1) for a in range(n_nodes))
              for e in range(3)]  # fmt: skip
    return _write(tmp_path, lines, f"{abaqus_type}.inp")


@pytest.mark.parametrize(
    "abaqus_type",
    ["C3D8R", "C3D20", "C3D10", "C3D4", "C3D6", "S4R", "S8R", "S9R5", "S3", "STRI65",
     "CPE6", "T3D2", "B32"],
)  # fmt: skip
def test_the_node_order_of_each_type_is_meshio_s(tmp_path, abaqus_type):
    cell = ELEMENT_TYPES[abaqus_type]
    path = _cell_file(tmp_path, abaqus_type, abaqus.CELL_NODES[cell])
    read, expected = read_abaqus(path), meshio.read(path)
    assert read.cells[0].type == cell
    assert mesh_differences(read, expected) == []


@pytest.mark.parametrize("abaqus_type", ["B33", "B33H"])
def test_b33_beams_have_two_nodes(tmp_path, abaqus_type):
    # Abaqus's beam library: B33 and B33H are cubic beams in space on two nodes; a third node
    # on the line is the optional orientation node, not a node of the cell
    nodes = ["*NODE", "1, 0, 0, 0", "2, 1, 0, 0", "3, 0, 1, 0"]
    mesh = _read(tmp_path, [*nodes, f"*ELEMENT, TYPE={abaqus_type}", "1, 1, 2", "2, 2, 1"])
    assert [(c.type, c.data.tolist()) for c in mesh.cells] == [("line", [[0, 1], [1, 0]])]
    lines = [*nodes, f"*ELEMENT, TYPE={abaqus_type}", "1, 1, 2, 3"]
    _refused(tmp_path, lines, 6, f"does not have the 2 nodes of TYPE={abaqus_type}")


def test_data_parsed_in_chunks_gives_the_same_mesh(tmp_path, monkeypatch):
    lines = ["*NODE"] + [f"{k + 1}, {k}.5, {2 * k}, -{k}" for k in range(40)]
    lines += ["*ELEMENT, TYPE=C3D20"]
    for e in range(9):
        nodes = [str((e + a) % 40 + 1) for a in range(20)]
        lines += [f"{e + 1}, " + ", ".join(nodes[:15]) + ",", ", ".join(nodes[15:])]
    lines += ["*NSET, NSET=all, GENERATE", "1, 40", "*NSET, NSET=odd"]
    lines += [", ".join(map(str, range(k, k + 6, 2))) for k in range(1, 37, 6)]
    path = _write(tmp_path, lines)
    whole = read_abaqus(path)
    for size in (1, 2, 3, 7):
        monkeypatch.setattr(abaqus, "CHUNK_LINES", size)
        assert mesh_differences(read_abaqus(path), whole) == []
    assert len(whole.cells[0].data) == 9 and len(whole.point_sets["odd"]) == 18


def test_an_element_without_data_lines_adds_no_block(tmp_path):
    lines = [*_nodes(), "*ELEMENT, TYPE=S4, ELSET=nothing", *_hexes()]
    mesh = _read(tmp_path, lines)
    assert [c.type for c in mesh.cells] == ["hexahedron"]
    assert _sets(mesh)[0] == {"nothing": [[]]}


def test_the_reader_is_picked_by_suffix(tmp_path, monkeypatch):
    path = _write(tmp_path, [*_nodes(), *_hexes()], "MESH.INP")
    calls = []
    monkeypatch.setattr(abaqus, "read_abaqus", lambda p: calls.append(p) or "abaqus")
    assert read_mesh_file(path) == "abaqus" and calls == [path]
    vtu = tmp_path / "mesh.vtu"
    meshio.write(vtu, meshio.Mesh(np.array(CUBE_NODES), [("hexahedron", np.array(HEXES) - 1)]))
    assert read_mesh_file(vtu).cells[0].type == "hexahedron" and calls == [path]


def test_an_error_is_a_value_error_and_a_missing_file_is_not_found(tmp_path):
    assert issubclass(AbaqusInputError, ValueError)
    with pytest.raises(FileNotFoundError):
        read_abaqus(tmp_path / "absent.inp")
