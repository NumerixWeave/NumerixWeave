"""tifem's reader of Abaqus input files on the layout Abaqus/CAE writes: parts, an instance and
the assembly.

An instance of a part without nodes and elements may hold the mesh itself (meshed on its own).
Nodes of the assembly outside the instance (reference points) have their own numbering; they
are left out with one warning, and so are the sets that hold only such nodes, while a set that
holds nodes of the mesh too keeps those. A set name of the part (or instance) used again in
the assembly is one set when the members agree; else the assembly's keeps the name and the
other is kept as ``<instance>.<name>``. A part that no instance uses is left out with a warning.
Two complete files in the layout of Abaqus/CAE are read
whole: one part placed by one instance, and an instance meshed on its own.
"""

from __future__ import annotations

import logging

import meshio
import numpy as np
import pytest
from _helpers.abaqus_files import mesh_differences

from tifem.Mesh.abaqus import AbaqusInputError, read_abaqus

# two unit cubes side by side along x, nodes 1..12 (x fastest, then y, then z)
CUBE_NODES = [(x, y, z) for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0, 2.0)]
HEXES = [[1, 2, 5, 4, 7, 8, 11, 10], [2, 3, 6, 5, 8, 9, 12, 11]]
NODES = ["*Node"] + [
    f"{n:7d}, {x:12.1f}, {y:12.1f}, {z:12.1f}" for n, (x, y, z) in enumerate(CUBE_NODES, 1)
]
ELEMENTS = ["*Element, type=C3D8R"] + [
    f"{e}, " + ", ".join(map(str, h)) for e, h in enumerate(HEXES, 1)
]


def _write(tmp_path, lines, name="mesh.inp"):
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def _sets(mesh):
    cells = {k: [np.asarray(v).tolist() for v in b] for k, b in mesh.cell_sets.items()}
    return cells, {k: np.asarray(v).tolist() for k, v in mesh.point_sets.items()}


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_an_instance_of_an_empty_part_holds_the_mesh(tmp_path):
    lines = ["*Part, name=P", "*End Part", "*Assembly, name=A", "*Instance, name=I, part=P"]
    lines += [*NODES, *ELEMENTS, "*Nset, nset=own", "1, 2", "*End Instance"]
    lines += ["*Nset, nset=fix, instance=I", "3", "*Nset, nset=both", "I.own, I.4"]
    lines += ["*End Assembly"]
    path = _write(tmp_path, lines)
    mesh = read_abaqus(path)
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    np.testing.assert_array_equal(mesh.cells[0].data, np.array(HEXES) - 1)
    assert _sets(mesh) == ({}, {"own": [0, 1], "fix": [2], "both": [0, 1, 3]})
    # meshio reads a file of one such instance right, but for names of sets written
    # <instance>.<name>
    plain = _write(tmp_path, [*lines[:-3], "*End Assembly"], "plain.inp")
    assert mesh_differences(read_abaqus(plain), meshio.read(plain)) == []
    moved = [*lines[:4], "1., 0., 0.", *lines[4:]]
    with pytest.raises(AbaqusInputError, match="line 5: the instance has a translation"):
        read_abaqus(_write(tmp_path, moved, "moved.inp"))


def test_nodes_of_the_assembly_are_left_out_with_one_warning(tmp_path, caplog):
    lines = ["*Part, name=P", *NODES, *ELEMENTS, "*End Part", "*Assembly, name=A"]
    lines += ["*Instance, name=I, part=P", "*End Instance"]
    # numbered on their own: node 1 of the assembly is not node 1 of the instance
    lines += ["*Node, nset=rps", "1, 5., 5., 5.", "2, 6., 6., 6.", "*Nset, nset=rp1", "1"]
    lines += ["*Nset, nset=mixed", "2", "*Nset, nset=mixed, instance=I", "12, 1"]
    lines += ["*Nset, nset=named", "rp1, I.3", "*Nset, nset=rp_by_name", "rp1, rps"]
    lines += ["*Nset, nset=gen, generate", "1, 2", "*End Assembly"]
    with caplog.at_level(logging.WARNING, logger="tifem.Mesh.abaqus"):
        mesh = read_abaqus(_write(tmp_path, lines))
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    assert _sets(mesh)[1] == {"mixed": [11, 0], "named": [2]}
    found = _warnings(caplog)
    assert len(found) == 3, found
    assert "'mixed' holds nodes of the assembly" in found[0]
    assert "'named' holds nodes of the assembly" in found[1]
    assert found[2].endswith(
        "2 node(s) of the assembly outside the instance (reference points) are left out of the "
        "mesh, and so are the node sets that hold only such nodes: rps, rp1, rp_by_name, gen"
    )


def test_an_element_on_a_node_of_the_assembly_is_refused(tmp_path):
    lines = ["*Part, name=P", *NODES, *ELEMENTS, "*End Part", "*Assembly, name=A"]
    lines += ["*Instance, name=I, part=P", "*End Instance", "*Node", "1, 5., 5., 5."]
    lines += ["*Element, type=T3D2", "9, 1, I.1", "*End Assembly"]
    with pytest.raises(AbaqusInputError, match="line 24: \\*ELEMENT in the assembly outside"):
        read_abaqus(_write(tmp_path, lines))


def test_a_set_name_of_the_part_used_again_in_the_assembly(tmp_path, caplog):
    lines = ["*Part, name=P", *NODES, *ELEMENTS, "*Nset, nset=same", "1, 2"]
    lines += ["*Nset, nset=Other", "3, 4", "*Elset, elset=_Picked, internal", "1, 2"]
    lines += ["*Nset, nset=back", "4, 3", "*End Part", "*Assembly, name=A"]
    lines += ["*Instance, name=I-1, part=P", "*End Instance"]
    lines += ["*Nset, nset=SAME, instance=I-1", "2, 1"]  # the same members: one set
    lines += ["*Nset, nset=other, instance=I-1", "5"]  # other members: two sets
    lines += ["*Elset, elset=_Picked, internal, instance=I-1", "2"]
    lines += ["*Nset, nset=back, unsorted, instance=I-1", "3, 4"]  # unsorted: the order counts
    lines += ["*Nset, nset=refs", "other, I-1.other", "*End Assembly"]
    with caplog.at_level(logging.WARNING, logger="tifem.Mesh.abaqus"):
        mesh = read_abaqus(_write(tmp_path, lines))
    assert _sets(mesh) == (
        {"I-1._Picked": [[0, 1]], "_Picked": [[1]]},
        {"same": [0, 1], "I-1.Other": [2, 3], "I-1.back": [3, 2], "other": [4], "back": [2, 3],
         "refs": [4, 2, 3]},
    )  # fmt: skip
    found = _warnings(caplog)
    assert len(found) == 3, found
    assert "node set 'other' of the assembly" in found[0] and "kept as 'I-1.Other'" in found[0]
    # a set of the assembly may not take the name the set of the part gets
    clash = [*lines[:-1], '*Nset, nset="I-1.Other"', "I-1.1", "*End Assembly"]
    with pytest.raises(AbaqusInputError, match=r"both be kept as 'I-1\.Other'"):
        read_abaqus(_write(tmp_path, clash, "clash.inp"))


TET_PART = ["*Part, name=P", "*Node", "1, 0., 0., 0.", "2, 1., 0., 0.", "3, 0., 1., 0."]
TET_PART += ["4, 0., 0., 1.", "5, 1., 1., 1.", "*Element, type=C3D4, elset=Core", "1, 1, 2, 3, 4"]
TET_PART += ["*Element, type=C3D4", "2, 2, 3, 4, 5"]
TET_ASSEMBLY = ["*End Part", "*Assembly, name=A", "*Instance, name=I, part=P", "*End Instance"]


def test_a_set_of_the_part_and_the_assembly_keeps_its_first_explicit_place(tmp_path):
    from tifem.Mesh.Mesh_base import resolve_regions

    # Core is named on the *ELEMENT line in the part, then listed by *ELSET in the assembly
    # before Skin: meshio puts it first, so the first material goes to Core
    lines = [*TET_PART, *TET_ASSEMBLY, "*Elset, elset=Core, instance=I", "1"]
    path = _write(tmp_path, [*lines, "*Elset, elset=Skin, instance=I", "2", "*End Assembly"])
    mesh, expected = read_abaqus(path), meshio.read(path)
    assert list(expected.cell_sets) == ["Core", "Skin"]
    assert _sets(mesh)[0] == {"Core": [[0], []], "Skin": [[], [0]]}
    volumes = {"tetrahedron"}
    regions = resolve_regions(mesh.cell_sets_dict, volumes)
    assert regions == resolve_regions(expected.cell_sets_dict, volumes) == {"Core": 0, "Skin": 1}


def test_a_region_set_kept_under_the_name_of_the_instance_is_refused(tmp_path):
    # region_1 of the part would be kept as I.region_1 and lose its region number
    part = [*TET_PART[:-4], "*Element, type=C3D4", "1, 1, 2, 3, 4", "2, 2, 3, 4, 5"]
    part += ["*Elset, elset=region_1", "1", "*Elset, elset=region_0", "2"]
    lines = [*part, *TET_ASSEMBLY, "*Elset, elset=reg ion_1, instance=I", "2"]
    with pytest.raises(
        AbaqusInputError,
        match=r"line 19: the element set 'reg ion_1' of the assembly and the one of the part or "
        r"instance \(at .*line 11\) differ, so the latter would be kept as 'I\.region_1', which "
        "takes away the region number",
    ):
        read_abaqus(_write(tmp_path, [*lines, "*End Assembly"]))
    # a node set, or a set without such a number, is kept under the instance's name
    for name in ("region_7", "Shell"):
        kept = [*part, "*Elset, elset=Shell", "1", "*Nset, nset=region_7", "1", *TET_ASSEMBLY]
        kept += [f"*{'Nset, nset' if name == 'region_7' else 'Elset, elset'}={name}, instance=I"]
        mesh = read_abaqus(_write(tmp_path, [*kept, "2", "*End Assembly"], "kept.inp"))
        assert f"I.{name}" in {**mesh.cell_sets, **mesh.point_sets}


def test_a_plain_name_in_the_assembly_is_a_set_of_the_assembly_only(tmp_path):
    part = ["*Part, name=P", *NODES, *ELEMENTS, "*Nset, nset=Fix", "1, 2", "*End Part"]
    lines = [*part, "*Assembly, name=A", "*Instance, name=I, part=P", "*End Instance"]
    # a set of the part is I.Fix from the assembly, or Fix on a line of INSTANCE=
    good = [*lines, "*Nset, nset=q", "I.Fix", "*Nset, nset=i, instance=I", "Fix", "*End Assembly"]
    assert _sets(read_abaqus(_write(tmp_path, good)))[1] == {
        "Fix": [0, 1],
        "q": [0, 1],
        "i": [0, 1],
    }
    with pytest.raises(
        AbaqusInputError,
        match=r"line 25: the node set Fix is not defined before this line in the assembly .*; "
        r"from the assembly the set of the instance is I\.Fix",
    ):
        read_abaqus(_write(tmp_path, [*lines, "*Nset, nset=all", "Fix", "*End Assembly"], "a.inp"))
    # on a line of INSTANCE= a plain name is a set of the instance, not of the assembly
    own = [*lines, "*Nset, nset=Mine", "I.3", "*Nset, nset=i, instance=I", "Mine"]
    with pytest.raises(AbaqusInputError, match=r"line 27: the node set Mine is not defined .*part"):
        read_abaqus(_write(tmp_path, [*own, "*End Assembly"], "b.inp"))


def test_a_set_of_the_part_defined_again_in_its_instance_is_refused(tmp_path):
    lines = ["*Part, name=P", *NODES, *ELEMENTS, "*Nset, nset=Fix", "1, 2", "*End Part"]
    lines += ["*Assembly, name=A", "*Instance, name=I, part=P", "*Nset, nset=FIX", "3"]
    with pytest.raises(
        AbaqusInputError,
        match=r"line 23: the node set 'FIX' of the part \(at .*line 18\) is defined again inside "
        "its instance",
    ):
        read_abaqus(_write(tmp_path, [*lines, "*End Instance", "*End Assembly"]))
    # a set the instance alone defines is the instance's, and may be added to there
    lines[-2:] = ["*Nset, nset=Own", "3", "*Nset, nset=own", "4"]
    mesh = read_abaqus(_write(tmp_path, [*lines, "*End Instance", "*End Assembly"], "own.inp"))
    assert _sets(mesh)[1] == {"Fix": [0, 1], "Own": [2, 3]}


def test_a_part_that_no_instance_uses_is_left_out_with_a_warning(tmp_path, caplog):
    # the unused part comes first and shares numbers and set names with the used one
    unused = ["*Part, name=Spare", "*Node", "1, 9., 9., 9.", "2, 8., 9., 9.", "3, 9., 8., 9."]
    unused += ["4, 9., 9., 8.", "*Element, type=C3D4, elset=solid", "1, 1, 2, 3, 4"]
    unused += ["*Nset, nset=fix", "1, 4", "*End Part"]
    used = ["*Part, name=P", *NODES, *ELEMENTS, "*Elset, elset=solid", "2", "*Nset, nset=fix"]
    used += ["3", "*End Part", "*Part, name=Empty", "*End Part"]
    assembly = ["*Assembly, name=A", "*Instance, name=I, part=P", "*End Instance"]
    assembly += ["*Nset, nset=fix, instance=I", "3", "*End Assembly"]
    with caplog.at_level(logging.WARNING, logger="tifem.Mesh.abaqus"):
        mesh = read_abaqus(_write(tmp_path, [*unused, *used, *assembly]))
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    assert [c.type for c in mesh.cells] == ["hexahedron"]
    np.testing.assert_array_equal(mesh.cells[0].data, np.array(HEXES) - 1)
    assert _sets(mesh) == ({"solid": [[1]]}, {"fix": [2]})
    assert _warnings(caplog) == [
        f"{tmp_path / 'mesh.inp'}: no instance uses the part(s) 'Spare', 'Empty'; their nodes, "
        "elements and sets are left out"
    ]
    # an empty part besides the used one: meshio reads this file right, and so does tifem
    plain = _write(tmp_path, [*used, *assembly[:3], "*End Assembly"], "plain.inp")
    assert mesh_differences(read_abaqus(plain), meshio.read(plain)) == []
    # the part of the instance is found by its name, whichever part it is
    second = [*used[:-2], *unused, "*Assembly, name=A", "*Instance, name=S, part=spare"]
    mesh = read_abaqus(_write(tmp_path, [*second, "*End Instance", "*End Assembly"], "s.inp"))
    assert len(mesh.points) == 4 and _sets(mesh) == ({"solid": [[0]]}, {"fix": [0, 3]})


# --- complete files in the layout of Abaqus/CAE ----------------------------------------------

HEADER = [
    "*Heading",
    "** Job name: Job-1 Model name: Model-1",
    "** Generated by: Abaqus/CAE 2024",
    "*Preprint, echo=NO, model=NO, history=NO, contact=NO",
    "**",
    "** PARTS",
    "**",
]
MATERIAL_AND_STEP = [
    "** ",
    "** MATERIALS",
    "** ",
    "*Material, name=Steel",
    "*Density",
    " 7.85e-09,",
    "*Elastic",
    " 210000., 0.3",
    "** ----------------------------------------------------------------",
    "** ",
    "** STEP: Step-1",
    "** ",
    "*Step, name=Step-1, nlgeom=NO",
    "*Static",
    "1., 1., 1e-05, 1.",
    "** ",
    "** BOUNDARY CONDITIONS",
    "** ",
    "** Name: BC-1 Type: Symmetry/Antisymmetry/Encastre",
    "*Boundary",
    "Fixed, ENCASTRE",
    "** Name: BC-2 Type: Displacement/Rotation",
    "*Boundary",
    "_PickedSet4, 1, 1, 0.1",
    "** ",
    "** OUTPUT REQUESTS",
    "** ",
    "*Restart, write, frequency=0",
    "** ",
    "** FIELD OUTPUT: F-Output-1",
    "** ",
    "*Output, field, variable=PRESELECT",
    "** ",
    "** HISTORY OUTPUT: H-Output-1",
    "** ",
    "*Output, history",
    "*Node Output, nset=RP-1",
    "RF1, U1",
    "*Element Output, directions=YES",
    "S, E",
    "*End Step",
]


def test_a_cae_file_of_one_part_and_one_instance(tmp_path, caplog):
    lines = [*HEADER, "*Part, name=Block", *NODES, *ELEMENTS]
    lines += ["*Nset, nset=Set-1, generate", "  1,  12,   1", "*Elset, elset=Set-1, generate"]
    lines += [" 1,  2,  1", "*Nset, nset=_PickedSet4, internal", " 3, 6, 9, 12"]
    lines += ["*Elset, elset=_PickedSet4, internal", " 2,"]
    lines += ["*Elset, elset=_PickedSet5, internal, generate", " 1,  2,  1"]
    lines += ["** Section: Section-1", "*Solid Section, elset=_PickedSet5, material=Steel", ","]
    lines += ["*End Part", "**  ", "**", "** ASSEMBLY", "**", "*Assembly, name=Assembly", "**  "]
    lines += ["*Instance, name=Block-1, part=Block", "*End Instance", "**  "]
    lines += ["*Node", "      1,           2.,          0.5,          0.5"]
    lines += ["*Nset, nset=RP-1", " 1,", "*Nset, nset=_PickedSet4, internal", " 1,"]
    lines += ["*Nset, nset=Set-1, instance=Block-1, generate", "  1,  12,   1"]
    lines += ["*Elset, elset=Set-1, instance=Block-1, generate", " 1,  2,  1"]
    lines += ["*Nset, nset=Fixed, instance=Block-1", " 1, 4, 7, 10"]
    lines += ["*Nset, nset=Load", " 1,", "*Nset, nset=Load, instance=Block-1", " 12,"]
    lines += ["*Elset, elset=_Top_S2, internal, instance=Block-1, generate", " 1,  2,  1"]
    lines += ["*Surface, type=ELEMENT, name=Top", "_Top_S2, S2"]
    lines += ["*Elset, elset=_Right_S4, internal, instance=Block-1", " 2,"]
    lines += ["*Surface, type=ELEMENT, name=Right, internal", "_Right_S4, S4"]
    lines += ["*Elset, elset=_PickedSet5, internal, instance=Block-1", " 2,"]
    lines += ["** Constraint: Coupling-1"]
    lines += ["*Coupling, constraint name=Coupling-1, ref node=_PickedSet4, surface=Right"]
    lines += ["*Kinematic", "*End Assembly", *MATERIAL_AND_STEP]
    with caplog.at_level(logging.WARNING, logger="tifem.Mesh.abaqus"):
        mesh = read_abaqus(_write(tmp_path, lines))
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    assert [(c.type, c.data.tolist()) for c in mesh.cells] == [
        ("hexahedron", (np.array(HEXES) - 1).tolist())
    ]
    assert _sets(mesh) == (
        {"Set-1": [[0, 1]], "_PickedSet4": [[1]], "Block-1._PickedSet5": [[0, 1]],
         "_Top_S2": [[0, 1]], "_Right_S4": [[1]], "_PickedSet5": [[1]]},
        {"Set-1": list(range(12)), "_PickedSet4": [2, 5, 8, 11], "Fixed": [0, 3, 6, 9],
         "Load": [11]},
    )  # fmt: skip
    found = _warnings(caplog)
    assert len(found) == 3, found
    assert "'Load' holds nodes of the assembly" in found[0]
    assert found[1].endswith("1 node(s) of the assembly outside the instance (reference "
                             "points) are left out of the mesh, and so are the node sets that "
                             "hold only such nodes: RP-1, _PickedSet4")  # fmt: skip
    assert "'_PickedSet5' of the assembly" in found[2] and "'Block-1._PickedSet5'" in found[2]


def test_a_cae_file_of_an_instance_meshed_on_its_own(tmp_path, caplog):
    tets = ["*Element, type=C3D4", "3, 1, 2, 4, 7", "4, 2, 5, 4, 8", "5, 3, 6, 5, 9"]
    lines = [*HEADER, "*Part, name=Block", "*End Part", "**", "** ASSEMBLY", "**"]
    lines += ["*Assembly, name=Assembly", "**  ", "*Instance, name=Block-1, part=Block"]
    lines += [*NODES, *ELEMENTS, *tets]
    lines += ["*Nset, nset=Set-1, generate", "  1,  12,   1", "*Elset, elset=Set-1, generate"]
    lines += [" 1,  5,  1", "*Elset, elset=_PickedSet2, internal", " 1, 2", "** Section: S"]
    lines += ["*Solid Section, elset=_PickedSet2, material=Steel", ",", "*End Instance", "**  "]
    lines += ["*Node", "      1,           5.,           5.,           5."]
    lines += ["*Nset, nset=RP-1, internal", " 1,", "*Nset, nset=_PickedSet4, internal"]
    lines += [" 1,", "*Nset, nset=Fixed, instance=Block-1", " 1, 4, 7, 10"]
    lines += ["*Elset, elset=_S_S1, internal, instance=Block-1", " 1,"]
    lines += ["*Surface, type=ELEMENT, name=S", "_S_S1, S1", "*End Assembly", *MATERIAL_AND_STEP]
    with caplog.at_level(logging.WARNING, logger="tifem.Mesh.abaqus"):
        mesh = read_abaqus(_write(tmp_path, lines))
    np.testing.assert_array_equal(mesh.points, CUBE_NODES)
    assert [(c.type, c.data.tolist()) for c in mesh.cells] == [
        ("hexahedron", (np.array(HEXES) - 1).tolist()),
        ("tetra", [[0, 1, 3, 6], [1, 4, 3, 7], [2, 5, 4, 8]]),
    ]
    assert _sets(mesh) == (
        {"Set-1": [[0, 1], [0, 1, 2]], "_PickedSet2": [[0, 1], []], "_S_S1": [[0], []]},
        {"Set-1": list(range(12)), "Fixed": [0, 3, 6, 9]},
    )
    found = _warnings(caplog)
    assert len(found) == 1 and found[0].endswith(
        "1 node(s) of the assembly outside the instance (reference points) are left out of the "
        "mesh, and so are the node sets that hold only such nodes: RP-1, _PickedSet4"
    ), found
