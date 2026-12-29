"""Meshes of the built-in elements keep the sets they had before the table elements came.

The reader of HEX8, HEX20, TET4 and TET10 meshes is checked against a plain copy of the set
handling it had before (``_reference_read`` below): element blocks, region IDs from the cell
sets of meshio, face sets and node sets. Both read the same files, Abaqus ``.inp`` and Gmsh
``.msh`` 2.2 and 4.1, written by hand: numbered, named and unnamed groups, names that are no
number listed out of tag order, a Gmsh name starting with ``gmsh:``, bounding entities,
physical surfaces, several volume blocks, an empty set and two names for one region ID. Each
file gives the same element sets, region IDs, face sets and node sets in both, or the same
error, but for a face set whose members follow a comment: meshio ends the set at the comment
and hands it over empty, where tifem's Abaqus reader keeps the members the file lists. Face sets of one face type only: a set of several face types is kept per type now,
where the copy stopped.
"""

from __future__ import annotations

import numpy as np
import pytest

from tifem.Mesh.Mesh_base import MeshClass_base, _canonical_cell_type, _resolve_region_id

pytestmark = pytest.mark.taichi


@pytest.fixture(autouse=True)
def _taichi(skip_if_no_taichi):
    pass


# --- the copy -------------------------------------------------------------------------------


def _reference_read(path):
    """The sets of ``path`` as the reader took them before, copied from it without change but
    for the names: ``El_dict``, ``surfaces``, ``point_sets``."""
    import meshio

    supported_elements = ["tetrahedron", "tetrahedron10", "hexahedron", "hexahedron20"]
    mesh = meshio.read(path)
    mesh.cell_sets.pop("gmsh:bounding_entities", None)
    El_dict = {}
    parts_by_type: dict[str, list[np.ndarray]] = {}
    for c in mesh.cells:
        et = _canonical_cell_type(c.type)
        if et in supported_elements:
            parts_by_type.setdefault(et, []).append(c.data.astype(np.int32))
    global_el_offset = 0
    for et, parts in parts_by_type.items():
        conn = np.concatenate(parts)
        El_dict[et] = {
            "connectivity": conn,
            "num_els": conn.shape[0],
            "el_nverts": conn.shape[1],
            "global_offset": global_el_offset,
            "cell_sets": {},
        }
        global_el_offset += conn.shape[0]

    _resolved: dict[int, str] = {}
    fallback_idx = 0
    for set_name, et_map in mesh.cell_sets_dict.items():
        has_volume_cells = any(
            _canonical_cell_type(et_name) in El_dict
            and local_indices is not None
            and len(local_indices) > 0
            for et_name, local_indices in et_map.items()
        )
        if not has_volume_cells:
            continue
        region_id = _resolve_region_id(set_name, fallback_idx)
        fallback_idx += 1
        if region_id in _resolved and _resolved[region_id] != set_name:
            raise ValueError(
                f"Two cell-set names map to the same integer region ID {region_id}: "
                f"{_resolved[region_id]!r} and {set_name!r}. "
                "Fix the mesh file so each physical group has a unique numeric tag."
            )
        _resolved[region_id] = set_name
        for et_name, local_indices in et_map.items():
            et_name = _canonical_cell_type(et_name)
            if et_name not in El_dict:
                continue
            if local_indices is None or len(local_indices) == 0:
                continue
            El_dict[et_name]["cell_sets"][region_id] = np.asarray(local_indices, dtype=np.int32)

    point_sets = {}
    if hasattr(mesh, "point_sets") and mesh.point_sets:
        for name, indices in mesh.point_sets.items():
            point_sets[name] = np.asarray(indices, dtype=np.int32)

    surfaces = {}
    face_types = ("quad", "quad8", "triangle", "triangle6")
    faces_by_type: dict[str, np.ndarray] = {}
    for set_name, et_map in mesh.cell_sets_dict.items():
        face_arrays: list[np.ndarray] = []
        for et_name, local_indices in et_map.items():
            if et_name not in face_types:
                continue
            if local_indices is None or len(local_indices) == 0:
                continue
            if et_name not in faces_by_type:
                blocks = [c.data for c in mesh.cells if c.type == et_name]
                faces_by_type[et_name] = (
                    blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=0)
                )
            face_arrays.append(faces_by_type[et_name][np.asarray(local_indices)].astype(np.int32))
        if face_arrays:
            surfaces[set_name] = (
                face_arrays[0] if len(face_arrays) == 1 else np.concatenate(face_arrays, axis=0)
            )
    return El_dict, surfaces, point_sets


def _outcome(read, path):
    """What a reader makes of ``path``: plain lists of its sets, or the error."""
    try:
        El_dict, surfaces, point_sets = read(path)
    except Exception as error:  # the error is the outcome compared
        return ("error", type(error).__name__, str(error))
    elements = {
        et: (
            entry["connectivity"].tolist(),
            entry["global_offset"],
            [(region, rows.tolist()) for region, rows in entry["cell_sets"].items()],
        )
        for et, entry in El_dict.items()
    }
    faces = [(name, np.asarray(f).tolist()) for name, f in surfaces.items()]
    nodes = [(name, np.asarray(n).tolist()) for name, n in point_sets.items()]
    return ("read", elements, faces, nodes)


def _branch_read(path):
    mesh = MeshClass_base(str(path), factor=None)
    assert not mesh.mixed_surfaces
    return mesh.El_dict, mesh.surfaces, mesh.point_sets


# --- the files ------------------------------------------------------------------------------
# (meshio name, Abaqus volume, Abaqus faces (quadrilateral, triangle), Gmsh types (volume,
# quadrilateral, triangle), nodes per volume, quadrilateral and triangle)
CELLS = {
    "hex8": ("hexahedron", "C3D8", ("S4", "S3"), (5, 3, 2), (8, 4, 3)),
    "hex20": ("hexahedron20", "C3D20", ("S8R", "STRI65"), (17, 16, 9), (20, 8, 6)),
    "tet4": ("tetra", "C3D4", ("S4", "S3"), (4, 3, 2), (4, 4, 3)),
    "tet10": ("tetra10", "C3D10", ("S8R", "STRI65"), (11, 16, 9), (10, 8, 6)),
}
N_NODES = 40
N_VOLUME = 6


def _rows(count, size, seed):
    """``count`` rows of ``size`` distinct node indices: sets need no geometry."""
    rng = np.random.default_rng(seed)
    return [rng.choice(N_NODES, size, replace=False).tolist() for _ in range(count)]


def _points():
    return np.random.default_rng(0).random((N_NODES, 3))


def _ids(values):
    return ", ".join(str(v + 1) for v in values)


def _write_inp(path, cell, case):
    _, volume, (quad, tri), _, (nv, nq, nt) = CELLS[cell]
    face_type, face_nodes = (quad, nq) if case != "triangles" else (tri, nt)
    lines = ["*NODE"] + [f"{i + 1}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in
                         enumerate(_points().tolist())]  # fmt: skip
    blocks = [(volume, _rows(N_VOLUME, nv, 1))]
    if case == "two volume blocks":
        blocks.append((volume, _rows(2, nv, 2)))
    blocks.append((face_type, _rows(3, face_nodes, 3)))
    number = 0
    first_of = []
    for kind, rows in blocks:
        inline = ", ELSET=7" if case == "inline set" and kind == volume else ""
        lines.append(f"*ELEMENT, TYPE={kind}{inline}")
        first_of.append(number)
        for row in rows:
            number += 1
            lines.append(f"{number}, " + _ids(row))
    faces = [first_of[-1] + k for k in range(3)]
    sets = {
        "numbers": {"1": [0, 1, 2], "2": [3, 4, 5], "lid": faces},
        "words": {"steel": [3, 4, 5], "aluminum": [0, 1, 2], "region_9": [0, 5], "lid": faces},
        "triangles": {"1": [0, 1, 2, 3, 4, 5], "lid": faces[:2]},
        "two volume blocks": {"1": [0, 1, 6], "2": [2, 3, 4, 5, 7], "lid": faces},
        "inline set": {"lid": faces},
        "same id twice": {"1": [0, 1], "region_1": [2, 3]},
        "empty set": {"1": [0, 1, 2, 3, 4, 5], "lid": []},
        "comment in a set": {"1": [0, 1, 2, 3, 4, 5], "lid": faces},
    }[case]
    for name, members in sets.items():
        lines.append(f"*ELSET, ELSET={name}")
        if case == "comment in a set" and name == "lid":
            lines.append("** the members follow a comment")
        if members:
            lines.append(_ids(members))
    lines += ["*NSET, NSET=fix", "1, 2, 3", "*NSET, NSET=pull", "4, 5"]
    path.write_text("\n".join(lines) + "\n")


# Gmsh: (physical names as (dim, tag, name), volume blocks as (entity, physical tag, count),
# face blocks as (entity, physical tag, count))
GMSH_CASES = {
    "numbers": ([(3, 1, "1"), (3, 2, "2"), (2, 5, "lid")], [(1, 1, 3), (2, 2, 3)], [(1, 5, 2)]),
    "unnamed": ([], [(1, 1, 3), (2, 2, 3)], [(1, 5, 2)]),
    "words out of tag order": ([(3, 20, "steel"), (3, 10, "aluminum")],
                               [(1, 10, 3), (2, 20, 3)], []),
    "a gmsh: name": ([(3, 1, "gmsh:steel"), (3, 2, "aluminum"), (2, 5, "gmsh:base")],
                     [(1, 1, 3), (2, 2, 3)], [(1, 5, 2)]),
    "one group, two blocks": ([(3, 4, "4")], [(1, 4, 3), (2, 4, 3)], []),
    "named and unnamed": ([(3, 2, "region_2")], [(1, 2, 3), (2, 3, 3)], []),
    "same id twice": ([(3, 1, "1"), (3, 2, "region_1")], [(1, 1, 3), (2, 2, 3)], []),
}  # fmt: skip


def _write_msh(path, cell, case, version, bounding):
    _, _, _, (gv, gq, _), (nv, nq, _) = CELLS[cell]
    names, volumes, faces = GMSH_CASES[case]
    points = _points()
    lines = ["$MeshFormat", f"{version} 0 8", "$EndMeshFormat"]
    if names:
        lines += ["$PhysicalNames", str(len(names))]
        lines += [f'{d} {t} "{n}"' for d, t, n in names]
        lines.append("$EndPhysicalNames")
    blocks = [(3, e, t, gv, _rows(c, nv, 10 + e)) for e, t, c in volumes]
    blocks += [(2, e, t, gq, _rows(c, nq, 20 + e)) for e, t, c in faces]
    if version == "2.2":
        lines += ["$Nodes", str(N_NODES)]
        lines += [f"{i + 1} {x!r} {y!r} {z!r}" for i, (x, y, z) in enumerate(points.tolist())]
        lines += ["$EndNodes", "$Elements", str(sum(len(b[4]) for b in blocks))]
        number = 0
        for _, entity, tag, gtype, rows in blocks:
            for row in rows:
                number += 1
                lines.append(
                    f"{number} {gtype} 2 {tag} {entity} " + " ".join(str(a + 1) for a in row)
                )
        lines.append("$EndElements")
    else:
        box = " ".join(repr(v) for v in points.min(axis=0).tolist() + points.max(axis=0).tolist())
        surfaces = sorted({(e, t) for e, t, _ in faces})
        lines += ["$Entities", f"0 0 {len(surfaces)} {len(volumes)}"]
        lines += [f"{e} {box} 1 {t} 0" for e, t in surfaces]
        bound = " ".join(str(b + 1) for b in range(bounding))
        lines += [f"{e} {box} 1 {t} {bounding}" + (f" {bound}" if bounding else "")
                  for e, t, _ in volumes]  # fmt: skip
        lines += ["$EndEntities", "$Nodes", f"1 {N_NODES} 1 {N_NODES}", f"3 1 0 {N_NODES}"]
        lines += [str(i + 1) for i in range(N_NODES)]
        lines += [f"{x!r} {y!r} {z!r}" for x, y, z in points.tolist()]
        total = sum(len(b[4]) for b in blocks)
        lines += ["$EndNodes", "$Elements", f"{len(blocks)} {total} 1 {total}"]
        number = 0
        for dim, entity, _, gtype, rows in blocks:
            lines.append(f"{dim} {entity} {gtype} {len(rows)}")
            for row in rows:
                number += 1
                lines.append(f"{number} " + " ".join(str(a + 1) for a in row))
        lines.append("$EndElements")
    path.write_text("\n".join(lines) + "\n")


INP_CASES = ["numbers", "words", "triangles", "two volume blocks", "inline set",
             "same id twice", "empty set", "comment in a set"]  # fmt: skip


@pytest.mark.parametrize("case", INP_CASES)
@pytest.mark.parametrize("cell", list(CELLS))
def test_abaqus_files_give_the_sets_they_gave_before(tmp_path, cell, case):
    path = tmp_path / "m.inp"
    _write_inp(path, cell, case)
    expected = _outcome(_reference_read, str(path))
    if case == "comment in a set":
        # meshio hands the set over empty; the file lists the three faces after the comment
        nq = CELLS[cell][4][1]
        assert "lid" not in [name for name, _ in expected[2]]
        expected = (*expected[:2], [("lid", _rows(3, nq, 3))], expected[3])
    assert _outcome(_branch_read, str(path)) == expected
    if case == "same id twice":
        assert expected[0] == "error" and "same integer region ID 1" in expected[2]
    else:
        assert expected[0] == "read" and expected[1]


@pytest.mark.parametrize(
    ("version", "bounding"), [("2.2", 0), ("4.1", 0), ("4.1", 6)], ids=["2.2", "4.1", "4.1 bounded"]
)
@pytest.mark.parametrize("case", list(GMSH_CASES))
@pytest.mark.parametrize("cell", list(CELLS))
def test_gmsh_files_give_the_sets_they_gave_before(tmp_path, cell, case, version, bounding):
    path = tmp_path / "m.msh"
    _write_msh(path, cell, case, version, bounding)
    expected = _outcome(_reference_read, str(path))
    assert _outcome(_branch_read, str(path)) == expected
