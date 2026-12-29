"""The files that the service finds in a mesh are the ones that TiFEM's reader opens.

The service looks for them before it lets an application read the mesh, and it cannot use the
reader itself. Every form in which a file can be named is given to both.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from nw_capabilities.input_files import included_files
from tifem.Mesh import abaqus

NODES = "1, 0, 0, 0\n"
BLOCK = f"*NODE\n{NODES}"

#: The lines of the mesh, and every file that they lead to with its text.
FORMS: dict[str, tuple[list[str], dict[str, str]]] = {
    "include": (["*INCLUDE, INPUT=a.inc"], {"a.inc": BLOCK}),
    "case and blanks": (["  * include ,  In Put = a.inc  "], {"a.inc": BLOCK}),
    "blank in the name": (["*INCLUDE, INPUT=a b.inc"], {"a b.inc": BLOCK}),
    "quoted comma": (['*INCLUDE, INPUT="a, b.inc"'], {"a, b.inc": BLOCK}),
    "quoted equals sign": (['*INCLUDE, INPUT="a=b.inc"'], {"a=b.inc": BLOCK}),
    "continued": (["*INCLUDE,", "** a comment", "", "  INPUT=a.inc"], {"a.inc": BLOCK}),
    "continued after the name": (["*NODE, INPUT=a.txt,", "NSET=all"], {"a.txt": NODES}),
    "comma at the end of the file": (["*NODE, INPUT=a.txt,"], {"a.txt": NODES}),
    "byte-order mark": (["\xef\xbb\xbf*INCLUDE, INPUT=a.inc"], {"a.inc": BLOCK}),
    "Latin-1 name": (["*INCLUDE, INPUT=n\xe4he.inc"], {"n\xe4he.inc": BLOCK}),
    "Windows line ends": (["*INCLUDE,\r", "INPUT=a.inc\r"], {"a.inc": BLOCK}),
    "nodes": (["*NODE, NSET=all, INPUT=a.txt"], {"a.txt": NODES}),
    "elements": (["*ELEMENT, TYPE=C3D4, INPUT=a.txt"], {"a.txt": "1, 1, 2, 3, 4\n"}),
    "node set": (["*NSET, NSET=s, INPUT=a.txt"], {"a.txt": "1\n"}),
    "element set": (["*ELSET, ELSET=s, INPUT=a.txt"], {"a.txt": "1\n"}),
    "data of an included file": (
        ["*INCLUDE, INPUT=a.inc"],
        {"a.inc": "*NODE, INPUT=b.txt\n", "b.txt": NODES},
    ),
    "from the folder of the mesh": (
        ["*INCLUDE, INPUT=sub/a.inc"],
        {"sub/a.inc": "*INCLUDE, INPUT=b.inc\n", "b.inc": BLOCK},
    ),
    "beside the including file": (
        ["*INCLUDE, INPUT=sub/a.inc"],
        {"sub/a.inc": "*INCLUDE, INPUT=b.inc\n", "sub/b.inc": BLOCK},
    ),
    "keywords that are skipped": (
        ["*AMPLITUDE, NAME=A, INPUT=gone.txt", "**INCLUDE, INPUT=gone.inc", "*NODE, INPUT=a.txt"],
        {"a.txt": NODES},
    ),
}


def _opened(mesh: Path) -> set[Path]:
    """What the reader opens besides the mesh."""
    return {file.resolve() for file in abaqus._Reader(mesh).files[1:]}


def _found(mesh: Path) -> set[Path]:
    return {file for _, file in included_files(mesh)}


@pytest.mark.parametrize(("lines", "files"), FORMS.values(), ids=FORMS)
def test_the_service_finds_what_the_reader_opens(
    tmp_path: Path, lines: list[str], files: dict[str, str]
) -> None:
    mesh = tmp_path / "mesh.inp"
    mesh.write_bytes(("\n".join(lines) + "\n").encode("latin-1"))
    for name, text in files.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text)
    expected = {(tmp_path / name).resolve() for name in files}
    assert _opened(mesh) == expected
    assert _found(mesh) == expected


def test_an_absolute_name_is_found(tmp_path: Path) -> None:
    (tmp_path / "cases").mkdir()
    (tmp_path / "a.inc").write_text(BLOCK)
    mesh = tmp_path / "cases/mesh.inp"
    mesh.write_text(f"*INCLUDE, INPUT={tmp_path / 'a.inc'}\n")
    assert _opened(mesh) == _found(mesh) == {(tmp_path / "a.inc").resolve()}


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_a_linked_file_names_files_beside_the_link(tmp_path: Path) -> None:
    for name in ("linked", "shared"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "nodes.txt").write_text(NODES)
    (tmp_path / "shared/a.inc").write_text("*NODE, INPUT=nodes.txt\n")
    (tmp_path / "linked/a.inc").symlink_to(tmp_path / "shared/a.inc")
    mesh = tmp_path / "mesh.inp"
    mesh.write_text("*INCLUDE, INPUT=linked/a.inc\n")
    expected = {(tmp_path / name).resolve() for name in ("shared/a.inc", "linked/nodes.txt")}
    assert _opened(mesh) == _found(mesh) == expected
