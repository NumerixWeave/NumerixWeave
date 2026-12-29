"""Input files are found wherever the document names them."""

from __future__ import annotations

from pathlib import Path

from nw_capabilities.input_files import included_files, named_input_files, replace_input_file

FIELDS = ("/mesh/file", "/seeds/*/path")


def test_a_star_covers_every_item_of_a_list() -> None:
    document = {
        "mesh": {"file": "part.inp"},
        "seeds": [{"kind": "blob"}, {"path": "a.npz"}, {"path": "b.npz"}],
    }
    assert named_input_files(document, FIELDS) == (
        ("/mesh/file", "part.inp"),
        ("/seeds/1/path", "a.npz"),
        ("/seeds/2/path", "b.npz"),
    )


def test_absent_and_empty_fields_name_no_file() -> None:
    assert named_input_files({"mesh": {"file": None}, "seeds": {"path": "a.npz"}}, FIELDS) == ()
    assert named_input_files(None, FIELDS) == ()


def test_a_file_that_may_not_be_opened_is_named_and_stays_closed(tmp_path: Path) -> None:
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "mesh.inp").write_text("*INCLUDE, INPUT=../secret.inp\n")
    (tmp_path / "secret.inp").write_text("*INCLUDE, INPUT=deeper.inp\n")

    def inside(path: Path) -> bool:
        return path.resolve().is_relative_to(cases.resolve())

    secret = ("../secret.inp", (tmp_path / "secret.inp").resolve())
    assert included_files(cases / "mesh.inp", inside) == (secret,)
    assert [name for name, _ in included_files(cases / "mesh.inp")] == [secret[0], "deeper.inp"]


def test_an_included_file_can_have_any_name_and_include_further_files(tmp_path: Path) -> None:
    (tmp_path / "mesh.inp").write_text("*INCLUDE, INPUT=nodes.inc\n*INCLUDE, INPUT=sets\n")
    (tmp_path / "nodes.inc").write_text("*NODE\n1, 0, 0, 0\n*Include, input=part/more.txt\n")
    (tmp_path / "sets").write_text("*NSET, NSET=a\n1\n*INCLUDE, INPUT=mesh.inp\n")
    (tmp_path / "part").mkdir()
    (tmp_path / "part/more.txt").write_text("2, 1, 0, 0\n")

    found = {name for name, _ in included_files(tmp_path / "mesh.inp")}
    assert found == {"nodes.inc", "sets", "part/more.txt"}
    assert included_files(tmp_path / "nodes.inc") == ()


def test_replacing_a_file_reaches_into_lists() -> None:
    document = {"seeds": [{"path": "a.npz"}, {"path": "b.npz"}]}
    replace_input_file(document, "/seeds/1/path", "/cases/b.npz")
    assert document == {"seeds": [{"path": "a.npz"}, {"path": "/cases/b.npz"}]}
