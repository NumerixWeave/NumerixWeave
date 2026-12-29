"""Only folders on the engineer's list are read."""

from __future__ import annotations

from pathlib import Path

import pytest

from nw_capabilities.cases import CaseFolders, CaseToolError, folder_list_file


@pytest.fixture
def listed(tmp_path: Path) -> CaseFolders:
    for name in ("cases/inner", "partner", "checkout/examples"):
        (tmp_path / name).mkdir(parents=True)
    list_file = tmp_path / "case-folders.txt"
    list_file.write_text(f"# my cases\n\n{tmp_path}/cases\n{tmp_path}/cases/inner\n")
    return CaseFolders(list_file, checkout=tmp_path / "checkout")


def test_the_closest_listed_folder_is_chosen(listed: CaseFolders, tmp_path: Path) -> None:
    assert listed.containing(tmp_path / "cases/a.yaml")[1].path == tmp_path / "cases"
    assert listed.containing(tmp_path / "cases/inner/a.yaml")[1].path == tmp_path / "cases/inner"


def test_the_demonstrations_are_read_from_the_top_of_the_checkout(
    listed: CaseFolders, tmp_path: Path
) -> None:
    file, folder = listed.containing(tmp_path / "checkout/examples/config.yaml")
    assert file.name == "config.yaml"
    assert folder.provider_directory == tmp_path / "checkout"
    with pytest.raises(CaseToolError):
        listed.containing(tmp_path / "checkout/config.yaml")


@pytest.mark.parametrize("path", ["partner/a.yaml", "cases/../partner/a.yaml", "cases-2/a.yaml"])
def test_every_other_path_is_refused_and_the_list_is_named(
    listed: CaseFolders, tmp_path: Path, path: str
) -> None:
    with pytest.raises(CaseToolError, match=r"case-folders\.txt") as raised:
        listed.containing(tmp_path / path)
    assert raised.value.code == "folder_not_listed"


def test_a_link_out_of_a_listed_folder_is_refused(listed: CaseFolders, tmp_path: Path) -> None:
    (tmp_path / "partner/a.yaml").touch()
    (tmp_path / "cases/a.yaml").symlink_to(tmp_path / "partner/a.yaml")
    with pytest.raises(CaseToolError, match="partner"):
        listed.containing(tmp_path / "cases/a.yaml")


def test_an_edit_of_the_list_counts_at_once(listed: CaseFolders, tmp_path: Path) -> None:
    with pytest.raises(CaseToolError):
        listed.containing(tmp_path / "partner/a.yaml")
    listed.list_file.write_text(f"{tmp_path}/partner\n")
    listed.containing(tmp_path / "partner/a.yaml")
    with pytest.raises(CaseToolError):
        listed.containing(tmp_path / "cases/a.yaml")


def test_a_missing_list_allows_the_demonstrations_only(tmp_path: Path) -> None:
    folders = CaseFolders(tmp_path / "none.txt", checkout=tmp_path)
    assert [item.path for item in folders.readable()] == [tmp_path / "examples"]


def test_a_relative_line_is_refused_with_its_number(listed: CaseFolders) -> None:
    listed.list_file.write_text("# cases\ncases\n")
    with pytest.raises(CaseToolError, match="line 2"):
        listed.readable()


def test_the_list_is_one_file_per_user(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert folder_list_file() == tmp_path / "numerixweave" / "case-folders.txt"
