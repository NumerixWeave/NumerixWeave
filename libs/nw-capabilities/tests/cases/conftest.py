"""A listed folder for cases, and tools that work in it."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from nw_capabilities.cases import CaseEditor
from nw_capabilities.cases.folders import source_checkout
from nw_capabilities.registry import ProviderRegistry


class SharedRegistry(ProviderRegistry):
    """Keeps the applications loaded from one test to the next, whoever closes its tools."""

    def close(self) -> None:
        pass


@pytest.fixture(scope="session")
def shared_registry() -> Iterator[ProviderRegistry]:
    registry = SharedRegistry(directory=source_checkout())
    yield registry
    registry.workers.close()


@pytest.fixture
def case_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The only folder on the engineer's list."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "config"))
    folder = tmp_path / "cases"
    folder.mkdir()
    (tmp_path / "config/numerixweave").mkdir(parents=True)
    (tmp_path / "config/numerixweave/case-folders.txt").write_text(f"{folder}\n")
    return folder


@pytest.fixture
def editor(case_folder: Path, shared_registry: ProviderRegistry) -> CaseEditor:
    return CaseEditor(case_folder, registry=shared_registry)


@pytest.fixture
def start_folder(editor: CaseEditor, tmp_path: Path) -> Path:
    """A folder that is not listed, with the mesh of the listed case ``study/block.yaml``.

    The case names the mesh from the top of this folder.
    """
    parameters = {
        "size": [1.0, 1.0, 1.0],
        "elements": [1, 1, 1],
        "material": {"E": 200.0, "nu": 0.3},
        "formulation": "small_strain",
        "strain": 1.0e-3,
    }
    editor.case_new("tifem", "case.generate.block", "study/block.yaml", parameters)
    folder = tmp_path / "start"
    (folder / "meshes").mkdir(parents=True)
    case = editor.base / "study/block.yaml"
    case.with_name("block.inp").rename(folder / "meshes/block.inp")
    document = yaml.safe_load(case.read_text(encoding="utf-8"))
    document["mesh"]["file"] = "meshes/block.inp"
    case.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return folder
