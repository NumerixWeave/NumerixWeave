"""The import-time Taichi backend check shared by every package that imports Taichi.

Each copy of ``_taichi_backend.py`` is loaded from its file, without importing
its package, while ``importlib.metadata`` reports a chosen set of installed
distributions.
"""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
from pathlib import Path

import pytest

WORKSPACE = Path(__file__).resolve().parents[2]

# Import package -> (source folder, distribution).
PACKAGES = {
    "ticonstit": ("libs/ticonstit/src/ticonstit", "nw-ticonstit"),
    "tisolvers": ("libs/tisolvers/src/tisolvers", "nw-tisolvers"),
    "tiprpo": ("libs/tiprpo/src/tiprpo", "nw-tiprpo"),
    "tidist": ("libs/tidist/src/tidist", "nw-tidist"),
    "nw_flowtrace": ("libs/nw-flowtrace/src/nw_flowtrace", "nw-flowtrace"),
    "tifem": ("apps/tifem/src/tifem", "nw-tifem"),
    "tifft": ("apps/tifft/src/tifft", "nw-tifft"),
    "tipf": ("apps/tipf/src/tipf", "nw-tipf"),
}


def _load_guard(package: str, installed: set[str], monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.metadata.distribution

    def fake(name: str):
        if name in ("taichi", "nw-engine"):
            if name in installed:
                return real("pytest")  # any present distribution will do
            raise importlib.metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(importlib.metadata, "distribution", fake)
    path = WORKSPACE / PACKAGES[package][0] / "_taichi_backend.py"
    spec = importlib.util.spec_from_file_location(f"{package}._taichi_backend", path)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


@pytest.mark.parametrize("package", sorted(PACKAGES))
@pytest.mark.parametrize("installed", [{"taichi"}, {"nw-engine"}])
def test_one_backend_imports(package, installed, monkeypatch):
    _load_guard(package, installed, monkeypatch)


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_no_backend_names_engine_bundle(package, monkeypatch):
    dist = PACKAGES[package][1]
    with pytest.raises(ImportError) as excinfo:
        _load_guard(package, set(), monkeypatch)
    message = str(excinfo.value)
    assert dist in message
    assert "'numerixweave-engine'" in message


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_both_backends_say_how_to_repair(package, monkeypatch):
    with pytest.raises(ImportError) as excinfo:
        _load_guard(package, {"taichi", "nw-engine"}, monkeypatch)
    message = str(excinfo.value)
    assert "overwrite each other" in message
    assert "pip uninstall" in message
    assert "--force-reinstall" in message


def test_every_copy_is_identical():
    texts = {
        package: (WORKSPACE / folder / "_taichi_backend.py").read_bytes()
        for package, (folder, _) in PACKAGES.items()
    }
    assert len(set(texts.values())) == 1, sorted(texts)


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_package_runs_the_check_before_it_can_import_taichi(package):
    """In ``__init__.py`` the check comes before any submodule import or ``import taichi``."""
    tree = ast.parse((WORKSPACE / PACKAGES[package][0] / "__init__.py").read_text("utf-8"))
    imports = [
        node
        for node in tree.body
        if (isinstance(node, ast.ImportFrom) and (node.level or node.module == "taichi"))
        or (isinstance(node, ast.Import) and any(a.name == "taichi" for a in node.names))
    ]
    first = imports[0]
    assert isinstance(first, ast.ImportFrom), ast.dump(first)
    assert (first.level, first.module, [a.name for a in first.names]) == (
        1,
        None,
        ["_taichi_backend"],
    )
