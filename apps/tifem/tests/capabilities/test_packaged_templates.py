"""Packaged TiFEM templates match the checkout demos and load without a repo root."""

from __future__ import annotations

from pathlib import Path

import pytest

from tifem.capabilities import workflows
from tifem.capabilities.authoring_data import source_inventory
from tifem.capabilities.authoring_data.authority import _DEMO_NUM_RE
from tifem.capabilities.demo_sources import demo_tree
from tifem.capabilities.provider import TifemCapabilityProvider
from tifem.capabilities.support.recipes import load_recipe_catalogue

REPO_ROOT = Path(__file__).resolve().parents[4]
PACKAGED = Path(__file__).resolve().parents[2] / "src/tifem/capabilities/demo_templates"


def test_packaged_demo_yaml_matches_the_checkout() -> None:
    live = REPO_ROOT / "examples/fem/demos"
    packaged_configs = sorted(PACKAGED.glob("*/config*.yaml")) + sorted(
        PACKAGED.glob("*/*/config*.yaml")
    )
    assert packaged_configs
    for packaged in packaged_configs:
        relative = packaged.relative_to(PACKAGED)
        live_file = live / relative
        assert live_file.is_file(), relative
        assert packaged.read_text(encoding="utf-8") == live_file.read_text(encoding="utf-8")


def test_recipe_catalogue_loads_from_the_live_or_packaged_demo_tree() -> None:
    recipes = load_recipe_catalogue()
    assert recipes
    tree = demo_tree()
    assert tree.demos_dir.is_dir()
    discovered = {
        path.name
        for path in tree.demos_dir.iterdir()
        if path.is_dir() and any(path.rglob("config*.yaml"))
    }
    assert {recipe["demo"] for recipe in recipes} == discovered


def test_the_listed_regression_files_are_those_of_the_checkout() -> None:
    folder = REPO_ROOT / source_inventory.REGRESSION_DIR_REL
    naming_a_demo = [
        file.name for file in sorted(folder.glob("test_*.py")) if _DEMO_NUM_RE.search(file.name)
    ]
    assert list(source_inventory.REGRESSION_FILES_NAMING_A_DEMO) == naming_a_demo


def test_a_package_without_a_checkout_offers_the_same_catalogs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def metadata() -> list[object]:
        workflows.load_workflow_cards.cache_clear()
        provider = TifemCapabilityProvider()
        return [provider.catalogs(), provider.workflows(), provider.authoring_profile()]

    def no_checkout(start: Path | None = None) -> Path:
        raise RuntimeError("not in a checkout")

    in_checkout = metadata()
    monkeypatch.setattr(source_inventory, "find_repo_root", no_checkout)
    monkeypatch.setattr("tifem.capabilities.demo_sources.checkout_root", lambda explicit=None: None)
    monkeypatch.chdir(tmp_path)
    try:
        assert source_inventory.source_root() == PACKAGED
        assert metadata() == in_checkout
    finally:
        workflows.load_workflow_cards.cache_clear()
