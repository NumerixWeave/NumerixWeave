"""Each application reports the version of its installed distribution, in both places."""

from __future__ import annotations

import importlib
from importlib import metadata

import pytest

APPLICATIONS = ("tifem", "tifft", "tipf")


def _described_version(app: str) -> str:
    module = importlib.import_module(f"{app}_capability_descriptor")
    return module.registration().descriptor.distribution_version


@pytest.mark.parametrize("app", APPLICATIONS)
def test_module_and_descriptor_report_the_installed_version(app):
    installed = metadata.version(f"nw-{app}")
    assert importlib.import_module(app).__version__ == installed
    assert _described_version(app) == installed


@pytest.mark.parametrize("app", APPLICATIONS)
def test_descriptor_of_a_source_tree_without_metadata(app, monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, "version", missing)
    assert _described_version(app) == "0+unknown"
