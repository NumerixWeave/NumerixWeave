"""The example law package of ticonstit, laid out as an installed distribution for a test.

The layout code belongs to ticonstit's tests and is loaded by path, like other references
shared between members.
"""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[4] / "libs/ticonstit/tests/_helpers/law_packages.py"
_SPEC = importlib.util.spec_from_file_location("_ticonstit_law_packages", _PATH)
law_packages = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(law_packages)

#: ``Law`` block of a card for the installed ``SwiftJ2``.
SWIFT_LAW = {
    "name": "SwiftJ2",
    "params": {**law_packages.SWIFT_PARAMS, "backstress": law_packages.BACKSTRESS},
}


def install_swift(site: Path, monkeypatch) -> Path:
    """Install the example package into ``site`` for this test; returns its directory."""
    target = law_packages.install_wheel(site, law_packages.SWIFT_PROJECT)
    law_packages.use_site(monkeypatch, site)
    return target


#: ``Law`` block of a card for the installed ``ChabocheResidual`` (``local_residual/1``, one
#: unknown), and the equal card of the shipped ``Chaboche``.
CHABOCHE_RESIDUAL_LAW = {"name": "ChabocheResidual", "params": dict(law_packages.CHABOCHE_PARAMS)}
CHABOCHE_LAW = {"name": "Chaboche", "params": law_packages.CHABOCHE_CARD_PARAMS}


def install_chaboche_residual(site: Path, monkeypatch, change=None) -> Path:
    """Install the one-unknown Chaboche example into ``site`` for this test, after
    ``change(manifest)`` when given; returns its directory."""
    project = law_packages.CHABOCHE_PROJECT
    if change is not None:
        import shutil

        copy = site.parent / "chaboche_project"
        shutil.copytree(project, copy)
        law_packages.edit_manifest(law_packages.root_of(copy), change)
        project = copy
    target = law_packages.install_wheel(site, project)
    law_packages.use_site(monkeypatch, site)
    return target


#: Name of the example HEX8 table: the class HEX8's nodes and 2x2x2 Gauss rule as an
#: ``element/1`` item, its points in another order than the class's.
HEX8_TABLE = "hex8_table"


def install_elements(site: Path, monkeypatch, change=None) -> Path:
    """Install the example element package into ``site`` for this test, after
    ``change(table)`` on the HEX8 table with fresh hashes when given; returns its directory."""
    import json
    import shutil

    project = law_packages.ELEMENT_PROJECT
    if change is not None:
        copy = site.parent / "elements_project"
        shutil.copytree(project, copy)
        path = law_packages.root_of(copy) / "elements" / f"{HEX8_TABLE}.json"
        table = json.loads(path.read_text("utf-8"))
        change(table)
        path.write_text(json.dumps(table))
        law_packages.edit_manifest(law_packages.root_of(copy), lambda manifest: None)
        project = copy
    target = law_packages.install_wheel(site, project)
    law_packages.use_site(monkeypatch, site)
    return target
