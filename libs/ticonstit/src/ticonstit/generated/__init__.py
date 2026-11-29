"""AUTO-GENERATED package — see _manifest.json for provenance.

Reads ``_manifest.json`` and, for each entry in its ``laws`` list, imports the
corresponding generated submodule and registers the law in the constitutive-law
registry (``ticonstit.registry``).

Design notes
------------
- **Lazy imports.** Generated submodules (which may import Taichi) are imported
  *inside* the manifest loop, never at module top level. Importing this package
  with an empty ``laws`` list imports no submodules and registers nothing.
- **Idempotent registration.** Each law is registered only if its name is not
  already present in the ``plasticity`` bucket, so re-importing this package (or
  a prior manual registration of the same name) does not raise a duplicate error.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

from ticonstit.registry import list_laws, register_plasticity

_MANIFEST_PATH = Path(__file__).parent / "_manifest.json"


def _load_manifest() -> dict:
    """Return the parsed ``_manifest.json`` as a dict."""
    with _MANIFEST_PATH.open(encoding="utf-8") as fh:
        return json.load(fh)


def _register_from_manifest() -> None:
    """Import and register every generated law listed in the manifest.

    Imports are lazy (per-entry) and registration is idempotent (skips names
    already present in the plasticity registry). A missing or empty ``laws``
    list is a no-op.
    """
    manifest = _load_manifest()
    for entry in manifest.get("laws", []):
        name = entry["name"]
        if name in list_laws("plasticity"):
            # Already registered (idempotent re-import / prior manual registration).
            continue
        # Resolve the submodule from the manifest ``source`` filename (its stem),
        # mirroring the explicit ``path`` field in the thermodynamics manifest.
        # This decouples the file name from the class name: a class named
        # ``SwiftVoce`` lives in ``swift_voce.py`` (``name.lower()`` would give the
        # wrong ``swiftvoce``).
        module_stem = Path(entry["source"]).stem
        module = importlib.import_module(f"ticonstit.generated.plasticity.{module_stem}")
        cls = getattr(module, entry["exports"])
        parameters = entry.get("parameters", {})
        register_plasticity(
            name,
            cls,
            required=tuple(parameters.get("required", ())),
            optional=tuple(parameters.get("optional", ())),
            generated=True,
            source_hash=entry.get("source_hash"),
            contract=entry.get("target_contract"),
        )


_register_from_manifest()
