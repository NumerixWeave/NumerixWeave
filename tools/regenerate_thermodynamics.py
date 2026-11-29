#!/usr/bin/env python3
"""Regenerate committed Taichi thermodynamics source files.

This script discovers SymPy-based code generators under
``libs/ticonstit/src/ticonstit/Microstructure/thermodynamics/generators/``,
invokes each one's ``generate(**kwargs)`` callable, and writes the resulting
Taichi source strings into the sibling ``generated/`` directory. It also
refreshes ``generated/_MANIFEST.json`` with the path, generator dotted-name,
generator args, sympy version, sha256 of the emitted source, and an
ISO-8601 ``generated_at`` timestamp.

Constraint
----------
This tool MUST NOT depend on ``taichi``. Only ``sympy`` is allowed at the
generator layer; the generated files (which DO depend on taichi at runtime)
are emitted as plain source strings.

Usage
-----
::

    python tools/regenerate_thermodynamics.py            # write to disk
    python tools/regenerate_thermodynamics.py --dry-run  # in-memory only

Exit codes
----------
::

    0  success (files written, or dry-run completed cleanly)
    2  infrastructure error (missing sympy, generator import failure, etc.)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib
import importlib.util
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Paths and registry
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATORS_DIR = (
    REPO_ROOT
    / "libs"
    / "ticonstit"
    / "src"
    / "ticonstit"
    / "Microstructure"
    / "thermodynamics"
    / "generators"
)
GENERATED_DIR = (
    REPO_ROOT
    / "libs"
    / "ticonstit"
    / "src"
    / "ticonstit"
    / "Microstructure"
    / "thermodynamics"
    / "generated"
)
MANIFEST_PATH = GENERATED_DIR / "_MANIFEST.json"

# Per-generator default args. Currently the only generator is `dilute`,
# invoked with (n_phases=3, n_species=1). Extend this dict
# when new generators are added.
#
# Manifest keys use the long names ("number_of_phases" /
# "number_of_species"); the generator callable's kwargs are
# `n_phases` / `n_species`. The mapping below documents that bridge.
GENERATOR_INVOCATIONS: dict[str, dict[str, dict[str, int]]] = {
    "dilute": {
        "manifest_args": {"number_of_phases": 3, "number_of_species": 1},
        "call_kwargs": {"n_phases": 3, "n_species": 1},
    },
}


# ---------------------------------------------------------------------------
# Data carriers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeneratedFile:
    """A single emitted source file plus its manifest metadata."""

    path: str  # filename relative to generated/
    generator: str  # generator dotted path, e.g. "generators/dilute.py"
    generator_args: dict[str, int]  # manifest-schema args (number_of_phases, …)
    sympy_version: str
    sha256: str
    generated_at: str  # ISO-8601 UTC, masked during drift comparison
    content: str  # the source string itself (not in manifest)


# ---------------------------------------------------------------------------
# Generator discovery and invocation
# ---------------------------------------------------------------------------


def _load_generator_module(module_path: Path) -> Any:
    """Import a generator module from its filesystem path."""
    spec = importlib.util.spec_from_file_location(
        f"ticonstit_generator_{module_path.stem}", module_path
    )
    if spec is None or spec.loader is None:  # pragma: no cover - infra error
        raise RuntimeError(f"cannot load generator from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _discover_generators(generators_dir: Path) -> list[Path]:
    """Find generator modules: ``*.py`` files exposing ``generate()``.

    Skips ``__init__.py``. Emits a stderr warning for any ``*.py`` file
    that exists under ``generators/`` but is not registered in
    :data:`GENERATOR_INVOCATIONS` — adding a new generator without
    updating the registry would otherwise silently produce no output.
    """
    candidates = sorted(p for p in generators_dir.glob("*.py") if p.stem != "__init__")
    unregistered = [p for p in candidates if p.stem not in GENERATOR_INVOCATIONS]
    for p in unregistered:
        sys.stderr.write(
            f"warning: generator {p.name} found under {generators_dir} but not "
            f"registered in GENERATOR_INVOCATIONS; it will be skipped.\n"
            f"  Add an entry to tools/regenerate_thermodynamics.py to emit its output.\n"
        )
    registered = [p for p in candidates if p.stem in GENERATOR_INVOCATIONS]
    return registered


def _sympy_version() -> str:
    """Return sympy's reported version string. Raises ImportError if absent."""
    import sympy  # local import keeps the top of the file taichi-free *and* sympy-optional-at-discovery

    return sympy.__version__


def _hash_content(content: str) -> str:
    """SHA-256 of the source string, encoded as UTF-8."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _iso_utc_now() -> str:
    """ISO-8601 UTC timestamp with 'Z' suffix, second-precision."""
    return (
        _dt.datetime.now(tz=_dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def run_generators(
    *,
    now_provider: Callable[[], str] = _iso_utc_now,
) -> list[GeneratedFile]:
    """Invoke every registered generator and return the emitted files.

    Parameters
    ----------
    now_provider:
        Callable returning an ISO-8601 timestamp string. Injectable for
        deterministic tests; defaults to :func:`_iso_utc_now`.

    Returns
    -------
    list[GeneratedFile]
        One entry per emitted file, sorted by output filename for stable
        manifest ordering.

    Raises
    ------
    ImportError
        If ``sympy`` is not installed.
    RuntimeError
        If a registered generator module fails to load or returns an
        ill-shaped result.
    """
    # Verify sympy presence up front for a clear error message; the
    # generator modules themselves will import sympy when loaded.
    sympy_v = _sympy_version()

    emitted: list[GeneratedFile] = []
    timestamp = now_provider()
    for module_path in _discover_generators(GENERATORS_DIR):
        try:
            module = _load_generator_module(module_path)
        except Exception as exc:  # pragma: no cover - infra error
            raise RuntimeError(f"failed to import generator {module_path}: {exc}") from exc
        if not hasattr(module, "generate"):
            raise RuntimeError(
                f"generator {module_path} does not expose a top-level `generate` callable"
            )
        invocation = GENERATOR_INVOCATIONS[module_path.stem]
        call_kwargs = invocation["call_kwargs"]
        manifest_args = dict(invocation["manifest_args"])

        result = module.generate(**call_kwargs)
        if not isinstance(result, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in result.items()
        ):
            raise RuntimeError(
                f"generator {module_path} must return dict[str, str]; got {type(result).__name__}"
            )
        for filename, source in result.items():
            emitted.append(
                GeneratedFile(
                    path=filename,
                    generator=f"generators/{module_path.name}",
                    generator_args=manifest_args,
                    sympy_version=sympy_v,
                    sha256=_hash_content(source),
                    generated_at=timestamp,
                    content=source,
                )
            )

    emitted.sort(key=lambda gf: gf.path)
    return emitted


# ---------------------------------------------------------------------------
# Manifest assembly + writing
# ---------------------------------------------------------------------------


def build_manifest(files: list[GeneratedFile]) -> dict[str, Any]:
    """Build the ``_MANIFEST.json`` payload from generated files.

    Schema::

        {"generated_files": [
            {"path": "<file>", "generator": "<rel-path>",
             "generator_args": {...}, "sympy_version": "<ver>",
             "sha256": "<hex>", "generated_at": "<iso>"},
            ...
        ]}
    """
    return {
        "generated_files": [
            {
                "path": f.path,
                "generator": f.generator,
                "generator_args": f.generator_args,
                "sympy_version": f.sympy_version,
                "sha256": f.sha256,
                "generated_at": f.generated_at,
            }
            for f in files
        ]
    }


def write_outputs(files: list[GeneratedFile]) -> None:
    """Write each generated file plus the manifest to disk under ``generated/``."""
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    # Make the directory an importable package so consumers can do
    # `from ticonstit.Microstructure.thermodynamics.generated import …`.
    init_path = GENERATED_DIR / "__init__.py"
    if not init_path.exists():
        init_path.write_text('"""AUTO-GENERATED package — see _MANIFEST.json for provenance."""\n')
    for f in files:
        (GENERATED_DIR / f.path).write_text(f.content)
    manifest = build_manifest(files)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate committed Taichi thermodynamics source files."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run generators in-memory; do not write to disk.",
    )
    args = parser.parse_args(argv)

    try:
        files = run_generators()
    except ImportError as exc:
        sys.stderr.write(f"error: sympy is required ({exc})\n")
        return 2
    except RuntimeError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    if args.dry_run:
        sys.stdout.write(
            f"dry-run: {len(files)} file(s) generated in-memory:\n"
            + "".join(f"  {f.path}  (sha256={f.sha256})\n" for f in files)
        )
        return 0

    write_outputs(files)
    sys.stdout.write(
        f"wrote {len(files)} file(s) to {GENERATED_DIR}:\n"
        + "".join(f"  {f.path}\n" for f in files)
        + f"manifest: {MANIFEST_PATH}\n"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
