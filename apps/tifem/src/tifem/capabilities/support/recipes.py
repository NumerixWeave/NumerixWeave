"""Recipe catalogue loader: one validated seed config per FEM demo under ``examples/fem/demos/``.

Entry points: :func:`load_recipe_catalogue`, :func:`catalogued_demo_names`.
Entries carry ``id``, ``source`` ("demo"), ``demo``, ``path``, ``label``,
``status`` ("working" | "broken"), ``config`` and ``errors``; the ``demo_RMT:``
meta block is stripped before validation (``SimConfig`` forbids extra keys).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from tifem.capabilities.authoring_data.source_inventory import (
    DemoRecord,
    discover_demos,
    find_repo_root,
)

#: Workspace root, found by its ``REPO_ROOT_MARKERS`` files.
_REPO_ROOT = find_repo_root()

_META_KEYS_TO_STRIP = {"demo_RMT"}


def _representative_config(demo: DemoRecord) -> Path:
    """Pick *demo*'s canonical config: top-level ``config.yaml``, else first top-level, else first nested."""
    top_level = [c for c in demo.config_paths if c.parent == demo.dir_path]
    for cfg in top_level:
        if cfg.name == "config.yaml":
            return cfg
    if top_level:
        return top_level[0]
    return demo.config_paths[0]


def _enumerate_demo_config_relpaths() -> list[str]:
    """Repo-relative POSIX paths, one representative config per discovered demo."""
    return [
        _representative_config(demo).relative_to(_REPO_ROOT).as_posix()
        for demo in discover_demos(_REPO_ROOT)
    ]


#: One representative config per FEM demo; module-level because the stale-recipe audit reads it via ``getattr``.
_DEMO_CONFIGS: list[str] = _enumerate_demo_config_relpaths()


def _recipe_id_for(rel_path: str) -> tuple[str, str]:
    """Return ``(demo_dir, recipe_id)``: ``demo_<dir>`` for ``config.yaml``, ``demo_<dir>_<stem>`` otherwise."""
    parts = Path(rel_path).parts  # ('examples','fem','demos','<demo>','<cfg>.yaml')
    if len(parts) >= 4:
        demo_dir = parts[3]
        stem = Path(rel_path).stem
        recipe_id = f"demo_{demo_dir}" if stem == "config" else f"demo_{demo_dir}_{stem}"
    else:
        demo_dir = Path(rel_path).stem
        recipe_id = f"demo_{demo_dir}"
    return demo_dir, recipe_id


def _load_one(
    path: Path,
    source: str,
    recipe_id: str,
    label: str,
) -> dict[str, Any]:
    """Load and validate one YAML file into a recipe entry with ``status`` "working" or "broken"."""
    # Deferred import: keeps taichi out of module import.
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import SimConfig

    entry: dict[str, Any] = {
        "id": recipe_id,
        "source": source,
        "path": str(path),
        "label": label,
    }

    try:
        with path.open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            raise ValueError(f"Root of YAML must be a dictionary, got {type(raw).__name__!r}")
    except Exception as exc:
        entry["status"] = "broken"
        entry["config"] = {}
        entry["errors"] = [f"YAML load error: {exc}"]
        return entry

    stripped = {k: v for k, v in raw.items() if k not in _META_KEYS_TO_STRIP}

    try:
        SimConfig.model_validate(stripped)
        entry["status"] = "working"
        entry["config"] = stripped
    except ValidationError as exc:
        entry["status"] = "broken"
        entry["config"] = stripped
        entry["errors"] = [
            f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors()
        ]

    return entry


def _label_from_raw(raw: dict[str, Any], fallback: str) -> str:
    """Return the ``name`` field from *raw* YAML, falling back to *fallback*."""
    name = raw.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return fallback


def catalogued_demo_names() -> set[str]:
    """Demo directory names the catalogue covers (no YAML parse, no validation)."""
    return {_recipe_id_for(rel)[0] for rel in _DEMO_CONFIGS}


def load_recipe_catalogue() -> list[dict[str, Any]]:
    """Load and validate every demo recipe, in discovery order; never raises (broken entries carry ``errors``)."""
    recipes: list[dict[str, Any]] = []

    for rel_path in _DEMO_CONFIGS:
        abs_path = _REPO_ROOT / rel_path
        demo_dir, recipe_id = _recipe_id_for(rel_path)

        try:
            with abs_path.open(encoding="utf-8") as fh:
                raw_peek = yaml.safe_load(fh)
            if not isinstance(raw_peek, dict):
                raw_peek = {}
            stripped_peek = {k: v for k, v in raw_peek.items() if k not in _META_KEYS_TO_STRIP}
            label = _label_from_raw(stripped_peek, recipe_id)
        except Exception:
            label = recipe_id

        entry = _load_one(abs_path, "demo", recipe_id, label)
        entry["demo"] = demo_dir
        recipes.append(entry)

    return recipes


__all__ = ["catalogued_demo_names", "load_recipe_catalogue"]
