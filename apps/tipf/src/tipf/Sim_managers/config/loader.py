"""YAML/JSON loader for tipf configs; :func:`load_sim_config` returns a validated ``SimConfig``.

Only schema version ``"2.0"`` is accepted; legacy flat cases must be migrated with
``tools/migrate_tipf_case.py``. ``pydantic.ValidationError`` propagates unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from nw_capabilities.strict_yaml import DuplicateKeyError, load_json, load_yaml
from tipf.Sim_managers.config.schema import SimConfig

SUPPORTED_VERSIONS = {"2.0"}

_MIGRATION_COMMAND = "python tools/migrate_tipf_case.py INPUT OUTPUT"
_LEGACY_BC_FACE_KEYS = frozenset({"x_min", "x_max", "y_min", "y_max", "z_min", "z_max"})

_YAML_EXT = {".yaml", ".yml"}
_JSON_EXT = {".json"}


class ConfigError(Exception):
    """Config loading failed: unsupported extension or version, parse error, or non-mapping top level."""


class ConfigLoader:
    """Loads and validates tipf simulation configuration from YAML / JSON."""

    @classmethod
    def load(cls, path: str | Path) -> SimConfig:
        """Load a ``.yaml``/``.yml``/``.json`` file and return a validated ``SimConfig``.

        Raises:
            FileNotFoundError: ``path`` does not exist.
            ConfigError: bad extension, parse failure, non-mapping top level or bad version.
            pydantic.ValidationError: the payload violates the schema.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        ext = path.suffix.lower()
        if ext in _YAML_EXT:
            raw = cls._parse_yaml(path)
        elif ext in _JSON_EXT:
            raw = cls._parse_json(path)
        else:
            raise ConfigError(
                f"Unsupported config extension '{ext}' for {path}. Use .yaml, .yml, or .json."
            )

        if raw is None:
            raise ConfigError(f"Empty configuration file: {path}")
        if not isinstance(raw, dict):
            raise ConfigError(f"Expected mapping at top level of {path}, got {type(raw).__name__}.")

        return cls.from_dict(raw, source=str(path))

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str = "<dict>") -> SimConfig:
        """Validate a dict against :class:`SimConfig`.

        Raises:
            ConfigError: unsupported ``version`` or a legacy flat ``bc`` block.
        """
        version = data.get("version")
        if str(version) not in SUPPORTED_VERSIONS:
            raise ConfigError(
                f"Unsupported config version '{version}' in {source}. "
                f"Supported: {sorted(SUPPORTED_VERSIONS)}. Migrate legacy "
                f"input with: {_MIGRATION_COMMAND}"
            )
        bc = data.get("bc")
        if isinstance(bc, dict) and _LEGACY_BC_FACE_KEYS.intersection(bc):
            raise ConfigError(
                f"Legacy flat boundary configuration in {source} is not "
                "supported by schema version 2. Migrate legacy input with: "
                f"{_MIGRATION_COMMAND}"
            )
        return SimConfig.model_validate(data)

    @staticmethod
    def _parse_yaml(path: Path) -> Any:
        try:
            with open(path, encoding="utf-8") as f:
                return load_yaml(f.read())
        except yaml.YAMLError as exc:
            raise ConfigError(f"Failed to parse YAML from {path}: {exc}") from exc

    @staticmethod
    def _parse_json(path: Path) -> Any:
        try:
            with open(path, encoding="utf-8") as f:
                return load_json(f.read())
        except (json.JSONDecodeError, DuplicateKeyError) as exc:
            raise ConfigError(f"Failed to parse JSON from {path}: {exc}") from exc


def load_sim_config(path: str | Path) -> SimConfig:
    """Load a tipf config file; see :meth:`ConfigLoader.load` for the raised errors."""
    return ConfigLoader.load(path)


__all__ = [
    "SUPPORTED_VERSIONS",
    "ConfigError",
    "ConfigLoader",
    # Re-exported so callers need not import pydantic.
    "ValidationError",
    "load_sim_config",
]
