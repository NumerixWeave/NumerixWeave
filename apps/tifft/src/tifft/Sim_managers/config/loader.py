"""YAML configuration loader for the tifft unified simulation manager.

``load_config(path)`` returns a validated ``SimConfig`` or raises ``pydantic.ValidationError``;
``ConfigLoader`` wraps file/YAML/version failures in ``ConfigError``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from nw_capabilities.strict_yaml import load_yaml
from tifft.Sim_managers.config.schema import SimConfig

SUPPORTED_VERSIONS = {"1.0"}


class ConfigError(Exception):
    """Configuration loading failed (missing file, YAML parse error, unsupported version)."""


class ConfigLoader:
    """Loads and validates simulation configuration from YAML or dicts."""

    @classmethod
    def load(cls, path: str | Path) -> SimConfig:
        """Load a YAML file and return a validated ``SimConfig``.

        Raises:
            FileNotFoundError: missing file.
            ConfigError: YAML parse or top-level structure failure.
            pydantic.ValidationError: schema violation.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        try:
            with open(path, encoding="utf-8") as f:
                raw = load_yaml(f.read())
        except yaml.YAMLError as e:
            raise ConfigError(f"Failed to parse YAML from {path}: {e}") from e

        if raw is None:
            raise ConfigError(f"Empty YAML file: {path}")

        if not isinstance(raw, dict):
            raise ConfigError(f"Expected YAML mapping at top level, got {type(raw).__name__}")

        return cls.from_dict(raw, source=str(path))

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str = "<dict>") -> SimConfig:
        """Validate a dict against ``SimConfig``; ``pydantic.ValidationError`` propagates unwrapped."""
        version = data.get("version", "1.0")
        if str(version) not in SUPPORTED_VERSIONS:
            raise ConfigError(
                f"Unsupported config version '{version}' in {source}. "
                f"Supported: {sorted(SUPPORTED_VERSIONS)}"
            )

        return SimConfig.model_validate(data)


def load_config(path: str | Path) -> SimConfig:
    """Load a YAML configuration file and return a validated ``SimConfig`` (see ``ConfigLoader.load``)."""
    return ConfigLoader.load(path)


__all__ = [
    "SUPPORTED_VERSIONS",
    "ConfigError",
    "ConfigLoader",
    "ValidationError",
    "load_config",
]
