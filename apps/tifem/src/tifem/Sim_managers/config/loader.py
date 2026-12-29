"""``ConfigLoader``: load a YAML or dict config, validate it as ``SimConfig``, raise ``ConfigError``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from nw_capabilities.strict_yaml import load_yaml
from tifem.Sim_managers.config.schema import SimConfig

SUPPORTED_VERSIONS = {"1.0"}


class ConfigError(Exception):
    """Raised when configuration loading or validation fails."""


class ConfigLoader:
    """Loads and validates simulation configuration from YAML or dicts."""

    @classmethod
    def load(cls, path: str | Path) -> SimConfig:
        """Load and validate a YAML config; raises ``FileNotFoundError`` or ``ConfigError``."""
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
        """Validate a raw dict against ``SimConfig``; ``source`` labels error messages."""
        version = data.get("version", "1.0")
        if str(version) not in SUPPORTED_VERSIONS:
            raise ConfigError(
                f"Unsupported config version '{version}' in {source}. "
                f"Supported: {sorted(SUPPORTED_VERSIONS)}"
            )

        try:
            return SimConfig.model_validate(data)
        except ValidationError as e:
            error_lines = []
            for err in e.errors():
                loc = " -> ".join(str(part) for part in err["loc"])
                msg = err["msg"]
                error_lines.append(f"  {loc}: {msg}")

            detail = "\n".join(error_lines)
            raise ConfigError(f"Configuration validation failed ({source}):\n{detail}") from e
