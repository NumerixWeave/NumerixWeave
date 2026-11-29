from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .models import ConfigFacts


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not parse to a YAML mapping")
    return data


def load_config_facts(path: Path, assume_spall_only: bool = False) -> ConfigFacts:
    return ConfigFacts.from_raw(load_yaml(path), assume_spall_only=assume_spall_only)
