"""Canonical YAML serialisation of a TiFEM config via :func:`dump_config`.

Keys follow SimConfig declaration order (``sort_keys=False``), not on-disk demo order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:  # pragma: no cover - typing only
    from tifem.Sim_managers.config.schema import SimConfig


def dump_config(config: SimConfig | dict[str, Any]) -> str:
    """Serialise a ``SimConfig`` (via ``model_dump(mode='json')``) or a raw dict to block-style YAML."""
    if hasattr(config, "model_dump"):
        data: Any = config.model_dump(mode="json")
    else:
        data = config

    return yaml.safe_dump(data, default_flow_style=False, sort_keys=False)


__all__ = ["dump_config"]
