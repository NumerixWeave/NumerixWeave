"""Deprecated legacy-manager classes (``Sim_QS_Mech`` ...) that build a ``SimConfig`` and delegate to ``UnifiedSimManager``."""

from __future__ import annotations

import warnings
from typing import Any

from tifem.Sim_managers.config.migration import config_from_legacy
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_MIGRATION_TEMPLATE = (
    "{name} is deprecated and will be removed in a future release. "
    "Migrate to UnifiedSimManager, which takes a YAML path or a SimConfig:\n"
    "  from tifem.Sim_managers.unified_manager import UnifiedSimManager\n"
    "  UnifiedSimManager('config.yaml').run()\n"
    "  UnifiedSimManager(config=config).run()  # config: a SimConfig\n"
)


class _LegacyWrapper(UnifiedSimManager):
    """Deprecation wrapper: maps legacy kwargs via ``config_from_legacy(_legacy_name, ...)``."""

    _legacy_name: str = ""

    def __init__(self, **kwargs: Any) -> None:
        warnings.warn(
            _MIGRATION_TEMPLATE.format(name=self._legacy_name),
            DeprecationWarning,
            stacklevel=2,
        )
        config = config_from_legacy(self._legacy_name, **kwargs)
        super().__init__(config=config)


class Sim_QS_Mech(_LegacyWrapper):
    """Deprecated. Use ``UnifiedSimManager`` instead."""

    _legacy_name = "Sim_QS_Mech"


class Sim_QS_Mech_optimized(_LegacyWrapper):
    """Deprecated. Use ``UnifiedSimManager`` instead."""

    _legacy_name = "Sim_QS_Mech_optimized"


class Sim_EVP_PFF(_LegacyWrapper):
    """Deprecated. Use ``UnifiedSimManager`` instead."""

    _legacy_name = "Sim_EVP_PFF"


class Sim_Dyn_GTN(_LegacyWrapper):
    """Deprecated. Use ``UnifiedSimManager`` instead."""

    _legacy_name = "Sim_Dyn_GTN"


class Sim_ViscoPlastic(_LegacyWrapper):
    """Deprecated. Use ``UnifiedSimManager`` instead."""

    _legacy_name = "Sim_ViscoPlastic"


class SimHeatImplicit(_LegacyWrapper):
    """Deprecated. Use ``UnifiedSimManager`` instead."""

    _legacy_name = "SimHeatImplicit"


class SimHeatExplicit(_LegacyWrapper):
    """Deprecated. Use ``UnifiedSimManager`` instead."""

    _legacy_name = "SimHeatExplicit"


class Sim_Unified(_LegacyWrapper):
    """Deprecated. Use ``UnifiedSimManager`` instead."""

    _legacy_name = "Sim_Unified"


__all__ = [
    "SimHeatExplicit",
    "SimHeatImplicit",
    "Sim_Dyn_GTN",
    "Sim_EVP_PFF",
    "Sim_QS_Mech",
    "Sim_QS_Mech_optimized",
    "Sim_Unified",
    "Sim_ViscoPlastic",
]
