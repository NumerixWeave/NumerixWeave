"""Wiring between :class:`UnifiedSimManager` and the SimData production stack.

:class:`SimDataBridge` builds ``MaterialDomainManager -> SimData -> SimManager`` in the
required ``ti.FieldsBuilder`` order and exposes the callables the manager consumes.
"""

from __future__ import annotations

from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge

__all__ = ["SimDataBridge"]
