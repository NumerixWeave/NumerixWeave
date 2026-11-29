"""Simulation managers: ``UnifiedSimManager`` plus deprecated named wrappers that delegate to it."""

from .legacy.wrappers import (
    Sim_Dyn_GTN,
    Sim_EVP_PFF,
    Sim_QS_Mech,
    Sim_QS_Mech_optimized,
    Sim_Unified,
    Sim_ViscoPlastic,
    SimHeatExplicit,
    SimHeatImplicit,
)
from .unified_manager import UnifiedSimManager

__all__ = [
    "SimHeatExplicit",
    "SimHeatImplicit",
    "Sim_Dyn_GTN",
    "Sim_EVP_PFF",
    "Sim_QS_Mech",
    "Sim_QS_Mech_optimized",
    "Sim_Unified",
    "Sim_ViscoPlastic",
    "UnifiedSimManager",
]
