"""Solve strategies for the unified tifft manager.

Each strategy realises one ``(analysis_type, damage_model, loading.control)`` combination;
:class:`SolveStrategyOrchestrator` dispatches and :class:`SolveStrategyBase` is the contract.
"""

from __future__ import annotations

from tifft.Sim_managers.strategies.base import (
    SolveStrategyBase,
    StepResult,
)
from tifft.Sim_managers.strategies.macro_deformation_gradient import (
    MacroDeformationGradientStrategy,
)
from tifft.Sim_managers.strategies.macro_displacement import MacroDisplacementStrategy
from tifft.Sim_managers.strategies.macro_mixed import MacroMixedStrategy
from tifft.Sim_managers.strategies.macro_strain import MacroStrainStrategy
from tifft.Sim_managers.strategies.macro_stress import MacroStressStrategy
from tifft.Sim_managers.strategies.orchestrator import SolveStrategyOrchestrator

__all__ = [
    "MacroDeformationGradientStrategy",
    "MacroDisplacementStrategy",
    "MacroMixedStrategy",
    "MacroStrainStrategy",
    "MacroStressStrategy",
    "SolveStrategyBase",
    "SolveStrategyOrchestrator",
    "StepResult",
]
