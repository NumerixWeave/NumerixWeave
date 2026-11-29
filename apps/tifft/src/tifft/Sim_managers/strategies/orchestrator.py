"""Static dispatch of ``(analysis_type, damage_model, loading.control)`` to a strategy class.

Entry point: :meth:`SolveStrategyOrchestrator.build`. Returned strain / deformation-gradient
strategies carry routing context only; :class:`UnifiedSimManager` wires the live callables.
Stub control modes raise :class:`NotImplementedError` from their constructors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from tifft.Sim_managers.strategies.base import SolveStrategyBase
from tifft.Sim_managers.strategies.macro_deformation_gradient import (
    MacroDeformationGradientStrategy,
)
from tifft.Sim_managers.strategies.macro_displacement import MacroDisplacementStrategy
from tifft.Sim_managers.strategies.macro_mixed import MacroMixedStrategy
from tifft.Sim_managers.strategies.macro_strain import MacroStrainStrategy
from tifft.Sim_managers.strategies.macro_stress import MacroStressStrategy

if TYPE_CHECKING:
    from tifft.Sim_managers.config.schema import SimConfig


_STUB_CONTROL_DISPATCH: dict[str, type[SolveStrategyBase]] = {
    "stress": MacroStressStrategy,
    "mixed": MacroMixedStrategy,
    "displacement": MacroDisplacementStrategy,
}


class SolveStrategyOrchestrator:
    """Static dispatch table for solve strategies."""

    @staticmethod
    def build(cfg: SimConfig) -> SolveStrategyBase:
        """Dispatch on ``(analysis_type, damage_model, loading.control)``."""
        control = cfg.loading.control
        analysis_type = cfg.physics.mechanics.analysis_type
        damage_model = cfg.physics.damage.model if cfg.physics.damage is not None else "none"

        if control in _STUB_CONTROL_DISPATCH:
            cls = _STUB_CONTROL_DISPATCH[control]
            return cls()  # always raises

        if control == "strain":
            return MacroStrainStrategy(
                analysis_type=analysis_type,
                damage_model=damage_model,
            )

        if control == "deformation_gradient":
            # Routing-only instance; UnifiedSimManager re-instantiates it with the wired callables.
            return MacroDeformationGradientStrategy(
                analysis_type=analysis_type,
                damage_model=damage_model,
            )

        # Unreachable: the schema Literal guards control.
        raise NotImplementedError(
            f"Unhandled control mode {control!r}; the implemented control modes "
            "are listed in docs/apps/tifft/api/config-reference.md."
        )


__all__ = ["SolveStrategyOrchestrator"]
