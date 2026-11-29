"""Time-integration strategies selected by ``solver.kind``: :class:`ExplicitFDStrategy`,
:class:`ImexFDStrategy` and :class:`ImplicitFDStrategy` behind the :class:`Strategy` ABC.

Strategies own per-step orchestration; the model keeps its ``@ti.kernel`` stages and
exposes them through an :class:`~tipf.Models.contracts.ExplicitFDStepPlan`.
``UnifiedSimManager`` builds them through ``StrategyFactory``.
"""

from tipf.Sim_managers.strategies.base import StepResult, Strategy
from tipf.Sim_managers.strategies.explicit_fd import ExplicitFDStrategy
from tipf.Sim_managers.strategies.imex_fd import ImexFDStrategy
from tipf.Sim_managers.strategies.implicit_fd import ImplicitFDStrategy

__all__ = [
    "ExplicitFDStrategy",
    "ImexFDStrategy",
    "ImplicitFDStrategy",
    "StepResult",
    "Strategy",
]
