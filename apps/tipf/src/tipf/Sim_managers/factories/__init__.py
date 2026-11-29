"""Factories that build the manager's collaborators from config ``kind`` keys, so
``UnifiedSimManager`` never imports a concrete strategy.
"""

from tipf.Sim_managers.factories.strategy_factory import StrategyFactory

__all__ = ["StrategyFactory"]
