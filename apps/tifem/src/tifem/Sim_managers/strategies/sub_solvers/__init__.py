"""Per-physics sub-solvers composed by the multi-physics strategies.

``MechanicalSubSolver``, ``ThermalSubSolver`` and ``PFFSubSolver`` each advance
one physics per step and return a ``SubSolveResult``; time and step counters
stay in the owning strategy.
"""

from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult
from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver
from tifem.Sim_managers.strategies.sub_solvers.phase_field import PFFSubSolver
from tifem.Sim_managers.strategies.sub_solvers.thermal import ThermalSubSolver

__all__ = [
    "MechanicalSubSolver",
    "PFFSubSolver",
    "SubSolveResult",
    "ThermalSubSolver",
]
