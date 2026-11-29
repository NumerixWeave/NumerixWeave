"""Macro-strain load stepping for the incremental-energy route (``solver.route: variational_energy``).

Each step is one certified minimization at the absolute macro strain of the step's end time;
a refused step reinstalls the accepted state and stops the schedule.
"""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from .base import SolveStrategyBase, StepResult

__all__ = ["VariationalEnergyStrategy"]


class VariationalEnergyStrategy(SolveStrategyBase):
    """Strain-controlled steps driven by a :class:`VariationalEnergyRoute`.

    Args:
        route: Owns the energy state; ``solve_target`` runs and commits one step.
        target_fn: ``target_fn(step) -> absolute macro strain (3, 3)`` at the step's end.
    """

    def __init__(
        self,
        *,
        route: Any,
        n_steps: int,
        target_fn: Callable[[int], np.ndarray],
        dt: float = 1.0,
        output_manager: Any = None,
        grid: Any = None,
    ) -> None:
        super().__init__(output_manager=output_manager, grid=grid)
        self.route = route
        self.n_steps = int(n_steps)
        self.target_fn = target_fn
        self.dt = float(dt)
        self.damage_model = "phase_field"

    @property
    def damage_enabled(self) -> bool:
        return True

    def execute(self) -> Iterator[StepResult]:
        for step_idx in range(self.n_steps):
            target = self.target_fn(step_idx)
            following = self.target_fn(min(step_idx + 1, self.n_steps - 1))
            row = self.route.solve_target(step_idx, following)
            fields = self.route.accepted_fields(target)
            result = StepResult(
                step=step_idx,
                time=(step_idx + 1) * self.dt,
                fields=fields,
                diagnostics={"energy": row},
            )
            self._emit(result)
            yield result
