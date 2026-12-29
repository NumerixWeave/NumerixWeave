"""Strategy contract: :class:`SolveStrategyBase` yields one :class:`StepResult` per step.

``_emit`` hands each result to the configured :class:`TifftOutputManager`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tifft.Sim_managers.factories import TifftOutputManager
    from tifft.Sim_managers.factories.grid_factory import GridMetadata


@dataclass(frozen=True)
class StepResult:
    """Per-step solver output: ``fields`` maps names to ndarrays or Taichi fields."""

    step: int
    time: float
    fields: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


class SolveStrategyBase(ABC):
    """Abstract solve strategy; :meth:`execute` yields :class:`StepResult` instances."""

    first_step: int = 0
    """Where the load loop starts: the completed steps of the checkpoint a run continues."""

    def __init__(
        self,
        output_manager: TifftOutputManager | None = None,
        grid: GridMetadata | None = None,
    ) -> None:
        self.output_manager = output_manager
        self.grid = grid
        self.print_solver_diagnostics: bool = False

    @abstractmethod
    def execute(self) -> Iterator[StepResult]:
        """Run the solve and yield one :class:`StepResult` per step."""
        raise NotImplementedError

    def _emit(self, result: StepResult) -> None:
        """Dump ``result`` via the output manager when its cadence says so; no-op without one."""
        mgr = self.output_manager
        if mgr is None:
            return
        if mgr.should_dump(result.step, result.time):
            mgr.dump(
                step=result.step,
                fields=result.fields,
                grid=self.grid,
                time=result.time,
            )
