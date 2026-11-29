"""Macro-strain load stepping for the composite bulk phase-field route.

Each load step is one bridge transaction: the route solves mechanics and the bulk damage to a
joint certificate, then the step commits; any failure rolls the transaction back, reinstalls
the accepted damage and stops the schedule.
"""

from collections.abc import Callable, Iterator
from typing import Any

from .base import SolveStrategyBase, StepResult

__all__ = ["CompositeBulkPFStrategy"]


class CompositeBulkPFStrategy(SolveStrategyBase):
    """Strain-controlled steps driven by a :class:`CompositeBulkPFRoute`.

    Args:
        route: Owns the bulk damage and runs one step through ``solve_step``.
        loading_fn: ``loading_fn(step) -> applied strain increment`` as for ``mech_step``.
        mech_step / mech_reequilibrate: The bridge's mechanical calls.
        begin_load_step_fn / rollback_load_step_fn / commit_load_step_fn: The bridge
            transaction around each step.
        field_provider: ``(step) -> fields`` for output.
    """

    def __init__(
        self,
        *,
        route: Any,
        n_steps: int,
        loading_fn: Callable[[int], Any],
        mech_step: Callable[..., dict],
        mech_reequilibrate: Callable[..., dict],
        begin_load_step_fn: Callable[[], None],
        rollback_load_step_fn: Callable[[], None],
        commit_load_step_fn: Callable[[], None],
        field_provider: Callable[[int], dict] | None = None,
        dt: float = 1.0,
        output_manager: Any = None,
        grid: Any = None,
    ) -> None:
        super().__init__(output_manager=output_manager, grid=grid)
        self.route = route
        self.n_steps = int(n_steps)
        self.loading_fn = loading_fn
        self.mech_step = mech_step
        self.mech_reequilibrate = mech_reequilibrate
        self.begin_load_step_fn = begin_load_step_fn
        self.rollback_load_step_fn = rollback_load_step_fn
        self.commit_load_step_fn = commit_load_step_fn
        self.field_provider = field_provider
        self.dt = float(dt)
        self.damage_model = "phase_field"

    @property
    def damage_enabled(self) -> bool:
        return True

    def execute(self) -> Iterator[StepResult]:
        for step_idx in range(self.n_steps):
            applied = self.loading_fn(step_idx)
            self.begin_load_step_fn()
            try:
                mech, payload = self.route.solve_step(
                    step_idx, applied, self.dt, self.mech_step, self.mech_reequilibrate
                )
            except BaseException:
                self.rollback_load_step_fn()
                self.route.restore_accepted()
                raise
            self.commit_load_step_fn()
            self.route.accept()
            fields = self.field_provider(step_idx) if self.field_provider is not None else {}
            result = StepResult(
                step=step_idx,
                time=(step_idx + 1) * self.dt,
                fields=fields,
                diagnostics={"mech": mech, "pff": payload},
            )
            self._emit(result)
            yield result
