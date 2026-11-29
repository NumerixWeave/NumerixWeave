"""Interactive single-step driver :class:`StepWalker` for a ``UnifiedSimManager`` (REPL/Jupyter).

``walker.step_once()`` issues the same ``strategy.step(i)`` call as ``run()``;
``step_until(predicate)``, ``snapshot()`` and ``assert_invariants()`` inspect between
steps. No extra ``ti.sync()`` is added here; the strategies own synchronization.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from tipf.debug.field_dumper import DebugSnapshot, dump_state
from tipf.debug.invariants import (
    check_concentration_conservation,
    check_energy_monotonicity,
    check_simplex_invariant,
)

if TYPE_CHECKING:
    from tipf.Sim_managers.unified_manager import UnifiedSimManager


class _WalkerHistory:
    """Per-step ``c`` snapshots and total-energy scalars recorded by :meth:`StepWalker.step_once`."""

    def __init__(self) -> None:
        self.c: list[np.ndarray] = []
        self.energy: list[float] = []


class StepWalker:
    """Interactive single-step driver for a constructed :class:`UnifiedSimManager`.

    ``_step`` is the zero-based index of the next step.
    """

    def __init__(self, manager: UnifiedSimManager) -> None:
        self._manager: UnifiedSimManager = manager
        self._step: int = 0
        self._history: _WalkerHistory = _WalkerHistory()

    def step_once(self) -> None:
        """Advance one step and record ``c`` and the total energy for the invariant checks."""
        self._manager._strategy.step(self._step)
        self._step += 1

        model = self._manager._legacy_model
        if hasattr(model, "c"):
            self._history.c.append(model.c.to_numpy())
        if hasattr(model, "energy_density"):
            self._history.energy.append(float(model.energy_density.to_numpy().sum()))

    def step_until(
        self,
        predicate: Callable[[StepWalker], bool],
        max_steps: int = 10000,
    ) -> None:
        """Step until ``predicate(self)`` holds or ``max_steps`` steps were taken in this call.

        The predicate is checked before each step; reaching ``max_steps`` does not raise.
        """
        steps_taken = 0
        while not predicate(self) and steps_taken < max_steps:
            self.step_once()
            steps_taken += 1

    def snapshot(self) -> DebugSnapshot:
        """Return an in-memory :class:`DebugSnapshot` whose ``step`` is the next step index."""
        snapshot = dump_state(self._manager, path=None, in_memory=True, step=self._step)
        assert snapshot is not None
        return snapshot

    def assert_invariants(self) -> None:
        """Run the simplex check, and the conservation and energy checks once two steps are recorded.

        Raises:
            AssertionError: a check failed; the message is its ``details``.
        """
        model = self._manager._legacy_model

        if hasattr(model, "phis"):
            phis_np = model.phis.to_numpy()
            report = check_simplex_invariant(phis_np)
            if not report.passed:
                raise AssertionError(report.details)

        if len(self._history.c) >= 2:
            dx: float = float(self._manager._grid.dx)
            report = check_concentration_conservation(self._history.c, dx)
            if not report.passed:
                raise AssertionError(report.details)

        if len(self._history.energy) >= 2:
            report = check_energy_monotonicity(self._history.energy)
            if not report.passed:
                raise AssertionError(report.details)


__all__ = ["StepWalker"]
