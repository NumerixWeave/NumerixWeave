"""Strategy ABC and the :class:`StepResult` each :meth:`Strategy.step` returns."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class StepResult:
    """Per-step summary returned by :meth:`Strategy.step`.

    ``t`` (end of step) and ``dt`` (the model's clamped step) are in model time units:
    ``time_step / t_f`` for ``KKSModel``, ``cfg.time.dt`` units for ``BinaryAllenCahn``.
    The ``linear_*`` entries describe an implicit/IMEX substep's solve, ``None`` when explicit.
    ``c_substeps`` is the number of concentration sub-steps the step took (``None`` when the
    concentration update is not sub-cycled); the ``c_linear_*`` entries describe the linearly
    implicit concentration solve (``None`` otherwise).
    """

    step: int
    t: float
    dt: float
    linear_iters: int | None = None
    linear_residual: float | None = None
    linear_converged: bool | None = None
    c_substeps: int | None = None
    c_linear_iters: int | None = None
    c_linear_residual: float | None = None
    c_linear_converged: bool | None = None


class Strategy(ABC):
    """Time-integration strategy: owns one step's orchestration; the manager owns the loop."""

    @abstractmethod
    def step(self, step_index: int) -> StepResult:
        """Advance one time step; ``step_index`` is zero-based."""


__all__ = ["StepResult", "Strategy"]
