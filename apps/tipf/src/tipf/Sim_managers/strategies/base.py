"""Strategy ABC and the :class:`StepResult` each :meth:`Strategy.step` returns."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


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

    def restart_fields(self) -> dict[str, Any]:
        """Fields besides the model's state that the next step reads; a checkpoint holds them."""
        return {}


def dump_model_fields(
    output_managers: tuple[Any, ...],
    model: Any,
    step_index: int,
    t: float,
    *,
    has_temperature: bool,
) -> None:
    """Dump ``phis``, ``c`` and ``T`` through the viz manager when one is due at this step.

    Fields the manager does not ask for are dropped before anything leaves the device. A
    manager with ``accepts_device_fields`` (the shard writer of an x-slab run) receives the
    Taichi fields; any other one receives host copies.
    """
    viz_manager = output_managers[0] if output_managers else None
    if viz_manager is None or not viz_manager.should_dump(step_index, t):
        return
    fields = {"phis": model.phis}
    if model.n_species > 0:
        fields["c"] = model.c
    if has_temperature:
        fields["T"] = model.T
    requested = getattr(viz_manager, "fields", None)
    if isinstance(requested, (list, tuple, set, frozenset)):
        fields = {name: value for name, value in fields.items() if name in requested}
    if not getattr(viz_manager, "accepts_device_fields", False):
        fields = {name: value.to_numpy() for name, value in fields.items()}
    viz_manager.dump(step=step_index, t=t, fields=fields)


__all__ = ["StepResult", "Strategy", "dump_model_fields"]
