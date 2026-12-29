"""Strategy for ``loading.control == 'deformation_gradient'`` (finite strain, damage-free).

``loading_fn(step) -> barF_target`` (3x3); each step hands ``mech_step`` the increment
``barF_target - barF_prev`` (``barF_prev`` starts at ``I``), matching the Newton seeding
``b = -G:K:(barF - barF_t)``. The orchestrator builds a routing-only instance;
:class:`UnifiedSimManager` supplies ``n_steps``, ``loading_fn`` and ``mech_step``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

from tifft.Sim_managers.strategies.base import SolveStrategyBase, StepResult

if TYPE_CHECKING:
    from tifft.Sim_managers.factories import TifftOutputManager
    from tifft.Sim_managers.factories.grid_factory import GridMetadata

LoadingFn = Callable[[int], np.ndarray]
MechStep = Callable[[int, np.ndarray, float], dict]
FieldProvider = Callable[[int], dict]


class MacroDeformationGradientStrategy(SolveStrategyBase):
    """Strategy for macroscopic deformation-gradient control.

    Args:
        n_steps: Number of load steps; ``None`` leaves wiring to ``UnifiedSimManager``.
        mech_step: ``mech_step(step_idx, dbarF, dt) -> diagnostics`` with the per-step increment.
        field_provider: ``field_provider(step_idx) -> {name: array}`` for ``StepResult.fields``.
    """

    def __init__(
        self,
        *,
        analysis_type: str = "quasi_static",
        damage_model: str = "none",
        n_steps: int | None = None,
        loading_fn: LoadingFn | None = None,
        mech_step: MechStep | None = None,
        field_provider: FieldProvider | None = None,
        dt: float = 1.0,
        output_manager: TifftOutputManager | None = None,
        grid: GridMetadata | None = None,
    ) -> None:
        super().__init__(output_manager=output_manager, grid=grid)
        self.analysis_type = analysis_type
        self.damage_model = damage_model
        self.n_steps = n_steps
        self.loading_fn = loading_fn
        self.mech_step = mech_step
        self.field_provider = field_provider
        self.dt = dt

    def execute(self) -> Iterator[StepResult]:
        """Iterate the ``barF`` schedule and yield one :class:`StepResult` per accepted step.

        Raises:
            RuntimeError: Unwired strategy, or a step reporting non-convergence.
            NotImplementedError: ``damage_model != 'none'`` (no damage coupling at finite strain).
        """
        if self.n_steps is None or self.loading_fn is None or self.mech_step is None:
            raise RuntimeError(
                "MacroDeformationGradientStrategy.execute requires n_steps, "
                "loading_fn, and mech_step to be wired at construction time. "
                "The orchestrator dispatch path constructs the strategy with "
                "routing context only; UnifiedSimManager is responsible for "
                "the live wiring."
            )
        if self.damage_model not in ("none", ""):
            raise NotImplementedError(
                f"MacroDeformationGradientStrategy: damage_model="
                f"{self.damage_model!r} is not supported for the "
                "finite-strain loading path. Wire damage through MacroStrainStrategy for "
                "small-strain PFF coupling."
            )

        barF_prev = np.eye(3, dtype=np.float64)
        if self.first_step > 0:
            barF_prev = np.asarray(self.loading_fn(self.first_step - 1), dtype=np.float64)

        for step_idx in range(self.first_step, self.n_steps):
            barF_target = np.asarray(self.loading_fn(step_idx), dtype=np.float64)
            if barF_target.shape != (3, 3):
                raise ValueError(
                    f"MacroDeformationGradientStrategy: loading_fn returned "
                    f"shape {barF_target.shape!r} at step {step_idx}; "
                    "expected (3, 3)."
                )

            dbarF = barF_target - barF_prev

            mech_diag: Any = self.mech_step(step_idx, dbarF, self.dt)

            if (
                isinstance(mech_diag, dict)
                and "converged" in mech_diag
                and not bool(mech_diag["converged"])
            ):
                # A rejected step is already rolled back; stop before advancing barF_prev.
                # see lesson L133
                raise RuntimeError(
                    "MacroDeformationGradientStrategy: mechanical step "
                    f"{step_idx} did not converge; the rejected target was "
                    "rolled back and the load schedule was stopped. "
                    f"Diagnostics: {mech_diag!r}"
                )

            barF_prev = barF_target.copy()

            fields = self.field_provider(step_idx) if self.field_provider is not None else {}
            diagnostics: dict[str, Any] = {
                "mech": mech_diag if isinstance(mech_diag, dict) else {},
                "barF": barF_target.tolist(),
                "dbarF": dbarF.tolist(),
            }

            result = StepResult(
                step=step_idx,
                time=(step_idx + 1) * self.dt,
                fields=fields,
                diagnostics=diagnostics,
            )
            self._emit(result)
            yield result


__all__ = ["MacroDeformationGradientStrategy"]
