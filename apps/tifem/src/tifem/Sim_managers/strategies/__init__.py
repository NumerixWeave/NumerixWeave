"""Solve strategies for the unified simulation manager.

``SolveStrategyOrchestrator.create`` picks a ``SolveStrategyBase`` subclass
from ``(analysis_type, damage.model)``; each strategy owns time stepping and
the per-step solve for its physics combination.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from tifem.Sim_managers.strategies.base import SolveStrategyBase, StepResult
from tifem.Sim_managers.strategies.explicit_dynamic import (
    ExplicitDynamicStrategy,
)
from tifem.Sim_managers.strategies.explicit_dynamic_gtn import (
    ExplicitDynamicGTNStrategy,
)
from tifem.Sim_managers.strategies.explicit_dynamic_pff import (
    ExplicitDynamicPFFStrategy,
)
from tifem.Sim_managers.strategies.explicit_forward_euler_pff import (
    ExplicitForwardEulerPFFStrategy,
)
from tifem.Sim_managers.strategies.implicit_dynamic import (
    ImplicitDynamicStrategy,
)
from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy
from tifem.Sim_managers.strategies.quasi_static_gtn import QuasiStaticGTNStrategy
from tifem.Sim_managers.strategies.quasi_static_monolithic import (
    QuasiStaticMonolithicStrategy,
)
from tifem.Sim_managers.strategies.staggered import (
    StaggeredMultiPhysicsStrategy,
)

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

__all__ = [
    "ExplicitDynamicGTNStrategy",
    "ExplicitDynamicPFFStrategy",
    "ExplicitDynamicStrategy",
    "ExplicitForwardEulerPFFStrategy",
    "ImplicitDynamicStrategy",
    "QuasiStaticGTNStrategy",
    "QuasiStaticMonolithicStrategy",
    "QuasiStaticStrategy",
    "SolveStrategyBase",
    "SolveStrategyOrchestrator",
    "StaggeredMultiPhysicsStrategy",
    "StepResult",
]


class SolveStrategyOrchestrator:
    """Map the physics configuration to a strategy class.

    ``_STRATEGY_MAP`` is the only gate on ``(analysis_type, damage.model)``
    combinations (the schema does not check them); a thermal config always
    gets ``StaggeredMultiPhysicsStrategy``. ``damage.model == "none"`` and
    ``damage.enabled == False`` both map to the ``None`` key. Keep
    ``apps/tifem/docs/supported_physics_matrix.md`` in step with the map (a
    test compares them).
    """

    _STRATEGY_MAP: ClassVar[dict[tuple[str, str | None], type[SolveStrategyBase]]] = {
        ("quasi_static", None): QuasiStaticStrategy,
        ("quasi_static", "phase_field"): QuasiStaticStrategy,
        ("quasi_static", "gtn"): QuasiStaticGTNStrategy,
        ("explicit_dynamic", None): ExplicitDynamicStrategy,
        ("explicit_dynamic", "phase_field"): ExplicitDynamicPFFStrategy,
        ("explicit_dynamic", "gtn"): ExplicitDynamicGTNStrategy,
        ("implicit_dynamic", None): ImplicitDynamicStrategy,
    }

    @classmethod
    def create(
        cls,
        config: SimConfig,
        components: Any,
    ) -> SolveStrategyBase:
        """Instantiate the strategy for ``config``.

        Raises:
            ValueError: the physics combination is not in ``_STRATEGY_MAP``.
        """
        physics = config.physics
        has_thermal = physics.thermal is not None and physics.thermal.enabled
        if has_thermal:
            return StaggeredMultiPhysicsStrategy(config, components)
        return cls.mechanics_strategy_class(config, components)(config, components)

    @classmethod
    def mechanics_strategy_class(
        cls,
        config: SimConfig,
        components: Any,
    ) -> type[SolveStrategyBase]:
        """The strategy class of ``config`` without the thermal PDE.

        A run with the thermal PDE goes through ``StaggeredMultiPhysicsStrategy``, whose explicit
        mechanics is stepped by the class this returns, so both routes take the same step.

        Raises:
            ValueError: the physics combination is not in ``_STRATEGY_MAP``.
        """
        physics = config.physics
        analysis_type = physics.mechanics.analysis_type

        damage_model: str | None = None
        if physics.damage is not None and physics.damage.enabled:
            damage_model = physics.damage.model
            if damage_model == "auto":
                from tifem.fe_operators.adapters import OwnedForwardEulerPhaseOperator
                from tifem.Sim_managers.allocation.phase_field_support import PhaseFieldSupport

                support = getattr(getattr(components, "fields", None), "phase_support", None)
                phase = (getattr(components, "fe_operators", None) or {}).get("phase_field")
                if isinstance(support, PhaseFieldSupport) or (
                    isinstance(phase, OwnedForwardEulerPhaseOperator) and phase.partial_support
                ):
                    damage_model = "phase_field"

        key = (analysis_type, damage_model)
        strategy_cls = cls._STRATEGY_MAP.get(key)

        if strategy_cls is None:
            supported = sorted(f"{at}+{dm or 'no_damage'}" for at, dm in cls._STRATEGY_MAP)
            raise ValueError(
                f"Unsupported physics combination: "
                f"analysis_type={analysis_type!r}, "
                f"damage_model={damage_model!r}. "
                f"Supported: {supported}"
            )

        # ``solver_approach == "explicit"`` selects the forward-Euler PFF
        # strategy as a sub-axis of (explicit_dynamic, phase_field).
        if (
            strategy_cls is ExplicitDynamicPFFStrategy
            and physics.damage is not None
            and getattr(physics.damage, "solver_approach", None) == "explicit"
        ):
            strategy_cls = ExplicitForwardEulerPFFStrategy

        # ``coupling_mode == "monolithic"`` is a sub-axis of (quasi_static, phase_field).
        if (
            strategy_cls is QuasiStaticStrategy
            and getattr(physics, "coupling_mode", None) == "monolithic"
        ):
            strategy_cls = QuasiStaticMonolithicStrategy

        return strategy_cls

    @classmethod
    def supported_combinations(cls) -> list[tuple[str, str | None]]:
        """Return list of supported (analysis_type, damage_model) pairs."""
        return sorted(cls._STRATEGY_MAP.keys(), key=lambda x: (x[0], x[1] or ""))
