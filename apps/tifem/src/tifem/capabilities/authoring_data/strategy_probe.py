"""Reflect the live ``SolveStrategyOrchestrator`` dispatch semantics.

Entry point: :func:`probe_strategies`. Captures the no-thermal ``_STRATEGY_MAP``
(the sole combo gate), the thermal short-circuit to ``StaggeredMultiPhysicsStrategy``,
and the ``solver_approach == 'explicit'`` refinement of the
``(explicit_dynamic, phase_field)`` key to ``ExplicitForwardEulerPFFStrategy``.
"""

from __future__ import annotations

from dataclasses import dataclass

from tifem.capabilities.authoring_data.evidence import EvidenceLevel

#: The map key that the ``solver_approach`` sub-axis refines.
_EXPLICIT_PFF_KEY: tuple[str, str | None] = ("explicit_dynamic", "phase_field")

#: The ``physics.damage.solver_approach`` value that triggers the refinement.
_EXPLICIT_PFF_SOLVER_APPROACH = "explicit"


@dataclass(frozen=True)
class StrategyCombo:
    """One ``_STRATEGY_MAP`` entry; ``damage_model`` is ``None`` for the no-damage key."""

    analysis_type: str
    damage_model: str | None
    strategy: str  # strategy class __name__
    evidence: EvidenceLevel = EvidenceLevel.strategy_supported


@dataclass(frozen=True)
class StrategyProbe:
    """Reflected dispatch: ``combos`` is the map; the thermal and explicit branches sit around it."""

    combos: tuple[StrategyCombo, ...]
    strategy_classes: tuple[str, ...]  # distinct class names, map-insertion order
    thermal_short_circuit_strategy: str
    explicit_pff_refines_key: tuple[str, str | None]
    explicit_pff_base_strategy: str
    explicit_pff_solver_approach_value: str
    explicit_pff_strategy: str

    @property
    def combo_count(self) -> int:
        """Number of ``_STRATEGY_MAP`` combos (the no-thermal matrix size)."""
        return len(self.combos)


def probe_strategies() -> StrategyProbe:
    """Reflect the live ``SolveStrategyOrchestrator`` dispatch.

    Raises:
        RuntimeError: the ``(explicit_dynamic, phase_field)`` key is gone or no
            longer maps to ``ExplicitDynamicPFFStrategy``.
    """
    # Deferred import: Sim_managers pulls in taichi.
    from tifem.Sim_managers.strategies import (
        ExplicitDynamicPFFStrategy,
        ExplicitForwardEulerPFFStrategy,
        SolveStrategyOrchestrator,
        StaggeredMultiPhysicsStrategy,
    )

    strategy_map = SolveStrategyOrchestrator._STRATEGY_MAP

    combos = tuple(
        StrategyCombo(analysis_type=at, damage_model=dm, strategy=cls.__name__)
        for (at, dm), cls in strategy_map.items()
    )

    distinct: dict[str, None] = {}
    for combo in combos:
        distinct[combo.strategy] = None

    base_cls = strategy_map.get(_EXPLICIT_PFF_KEY)
    if base_cls is not ExplicitDynamicPFFStrategy:
        raise RuntimeError(
            "strategy_probe: the explicit PFF sub-axis assumes "
            f"_STRATEGY_MAP[{_EXPLICIT_PFF_KEY!r}] is ExplicitDynamicPFFStrategy, "
            f"but found {base_cls!r}. The orchestrator dispatch has drifted — "
            "re-verify the solver_approach='explicit' refinement in "
            "Sim_managers/strategies/__init__.py before trusting this probe."
        )

    return StrategyProbe(
        combos=combos,
        strategy_classes=tuple(distinct),
        thermal_short_circuit_strategy=StaggeredMultiPhysicsStrategy.__name__,
        explicit_pff_refines_key=_EXPLICIT_PFF_KEY,
        explicit_pff_base_strategy=base_cls.__name__,
        explicit_pff_solver_approach_value=_EXPLICIT_PFF_SOLVER_APPROACH,
        explicit_pff_strategy=ExplicitForwardEulerPFFStrategy.__name__,
    )


__all__ = ["StrategyCombo", "StrategyProbe", "probe_strategies"]
