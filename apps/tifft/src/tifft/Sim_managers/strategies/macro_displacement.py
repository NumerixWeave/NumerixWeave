"""Stub for ``loading.control == 'displacement'``; construction raises
:class:`NotImplementedError`.
"""

from __future__ import annotations

from collections.abc import Iterator

from tifft.Sim_managers.strategies.base import SolveStrategyBase, StepResult

_CONFIG_REFERENCE = "docs/apps/tifft/api/config-reference.md"


class MacroDisplacementStrategy(SolveStrategyBase):
    """Displacement-driven strategy — STUB."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "Displacement-driven control ('displacement') is not implemented; "
            f"the implemented control modes are listed in {_CONFIG_REFERENCE}."
        )

    def execute(self) -> Iterator[StepResult]:  # pragma: no cover
        raise NotImplementedError
