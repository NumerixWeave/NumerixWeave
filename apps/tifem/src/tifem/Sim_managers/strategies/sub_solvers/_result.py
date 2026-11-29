"""``SubSolveResult``, kept separate to avoid an import cycle with the package ``__init__``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SubSolveResult:
    """Result of one sub-solver step.

    Explicit schemes report ``converged=True``, ``iterations=1`` and
    ``residual_norm=0.0``; ``field_change`` feeds the stagger convergence check.
    """

    converged: bool = True
    iterations: int = 0
    residual_norm: float = 0.0
    field_change: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
