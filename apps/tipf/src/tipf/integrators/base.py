""":class:`TimeIntegrator` ABC for one step of ``du/dt = rhs(u)``.

``step(state, rhs_callback, dt)`` is the Python-level form; ``apply_inline(state_elem,
rate_elem, dt)`` is the per-element ``@ti.func`` form that kernels reach through
``ti.static(integrator).apply_inline(...)``, so it inlines at compile time.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any


class TimeIntegrator(ABC):
    """Time-integration scheme usable from Python loops and, via ``ti.static``, inside kernels."""

    @abstractmethod
    def step(
        self,
        state: Any,
        rhs_callback: Callable[[Any], Any],
        dt: float,
    ) -> Any:
        """Advance ``state`` by ``dt``, calling ``rhs_callback`` at most once; returns the same type."""

    @abstractmethod
    def apply_inline(
        self,
        state_elem: Any,
        rate_elem: Any,
        dt: Any,
    ) -> Any:
        """Per-element update inside ``@ti.kernel`` bodies; subclasses make it a ``@ti.func``."""
