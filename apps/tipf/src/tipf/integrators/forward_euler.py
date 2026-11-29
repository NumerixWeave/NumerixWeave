"""Forward Euler: ``state + dt * rhs(state)`` and the inline ``state_elem + dt * rate_elem``.

The evaluation order (``dt * rate`` first) is part of the bit-identical trajectory
contract; see lesson L026.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import taichi as ti

from tipf.integrators.base import TimeIntegrator


@ti.data_oriented
class ForwardEulerIntegrator(TimeIntegrator):
    """First-order explicit Euler integrator; calls ``rhs_callback`` once per step."""

    def step(
        self,
        state: Any,
        rhs_callback: Callable[[Any], Any],
        dt: float,
    ) -> Any:
        """Return ``state + dt * rhs_callback(state)``."""
        return state + dt * rhs_callback(state)

    @ti.func
    def apply_inline(self, state_elem, rate_elem, dt):
        """Return ``state_elem + dt * rate_elem``; see lesson L026."""
        return state_elem + dt * rate_elem
