"""Structural ``ReferenceElementProtocol`` shared by the Taichi 3-D and NumPy face elements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ReferenceElementProtocol(Protocol):
    """Structural protocol satisfied by every reference element."""

    nGP: int
    nverts: int

    def ShapeFunction(self, xi: float, eta: float, *args: float) -> np.ndarray:
        """Shape functions at a parametric point (3-D elements take a third ``zeta``)."""
        ...

    def get_dN(self, xi: float, eta: float, *args: float) -> np.ndarray:
        """Shape-function derivatives, shape ``(nverts, d)`` with *d* the parametric dimension."""
        ...
