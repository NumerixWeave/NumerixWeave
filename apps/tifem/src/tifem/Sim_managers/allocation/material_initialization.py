"""Owner-specific initial values for original-order bulk state fields."""

from __future__ import annotations

from typing import Any

import numpy as np


def initial_porosity(materials: list[Any], material_indices: Any) -> np.ndarray:
    """Gather each element owner's declared initial GTN porosity, zero otherwise."""
    indices = np.asarray(material_indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValueError("Material ownership must be a one-dimensional integer array")
    if indices.size and (indices.min() < 0 or indices.max() >= len(materials)):
        raise ValueError("Material ownership references an unavailable material card")
    values = np.array(
        [
            float(getattr(getattr(card, "GTN", None), "initial_void_fraction", 0.0))
            for card in materials
        ],
        dtype=np.float64,
    )
    return values[indices]
