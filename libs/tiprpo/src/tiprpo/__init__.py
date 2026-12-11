"""tiprpo — preprocessing and postprocessing for voxel/mesh data.

Public API lives in :mod:`tiprpo.pre` and :mod:`tiprpo.post`.
"""

from __future__ import annotations

# Raises ImportError unless exactly one of taichi / nw-engine is installed;
# it must run before any import of Taichi.
from . import _taichi_backend

# isort: split

import warnings
from typing import Any

from . import post, pre

__all__ = ["post", "pre"]


def __getattr__(name: str) -> Any:
    """Resolve supported legacy conveniences with a migration warning."""
    if name == "order_parameter_voxel":
        warnings.warn(
            "tiprpo.order_parameter_voxel is deprecated; import "
            "tiprpo.pre.order_parameter_voxel instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return pre.order_parameter_voxel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include the deprecated alias in ``dir()``."""
    return sorted([*globals(), "order_parameter_voxel"])
