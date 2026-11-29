"""Re-export of the device arithmetic helpers in :mod:`tisolvers.utils.reductions`.

Compensation must survive fast math: see lessons L392, L396.
"""

from ..utils.reductions import (
    LANES,
    fast_math_enabled,
    finite,
    kahan_add,
    lane_count,
    lanes_add,
    lanes_total,
    opaque,
)

__all__ = [
    "LANES",
    "fast_math_enabled",
    "finite",
    "kahan_add",
    "lane_count",
    "lanes_add",
    "lanes_total",
    "opaque",
]
