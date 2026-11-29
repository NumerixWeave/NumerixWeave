"""tipf simulation manager: config schema, unified manager, strategies, precision
invariant and handoff.
"""

from __future__ import annotations


def __getattr__(name: str):
    """Lazily resolve the Taichi-backed manager and precision exports.

    Config consumers import ``tipf.Sim_managers.config`` through this package, so the
    runtime modules must not load until a public name is requested.
    """
    if name == "UnifiedSimManager":
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        return UnifiedSimManager
    if name in {
        "ALLOWED_DIVERGENT_FIELDS",
        "PrecisionInvariantError",
        "assert_precision_invariant",
    }:
        from tipf.Sim_managers import precision

        return getattr(precision, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALLOWED_DIVERGENT_FIELDS",
    "PrecisionInvariantError",
    "UnifiedSimManager",
    "assert_precision_invariant",
]
