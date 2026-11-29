"""Irreversibility-mode codes, passed as ``ti.template()`` so each policy compiles its own kernel.

Device bodies that branch on the mode must read these constants, never a literal.
"""

IRREVERSIBILITY_BOUNDS = 0
IRREVERSIBILITY_HISTORY = 1
IRREVERSIBILITY_HYBRID_HISTORY = 2
IRREVERSIBILITY_MODE_CODE = {
    "bounds": IRREVERSIBILITY_BOUNDS,
    "history": IRREVERSIBILITY_HISTORY,
    "hybrid_history": IRREVERSIBILITY_HYBRID_HISTORY,
}

__all__ = [
    "IRREVERSIBILITY_BOUNDS",
    "IRREVERSIBILITY_HISTORY",
    "IRREVERSIBILITY_HYBRID_HISTORY",
    "IRREVERSIBILITY_MODE_CODE",
]
