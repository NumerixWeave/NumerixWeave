"""Overlap check for the writable blocks of mixed (mechanical, damage) vectors.

Taichi blocks compare member SNode ids, so aliases through distinct field
wrappers are caught (see lesson L362).
"""

import itertools

import numpy as np
from taichi.lang.field import Field


def require_disjoint_energy_storage(vectors):
    """Raise ``ValueError`` if two writable blocks overlap; ``TypeError`` on unknown storage."""
    blocks = []
    for vector in vectors:
        for name in ("mechanical", "damage"):
            block = getattr(vector, name)
            if isinstance(block, np.ndarray):
                blocks.append(("numpy", block))
            elif isinstance(block, Field):
                members = frozenset(member.ptr.snode().id for member in block._get_field_members())
                blocks.append(("taichi", members))
            else:
                raise TypeError("unsupported energy vector writable storage")
    for (kind_a, a), (kind_b, b) in itertools.combinations(blocks, 2):
        if kind_a != kind_b:
            continue
        overlap = np.shares_memory(a, b) if kind_a == "numpy" else bool(a & b)
        if overlap:
            raise ValueError("probe workspace requires disjoint writable storage")
