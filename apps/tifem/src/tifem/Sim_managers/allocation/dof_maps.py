"""Compact element index maps for GP fields allocated on a subset of domains (e.g. plastic SF/H)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tifem.Mesh.DomainManager import DomainInfo


@dataclass
class CompactElementMap:
    """Global-to-compact element index map for a physics domain.

    ``global_to_compact`` is a ``(NELM,)`` int32 array, -1 for elements outside the
    domain. For nonempty selections, ``ti_field`` optionally mirrors it for kernel access.
    """

    n_compact: int
    global_to_compact: np.ndarray
    ti_field: Any = field(default=None, repr=False)


def build_compact_element_map(
    domains: list[DomainInfo],
    nelm: int,
    create_ti_field: bool = True,
) -> CompactElementMap:
    """Build a global-to-compact element map over ``domains`` (index ranges in permuted space)."""
    mapping = np.full(nelm, -1, dtype=np.int32)
    compact_idx = 0
    for domain in domains:
        for e in range(domain.start, domain.end):
            mapping[e] = compact_idx
            compact_idx += 1

    ti_fld = None
    if create_ti_field and compact_idx > 0:
        import taichi as ti

        ti_fld = ti.field(ti.i32, shape=nelm)
        ti_fld.from_numpy(mapping)

    return CompactElementMap(
        n_compact=compact_idx,
        global_to_compact=mapping,
        ti_field=ti_fld,
    )
