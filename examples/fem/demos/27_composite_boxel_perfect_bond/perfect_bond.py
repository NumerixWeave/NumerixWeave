"""Perfect-bond composite-boxel stiffness for tifem's ``Elastic.model: field`` card.

:func:`perfect_bond_field` turns a per-element composite-boxel geometry (from
``tiprpo.pre.microstructure.composite_boxel_geometry``) and one stiffness per
phase into the ``(n_elem, n_gp, 6, 6)`` Pattern-1 array that
``tifem.Sim_managers.elastic_field.elastic_field_law(manager).set_C_voigt``
takes. Pure elements get their phase stiffness, pair (cut) elements the
rank-one laminate ``ticonstit.linear_composite_boxel`` (perfect bond: strain
jump only, no interface compliance), and three- or four-phase elements the
Voigt mixture. Every Gauss point of an element gets the element's stiffness.

The element axis is the mesh-file element order, which is tifem's ``ICON``
row order for a single HEX8 block.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ticonstit.CompositeBoxel import linear_composite_boxel_batch, linear_voigt_mixture_batch
from ticonstit.utils.elastic_tensor import VOIGT_INDICES

KIND_PURE, KIND_PAIR, KIND_MULTIPHASE = 0, 1, 2


def tensor4_to_pattern1_batch(C4: np.ndarray) -> np.ndarray:
    """``(n, 3, 3, 3, 3)`` -> ``(n, 6, 6)`` tensorial Voigt (order 11 22 33 12 13 23)."""
    out = np.empty((C4.shape[0], 6, 6), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            out[:, a, b] = C4[:, i, j, k, l]
    return out


def perfect_bond_field(
    geometry,
    phase_C4: Mapping[int, np.ndarray],
    n_gp: int,
) -> np.ndarray:
    """Return the Pattern-1 stiffness ``(n_elem, n_gp, 6, 6)`` of every element.

    ``phase_C4[p]`` is phase ``p``'s ``(3, 3, 3, 3)`` stiffness (Pa). Every phase
    present in the geometry must be given.
    """
    n_elem = int(geometry.n_elem)
    C4_elem = np.zeros((n_elem, 3, 3, 3, 3), dtype=np.float64)
    kind = np.asarray(geometry.kind)
    fractions = np.asarray(geometry.phase_fractions)
    present = {int(p) for p in np.flatnonzero(fractions.sum(axis=0) > 0.0)}
    missing = sorted(present - {int(p) for p in phase_C4})
    if missing:
        raise ValueError(f"no stiffness given for phase(s) {missing}")

    pure = np.flatnonzero(kind == KIND_PURE)
    for p in present:
        sel = pure[np.asarray(geometry.mat_id)[pure] == p]
        C4_elem[sel] = np.asarray(phase_C4[p], dtype=np.float64)

    pair = kind == KIND_PAIR
    for code in np.unique(np.asarray(geometry.pair_code)[pair]):
        sel = np.flatnonzero(pair & (np.asarray(geometry.pair_code) == code))
        plus = int(geometry.pair_plus_phase[code])
        minus = int(geometry.pair_minus_phase[code])
        res = linear_composite_boxel_batch(
            phase_C4[plus],
            phase_C4[minus],
            np.asarray(geometry.c_plus)[sel],
            np.asarray(geometry.normal)[sel],
        )
        C4_elem[sel] = res.C_eff_tensor

    multi = np.flatnonzero(kind == KIND_MULTIPHASE)
    if multi.size:
        zero = np.zeros((3, 3, 3, 3))
        stack = [np.asarray(phase_C4.get(p, zero), dtype=np.float64) for p in range(4)]
        C4_elem[multi] = linear_voigt_mixture_batch(stack, fractions[multi])

    C1 = tensor4_to_pattern1_batch(C4_elem)
    return np.ascontiguousarray(np.broadcast_to(C1[:, None], (n_elem, int(n_gp), 6, 6)))
