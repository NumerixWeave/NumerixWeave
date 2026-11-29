"""Attachment policy (reject / warn / off) for ``ticonstit`` cohesive snap-back fences."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np

SnapbackFencePolicy = Literal["reject", "warn", "off"]


def validate_snapback_fence_policy(value: str) -> SnapbackFencePolicy:
    """Return a normalized attachment policy, failing closed on typos."""
    policy = str(value)
    if policy not in ("reject", "warn", "off"):
        raise ValueError(
            f"snapback_fence must be one of {{'reject', 'warn', 'off'}}; got {value!r}."
        )
    return policy  # type: ignore[return-value]


def enforce_snapback_fence(
    *,
    policy: str,
    family: str,
    material_id: int,
    fence: Any,
    mode_ii: bool = True,
    stacklevel: int = 2,
) -> int:
    """Apply the policy and return the number of violating boxels.

    ``beta`` cancels from the series slope; see lesson L309.
    """
    resolved = validate_snapback_fence_policy(policy)
    if resolved == "off":
        return 0
    margin_i = np.atleast_1d(np.asarray(fence.margin_mode_i, dtype=np.float64))
    margin_ii = np.atleast_1d(np.asarray(fence.margin_mode_ii, dtype=np.float64))
    if margin_i.shape != margin_ii.shape:
        margin_i, margin_ii = np.broadcast_arrays(margin_i, margin_ii)
    failing = margin_i < 1.0
    if mode_ii:
        failing |= margin_ii < 1.0
    count = int(np.count_nonzero(failing))
    if count == 0:
        return 0

    strength_i = np.broadcast_to(
        np.asarray(fence.strength_max_mode_i, dtype=np.float64), margin_i.shape
    )
    toughness_i = np.broadcast_to(
        np.asarray(fence.toughness_min_mode_i, dtype=np.float64), margin_i.shape
    )
    detail = (
        f"mode I min margin {float(np.min(margin_i)):.3f}; admissible "
        f"sigma_n <= {float(np.min(strength_i[failing])):.6g} MPa or "
        f"G_Ic >= {float(np.max(toughness_i[failing])):.6g} N/mm"
    )
    if mode_ii:
        strength_ii = np.broadcast_to(
            np.asarray(fence.strength_max_mode_ii, dtype=np.float64), margin_ii.shape
        )
        toughness_ii = np.broadcast_to(
            np.asarray(fence.toughness_min_mode_ii, dtype=np.float64), margin_ii.shape
        )
        detail += (
            f"; mode II min margin {float(np.min(margin_ii)):.3f}; admissible "
            f"sigma_s <= {float(np.min(strength_ii[failing])):.6g} MPa or "
            f"G_IIc >= {float(np.max(toughness_ii[failing])):.6g} N/mm"
        )
    message = (
        f"{family}: {count} of {margin_i.size} boxels for material id={material_id} "
        "violate the laminate-series snap-back fence; "
        f"{detail}. Changing beta does not change these limits. "
        "Set damage.snapback_fence='warn' only to attach this known-nonadmissible card."
    )
    if resolved == "warn":
        warnings.warn(message, RuntimeWarning, stacklevel=stacklevel)
        return count
    raise ValueError(message)


__all__ = [
    "SnapbackFencePolicy",
    "enforce_snapback_fence",
    "validate_snapback_fence_policy",
]
