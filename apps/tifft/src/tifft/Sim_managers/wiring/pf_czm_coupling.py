"""Chen et al. (2021) simultaneous-failure cap for composite voxels with local CZM + bulk PF.

Entry points: :class:`CapPolicy`, :func:`build_cap_bounds`, :func:`bulk_natural_map`,
:func:`upper_bound_reaction`, :func:`cap_energy_change`. The cap ``k`` becomes a
candidate-dependent upper bound (``u_i = k`` on composite voxels with ``z_i > k``, else 1;
``l = min(d_n, u)``) that the bulk problem is re-solved against; ``z`` is never capped.
"""

# No ``from __future__ import annotations``: used next to Taichi template-argument code.

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "K_CAP_DEFAULT",
    "CapBounds",
    "CapPolicy",
    "bulk_natural_map",
    "cap_energy_change",
    "upper_bound_reaction",
]

# The paper's default threshold (Chen et al. 2021).
K_CAP_DEFAULT = 0.999


@dataclass(frozen=True)
class CapPolicy:
    """Simultaneous-failure threshold ``k_cap`` in (0, 1); a numerical device, not a physical
    parameter.
    """

    k_cap: float = K_CAP_DEFAULT
    enabled: bool = True
    # Only composite (pair) voxels are in scope.
    scope: str = "composite"

    def __post_init__(self):
        if not (0.0 < float(self.k_cap) < 1.0):
            raise ValueError(
                f"k_cap must lie strictly in (0, 1); got {self.k_cap!r}. It is the "
                "paper's simultaneous-failure threshold, not a residual stiffness "
                "kappa and not a convergence tolerance."
            )
        if self.scope != "composite":
            raise ValueError(
                f"the paper's rule applies to composite voxels only; got scope={self.scope!r}"
            )


@dataclass(frozen=True)
class CapBounds:
    """Effective bounds ``(l, u)`` plus the audit record of how they arose."""

    lower: np.ndarray
    upper: np.ndarray
    #: voxels whose upper bound was pulled down to ``k``
    active: np.ndarray
    # Accepted anchor already above ``k``: the cap reduces the used damage (``l = u = k``).
    anchor_conflict: np.ndarray
    anchor: np.ndarray
    k_cap: float
    details: dict = field(default_factory=dict)

    @property
    def n_active(self) -> int:
        return int(self.active.sum())

    @property
    def n_anchor_conflict(self) -> int:
        return int(self.anchor_conflict.sum())

    def signed_anchor_correction(self) -> np.ndarray:
        """``k - d_n`` on conflicted dofs (<= 0), zero elsewhere."""
        out = np.zeros_like(self.anchor)
        out[self.anchor_conflict] = self.k_cap - self.anchor[self.anchor_conflict]
        return out

    def to_record(self) -> dict:
        signed = self.signed_anchor_correction()
        conflicted = np.argwhere(self.anchor_conflict)
        return {
            "k_cap": float(self.k_cap),
            "n_cap_active": self.n_active,
            "n_cap_anchor_conflict": self.n_anchor_conflict,
            "cap_anchor_conflict_dofs": [tuple(int(v) for v in idx) for idx in conflicted],
            "max_abs_signed_anchor_correction": float(np.max(np.abs(signed)))
            if signed.size
            else 0.0,
            "one_minus_k_cap": float(1.0 - self.k_cap),
            "upper_min": float(self.upper.min()),
            "upper_max": float(self.upper.max()),
            "lower_min": float(self.lower.min()),
            "lower_max": float(self.lower.max()),
            **self.details,
        }


def build_cap_bounds(
    d_accepted,
    z,
    composite_mask,
    policy: CapPolicy,
) -> CapBounds:
    """Build ``(l, u)`` from the candidate interface damage ``z`` and accepted anchors ``d_n``.

    Neither input is modified; pure (non-composite) voxels keep ``u = 1``.
    """
    d_accepted = np.asarray(d_accepted, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    composite_mask = np.asarray(composite_mask, dtype=bool)
    if d_accepted.shape != z.shape or d_accepted.shape != composite_mask.shape:
        raise ValueError(
            "build_cap_bounds: d_accepted, z and composite_mask must share one lattice; "
            f"got {d_accepted.shape}, {z.shape}, {composite_mask.shape}"
        )
    k = float(policy.k_cap)
    upper = np.ones_like(d_accepted)
    active = np.zeros(d_accepted.shape, dtype=bool)
    if policy.enabled:
        active = composite_mask & (z > k)
        upper[active] = k
    lower = np.minimum(d_accepted, upper)
    # Accepted anchor above k on a newly capped voxel: l = u = k (paper rule, not irreversibility).
    anchor_conflict = active & (d_accepted > k)
    return CapBounds(
        lower=lower,
        upper=upper,
        active=active,
        anchor_conflict=anchor_conflict,
        anchor=d_accepted.copy(),
        k_cap=k,
        details={
            "scope": policy.scope,
            "enabled": bool(policy.enabled),
            "n_composite": int(composite_mask.sum()),
            "n_z_above_k": int((z > k).sum()),
            "n_z_above_k_on_pure_voxels": int(((z > k) & ~composite_mask).sum()),
            "n_d_accepted_above_k": int((d_accepted > k).sum()),
        },
    )


def bulk_natural_map(d, residual, residual_scale, lower, upper) -> dict:
    """``N_b = d - Pi_[l,u](d - R_b / S_b)`` reductions; ``S_b`` must be a positive BULK scale."""
    d = np.asarray(d, dtype=np.float64)
    r = np.asarray(residual, dtype=np.float64)
    s_b = float(residual_scale)
    if not (s_b > 0.0):
        raise ValueError(f"the bulk residual scale must be positive; got {s_b!r}")
    lower, upper = np.asarray(lower, np.float64), np.asarray(upper, np.float64)
    n = d - np.clip(d - r / s_b, lower, upper)
    # The inputs, not n: an infinite residual is clipped to the bound.
    finite = all(bool(np.all(np.isfinite(a))) for a in (d, r, lower, upper))
    if not finite:
        n = np.full_like(n, np.nan)
    return {
        "max": float(np.max(np.abs(n))) if n.size else 0.0,
        "rms": float(np.sqrt(np.mean(n * n))) if n.size else 0.0,
        "l2": float(np.linalg.norm(n)),
        "scale_S_b": s_b,
        "finite": finite and bool(np.all(np.isfinite(n))),
    }


def upper_bound_reaction(d, residual, upper, tol=1.0e-12) -> dict:
    """KKT multiplier at an active upper bound: a negative raw residual there is reported, not
    zeroed.
    """
    d = np.asarray(d, dtype=np.float64)
    r = np.asarray(residual, dtype=np.float64)
    u = np.asarray(upper, dtype=np.float64)
    at_bound = d >= u - float(tol)
    reaction = np.where(at_bound, -np.minimum(r, 0.0), 0.0)
    return {
        "n_at_upper_bound": int(at_bound.sum()),
        "max_reaction": float(reaction.max()) if reaction.size else 0.0,
        "sum_reaction": float(reaction.sum()),
        "max_negative_raw_residual_at_bound": float(np.min(r[at_bound])) if at_bound.any() else 0.0,
        "note": (
            "at an active upper cap a negative raw residual is the bound reaction of "
            "the modified problem; it is reported, never erased"
        ),
    }


def cap_energy_change(energy_fn, d_before, bounds: CapBounds) -> dict:
    """``E(Pi_[l,u](d)) - E(d)`` at fixed recovered strains and fixed interface state."""
    d_before = np.asarray(d_before, dtype=np.float64)
    d_proj = np.clip(d_before, bounds.lower, bounds.upper)
    e_before = float(energy_fn(d_before))
    e_after = float(energy_fn(d_proj))
    moved = d_proj - d_before
    return {
        "energy_before_cap": e_before,
        "energy_after_cap_projection": e_after,
        "signed_energy_change": e_after - e_before,
        "max_abs_state_change": float(np.max(np.abs(moved))) if moved.size else 0.0,
        "n_dofs_moved": int(np.count_nonzero(moved)),
        "definition": (
            "E(Pi_[l,u](d_before)) - E(d_before) at fixed recovered strains and fixed "
            "interface state"
        ),
    }
