"""``M = W P W``: a preconditioner ``P`` conjugated by a voxel-wise positive weight.

Entry point: :class:`SymmetricallyScaledPreconditioner`, ``z = W P (W r)``
with ``W = diag(w)``; ``M`` is symmetric when ``P`` is (assumed, not checked).
The caller must floor ``w`` (an unfloored ``sqrt(s_ref/s)`` on damaged voxels
makes ``kappa(M A)`` worse than no scaling) and refresh it in place.
"""

# No ``from __future__ import annotations``: kernels take ``ti.template()``.

from typing import Any

import taichi as ti

from .base import PreconditionerBase


@ti.kernel
def _scale_into(dst: ti.template(), src: ti.template(), w: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = w[I] * src[I]


@ti.kernel
def _scale_in_place(dst: ti.template(), w: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = w[I] * dst[I]


class SymmetricallyScaledPreconditioner(PreconditionerBase):
    """``z = W P W r`` on a lattice field, ``W`` the voxel-wise weight.

    Args:
        base: read on every application, so swapping it needs no rebuild.
        weight: positive scalar field with the operand's lattice shape.
        make_field: allocates one scratch field of the operand's layout.
    """

    def __init__(self, base, weight, *, make_field):
        if base is None:
            raise ValueError(
                "SymmetricallyScaledPreconditioner needs a base preconditioner to "
                "conjugate; scaling the identity is a diagonal preconditioner, not this"
            )
        self._scratch = make_field()
        want = tuple(getattr(self._scratch, "shape", ()))
        got = tuple(getattr(weight, "shape", ()))
        if got != want:
            raise ValueError(
                f"the scaling weight must be a scalar field on the operand's lattice "
                f"{want}; got {got}"
            )
        self.base = base
        self.weight = weight
        self.apply_calls = 0

    def apply(self, z, r) -> None:
        _scale_into(self._scratch, r, self.weight)
        self.base.apply(z, self._scratch)
        _scale_in_place(z, self.weight)
        self.apply_calls += 1

    def assemble(self) -> None:
        """Forward to ``base.assemble()``; this wrapper owns no state."""
        self.base.assemble()

    def work(self) -> dict[str, int]:
        return {"scaled_precond_applications": int(self.apply_calls)}

    def describe(self) -> dict[str, Any]:
        return {
            "object": type(self).__name__,
            "base": type(self.base).__name__,
            "scaling": "symmetric voxel-wise weight, z = W base(W r)",
        }
