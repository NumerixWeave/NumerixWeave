"""Prescribed phase-field (``phase_field`` Dirichlet) values on the dofs of one phase driver.

``PrescribedPhase`` reads the nodal ``phase_field`` constraint (mask and values, kept current
by the time-dependent BC updaters, ``after_ramp: release`` clears the mask) and maps it onto the
driver's phase dofs, through the support's node-to-dof map on a partial-support route.

Irreversibility rule: a prescribed value never heals. The value held in a solve is
``max(phi_bar(t), phi_floor)``, where ``phi_floor`` is the solve's irreversibility bound (the
committed phase ``Phi0`` on the implicit routes, the current phase on the forward-Euler sweep).
A prescribed value below the current damage therefore leaves that damage in place.

Linear phase solves are constrained by elimination. With ``P`` the projector onto the free dofs
and ``t`` the held values on the prescribed dofs (zero elsewhere), ``A x = b`` becomes
``(P A P + I - P) x = P (b - A t) + t``: the free rows keep their equations with the prescribed
values moved to the right-hand side, the prescribed rows read ``x = t``, and the operator stays
symmetric positive definite. The same transform serves the increment form ``K dphi = -R`` (with
``t = held - phi``) and the box solves on ``[phi0, 1]``, whose bound decouples on a prescribed
dof and returns ``max(t, phi0) = t``. A diagonal preconditioner is left as assembled: its
prescribed rows stay positive, so it remains a valid SPD preconditioner.

Kernels live at module scope and this module must not use ``from __future__ import annotations``.
"""

from typing import Any

import numpy as np
import taichi as ti


@ti.kernel
def _gather_targets(
    node_mask: ti.template(),
    node_values: ti.template(),
    node2dof: ti.template(),
    floor: ti.template(),
    mask: ti.template(),
    target: ti.template(),
):
    for d in mask:
        mask[d] = 0
        target[d] = 0.0
    for n in node_mask:
        d = node2dof[n]
        if d >= 0 and node_mask[n] != 0:
            mask[d] = 1
            target[d] = ti.max(node_values[n], floor[d])


@ti.kernel
def _project_into(out: ti.template(), x: ti.template(), mask: ti.template()):
    for d in out:
        out[d] = 0.0 if mask[d] != 0 else x[d]


@ti.kernel
def _finish_apply(y: ti.template(), x: ti.template(), mask: ti.template()):
    for d in y:
        if mask[d] != 0:
            y[d] = x[d]


@ti.kernel
def _shifted_targets(
    out: ti.template(), target: ti.template(), shift: ti.template(), mask: ti.template()
):
    for d in out:
        out[d] = target[d] - shift[d] if mask[d] != 0 else 0.0


@ti.kernel
def _lift_rhs(rhs: ti.template(), a_t: ti.template(), t: ti.template(), mask: ti.template()):
    for d in rhs:
        if mask[d] != 0:
            rhs[d] = t[d]
        else:
            rhs[d] = rhs[d] - a_t[d]


@ti.kernel
def _pin(phi: ti.template(), target: ti.template(), mask: ti.template()):
    for d in phi:
        if mask[d] != 0:
            phi[d] = ti.max(target[d], phi[d])


class PrescribedPhase:
    """``phase_field`` Dirichlet values of one phase driver (see the module docstring)."""

    def __init__(self, constraint: Any, ndof: int, node2dof: np.ndarray | None, dtype: Any):
        node_mask = constraint.mask.to_numpy()
        nnodes = int(node_mask.shape[0])
        if node2dof is None:
            node2dof = np.arange(nnodes, dtype=np.int32)
        node2dof = np.asarray(node2dof, dtype=np.int32)
        outside = np.flatnonzero((node_mask != 0) & (node2dof < 0))
        if outside.size:
            raise ValueError(
                f"phase_field Dirichlet condition on {outside.size} node(s) outside the "
                f"phase-field support (e.g. node {int(outside[0])}): those nodes carry no phase "
                "dof. Restrict the region to nodes of phase-field elements."
            )
        self.constraint = constraint
        self._node2dof = ti.field(ti.i32, shape=(nnodes,))
        self._node2dof.from_numpy(node2dof)
        self.mask = ti.field(ti.i32, shape=(ndof,))
        self.target = ti.field(dtype, shape=(ndof,))
        self._x = ti.field(dtype, shape=(ndof,))
        self._t = ti.field(dtype, shape=(ndof,))
        self._a_t = ti.field(dtype, shape=(ndof,))

    def refresh(self, floor: Any) -> None:
        """Map the current nodal values onto the dofs, held at ``max(value, floor)``."""
        _gather_targets(
            self.constraint.mask,
            self.constraint.xD,
            self._node2dof,
            floor,
            self.mask,
            self.target,
        )

    def constrain_operator(self, apply: Any) -> Any:
        """Return ``(y, x) -> y = (P A P + I - P) x`` for ``apply(y, x): y = A x``."""

        def constrained(y: Any, x: Any) -> None:
            _project_into(self._x, x, self.mask)
            apply(y, self._x)
            _project_into(y, y, self.mask)
            _finish_apply(y, x, self.mask)

        return constrained

    def constrain_rhs(self, apply: Any, rhs: Any, shift: Any = None) -> None:
        """In place ``rhs = P (rhs - A t) + t``, ``t = target - shift`` on the prescribed dofs.

        ``shift`` is the current phase for an increment solve and ``None`` for a solve for the
        phase itself. ``apply`` is the unconstrained operator.
        """
        if shift is None:
            self._x.fill(0.0)
            shift = self._x
        _shifted_targets(self._t, self.target, shift, self.mask)
        apply(self._a_t, self._t)
        _lift_rhs(rhs, self._a_t, self._t, self.mask)

    def pin(self, phi: Any) -> None:
        """Forward-Euler hold: ``phi = max(target, phi)`` on the prescribed dofs."""
        _pin(phi, self.target, self.mask)

    def hold(self, phi: Any) -> None:
        """Implicit-solve hold: ``phi = target`` on the prescribed dofs (the solve's value there)."""
        _finish_apply(phi, self.target, self.mask)


def prescribed_phase_of(operator: Any) -> PrescribedPhase | None:
    """The ``PrescribedPhase`` the component factory attached to a phase operator, or None."""
    prescribed = getattr(operator, "prescribed_phase", None)
    return prescribed if isinstance(prescribed, PrescribedPhase) else None
