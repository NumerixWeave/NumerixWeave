"""The cohesive dissipation as a path-following constraint (``control.type: dissipation``).

``InterfaceDissipation`` is the trial-constraint provider of ``tisolvers.ArcLengthSolver``
(``set_trial_constraint``): at the current iterate it returns ``(M, dM/du, dM/dlambda)`` with

    M = sum_gp w J m(delta_local; d_committed),

the energy the interface dissipates from the last committed history (``CohesiveInterface.
dissipation_accumulate``). ``M`` and ``dM/dlambda`` are 0-d device fields, so the corrector
reads no extra host value per iteration. The interface depends on the displacement only, so
``dM/dlambda`` is the gradient's part on the driven Dirichlet DOFs, ``grad . u_ref``; the
gradient is then projected onto the free DOFs.

The switching rule between the deck's indirect control and this one lives in
``_path_following.py``; the measures it uses are here: the trapezoidal external work of an
accepted step from the actuator loads, and the energy floor.
"""

from typing import Any

import numpy as np
import taichi as ti


def energy_floor(coh: Any, X: Any, factor: float) -> float:
    """``factor * sum G_Ic dA`` over the quadrature points that can still dissipate.

    ``G_Ic`` is each element's own (``mesh.cohesive_regions`` rows) or the card's, and a
    point whose committed damage is 1 (a pre-cracked face) adds nothing: the floor is the
    energy scale of the part of the interface that can fail, not of the whole of it.
    """
    areas = coh.quadrature_areas(X)
    damage = np.asarray(coh.damage.to_numpy(), dtype=np.float64)
    areas = np.where(damage < 1.0, areas, 0.0)
    if getattr(coh, "regional", False) and coh.law_params is not None:
        column = list(coh.law.POINT_PARAMS).index("G_Ic")
        g_ic = np.asarray(coh.law_params.to_numpy(), dtype=np.float64)[:, column]
        return float(factor) * float(np.sum(g_ic[:, None] * areas))
    return float(factor) * float(coh.law.host_params["G_Ic"]) * float(np.sum(areas))


@ti.data_oriented
class InterfaceDissipation:
    """``(M, grad, dM_dlam)`` of a ``CohesiveInterface`` at the current displacement.

    Args:
        coh: the ``CohesiveInterface`` (its law must provide the incremental dissipation).
        X, U: the reference positions and the displacement (nodal 3-vector fields).
        constraints: the displacement ``DirichletNodesVector`` or ``None``.
        u_ref: the ``LambdaDrive.u_ref`` field (``v1 - v0`` on driven DOFs) or ``None``.
    """

    def __init__(self, coh: Any, X: Any, U: Any, *, constraints: Any = None, u_ref: Any = None):
        coh.require_dissipation()
        self.coh = coh
        self.X = X
        self.U = U
        self.constraints = constraints
        self.u_ref = u_ref
        dtype = U.dtype
        self.grad = ti.Vector.field(3, dtype, shape=U.shape)
        self.M = ti.field(dtype, shape=())
        self.M_lam = ti.field(dtype, shape=())
        self.calls = 0
        self.dt = 0.0

    @ti.kernel
    def _reset(self):
        self.M[None] = 0.0
        self.M_lam[None] = 0.0
        for i in self.grad:
            self.grad[i] = ti.Vector.zero(self.grad.dtype, 3)

    @ti.kernel
    def _fold(self, u_ref: ti.template()):
        ti.loop_config(serialize=True)
        for i in range(self.grad.shape[0]):
            self.M_lam[None] += self.grad[i].dot(u_ref[i])

    def __call__(self) -> tuple[Any, Any, Any]:
        self.calls += 1
        self._reset()
        self.coh.dissipation_accumulate(self.X, self.U, self.grad, self.M, self.dt)
        if self.u_ref is not None:
            self._fold(self.u_ref)
        if self.constraints is not None:
            self.constraints.project_free(self.grad, self.grad)
        return self.M, self.grad, self.M_lam

    def value(self) -> float:
        """``M`` at the current displacement (host read; diagnostics and tests only)."""
        return float(self()[0][None])
