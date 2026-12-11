"""Tangent load-step predictor for quasi-static Newton (Dirichlet lifting).

Writing the new Dirichlet values onto the boundary nodes alone leaves the first
element layer to absorb the whole increment, so the first Newton iterate can be
grossly distorted (indefinite tangent, CG breakdown, long damped line searches).
The predictor instead takes one linearised step from the converged state ``u_n``:

    K_ff(u_n) du_f = -(R_f(u_n) + K_fd(u_n) du_d)

with the new loads in ``R``, and starts Newton from ``u_n + du_d + du_f``. The
linear solve is :meth:`tisolvers.nonlinear.NewtonKrylov.solve_linearized` on the
same tangent, Jacobian-vector product and preconditioner Newton uses (INV-IMP-4);
this module only wires the fields and the Dirichlet projection. see lesson L20261105-nb94
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import taichi as ti

from tifem.utils.field_ops import axpby_field


@dataclass(frozen=True)
class PredictorResult:
    """Outcome of one predictor call.

    ``reference_norm`` is ``||R||`` at the plain start ``u_n + du_d`` (the Newton
    tolerance reference either way, so the predictor never loosens or tightens the
    convergence test); ``start_norm`` is ``||R||`` at the start Newton gets.
    """

    applied: bool
    reference_norm: float
    start_norm: float
    krylov_iters: int = 0
    krylov_info: int = 0
    reason: str = ""


def _norm(field: Any) -> float:
    return float(np.linalg.norm(field.to_numpy().ravel()))


class TangentLoadPredictor:
    """Lifts the Dirichlet increment into the interior with one tangent solve."""

    def __init__(
        self,
        sim: Any,
        mech_op: Any,
        constraints: Any,
        nonlinear: Any,
        *,
        rtol: float,
        maxiter: int,
        residual_norm: Callable[[Any], float] | None = None,
    ) -> None:
        self.sim = sim
        self.mech_op = mech_op
        self.constraints = constraints
        self.nonlinear = nonlinear
        self.rtol = float(rtol)
        self.maxiter = int(maxiter)
        self._residual_norm = _norm if residual_norm is None else residual_norm
        u = sim.Displacement
        n = u.n if isinstance(u, ti.MatrixField) else None

        def _like():
            if n is None:
                return ti.field(u.dtype, shape=u.shape)
            return ti.Vector.field(n, u.dtype, shape=u.shape)

        self._u_old = _like()
        self._du = _like()
        self._rhs = _like()
        self._corr = _like()

    def predict(
        self,
        *,
        assemble_tangent: Callable[[], None],
        eval_residual: Callable[[], None],
        projected_jvp: Callable[[Any, Any], None],
    ) -> PredictorResult:
        """Move ``sim.Displacement`` to the predicted start; the BC values must be updated.

        ``eval_residual`` writes the Dirichlet-projected residual into ``sim.Force``.
        Falls back to the plain start (BC values written, interior unchanged) when
        there is no Dirichlet increment, the solve breaks down or the prediction does
        not lower ``||R||``.
        """
        sim, constraints = self.sim, self.constraints
        u, force = sim.Displacement, sim.Force

        # du_d: the Dirichlet increment, zero on the free DOFs
        self._u_old.copy_from(u)
        self._du.copy_from(u)
        constraints.apply_state(self._du, None)
        axpby_field(self._du, 1.0, self._du, -1.0, self._u_old)
        du_norm = _norm(self._du)

        # plain start: the reference norm
        constraints.apply_state(u, None)
        eval_residual()
        r_plain = self._residual_norm(force)
        if du_norm == 0.0 or not math.isfinite(r_plain):
            return PredictorResult(False, r_plain, r_plain, reason="no Dirichlet increment")

        # linearise at u_n: rhs = -P (R(u_n) + K du_d)
        u.copy_from(self._u_old)
        # Residual first: the TL plastic tangents read the stress of the last residual.
        # see lesson L20261129-7mrx
        eval_residual()
        assemble_tangent()
        self.mech_op.apply_A(self._du, sim, self._rhs)
        constraints.project_free(self._rhs, self._rhs)
        axpby_field(self._rhs, -1.0, self._rhs, -1.0, force)
        rhs_norm = self._residual_norm(self._rhs)

        info = 0
        iters = 0
        if rhs_norm > 0.0:
            self.nonlinear.set_residual(eval_residual)
            self.nonlinear.set_jacobian_vector_product(projected_jvp)
            if hasattr(self.nonlinear, "set_tangent_assembler"):
                self.nonlinear.set_tangent_assembler(assemble_tangent)
            out = self.nonlinear.solve_linearized(
                u,
                force,
                self._rhs,
                self._corr,
                atol=self.rtol * rhs_norm,
                maxiter=self.maxiter,
                assemble_tangent=False,
            )
            info, iters = out["krylov_info"], out["krylov_iters"]
            constraints.project_free(self._corr, self._corr)
        else:
            self._corr.fill(0.0)

        # predicted start u_n + du_d + du_f, kept only if it lowers ||R||
        axpby_field(u, 1.0, self._u_old, 1.0, self._du)
        if info != 2:
            axpby_field(u, 1.0, u, 1.0, self._corr)
            eval_residual()
            r_pred = self._residual_norm(force)
            if math.isfinite(r_pred) and r_pred < r_plain:
                return PredictorResult(True, r_plain, r_pred, iters, info)
            reason = f"prediction did not lower ||R|| ({r_pred:.3e} >= {r_plain:.3e})"
            axpby_field(u, 1.0, self._u_old, 1.0, self._du)
        else:
            reason = "Krylov breakdown in the predictor solve"
        eval_residual()
        return PredictorResult(False, r_plain, r_plain, iters, info, reason)
