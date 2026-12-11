"""Frozen copies of the array-of-structs workspace, the global-memory fold and the copying
MINRES iteration, as references for the bitwise layout pins.

The library places every work vector in its own dense SNode, folds the partial bank in
registers, and runs MINRES without the identity preconditioner's copies, rotating its
Lanczos and direction vectors by reference. None of that changes a rounding on CPU, so a
solve must give the same bits as these references:

- :func:`aos_variant` subclasses a solver so that each ``place_fields`` call puts its fields
  under one shared dense node (one record per cell holding every field), and the phase-2
  fold loads and stores ``out``/``comp`` in global memory at every step.
- :class:`LegacyMINRES` adds MINRES's copying iteration on top of that.

No ``from __future__ import annotations``: Taichi reads kernel annotations at runtime.
"""

import taichi as ti

from tisolvers.linear import IdentityPreconditioner, LinearSolverBase, MINRESSolver
from tisolvers.linear.base import PreconditionerBase
from tisolvers.utils.reductions import kahan_add_as, opaque_zero


@ti.func
def legacy_kahan_fold_into(
    out: ti.template(),
    comp: ti.template(),
    bank: ti.template(),
    lane,
    count: ti.template(),
    stride: ti.template(),
    nonnegative,
    guarded: ti.template(),
    dtype: ti.template(),
):
    """Serialized Kahan fold that keeps the running sum in ``out``/``comp`` between steps."""
    out[None] = 0.0
    comp[None] = 0.0
    ti.loop_config(serialize=True)
    for i in range(count):
        zero = opaque_zero(nonnegative)
        total, correction = kahan_add_as(
            out[None], comp[None], bank[lane, i * stride], zero, guarded, dtype
        )
        comp[None] = correction
        out[None] = total


_AOS_CACHE: dict = {}


def aos_variant(cls):
    """``cls`` with the shared-dense workspace and the global-memory fold."""
    if cls in _AOS_CACHE:
        return _AOS_CACHE[cls]

    @ti.data_oriented
    class AoS(cls):
        # The flag is read from the class itself, so the subclass restates it.
        ROUTES_DISTRIBUTED_REDUCTIONS = bool(cls.__dict__.get("ROUTES_DISTRIBUTED_REDUCTIONS"))

        def place_fields(self, *fields):
            self._ensure_open_builder()
            self.builder.dense(self.layout.axes(), self.layout.dims).place(*fields)

        @ti.func
        def _fold_lane_into(self, out: ti.template(), comp: ti.template(), lane, nonnegative):
            legacy_kahan_fold_into(
                out,
                comp,
                self.acc_partials,
                lane,
                ti.static(self._num_partials),
                ti.static(self._partial_stride),
                nonnegative,
                ti.static(self._fold_guarded),
                self._reduce_dtype,
            )

    AoS.__name__ = AoS.__qualname__ = f"AoS{cls.__name__}"
    _AOS_CACHE[cls] = AoS
    return AoS


@ti.data_oriented
class LegacyMINRES(aos_variant(MINRESSolver)):
    """MINRES with explicit preconditioner copies and copied ``v``/``w`` chains."""

    ROUTES_DISTRIBUTED_REDUCTIONS = True

    @ti.kernel
    def _legacy_update_w_chain(
        self,
        w: ti.template(),
        w_old: ti.template(),
        w_oold: ti.template(),
        v: ti.template(),
        oldeps: float,
        delta: float,
        inv_gamma: float,
    ):
        for I in ti.grouped(w):
            old_w_old = w_old[I]
            old_w = w[I]
            new_w_oold = old_w_old
            new_w_old = old_w
            new_w_unscaled = v[I] - oldeps * new_w_oold - delta * new_w_old
            w_oold[I] = new_w_oold
            w_old[I] = new_w_old
            w[I] = inv_gamma * new_w_unscaled

    def solve(
        self,
        b,
        x,
        rtol=1e-8,
        atol=1e-12,
        maxiter=500,
        precond: PreconditionerBase | None = None,
    ):
        self.last_rhs_norm = None
        if self._A_apply is None:
            return -1, 0, float("nan")
        self.finalize()
        self.zero_fields(x)
        precond = precond or IdentityPreconditioner()
        self.set_preconditioner(precond)
        eps = 1e-30

        self.recompute_residual(self.r, b, x)
        r0_true = self.norm2(self.r)
        bnorm = self.norm2(b)
        self.last_rhs_norm = bnorm
        if LinearSolverBase.stopping(r0_true, r0_true, bnorm, rtol, atol):
            return 0, 0, r0_true

        precond.apply(self.z, self.r)
        beta1_sq = self.dot(self.r, self.z)
        if beta1_sq <= eps or beta1_sq != beta1_sq:
            return -2, 0, float("nan")
        beta = beta1_sq**0.5

        self._axpby(self.v, 1.0 / beta, self.z, 0.0, self.z)
        self.zero_fields(self.v_old)
        dbar = 0.0
        epsln = 0.0
        phibar = beta
        cs = -1.0
        sn = 0.0
        self.zero_fields(self.w, self.w_old, self.w_oold)

        it = 0
        while it < maxiter:
            it += 1
            self.apply_A(self.Av, self.v)
            precond.apply(self.z, self.Av)
            alpha = self.dot(self.v, self.Av)
            self._axpby(self.t, 1.0, self.z, -alpha, self.v)
            if it > 1:
                self.axpy(self.t, -beta, self.v_old)
            precond.apply_metric(self.Mz, self.t)
            beta_new_sq = self.dot(self.t, self.Mz)
            if beta_new_sq < 0.0 or beta_new_sq != beta_new_sq:
                self.recompute_residual(self.r, b, x)
                true_r = self.norm2(self.r)
                if LinearSolverBase.stopping(true_r, r0_true, bnorm, rtol, atol):
                    return 0, it, true_r
                return 4, it, true_r
            beta_new = beta_new_sq**0.5
            oldeps = epsln
            delta = cs * dbar + sn * alpha
            gbar = sn * dbar - cs * alpha
            epsln = sn * beta_new
            dbar = -cs * beta_new
            gamma = (gbar * gbar + beta_new * beta_new) ** 0.5
            if gamma != gamma or gamma < 1e-14:
                self.recompute_residual(self.r, b, x)
                true_r = self.norm2(self.r)
                if LinearSolverBase.stopping(true_r, r0_true, bnorm, rtol, atol):
                    return 0, it, true_r
                return 3, it, true_r
            cs = gbar / gamma
            sn = beta_new / gamma
            phi = cs * phibar
            phibar = sn * phibar

            if self._fused:
                self._legacy_update_w_chain(
                    self.w, self.w_old, self.w_oold, self.v, oldeps, delta, 1.0 / gamma
                )
            else:
                self._axpby(self.w_oold, 1.0, self.w_old, 0.0, self.w_old)
                self._axpby(self.w_old, 1.0, self.w, 0.0, self.w)
                self._axpby(self.w, 1.0, self.v, -oldeps, self.w_oold)
                self.axpy(self.w, -delta, self.w_old)
                self._axpby(self.w, 1.0 / gamma, self.w, 0.0, self.w)
            self.axpy(x, phi, self.w)

            rnorm_est = abs(phibar)
            if LinearSolverBase.stopping(rnorm_est, beta, bnorm, rtol, atol) or (it % 25) == 0:
                self.recompute_residual(self.r, b, x)
                true_r = self.norm2(self.r)
                if LinearSolverBase.stopping(true_r, r0_true, bnorm, rtol, atol):
                    return 0, it, true_r
            if beta_new == 0.0:
                self.recompute_residual(self.r, b, x)
                true_r = self.norm2(self.r)
                if LinearSolverBase.stopping(true_r, r0_true, bnorm, rtol, atol):
                    return 0, it, true_r
                return 4, it, true_r

            self._axpby(self.v_old, 1.0, self.v, 0.0, self.v)
            self._axpby(self.v, 1.0 / beta_new, self.t, 0.0, self.t)
            beta = beta_new

        self.recompute_residual(self.r, b, x)
        return 1, maxiter, self.norm2(self.r)
