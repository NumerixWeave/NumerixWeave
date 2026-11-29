import taichi as ti

from ..utils.snode_trees import finalize_tree
from .base import (
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    PreconditionerBase,
)


@ti.data_oriented
class MINRESSolver(LinearSolverBase):
    """MINRES for symmetric, possibly indefinite operators.

    Preconditioned form runs Lanczos on ``M^-1 A`` in the ``M`` inner product,
    so ``M`` must be SPD and provide ``apply`` and ``apply_metric``.
    """

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        name="MINRES",
    ):
        # ``_fused = False`` runs the unfused four-launch w-update (regression-test reference).
        self._fused = True
        super().__init__(layout=layout, dtype=dtype, reduction_mode=reduction_mode, name=name)

    def allocate_workspace(self):
        self.r = self.build_field("r")  # residual b - A x
        self.t = self.build_field("t")

        self.v = self.build_field("v")
        self.v_old = self.build_field("v_old")

        self.w = self.build_field("w")
        self.w_old = self.build_field("w_old")  # w2 (previous)
        self.w_oold = self.build_field("w_oold")  # w1 (two-back)

        self.Av = self.build_field("Av")

        self.Mz = self.build_field("Mz")
        self.z = self.build_field("z")

        self.y = self.build_field("y")

        self.place_fields(
            self.r,
            self.t,
            self.v,
            self.v_old,
            self.w,
            self.w_old,
            self.w_oold,
            self.Av,
            self.y,
            self.z,
            self.Mz,
        )
        self.fields = finalize_tree(self.builder)

        self.cs = 1.0
        self.sn = 0.0
        self.phi = 0.0
        self.beta = 0.0
        self.beta_old = 0.0
        self.alpha = 0.0
        self.delta = 0.0
        self.epsilon = 0.0
        self.gamma_bar = 0.0
        self.gamma = 0.0
        self.eta = 0.0

    @ti.kernel
    def _axpby(
        self,
        y: ti.template(),
        a: float,
        x: ti.template(),
        b: float,
        z: ti.template(),
    ):
        # Scalars are ``float`` (default_fp), not ``ti.template()``: a template scalar
        # compiles one kernel variant per distinct value.
        for I in ti.grouped(y):
            y[I] = a * x[I] + b * z[I]

    @ti.kernel
    def _axpby_and_dot_atomic(
        self,
        p: ti.template(),
        v: ti.template(),
        a: float,
        b: float,
        w: ti.template(),
        out: ti.template(),
    ):
        # ``p <- a p + b v`` with ``out[None] = (p . w)`` in one pass. Has no call site:
        # MINRES's next dot needs a fresh ``apply_A`` first, so it cannot be co-issued.
        out[None] = 0.0
        for I in ti.grouped(p):
            p[I] = a * p[I] + b * v[I]
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = p[I] * w[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    s += p[I][k] * w[I][k]
            else:
                for r_ in ti.static(range(self._mdim)):
                    for q_ in ti.static(range(self._mdim)):
                        s += p[I][r_, q_] * w[I][r_, q_]
            ti.atomic_add(out[None], s)

    @ti.kernel
    def _axpby_and_dot_partials(
        self,
        p: ti.template(),
        v: ti.template(),
        a: float,
        b: float,
        w: ti.template(),
    ):
        # Two-phase form of the kernel above (lane 0).
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(p):
            p[I] = a * p[I] + b * v[I]
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = p[I] * w[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    s += p[I][k] * w[I][k]
            else:
                for r_ in ti.static(range(self._mdim)):
                    for q_ in ti.static(range(self._mdim)):
                        s += p[I][r_, q_] * w[I][r_, q_]
            ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], s)

    def _axpby_and_dot(self, p, v, a: float, b: float, w, out):
        """``p <- a*p + b*v`` with ``out[None] = (p · w)`` (post-update ``p``)."""
        if self.reduction_mode == "pairwise":
            self._axpby_and_dot_atomic(p, v, a, b, w, out)
        else:
            self._axpby_and_dot_partials(p, v, a, b, w)
            self._reduce_lane(out, self.dot_comp, 0)

    @ti.kernel
    def _update_w_chain(
        self,
        w: ti.template(),
        w_old: ti.template(),
        w_oold: ti.template(),
        v: ti.template(),
        oldeps: float,
        delta: float,
        inv_gamma: float,
    ):
        # One-pass ``w_oold = w_old; w_old = w; w = (v - oldeps w_oold - delta w_old) / gamma``;
        # each cell reads its old values into locals before writing.
        for I in ti.grouped(w):
            old_w_old = w_old[I]
            old_w = w[I]
            new_w_oold = old_w_old
            new_w_old = old_w
            new_w_unscaled = v[I] - oldeps * new_w_oold - delta * new_w_old
            w_oold[I] = new_w_oold
            w_old[I] = new_w_old
            w[I] = inv_gamma * new_w_unscaled

    @staticmethod
    def givens(a: float, b: float):
        if a != a or b != b:
            return 0.0, 1.0, b

        if b == 0.0:
            return 1.0, 0.0, a
        if a == 0.0:
            return 0.0, 1.0, b

        if abs(b) > abs(a):
            tau = -a / b
            sn = 1.0 / (tau * tau + 1.0) ** 0.5
            cs = sn * tau
            rho = b / sn  # sqrt(a^2 + b^2) with the sign of b
        else:
            tau = -b / a
            cs = 1.0 / (tau * tau + 1.0) ** 0.5
            sn = cs * tau
            rho = a / cs  # sqrt(a^2 + b^2) with the sign of a
        return cs, sn, rho

    def solve(
        self,
        b,
        x,
        rtol=1e-8,
        atol=1e-12,
        maxiter=500,
        precond: PreconditionerBase | None = None,
    ):
        if self._A_apply is None:
            return -1, 0, float("nan")
        self.finalize()
        self.zero_fields(x)

        precond = precond or IdentityPreconditioner()
        self.set_preconditioner(precond)

        has_apply = hasattr(precond, "apply")
        assert has_apply, "MINRES requires M^{-1} apply for real preconditioning"

        eps = 1e-30

        self.recompute_residual(self.r, b, x)
        r0_true = self.norm2(self.r)
        bnorm = self.norm2(b)

        if LinearSolverBase.stopping(r0_true, r0_true, bnorm, rtol, atol):
            return 0, 0, r0_true

        precond.apply(self.z, self.r)
        beta1_sq = self.dot(self.r, self.z)
        if beta1_sq <= eps or beta1_sq != beta1_sq:
            return -2, 0, float("nan")
        beta = beta1_sq**0.5

        self._axpby(self.v, 1.0 / beta, self.z, 0.0, self.z)
        self.zero_fields(self.v_old)

        # Scalar names follow Stanford minres.m.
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

            # alpha = <v, z>_M = v^T Av
            alpha = self.dot(self.v, self.Av)
            self._axpby(self.t, 1.0, self.z, -alpha, self.v)
            if it > 1:
                self.axpy(self.t, -beta, self.v_old)

            precond.apply_metric(self.Mz, self.t)
            beta_new_sq = self.dot(self.t, self.Mz)

            # beta_new == 0 is the lucky breakdown (invariant Krylov subspace): this
            # iteration's x update is still due, so only a negative or NaN value stops here.
            # see lesson L506
            if beta_new_sq < 0.0 or beta_new_sq != beta_new_sq:
                self.recompute_residual(self.r, b, x)
                true_r = self.norm2(self.r)
                if LinearSolverBase.stopping(true_r, r0_true, bnorm, rtol, atol):
                    return 0, it, true_r
                return 4, it, true_r  # 4 = beta_new_sq <= 0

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
                return 3, it, true_r  # 3 = breakdown / near-breakdown

            cs = gbar / gamma
            sn = beta_new / gamma

            phi = cs * phibar
            phibar = sn * phibar

            if self._fused:
                self._update_w_chain(
                    self.w,
                    self.w_old,
                    self.w_oold,
                    self.v,
                    oldeps,
                    delta,
                    1.0 / gamma,
                )
            else:
                self._axpby(self.w_oold, 1.0, self.w_old, 0.0, self.w_old)
                self._axpby(self.w_old, 1.0, self.w, 0.0, self.w)

                self._axpby(self.w, 1.0, self.v, -oldeps, self.w_oold)
                self.axpy(self.w, -delta, self.w_old)
                self._axpby(self.w, 1.0 / gamma, self.w, 0.0, self.w)

            self.axpy(x, phi, self.w)

            # Confirm with the true residual, and every 25 iterations regardless.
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
                return 4, it, true_r  # 4 = beta_new_sq <= 0

            self._axpby(self.v_old, 1.0, self.v, 0.0, self.v)
            self._axpby(self.v, 1.0 / beta_new, self.t, 0.0, self.t)
            beta = beta_new

        self.recompute_residual(self.r, b, x)
        true_r = self.norm2(self.r)
        return 1, maxiter, true_r
