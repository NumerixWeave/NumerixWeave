import taichi as ti

from ..utils.backend import as_local, coefficient_kernel
from ..utils.collective import CollectiveSpace, ReductionProvider, refuse_distributed_solver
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

    Distributed use: with a ``reductions`` provider spanning R > 1 ranks, each rank passes
    the fields it owns (no ghost entries) and an operator that computes its owned rows of
    ``A x``, exchanging whatever neighbour data it needs itself. Every global reduction is a
    :meth:`dot` / :meth:`norm2` call, so every rank sees the same scalars, takes the same
    branches and returns the same ``(info, iterations, residual)``. Only the identity
    preconditioner is accepted then.

    With a ``space`` (a ``CollectiveSpace``) instead, the fields may hold ghost, replicated
    and padding entries: every :meth:`dot` / :meth:`norm2` counts the owned entries only,
    and the operator is the caller's to qualify: it must refresh the halo entries of its
    input it reads and complete ``A x`` on owned entries, on every call. The same
    restriction holds on more than one rank: no preconditioner other than exactly
    :class:`IdentityPreconditioner` (preconditioned MINRES also needs a metric action
    ``M x``; block Jacobi has none, and no metric action is qualified across ranks). Each
    solve with a space starts with one agreement collective on its controls and admission
    (``agree_solve``).

    After each :meth:`solve`, :attr:`last_rhs_norm` holds the ``||b||`` that solve reduced
    for its stopping rule (global across ranks, the same bits on every rank), so a caller
    that reports a relative residual needs no reduction of its own. It is ``None`` before
    the first solve and after a solve that returned before reducing ``b`` (no operator set,
    or a refused preconditioner).

    Work vectors. With the identity preconditioner (exactly :class:`IdentityPreconditioner`,
    not a subclass) the solve reads ``r``, ``Av`` and ``t`` where it would read their copies
    ``z`` and ``Mz``, and never writes those two. The Lanczos pair ``v``/``v_old`` and the
    direction chain ``w``/``w_old``/``w_oold`` rotate among their buffers instead of being
    copied, so after a solve those attribute names do not say which buffer holds which
    vector. Template kernels compile once per distinct field argument: the operator and the
    ``v`` kernels compile for both ``v`` buffers, the fused direction update for at most six
    argument orders per ``x`` field. The extra compiles happen during the first six
    iterations of the first solve, as the rotations cycle through those orders.
    """

    ROUTES_DISTRIBUTED_REDUCTIONS = True
    ROUTES_COLLECTIVE_SPACE = True

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        name="MINRES",
        *,
        reductions: ReductionProvider | None = None,
        space: CollectiveSpace | None = None,
    ):
        # ``_fused = False`` runs the unfused w-update and a separate x update (test reference).
        self._fused = True
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
            space=space,
        )
        #: ``||b||`` of the most recent :meth:`solve` (read-only; ``None`` until reduced).
        self.last_rhs_norm: float | None = None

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

    @coefficient_kernel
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

    @coefficient_kernel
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
            s = as_local(0.0, self.dtype)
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

    @coefficient_kernel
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
            s = as_local(0.0, self.dtype)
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

    @coefficient_kernel
    def _update_w_and_x(
        self,
        w_new: ti.template(),
        w_prev: ti.template(),
        w_prev2: ti.template(),
        v: ti.template(),
        x: ti.template(),
        oldeps: float,
        delta: float,
        inv_gamma: float,
        phi: float,
    ):
        # ``w_new = (v - oldeps w_prev2 - delta w_prev) / gamma`` and ``x += phi w_new`` in one
        # pass. ``w_new`` is the buffer of the retiring two-back direction; the caller then
        # rotates its references. The value is rounded to the field dtype before the store and
        # before the ``x`` update, so ``x`` sees what a stored ``w`` would hold (it matters when
        # the fields are narrower than ``default_fp``). The rounding is that of a w update
        # followed by ``axpy(x, phi, w)`` (pinned bit for bit on CPU, fast math on and off).
        # see lesson L20261128-3wqk
        for I in ti.grouped(w_new):
            w_value = ti.cast(
                inv_gamma * (v[I] - oldeps * w_prev2[I] - delta * w_prev[I]), w_new.dtype
            )
            w_new[I] = w_value
            x[I] += phi * w_value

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

    def _refuse_metric(self, precond) -> None:
        """On more than one rank, refuse every preconditioner but exactly the identity."""
        if (
            self._distributed
            and precond is not None
            and type(precond) is not IdentityPreconditioner
        ):
            refuse_distributed_solver(
                f"{type(self).__name__} with {type(precond).__name__}",
                self.reductions.world_size(),
                "only the identity preconditioner is supported on more than one rank",
            )

    def solve(
        self,
        b,
        x,
        rtol=1e-8,
        atol=1e-12,
        maxiter=500,
        precond: PreconditionerBase | None = None,
    ):
        """Solve ``A x = b`` from ``x = 0``; returns ``(info, iterations, true_residual)``.

        ``info``: 0 converged, 1 ``maxiter`` reached, -1 no operator set, -2 non-positive
        or NaN initial ``r^T M^-1 r``, 3 breakdown (``gamma`` NaN or below 1e-14), 4
        negative, NaN or zero ``beta``. The residual is the absolute ``||b - A x||``; the
        ``||b||`` of the stopping rule is left in :attr:`last_rhs_norm`.

        Raises:
            DistributedReductionsUnsupported: ``precond`` is not the identity and the
                solver spans more than one rank (the preconditioner's own couplings and
                fused reductions are not routed); with a space, on every rank.
            CollectiveFailure: with a space on more than one rank, the ranks disagree on
                the solve's controls or one failed its admission (see :meth:`agree_solve`).
        """
        self.last_rhs_norm = None
        if self.space is not None:
            self.agree_solve(
                precond,
                rtol,
                atol,
                maxiter,
                check=self._refuse_metric,
                fields={"b": b, "x": x},
            )
        if self._A_apply is None:
            return -1, 0, float("nan")
        if self.space is None:
            self._refuse_metric(precond)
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
        self.last_rhs_norm = bnorm

        if LinearSolverBase.stopping(r0_true, r0_true, bnorm, rtol, atol):
            return 0, 0, r0_true

        # The identity's apply and metric are copies: read their inputs instead.
        identity = type(precond) is IdentityPreconditioner
        if identity:
            z = self.r
        else:
            precond.apply(self.z, self.r)
            z = self.z
        beta1_sq = self.dot(self.r, z)
        if beta1_sq <= eps or beta1_sq != beta1_sq:
            return -2, 0, float("nan")
        beta = beta1_sq**0.5

        # The Lanczos pair and the direction chain rotate by reference: each step retires
        # the oldest buffer and writes the new vector into it, instead of copying.
        v, v_old = self.v, self.v_old
        w, w_old, w_oold = self.w, self.w_old, self.w_oold

        self._axpby(v, 1.0 / beta, z, 0.0, z)
        self.zero_fields(v_old)

        # Scalar names follow Stanford minres.m.
        dbar = 0.0
        epsln = 0.0
        phibar = beta
        cs = -1.0
        sn = 0.0

        self.zero_fields(w, w_old, w_oold)

        it = 0
        while it < maxiter:
            it += 1
            self.apply_A(self.Av, v)

            if identity:
                z = self.Av
            else:
                precond.apply(self.z, self.Av)
                z = self.z

            # alpha = <v, z>_M = v^T Av
            alpha = self.dot(v, self.Av)
            # Kept as two kernels: fused into one, fast-math contraction changes the rounding.
            self._axpby(self.t, 1.0, z, -alpha, v)
            if it > 1:
                self.axpy(self.t, -beta, v_old)

            if identity:
                mz = self.t
            else:
                precond.apply_metric(self.Mz, self.t)
                mz = self.Mz
            beta_new_sq = self.dot(self.t, mz)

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
                self._update_w_and_x(w_oold, w, w_old, v, x, oldeps, delta, 1.0 / gamma, phi)
                w, w_old, w_oold = w_oold, w, w_old
            else:
                self._axpby(w_oold, 1.0, w_old, 0.0, w_old)
                self._axpby(w_old, 1.0, w, 0.0, w)

                self._axpby(w, 1.0, v, -oldeps, w_oold)
                self.axpy(w, -delta, w_old)
                self._axpby(w, 1.0 / gamma, w, 0.0, w)
                self.axpy(x, phi, w)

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

            v, v_old = v_old, v
            self._axpby(v, 1.0 / beta_new, self.t, 0.0, self.t)
            beta = beta_new

        self.recompute_residual(self.r, b, x)
        true_r = self.norm2(self.r)
        return 1, maxiter, true_r
