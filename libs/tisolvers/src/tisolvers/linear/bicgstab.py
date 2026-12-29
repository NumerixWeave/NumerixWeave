import math

import taichi as ti

from ..utils import transfer_guard
from ..utils.backend import as_local, coefficient_kernel
from ..utils.reductions import finite_as
from ..utils.snode_trees import finalize_tree
from ._device_recurrence import DeviceRecurrenceMixin, space_recurrence_request
from .base import (
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    PreconditionerBase,
)

_CONT, _CONV, _BREAK, _BREAK_NEXT = range(4)


@ti.data_oriented
class BiCGSTABSolver(DeviceRecurrenceMixin, LinearSolverBase):
    """BiCGSTAB with optional preconditioning via ``apply_precond`` (y = M^-1 p, z = M^-1 s).

    ``solve`` returns ``(info, iters, final_rnorm)``: info 0 converged, 1 maxiter,
    2 breakdown (rho, omega or a denominator degenerate), -1 operator not set.
    With recurrence_backend="auto", BiCGSTAB uses the device recurrence when supported
    and the host recurrence otherwise. After warm-up, device BiCGSTAB was faster on NVIDIA
    GB10 at every f64 size measured (32 to 4,194,304 unknowns). The first solve in a process
    also compiles the device kernels.
    Device Kahan reductions include the final compensation term, so host and device
    results can differ by rounding.
    Above 64 partial sums, device reductions in Kahan mode use a two-level compensated fold.

    Distributed use: with a ``space`` (a ``CollectiveSpace``) each of ``r_hat.r``,
    ``r_hat.v``, ``s.s``, ``t.t``, ``t.s`` and the post-update ``r.r`` is a global reduction
    over owned entries, read before any division, stopping test or replacement uses it,
    so every rank takes the same branch at the same iteration (one rank whose own share of
    ``r_hat.v`` vanishes does not break down alone). The solve then runs the host recurrence
    with the unfused kernels, which compute those dots one by one instead of the fused
    passes that sum every stored entry rank-locally. ``recurrence_backend="auto"``
    resolves to ``"host"`` and ``"device"`` raises ``DistributedReductionsUnsupported``.
    The operator is the caller's to qualify: it must refresh the halo entries of ``x`` it
    reads and complete ``A x`` on owned entries, on every call; the solver does not check
    it. Where ownership matters (more than one rank, or a space that excludes entries) only
    preconditioners that declare ``POINTWISE_APPLY`` are accepted, and on a space without
    ghosts those that declare ``COLLECTIVE_APPLY``, with ghosts only those that also declare
    ``EXCHANGES_GHOSTS``. Each solve starts with one agreement
    collective on its controls and admission (``agree_solve``).
    """

    ROUTES_COLLECTIVE_SPACE = True

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        residual_replace_period: int = 50,
        name="BiCGSTAB",
        *,
        reductions=None,
        space=None,
        recurrence_backend: str = "auto",
    ):
        self.recurrence_backend = space_recurrence_request(self, recurrence_backend, space)
        self.residual_replace_period = residual_replace_period
        # ``_fused`` (test seam only): co-issue the dots with the update passes; False
        # uses the split kernels for the fused-vs-unfused regression test.
        self._fused = True
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
            space=space,
        )

    def allocate_workspace(self):
        self.r = self.build_field("r")
        self.r_hat = self.build_field("r_hat")
        self.p = self.build_field("p")
        self.v = self.build_field("v")
        self.s = self.build_field("s")
        self.t = self.build_field("t")
        self.y = self.build_field("y")  # M^-1 p
        self.z = self.build_field("z")  # M^-1 s

        # Denominator (t . t) of omega; dot_acc holds the numerator (t . s).
        self.tt_acc = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_tt_acc")
        self._ensure_open_builder()
        self.builder.place(self.tt_acc)

        self.place_fields(self.r, self.r_hat, self.p, self.v, self.s, self.t, self.y, self.z)
        self._place_recurrence("omega", "rho_new")
        self.fields = finalize_tree(self.builder)

    # Scalar params are runtime ``float``, not ``ti.template()``: a template scalar
    # recompiles the kernel for every value.

    @coefficient_kernel
    def _p_update(
        self,
        p: ti.template(),
        r: ti.template(),
        v: ti.template(),
        beta: float,
        omega: float,
    ):
        for I in ti.grouped(p):
            p[I] = r[I] + beta * (p[I] - omega * v[I])

    @coefficient_kernel
    def _s_from_r_v(self, s: ti.template(), r: ti.template(), v: ti.template(), alpha: float):
        for I in ti.grouped(s):
            s[I] = r[I] - alpha * v[I]

    @coefficient_kernel
    def _x_axpy2(
        self,
        x: ti.template(),
        a: float,
        y: ti.template(),
        b: float,
        z: ti.template(),
    ):
        for I in ti.grouped(x):
            x[I] += a * y[I] + b * z[I]

    @coefficient_kernel
    def _r_from_s_t(self, r: ti.template(), s: ti.template(), t: ti.template(), omega: float):
        for I in ti.grouped(r):
            r[I] = s[I] - omega * t[I]

    @coefficient_kernel
    def _update_p_and_dot_atomic(
        self,
        p: ti.template(),
        r: ti.template(),
        beta: float,
        omega: float,
        v: ti.template(),
        r_hat: ti.template(),
        out: ti.template(),
    ):
        # ``p <- r + beta*(p - omega*v)`` fused with ``(r . r_hat)``; the dot reads r, not p.
        out[None] = 0.0
        for I in ti.grouped(p):
            p[I] = r[I] + beta * (p[I] - omega * v[I])
            s = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                s = r[I] * r_hat[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    s += r[I][k] * r_hat[I][k]
            else:  # matrix, Frobenius inner product
                for r_idx in ti.static(range(self._mdim)):
                    for q_idx in ti.static(range(self._mdim)):
                        s += r[I][r_idx, q_idx] * r_hat[I][r_idx, q_idx]
            ti.atomic_add(out[None], s)

    @coefficient_kernel
    def _update_p_and_dot_partials(
        self,
        p: ti.template(),
        r: ti.template(),
        beta: float,
        omega: float,
        v: ti.template(),
        r_hat: ti.template(),
    ):
        # Two-phase form: ``(r . r_hat)`` goes to partials lane 0.
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(p):
            p[I] = r[I] + beta * (p[I] - omega * v[I])
            s = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                s = r[I] * r_hat[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    s += r[I][k] * r_hat[I][k]
            else:  # matrix, Frobenius inner product
                for r_idx in ti.static(range(self._mdim)):
                    for q_idx in ti.static(range(self._mdim)):
                        s += r[I][r_idx, q_idx] * r_hat[I][r_idx, q_idx]
            ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], s)

    def _update_p_and_dot(self, p, r, beta: float, omega: float, v, r_hat, out):
        """``p <- r + beta*(p - omega*v)`` and ``out[None] = (r · r_hat)``."""
        if self.reduction_mode == "pairwise":
            self._update_p_and_dot_atomic(p, r, beta, omega, v, r_hat, out)
        else:
            self._update_p_and_dot_partials(p, r, beta, omega, v, r_hat)
            self._reduce_lane(out, self.dot_comp, 0)

    @coefficient_kernel
    def _r_from_s_t_and_dot_atomic(
        self,
        r: ti.template(),
        s: ti.template(),
        t: ti.template(),
        omega: float,
        r_hat: ti.template(),
        out_rho: ti.template(),
        out_r2: ti.template(),
    ):
        # ``r <- s - omega*t`` fused with ``(r . r_hat)`` (next rho) and ``(r . r)``
        # (stopping), both read from the just-written r.
        out_rho[None] = 0.0
        out_r2[None] = 0.0
        for I in ti.grouped(r):
            r[I] = s[I] - omega * t[I]
            inner_rho = as_local(0.0, self.dtype)
            inner_r2 = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                inner_rho = r[I] * r_hat[I]
                inner_r2 = r[I] * r[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    inner_rho += r[I][k] * r_hat[I][k]
                    inner_r2 += r[I][k] * r[I][k]
            else:  # matrix, Frobenius inner product
                for r_idx in ti.static(range(self._mdim)):
                    for q_idx in ti.static(range(self._mdim)):
                        inner_rho += r[I][r_idx, q_idx] * r_hat[I][r_idx, q_idx]
                        inner_r2 += r[I][r_idx, q_idx] * r[I][r_idx, q_idx]
            ti.atomic_add(out_rho[None], inner_rho)
            ti.atomic_add(out_r2[None], inner_r2)

    @coefficient_kernel
    def _r_from_s_t_and_dot_partials(
        self,
        r: ti.template(),
        s: ti.template(),
        t: ti.template(),
        omega: float,
        r_hat: ti.template(),
    ):
        # Two-phase form: lane 0 = (r . r_hat), lane 1 = (r . r).
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0
            self.acc_partials[1, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(r):
            r[I] = s[I] - omega * t[I]
            inner_rho = as_local(0.0, self.dtype)
            inner_r2 = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                inner_rho = r[I] * r_hat[I]
                inner_r2 = r[I] * r[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    inner_rho += r[I][k] * r_hat[I][k]
                    inner_r2 += r[I][k] * r[I][k]
            else:  # matrix, Frobenius inner product
                for r_idx in ti.static(range(self._mdim)):
                    for q_idx in ti.static(range(self._mdim)):
                        inner_rho += r[I][r_idx, q_idx] * r_hat[I][r_idx, q_idx]
                        inner_r2 += r[I][r_idx, q_idx] * r[I][r_idx, q_idx]
            col = self._partial_slot(self._lin_index(I))
            ti.atomic_add(self.acc_partials[0, col], inner_rho)
            ti.atomic_add(self.acc_partials[1, col], inner_r2)

    def _r_from_s_t_and_dot(self, r, s, t, omega: float, r_hat, out_rho, out_r2):
        """``r <- s - omega*t`` with ``(r · r_hat) -> out_rho`` and ``(r · r) -> out_r2``."""
        if self.reduction_mode == "pairwise":
            self._r_from_s_t_and_dot_atomic(r, s, t, omega, r_hat, out_rho, out_r2)
        else:
            self._r_from_s_t_and_dot_partials(r, s, t, omega, r_hat)
            self._reduce_lane(out_rho, self.dot_comp, 0)
            self._reduce_lane(out_r2, self.dot_comp, 1)

    @ti.kernel
    def _compute_omega_atomic(
        self,
        t: ti.template(),
        s: ti.template(),
        num_out: ti.template(),
        den_out: ti.template(),
    ):
        # ``(t . s)`` and ``(t . t)`` in one pass; omega = num / den.
        num_out[None] = 0.0
        den_out[None] = 0.0
        for I in ti.grouped(t):
            ts = as_local(0.0, self.dtype)
            tt = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                ts = t[I] * s[I]
                tt = t[I] * t[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    ts += t[I][k] * s[I][k]
                    tt += t[I][k] * t[I][k]
            else:  # matrix, Frobenius inner product
                for r_idx in ti.static(range(self._mdim)):
                    for q_idx in ti.static(range(self._mdim)):
                        ts += t[I][r_idx, q_idx] * s[I][r_idx, q_idx]
                        tt += t[I][r_idx, q_idx] * t[I][r_idx, q_idx]
            ti.atomic_add(num_out[None], ts)
            ti.atomic_add(den_out[None], tt)

    @ti.kernel
    def _compute_omega_partials(self, t: ti.template(), s: ti.template()):
        # Two-phase form: lane 0 = (t·s), lane 1 = (t·t).
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0
            self.acc_partials[1, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(t):
            ts = as_local(0.0, self.dtype)
            tt = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                ts = t[I] * s[I]
                tt = t[I] * t[I]
            elif ti.static(self._kind == "vector"):
                for k in ti.static(range(self._vdim)):
                    ts += t[I][k] * s[I][k]
                    tt += t[I][k] * t[I][k]
            else:  # matrix, Frobenius inner product
                for r_idx in ti.static(range(self._mdim)):
                    for q_idx in ti.static(range(self._mdim)):
                        ts += t[I][r_idx, q_idx] * s[I][r_idx, q_idx]
                        tt += t[I][r_idx, q_idx] * t[I][r_idx, q_idx]
            col = self._partial_slot(self._lin_index(I))
            ti.atomic_add(self.acc_partials[0, col], ts)
            ti.atomic_add(self.acc_partials[1, col], tt)

    def _compute_omega(self, t, s, num_out, den_out):
        """``num_out = (t · s)``, ``den_out = (t · t)`` in one pass over ``t``."""
        if self.reduction_mode == "pairwise":
            self._compute_omega_atomic(t, s, num_out, den_out)
        else:
            self._compute_omega_partials(t, s)
            self._reduce_lane(num_out, self.dot_comp, 0)
            self._reduce_lane(den_out, self.dot_comp, 1)

    @ti.func
    def _prepare_beta(self):
        rho_new, rho, omega = self._rho_new_dev[None], self._rho_dev[None], self._omega_dev[None]
        self._step_status[None] = _BREAK
        if (  # noqa: SIM102
            finite_as(rho_new, self._reduce_dtype)
            and finite_as(rho, self._reduce_dtype)
            and finite_as(omega, self._reduce_dtype)
        ):
            if rho_new != 0 and rho != 0 and omega != 0:
                self._beta_dev[None] = (rho_new / rho) * (self._alpha_dev[None] / omega)
                if finite_as(self._beta_dev[None], self._reduce_dtype):
                    self._step_status[None] = _CONT

    @ti.kernel
    def _bicgstab_step_p_device(self):
        for I in ti.grouped(self.p):
            beta = ti.cast(self._beta_dev[None], self._update_dtype)
            omega = ti.cast(self._omega_dev[None], self._update_dtype)
            self.p[I] = self.r[I] + beta * (self.p[I] - omega * self.v[I])

    @ti.kernel
    def _bicgstab_step_s_device(self, x: ti.template()) -> ti.i32:
        self._device_dot(self.dot_acc, self.r_hat, self.v)
        denom = self.dot_acc[None]
        self._step_status[None] = _BREAK
        if finite_as(denom, self._reduce_dtype):  # noqa: SIM102
            if denom != 0:
                self._alpha_dev[None] = self._rho_new_dev[None] / denom
                if finite_as(self._alpha_dev[None], self._reduce_dtype):
                    self._step_status[None] = _CONT
        self._clear_sum(self.dot_acc, 0)
        for I in ti.grouped(self.s):
            if self._step_status[None] == _CONT:
                self.s[I] = (
                    self.r[I] - ti.cast(self._alpha_dev[None], self._update_dtype) * self.v[I]
                )
                self._accumulate_product(self.dot_acc, 0, I, self.s[I], self.s[I])
        self._finish_sum(self.dot_acc, 0)
        if (
            self._step_status[None] == _CONT
            and finite_as(self.dot_acc[None], self._reduce_dtype)
            and ti.sqrt(self.dot_acc[None]) <= self._thresh_dev[None]
        ):
            self._r2_dev[None] = self.dot_acc[None]
            self._step_status[None] = _CONV
        for I in ti.grouped(x):
            if self._step_status[None] == _CONV:
                x[I] += ti.cast(self._alpha_dev[None], self._update_dtype) * self.y[I]
                self.r[I] = self.s[I]
        return self._step_status[None]

    @ti.kernel
    def _bicgstab_step_omega_r_device(self, x: ti.template()) -> ti.i32:
        self._clear_sum(self.dot_acc, 0)
        self._clear_sum(self.tt_acc, 1)
        for I in ti.grouped(self.t):
            self._accumulate_product(self.dot_acc, 0, I, self.t[I], self.s[I])
            self._accumulate_product(self.tt_acc, 1, I, self.t[I], self.t[I])
        self._finish_sum(self.dot_acc, 0)
        self._finish_sum(self.tt_acc, 1)
        ts, tt = self.dot_acc[None], self.tt_acc[None]
        self._step_status[None] = _BREAK
        if finite_as(ts, self._reduce_dtype) and finite_as(tt, self._reduce_dtype):  # noqa: SIM102
            if tt > 0:
                self._omega_dev[None] = ts / tt
                if finite_as(self._omega_dev[None], self._reduce_dtype):  # noqa: SIM102
                    if self._omega_dev[None] != 0:
                        self._step_status[None] = _CONT
        self._clear_sum(self.dot_acc, 0)
        self._clear_sum(self.tt_acc, 1)
        for I in ti.grouped(self.r):
            if self._step_status[None] == _CONT:
                a = ti.cast(self._alpha_dev[None], self._update_dtype)
                w = ti.cast(self._omega_dev[None], self._update_dtype)
                x[I] += a * self.y[I] + w * self.z[I]
                self.r[I] = self.s[I] - w * self.t[I]
                self._accumulate_product(self.dot_acc, 0, I, self.r[I], self.r_hat[I])
                self._accumulate_product(self.tt_acc, 1, I, self.r[I], self.r[I])
        self._finish_sum(self.dot_acc, 0)
        self._finish_sum(self.tt_acc, 1)
        if self._step_status[None] == _CONT:
            self._r2_dev[None] = self.tt_acc[None]
            self._rho_dev[None] = self._rho_new_dev[None]
            self._rho_new_dev[None] = self.dot_acc[None]
            if (
                finite_as(self.tt_acc[None], self._reduce_dtype)
                and ti.sqrt(self.tt_acc[None]) <= self._thresh_dev[None]
            ):
                self._step_status[None] = _CONV
            else:
                # Validate before the next operator call. Replacement can repair rho.
                self._prepare_beta()
                if self._step_status[None] == _BREAK:
                    self._step_status[None] = _BREAK_NEXT
        return self._step_status[None]

    @ti.kernel
    def _bicgstab_refresh_device(self) -> ti.i32:
        self._device_dot(self._r2_dev, self.r, self.r)
        self._device_dot(self._rho_new_dev, self.r_hat, self.r)
        self._prepare_beta()
        return self._step_status[None]

    @ti.kernel
    def _init_bicgstab_device(self, thresh: ti.f64, r2: ti.f64, rho_new: ti.f64):
        self._thresh_dev[None] = thresh
        self._r2_dev[None] = r2
        self._rho_new_dev[None] = rho_new
        self._beta_dev[None] = rho_new
        self._omega_dev[None] = 1.0

    def _solve_device(self, b, x, maxiter, rho_new):
        status = _CONT if math.isfinite(rho_new) and rho_new != 0 else _BREAK_NEXT
        it = 0
        info = 1
        while it < maxiter:
            if transfer_guard.iteration_started:
                transfer_guard.iteration_started()
            if status != _CONT:
                info = 2
                break
            self._bicgstab_step_p_device()
            self.apply_precond(self.y, self.p)
            self.apply_A(self.v, self.y)
            status = self._bicgstab_step_s_device(x)
            if status == _BREAK:
                info = 2
                break
            it += 1
            if status == _CONT:
                self.apply_precond(self.z, self.s)
                self.apply_A(self.t, self.z)
                status = self._bicgstab_step_omega_r_device(x)
            if status == _CONV:
                info = 0
                break
            if status == _BREAK:
                info = 2
                break
            if self.residual_replace_period > 0 and it % self.residual_replace_period == 0:
                self.recompute_residual(self.r, b, x)
                status = self._bicgstab_refresh_device()
        return info, it, float(self._r2_dev[None]) ** 0.5

    def solve(
        self,
        b,
        x,
        rtol: float = 1e-8,
        atol: float = 1e-12,
        maxiter: int = 500,
        precond: PreconditionerBase | None = None,
    ):
        """Solve ``A x = b`` from the given ``x``; see the class docstring for ``info``.

        Raises:
            DistributedReductionsUnsupported: with a space, ``precond`` is refused by
                :meth:`refuse_unqualified_preconditioner` on some rank (on every rank).
            CollectiveFailure: with a space on more than one rank, the ranks disagree on
                the solve's controls or one failed its admission (see :meth:`agree_solve`).
        """
        if self.space is not None:
            self.agree_solve(precond, rtol, atol, maxiter, fields={"b": b, "x": x})
        if self._A_apply is None:
            return -1, 0, float("nan")
        self.finalize()
        if precond is None:
            precond = IdentityPreconditioner()
        self.set_preconditioner(precond)

        self.recompute_residual(self.r, b, x)
        # r_hat: fixed shadow residual
        self.copy(self.r_hat, self.r)

        r2 = self.dot(self.r, self.r)
        r0 = r2**0.5
        bnorm = self.dot(b, b) ** 0.5

        if LinearSolverBase.stopping(r0, r0, bnorm, rtol, atol):
            return 0, 0, r0

        self.zero_fields(self.p, self.v)

        rho = 1.0
        alpha = 1.0
        omega = 1.0

        info = 1
        it = 0

        # Fused path: rho_new for iteration 0; later iterations get it from the fused r update.
        rho_new = self.dot(self.r_hat, self.r)
        if self._fused and self.recurrence_backend == "device":
            self._init_bicgstab_device(self._device_threshold(r0, bnorm, rtol, atol), r2, rho_new)
            return self._solve_device(b, x, maxiter, rho_new)
        # The fused passes sum every stored entry; a space needs its own dots.
        fused = self._fused and self.space is None

        while it < maxiter:
            if transfer_guard.iteration_started:
                transfer_guard.iteration_started()
            if not fused:
                rho_new = self.dot(self.r_hat, self.r)

            if any(not math.isfinite(q) or q == 0.0 for q in (rho_new, rho, omega)):
                info = 2
                break

            # see lesson L261
            beta = (rho_new / rho) * (alpha / omega)
            if not math.isfinite(beta):
                info = 2
                break

            if fused:
                # dot_acc now holds (r . r_hat) == rho_new; the next rho comes from
                # _r_from_s_t_and_dot below.
                self._update_p_and_dot(
                    self.p, self.r, beta, omega, self.v, self.r_hat, self.dot_acc
                )
            else:
                self._p_update(self.p, self.r, self.v, beta, omega)

            self.apply_precond(self.y, self.p)

            self.apply_A(self.v, self.y)

            rhat_v = self.dot(self.r_hat, self.v)
            if not math.isfinite(rhat_v) or rhat_v == 0.0:
                info = 2
                break
            alpha = rho_new / rhat_v
            if not math.isfinite(alpha):
                info = 2
                break

            self._s_from_r_v(self.s, self.r, self.v, alpha)

            s2 = self.dot(self.s, self.s)
            s_norm = s2**0.5
            it += 1  # counts the half-iteration

            if LinearSolverBase.stopping(s_norm, r0, bnorm, rtol, atol):
                self._x_axpy2(x, alpha, self.y, 0.0, self.y)
                self.copy(self.r, self.s)
                info = 0
                r2 = s2
                break

            self.apply_precond(self.z, self.s)
            self.apply_A(self.t, self.z)

            if fused:
                self._compute_omega(self.t, self.s, self.dot_acc, self.tt_acc)
                ts = float(self.dot_acc[None])
                tt = float(self.tt_acc[None])
            else:
                tt = self.dot(self.t, self.t)
                ts = self.dot(self.t, self.s)
            if not math.isfinite(tt) or not math.isfinite(ts) or tt <= 0.0:
                info = 2
                break
            omega = ts / tt
            if not math.isfinite(omega) or omega == 0.0:
                info = 2
                break

            self._x_axpy2(x, alpha, self.y, omega, self.z)

            if fused:
                self._r_from_s_t_and_dot(
                    self.r,
                    self.s,
                    self.t,
                    omega,
                    self.r_hat,
                    self.dot_acc,
                    self.tt_acc,
                )
                rho_new_next = float(self.dot_acc[None])
                r2 = float(self.tt_acc[None])
            else:
                self._r_from_s_t(self.r, self.s, self.t, omega)
                r2 = self.dot(self.r, self.r)

            r_norm = r2**0.5

            if LinearSolverBase.stopping(r_norm, r0, bnorm, rtol, atol):
                info = 0
                break

            rho = rho_new
            if fused:
                rho_new = rho_new_next

            # Residual replacement controls drift.
            if self.residual_replace_period > 0 and (it % self.residual_replace_period == 0):
                self.recompute_residual(self.r, b, x)
                r2 = self.dot(self.r, self.r)
                if fused:
                    # The replaced r changes rho_new.
                    rho_new = self.dot(self.r_hat, self.r)
                # r_hat stays the initial shadow residual.
                if not (abs(omega) > 0.0):
                    omega = 1.0

        return info, it, (r2**0.5)
