import math

import taichi as ti

from ..utils import transfer_guard
from ..utils.backend import as_local, local_dtype
from ..utils.collective import DistributedReductionsUnsupported
from ..utils.reductions import finite_as
from ..utils.snode_trees import finalize_tree
from ._device_recurrence import DeviceRecurrenceMixin, space_recurrence_request
from .base import (
    DiagonalPreconditioner,
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    PreconditionerBase,
    has_pointwise_apply,
)

_CONT, _CONV, _BREAK_PRE, _BREAK_POST = range(4)


@ti.data_oriented
class CGPCGSolver(DeviceRecurrenceMixin, LinearSolverBase):
    """CG, or PCG when ``solve`` gets a non-identity ``precond``.

    ``solve`` returns ``(info, iters, rnorm)``: 0 converged, 1 maxiter, 2 breakdown,
    -1 operator not set. Breakdown is a curvature ``p.Ap`` or (PCG) a preconditioned residual
    product ``r.z`` that is not positive and finite: the operator or the preconditioner is not
    SPD there, and continuing would divide by a sign-flipped or vanishing scalar (``beta`` blew
    up to inf/NaN on an indefinite block-Jacobi preconditioner). ``x`` keeps the last iterate.

    With recurrence_backend="auto", CG and PCG use the device recurrence when supported
    and the host recurrence otherwise. After warm-up, device CG was faster on NVIDIA GB10
    at every f64 size measured (32 to 4,194,304 unknowns). The first solve in a process
    also compiles the device kernels. With the device recurrence, PCG reads one status per
    ordinary iteration. Residual replacement also checks the refreshed product.
    Device Kahan reductions include the final compensation term, so host and device
    results can differ by rounding.
    Above 64 partial sums, device reductions in Kahan mode use a two-level compensated fold.
    A preconditioner using the default apply_masked runs one extra apply on the
    convergence or curvature-breakdown iteration.

    Distributed use: with a ``space`` (a ``CollectiveSpace``) every scalar the recurrence
    divides by, updates with, or stops, replaces or breaks down on (``p.Ap``, ``r.r``, the
    old and new ``r.z``, the replacement norm and ``r.z``) is a global reduction over owned
    entries, read before it is used, so every rank takes the same branch at the same
    iteration. The solve then runs the host recurrence with the unfused update and never
    calls ``apply_and_rz``: those fused kernels sum every stored entry rank-locally.
    ``recurrence_backend="auto"`` resolves to ``"host"``; ``"device"`` and
    :meth:`enable_device_diagonal_pcg` raise ``DistributedReductionsUnsupported``. The
    operator is the caller's to qualify: it must refresh the halo entries of ``x`` it reads
    and complete ``A x`` on owned entries, on every call; the solver does not check it.
    Where ownership matters (more than one rank, or a space that excludes entries) only
    preconditioners that declare ``POINTWISE_APPLY`` are accepted (identity, diagonal, block
    Jacobi), with their data completed on owned entries, and on a space without ghosts those
    that declare ``COLLECTIVE_APPLY``, with ghosts only those that also declare
    ``EXCHANGES_GHOSTS``. Each solve starts with one agreement collective on its
    controls and admission (``agree_solve``).

    Where the provider of the space reduces on the device (``space.on_device``), the sums and
    the coefficients ``alpha`` and ``beta`` stay in fields and the breakdown tests run in the
    kernels. The host reads one number per iteration, ``r.r`` for the stopping test. CG makes
    two collectives per iteration. PCG makes two with a pointwise preconditioner, because
    ``r.r`` and ``r.z`` then share one, and three otherwise. The iterates, ``info``, ``iters``
    and ``rnorm`` are those of the host route, bit for bit. After a bad ``r.z`` the operator is
    applied once more than there, and a pointwise preconditioner once more in a solve that ends
    by convergence or a bad curvature.
    """

    ROUTES_COLLECTIVE_SPACE = True

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        residual_replace_period=50,
        name="CG/PCG",
        use_precond: bool = False,
        *,
        reductions=None,
        space=None,
        recurrence_backend: str = "auto",
    ):
        self.recurrence_backend = space_recurrence_request(self, recurrence_backend, space)
        self.residual_replace_period = residual_replace_period
        self.fused = True
        self._use_precond = use_precond
        self._device_diagonal_pcg = False
        self._solve_started = False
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
        self.p = self.build_field("p")
        self.Ap = self.build_field("Ap")

        if self._use_precond:
            # z is placed eagerly; a solver built without use_precond gets it lazily in solve().
            self.z = self.build_field("z")
            self.place_fields(self.r, self.p, self.Ap, self.z)
        else:
            # Plain CG never reads z; omitting it saves memory (9.7 GB at 512^3 mat3 f64).
            self.z = None
            self.place_fields(self.r, self.p, self.Ap)

        self._place_recurrence()
        if self.recurrence_backend == "device":
            self._active_dev = ti.field(ti.i32)
            self.builder.place(self._active_dev)
        if self.space is not None and self.space.on_device:
            # The coefficients of :meth:`_solve_on_device_space`; the update dtype is the one
            # the host update kernels give theirs (see ``coefficient_kernel``).
            self._update_dtype = local_dtype(self.dtype)
            for name in ("rho", "new_rho", "r2", "curvature", "alpha", "beta"):
                field = ti.field(self._reduce_dtype)
                setattr(self, f"_space_{name}", field)
                self.builder.place(field)
            self._space_going = ti.field(ti.i32)
            self.builder.place(self._space_going)
        self.fields = finalize_tree(self.builder)

    def enable_device_diagonal_pcg(self) -> None:
        """Place scalar f64/Kahan PCG work before the first solve.

        Diagonal PCG keeps its recurrence scalars on the device and uses the
        same curvature and Euclidean-residual observations as plain CG.
        An already converged initial residual returns without applying the diagonal.

        Raises:
            DistributedReductionsUnsupported: the solver has a ``space``.
        """
        if self._device_diagonal_pcg:
            return
        if self.space is not None:
            raise DistributedReductionsUnsupported(
                "Device diagonal PCG reduces rank-local entries on the device and cannot "
                "use a CollectiveSpace"
            )
        if self._solve_started:
            raise RuntimeError("Enable device diagonal PCG before the first solve")
        if (
            self.layout.kind != "scalar"
            or self.dtype != ti.f64
            or self._reduce_dtype != ti.f64
            or self.reduction_mode != "kahan"
        ):
            raise ValueError(
                "Device diagonal PCG requires a scalar f64 layout and Kahan reductions"
            )

        if self.z is None:
            self.z = self.build_field("z")
            self.place_fields(self.z)
        self._ensure_open_builder()
        self._pcg_rho = ti.field(ti.f64)
        self._pcg_next_rho = ti.field(ti.f64)
        self._pcg_invalid_diagonal = ti.field(ti.i32)
        self.builder.place(self._pcg_rho, self._pcg_next_rho, self._pcg_invalid_diagonal)
        self.finalize()
        self._device_diagonal_pcg = True

    @ti.func
    def _update_device_residual(self, x: ti.template()):
        self._device_dot(self.dot_acc, self.p, self.Ap)
        curvature = self.dot_acc[None]
        self._step_status[None] = _BREAK_PRE
        if finite_as(curvature, self._reduce_dtype):  # noqa: SIM102
            if curvature > 0:
                self._alpha_dev[None] = self._rho_dev[None] / curvature
                self._step_status[None] = _CONT
        self._clear_sum(self.dot_acc, 0)
        for I in ti.grouped(x):
            if self._step_status[None] == _CONT:
                alpha = ti.cast(self._alpha_dev[None], self._update_dtype)
                x[I] += alpha * self.p[I]
                self.r[I] -= alpha * self.Ap[I]
                self._accumulate_product(self.dot_acc, 0, I, self.r[I], self.r[I])
        self._finish_sum(self.dot_acc, 0)
        if self._step_status[None] == _CONT:
            self._r2_dev[None] = self.dot_acc[None]
            if (
                finite_as(self.dot_acc[None], self._reduce_dtype)
                and ti.sqrt(self.dot_acc[None]) <= self._thresh_dev[None]
            ):
                self._step_status[None] = _CONV

    @ti.func
    def _advance_direction(self, source: ti.template(), rho_new: ti.template()):
        if self._step_status[None] == _CONT:
            self._beta_dev[None] = rho_new[None] / ti.max(self._rho_dev[None], ti.f64(1e-300))
            self._rho_dev[None] = rho_new[None]
        for I in ti.grouped(self.p):
            if self._step_status[None] == _CONT:
                self.p[I] = (
                    source[I] + ti.cast(self._beta_dev[None], self._update_dtype) * self.p[I]
                )

    @ti.kernel
    def _cg_step_device(self, x: ti.template()) -> ti.i32:
        self._rho_dev[None] = self._r2_dev[None]
        self._update_device_residual(x)
        self._advance_direction(self.r, self._r2_dev)
        return self._step_status[None]

    @ti.kernel
    def _cg_refresh_r2_device(self):
        self._device_dot(self._r2_dev, self.r, self.r)

    @ti.kernel
    def _pcg_step_a_device(self, x: ti.template()):
        self._update_device_residual(x)
        self._active_dev[None] = self._step_status[None] == _CONT

    @ti.kernel
    def _pcg_step_b_device(self) -> ti.i32:
        self._clear_sum(self.dot_acc, 0)
        for I in ti.grouped(self.r):
            if self._active_dev[None]:
                self._accumulate_product(self.dot_acc, 0, I, self.r[I], self.z[I])
        self._finish_sum(self.dot_acc, 0)
        if self._step_status[None] == _CONT:
            self._step_status[None] = _BREAK_POST
            if finite_as(self.dot_acc[None], self._reduce_dtype):  # noqa: SIM102
                if self.dot_acc[None] > 0:
                    self._step_status[None] = _CONT
        self._advance_direction(self.z, self.dot_acc)
        return self._step_status[None]

    @ti.kernel
    def _pcg_refresh_device(self) -> ti.i32:
        self._device_dot(self._rho_dev, self.r, self.z)
        valid = False
        if finite_as(self._rho_dev[None], self._reduce_dtype):
            valid = self._rho_dev[None] > 0
        return valid

    @ti.kernel
    def _init_cg_device(self, thresh: ti.f64, r2: ti.f64, rho: ti.f64):
        self._thresh_dev[None] = thresh
        self._r2_dev[None] = r2
        self._rho_dev[None] = rho

    def _solve_device(self, b, x, maxiter, precond=None):
        masked_apply = getattr(precond, "apply_masked", None)
        it = 0
        while it < maxiter:
            if transfer_guard.iteration_started:
                transfer_guard.iteration_started()
            self.apply_A(self.Ap, self.p)
            if precond is None:
                status = self._cg_step_device(x)
            else:
                self._pcg_step_a_device(x)
                if masked_apply is None:
                    self.apply_precond(self.z, self.r)
                else:
                    masked_apply(self.z, self.r, self._active_dev)
                status = self._pcg_step_b_device()
            if status == _BREAK_PRE:
                return 2, it, float(self._r2_dev[None]) ** 0.5
            it += 1
            if status == _BREAK_POST:
                return 2, it, float(self._r2_dev[None]) ** 0.5
            if status == _CONV:
                self.recompute_residual(self.r, b, x)
                return 0, it, self.dot(self.r, self.r) ** 0.5
            if self.residual_replace_period > 0 and it % self.residual_replace_period == 0:
                self.recompute_residual(self.r, b, x)
                self._cg_refresh_r2_device()
                if precond is not None:
                    self.apply_precond(self.z, self.r)
                    if not self._pcg_refresh_device():
                        return 2, it, float(self._r2_dev[None]) ** 0.5
        return 1, it, float(self._r2_dev[None]) ** 0.5

    @ti.kernel
    def _start_on_space(self, rho: ti.f64):
        self._space_rho[None] = rho
        self._space_going[None] = 1

    @ti.kernel
    def _update_on_space(self, x: ti.template()):
        """``alpha = rho / p.Ap``, then ``x`` and ``r``; a bad curvature stops the recurrence."""
        curvature = self._space_curvature[None]
        valid = 0
        if finite_as(curvature, self._reduce_dtype):  # noqa: SIM102
            if curvature > 0.0:
                valid = 1
        if valid == 0:
            self._space_going[None] = 0
        if self._space_going[None] == 1:
            self._space_alpha[None] = self._space_rho[None] / curvature
        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            if self._space_going[None] == 1:
                alpha = ti.cast(self._space_alpha[None], self._update_dtype)
                x[I] += alpha * self.p[I]
                self.r[I] -= alpha * self.Ap[I]

    @ti.kernel
    def _observe_on_space(self) -> ti.f64:
        """``r.r``, or -1 once the recurrence has stopped. The one read of an iteration."""
        value = ti.cast(self._space_r2[None], ti.f64)
        if self._space_going[None] == 0:
            value = -1.0
        return value

    @ti.kernel
    def _advance_on_space(self, source: ti.template(), new_rho: ti.template(), check: ti.i32):
        """``beta = new_rho / rho``, then ``p = beta p + source``.

        With ``check`` a ``new_rho`` that is not positive and finite stops the recurrence.
        """
        rho = new_rho[None]
        if check == 1:
            valid = 0
            if finite_as(rho, self._reduce_dtype):  # noqa: SIM102
                if rho > 0.0:
                    valid = 1
            if valid == 0:
                self._space_going[None] = 0
        if self._space_going[None] == 1:
            self._space_beta[None] = rho / ti.max(self._space_rho[None], ti.f64(1e-300))
            self._space_rho[None] = rho
        ti.loop_config(block_dim=256)
        for I in ti.grouped(self.p):
            if self._space_going[None] == 1:
                beta = ti.cast(self._space_beta[None], self._update_dtype)
                self.p[I] = beta * self.p[I] + source[I]

    def _solve_on_device_space(self, b, x, r2, rho, r0, bnorm, rtol, atol, maxiter, precond=None):
        """The host recurrence of CG or PCG with its scalars in fields; see the class docstring.

        A breakdown clears ``_space_going``; the kernels then leave ``x``, ``r`` and ``p`` as
        they are, and the next observation reports it. So a bad ``r.z`` is seen one iteration
        later than on the host, with the same iterate and the same count.
        """
        space = self.space
        product = (self.r, self.r)
        joined = precond is not None and has_pointwise_apply(precond)
        source = self.r if precond is None else self.z
        new_rho = self._space_r2 if precond is None else self._space_new_rho
        self._start_on_space(rho)
        info, it = 1, 0
        while it < maxiter:
            if transfer_guard.iteration_started:
                transfer_guard.iteration_started()
            self.apply_A(self.Ap, self.p)
            space.dots_into((self._space_curvature,), ((self.p, self.Ap),))
            self._update_on_space(x)
            if joined:
                self.apply_precond(self.z, self.r)
                space.dots_into((self._space_r2, new_rho), (product, (self.r, self.z)))
            else:
                space.dots_into((self._space_r2,), (product,))
            r2_new = float(self._observe_on_space())
            if r2_new < 0.0:
                info = 2
                break
            it += 1
            if LinearSolverBase.stopping(r2_new**0.5, r0, bnorm, rtol, atol):
                self.recompute_residual(self.r, b, x)
                r2 = self.dot(self.r, self.r, _label="space:residual_replace")
                info = 0
                break

            if precond is not None and not joined:
                self.apply_precond(self.z, self.r)
                space.dots_into((new_rho,), ((self.r, self.z),))
            self._advance_on_space(source, new_rho, int(precond is not None))
            r2 = r2_new

            if self.residual_replace_period > 0 and (it % self.residual_replace_period == 0):
                if precond is not None and self._space_going[None] == 0:
                    info = 2
                    break
                self.recompute_residual(self.r, b, x)
                r2 = rho = self.dot(self.r, self.r, _label="space:residual_replace")
                if precond is not None:
                    self.apply_precond(self.z, self.r)
                    rho = self.dot(self.r, self.z, _label="space:rho_replace")
                    if not (0.0 < rho < float("inf")):
                        info = 2
                        break
                self._start_on_space(rho)
        else:
            if precond is not None and self._space_going[None] == 0:
                info = 2

        return info, it, (r2**0.5)

    def _solve_cg(self, b, x, rtol, atol, maxiter):
        self.recompute_residual(self.r, b, x)
        r2 = self.dot(self.r, self.r, _label="cg:r0_norm")
        r0 = r2**0.5
        bnorm = self.dot(b, b, _label="cg:b_norm") ** 0.5

        if LinearSolverBase.stopping(r0, r0, bnorm, rtol, atol):
            return 0, 0, r0

        self.copy(self.p, self.r)
        if self.fused and self.recurrence_backend == "device":
            self._init_cg_device(self._device_threshold(r0, bnorm, rtol, atol), r2, r2)
            return self._solve_device(b, x, maxiter)
        if self.space is not None and self.space.on_device:
            return self._solve_on_device_space(b, x, r2, r2, r0, bnorm, rtol, atol, maxiter)
        # The fused update sums r.r over every stored entry; a space needs its own dot.
        fused = self.fused and self.space is None
        info, it = 1, 0
        while it < maxiter:
            if transfer_guard.iteration_started:
                transfer_guard.iteration_started()
            self.apply_A(self.Ap, self.p)
            pAp = self.dot(self.p, self.Ap, _label="cg:(p.Ap)")
            if not (0.0 < pAp < float("inf")):
                info = 2
                break
            alpha = r2 / pAp
            if fused:
                self._update_x_r_and_r2(x, self.r, alpha, self.p, self.Ap, self.dot_acc)
                r2_new = float(self.dot_acc[None])
            else:
                self.update_x_r(x, self.r, alpha, self.p, self.Ap)
                r2_new = self.dot(self.r, self.r, _label="cg:r_norm")

            rnorm = r2_new**0.5
            it += 1
            if LinearSolverBase.stopping(rnorm, r0, bnorm, rtol, atol):
                self.recompute_residual(self.r, b, x)
                r2 = self.dot(self.r, self.r, _label="cg:residual_replace")
                info = 0
                break

            beta = r2_new / max(r2, 1e-300)
            self.xpay(self.p, beta, self.r)
            r2 = r2_new

            if self.residual_replace_period > 0 and (it % self.residual_replace_period == 0):
                self.recompute_residual(self.r, b, x)
                r2 = self.dot(self.r, self.r, _label="cg:residual_replace")

        return info, it, (r2**0.5)

    def _solve_pcg(self, b, x, rtol, atol, maxiter, precond: PreconditionerBase):
        # Fused ``apply_and_rz`` (z and r.z in one pass) only under "pairwise": it
        # reduces into one atomic scalar, which the two-phase mode avoids. It sums every
        # stored entry, so a space bypasses it.
        fused_rz = self.reduction_mode == "pairwise" and self.space is None

        def apply_precond_and_dot(z, r, label="pcg:rho") -> float:
            if fused_rz and precond.apply_and_rz(z, r, self.dot_acc):
                return float(self.dot_acc[None])
            self.apply_precond(z, r)
            return self.dot(r, z, _label=label)

        self.recompute_residual(self.r, b, x)
        r2 = self.dot(self.r, self.r, _label="pcg:r0_norm")
        r0 = r2**0.5
        bnorm = self.dot(b, b, _label="pcg:b_norm") ** 0.5

        if LinearSolverBase.stopping(r0, r0, bnorm, rtol, atol):
            return 0, 0, r0

        rho = apply_precond_and_dot(self.z, self.r, label="pcg:rho_init")
        if not (0.0 < rho < float("inf")):
            return 2, 0, r0

        self.copy(self.p, self.z)
        if self.fused and self.recurrence_backend == "device":
            self._init_cg_device(self._device_threshold(r0, bnorm, rtol, atol), r2, rho)
            return self._solve_device(b, x, maxiter, precond)
        if self.space is not None and self.space.on_device:
            return self._solve_on_device_space(
                b, x, r2, rho, r0, bnorm, rtol, atol, maxiter, precond
            )
        fused = self.fused and self.space is None
        info, it = 1, 0

        while it < maxiter:
            if transfer_guard.iteration_started:
                transfer_guard.iteration_started()
            self.apply_A(self.Ap, self.p)
            pAp = self.dot(self.p, self.Ap, _label="pcg:(p.Ap)")
            if not (0.0 < pAp < float("inf")):
                info = 2
                break

            alpha = rho / pAp
            if fused:
                self._update_x_r_and_r2(x, self.r, alpha, self.p, self.Ap, self.dot_acc)
                r2_new = float(self.dot_acc[None])
            else:
                self.update_x_r(x, self.r, alpha, self.p, self.Ap)
                r2_new = self.dot(self.r, self.r, _label="pcg:r_norm")

            rnorm = r2_new**0.5
            it += 1
            if LinearSolverBase.stopping(rnorm, r0, bnorm, rtol, atol):
                self.recompute_residual(self.r, b, x)
                r2 = self.dot(self.r, self.r, _label="pcg:residual_replace")
                info = 0
                break

            rho_new = apply_precond_and_dot(self.z, self.r, label="pcg:rho")
            # r.z <= 0 or inf = indefinite preconditioner; see lesson L20261108-4frg
            if not (0.0 < rho_new < float("inf")):
                info, r2 = 2, r2_new
                break

            beta = rho_new / max(rho, 1e-300)
            self.xpay(self.p, beta, self.z)

            rho = rho_new
            r2 = r2_new

            if self.residual_replace_period > 0 and (it % self.residual_replace_period == 0):
                self.recompute_residual(self.r, b, x)
                r2 = self.dot(self.r, self.r, _label="pcg:residual_replace")
                rho = apply_precond_and_dot(self.z, self.r, label="pcg:rho_replace")
                if not (0.0 < rho < float("inf")):
                    info = 2
                    break

        return info, it, (r2**0.5)

    @ti.kernel
    def _prepare_device_diagonal(self, diag: ti.template(), eps: ti.f64):
        self._pcg_invalid_diagonal[None] = 0
        for I in ti.grouped(diag):
            value = diag[I]
            if finite_as(value, ti.f64) and value > 0.0:
                self.z[I] = self.r[I] / ti.max(value, eps)
            else:
                self.z[I] = 0.0
                ti.atomic_max(self._pcg_invalid_diagonal[None], 1)

    @ti.kernel
    def _check_device_pcg_curvature(self):
        rho = self._pcg_rho[None]
        curvature = self.dot_acc[None]
        valid = (
            self._pcg_invalid_diagonal[None] == 0
            and finite_as(rho, ti.f64)
            and rho > 0.0
            and finite_as(curvature, ti.f64)
            and curvature > 0.0
        )
        if valid:
            valid = finite_as(rho / curvature, ti.f64)
        if not valid:
            self.dot_acc[None] = 0.0

    @ti.kernel
    def _update_device_pcg_iterate(self, x: ti.template(), curvature: ti.f64):
        alpha = self._pcg_rho[None] / curvature
        for I in ti.grouped(x):
            x[I] += alpha * self.p[I]
            self.r[I] -= alpha * self.Ap[I]

    @ti.kernel
    def _mark_bad_device_pcg_rho(self):
        r2 = self.dot_acc[None]
        rho = self._pcg_next_rho[None]
        # The sign of a positive squared norm can carry a breakdown while
        # preserving its magnitude and the existing host observation.
        if finite_as(r2, ti.f64) and r2 > 0.0 and (not finite_as(rho, ti.f64) or rho <= 0.0):
            self.dot_acc[None] = -r2

    @ti.kernel
    def _advance_device_pcg_direction(self, restart: ti.template()):
        rho = self._pcg_next_rho[None]
        beta = as_local(0.0, self.dtype)
        if ti.static(not restart):
            beta = rho / self._pcg_rho[None]
        for I in ti.grouped(self.p):
            if ti.static(restart):
                self.p[I] = self.z[I]
            else:
                self.p[I] = self.z[I] + beta * self.p[I]
        self._pcg_rho[None] = rho

    def _observe_device_pcg_residual(self, precond):
        precond.apply(self.z, self.r)
        self._dot_two_phase(self._pcg_next_rho, self.r, self.z)
        self._dot_to_acc(self.r, self.r)
        self._mark_bad_device_pcg_rho()
        r2 = float(self.dot_acc[None])
        return math.sqrt(abs(r2)), r2 < 0.0

    def _solve_device_diagonal_pcg(self, b, x, rtol, atol, maxiter, precond):
        self.recompute_residual(self.r, b, x)
        r0_squared = self.dot(self.r, self.r, _label="pcg:r0_norm")
        b_squared = self.dot(b, b, _label="pcg:b_norm")
        r0 = math.sqrt(r0_squared) if r0_squared >= 0.0 else math.nan
        bnorm = math.sqrt(b_squared) if b_squared >= 0.0 else math.nan
        if not math.isfinite(r0) or not math.isfinite(bnorm):
            return 2, 0, r0
        if self.stopping(r0, r0, bnorm, rtol, atol):
            return 0, 0, r0
        if maxiter <= 0:
            return 1, 0, r0

        self._prepare_device_diagonal(precond.diag, precond.eps)
        self._dot_two_phase(self._pcg_next_rho, self.r, self.z)
        self._advance_device_pcg_direction(True)
        rnorm = r0
        for iteration in range(1, maxiter + 1):
            if transfer_guard.iteration_started:
                transfer_guard.iteration_started()
            self.apply_A(self.Ap, self.p)
            self._dot_to_acc(self.p, self.Ap)
            self._check_device_pcg_curvature()
            curvature = float(self.dot_acc[None])
            if not (0.0 < curvature < math.inf):
                return 2, iteration - 1, rnorm

            self._update_device_pcg_iterate(x, curvature)
            rnorm, invalid_rho = self._observe_device_pcg_residual(precond)
            if not math.isfinite(rnorm):
                return 2, iteration, rnorm

            replace = self.stopping(rnorm, r0, bnorm, rtol, atol) or (
                self.residual_replace_period > 0 and iteration % self.residual_replace_period == 0
            )
            if replace:
                self.recompute_residual(self.r, b, x)
                rnorm, invalid_rho = self._observe_device_pcg_residual(precond)
                if self.stopping(rnorm, r0, bnorm, rtol, atol):
                    return 0, iteration, rnorm
            if invalid_rho or not math.isfinite(rnorm):
                return 2, iteration, rnorm
            self._advance_device_pcg_direction(replace)

        return 1, maxiter, rnorm

    def solve(
        self,
        b,
        x,
        rtol=1e-8,
        atol=1e-12,
        maxiter=500,
        precond: PreconditionerBase | None = None,
    ):
        """Solve ``A x = b`` from the given ``x``; see the class docstring for ``info``.

        Raises:
            DistributedReductionsUnsupported: with a space, ``precond`` is refused by
                :meth:`refuse_unqualified_preconditioner` on some rank (on every rank).
            CollectiveFailure: with a space on more than one rank, the ranks disagree on
                the solve's controls or one failed its admission (see :meth:`agree_solve`).
        """
        self._solve_started = True
        if self.space is not None:
            self.agree_solve(precond, rtol, atol, maxiter, fields={"b": b, "x": x})
        if self._A_apply is None:
            return -1, 0, float("nan")
        # With a space only exactly the identity takes plain CG: a subclass may change apply.
        if precond is None or (
            type(precond) is IdentityPreconditioner
            if self.space is not None
            else isinstance(precond, IdentityPreconditioner)
        ):
            self.set_preconditioner(None)
            self.finalize()
            return self._solve_cg(b, x, rtol, atol, maxiter)
        if self._device_diagonal_pcg:
            if (
                type(precond) is not DiagonalPreconditioner
                or precond.layout != self.layout
                or tuple(precond.diag.shape) != tuple(self.layout.dims)
                or precond.diag.dtype != ti.f64
                or not (0.0 < precond.eps < math.inf)
            ):
                raise ValueError("Device diagonal PCG requires a matching positive f64 diagonal")
            self.set_preconditioner(precond)
            return self._solve_device_diagonal_pcg(b, x, rtol, atol, maxiter, precond)
        else:
            # Lazily place z on a fresh FieldsBuilder: the construction-time one is finalized.
            if self.z is None:
                self.z = self.build_field("z")
                self.place_fields(self.z)
            self.finalize()
            self.set_preconditioner(precond)
            return self._solve_pcg(b, x, rtol, atol, maxiter, precond)
