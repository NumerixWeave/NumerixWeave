import math
import warnings
import zlib
from typing import Literal

import taichi as ti

from ..utils import transfer_guard
from ..utils.backend import resolve_reduce_dtype
from ..utils.collective import CollectiveSpace
from ..utils.reductions import finite_as, isnan_as
from ..utils.snode_trees import finalize_tree
from .base import (
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    PreconditionerBase,
    check_restart_capacity,
)

STEP_CONTINUE, STEP_REORTH, STEP_NONFINITE, STEP_HAPPY_BREAKDOWN, STEP_CONVERGED, STEP_SINGULAR = (
    range(6)
)
SINGLE_PASS, CHECK_REORTH, ADD_CORRECTION = range(3)


def _gmres_small_solve_backend(request: str, dtype) -> str:
    if request == "host":
        return "host"
    if request not in ("auto", "device"):
        raise ValueError(f"unknown small_solve_backend {request!r}")
    nw = getattr(ti, "nw", None)
    if nw is not None and hasattr(nw, "capabilities") and hasattr(nw, "supports"):
        arch = ti.lang.impl.current_cfg().arch
        if (
            arch in (ti.cpu, ti.cuda)
            # Version 8 fixes NaN propagation in givens_rotation (version 7 introduced it).
            and int(nw.capabilities().get("version", 0)) >= 8
            and nw.supports("solvers.givens_rotation", dtype=resolve_reduce_dtype(dtype), arch=arch)
        ):
            return "device"
    if request == "device":
        raise ValueError(
            "device GMRES requires capabilities version 8 and solvers.givens_rotation on CPU or CUDA"
        )
    return "host"


def _space_small_solve_request(solver, request: str, space, dtype) -> str:
    """Check a small-solve request for a solver built on a space; return the one to place.

    ``"auto"`` becomes ``"host"`` on every rank, whatever each rank's Taichi supports, so
    the ranks never resolve it differently. ``"device"`` is placed where this Taichi
    supports it; elsewhere the error of the serial solver is raised here on one rank, and
    on more than one it is kept on ``solver._deferred_error`` and raised on every rank at
    the next solve's agreement, with ``"host"`` placed meanwhile.

    Raises:
        ValueError: ``request`` is not ``"auto"``, ``"host"`` or ``"device"``, or
            ``"device"`` is unsupported and the space has one rank.
    """
    if request not in ("auto", "host", "device"):
        raise ValueError(f"unknown small_solve_backend {request!r}")
    if request != "device":
        return "host"
    try:
        return _gmres_small_solve_backend(request, dtype)
    except ValueError as exc:
        if space.provider.world_size() == 1:
            raise
        solver._deferred_error = exc
        return "host"


@ti.data_oriented
class GMRESSolver(LinearSolverBase):
    """Restarted left-preconditioned GMRES with a monolithic Krylov basis and block-MGS Arnoldi.

    With ``reorth=True``, ``reorth_policy="dgks"`` repeats the block pass if the norm
    falls below 70% of its incoming value. ``"always"`` repeats it on every step.
    GMRESSolverFused and GMRESSolverFusedV2 default to the unconditional second pass
    and restart 30, with host and auto small-solve backends respectively.

    Convergence is certified on the TRUE residual; ``solve`` returns
    ``(info, iters, rnorm)`` (0 converged, 1 maxiter, 2 breakdown/non-finite, -1 no operator).
    With ``small_solve_backend="device"`` (including automatic selection), a non-finite
    Givens coefficient or rotated diagonal causes immediate breakdown. With a finite
    residual estimate the host can reach back-substitution and count a singular pivot.

    Distributed use: with a ``space`` (a ``CollectiveSpace``) ``small_solve_backend="auto"``
    resolves to ``"host"`` on every rank; ``"device"`` is taken where this Taichi supports
    it. Every block Gram pass sums owned entries only and is reduced over the ranks before
    any kernel subtracts its coefficients, and so are the squared norms before and after
    the projection, so the reorthogonalization test ``||w_after|| < 0.7 ||w_before||``,
    the happy breakdown, the Givens QR, the estimated and true residual tests and every
    restart are taken from the same values on every rank. The device small solve makes the
    same collectives per column as the host one and its kernels read the summed values.
    Gram products and squared norms are formed in the reduction dtype (f64 on CPU and
    CUDA, also for f32 fields). Each solve starts with one agreement collective
    (``agree_solve``), which also compares the restart length, the reorthogonalization
    settings and the small solve. Where ownership matters only preconditioners that
    declare ``POINTWISE_APPLY`` are accepted, and on a space without ghosts those that
    declare ``COLLECTIVE_APPLY``, with ghosts only those that also declare
    ``EXCHANGES_GHOSTS``. The operator must refresh the halo entries of its input
    and complete the owned rows of its output on every call.
    ``GMRESSolverFused`` and ``GMRESSolverFusedV2`` take a space the same way; they differ
    from this class only in their defaults, and the solver class is part of the agreement.
    """

    ROUTES_COLLECTIVE_SPACE = True
    _transfer_guard_name = "gmres"
    _warn_large_restart = True

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        restart: int = 20,
        max_restart: int | None = None,
        use_mgs: bool = True,
        reorth: bool = False,  # off by default: doubles orthogonalization launches
        residual_replace_period: int = 0,
        name="GMRES",
        *,
        reductions=None,
        space=None,
        small_solve_backend: str = "auto",
        reorth_policy: Literal["dgks", "always"] = "dgks",
    ):
        # ``restart`` is the effective cycle length; ``max_restart`` the basis capacity
        # that escalate_restart() may grow it to without reallocating. The basis holds
        # ``max_restart + 1`` vectors of the layout's size; there is no fixed ceiling.
        restart, max_restart = check_restart_capacity(type(self).__name__, restart, max_restart)
        assert restart >= 2, "restart must be >= 2"
        assert max_restart >= restart, "max_restart must be >= restart"
        if reorth_policy not in ("dgks", "always"):
            raise ValueError(f"unknown reorth_policy {reorth_policy!r}")
        self.reorth_policy = reorth_policy
        if type(self).__dict__.get("ROUTES_COLLECTIVE_SPACE", False) and isinstance(
            space, CollectiveSpace
        ):
            small_solve_backend = _space_small_solve_request(
                self, small_solve_backend, space, dtype
            )

        # The effective restart determines cycle work. Spare capacity allows later escalation.
        if self._warn_large_restart and restart > 40:
            warnings.warn(
                f"GMRES restart={restart} is large and may cause timeouts. "
                "Larger bases need more memory and more orthogonalization work. "
                "Consider using restart=20 or restart=30.",
                UserWarning,
                stacklevel=2,
            )

        self.small_solve_backend = _gmres_small_solve_backend(small_solve_backend, dtype)
        # Coefficients applied to the basis (``1/beta``, ``1/h_next``, the correction ``y``)
        # are host or reduction-dtype numbers. Passed as Taichi's default float they would
        # round to f32 under ``default_fp=ti.f32`` and could overflow for f64 fields, so
        # those fields get f64 coefficients; every other combination keeps the default.
        default_fp = ti.lang.impl.get_runtime().default_fp
        self._wide_coeffs = dtype == ti.f64 and default_fp != ti.f64
        self._coeff_dtype = ti.f64 if self._wide_coeffs else float
        # A space reduces through the partial lanes only: its owned sums are folded into
        # lanes that the provider can then sum over the ranks.
        self._pairwise_lanes = reduction_mode == "pairwise" and space is None
        self._owned_sums = space is not None
        self.restart = restart
        self._base_restart = restart
        self._max_restart = max_restart
        self.use_mgs = use_mgs
        self.reorth = reorth
        self.residual_replace_period = residual_replace_period
        # Test seam: False uses the per-i _dot_V / _axpy_V MGS loop instead of block-MGS.
        self._block_mgs = True
        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
            space=space,
        )

    def allocate_workspace(self):
        self.w = self.build_field("w")
        self.r0 = self.build_field("r0")
        self.z0 = self.build_field("z0")
        self.v_tmp = self.build_field("v_tmp")

        # Scalar layouts: Vector.field so V.get_scalar_field(k) is a zero-copy view;
        # vector/matrix layouts: a (restart+1, *dims) field and copies.
        if self.layout.kind == "scalar":
            self.V = ti.Vector.field(self._max_restart + 1, dtype=self.dtype, name="V_basis")
            self.builder.dense(self.layout.axes(), self.layout.dims).place(self.V)
            self._V_uses_get_scalar_field = True
            if self.reorth_policy == "always":
                # Taichi specializes template operators on the field wrapper's identity.
                self._basis_views = tuple(
                    self.V.get_scalar_field(k) for k in range(self._max_restart + 1)
                )
        elif self.layout.kind == "vector":
            self.V = ti.Vector.field(self.layout.vec_dim, dtype=self.dtype, name="V_basis")
            v_dims = (self._max_restart + 1, *self.layout.dims)
            if self.layout.axes() == ti.i:
                v_axes = ti.ij
            elif self.layout.axes() == ti.ij:
                v_axes = ti.ijk
            elif self.layout.axes() == ti.ijk:
                v_axes = ti.ijkl
            self.builder.dense(v_axes, v_dims).place(self.V)
            self._V_uses_get_scalar_field = False
        elif self.layout.kind == "matrix":
            self.V = ti.Matrix.field(
                self.layout.mat_dim,
                self.layout.mat_dim,
                dtype=self.dtype,
                name="V_basis",
            )
            v_dims = (self._max_restart + 1, *self.layout.dims)
            if self.layout.axes() == ti.i:
                v_axes = ti.ij
            elif self.layout.axes() == ti.ij:
                v_axes = ti.ijk
            elif self.layout.axes() == ti.ijk:
                v_axes = ti.ijkl
            self.builder.dense(v_axes, v_dims).place(self.V)
            self._V_uses_get_scalar_field = False

        # Cross-rank sums of the Arnoldi coefficients stay in the reduction dtype.
        h_dtype = self.dtype if self.space is None else self._reduce_dtype
        self.h_device = ti.field(dtype=h_dtype, name="h_device")
        self.builder.dense(ti.i, self._max_restart + 1).place(self.h_device)
        if self.small_solve_backend == "device":
            n = self._max_restart
            self.H = ti.field(self._reduce_dtype)
            self.cs = ti.field(self._reduce_dtype)
            self.sn = ti.field(self._reduce_dtype)
            self.y = ti.field(self._reduce_dtype)
            self.g = ti.field(self._reduce_dtype)
            self._est_tol = ti.field(self._reduce_dtype)
            self._inv_h_next = ti.field(self._reduce_dtype)
            # The squared norm can exceed the range of an f32 Arnoldi coefficient.
            self._w_before_sq = ti.field(self._reduce_dtype)
            self._step_status = ti.field(ti.i32)
            self._backsolve_ok = ti.field(ti.i32)
            self.builder.dense(ti.ij, (n + 1, n)).place(self.H)
            self.builder.dense(ti.i, n).place(self.cs, self.sn, self.y)
            self.builder.dense(ti.i, n + 1).place(self.g)
            self.builder.place(
                self._est_tol,
                self._inv_h_next,
                self._w_before_sq,
                self._step_status,
                self._backsolve_ok,
            )
        elif self.reorth_policy == "always":
            # Both projections and the final squared norm travel in one host read.
            self._host_column = ti.field(self._reduce_dtype)
            self.builder.dense(ti.i, self._max_restart + 1).place(self._host_column)

        self.place_fields(self.w, self.r0, self.z0, self.v_tmp)
        self.fields = finalize_tree(self.builder)

    # Restart escalation: an outer driver (NewtonKrylov) widens the Krylov space up to
    # the allocated capacity to break a stagnated restarted GMRES.

    def can_escalate_restart(self) -> bool:
        """True if the effective restart can still grow toward ``_max_restart``."""
        return self.restart < self._max_restart

    def escalate_restart(self, factor: int = 2) -> int:
        """Grow the effective restart toward ``_max_restart`` and return it."""
        self.restart = min(max(self.restart * factor, self.restart + 1), self._max_restart)
        return self.restart

    def reset_effective_restart(self) -> None:
        """Restore the configured base restart."""
        self.restart = self._base_restart

    @ti.func
    def _get_V_val(self, k: ti.i32, I: ti.template()):
        """``V[I][k]`` (scalar layout) or ``V[k, I...]`` (vector/matrix layouts)."""
        if ti.static(self.layout.kind == "scalar"):
            return self.V[I][k]
        else:
            if ti.static(self.layout.ndim == 1):
                return self.V[k, I]
            elif ti.static(self.layout.ndim == 2):
                return self.V[k, I[0], I[1]]
            elif ti.static(self.layout.ndim == 3):
                return self.V[k, I[0], I[1], I[2]]
            return self.V[k, I]

    @ti.func
    def _set_V_val(self, k, I, value):
        if ti.static(self.layout.kind == "scalar"):
            self.V[I][k] = value
        elif ti.static(self.layout.ndim == 1):
            self.V[k, I[0]] = value
        elif ti.static(self.layout.ndim == 2):
            self.V[k, I[0], I[1]] = value
        else:
            self.V[k, I[0], I[1], I[2]] = value

    @ti.kernel
    def _copy_to_V(self, k: ti.i32, src: ti.template()):
        for I in ti.grouped(src):
            self._set_V_val(k, I, src[I])

    @ti.kernel
    def _copy_from_V(self, k: ti.i32, dst: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = self._get_V_val(k, I)

    def _scale_V(self, k: int, alpha: float):
        """``V[k] *= alpha``, with ``alpha`` no narrower than the basis dtype."""
        if self._wide_coeffs:
            self._scale_V_f64(k, alpha)
        else:
            self._scale_V_default(k, alpha)

    @ti.kernel
    def _scale_V_default(self, k: ti.i32, alpha: float):
        self._scale_V_by(k, alpha)

    @ti.kernel
    def _scale_V_f64(self, k: ti.i32, alpha: ti.f64):
        self._scale_V_by(k, alpha)

    @ti.func
    def _scale_V_by(self, k, alpha):
        for I in ti.grouped(self.w):
            if ti.static(self.layout.kind == "scalar"):
                self.V[I][k] *= alpha
            else:
                if ti.static(self.layout.ndim == 1):
                    self.V[k, I] *= alpha
                elif ti.static(self.layout.ndim == 2):
                    self.V[k, I[0], I[1]] *= alpha
                elif ti.static(self.layout.ndim == 3):
                    self.V[k, I[0], I[1], I[2]] *= alpha

    def _get_V_view(self, k: int):
        """``V[k]``: a zero-copy view (scalar layout) or a copy into ``v_tmp``."""
        if self._V_uses_get_scalar_field:
            if self.reorth_policy == "always":
                return self._basis_views[k]
            return self.V.get_scalar_field(k)
        else:
            self._copy_from_V(k, self.v_tmp)
            return self.v_tmp

    @ti.func
    def _calc_prod(self, k: ti.i32, w: ti.template(), I: ti.template()):
        """``V[:, k] : w`` at entry ``I``; on a space in the reduction dtype."""
        if ti.static(self._owned_sums):
            return self._calc_prod_wide(k, w, I)
        else:
            return self._calc_prod_operand(k, w, I)

    @ti.func
    def _calc_prod_wide(self, k: ti.i32, w: ti.template(), I: ti.template()):
        # Operands are cast before they are multiplied, as CollectiveSpace.dot does, so an
        # f32 product cannot overflow or round before the f64 accumulation.
        wide_v = ti.cast(self._get_V_val(k, I), self._reduce_dtype)
        wide_w = ti.cast(w[I], self._reduce_dtype)
        prod = ti.cast(0.0, self._reduce_dtype)
        if ti.static(self.layout.kind == "scalar"):
            prod = wide_v * wide_w
        elif ti.static(self.layout.kind == "vector"):
            prod = wide_v.dot(wide_w)
        elif ti.static(self.layout.kind == "matrix"):
            for p in ti.static(range(self.layout.mat_dim)):
                for q in ti.static(range(self.layout.mat_dim)):
                    prod += wide_v[p, q] * wide_w[p, q]
        return prod

    @ti.func
    def _calc_prod_operand(self, k: ti.i32, w: ti.template(), I: ti.template()) -> ti.f64:
        # ``prod`` holds products of basis entries: a bare ``0.0`` would round every
        # coefficient to default_fp, f32 under an f32 default even for f64 fields.
        val_v = self._get_V_val(k, I)
        prod = ti.cast(0.0, self._coeff_dtype)
        if ti.static(self.layout.kind == "scalar"):
            prod = val_v * w[I]
        elif ti.static(self.layout.kind == "vector"):
            prod = val_v.dot(w[I])
        elif ti.static(self.layout.kind == "matrix"):
            for p in ti.static(range(self.layout.mat_dim)):
                for q in ti.static(range(self.layout.mat_dim)):
                    prod += val_v[p, q] * w[I][p, q]
        return prod

    @ti.func
    def _owned_entry(self, I) -> ti.i32:
        """1 if entry ``I`` enters a reduction: every entry, or the owned ones with a space."""
        owned = 1
        if ti.static(self._owned_sums):
            owned = self.space._is_owned(I)
        return owned

    @ti.kernel
    def _dot_V_pairwise(self, k: ti.i32, w: ti.template()):
        self.dot_acc[None] = 0.0
        for I in ti.grouped(w):
            prod = self._calc_prod(k, w, I)
            ti.atomic_add(self.dot_acc[None], prod)

    # Two-phase form: parallel scatter into the padded partials bank.
    @ti.kernel
    def _dot_V_partials(self, k: ti.i32, w: ti.template()):
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        ti.loop_config(block_dim=256)
        for I in ti.grouped(w):
            if self._owned_entry(I):
                prod = self._calc_prod(k, w, I)
                ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], prod)

    def _dot_V(self, k: int, w):
        if self._pairwise_lanes:
            self._dot_V_pairwise(k, w)
        else:
            self._dot_V_partials(k, w)
            self._reduce_lane(self.dot_acc, self.dot_comp, 0)

        ti.sync()
        return self._global_dot_acc()

    def _global_dot_acc(self) -> float:
        """``dot_acc``, this rank's share, summed over the ranks and read once."""
        if self._device_sums:
            self._sum_over_ranks(self.dot_acc)
        value = float(self.dot_acc[None])
        if self._distributed and not self._device_sums:
            (value,) = self.reductions.sum_floats((value,))
        return value

    def _axpy_V(self, k: int, alpha: float, dst):
        """``dst += alpha V[k]``, with ``alpha`` no narrower than the basis dtype."""
        if self._wide_coeffs:
            self._axpy_V_f64(k, alpha, dst)
        else:
            self._axpy_V_default(k, alpha, dst)

    @ti.kernel
    def _axpy_V_default(self, k: ti.i32, alpha: float, dst: ti.template()):
        for I in ti.grouped(dst):
            val_v = self._get_V_val(k, I)
            dst[I] += alpha * val_v

    @ti.kernel
    def _axpy_V_f64(self, k: ti.i32, alpha: ti.f64, dst: ti.template()):
        for I in ti.grouped(dst):
            val_v = self._get_V_val(k, I)
            dst[I] += alpha * val_v

    # Each block-MGS pass uses one block dot and one block axpy. With reorth enabled,
    # always repeats the pass, while DGKS repeats it when ||w_after|| < 0.7 ||w_before||.
    # Loop scalars are runtime ints, never ti.template(): see lesson L034

    def _partials_lanes_needed(self) -> int:
        """Reserve lanes for the Arnoldi coefficients and the incoming squared norm."""
        return max(2, self._max_restart + 2)

    @ti.kernel
    def _arnoldi_block_dot_atomic(self, j: int, w: ti.template()):
        """``h_device[i] = V[:, i] . w`` for ``i <= j`` via atomics (``"pairwise"`` only).

        The ``j+1`` adjacent targets share one or two cache lines, so threads contend on CPU.
        """
        for i in range(j + 1):
            self.h_device[i] = 0.0
        for I in ti.grouped(w):
            for i in range(j + 1):
                prod = self._calc_prod(i, w, I)
                ti.atomic_add(self.h_device[i], prod)

    @ti.kernel
    def _arnoldi_block_dot_partials(self, j: int, w: ti.template()):
        """Two-phase block dot: coefficient ``i`` scatters into partials lane ``i``."""
        for i, c in ti.ndrange(j + 1, ti.static(self._num_partials)):
            self.acc_partials[i, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(w):
            if self._owned_entry(I):
                col = self._partial_slot(self._lin_index(I))
                for i in range(j + 1):
                    prod = self._calc_prod(i, w, I)
                    ti.atomic_add(self.acc_partials[i, col], prod)

    def _arnoldi_block_dot(self, j: int, w):
        """``h_device[i] = (V[:, i] · w)`` for ``i`` in ``[0, j]``, this rank's share.

        With more than one rank the caller sums the lanes over the ranks
        (:meth:`_sum_lanes_over_ranks`) before any kernel reads them.
        """
        if self._pairwise_lanes:
            self._arnoldi_block_dot_atomic(j, w)
        else:
            self._arnoldi_block_dot_partials(j, w)
            self._reduce_lanes_into(self.h_device, j + 1)

    def _sum_lanes_over_ranks(self, lanes: int) -> None:
        """Sum the first ``lanes`` entries of ``h_device`` over the ranks, in place."""
        if self._distributed:
            self.reductions.reduce_lanes(self.h_device, lanes, "sum")

    @ti.kernel
    def _arnoldi_block_axpy(self, j: int, w: ti.template()):
        """``w -= sum_{i <= j} h_device[i] V[:, i]``; entries above ``j`` are stale and unread."""
        for I in ti.grouped(w):
            for i in range(j + 1):
                val_v = self._get_V_val(i, I)
                w[I] -= self.h_device[i] * val_v

    @ti.kernel
    def _init_cycle_and_seed_V0(self, beta: ti.f64, inv_beta: ti.f64, est_tol: ti.f64):
        self._est_tol[None] = est_tol
        for i in self.g:
            self.g[i] = 0
        self.g[0] = beta
        for I in ti.grouped(self.z0):
            self._set_V_val(0, I, self.z0[I] * ti.cast(inv_beta, self._coeff_dtype))

    @ti.func
    def _norm_term(self, value):
        """Squared magnitude of one entry; on a space in the reduction dtype."""
        if ti.static(self._owned_sums):
            return self._norm_term_wide(value)
        else:
            return self._norm_term_operand(value)

    @ti.func
    def _norm_term_wide(self, value):
        wide = ti.cast(value, self._reduce_dtype)
        total = ti.cast(0.0, self._reduce_dtype)
        if ti.static(self.layout.kind == "scalar"):
            total = wide * wide
        elif ti.static(self.layout.kind == "vector"):
            for p in ti.static(range(self.layout.vec_dim)):
                total += wide[p] * wide[p]
        else:
            for p, q in ti.static(ti.ndrange(self.layout.mat_dim, self.layout.mat_dim)):
                total += wide[p, q] * wide[p, q]
        return total

    @ti.func
    def _norm_term_operand(self, value):
        total = ti.cast(0.0, self._coeff_dtype)  # not default_fp: see _calc_prod_operand
        if ti.static(self.layout.kind == "scalar"):
            total = value * value
        elif ti.static(self.layout.kind == "vector"):
            for p in ti.static(range(self.layout.vec_dim)):
                total += value[p] * value[p]
        else:
            for p, q in ti.static(ti.ndrange(self.layout.mat_dim, self.layout.mat_dim)):
                total += value[p, q] * value[p, q]
        return total

    @ti.kernel
    def _arnoldi_block_dot_with_norm(self, j: ti.i32):
        """Produce the first-pass coefficients and ``||w||^2`` of this rank, nothing else.

        Partial lanes ``0..j`` take ``V[:, i] . w`` and lane ``j + 1`` the incoming squared
        norm; ``"pairwise"`` writes ``h_device`` and ``_w_before_sq`` instead. No kernel
        here consumes them, so the lanes can be summed over the ranks before the
        projection and the reorthogonalization test read them.
        """
        if ti.static(self._pairwise_lanes):
            self._w_before_sq[None] = 0
            for i in range(j + 1):
                self.h_device[i] = 0
        else:
            for i, c in ti.ndrange(j + 2, ti.static(self._num_partials)):
                self.acc_partials[i, c * ti.static(self._partial_stride)] = 0
        for I in ti.grouped(self.w):
            if self._owned_entry(I):
                slot = self._partial_slot(self._lin_index(I))
                for i in range(j + 1):
                    prod = self._calc_prod(i, self.w, I)
                    if ti.static(self._pairwise_lanes):
                        ti.atomic_add(self.h_device[i], prod)
                    else:
                        ti.atomic_add(self.acc_partials[i, slot], prod)
                sq = self._norm_term(self.w[I])
                if ti.static(self._pairwise_lanes):
                    ti.atomic_add(self._w_before_sq[None], sq)
                else:
                    ti.atomic_add(self.acc_partials[j + 1, slot], sq)

    @ti.kernel
    def _arnoldi_block_axpy_and_reorth_dot(self, j: ti.i32):
        """Save the first projection and gather the second from the updated vector.

        Consumes ``h_device`` as the complete first-pass coefficients: with more than one
        rank they are summed over the ranks before this launch. The second-pass
        coefficients it produces are this rank's share.
        """
        for i in range(j + 1):
            if ti.static(self.small_solve_backend == "host"):
                self._host_column[i] = self.h_device[i]
            else:
                self.H[i, j] = self.h_device[i]
            self.h_device[i] = 0
        if ti.static(not self._pairwise_lanes):
            for i, c in ti.ndrange(j + 1, ti.static(self._num_partials)):
                self.acc_partials[i, c * ti.static(self._partial_stride)] = 0
        for I in ti.grouped(self.w):
            value = self.w[I]
            for i in range(j + 1):
                coeff = ti.cast(0, self.dtype)
                if ti.static(self.small_solve_backend == "host"):
                    coeff = self._host_column[i]
                else:
                    coeff = self.H[i, j]
                value -= ti.cast(coeff, self.dtype) * self._get_V_val(i, I)
            self.w[I] = value
            if self._owned_entry(I):
                for i in range(j + 1):
                    prod = self._calc_prod(i, self.w, I)
                    if ti.static(self._pairwise_lanes):
                        ti.atomic_add(self.h_device[i], prod)
                    else:
                        slot = self._partial_slot(self._lin_index(I))
                        ti.atomic_add(self.acc_partials[i, slot], prod)

    def _project_twice(self, j):
        self._arnoldi_block_dot(j, self.w)
        self._sum_lanes_over_ranks(j + 1)
        self._arnoldi_block_axpy_and_reorth_dot(j)
        if not self._pairwise_lanes:
            self._reduce_lanes_into(self.h_device, j + 1)
        self._sum_lanes_over_ranks(j + 1)

    @ti.func
    def _subtract_projection_and_sum_squares(self, j):
        """``w -= sum_i h_device[i] V[:, i]`` on every entry, then this rank's ``||w||^2``."""
        if ti.static(self._pairwise_lanes):
            self.dot_acc[None] = 0
        else:
            for c in range(ti.static(self._num_partials)):
                self.acc_partials[0, c * ti.static(self._partial_stride)] = 0
        for I in ti.grouped(self.w):
            value = self.w[I]
            for i in range(j + 1):
                value -= self.h_device[i] * self._get_V_val(i, I)
            self.w[I] = value
            if self._owned_entry(I):
                sq = self._norm_term(value)
                if ti.static(self._pairwise_lanes):
                    ti.atomic_add(self.dot_acc[None], sq)
                else:
                    ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], sq)

    @ti.kernel
    def _arnoldi_block_axpy_and_norm(self, j: ti.i32):
        self._subtract_projection_and_sum_squares(j)

    @ti.kernel
    def _finish_host_column(self, j: ti.i32):
        """Subtract the second projection and pack the column for one host read.

        Entries ``0..j`` become the sum of both projections, which must each be complete
        (summed over the ranks) before they are consumed; entry ``j + 1`` is this rank's
        squared norm of the result, which the caller sums over the ranks.
        """
        self._subtract_projection_and_sum_squares(j)
        if ti.static(not self._pairwise_lanes):
            self._fold_lane_into(self.dot_acc, self.dot_comp, 0, j)
        self._host_column[j + 1] = self.dot_acc[None]
        for i in range(j + 1):
            self._host_column[i] += self.h_device[i]

    @ti.kernel
    def _store_host_column_norm(self, j: ti.i32):
        self._host_column[j + 1] = self.dot_acc[None]

    @ti.kernel
    def _finish_arnoldi_step(self, j: ti.i32, pass_kind: ti.i32) -> ti.i32:
        return self._finish_column(j, pass_kind)

    @ti.kernel
    def _finish_reorthogonalized_step(self, j: ti.i32) -> ti.i32:
        self._subtract_projection_and_sum_squares(j)
        return self._finish_column(j, ADD_CORRECTION)

    @ti.func
    def _finish_column(self, j, pass_kind):
        """Device small solve of one Arnoldi column: DGKS test, Givens QR and status.

        Serially it folds this rank's squared norms from the partial lanes. On a space the
        caller has already summed them over the ranks: ``dot_acc`` holds ``||w_after||^2``
        and, for ``CHECK_REORTH``, ``h_device[j + 1]`` holds ``||w_before||^2``, next to
        the summed coefficients ``h_device[0..j]``. Every branch below then reads the same
        numbers on every rank, so every rank takes the same status, and the Hessenberg
        column, rotations and ``g`` that ``_back_solve_and_accumulate`` later solves are
        the same on every rank. With ``STEP_REORTH`` the second-pass coefficients are
        gathered here from owned entries; the caller sums them before they are consumed.
        """
        w_before_sq = ti.cast(0, self._reduce_dtype)
        if ti.static(self._owned_sums):
            if pass_kind == CHECK_REORTH:
                w_before_sq = ti.cast(self.h_device[j + 1], self._reduce_dtype)
        else:
            if ti.static(not self._pairwise_lanes):
                if pass_kind == CHECK_REORTH:
                    self._fold_lane_into(self._w_before_sq, self.dot_comp, j + 1, j)
                self._fold_lane_into(self.dot_acc, self.dot_comp, 0, j)
            w_before_sq = self._w_before_sq[None]
        h_next = ti.sqrt(self.dot_acc[None])
        ok = finite_as(h_next, self._reduce_dtype)
        self.H[j + 1, j] = h_next
        ti.loop_config(serialize=True)
        for i in range(j + 1):
            h = ti.cast(self.h_device[i], self._reduce_dtype)
            if pass_kind == ADD_CORRECTION:
                h += self.H[i, j]
            self.H[i, j] = h
            ok = ok and finite_as(h, self._reduce_dtype)
        status = STEP_NONFINITE
        if ok:
            status = STEP_CONTINUE
            if pass_kind == CHECK_REORTH and h_next < ti.f64(0.7) * ti.sqrt(w_before_sq):
                status = STEP_REORTH
                if ti.static(self._pairwise_lanes):
                    for i in range(j + 1):
                        self.h_device[i] = 0
                else:
                    for i, c in ti.ndrange(j + 1, ti.static(self._num_partials)):
                        self.acc_partials[i, c * ti.static(self._partial_stride)] = 0
            if status != STEP_REORTH:
                for i in range(j):
                    a, b = self.H[i, j], self.H[i + 1, j]
                    self.H[i, j] = self.cs[i] * a + self.sn[i] * b
                    self.H[i + 1, j] = -self.sn[i] * a + self.cs[i] * b
                a = self.H[j, j]
                if finite_as(a, self._reduce_dtype):
                    c, s, r = ti.nw.solvers.givens_rotation(a, h_next)
                    self.cs[j], self.sn[j] = c, s
                    self.H[j, j], self.H[j + 1, j] = r, 0
                    gj = self.g[j]
                    self.g[j], self.g[j + 1] = c * gj, -s * gj
                    if not (
                        finite_as(c, self._reduce_dtype)
                        and finite_as(s, self._reduce_dtype)
                        and finite_as(r, self._reduce_dtype)
                        and finite_as(self.g[j], self._reduce_dtype)
                        and finite_as(self.g[j + 1], self._reduce_dtype)
                    ):
                        status = STEP_NONFINITE
                    elif h_next == 0:
                        status = STEP_HAPPY_BREAKDOWN
                    else:
                        self._inv_h_next[None] = 1 / h_next
                        if not finite_as(self._inv_h_next[None], self._reduce_dtype):
                            status = STEP_NONFINITE
                        elif abs(self.g[j + 1]) <= self._est_tol[None]:
                            status = STEP_CONVERGED
                elif h_next == 0 or not isnan_as(a, self._reduce_dtype):
                    # A zero sine leaves the estimate at zero. The non-finite
                    # diagonal then fails the candidate's triangular solve.
                    status = STEP_SINGULAR
                else:
                    status = STEP_NONFINITE
        self._step_status[None] = status
        for I in ti.grouped(self.w):
            if (
                self._step_status[None] == STEP_CONTINUE
                or self._step_status[None] == STEP_CONVERGED
            ):
                inv_h_next = ti.cast(self._inv_h_next[None], self._coeff_dtype)
                self._set_V_val(j + 1, I, self.w[I] * inv_h_next)
            elif (
                ti.static(self.reorth)
                and self._step_status[None] == STEP_REORTH
                and self._owned_entry(I)
            ):
                for i in range(j + 1):
                    prod = self._calc_prod(i, self.w, I)
                    if ti.static(self._pairwise_lanes):
                        ti.atomic_add(self.h_device[i], prod)
                    else:
                        slot = self._partial_slot(self._lin_index(I))
                        ti.atomic_add(self.acc_partials[i, slot], prod)
        return self._step_status[None]

    @ti.func
    def _back_solve_device(self, k):
        scale = ti.cast(0, self._reduce_dtype)
        ok = 1
        for i in range(k):
            ok = ok and finite_as(self.g[i], self._reduce_dtype)
            for col in range(i, k):
                h = self.H[i, col]
                if finite_as(h, self._reduce_dtype):
                    scale = ti.max(scale, abs(h))
                else:
                    ok = 0
        eps = ti.static(1.1920928955078125e-7 if self.dtype == ti.f32 else 2.220446049250313e-16)
        tol = 64 * eps * ti.max(scale, ti.f64(1e-300))
        if ok:
            for offset in range(k):
                row = k - 1 - offset
                pivot = self.H[row, row]
                if abs(pivot) <= tol:
                    ok = 0
                    break
                value = self.g[row]
                for col in range(row + 1, k):
                    value -= self.H[row, col] * self.y[col]
                self.y[row] = value / pivot
                if not finite_as(self.y[row], self._reduce_dtype):
                    ok = 0
                    break
        if not ok:
            for i in range(k):
                self.y[i] = 0
        self._backsolve_ok[None] = ok

    @ti.kernel
    def _back_solve_and_accumulate(self, k: ti.i32, x: ti.template()) -> ti.i32:
        """Solve the rotated small system and add the correction to ``x``; 1 on success.

        It reads only ``H`` and ``g``, which on a space ``_finish_column`` built from
        values summed over the ranks, so the pivot test and the result agree on every rank.
        """
        # Enclose substitution in a serial task so dependent rows stay ordered.
        ti.loop_config(serialize=True)
        for _ in range(1):
            self._back_solve_device(k)
        for I in ti.grouped(x):
            if self._backsolve_ok[None]:
                value = x[I]
                for i in range(k):
                    if self.y[i] != 0:
                        value += ti.cast(self.y[i], self._coeff_dtype) * self._get_V_val(i, I)
                x[I] = value
        return self._backsolve_ok[None]

    def _h_device_to_H_column(self, j: int, H: list[list[float]]) -> None:
        """Copy ``h_device[0..j]`` into ``H[:, j]`` with one host transfer."""
        h_vals = self.h_device.to_numpy()
        for i in range(j + 1):
            H[i][j] = float(h_vals[i])

    def orthonormalize_block_mgs(self, j: int, H: list[list[float]]) -> float:
        """Block-MGS Arnoldi step; returns ``||w||`` after orthogonalization.

        With ``reorth`` the block pass repeats unconditionally for ``always``, or when
        ``||w_after|| < 0.7 ||w_before||``; without it this is classical GS, which
        loses orthogonality on ill-conditioned operators.
        """
        if self.reorth and self.reorth_policy == "always":
            self._project_twice(j)
            self._finish_host_column(j)
            if self._device_sums:
                self._sum_over_ranks(self.dot_acc)
                self._store_host_column_norm(j)
            column = self._host_column.to_numpy()
            for i in range(j + 1):
                H[i][j] = float(column[i])
            h_next_sq = float(column[j + 1])
            if self._distributed and not self._device_sums:
                (h_next_sq,) = self.reductions.sum_floats((h_next_sq,))
            return h_next_sq**0.5
        if self.space is not None:
            return self._orthonormalize_on_space(j, H)

        w_before = self.norm2(self.w)
        self._arnoldi_block_dot(j, self.w)
        self._arnoldi_block_axpy(j, self.w)
        self._h_device_to_H_column(j, H)
        h_next = self.norm2(self.w)

        # w_before == 0 is the trivial candidate (happy breakdown downstream).
        _alpha = 0.7
        if self.reorth and w_before > 0.0 and h_next < _alpha * w_before:
            self._arnoldi_block_dot(j, self.w)
            self._arnoldi_block_axpy(j, self.w)
            # Fold the correction into H[:, j].
            h_corr = self.h_device.to_numpy()
            for i in range(j + 1):
                H[i][j] += float(h_corr[i])
            h_next = self.norm2(self.w)

        return h_next

    def _orthonormalize_on_space(self, j: int, H: list[list[float]]) -> float:
        """Block CGS Arnoldi step on a space, with the DGKS test on reduced norms.

        One pass produces this rank's coefficients and, with ``reorth``, its incoming
        ``||w||^2`` in the same lanes; the lanes are summed over the ranks before the
        projection is subtracted. The squared norm after it is summed too, so the test
        ``||w_after|| < 0.7 ||w_before||`` reads the same two numbers on every rank and
        every rank takes the second projection, or none does.
        """
        if self.reorth:
            self._arnoldi_block_dot_with_norm(j)
            lanes = j + 2
            self._reduce_lanes_into(self.h_device, lanes)
        else:
            lanes = j + 1
            self._arnoldi_block_dot(j, self.w)
        self._sum_lanes_over_ranks(lanes)
        first = self.h_device.to_numpy()
        for i in range(j + 1):
            H[i][j] = float(first[i])
        h_next = self._project_and_norm(j)
        if not self.reorth:
            return h_next
        w_before = float(first[j + 1]) ** 0.5
        # w_before == 0 is the trivial candidate (happy breakdown downstream).
        if w_before > 0.0 and h_next < 0.7 * w_before:
            self._arnoldi_block_dot(j, self.w)
            self._sum_lanes_over_ranks(j + 1)
            correction = self.h_device.to_numpy()
            for i in range(j + 1):
                H[i][j] += float(correction[i])
            h_next = self._project_and_norm(j)
        return h_next

    def _project_and_norm(self, j: int) -> float:
        """Subtract the complete coefficients in ``h_device`` from ``w``; return ``||w||``."""
        self._arnoldi_block_axpy_and_norm(j)
        return self._summed_norm_sq() ** 0.5

    def _summed_norm_sq(self) -> float:
        """Fold this rank's squared norm from partial lane 0 and sum it over the ranks."""
        self._reduce_lane(self.dot_acc, self.dot_comp, 0)
        return self._global_dot_acc()

    def _sum_norm_sq_in_place(self) -> None:
        """:meth:`_summed_norm_sq` left in ``dot_acc`` for the kernel that reads it next."""
        self._reduce_lane(self.dot_acc, self.dot_comp, 0)
        self._sum_over_ranks(self.dot_acc)

    def _device_column_on_space(self, j: int) -> int:
        """One Arnoldi column of the device small solve on a space; returns its status.

        Makes the collectives of the host small solve, in the same order: the first-pass
        coefficients (with DGKS also ``||w_before||^2`` in lane ``j + 1``) or, with the
        ``always`` policy, both projections are summed over the ranks before a kernel
        subtracts them, and ``||w_after||^2`` is summed in ``dot_acc`` before
        ``_finish_arnoldi_step`` reads it. A ``STEP_REORTH`` status therefore comes out the
        same on every rank, and so does the second pass that follows it. Where the provider
        reduces on the device, that status is all the host reads of a column.
        """
        if self.reorth and self.reorth_policy == "always":
            self._project_twice(j)
            pass_kind = ADD_CORRECTION
        elif self.reorth:
            self._arnoldi_block_dot_with_norm(j)
            self._reduce_lanes_into(self.h_device, j + 2)
            self._sum_lanes_over_ranks(j + 2)
            pass_kind = CHECK_REORTH
        else:
            self._arnoldi_block_dot(j, self.w)
            self._sum_lanes_over_ranks(j + 1)
            pass_kind = SINGLE_PASS
        self._arnoldi_block_axpy_and_norm(j)
        self._sum_norm_sq_in_place()
        status = self._finish_arnoldi_step(j, pass_kind)
        if status == STEP_REORTH:
            self._reduce_lanes_into(self.h_device, j + 1)
            self._sum_lanes_over_ranks(j + 1)
            self._arnoldi_block_axpy_and_norm(j)
            self._sum_norm_sq_in_place()
            status = self._finish_arnoldi_step(j, ADD_CORRECTION)
        return status

    def orthonormalize_mgs(self, j: int, H: list[list[float]]) -> float:
        for i in range(j + 1):
            hij = self._dot_V(i, self.w)
            H[i][j] = hij
            self._axpy_V(i, -hij, self.w)

        h_next = self.norm2(self.w)
        if self.reorth and h_next > 0:
            for i in range(j + 1):
                corr = self._dot_V(i, self.w)
                H[i][j] += corr
                self._axpy_V(i, -corr, self.w)
            h_next = self.norm2(self.w)
        return h_next

    def orthonormalize(self, j: int, H: list[list[float]]) -> float:
        if self._block_mgs:
            return self.orthonormalize_block_mgs(j, H)
        return self.orthonormalize_mgs(j, H)

    def accumulate_solution(self, x, y_host: list[float]):
        """``x += sum_i y[i] V[i]``; every nonzero coefficient is applied, however small."""
        for i, yi in enumerate(y_host):
            if yi != 0.0:
                self._axpy_V(i, yi, x)

    @staticmethod
    def apply_givens_to_column(H_col: list[float], cs: list[float], sn: list[float], j: int):
        for i in range(j):
            temp = cs[i] * H_col[i] + sn[i] * H_col[i + 1]
            H_col[i + 1] = -sn[i] * H_col[i] + cs[i] * H_col[i + 1]
            H_col[i] = temp

    @staticmethod
    def generate_givens(a: float, b: float):
        if b == 0.0:
            return 1.0, 0.0
        if abs(b) > abs(a):
            t = a / b
            sn = 1.0 / (1.0 + t * t) ** 0.5
            cs = sn * t
        else:
            t = b / a
            cs = 1.0 / (1.0 + t * t) ** 0.5
            sn = cs * t
        return cs, sn

    @staticmethod
    def apply_new_givens(
        H_col: list[float], cs: list[float], sn: list[float], j: int, g: list[float]
    ):
        cs_j, sn_j = GMRESSolver.generate_givens(H_col[j], H_col[j + 1])
        cs.append(cs_j)
        sn.append(sn_j)

        temp = cs_j * H_col[j] + sn_j * H_col[j + 1]
        H_col[j + 1] = -sn_j * H_col[j] + cs_j * H_col[j + 1]
        H_col[j] = temp

        g_j = cs_j * g[j] + sn_j * g[j + 1]
        g[j + 1] = -sn_j * g[j] + cs_j * g[j + 1]
        g[j] = g_j

    @staticmethod
    def back_solve(
        H: list[list[float]],
        g: list[float],
        m: int,
        pivot_rtol: float = 64.0 * 2.220446049250313e-16,
    ) -> list[float]:
        """Back-substitute the rotated triangular system, keeping pivot signs.

        A numerically singular factor raises ``ArithmeticError`` instead of being
        floored. see lesson L315
        """
        y = [0.0] * m
        entries = [H[i][j] for i in range(m) for j in range(i, m)]
        if not all(math.isfinite(value) for value in (*entries, *g[:m])):
            raise ArithmeticError("GMRES upper-triangular data are non-finite")
        h_scale = max((abs(value) for value in entries), default=0.0)
        pivot_tol = float(pivot_rtol) * max(h_scale, 1.0e-300)
        for k in range(m - 1, -1, -1):
            s = g[k]
            for i in range(k + 1, m):
                s -= H[k][i] * y[i]
            pivot = H[k][k]
            if not math.isfinite(pivot) or abs(pivot) <= pivot_tol:
                raise ArithmeticError(
                    "GMRES upper-triangular factor is singular at "
                    f"row {k}: pivot={pivot!r}, tolerance={pivot_tol!r}"
                )
            y[k] = s / pivot
            if not math.isfinite(y[k]):
                raise ArithmeticError(f"GMRES correction is non-finite at row {k}")
        return y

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
                :meth:`refuse_unqualified_preconditioner` on some rank (raised on every
                rank).
            CollectiveFailure: with a space on more than one rank, the ranks disagree on
                the solve's controls (the small-solve backend included) or one failed its
                admission, such as a device small solve its Taichi does not support (see
                :meth:`agree_solve`).
        """
        self._begin_gmres_diagnostics()
        if self.space is not None:
            self.agree_solve(precond, rtol, atol, maxiter, fields={"b": b, "x": x})
        if self._A_apply is None:
            return self._finish_gmres(-1, 0, float("nan"))

        self.finalize()
        precond = precond or IdentityPreconditioner()
        self.set_preconditioner(precond)
        # Arnoldi runs on the preconditioned residual; success is certified on the true one.
        self._count_gmres_work("true_residual_verification_applications")
        self.recompute_residual(self.r0, b, x)
        initial_true_rnorm = self.norm2(self.r0)
        bnorm = self.norm2(b)
        self.last_solve_diagnostics["initial_true_residual"] = float(initial_true_rnorm)
        valid_inputs = all(
            math.isfinite(value) and value >= 0.0
            for value in (initial_true_rnorm, bnorm, rtol, atol)
        )
        if not valid_inputs:
            return self._finish_gmres(2, 0, initial_true_rnorm)
        threshold, _ = self.stopping_threshold(initial_true_rnorm, bnorm, rtol, atol)
        self.last_solve_diagnostics["acceptance_threshold"] = float(threshold)
        if not math.isfinite(threshold) or threshold < 0.0:
            return self._finish_gmres(2, 0, initial_true_rnorm)

        if LinearSolverBase.stopping(initial_true_rnorm, initial_true_rnorm, bnorm, rtol, atol):
            return self._finish_gmres(0, 0, initial_true_rnorm)

        self.apply_precond(self.z0, self.r0)
        beta = self.norm2(self.z0)
        # The Arnoldi estimate |g[j+1]| is in the PRECONDITIONED norm while atol targets
        # the true residual; precond_scale converts the trigger (1.0 without a
        # preconditioner). Comparing them directly tripped a costly true-residual
        # verification and restart on every iteration when ||M^-1|| is far from 1.
        precond_scale = (
            beta / initial_true_rnorm if initial_true_rnorm > 0.0 and math.isfinite(beta) else 1.0
        )
        estimate_atol = atol * precond_scale
        if not math.isfinite(beta) or beta <= 0.0:
            return self._finish_gmres(2, 0, initial_true_rnorm)

        if self.small_solve_backend == "device" and self._block_mgs:
            return self._solve_device(
                b, x, initial_true_rnorm, bnorm, beta, estimate_atol, rtol, atol, maxiter
            )
        return self._solve_host(
            b, x, initial_true_rnorm, bnorm, beta, estimate_atol, rtol, atol, maxiter
        )

    def solve_signature_extras(self) -> tuple[tuple[str, float], ...]:
        """The restart length, the orthogonalization settings and the small solve: they
        decide how many collectives each Arnoldi column and cycle makes.

        The reorthogonalization policy counts only where it is read (``reorth`` with
        block Gram-Schmidt), and so does the small solve (the device one runs only with
        block Gram-Schmidt). Both small solves make the same collectives per column, but
        they round the Givens QR differently and so may stop at different columns.
        """
        policy = self.reorth and self._block_mgs
        small_solve = self.small_solve_backend if self._block_mgs else "host"
        return (
            ("restart", float(self.restart)),
            ("reorth", float(self.reorth)),
            ("reorth_policy", float(zlib.crc32(self.reorth_policy.encode())) if policy else 0.0),
            ("block MGS", float(self._block_mgs)),
            ("small_solve_backend", float(zlib.crc32(small_solve.encode()))),
        )

    def solve_reduction_mode(self) -> str:
        """On a space every reduction uses the partial lanes, whatever ``reduction_mode``."""
        return "kahan" if self.space is not None else self.reduction_mode

    def _solve_host(
        self, b, x, initial_true_rnorm, bnorm, beta, estimate_atol, rtol, atol, maxiter
    ):
        pivot_rtol = (
            64.0 * 1.1920928955078125e-7 if self.dtype == ti.f32 else 64.0 * 2.220446049250313e-16
        )

        self._copy_to_V(0, self.z0)
        self._scale_V(0, 1.0 / beta)

        total_iters = 0
        info = 1
        final_rnorm = initial_true_rnorm

        while total_iters < maxiter:
            m = min(self.restart, maxiter - total_iters)

            H = [[0.0] * m for _ in range(m + 1)]
            cs: list[float] = []
            sn: list[float] = []
            g = [0.0] * (m + 1)
            g[0] = beta

            converged = False
            candidate_needs_restart = False

            for j in range(m):
                if transfer_guard.iteration_started:
                    transfer_guard.iteration_started()
                V_j = self._get_V_view(j)
                self._count_gmres_work("arnoldi_operator_applications")
                self.apply_A(self.w, V_j)
                self.apply_precond(self.w, self.w)

                h_next = self.orthonormalize(j, H)

                if not math.isfinite(h_next) or not all(
                    math.isfinite(H[i][j]) for i in range(j + 1)
                ):
                    return self._finish_gmres(2, total_iters + 1, final_rnorm)

                if h_next == 0.0:
                    # Happy breakdown: the Krylov space contains the solution.
                    col = [H[i][j] for i in range(j + 2)]
                    self.apply_givens_to_column(col, cs, sn, j)
                    for i in range(j + 2):
                        H[i][j] = col[i]

                    self.apply_new_givens(col, cs, sn, j, g)
                    for i in range(j + 2):
                        H[i][j] = col[i]

                    try:
                        y = self.back_solve(H, g, j + 1, pivot_rtol)
                    except ArithmeticError:
                        self._count_gmres_work("singular_pivot_rejections")
                        return self._finish_gmres(2, total_iters + 1, final_rnorm)
                    self.accumulate_solution(x, y)

                    total_iters += 1
                    self._count_gmres_work("true_residual_verification_applications")
                    self.recompute_residual(self.r0, b, x)
                    final_rnorm, true_converged = self.norm2_and_stopping(
                        self.r0, initial_true_rnorm, bnorm, rtol, atol
                    )
                    if not math.isfinite(final_rnorm):
                        return self._finish_gmres(2, total_iters, final_rnorm)
                    if true_converged:
                        info = 0
                        converged = True
                    elif total_iters >= maxiter:
                        self._count_gmres_work("estimated_pass_true_fail_events")
                        info = 1
                        converged = True
                    else:
                        self._count_gmres_work("estimated_pass_true_fail_events")
                        self._count_gmres_work("residual_replacement_restarts")
                        self.apply_precond(self.z0, self.r0)
                        beta = self.norm2(self.z0)
                        candidate_needs_restart = True
                    break

                H[j + 1][j] = h_next

                self._copy_to_V(j + 1, self.w)
                self._scale_V(j + 1, 1.0 / h_next)

                col = [H[i][j] for i in range(j + 2)]
                self.apply_givens_to_column(col, cs, sn, j)
                for i in range(j + 2):
                    H[i][j] = col[i]

                self.apply_new_givens(col, cs, sn, j, g)
                for i in range(j + 2):
                    H[i][j] = col[i]

                res = abs(g[j + 1])
                total_iters += 1

                if not math.isfinite(res):
                    return self._finish_gmres(2, total_iters, final_rnorm)

                if res <= max(estimate_atol, rtol * beta):
                    try:
                        y = self.back_solve(H, g, j + 1, pivot_rtol)
                    except ArithmeticError:
                        self._count_gmres_work("singular_pivot_rejections")
                        return self._finish_gmres(2, total_iters, final_rnorm)
                    self.accumulate_solution(x, y)
                    self._count_gmres_work("true_residual_verification_applications")
                    self.recompute_residual(self.r0, b, x)
                    final_rnorm, true_converged = self.norm2_and_stopping(
                        self.r0, initial_true_rnorm, bnorm, rtol, atol
                    )
                    if not math.isfinite(final_rnorm):
                        return self._finish_gmres(2, total_iters, final_rnorm)
                    if true_converged:
                        info = 0
                        converged = True
                    elif total_iters >= maxiter:
                        self._count_gmres_work("estimated_pass_true_fail_events")
                        info = 1
                        converged = True
                    else:
                        self._count_gmres_work("estimated_pass_true_fail_events")
                        self._count_gmres_work("residual_replacement_restarts")
                        self.apply_precond(self.z0, self.r0)
                        beta = self.norm2(self.z0)
                        candidate_needs_restart = True
                    break

                if total_iters >= maxiter:
                    break

            if converged:
                break

            if candidate_needs_restart:
                if not math.isfinite(beta) or beta <= 0.0:
                    return self._finish_gmres(2, total_iters, final_rnorm)
                self._copy_to_V(0, self.z0)
                self._scale_V(0, 1.0 / beta)
                continue

            try:
                y = self.back_solve(H, g, m, pivot_rtol)
            except ArithmeticError:
                self._count_gmres_work("singular_pivot_rejections")
                return self._finish_gmres(2, total_iters, final_rnorm)
            self.accumulate_solution(x, y)

            self._count_gmres_work("true_residual_verification_applications")
            self.recompute_residual(self.r0, b, x)
            final_rnorm, true_converged = self.norm2_and_stopping(
                self.r0, initial_true_rnorm, bnorm, rtol, atol
            )
            if not math.isfinite(final_rnorm):
                return self._finish_gmres(2, total_iters, final_rnorm)
            if true_converged:
                info = 0
                break
            self.apply_precond(self.z0, self.r0)
            beta = self.norm2(self.z0)
            if not math.isfinite(beta) or beta <= 0.0:
                return self._finish_gmres(2, total_iters, final_rnorm)

            self._copy_to_V(0, self.z0)
            self._scale_V(0, 1.0 / max(beta, 1e-300))

        return self._finish_gmres(info, total_iters, final_rnorm)

    def _solve_device(
        self, b, x, initial_true_rnorm, bnorm, beta, estimate_atol, rtol, atol, maxiter
    ):
        total_iters = 0
        final_rnorm = initial_true_rnorm
        inv_beta = 1.0 / beta
        while total_iters < maxiter:
            self._init_cycle_and_seed_V0(beta, inv_beta, max(estimate_atol, rtol * beta))
            m = min(self.restart, maxiter - total_iters)
            for j in range(m):
                if transfer_guard.iteration_started:
                    transfer_guard.iteration_started()
                v = self._get_V_view(j)
                self._count_gmres_work("arnoldi_operator_applications")
                self.apply_A(self.w, v)
                self.apply_precond(self.w, self.w)
                if self.space is not None:
                    status = self._device_column_on_space(j)
                elif self.reorth and self.reorth_policy == "always":
                    self._project_twice(j)
                    status = self._finish_reorthogonalized_step(j)
                else:
                    pass_kind = SINGLE_PASS
                    if self.reorth:
                        pass_kind = CHECK_REORTH
                        self._arnoldi_block_dot_with_norm(j)
                        if not self._pairwise_lanes:
                            self._reduce_lanes_into(self.h_device, j + 1)
                    else:
                        self._arnoldi_block_dot(j, self.w)
                    self._arnoldi_block_axpy_and_norm(j)
                    status = self._finish_arnoldi_step(j, pass_kind)
                    if status == STEP_REORTH:
                        if not self._pairwise_lanes:
                            self._reduce_lanes_into(self.h_device, j + 1)
                        self._arnoldi_block_axpy_and_norm(j)
                        status = self._finish_arnoldi_step(j, ADD_CORRECTION)
                total_iters += 1
                if status == STEP_SINGULAR:
                    self._count_gmres_work("singular_pivot_rejections")
                    return self._finish_gmres(2, total_iters, final_rnorm)
                if status == STEP_NONFINITE:
                    return self._finish_gmres(2, total_iters, final_rnorm)
                if status != STEP_CONTINUE:
                    break

            if not self._back_solve_and_accumulate(j + 1, x):
                self._count_gmres_work("singular_pivot_rejections")
                return self._finish_gmres(2, total_iters, final_rnorm)
            self._count_gmres_work("true_residual_verification_applications")
            self.recompute_residual(self.r0, b, x)
            final_rnorm, converged = self.norm2_and_stopping(
                self.r0, initial_true_rnorm, bnorm, rtol, atol
            )
            if not math.isfinite(final_rnorm):
                return self._finish_gmres(2, total_iters, final_rnorm)
            if converged:
                return self._finish_gmres(0, total_iters, final_rnorm)
            if status != STEP_CONTINUE:
                self._count_gmres_work("estimated_pass_true_fail_events")
                if total_iters >= maxiter:
                    break
                self._count_gmres_work("residual_replacement_restarts")
            self.apply_precond(self.z0, self.r0)
            beta = self.norm2(self.z0)
            if not math.isfinite(beta) or beta <= 0:
                return self._finish_gmres(2, total_iters, final_rnorm)
            inv_beta = 1.0 / (max(beta, 1e-300) if status == STEP_CONTINUE else beta)
        return self._finish_gmres(1, total_iters, final_rnorm)


@ti.data_oriented
class GMRESSolverFused(GMRESSolver):
    """GMRES with unconditional reorthogonalization and the host small-solve backend.

    Takes a ``space`` as :class:`GMRESSolver` does. ``use_two_phase`` only forces the
    ``"kahan"`` reduction mode, which a space uses anyway, so ranks may differ in it.
    """

    ROUTES_COLLECTIVE_SPACE = True
    _transfer_guard_name = "gmres_fused"
    _warn_large_restart = False

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        restart: int = 30,
        use_two_phase: bool = False,
        reorth: bool = True,
        name="GMRES_Fused",
        *,
        reductions=None,
        space=None,
        max_restart: int | None = None,
        small_solve_backend: str = "host",
        reorth_policy: Literal["dgks", "always"] = "always",
    ):
        self.use_two_phase = bool(use_two_phase)
        if use_two_phase:
            reduction_mode = "kahan"
        super().__init__(
            layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            restart=restart,
            max_restart=max_restart,
            reorth=reorth,
            name=name,
            reductions=reductions,
            space=space,
            small_solve_backend=small_solve_backend,
            reorth_policy=reorth_policy,
        )


@ti.data_oriented
class GMRESSolverFusedV2(GMRESSolver):
    """GMRES with unconditional reorthogonalization and the auto small-solve backend.

    Takes a ``space`` as :class:`GMRESSolver` does; there ``"auto"`` resolves to the host
    small solve on every rank.
    """

    ROUTES_COLLECTIVE_SPACE = True
    _transfer_guard_name = "gmres_fused_v2"
    _warn_large_restart = False

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        restart: int = 30,
        reorth: bool = True,
        name="GMRES_FusedV2",
        *,
        reductions=None,
        space=None,
        max_restart: int | None = None,
        small_solve_backend: str = "auto",
        reorth_policy: Literal["dgks", "always"] = "always",
    ):
        super().__init__(
            layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            restart=restart,
            max_restart=max_restart,
            reorth=reorth,
            name=name,
            reductions=reductions,
            space=space,
            small_solve_backend=small_solve_backend,
            reorth_policy=reorth_policy,
        )
