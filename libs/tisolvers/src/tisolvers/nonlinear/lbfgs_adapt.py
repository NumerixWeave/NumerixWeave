"""L-BFGS on Taichi fields over the :class:`NonlinearBase` interface.

Entry point: :class:`LBFGSAdapter` (scalar, vector or matrix unknowns;
Armijo or strong-Wolfe line search, two-loop recursion with ``H_0 = gamma I``).
"""

from typing import Any, Literal

import numpy as np
import taichi as ti

from ..utils.backend import as_local, coefficient_kernel, floor_constant, resolve_reduce_dtype
from ..utils.collective import DistributedReductionsUnsupported
from ..utils.reductions import finite_as, isnan_as
from ._lbfgs_backend import fold_lane_compensated, resolve_lbfgs_backend
from .base import NonlinearBase, NonlinLayout, owns_a_part, spans_ranks

# Kernel scalars are written ``float`` (``default_fp``): an explicit ``ti.f64`` fails to
# compile on Metal/Vulkan, which have no f64. ``coefficient_kernel`` adds the f64 form
# for f64 fields under a narrower default.
float_type = float
_DirectionResult = ti.types.struct(slope=ti.f64, used_sd=ti.i32)


@ti.data_oriented
class LBFGSAdapter(NonlinearBase):
    """L-BFGS optimizer; the closures read ``x`` and write ``g`` and ``loss[None]``.

    With a ``space`` (:class:`~tisolvers.utils.collective.CollectiveSpace`) the vectors are the
    rank-local storage; every inner product and the objective cover the owned entries of all
    ranks once, so every rank takes the same steps. A rank may own no entry. See
    :meth:`~tisolvers.nonlinear.base.NonlinearBase.set_objective` for what the closures then do.
    What a solve leaves in the entries of ``x`` that a rank does not own is unspecified.
    The history vectors are split like ``x``; its coefficients, the step and the acceptance of a
    pair are the same on every rank. Only the host history runs on such a space.
    """

    ROUTES_COLLECTIVE_SPACE = True

    def __init__(
        self,
        layout: NonlinLayout,
        dtype=ti.f64,
        reduction_mode: str = "kahan",
        history_size: int = 10,
        line_search: Literal["armijo", "strong_wolfe"] = "armijo",
        wolfe_c1: float = 1e-4,
        wolfe_c2: float = 0.9,
        armijo_c1: float = 1e-4,
        alpha0: float = 1.0,
        gamma_rule: Literal["(sTy)/(yTy)", "(sTs)/(sTy)"] = "(sTy)/(yTy)",
        max_ls_evals: int = 20,
        tol_grad: float = 1e-6,
        name: str = "LBFGS",
        *,
        reductions=None,
        history_backend: str = "auto",
        space=None,
    ):
        """``gamma_rule`` picks ``H_0 = gamma I`` from the newest pair; ``reduction_mode`` is ``"kahan"`` or ``"pairwise"``."""
        # Set before super().__init__(), which calls allocate_workspace() (needs self.M).
        problem = None
        try:
            self.history_backend = resolve_lbfgs_backend(
                history_backend, resolve_reduce_dtype(dtype), owned_only=owns_a_part(space)
            )
            if spans_ranks(space) and not (
                isinstance(history_size, (int, np.integer)) and history_size >= 1
            ):
                raise ValueError(f"history_size must be an int >= 1, got {history_size!r}")
        except (ValueError, DistributedReductionsUnsupported) as exc:
            if not spans_ranks(space):
                raise
            problem, self.history_backend, history_size = exc, "host", 1
        self._solve_depth_bound = None
        self._accepted_steps = 0
        self.M = history_size
        self.line_search = line_search
        self.wolfe_c1 = wolfe_c1
        self.wolfe_c2 = wolfe_c2
        self.armijo_c1 = armijo_c1
        self.alpha0 = alpha0
        self.gamma_rule = gamma_rule
        self.max_ls_evals = max_ls_evals
        self.tol_grad = tol_grad

        self.x = None
        self.g = None
        self.loss = None

        super().__init__(
            layout=layout,
            dtype=dtype,
            reduction_mode=reduction_mode,
            name=name,
            reductions=reductions,
            space=space,
        )
        self._dot_space = self._owned_space
        if problem is not None:
            self._refuse(problem)

    def allocate_workspace(self):
        N = self._total_elements

        self.p = self.build_field("p")
        self.q = self.build_field("q")
        self.x_trial = self.build_field("x_trial")
        self.g_trial = self.build_field("g_trial")
        self.x_backup = self.build_field("x_backup")
        self.g_backup = self.build_field("g_backup")
        self.g_cache = self.build_field("g_cache")

        self.place_fields(
            self.p,
            self.q,
            self.x_trial,
            self.g_trial,
            self.x_backup,
            self.g_backup,
            self.g_cache,
        )

        # Direct shape allocation, not the FieldsBuilder: avoids clashes between instances.
        if self._kind == "scalar":
            self.s_hist = ti.field(dtype=self.dtype, shape=(self.M, N))
            self.y_hist = ti.field(dtype=self.dtype, shape=(self.M, N))
        elif self._kind == "vector":
            self.s_hist = ti.Vector.field(self._vdim, dtype=self.dtype, shape=(self.M, N))
            self.y_hist = ti.Vector.field(self._vdim, dtype=self.dtype, shape=(self.M, N))
        else:
            self.s_hist = ti.Matrix.field(
                self._mdim, self._mdim, dtype=self.dtype, shape=(self.M, N)
            )
            self.y_hist = ti.Matrix.field(
                self._mdim, self._mdim, dtype=self.dtype, shape=(self.M, N)
            )

        self.rho = ti.field(dtype=self.dtype, name=f"{self.name}_rho")
        self.alpha_coeffs = ti.field(dtype=self.dtype, name=f"{self.name}_alpha_coeffs")
        self.head = ti.field(dtype=ti.i32, name=f"{self.name}_head")
        self.m_size = ti.field(dtype=ti.i32, name=f"{self.name}_m_size")
        self.curvature_ok_flag = ti.field(dtype=ti.i32, name=f"{self.name}_curvature_ok_flag")

        # Summed over the ranks in place, which takes the reduction dtype.
        pair_dtype = self._reduce_dtype if self._owned_only else self.dtype
        self.sTy = ti.field(dtype=pair_dtype, name=f"{self.name}_sTy")
        self.yTy = ti.field(dtype=pair_dtype, name=f"{self.name}_yTy")
        self.sTs = ti.field(dtype=pair_dtype, name=f"{self.name}_sTs")
        self.gTp = ti.field(dtype=self.dtype, name=f"{self.name}_gTp")
        self.g_trial_T_p = ti.field(dtype=self.dtype, name=f"{self.name}_g_trial_T_p")
        self.gamma_last = ti.field(dtype=self.dtype, name=f"{self.name}_gamma_last")

        if self.history_backend == "device":
            self._step_scale = ti.field(self._reduce_dtype)
            self._write_slot = ti.field(ti.i32)
            self._used_sd = ti.field(ti.i32)
            self.builder.place(self._step_scale, self._write_slot, self._used_sd)
        self.builder.dense(ti.i, self.M).place(self.rho, self.alpha_coeffs)
        self.builder.place(
            self.head,
            self.m_size,
            self.curvature_ok_flag,
            self.sTy,
            self.yTy,
            self.sTs,
            self.gTp,
            self.g_trial_T_p,
            self.gamma_last,
        )

    @ti.kernel
    def _reset_history_device(self, reset_flag: ti.template()):
        if ti.static(reset_flag):
            self.curvature_ok_flag[None] = 1
        self.head[None] = 0
        self.m_size[None] = 0
        self.gamma_last[None] = 1

    def reset(self):
        self._accepted_steps = 0
        if self.history_backend == "device":
            self._reset_history_device(True)
            self.zero_fields(self.p, self.q)
            return
        self.head[None] = 0
        self.m_size[None] = 0
        self.curvature_ok_flag[None] = 1
        self.gamma_last[None] = 1.0
        self.zero_fields(self.p, self.q)

    @ti.kernel
    def _triple_dots_atomic(
        self,
        s: ti.template(),
        y: ti.template(),
        sTy: ti.template(),
        yTy: ti.template(),
        sTs: ti.template(),
    ):
        self._triple_dots_atomic_into(s, y, sTy, yTy, sTs)

    @ti.func
    def _triple_dots_atomic_into(
        self,
        s: ti.template(),
        y: ti.template(),
        sTy: ti.template(),
        yTy: ti.template(),
        sTs: ti.template(),
    ):
        """``s^T y``, ``y^T y``, ``s^T s`` with single-scalar atomics (``reduction_mode="pairwise"``)."""
        for I in ti.grouped(s):
            s_val = s[I]
            y_val = y[I]
            if ti.static(self._kind == "scalar"):
                ti.atomic_add(sTy[None], s_val * y_val)
                ti.atomic_add(yTy[None], y_val * y_val)
                ti.atomic_add(sTs[None], s_val * s_val)
            elif ti.static(self._kind == "vector"):
                for p in ti.static(range(self._vdim)):
                    ti.atomic_add(sTy[None], s_val[p] * y_val[p])
                    ti.atomic_add(yTy[None], y_val[p] * y_val[p])
                    ti.atomic_add(sTs[None], s_val[p] * s_val[p])
            else:
                for p in ti.static(range(self._mdim)):
                    for q in ti.static(range(self._mdim)):
                        ti.atomic_add(sTy[None], s_val[p, q] * y_val[p, q])
                        ti.atomic_add(yTy[None], y_val[p, q] * y_val[p, q])
                        ti.atomic_add(sTs[None], s_val[p, q] * s_val[p, q])

    @ti.kernel
    def _triple_dots_partials(self, s: ti.template(), y: ti.template()):
        self._triple_dots_partials_into(s, y)

    @ti.func
    def _triple_dots_partials_into(self, s: ti.template(), y: ti.template()):
        """Two-phase ``s^T y`` / ``y^T y`` / ``s^T s`` into lanes 0-2, one atomic per lane per element."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0
            self.acc_partials[1, c * ti.static(self._partial_stride)] = 0.0
            self.acc_partials[2, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(s):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            s_val = s[I]
            y_val = y[I]
            a_sy = as_local(0.0, self.dtype)
            a_yy = as_local(0.0, self.dtype)
            a_ss = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                a_sy = s_val * y_val
                a_yy = y_val * y_val
                a_ss = s_val * s_val
            elif ti.static(self._kind == "vector"):
                for p in ti.static(range(self._vdim)):
                    a_sy += s_val[p] * y_val[p]
                    a_yy += y_val[p] * y_val[p]
                    a_ss += s_val[p] * s_val[p]
            else:
                for p in ti.static(range(self._mdim)):
                    for q in ti.static(range(self._mdim)):
                        a_sy += s_val[p, q] * y_val[p, q]
                        a_yy += y_val[p, q] * y_val[p, q]
                        a_ss += s_val[p, q] * s_val[p, q]
            col = self._partial_slot(self._lin_index(I))
            ti.atomic_add(self.acc_partials[0, col], a_sy)
            ti.atomic_add(self.acc_partials[1, col], a_yy)
            ti.atomic_add(self.acc_partials[2, col], a_ss)

    def _triple_dots(self, s, y, sTy, yTy, sTs):
        """The three products; with a space, over the owned entries of every rank."""
        if self.reduction_mode == "pairwise" and self._owned_space is None:
            self._triple_dots_atomic(s, y, sTy, yTy, sTs)
        else:
            self._triple_dots_partials(s, y)
            self._reduce_lane(sTy, self.dot_comp, 0)
            self._reduce_lane(yTy, self.dot_comp, 1)
            self._reduce_lane(sTs, self.dot_comp, 2)
            self._sum_over_ranks(sTy, yTy, sTs)

    @ti.kernel
    def _update_history_kernel(self, s: ti.template(), y: ti.template(), head: ti.i32):
        idx = 0
        for I in ti.grouped(s):
            if ti.static(self.layout.ndim == 1):
                idx = I[0]
            elif ti.static(self.layout.ndim == 2):
                idx = I[0] * ti.static(self.layout.dims[1]) + I[1]
            else:
                idx = (
                    I[0] * ti.static(self.layout.dims[1] * self.layout.dims[2])
                    + I[1] * ti.static(self.layout.dims[2])
                    + I[2]
                )

            self.s_hist[head, idx] = s[I]
            self.y_hist[head, idx] = y[I]

    @ti.func
    def _fold(self, lane):
        return fold_lane_compensated(
            self.acc_partials, lane, self._num_partials, self._partial_stride, self._reduce_dtype
        )

    @ti.func
    def _store_pair_device(self, s: ti.template(), y: ti.template(), relative: ti.template()):
        if ti.static(self.reduction_mode == "pairwise"):
            self.sTy[None] = 0
            self.yTy[None] = 0
            self.sTs[None] = 0
            self._triple_dots_atomic_into(s, y, self.sTy, self.yTy, self.sTs)
        else:
            self._triple_dots_partials_into(s, y)
            self.sTy[None] = self._fold(0)
            self.yTy[None] = self._fold(1)
            self.sTs[None] = self._fold(2)
        sy = ti.cast(self.sTy[None], self._reduce_dtype)
        yy = ti.cast(self.yTy[None], self._reduce_dtype)
        ss = ti.cast(self.sTs[None], self._reduce_dtype)
        floor = floor_constant(1e-12, self._reduce_dtype)
        threshold = floor * ti.max(1.0, ti.sqrt(ss) * ti.sqrt(yy))
        if ti.static(relative):
            threshold = self.curvature_eps * ti.sqrt(ss * yy)
            floor = floor_constant(1e-300, self._reduce_dtype)
        ok = (
            finite_as(sy, self._reduce_dtype)
            and finite_as(yy, self._reduce_dtype)
            and finite_as(ss, self._reduce_dtype)
            and finite_as(threshold, self._reduce_dtype)
            and sy > threshold
        )
        self._write_slot[None] = -1
        if ti.static(not relative):
            self.curvature_ok_flag[None] = ok
        if ok:
            slot = self.head[None]
            self._write_slot[None] = slot
            self.rho[slot] = 1.0 / sy
            self.head[None] = (slot + 1) % self.M
            self.m_size[None] = ti.min(self.m_size[None] + 1, self.M)
            if ti.static(self.gamma_rule == "(sTy)/(yTy)"):
                self.gamma_last[None] = sy / ti.max(yy, floor)
            else:
                self.gamma_last[None] = ss / ti.max(sy, floor)
        for I in ti.grouped(s):
            if self._write_slot[None] >= 0:
                index = self._lin_index(I)
                self.s_hist[self._write_slot[None], index] = s[I]
                self.y_hist[self._write_slot[None], index] = y[I]

    @ti.kernel
    def _update_history_device(self, s: ti.template(), y: ti.template()):
        self._store_pair_device(s, y, False)

    def _update_history(self, s, y):
        """Store ``(s, y)`` if ``s^T y > 1e-12 max(1, |s| |y|)`` and update ``gamma``; else flag a rejection."""
        if self.history_backend == "device":
            self._update_history_device(s, y)
            self._accepted_steps = min(self.M, self._accepted_steps + 1)
            return
        self.sTy[None] = 0.0
        self.yTy[None] = 0.0
        self.sTs[None] = 0.0
        self._triple_dots(s, y, self.sTy, self.yTy, self.sTs)

        sTy_val = self.sTy[None]
        s_norm = self.sTs[None] ** 0.5
        y_norm = self.yTy[None] ** 0.5

        eps = 1e-12
        if sTy_val > eps * max(1.0, s_norm * y_norm):
            self.curvature_ok_flag[None] = 1
            head_idx = self.head[None]
            self.rho[head_idx] = 1.0 / sTy_val
            self._update_history_kernel(s, y, head_idx)
            self.head[None] = (head_idx + 1) % self.M
            if self.m_size[None] < self.M:
                self.m_size[None] += 1

            if self.gamma_rule == "(sTy)/(yTy)":
                gamma = sTy_val / max(self.yTy[None], 1e-12)
            else:
                gamma = self.sTs[None] / max(sTy_val, 1e-12)
            self.gamma_last[None] = gamma
        else:
            self.curvature_ok_flag[None] = 0

    @ti.kernel
    def _dot_history_atomic(
        self,
        history: ti.template(),
        hist_idx: ti.i32,
        vec: ti.template(),
        out: ti.template(),
    ):
        idx = 0
        for I in ti.grouped(vec):
            if ti.static(self.layout.ndim == 1):
                idx = I[0]
            elif ti.static(self.layout.ndim == 2):
                idx = I[0] * ti.static(self.layout.dims[1]) + I[1]
            else:
                idx = (
                    I[0] * ti.static(self.layout.dims[1] * self.layout.dims[2])
                    + I[1] * ti.static(self.layout.dims[2])
                    + I[2]
                )

            val = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                val = history[hist_idx, idx] * vec[I]
            elif ti.static(self._kind == "vector"):
                for p in ti.static(range(self._vdim)):
                    val += history[hist_idx, idx][p] * vec[I][p]
            else:
                for p in ti.static(range(self._mdim)):
                    for q in ti.static(range(self._mdim)):
                        val += history[hist_idx, idx][p, q] * vec[I][p, q]
            ti.atomic_add(out[None], val)

    @ti.kernel
    def _dot_history_partials(
        self,
        history: ti.template(),
        hist_idx: ti.i32,
        vec: ti.template(),
    ):
        """Two-phase dot with a history vector (lane 0); hot: ``2 m`` calls per iteration."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(vec):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            idx = self._lin_index(I)
            val = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                val = history[hist_idx, idx] * vec[I]
            elif ti.static(self._kind == "vector"):
                for p in ti.static(range(self._vdim)):
                    val += history[hist_idx, idx][p] * vec[I][p]
            else:
                for p in ti.static(range(self._mdim)):
                    for q in ti.static(range(self._mdim)):
                        val += history[hist_idx, idx][p, q] * vec[I][p, q]
            ti.atomic_add(self.acc_partials[0, self._partial_slot(idx)], val)

    def _dot_history(self, history, hist_idx: int, vec, out):
        if self.reduction_mode == "pairwise" and self._owned_space is None:
            self._dot_history_atomic(history, hist_idx, vec, out)
        else:
            self._dot_history_partials(history, hist_idx, vec)
            self._reduce_lane(out, self.dot_comp, 0)
            self._sum_over_ranks(out)

    @coefficient_kernel
    def _axpy_history(self, y: ti.template(), a: float_type, x_hist: ti.template(), x_idx: ti.i32):
        idx = 0
        for I in ti.grouped(y):
            if ti.static(self.layout.ndim == 1):
                idx = I[0]
            elif ti.static(self.layout.ndim == 2):
                idx = I[0] * ti.static(self.layout.dims[1]) + I[1]
            else:
                idx = (
                    I[0] * ti.static(self.layout.dims[1] * self.layout.dims[2])
                    + I[1] * ti.static(self.layout.dims[2])
                    + I[2]
                )

            y[I] = y[I] + a * x_hist[x_idx, idx]

    @ti.func
    def _inner(self, a, b):
        product = a * b
        total = as_local(0.0, self.dtype)
        if ti.static(self._kind == "scalar"):
            total = product
        elif ti.static(self._kind == "vector"):
            for i in ti.static(range(self._vdim)):
                total += product[i]
        else:
            for i, j in ti.static(ti.ndrange(self._mdim, self._mdim)):
                total += product[i, j]
        return total

    @ti.func
    def _device_dot(
        self,
        x: ti.template(),
        y: ti.template(),
        slot,
        history: ti.template(),
        atomic: ti.template(),
    ):
        self.dot_acc[None] = 0
        if ti.static(not atomic):
            for c in range(self._num_partials if slot >= 0 else 0):
                self.acc_partials[0, c * self._partial_stride] = 0
        for I in ti.grouped(ti.ndrange(y.shape[0] if slot >= 0 else 0, *ti.static(y.shape[1:]))):
            index = self._lin_index(I)
            product = ti.cast(0, self._reduce_dtype)
            if ti.static(history):
                product = self._inner(x[slot, index], y[I])
            else:
                product = self._inner(x[I], y[I])
            if ti.static(atomic):
                self.dot_acc[None] += product
            else:
                self.acc_partials[0, self._partial_slot(index)] += product
        if not atomic and slot >= 0:
            self.dot_acc[None] = self._fold(0)

    @ti.func
    def _free_gradient(self, gradient: ti.template(), I, masked: ti.template()):
        g = gradient[I]
        if ti.static(masked):
            g = ti.select(self.mask[I] == 0, g, 0.0)
        return g

    @ti.kernel
    def _two_loop_step(
        self,
        g: ti.template(),
        k: ti.i32,
        backward: ti.template(),
        masked: ti.template(),
        first: ti.template(),
    ):
        if ti.static(backward):
            self._two_loop_apply(g, first, k, True, masked, self.q, self.s_hist, self.y_hist)
        else:
            self._two_loop_apply(g, first, k, False, masked, self.p, self.y_hist, self.s_hist)

    @ti.func
    def _two_loop_apply(
        self,
        g: ti.template(),
        first: ti.template(),
        k,
        backward: ti.template(),
        masked: ti.template(),
        vec: ti.template(),
        dots: ti.template(),
        updates: ti.template(),
    ):
        if ti.static(first):
            for I in ti.grouped(vec):
                if ti.static(backward):
                    vec[I] = self._free_gradient(g, I, masked)
                else:
                    vec[I] = self.gamma_last[None] * self.q[I]
        m = self.m_size[None]
        age = k
        if ti.static(backward):
            age = m - 1 - k
        slot = (self.head[None] - m + age + 2 * self.M) % self.M
        self._device_dot(
            dots, vec, ti.select(k < m, slot, -1), True, self.reduction_mode == "pairwise"
        )
        if k < m:
            coeff = self.rho[slot] * self.dot_acc[None]
            if ti.static(backward):
                self.alpha_coeffs[age] = coeff
                self._step_scale[None] = -coeff
            else:
                self._step_scale[None] = self.alpha_coeffs[age] - coeff
        for I in ti.grouped(ti.ndrange(vec.shape[0] if k < m else 0, *ti.static(vec.shape[1:]))):
            vec[I] += (
                as_local(self._step_scale[None], self.dtype) * updates[slot, self._lin_index(I)]
            )

    @ti.kernel
    def _direction_negate_device(self, g: ti.template(), masked: ti.template()):
        for I in ti.grouped(self.p):
            if self.m_size[None] == 0:
                self.p[I] = -self._free_gradient(g, I, masked)
            else:
                self.p[I] = -self.p[I]

    @ti.kernel
    def _norm_sq_device(self, g: ti.template()) -> ti.f64:
        self._device_dot(g, g, 0, False, self.reduction_mode == "pairwise")
        return self.dot_acc[None]

    def norm2(self, x):
        if self.history_backend == "device":
            return float(self._norm_sq_device(x)) ** 0.5
        return super().norm2(x)

    @ti.kernel
    def _gTp_and_sd_fallback(self, g: ti.template()) -> _DirectionResult:
        self.gTp[None] = 0
        for I in ti.grouped(g):
            self.gTp[None] += self._inner(g[I], self.p[I])
        self._used_sd[None] = not isnan_as(self.gTp[None], self.dtype) and self.gTp[None] >= 0
        if self._used_sd[None]:
            self.gTp[None] = 0
        for I in ti.grouped(g):
            if self._used_sd[None]:
                # Keep the runtime zero from the host axpby for infinite directions.
                self.p[I] = (1 - self._used_sd[None]) * self.p[I] - g[I]
                self.gTp[None] += self._inner(g[I], self.p[I])
        return _DirectionResult(slope=self.gTp[None], used_sd=self._used_sd[None])

    @ti.kernel
    def _accept_trial_and_save(self, x: ti.template(), g: ti.template()):
        for I in ti.grouped(x):
            self.q[I] = self.x_trial[I] - x[I]
            self.g_trial[I] = g[I]
            x[I] = self.x_trial[I]

    @ti.kernel
    def _gradient_change(self, g: ti.template()):
        for I in ti.grouped(g):
            self.p[I] = g[I] - self.g_trial[I]

    def _compute_direction(self, masked=False, depth_bound=None) -> None:
        """``p = -H_k g`` by the two-loop recursion (steepest descent without history)."""
        if self.history_backend == "device":
            for backward in (True, False):
                for k in range(self.M if depth_bound is None else depth_bound):
                    self._two_loop_step(self.g, k, backward, masked, k == 0)
            self._direction_negate_device(self.g, masked)
            return
        self.copy(self.q, self.g)
        active_m = self.m_size[None]

        if active_m == 0:
            self.copy(self.p, self.g)
            self.scale(self.p, -1.0)
            return

        for k in range(active_m):
            hist_idx = (self.head[None] - 1 - k + self.M) % self.M
            self.dot_acc[None] = 0.0
            self._dot_history(self.s_hist, hist_idx, self.q, self.dot_acc)
            alpha_k = self.rho[hist_idx] * self.dot_acc[None]
            self.alpha_coeffs[active_m - 1 - k] = alpha_k
            self._axpy_history(self.q, -alpha_k, self.y_hist, hist_idx)

        # H_0 = gamma I
        gamma = self.gamma_last[None]
        self.copy(self.p, self.q)
        self.scale(self.p, gamma)

        for k in range(active_m):
            hist_idx = (self.head[None] - active_m + k + self.M) % self.M
            self.dot_acc[None] = 0.0
            self._dot_history(self.y_hist, hist_idx, self.p, self.dot_acc)
            beta = self.rho[hist_idx] * self.dot_acc[None]
            alpha_k = self.alpha_coeffs[k]
            self._axpy_history(self.p, alpha_k - beta, self.s_hist, hist_idx)

        self.scale(self.p, -1.0)

    def _eval_f(self) -> float:
        self.loss[None] = 0.0
        assert self._eval_objective is not None, "Objective not set"
        self._eval_objective()
        return self._global_value(self.loss)

    def _slope(self, out, g) -> float:
        """``g^T p``; ``out`` is the scalar field of the serial atomic sum."""
        if self._owned_space is not None:
            return self.dot(g, self.p)
        out[None] = 0.0
        self._dot_pairwise(out, g, self.p)
        return float(out[None])

    def _eval_f_on_field(self, field_to_eval):
        """Objective at ``field_to_eval``; ``x`` is restored afterwards."""
        self.copy(self.x_backup, self.x)
        self.copy(self.x, field_to_eval)
        f = self._eval_f()
        self.copy(self.x, self.x_backup)
        return f

    def _eval_g(self) -> None:
        if self._use_ad:
            self.x.grad.fill(0)
            self.loss[None] = 0.0
            with ti.ad.Tape(loss=self.loss):
                self._eval_objective()
            self.copy(self.g, self.x.grad)
        else:
            assert self._eval_gradient is not None, "Gradient kernel required when use_ad=False"
            self._eval_gradient()

    def _eval_g_on_field(self, field_to_eval):
        """Gradient at ``field_to_eval`` into ``g_cache``; ``x`` and ``g`` are restored."""
        self.copy(self.x_backup, self.x)
        self.copy(self.g_backup, self.g)
        self.copy(self.x, field_to_eval)
        self._eval_g()
        self.copy(self.g_cache, self.g)
        self.copy(self.x, self.x_backup)
        self.copy(self.g, self.g_backup)

    @coefficient_kernel
    def _compose_trial(
        self,
        x_trial: ti.template(),
        x: ti.template(),
        p: ti.template(),
        alpha: float_type,
    ):
        for I in ti.grouped(x):
            x_trial[I] = x[I] + alpha * p[I]

    def _armijo_search(self, f0: float, gTp_host: float) -> dict[str, Any]:
        alpha = self.alpha0
        evals = 0
        f_trial = f0
        for _ in range(self.max_ls_evals):
            evals += 1
            self._compose_trial(self.x_trial, self.x, self.p, alpha)
            f_trial = self._eval_f_on_field(self.x_trial)

            if f_trial <= f0 + self.armijo_c1 * alpha * gTp_host:
                return {
                    "alpha": alpha,
                    "f_new": f_trial,
                    "accepted": True,
                    "evals": evals,
                    "grad_cached": False,
                }

            alpha *= 0.5

        return {
            "alpha": alpha,
            "f_new": f_trial,
            "accepted": False,
            "evals": evals,
            "grad_cached": False,
        }

    def _wolfe_search(self, f0: float, gTp_host: float) -> dict[str, Any]:
        """Strong-Wolfe line search (bracketing, then :meth:`_zoom`)."""
        f_evals = 0
        g_evals = 0

        alpha = self.alpha0
        alpha_prev = 0.0
        f_prev = f0
        alpha_max = 1e5

        while (f_evals + g_evals) < self.max_ls_evals:
            f_evals += 1
            self._compose_trial(self.x_trial, self.x, self.p, alpha)
            f_trial = self._eval_f_on_field(self.x_trial)

            if f_trial > f0 + self.wolfe_c1 * alpha * gTp_host or (
                f_evals > 1 and f_trial >= f_prev
            ):
                return self._zoom(f0, gTp_host, alpha_prev, alpha, f_evals, g_evals)

            g_evals += 1
            self._eval_g_on_field(self.x_trial)
            g_trial_Tp_host = self._slope(self.g_trial_T_p, self.g_cache)

            if abs(g_trial_Tp_host) <= -self.wolfe_c2 * gTp_host:
                return {
                    "alpha": alpha,
                    "f_new": f_trial,
                    "accepted": True,
                    "evals": f_evals + g_evals,
                    "grad_cached": True,
                }

            if g_trial_Tp_host >= 0:
                return self._zoom(f0, gTp_host, alpha, alpha_prev, f_evals, g_evals)

            alpha_prev = alpha
            f_prev = f_trial
            alpha *= 1.5

            if alpha > alpha_max:
                break

        return {
            "alpha": alpha_prev,
            "f_new": f_prev,
            "accepted": False,
            "evals": f_evals + g_evals,
            "grad_cached": False,
        }

    def _zoom(
        self,
        f0: float,
        gTp0: float,
        alpha_lo: float,
        alpha_hi: float,
        f_evals: int,
        g_evals: int,
    ) -> dict[str, Any]:
        """Bisection zoom phase of the strong-Wolfe search."""
        total = f_evals + g_evals

        if alpha_hi < alpha_lo:
            alpha_lo, alpha_hi = alpha_hi, alpha_lo

        self._compose_trial(self.x_trial, self.x, self.p, alpha_lo)
        f_lo = self._eval_f_on_field(self.x_trial)
        total += 1

        while total < self.max_ls_evals:
            alpha = 0.5 * (alpha_lo + alpha_hi)

            bracket_size = abs(alpha_hi - alpha_lo)
            bracket_scale = max(1.0, abs(alpha_lo), abs(alpha_hi))
            if bracket_size <= 1e-12 * bracket_scale:
                return {
                    "alpha": alpha_lo,
                    "f_new": f_lo,
                    "accepted": False,
                    "evals": total,
                    "grad_cached": False,
                }

            self._compose_trial(self.x_trial, self.x, self.p, alpha)
            f_trial = self._eval_f_on_field(self.x_trial)
            total += 1

            if (f_trial > f0 + self.wolfe_c1 * alpha * gTp0) or (f_trial >= f_lo):
                alpha_hi = alpha
            else:
                self._eval_g_on_field(self.x_trial)
                g_trial_Tp = self._slope(self.g_trial_T_p, self.g_cache)
                total += 1

                if abs(g_trial_Tp) <= -self.wolfe_c2 * gTp0:
                    return {
                        "alpha": alpha,
                        "f_new": f_trial,
                        "accepted": True,
                        "evals": total,
                        "grad_cached": True,
                    }

                if g_trial_Tp * (alpha_hi - alpha_lo) >= 0:
                    alpha_hi = alpha_lo

                alpha_lo = alpha
                f_lo = f_trial

        return {
            "alpha": alpha_lo,
            "f_new": f_lo,
            "accepted": False,
            "evals": total,
            "grad_cached": False,
        }

    def step(self) -> dict[str, Any]:
        """One L-BFGS step; a failed line search clears the history."""
        self._admit_step()
        f0 = self._eval_f()
        self._eval_g()

        self._compute_direction(depth_bound=self._solve_depth_bound)

        if self.history_backend == "device":
            result = self._gTp_and_sd_fallback(self.g)
            gTp_host = float(result.slope)
            used_steepest_descent = bool(result.used_sd)
        else:
            gTp_host = self._slope(self.gTp, self.g)

            used_steepest_descent = False
            if gTp_host >= 0.0:
                used_steepest_descent = True
                self.axpby(self.p, 0.0, self.p, -1.0, self.g)
                gTp_host = self._slope(self.gTp, self.g)

        if self.line_search == "armijo":
            ls = self._armijo_search(f0, gTp_host)
        else:
            ls = self._wolfe_search(f0, gTp_host)

        if self.line_search == "strong_wolfe" and not ls["accepted"]:
            ls = self._armijo_search(f0, gTp_host)

        alpha = ls.get("alpha", 0.0)
        f_new = ls.get("f_new", f0)

        if not ls["accepted"]:
            if self.history_backend == "device":
                self._reset_history_device(False)
                self._accepted_steps = 0
            else:
                self.m_size[None] = 0
                self.head[None] = 0
                self.gamma_last[None] = 1.0

            return {
                "f_new": f0,
                "alpha": 0.0,
                "ls_evals": ls["evals"],
                "ls_accepted": False,
                "ls_failed": True,
                "used_steepest_descent": used_steepest_descent,
            }

        if self.history_backend == "device":
            self._accept_trial_and_save(self.x, self.g)
        else:
            self._compose_trial(self.x_trial, self.x, self.p, alpha)
            self.axpby(self.q, 1.0, self.x_trial, -1.0, self.x)  # s in q

            self.copy(self.g_trial, self.g)

            self.copy(self.x, self.x_trial)

        if ls.get("grad_cached", False):
            self.copy(self.g, self.g_cache)
        else:
            self._eval_g()

        # y = g_new - g_old, in p
        if self.history_backend == "device":
            self._gradient_change(self.g)
        else:
            self.axpby(self.p, 1.0, self.g, -1.0, self.g_trial)

        self._update_history(self.q, self.p)

        return {
            "f_new": f_new,
            "alpha": alpha,
            "ls_evals": ls["evals"],
            "ls_accepted": True,
            "ls_failed": False,
            "used_steepest_descent": used_steepest_descent,
        }

    def solve(
        self,
        x,
        g,
        loss,
        max_iters: int = 100,
        tol: float | None = None,
        factr: float = 1e7,
        verbose: bool = False,
        max_consecutive_failures: int = 5,
    ) -> dict[str, Any]:
        """Run L-BFGS from ``x`` (updated in place).

        Stops on ``||g|| < tol``, on a relative objective change ``<= factr * eps``,
        or after ``max_consecutive_failures`` line-search failures. Returns a dict
        with ``status``, ``iters``, ``f``, ``grad_norm``. ``max_iters=0`` only evaluates the start:
        ``x`` stays as it is, and the status is ``"converged"`` when it meets ``tol``, else
        ``"max_iters"``. With a ``space`` every rank passes the same options (``verbose`` may
        differ); a difference raises ``CollectiveFailure`` on every rank before the first
        evaluation.
        """
        tol = tol if tol is not None else self.tol_grad
        self._admit_solve(
            fields={"x": x, "g": g, "loss": loss},
            verbose=verbose,
            history_size=self.M,
            line_search=self.line_search,
            wolfe_c1=self.wolfe_c1,
            wolfe_c2=self.wolfe_c2,
            armijo_c1=self.armijo_c1,
            alpha0=self.alpha0,
            gamma_rule=self.gamma_rule,
            max_ls_evals=self.max_ls_evals,
            max_iters=max_iters,
            tol=tol,
            factr=factr,
            max_consecutive_failures=max_consecutive_failures,
        )
        self.x = x
        self.g = g
        self.loss = loss

        self.finalize()

        macheps = np.finfo(np.float64).eps
        f_old = np.inf
        consecutive_failures = 0

        self.reset()

        if max_iters <= 0:
            f_start = self._eval_f()
            self._eval_g()
            grad_norm = self.norm2(self.g)
            return {
                "status": "converged" if grad_norm < tol else "max_iters",
                "iters": 0,
                "f": f_start,
                "grad_norm": grad_norm,
            }

        for i in range(max_iters):
            self._solve_depth_bound = self._accepted_steps
            self._solving = True
            try:
                diags = self.step()
            finally:
                self._solve_depth_bound = None
                self._solving = False
            f_new = diags["f_new"]

            if diags.get("ls_failed", False):
                consecutive_failures += 1
                if verbose:
                    print(f"Iter {i}: Line search failed ({consecutive_failures} consecutive)")
                if consecutive_failures >= max_consecutive_failures:
                    grad_norm = self.norm2(self.g)
                    if verbose:
                        print(f"Stopping: {consecutive_failures} consecutive failures")
                    return {
                        "status": "line_search_failed",
                        "iters": i + 1,
                        "f": f_new,
                        "grad_norm": grad_norm,
                    }
                continue
            else:
                consecutive_failures = 0

            if f_old != np.inf:
                rel_reduction = abs(f_old - f_new) / max(1.0, abs(f_old), abs(f_new))
                if rel_reduction <= factr * macheps:
                    grad_norm = self.norm2(self.g)
                    if verbose:
                        print(
                            f"Converged (f reduction) at iter {i + 1}: f={f_new:.6e}, ||g||={grad_norm:.6e}"
                        )
                    return {
                        "status": "converged_f_reduction",
                        "iters": i + 1,
                        "f": f_new,
                        "grad_norm": grad_norm,
                    }

            f_old = f_new

            grad_norm = self.norm2(self.g)

            if verbose:
                print(
                    f"Iter {i}: f={f_new:.6e}, ||g||={grad_norm:.6e}, "
                    f"alpha={diags['alpha']:.4e}, ls_evals={diags['ls_evals']}"
                )

            if grad_norm < tol:
                if verbose:
                    print(f"Converged (gradient) at iter {i + 1}")
                return {
                    "status": "converged",
                    "iters": i + 1,
                    "f": f_new,
                    "grad_norm": grad_norm,
                }

        grad_norm = self.norm2(self.g)
        return {
            "status": "max_iters",
            "iters": max_iters,
            "f": diags["f_new"],
            "grad_norm": grad_norm,
        }
