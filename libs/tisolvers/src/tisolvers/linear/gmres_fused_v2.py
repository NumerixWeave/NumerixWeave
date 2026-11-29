"""Restarted GMRES with Hessenberg, Givens and back-solve state on the device.

Entry point: :class:`GMRESSolverFusedV2`. Givens rotations and the back-solve
run as serialized device kernels; two host syncs per inner iteration
(breakdown and convergence). The Krylov basis is stored spatial-major.
"""

import math

import taichi as ti

from ..utils.reductions import finite_as
from ..utils.snode_trees import finalize_tree
from .base import (
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    PreconditionerBase,
)


@ti.data_oriented
class GMRESSolverFusedV2(LinearSolverBase):
    """Left-preconditioned restarted GMRES with fused CGS and device-resident Givens state."""

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        restart: int = 30,
        reorth: bool = True,
        name="GMRES_FusedV2",
    ):
        assert restart >= 2
        assert restart <= 100, "restart > 100 not recommended"

        self.restart = restart
        self.reorth = reorth
        super().__init__(layout=layout, dtype=dtype, reduction_mode=reduction_mode, name=name)

    def allocate_workspace(self):
        self.w = self.build_field("w")
        self.r0 = self.build_field("r0")
        self.z0 = self.build_field("z0")
        self.v_tmp = self.build_field("v_tmp")

        if self.layout.kind == "scalar":
            self.V = ti.field(dtype=self.dtype, name="V_basis")
        elif self.layout.kind == "vector":
            self.V = ti.Vector.field(self.layout.vec_dim, dtype=self.dtype, name="V_basis")
        elif self.layout.kind == "matrix":
            self.V = ti.Matrix.field(
                self.layout.mat_dim,
                self.layout.mat_dim,
                dtype=self.dtype,
                name="V_basis",
            )

        # Spatial-major: grid axes first, restart axis last.
        if self.layout.ndim == 1:
            (nx,) = self.layout.dims
            v_dims = (nx, self.restart + 1)
            v_axes = ti.ij
        elif self.layout.ndim == 2:
            nx, ny = self.layout.dims
            v_dims = (nx, ny, self.restart + 1)
            v_axes = ti.ijk
        elif self.layout.ndim == 3:
            nx, ny, nz = self.layout.dims
            v_dims = (nx, ny, nz, self.restart + 1)
            v_axes = ti.ijkl
        else:
            raise ValueError(f"Unsupported ndim: {self.layout.ndim}")

        self.builder.dense(v_axes, v_dims).place(self.V)

        m = self.restart

        # Upper Hessenberg, (m+1) x m.
        self.H = ti.field(dtype=self.dtype, name="H_hessenberg")
        self.builder.dense(ti.ij, (m + 1, m)).place(self.H)

        self.cs = ti.field(dtype=self.dtype, name="cs_givens")
        self.sn = ti.field(dtype=self.dtype, name="sn_givens")
        self.builder.dense(ti.i, m).place(self.cs, self.sn)

        # Least-squares right-hand side, m+1 components.
        self.g = ti.field(dtype=self.dtype, name="g_residual")
        self.builder.dense(ti.i, m + 1).place(self.g)

        self.y = ti.field(dtype=self.dtype, name="y_coeffs")
        self.builder.dense(ti.i, m).place(self.y)

        self.h_device = ti.field(dtype=self.dtype, name="h_device")
        self.builder.dense(ti.i, m + 1).place(self.h_device)

        self.res_norm = ti.field(dtype=self.dtype, name="res_norm")
        self.backsolve_ok = ti.field(dtype=ti.i32, name="backsolve_ok")
        self.builder.place(self.res_norm, self.backsolve_ok)

        self.place_fields(self.w, self.r0, self.z0, self.v_tmp)
        self.fields = finalize_tree(self.builder)

    @ti.func
    def _get_V_val(self, I: ti.template(), k: ti.i32):
        """``V[I, k]`` in the spatial-major layout (see lesson L033)."""
        if ti.static(self.layout.ndim == 1):
            return self.V[I, k]
        elif ti.static(self.layout.ndim == 2):
            return self.V[I[0], I[1], k]
        else:
            return self.V[I[0], I[1], I[2], k]

    @ti.func
    def _set_V_val(self, I: ti.template(), k: ti.i32, val: ti.template()):
        """Set V[spatial_indices, k] = val."""
        if ti.static(self.layout.ndim == 1):
            self.V[I, k] = val
        elif ti.static(self.layout.ndim == 2):
            self.V[I[0], I[1], k] = val
        elif ti.static(self.layout.ndim == 3):
            self.V[I[0], I[1], I[2], k] = val

    @ti.kernel
    def _copy_to_V(self, k: ti.i32, src: ti.template()):
        for I in ti.grouped(src):
            self._set_V_val(I, k, src[I])

    @ti.kernel
    def _copy_from_V(self, k: ti.i32, dst: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = self._get_V_val(I, k)

    @ti.kernel
    def _scale_V(self, k: ti.i32, alpha: ti.f64):
        """Scale ``V[k]`` by ``alpha`` in place (see lesson L033)."""
        for I in ti.grouped(self.w):
            if ti.static(self.layout.kind == "scalar"):
                val = self._get_V_val(I, k)
                self._set_V_val(I, k, val * alpha)
            elif ti.static(self.layout.kind == "vector"):
                # Component-wise; see lesson L033.
                if ti.static(self.layout.ndim == 1):
                    for c in ti.static(range(self.layout.vec_dim)):
                        self.V[I, k][c] *= alpha
                elif ti.static(self.layout.ndim == 2):
                    for c in ti.static(range(self.layout.vec_dim)):
                        self.V[I[0], I[1], k][c] *= alpha
                else:
                    for c in ti.static(range(self.layout.vec_dim)):
                        self.V[I[0], I[1], I[2], k][c] *= alpha
            else:
                if ti.static(self.layout.ndim == 1):
                    for p in ti.static(range(self.layout.mat_dim)):
                        for q in ti.static(range(self.layout.mat_dim)):
                            self.V[I, k][p, q] *= alpha
                elif ti.static(self.layout.ndim == 2):
                    for p in ti.static(range(self.layout.mat_dim)):
                        for q in ti.static(range(self.layout.mat_dim)):
                            self.V[I[0], I[1], k][p, q] *= alpha
                else:
                    for p in ti.static(range(self.layout.mat_dim)):
                        for q in ti.static(range(self.layout.mat_dim)):
                            self.V[I[0], I[1], I[2], k][p, q] *= alpha

    @ti.kernel
    def _fused_cgs_dot_atomic(self, j: ti.i32, w: ti.template()):
        """All ``h[k] = <V[k], w>``, ``k <= j``, in one kernel with atomics."""
        for k in range(j + 1):
            self.h_device[k] = 0.0

        for I in ti.grouped(w):
            for k in range(j + 1):
                val_v = self._get_V_val(I, k)

                prod = 0.0
                if ti.static(self.layout.kind == "scalar"):
                    prod = val_v * w[I]
                elif ti.static(self.layout.kind == "vector"):
                    prod = val_v.dot(w[I])
                elif ti.static(self.layout.kind == "matrix"):
                    for p in ti.static(range(self.layout.mat_dim)):
                        for q in ti.static(range(self.layout.mat_dim)):
                            prod += val_v[p, q] * w[I][p, q]

                ti.atomic_add(self.h_device[k], prod)

    @ti.kernel
    def _fused_cgs_update(self, j: ti.i32, w: ti.template()):
        """``w -= sum_k h[k] V[k]``, ``k <= j`` (see lesson L033)."""
        for I in ti.grouped(w):
            if ti.static(self.layout.kind == "scalar"):
                correction = ti.cast(0.0, self.dtype)
                for k in range(j + 1):
                    val_v = self._get_V_val(I, k)
                    correction += val_v * self.h_device[k]
                w[I] -= correction
            elif ti.static(self.layout.kind == "vector"):
                # component updates go through a local, no `w[I][c] -=`: see lesson L502
                w_I = w[I]
                for c in ti.static(range(self.layout.vec_dim)):
                    correction_c = ti.cast(0.0, self.dtype)
                    for k in range(j + 1):
                        val_v = self._get_V_val(I, k)
                        correction_c += val_v[c] * self.h_device[k]
                    w_I[c] -= correction_c
                w[I] = w_I
            else:
                w_I = w[I]
                for p in ti.static(range(self.layout.mat_dim)):
                    for q in ti.static(range(self.layout.mat_dim)):
                        correction_pq = ti.cast(0.0, self.dtype)
                        for k in range(j + 1):
                            val_v = self._get_V_val(I, k)
                            correction_pq += val_v[p, q] * self.h_device[k]
                        w_I[p, q] -= correction_pq
                w[I] = w_I

    @ti.kernel
    def _copy_h_to_H_column(self, j: ti.i32):
        for i in range(j + 1):
            self.H[i, j] = self.h_device[i]

    @ti.kernel
    def _add_h_to_H_column(self, j: ti.i32):
        for i in range(j + 1):
            self.H[i, j] += self.h_device[i]

    @ti.kernel
    def _compute_w_norm_and_store(self, j: ti.i32, w: ti.template()):
        """``H[j+1, j] = ||w||``, also written to ``res_norm``."""
        norm_sq = 0.0
        for I in ti.grouped(w):
            s = 0.0
            if ti.static(self.layout.kind == "scalar"):
                s = w[I] * w[I]
            elif ti.static(self.layout.kind == "vector"):
                s = w[I].dot(w[I])
            elif ti.static(self.layout.kind == "matrix"):
                for p in ti.static(range(self.layout.mat_dim)):
                    for q in ti.static(range(self.layout.mat_dim)):
                        s += w[I][p, q] * w[I][p, q]
            ti.atomic_add(norm_sq, s)

        h_next = ti.sqrt(norm_sq)
        self.H[j + 1, j] = h_next
        self.res_norm[None] = h_next

    @ti.kernel
    def _apply_previous_givens(self, j: ti.i32):
        """Apply the previous rotations to column ``j`` of ``H`` (serialized, on device)."""
        ti.loop_config(serialize=True)
        for i in range(j):
            temp = self.cs[i] * self.H[i, j] + self.sn[i] * self.H[i + 1, j]
            self.H[i + 1, j] = -self.sn[i] * self.H[i, j] + self.cs[i] * self.H[i + 1, j]
            self.H[i, j] = temp

    @ti.kernel
    def _generate_and_apply_new_givens(self, j: ti.i32):
        """Generate rotation ``j``, apply it to ``H`` and ``g``, and store ``|g[j+1]|``."""
        a = self.H[j, j]
        b = self.H[j + 1, j]

        cs_j = 0.0
        sn_j = 0.0

        # Both quotients are made safe before predication: ``ti.select`` may
        # evaluate both arms, so the raw zero pivot must never be a divisor.
        safe_a = ti.select(a == 0.0, 1.0, a)
        safe_b = ti.select(b == 0.0, 1.0, b)
        t_ab = a / safe_b
        sn_ab = 1.0 / ti.sqrt(1.0 + t_ab * t_ab)
        cs_ab = sn_ab * t_ab
        t_ba = b / safe_a
        cs_ba = 1.0 / ti.sqrt(1.0 + t_ba * t_ba)
        sn_ba = cs_ba * t_ba
        b_is_zero = b == 0.0
        b_dominates = ti.abs(b) > ti.abs(a)
        cs_j = ti.select(b_is_zero, 1.0, ti.select(b_dominates, cs_ab, cs_ba))
        sn_j = ti.select(b_is_zero, 0.0, ti.select(b_dominates, sn_ab, sn_ba))

        self.cs[j] = cs_j
        self.sn[j] = sn_j

        temp = cs_j * self.H[j, j] + sn_j * self.H[j + 1, j]
        self.H[j + 1, j] = -sn_j * self.H[j, j] + cs_j * self.H[j + 1, j]
        self.H[j, j] = temp

        g_j = cs_j * self.g[j] + sn_j * self.g[j + 1]
        self.g[j + 1] = -sn_j * self.g[j] + cs_j * self.g[j + 1]
        self.g[j] = g_j

        self.res_norm[None] = ti.abs(self.g[j + 1])

    @ti.kernel
    def _back_solve(self, m: ti.i32):
        """Serialized on-device back-substitution ``H y = g``.

        Nonfinite entries use the exponent-bit test ``finite_as``; Taichi's ordered
        ``!=`` is false for NaN (see lesson L315).
        """
        for k in range(m):
            self.y[k] = 0.0

        self.backsolve_ok[None] = 1
        h_scale = ti.cast(0.0, self.dtype)
        ti.loop_config(serialize=True)
        for i, j in ti.ndrange(self.restart, self.restart):
            if i < m and j >= i and j < m:
                value = self.H[i, j]
                if not finite_as(value, self.dtype):
                    self.backsolve_ok[None] = 0
                else:
                    h_scale = ti.max(h_scale, ti.abs(value))
        ti.loop_config(serialize=True)
        for i in range(m):
            value = self.g[i]
            if not finite_as(value, self.dtype):
                self.backsolve_ok[None] = 0
        pivot_rtol = ti.cast(64.0 * 1.1920928955078125e-7, self.dtype)
        if ti.static(self.dtype == ti.f64):
            pivot_rtol = ti.cast(64.0 * 2.220446049250313e-16, self.dtype)
        pivot_tol = pivot_rtol * ti.max(h_scale, ti.cast(1.0e-30, self.dtype))

        ti.loop_config(serialize=True)
        for k_inv in range(m):
            k = m - 1 - k_inv

            if self.backsolve_ok[None] == 1:
                s = self.g[k]
                for i in range(k + 1, m):
                    s -= self.H[k, i] * self.y[i]

                pivot = self.H[k, k]
                if ti.abs(pivot) <= pivot_tol or not finite_as(pivot, self.dtype):
                    self.backsolve_ok[None] = 0
                    self.y[k] = 0.0
                else:
                    value = s / pivot
                    if not finite_as(value, self.dtype):
                        self.backsolve_ok[None] = 0
                        self.y[k] = 0.0
                    else:
                        self.y[k] = value

    @ti.kernel
    def _accumulate_solution_fused(self, m: ti.i32, x: ti.template()):
        """``x += sum_k y[k] V[k]``, ``k < m``, in one kernel (see lesson L033)."""
        for I in ti.grouped(x):
            if ti.static(self.layout.kind == "scalar"):
                update = ti.cast(0.0, self.dtype)
                for k in range(m):
                    coeff = self.y[k]
                    if ti.abs(coeff) > 1e-30:
                        update += coeff * self._get_V_val(I, k)
                x[I] += update
            elif ti.static(self.layout.kind == "vector"):
                # component updates go through a local, no `x[I][c] +=`: see lesson L502
                x_I = x[I]
                for c in ti.static(range(self.layout.vec_dim)):
                    update_c = ti.cast(0.0, self.dtype)
                    for k in range(m):
                        coeff = self.y[k]
                        if ti.abs(coeff) > 1e-30:
                            update_c += coeff * self._get_V_val(I, k)[c]
                    x_I[c] += update_c
                x[I] = x_I
            else:
                x_I = x[I]
                for p in ti.static(range(self.layout.mat_dim)):
                    for q in ti.static(range(self.layout.mat_dim)):
                        update_pq = ti.cast(0.0, self.dtype)
                        for k in range(m):
                            coeff = self.y[k]
                            if ti.abs(coeff) > 1e-30:
                                update_pq += coeff * self._get_V_val(I, k)[p, q]
                        x_I[p, q] += update_pq
                x[I] = x_I

    @ti.kernel
    def _init_givens_state(self, beta: ti.f64):
        for i in range(self.restart + 1):
            self.g[i] = 0.0
        self.g[0] = beta

        for i in range(self.restart):
            self.cs[i] = 0.0
            self.sn[i] = 0.0

    @ti.kernel
    def _zero_H(self):
        for i, j in ti.ndrange(self.restart + 1, self.restart):
            self.H[i, j] = 0.0

    def solve(
        self,
        b,
        x,
        rtol: float = 1e-8,
        atol: float = 1e-12,
        maxiter: int = 500,
        precond: PreconditionerBase | None = None,
    ):
        self._begin_gmres_diagnostics()
        if self._A_apply is None:
            return self._finish_gmres(-1, 0, float("nan"))

        self.finalize()
        precond = precond or IdentityPreconditioner()
        self.set_preconditioner(precond)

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
        if not math.isfinite(beta) or beta <= 0.0:
            return self._finish_gmres(2, 0, initial_true_rnorm)

        self._copy_to_V(0, self.z0)
        self._scale_V(0, 1.0 / beta)

        total_iters = 0
        info = 1
        final_rnorm = initial_true_rnorm

        while total_iters < maxiter:
            m = min(self.restart, maxiter - total_iters)

            self._zero_H()
            self._init_givens_state(beta)

            converged = False
            candidate_needs_restart = False

            for j in range(m):
                self._copy_from_V(j, self.v_tmp)
                self._count_gmres_work("arnoldi_operator_applications")
                self.apply_A(self.w, self.v_tmp)
                self.apply_precond(self.w, self.w)

                self._fused_cgs_dot_atomic(j, self.w)
                self._fused_cgs_update(j, self.w)
                self._copy_h_to_H_column(j)

                if self.reorth:
                    self._fused_cgs_dot_atomic(j, self.w)
                    self._fused_cgs_update(j, self.w)
                    self._add_h_to_H_column(j)

                self._compute_w_norm_and_store(j, self.w)

                # First host sync: breakdown check.
                h_next = float(self.res_norm[None])

                if not math.isfinite(h_next):
                    return self._finish_gmres(2, total_iters + 1, final_rnorm)

                if h_next == 0.0:
                    self._apply_previous_givens(j)
                    self._generate_and_apply_new_givens(j)
                    self._back_solve(j + 1)
                    if int(self.backsolve_ok[None]) == 0:
                        self._count_gmres_work("singular_pivot_rejections")
                        return self._finish_gmres(2, total_iters + 1, final_rnorm)
                    self._accumulate_solution_fused(j + 1, x)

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

                self._copy_to_V(j + 1, self.w)
                self._scale_V(j + 1, 1.0 / h_next)

                self._apply_previous_givens(j)
                self._generate_and_apply_new_givens(j)

                # Second host sync: convergence check.
                res = float(self.res_norm[None])
                total_iters += 1

                if not math.isfinite(res):
                    return self._finish_gmres(2, total_iters, final_rnorm)

                if res <= max(atol, rtol * beta):
                    self._back_solve(j + 1)
                    if int(self.backsolve_ok[None]) == 0:
                        self._count_gmres_work("singular_pivot_rejections")
                        return self._finish_gmres(2, total_iters, final_rnorm)
                    self._accumulate_solution_fused(j + 1, x)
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

            self._back_solve(m)
            if int(self.backsolve_ok[None]) == 0:
                self._count_gmres_work("singular_pivot_rejections")
                return self._finish_gmres(2, total_iters, final_rnorm)
            self._accumulate_solution_fused(m, x)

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
