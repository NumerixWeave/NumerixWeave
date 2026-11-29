"""GMRES with fused classical Gram-Schmidt kernels (:class:`GMRESSolverFused`).

The Krylov basis is spatial-major, ``V[i, j, k, m]`` with the basis index last;
the block dot uses atomics or, with ``use_two_phase``, a per-cell buffer.
"""

import math

import taichi as ti

from ..utils.snode_trees import finalize_tree
from .base import (
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    PreconditionerBase,
)


@ti.data_oriented
class GMRESSolverFused(LinearSolverBase):
    """GMRES with fused CGS2 (all ``j+1`` dots in one kernel, one fused update)."""

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        restart: int = 30,
        use_two_phase: bool = False,  # False: atomics; True: per-cell buffer, no atomics
        reorth: bool = True,
        name="GMRES_Fused",
    ):
        assert restart >= 2
        assert restart <= 100, "restart > 100 not recommended"

        self.restart = restart
        self.use_two_phase = use_two_phase
        self.reorth = reorth
        super().__init__(layout=layout, dtype=dtype, reduction_mode=reduction_mode, name=name)

    def allocate_workspace(self):
        """Allocate workspace and the spatial-major basis (restart index last)."""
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

        self.h_device = ti.field(dtype=self.dtype, name="h_device")
        self.builder.dense(ti.i, self.restart + 1).place(self.h_device)

        if self.use_two_phase:
            self.h_buffer = ti.field(dtype=self.dtype, name="h_buffer")
            if self.layout.ndim == 1:
                self.builder.dense(ti.ij, (nx, self.restart + 1)).place(self.h_buffer)
            elif self.layout.ndim == 2:
                self.builder.dense(ti.ijk, (nx, ny, self.restart + 1)).place(self.h_buffer)
            elif self.layout.ndim == 3:
                self.builder.dense(ti.ijkl, (nx, ny, nz, self.restart + 1)).place(self.h_buffer)

        self.place_fields(self.w, self.r0, self.z0, self.v_tmp)
        self.fields = finalize_tree(self.builder)

    @ti.func
    def _get_V_val(self, I: ti.template(), k: ti.i32):
        """``V[I..., k]``."""
        val = ti.cast(0.0, self.dtype)
        if ti.static(self.layout.kind == "vector"):
            val = ti.Vector.zero(self.dtype, self.layout.vec_dim)
        elif ti.static(self.layout.kind == "matrix"):
            val = ti.Matrix.zero(self.dtype, self.layout.mat_dim, self.layout.mat_dim)

        if ti.static(self.layout.ndim == 1):
            val = self.V[I, k]
        elif ti.static(self.layout.ndim == 2):
            val = self.V[I[0], I[1], k]
        elif ti.static(self.layout.ndim == 3):
            val = self.V[I[0], I[1], I[2], k]
        return val

    @ti.func
    def _set_V_val(self, I: ti.template(), k: ti.i32, val: ti.template()):
        """``V[I..., k] = val``."""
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
        for I in ti.grouped(self.w):
            val = self._get_V_val(I, k)
            self._set_V_val(I, k, val * alpha)

    @ti.kernel
    def _fused_cgs_dot_atomic(self, j: int, w: ti.template()):
        """``h_device[k] = <V[k], w>`` for ``k <= j`` in one kernel via atomics (contention on large grids)."""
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
    def _fused_cgs_dot_phase1(self, j: int, w: ti.template()):
        """Phase 1: per-cell products into ``h_buffer`` (unique writes, no atomics)."""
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

                if ti.static(self.layout.ndim == 1):
                    self.h_buffer[I, k] = prod
                elif ti.static(self.layout.ndim == 2):
                    self.h_buffer[I[0], I[1], k] = prod
                elif ti.static(self.layout.ndim == 3):
                    self.h_buffer[I[0], I[1], I[2], k] = prod

    @ti.kernel
    def _fused_cgs_dot_phase2(self, j: int):
        """Phase 2: reduce ``h_buffer`` over the grid into ``h_device``."""
        for k in range(j + 1):
            total = 0.0
            for I in ti.grouped(self.w):
                if ti.static(self.layout.ndim == 1):
                    total += self.h_buffer[I, k]
                elif ti.static(self.layout.ndim == 2):
                    total += self.h_buffer[I[0], I[1], k]
                elif ti.static(self.layout.ndim == 3):
                    total += self.h_buffer[I[0], I[1], I[2], k]
            self.h_device[k] = total

    @ti.kernel
    def _fused_cgs_update(self, j: int, w: ti.template()):
        """``w -= sum_{k <= j} h_device[k] V[k]`` in one kernel."""
        for I in ti.grouped(w):
            correction = ti.cast(0.0, self.dtype)
            if ti.static(self.layout.kind == "vector"):
                correction = ti.Vector.zero(self.dtype, self.layout.vec_dim)
            elif ti.static(self.layout.kind == "matrix"):
                correction = ti.Matrix.zero(self.dtype, self.layout.mat_dim, self.layout.mat_dim)

            for k in range(j + 1):
                val_v = self._get_V_val(I, k)
                coeff = self.h_device[k]
                correction += val_v * coeff

            w[I] -= correction

    def orthonormalize_cgs(self, j: int, H: list[list[float]]) -> float:
        """Fused CGS with one re-orthogonalization (CGS2) when ``reorth``; returns ``||w||``."""
        if self.use_two_phase:
            self._fused_cgs_dot_phase1(j, self.w)
            self._fused_cgs_dot_phase2(j)
        else:
            self._fused_cgs_dot_atomic(j, self.w)

        self._fused_cgs_update(j, self.w)

        h_vals = self.h_device.to_numpy()
        for i in range(j + 1):
            H[i][j] = h_vals[i]

        h_next = self.norm2(self.w)

        if self.reorth and h_next > 0:
            if self.use_two_phase:
                self._fused_cgs_dot_phase1(j, self.w)
                self._fused_cgs_dot_phase2(j)
            else:
                self._fused_cgs_dot_atomic(j, self.w)

            self._fused_cgs_update(j, self.w)

            h_vals_corr = self.h_device.to_numpy()
            for i in range(j + 1):
                H[i][j] += h_vals_corr[i]

            h_next = self.norm2(self.w)

        return h_next

    @ti.kernel
    def _accumulate_V(self, k: ti.i32, alpha: ti.f64, x: ti.template()):
        """``x += alpha V[k]``."""
        for I in ti.grouped(x):
            val_v = self._get_V_val(I, k)
            x[I] += alpha * val_v

    def accumulate_solution(self, x, y_host: list[float]):
        """``x += sum_i y[i] V[i]``."""
        for i, yi in enumerate(y_host):
            if abs(yi) > 1e-30:
                self._accumulate_V(i, yi, x)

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
        cs_j, sn_j = GMRESSolverFused.generate_givens(H_col[j], H_col[j + 1])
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
        """Solve the rotated triangular system; see lesson L315."""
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
        self._begin_gmres_diagnostics()
        if self._A_apply is None:
            return self._finish_gmres(-1, 0, float("nan"))

        self.finalize()
        precond = precond or IdentityPreconditioner()
        self.set_preconditioner(precond)
        pivot_rtol = (
            64.0 * 1.1920928955078125e-7 if self.dtype == ti.f32 else 64.0 * 2.220446049250313e-16
        )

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

            H = [[0.0] * m for _ in range(m + 1)]
            cs: list[float] = []
            sn: list[float] = []
            g = [0.0] * (m + 1)
            g[0] = beta

            converged = False
            candidate_needs_restart = False

            for j in range(m):
                self._copy_from_V(j, self.v_tmp)
                self._count_gmres_work("arnoldi_operator_applications")
                self.apply_A(self.w, self.v_tmp)
                self.apply_precond(self.w, self.w)

                h_next = self.orthonormalize_cgs(j, H)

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

                if res <= max(atol, rtol * beta):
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
