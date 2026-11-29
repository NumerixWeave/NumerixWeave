import math
import warnings

import taichi as ti

from ..utils.snode_trees import finalize_tree
from .base import (
    IdentityPreconditioner,
    LayoutSpec,
    LinearSolverBase,
    PreconditionerBase,
)


@ti.data_oriented
class GMRESSolverFast(LinearSolverBase):
    """Experimental per-coefficient MGS GMRES variant; use :class:`GMRESSolver` for the public API."""

    def __init__(
        self,
        layout: LayoutSpec,
        dtype=ti.f64,
        reduction_mode="kahan",
        restart: int = 20,
        use_mgs: bool = True,
        reorth: bool = False,
        residual_replace_period: int = 0,
        name="GMRES",
    ):
        assert restart >= 2, "restart must be >= 2"
        assert restart <= 100, (
            "restart > 100 causes severe performance issues (quadratic kernel calls)"
        )

        if restart > 40:
            warnings.warn(
                f"GMRES restart={restart} is large and may cause timeouts. "
                "Kernel calls per iteration grow as O(restart²). "
                "Consider using restart=20 or restart=30.",
                UserWarning,
                stacklevel=2,
            )

        self.restart = restart
        self.use_mgs = use_mgs
        self.reorth = reorth
        self.residual_replace_period = residual_replace_period
        super().__init__(layout=layout, dtype=dtype, reduction_mode=reduction_mode, name=name)

    def allocate_workspace(self):
        self.w = self.build_field("w")
        self.r0 = self.build_field("r0")
        self.z0 = self.build_field("z0")
        self.v_tmp = self.build_field("v_tmp")
        self.w_cgs = self.build_field("w_cgs")

        # Scalar layouts: Vector.field so V.get_scalar_field(k) is a zero-copy view;
        # vector/matrix layouts: a (restart+1, *dims) field and copies.
        if self.layout.kind == "scalar":
            self.V = ti.Vector.field(self.restart + 1, dtype=self.dtype, name="V_basis")
            self.builder.dense(self.layout.axes(), self.layout.dims).place(self.V)
            self._V_uses_get_scalar_field = True
        elif self.layout.kind == "vector":
            self.V = ti.Vector.field(self.layout.vec_dim, dtype=self.dtype, name="V_basis")
            v_dims = (self.restart + 1, *self.layout.dims)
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
            v_dims = (self.restart + 1, *self.layout.dims)
            if self.layout.axes() == ti.i:
                v_axes = ti.ij
            elif self.layout.axes() == ti.ij:
                v_axes = ti.ijk
            elif self.layout.axes() == ti.ijk:
                v_axes = ti.ijkl
            self.builder.dense(v_axes, v_dims).place(self.V)
            self._V_uses_get_scalar_field = False

        self.h_device = ti.field(dtype=self.dtype, name="h_device")
        self.builder.dense(ti.i, self.restart + 1).place(self.h_device)

        self.place_fields(self.w, self.r0, self.z0, self.v_tmp, self.w_cgs)
        self.fields = finalize_tree(self.builder)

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

    @ti.kernel
    def _copy_to_V(self, k: ti.i32, src: ti.template()):
        for I in ti.grouped(src):
            if ti.static(self.layout.kind == "scalar"):
                self.V[I][k] = src[I]
            else:
                if ti.static(self.layout.ndim == 1):
                    self.V[k, I] = src[I]
                elif ti.static(self.layout.ndim == 2):
                    self.V[k, I[0], I[1]] = src[I]
                elif ti.static(self.layout.ndim == 3):
                    self.V[k, I[0], I[1], I[2]] = src[I]

    @ti.kernel
    def _copy_from_V(self, k: ti.i32, dst: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = self._get_V_val(k, I)

    @ti.kernel
    def _scale_V(self, k: ti.i32, alpha: ti.f64):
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
            return self.V.get_scalar_field(k)
        else:
            self._copy_from_V(k, self.v_tmp)
            return self.v_tmp

    @ti.func
    def _calc_prod(self, k: ti.i32, w: ti.template(), I: ti.template()) -> ti.f64:
        val_v = self._get_V_val(k, I)
        prod = 0.0
        if ti.static(self.layout.kind == "scalar"):
            prod = val_v * w[I]
        elif ti.static(self.layout.kind == "vector"):
            prod = val_v.dot(w[I])
        elif ti.static(self.layout.kind == "matrix"):
            for p in ti.static(range(self.layout.mat_dim)):
                for q in ti.static(range(self.layout.mat_dim)):
                    prod += val_v[p, q] * w[I][p, q]
        return prod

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
            prod = self._calc_prod(k, w, I)
            ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], prod)

    def _dot_V(self, k: int, w):
        if self.reduction_mode == "pairwise":
            self._dot_V_pairwise(k, w)
        else:
            self._dot_V_partials(k, w)
            self._reduce_lane(self.dot_acc, self.dot_comp, 0)

        ti.sync()
        return float(self.dot_acc[None])

    @ti.kernel
    def _axpy_V(self, k: ti.i32, alpha: ti.f64, dst: ti.template()):
        for I in ti.grouped(dst):
            val_v = self._get_V_val(k, I)
            dst[I] += alpha * val_v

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

    def orthonormalize_mgs_with_views(self, j: int, H: list[list[float]]) -> float:
        """Sequential MGS through :meth:`_get_V_view` (more stable, slower)."""
        for i in range(j + 1):
            V_i = self._get_V_view(i)
            hij = self.dot(self.w, V_i)
            H[i][j] = hij
            if abs(hij) > 1e-30:
                self._axpy(self.w, -hij, V_i)

        h_next = self.norm2(self.w)

        if self.reorth and h_next > 0:
            for i in range(j + 1):
                V_i = self._get_V_view(i)
                corr = self.dot(self.w, V_i)
                H[i][j] += corr
                if abs(corr) > 1e-30:
                    self._axpy(self.w, -corr, V_i)
            h_next = self.norm2(self.w)

        return h_next

    def orthonormalize(self, j: int, H: list[list[float]]) -> float:
        return self.orthonormalize_mgs(j, H)

    def accumulate_solution(self, x, y_host: list[float]):
        """``x += sum_i y[i] V[i]``."""
        for i, yi in enumerate(y_host):
            if abs(yi) > 1e-30:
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
        cs_j, sn_j = GMRESSolverFast.generate_givens(H_col[j], H_col[j + 1])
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
