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
class GMRESSolver(LinearSolverBase):
    """Restarted left-preconditioned GMRES with a monolithic Krylov basis and block-MGS Arnoldi.

    Convergence is certified on the TRUE residual; ``solve`` returns
    ``(info, iters, rnorm)`` (0 converged, 1 maxiter, 2 breakdown/non-finite, -1 no operator).
    """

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
    ):
        # ``restart`` is the effective cycle length; ``max_restart`` the basis capacity
        # that escalate_restart() may grow it to without reallocating.
        if max_restart is None:
            max_restart = restart
        assert restart >= 2, "restart must be >= 2"
        assert max_restart >= restart, "max_restart must be >= restart"
        assert max_restart <= 100, (
            "max_restart > 100 causes severe performance issues (quadratic kernel calls)"
        )

        # Warn on the effective restart (O(restart^2) launches per cycle), not on the
        # capacity, which is only paid when stagnation recovery escalates into it.
        if restart > 40:
            warnings.warn(
                f"GMRES restart={restart} is large and may cause timeouts. "
                "Kernel calls per iteration grow as O(restart²). "
                "Consider using restart=20 or restart=30.",
                UserWarning,
                stacklevel=2,
            )

        self.restart = restart
        self._base_restart = restart
        self._max_restart = max_restart
        self.use_mgs = use_mgs
        self.reorth = reorth
        self.residual_replace_period = residual_replace_period
        # Test seam: False uses the per-i _dot_V / _axpy_V MGS loop instead of block-MGS.
        self._block_mgs = True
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
            self.V = ti.Vector.field(self._max_restart + 1, dtype=self.dtype, name="V_basis")
            self.builder.dense(self.layout.axes(), self.layout.dims).place(self.V)
            self._V_uses_get_scalar_field = True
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

        self.h_device = ti.field(dtype=self.dtype, name="h_device")
        self.builder.dense(ti.i, self._max_restart + 1).place(self.h_device)

        self.place_fields(self.w, self.r0, self.z0, self.v_tmp, self.w_cgs)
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
    def _scale_V(self, k: ti.i32, alpha: float):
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
    def _axpy_V(self, k: ti.i32, alpha: float, dst: ti.template()):
        for I in ti.grouped(dst):
            val_v = self._get_V_val(k, I)
            dst[I] += alpha * val_v

    # Block-MGS: one block-dot + one block-axpy per Arnoldi step (3 launches instead of
    # 2(j+1)), optional CGS2 re-orthogonalization when ||w_after|| < 0.7 ||w_before||.
    # Loop scalars are runtime ints, never ti.template(): see lesson L034

    def _partials_lanes_needed(self) -> int:
        """One partials lane per Arnoldi coefficient (``max_restart + 1``, at least 2)."""
        return max(2, self._max_restart + 1)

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
            col = self._partial_slot(self._lin_index(I))
            for i in range(j + 1):
                prod = self._calc_prod(i, w, I)
                ti.atomic_add(self.acc_partials[i, col], prod)

    def _arnoldi_block_dot(self, j: int, w):
        """``h_device[i] = (V[:, i] · w)`` for ``i`` in ``[0, j]``."""
        if self.reduction_mode == "pairwise":
            self._arnoldi_block_dot_atomic(j, w)
        else:
            self._arnoldi_block_dot_partials(j, w)
            self._reduce_lanes_into(self.h_device, j + 1)

    @ti.kernel
    def _arnoldi_block_axpy(self, j: int, w: ti.template()):
        """``w -= sum_{i <= j} h_device[i] V[:, i]``; entries above ``j`` are stale and unread."""
        for I in ti.grouped(w):
            for i in range(j + 1):
                val_v = self._get_V_val(i, I)
                w[I] -= self.h_device[i] * val_v

    def _h_device_to_H_column(self, j: int, H: list[list[float]]) -> None:
        """Copy ``h_device[0..j]`` into ``H[:, j]`` with one host transfer."""
        h_vals = self.h_device.to_numpy()
        for i in range(j + 1):
            H[i][j] = float(h_vals[i])

    def orthonormalize_block_mgs(self, j: int, H: list[list[float]]) -> float:
        """Block-MGS Arnoldi step; returns ``||w||`` after orthogonalization.

        With ``reorth`` the block pass repeats once (CGS2) when
        ``||w_after|| < 0.7 ||w_before||``; without it this is classical GS, which
        loses orthogonality on ill-conditioned operators.
        """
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
        if self._block_mgs:
            return self.orthonormalize_block_mgs(j, H)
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
        self._begin_gmres_diagnostics()
        if self._A_apply is None:
            return self._finish_gmres(-1, 0, float("nan"))

        self.finalize()
        precond = precond or IdentityPreconditioner()
        self.set_preconditioner(precond)
        pivot_rtol = (
            64.0 * 1.1920928955078125e-7 if self.dtype == ti.f32 else 64.0 * 2.220446049250313e-16
        )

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
