"""Primal-dual active-set VI solver that reuses the linear Krylov solvers on the free set.

Entry point: :class:`PDASVISolver`. The free-set operator is
``y = mask .* A (mask .* x)`` with ``mask = 1`` free, ``0`` active; lower-active
means ``d <= lb + eps_x and g > eps_g``, upper-active ``d >= ub - eps_x and g < -eps_g``.
The mask has one entry per component, so the components of a vector point are free or
active independently.
"""

import math
from typing import Any, Literal

import taichi as ti

from ..utils.backend import as_local
from ..utils.collective import DistributedReductionsUnsupported, refuse_distributed_inner_solver
from ..utils.reductions import finite_as, nonzero_as
from .base import (
    LANE_PG_COUNT,
    LANE_PG_MAX,
    LANE_PG_SQ,
    ConstrainedDamageBase,
    DamageLayout,
    admits_itself,
)


@ti.func
def _projected_gradient(d, g, lb, ub, eps_x, dtype: ti.template()):
    """``g`` free, ``min(g, 0)`` at the lower bound, ``max(g, 0)`` at the upper bound.

    A non-finite ``g`` is returned as it is, so the norms built from it are not finite either:
    ``ti.min(NaN, 0)`` is 0, which would count the entry as a satisfied bound.
    """
    pg = g
    if finite_as(g, dtype):
        if d <= lb + eps_x:
            pg = ti.min(g, 0.0)
        if d >= ub - eps_x:
            pg = ti.max(g, 0.0)
    return pg


class PDASVISolver(ConstrainedDamageBase):
    """PDAS for box-constrained damage with a CG / MINRES / GMRES inner solve.

    ``inner_solver`` injects a pre-built linear solver instead of ``inner_method``.

    With a ``space`` that spans several ranks or excludes entries, the inner solver is built
    on the same space, at construction. An injected one must be on the same space instance;
    where the space has one rank and owns every entry it may also have no space. On several
    ranks the status and residual that an injected solver returns are compared after each
    inner solve: a failure on one rank is a failure on all of them.
    """

    ROUTES_COLLECTIVE_SPACE = True

    def __init__(
        self,
        layout: DamageLayout,
        dtype=ti.f32,
        reduction_mode: str = "kahan",
        inner_method: Literal["cg", "minres", "gmres"] = "cg",
        inner_solver=None,
        *,
        reductions=None,
        space=None,
    ):
        if inner_solver is not None and space is None:
            refuse_distributed_inner_solver(type(self).__name__, inner_solver)
        super().__init__(layout, dtype, reduction_mode, reductions=reductions, space=space)
        self.inner_method = inner_method
        self._inner_solver = inner_solver
        self._inner_injected = inner_solver is not None
        self._inner_solver_finalized = False
        if space is None:
            return
        try:
            if inner_solver is not None:
                self._refuse_inner_off_space(inner_solver)
            if self._owned_only and self._deferred_error is None:
                self._create_inner_solver()
        except (ValueError, NotImplementedError) as exc:
            if not self._distributed:
                # Taichi runs no kernel while any field tree is still open.
                self.finalize()
                raise
            # Raised by the agreement of the next solve, on every rank.
            self._deferred_error = self._deferred_error or exc

    def _refuse_inner_off_space(self, inner) -> None:
        """Raise unless the injected ``inner`` reduces over the entries of ``self.space``."""
        inner_space = getattr(inner, "space", None)
        if inner_space is self.space:
            return
        if inner_space is None and not self._owned_only:
            refuse_distributed_inner_solver(type(self).__name__, inner)
            return
        raise DistributedReductionsUnsupported(
            f"{type(self).__name__}: its injected inner solver {type(inner).__name__} is not "
            "built on the same CollectiveSpace instance"
        )

    def _worst_inner_result(self, info, iterations, rnorm) -> tuple[int, int, float]:
        """The result of an inner solve that failed if it failed on any rank.

        One collective. The residual is NaN if it is not finite on some rank, else the largest.
        """
        rnorm = float(rnorm)
        finite = math.isfinite(rnorm)
        failed, nonfinite, iterations, rnorm = self.reductions.max_floats(
            (float(info != 0), float(not finite), float(iterations), rnorm if finite else 0.0)
        )
        return info or int(failed), int(iterations), math.nan if nonfinite > 0.0 else rnorm

    def allocate_workspace(self):
        """Allocate PDAS workspace fields."""
        self.g = self.build_field("g")

        self.mask_free = self._build_mask()
        self.mask_free_prev = self._build_mask()

        self.rhs_free = self.build_field("rhs_free")
        self.d_active_only = self.build_field("d_active_only")
        self.A_d_active = self.build_field("A_d_active")

        self.x_full_masked = self.build_field("x_full_masked")
        self.y_full_masked = self.build_field("y_full_masked")

        self.pg_norm2_field = ti.field(dtype=ti.f64, name="pg_norm2")
        self.mask_changed_field = ti.field(dtype=ti.u8, name="mask_changed")
        self.violations_count = ti.field(dtype=ti.i32, name="violations_count")
        self.free_dofs_count = ti.field(dtype=ti.i32, name="free_dofs_count")
        # On the solver's FieldsBuilder, not the root: ``finalize`` then allocates them, and a
        # solve allocates nothing.
        self._ensure_open_builder()
        self.builder.place(self.pg_norm2_field, self.mask_changed_field)
        self.builder.place(self.violations_count, self.free_dofs_count)

        self.place_fields(
            self.g,
            self.mask_free,
            self.mask_free_prev,
            self.rhs_free,
            self.d_active_only,
            self.A_d_active,
            self.x_full_masked,
            self.y_full_masked,
        )

        self._create_apply_mask_kernel()

    def _create_inner_solver(self):
        """Create (or finalize the injected) inner linear solver."""
        if self._inner_solver is not None:
            if not getattr(self._inner_solver, "_finalized", False):
                self._inner_solver.finalize()
            self._inner_solver_finalized = True
            return

        from ..linear.cg_pcg import CGPCGSolver
        from ..linear.gmres import GMRESSolver
        from ..linear.minres import MINRESSolver

        linear_layout = self.layout

        if self.inner_method == "cg":
            self._inner_solver = CGPCGSolver(
                linear_layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                space=self._owned_space,
            )
        elif self.inner_method == "minres":
            self._inner_solver = MINRESSolver(
                linear_layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                space=self._owned_space,
            )
        elif self.inner_method == "gmres":
            self._inner_solver = GMRESSolver(
                linear_layout,
                dtype=self.dtype,
                reduction_mode=self.reduction_mode,
                restart=20,
                space=self._owned_space,
            )
        else:
            raise ValueError(f"Unknown inner_method: {self.inner_method}")

        self._inner_solver.finalize()
        self._inner_solver_finalized = True

    @ti.kernel
    def _project_bounds(
        self,
        d: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.f32,
    ):
        """Clamp ``d`` into ``[lb, ub_scalar]``."""
        for I in ti.grouped(d):
            if ti.static(self.layout.kind == "scalar"):
                d[I] = ti.max(lb[I], ti.min(ub_scalar, d[I]))
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    d[I][c] = ti.max(lb[I][c], ti.min(ub_scalar, d[I][c]))

    @ti.kernel
    def _classify_active_set(
        self,
        mask: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.f32,
        eps_x: ti.f32,
        eps_g: ti.f32,
    ):
        """``mask = 0`` where lower- or upper-active (see module docstring), else 1."""
        for I in ti.grouped(d):
            if ti.static(self.layout.kind == "scalar"):
                d_val = d[I]
                g_val = g[I]
                lb_val = lb[I]

                is_free = ti.u8(1)

                if d_val <= lb_val + eps_x and g_val > eps_g:
                    is_free = ti.u8(0)

                if d_val >= ub_scalar - eps_x and g_val < -eps_g:
                    is_free = ti.u8(0)

                mask[I] = is_free
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    d_val = d[I][c]
                    g_val = g[I][c]
                    lb_val = lb[I][c]

                    is_free = ti.u8(1)
                    if d_val <= lb_val + eps_x and g_val > eps_g:
                        is_free = ti.u8(0)
                    if d_val >= ub_scalar - eps_x and g_val < -eps_g:
                        is_free = ti.u8(0)

                    mask[I][c] = is_free

    @ti.kernel
    def _count_mask_changes(
        self,
        mask_changed: ti.template(),
        mask_curr: ti.template(),
        mask_prev: ti.template(),
    ):
        """Set ``mask_changed`` to 1 if any mask entry differs."""
        mask_changed[None] = ti.u8(0)
        for I in ti.grouped(mask_curr):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            if ti.static(self.layout.kind == "scalar"):
                if mask_curr[I] != mask_prev[I]:
                    mask_changed[None] = ti.u8(1)
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    if mask_curr[I][c] != mask_prev[I][c]:
                        mask_changed[None] = ti.u8(1)

    @ti.kernel
    def _copy_mask(
        self,
        dst: ti.template(),
        src: ti.template(),
    ):
        """Copy a mask field."""
        for I in ti.grouped(src):
            dst[I] = src[I]

    @ti.kernel
    def _enforce_active_bounds(
        self,
        d: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.f32,
        g: ti.template(),
        mask_free: ti.template(),
        eps_g: ti.f32,
    ):
        """Pin active DOFs: ``g > eps_g`` to ``lb``, ``g < -eps_g`` to ``ub``, else the nearer bound."""
        for I in ti.grouped(d):
            if ti.static(self.layout.kind == "scalar"):
                if mask_free[I] == ti.u8(0):
                    if g[I] > eps_g:
                        d[I] = lb[I]
                    elif g[I] < -eps_g:
                        d[I] = ub_scalar
                    else:
                        d[I] = lb[I] if (d[I] - lb[I]) < (ub_scalar - d[I]) else ub_scalar
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    if mask_free[I][c] == ti.u8(0):
                        if g[I][c] > eps_g:
                            d[I][c] = lb[I][c]
                        elif g[I][c] < -eps_g:
                            d[I][c] = ub_scalar
                        else:
                            d[I][c] = (
                                lb[I][c]
                                if (d[I][c] - lb[I][c]) < (ub_scalar - d[I][c])
                                else ub_scalar
                            )

    @ti.kernel
    def _compute_projected_gradient_norm2_atomic(
        self,
        pg_norm2: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.f32,
        eps_x: ti.f32,
    ):
        """``||pg||^2`` via one scalar atomic (``"pairwise"`` mode).

        ``pg = g`` free, ``min(g, 0)`` at the lower bound, ``max(g, 0)`` at the
        upper bound; zero iff the KKT conditions hold.
        """
        pg_norm2[None] = 0.0

        for I in ti.grouped(d):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            if ti.static(self.layout.kind == "scalar"):
                d_val = d[I]
                g_val = g[I]
                lb_val = lb[I]

                pg_val = _projected_gradient(d_val, g_val, lb_val, ub_scalar, eps_x, self.dtype)

                ti.atomic_add(pg_norm2[None], pg_val * pg_val)
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    d_val = d[I][c]
                    g_val = g[I][c]
                    lb_val = lb[I][c]

                    pg_val = _projected_gradient(d_val, g_val, lb_val, ub_scalar, eps_x, self.dtype)

                    ti.atomic_add(pg_norm2[None], pg_val * pg_val)

    @ti.kernel
    def _compute_projected_gradient_norm2_partials(
        self,
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.f32,
        eps_x: ti.f32,
    ):
        """Two-phase projected-gradient norm² into lane 0 (one atomic per element)."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(d):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            acc = as_local(0.0, self.dtype)
            if ti.static(self.layout.kind == "scalar"):
                d_val = d[I]
                g_val = g[I]
                lb_val = lb[I]

                pg_val = _projected_gradient(d_val, g_val, lb_val, ub_scalar, eps_x, self.dtype)

                acc = pg_val * pg_val
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    d_val = d[I][c]
                    g_val = g[I][c]
                    lb_val = lb[I][c]

                    pg_val = _projected_gradient(d_val, g_val, lb_val, ub_scalar, eps_x, self.dtype)

                    acc += pg_val * pg_val
            ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], acc)

    def _compute_projected_gradient_norm2(self, pg_norm2, d, g, lb, ub_scalar: float, eps_x: float):
        """``pg_norm2[None] = ||P(d, g)||^2`` for the box-constrained KKT test."""
        if self.reduction_mode == "pairwise":
            self._compute_projected_gradient_norm2_atomic(pg_norm2, d, g, lb, ub_scalar, eps_x)
        else:
            self._compute_projected_gradient_norm2_partials(d, g, lb, ub_scalar, eps_x)
            self._reduce_lane(pg_norm2, self.dot_comp, 0)
        self._sum_over_ranks(pg_norm2)

    @ti.kernel
    def _projected_gradient_stats_partials(
        self,
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.f32,
        eps_x: ti.f32,
    ):
        """Lanes 0-2: ``sum pg^2``, ``#{pg != 0}``, ``max|pg|`` for the state-aware stop."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[LANE_PG_SQ, c * ti.static(self._partial_stride)] = 0.0
            self.acc_partials[LANE_PG_COUNT, c * ti.static(self._partial_stride)] = 0.0
            self.acc_partials[LANE_PG_MAX, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(d):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            acc = as_local(0.0, self.dtype)
            cnt = 0.0
            amax = as_local(0.0, self.dtype)
            if ti.static(self.layout.kind == "scalar"):
                d_val = d[I]
                g_val = g[I]
                lb_val = lb[I]

                pg_val = _projected_gradient(d_val, g_val, lb_val, ub_scalar, eps_x, self.dtype)

                acc = pg_val * pg_val
                if nonzero_as(pg_val, self.dtype):
                    cnt = 1.0
                amax = ti.abs(pg_val)
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    d_val = d[I][c]
                    g_val = g[I][c]
                    lb_val = lb[I][c]

                    pg_val = _projected_gradient(d_val, g_val, lb_val, ub_scalar, eps_x, self.dtype)

                    acc += pg_val * pg_val
                    if nonzero_as(pg_val, self.dtype):
                        cnt += 1.0
                    amax = ti.max(amax, ti.abs(pg_val))
            slot = self._partial_slot(self._lin_index(I))
            ti.atomic_add(self.acc_partials[LANE_PG_SQ, slot], acc)
            ti.atomic_add(self.acc_partials[LANE_PG_COUNT, slot], cnt)
            ti.atomic_max(self.acc_partials[LANE_PG_MAX, slot], amax)

    @ti.kernel
    def _projected_gradient_stats_atomic(
        self,
        out_sq: ti.template(),
        out_count: ti.template(),
        out_max: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.f32,
        eps_x: ti.f32,
    ):
        """Single-scalar-atomic form of :meth:`_projected_gradient_stats_partials` (``"pairwise"``)."""
        out_sq[None] = 0.0
        out_count[None] = 0.0
        out_max[None] = 0.0
        for I in ti.grouped(d):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            acc = as_local(0.0, self.dtype)
            cnt = 0.0
            amax = as_local(0.0, self.dtype)
            if ti.static(self.layout.kind == "scalar"):
                d_val = d[I]
                g_val = g[I]
                lb_val = lb[I]

                pg_val = _projected_gradient(d_val, g_val, lb_val, ub_scalar, eps_x, self.dtype)

                acc = pg_val * pg_val
                if nonzero_as(pg_val, self.dtype):
                    cnt = 1.0
                amax = ti.abs(pg_val)
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    d_val = d[I][c]
                    g_val = g[I][c]
                    lb_val = lb[I][c]

                    pg_val = _projected_gradient(d_val, g_val, lb_val, ub_scalar, eps_x, self.dtype)

                    acc += pg_val * pg_val
                    if nonzero_as(pg_val, self.dtype):
                        cnt += 1.0
                    amax = ti.max(amax, ti.abs(pg_val))
            ti.atomic_add(out_sq[None], acc)
            ti.atomic_add(out_count[None], cnt)
            ti.atomic_max(out_max[None], amax)

    def _projected_gradient_stats(
        self, d, g, lb, ub_scalar: float, eps_x: float
    ) -> tuple[float, int, float]:
        """``(||pg||_2, n_active, ||pg||_inf)`` for the box-constrained KKT test."""
        if self.reduction_mode == "pairwise":
            self._projected_gradient_stats_atomic(
                self.pg_norm2_field, self._pg_count, self._pg_max, d, g, lb, ub_scalar, eps_x
            )
        else:
            self._projected_gradient_stats_partials(d, g, lb, ub_scalar, eps_x)
            self._reduce_lane(self.pg_norm2_field, self.dot_comp, LANE_PG_SQ)
            self._reduce_lane(self._pg_count, self.dot_comp, LANE_PG_COUNT)
            self._reduce_lane_max(self._pg_max, LANE_PG_MAX)
        self._sum_over_ranks(self.pg_norm2_field, self._pg_count)
        self._max_over_ranks(self._pg_max)
        return (
            float(self.pg_norm2_field[None]) ** 0.5,
            self._as_count(self._pg_count[None]),
            float(self._pg_max[None]),
        )

    @ti.kernel
    def _count_kkt_violations(
        self,
        violations: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub_scalar: ti.f32,
        eps_x: ti.f32,
        eps_g: ti.f32,
    ):
        """Count bound DOFs whose gradient has the wrong sign (``|g| > eps_g``)."""
        violations[None] = 0

        for I in ti.grouped(d):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            if ti.static(self.layout.kind == "scalar"):
                d_val = d[I]
                g_val = g[I]
                lb_val = lb[I]

                if d_val <= lb_val + eps_x and g_val < -eps_g:
                    ti.atomic_add(violations[None], 1)

                if d_val >= ub_scalar - eps_x and g_val > eps_g:
                    ti.atomic_add(violations[None], 1)
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    d_val = d[I][c]
                    g_val = g[I][c]
                    lb_val = lb[I][c]

                    if d_val <= lb_val + eps_x and g_val < -eps_g:
                        ti.atomic_add(violations[None], 1)

                    if d_val >= ub_scalar - eps_x and g_val > eps_g:
                        ti.atomic_add(violations[None], 1)

    @ti.kernel
    def _count_free_dofs(
        self,
        count: ti.template(),
        mask: ti.template(),
    ):
        """Count free DOFs (components for vector layouts)."""
        count[None] = 0
        for I in ti.grouped(mask):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            if ti.static(self.layout.kind == "scalar"):
                if mask[I] == ti.u8(1):
                    ti.atomic_add(count[None], 1)
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    if mask[I][c] == ti.u8(1):
                        ti.atomic_add(count[None], 1)

    def _create_apply_mask_kernel(self):
        """Build the ``masked = mask .* full`` kernel (once, from allocate_workspace)."""

        @ti.kernel
        def _apply_mask_to_field(
            masked: ti.template(),
            full: ti.template(),
            mask: ti.template(),
        ):
            for I in ti.grouped(full):
                if ti.static(self.layout.kind == "scalar"):
                    if mask[I] == ti.u8(1):
                        masked[I] = full[I]
                    else:
                        masked[I] = 0.0
                else:
                    for c in ti.static(range(self.layout.vec_dim)):
                        if mask[I][c] == ti.u8(1):
                            masked[I][c] = full[I][c]
                        else:
                            masked[I][c] = 0.0

        self._apply_mask_kernel = _apply_mask_to_field

    def _create_masked_operator(self):
        """Matrix-free free-set operator ``y = mask .* A (mask .* x)`` for the inner solver."""

        def apply_A_free(y, x):
            self._apply_mask_kernel(self.x_full_masked, x, self.mask_free)

            self.apply_A(self.y_full_masked, self.x_full_masked)

            self._apply_mask_kernel(y, self.y_full_masked, self.mask_free)

        return apply_A_free

    def _build_reduced_rhs(self, d, lb):
        """``rhs_free = mask .* (b - A d_active)``, with ``d_active`` = d on active DOFs, 0 on free."""
        self._create_d_active_only(self.d_active_only, d, self.mask_free)

        self.apply_A(self.A_d_active, self.d_active_only)

        self._compute_b_eff(self.tmp, self._rhs, self.A_d_active)

        self._apply_mask_kernel(self.rhs_free, self.tmp, self.mask_free)

    @ti.kernel
    def _create_d_active_only(
        self,
        d_active: ti.template(),
        d: ti.template(),
        mask_free: ti.template(),
    ):
        """``d_active = d`` on active DOFs, 0 on free."""
        for I in ti.grouped(d):
            if ti.static(self.layout.kind == "scalar"):
                if mask_free[I] == ti.u8(0):
                    d_active[I] = d[I]
                else:
                    d_active[I] = 0.0
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    if mask_free[I][c] == ti.u8(0):
                        d_active[I][c] = d[I][c]
                    else:
                        d_active[I][c] = 0.0

    @ti.kernel
    def _compute_b_eff(
        self,
        b_eff: ti.template(),
        b: ti.template(),
        A_d_active: ti.template(),
    ):
        """``b_eff = b - A_d_active``."""
        for I in ti.grouped(b):
            if ti.static(self.layout.kind == "scalar"):
                b_eff[I] = b[I] - A_d_active[I]
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    b_eff[I][c] = b[I][c] - A_d_active[I][c]

    @admits_itself
    def solve(
        self,
        d: ti.template(),
        d_old: ti.template(),
        max_pdas_iter: int = 20,
        inner_maxiter: int = 200,
        tol_pdas: float = 1e-6,
        atol_state: float | None = None,
        inner_rtol: float = 1e-8,
        inner_atol: float = 1e-12,
        ub_scalar: float = 1.0,
        eps_x: float = 1e-8,
        eps_g: float = 1e-10,
        verbose: int = 1,
    ) -> dict[str, Any]:
        """Solve in place with PDAS.

        Args:
            tol_pdas: outer tolerance on ``||pg||_2``.
            atol_state: when given, replaces ``tol_pdas`` and the outer test uses
                ``min(||pg||_inf, ||pg||_2/sqrt(N_active))``, which does not grow
                with the moving set; mask stability and zero KKT violations are still required.
            eps_x, eps_g: bound and gradient classification tolerances.

        Returns:
            Dict with ``status`` (``"converged"``, ``"max_iters"``, ``"infeasible"``,
            ``"inner_failed"``, ``"nonfinite"``), iteration counts, ``pg_norm``/``pg_metric``
            and the threshold ``pg_thresh`` it is tested against, ``violations``,
            ``free_dofs_history`` and ``active_set_flips``. ``"max_iters"`` means the
            iterate left by the last of ``max_pdas_iter`` solves failed the test as well.
            ``"nonfinite"``: ``d``, ``d_old``, ``ub_scalar`` or the right-hand side is not
            finite (``d`` is then left as given), or the projected gradient or the inner
            residual is not finite.

        With a ``space`` every rank passes the same options (``verbose`` may differ); a
        difference raises ``CollectiveFailure`` on every rank before the first operator call.
        The counts, ``free_dofs_history`` included, are those of the whole problem.
        """
        self.finalize()
        max_pdas_iter, inner_maxiter = self._admit_solve(
            {"max_pdas_iter": max_pdas_iter, "inner_maxiter": inner_maxiter},
            {"d": d, "d_old": d_old},
            verbose=verbose,
            tol_pdas=tol_pdas,
            atol_state=atol_state,
            inner_rtol=inner_rtol,
            inner_atol=inner_atol,
            ub_scalar=ub_scalar,
            eps_x=eps_x,
            eps_g=eps_g,
            inner_solver=self.inner_method
            if self._inner_solver is None
            else type(self._inner_solver).__name__,
        )

        def report(status, pdas_iters, **values):
            out = {
                "status": status,
                "pdas_iters": pdas_iters,
                "total_inner_iters": 0,
                "pg_norm": float("nan"),
                "pg_metric": float("nan"),
                "pg_n_active": -1,
                "pg_inf_norm": float("nan"),
                "atol_state": atol_state,
                "pg_thresh": tol_pdas if atol_state is None else atol_state,
                "violations": -1,
                "free_dofs_history": [],
                "active_set_flips": 0,
            }
            out.update(values)
            return out

        # Checked before the projection, which would turn a non-finite start, bound or load
        # into a finite, feasible iterate. ``d`` is left as given.
        if self.has_nonfinite_input(d, d_old, ub_scalar):
            if verbose >= 1:
                print("PDAS VI: non-finite start, bound or load")
            return report("nonfinite", 0)

        if not self._inner_solver_finalized:
            self._create_inner_solver()

        apply_A_free = self._create_masked_operator()
        self._inner_solver.set_operator(apply_A_free)

        total_inner_iters = 0
        free_dofs_history = []
        active_set_flips = 0

        if verbose >= 1:
            print(f"\n{'=' * 70}")
            print("PDAS VI Solver")
            print(f"{'=' * 70}")
            print(f"Inner method: {self.inner_method}")
            print(f"Max PDAS iters: {max_pdas_iter}")
            print(f"PDAS tolerance: {tol_pdas:.2e}")
            print(f"Inner max iters: {inner_maxiter}")
            print(f"Inner rtol/atol: {inner_rtol:.2e} / {inner_atol:.2e}")
            print(f"Bounds: [{d_old}, {ub_scalar}]")
            print(f"eps_x/eps_g: {eps_x:.2e} / {eps_g:.2e}")
            print(f"{'=' * 70}\n")

        self._project_bounds(d, d_old, ub_scalar)

        self._initialize_mask(self.mask_free, 1)
        self._initialize_mask(self.mask_free_prev, 1)

        # ``pg_metric`` is what the outer test compares; the extra statistics keep
        # their "not measured" sentinels unless ``atol_state`` is set.
        pg_norm = float("inf")
        pg_metric = float("inf")
        pg_n_active = -1
        pg_inf = float("nan")
        violations = -1
        pg_thresh = tol_pdas if atol_state is None else atol_state

        # One test more than solves: the iterate left by the last solve is tested too, so a
        # solve that meets the tolerance on its last iteration reports "converged".
        for pdas_iter in range(max_pdas_iter + 1):
            self.compute_gradient(self.g, d)

            self._copy_mask(self.mask_free_prev, self.mask_free)
            self._classify_active_set(self.mask_free, d, self.g, d_old, ub_scalar, eps_x, eps_g)

            self._count_mask_changes(
                self.mask_changed_field,
                self.mask_free,
                self.mask_free_prev,
            )
            self._count_free_dofs(self.free_dofs_count, self.mask_free)
            # On several ranks the first is the number of ranks whose mask changed.
            changed, n_free = self._global_counts(self.mask_changed_field, self.free_dofs_count)
            mask_changed = changed > 0
            if mask_changed:
                active_set_flips += 1
            free_dofs_history.append(n_free)

            self._enforce_active_bounds(d, d_old, ub_scalar, self.g, self.mask_free, eps_g)

            if atol_state is None:
                self._compute_projected_gradient_norm2(
                    self.pg_norm2_field, d, self.g, d_old, ub_scalar, eps_x
                )
                pg_norm = ti.sqrt(self.pg_norm2_field[None])
                pg_metric = pg_norm
                pg_thresh = tol_pdas
            else:
                pg_norm, pg_n_active, pg_inf = self._projected_gradient_stats(
                    d, self.g, d_old, ub_scalar, eps_x
                )
                pg_metric = self.state_aware_residual(pg_norm, pg_n_active, pg_inf)
                pg_thresh = atol_state

            self._count_kkt_violations(
                self.violations_count, d, self.g, d_old, ub_scalar, eps_x, eps_g
            )
            (violations,) = self._global_counts(self.violations_count)

            if verbose >= 2:
                print(
                    f"PDAS iter {pdas_iter:3d}: "
                    f"pg_norm={pg_norm:.3e}, "
                    f"violations={violations:5d}, "
                    f"free_dofs={n_free:6d}, "
                    f"mask_changed={mask_changed}"
                )

            # A non-finite gradient (the operator or the load gave NaN/inf) ends the solve.
            if not (math.isfinite(pg_norm) and math.isfinite(pg_metric)):
                if verbose >= 1:
                    print(f"\nNon-finite gradient at PDAS iteration {pdas_iter}")
                return report(
                    "nonfinite",
                    min(pdas_iter + 1, max_pdas_iter),
                    total_inner_iters=total_inner_iters,
                    pg_norm=pg_norm,
                    pg_metric=pg_metric,
                    pg_n_active=pg_n_active,
                    pg_inf_norm=pg_inf,
                    violations=violations,
                    free_dofs_history=free_dofs_history,
                    active_set_flips=active_set_flips,
                )

            converged = not mask_changed and pg_metric <= pg_thresh and violations == 0

            if converged:
                if verbose >= 1:
                    print(f"\nConverged at PDAS iteration {pdas_iter}")
                    print(f"Final pg_norm: {pg_norm:.3e}")
                    print(f"Total inner iterations: {total_inner_iters}")

                return {
                    "status": "converged",
                    "pdas_iters": min(pdas_iter + 1, max_pdas_iter),
                    "total_inner_iters": total_inner_iters,
                    "pg_norm": pg_norm,
                    "pg_metric": pg_metric,
                    "pg_n_active": pg_n_active,
                    "pg_inf_norm": pg_inf,
                    "atol_state": atol_state,
                    "pg_thresh": pg_thresh,
                    "violations": violations,
                    "free_dofs_history": free_dofs_history,
                    "active_set_flips": active_set_flips,
                }

            if n_free == 0:
                if verbose >= 1:
                    print(f"\nAll DOFs active at iteration {pdas_iter}")

                status = "converged" if violations == 0 else "infeasible"
                return {
                    "status": status,
                    "pdas_iters": min(pdas_iter + 1, max_pdas_iter),
                    "total_inner_iters": total_inner_iters,
                    "pg_norm": pg_norm,
                    "pg_metric": pg_metric,
                    "pg_n_active": pg_n_active,
                    "pg_inf_norm": pg_inf,
                    "atol_state": atol_state,
                    "pg_thresh": pg_thresh,
                    "violations": violations,
                    "free_dofs_history": free_dofs_history,
                    "active_set_flips": active_set_flips,
                }

            if pdas_iter == max_pdas_iter:
                break

            self._build_reduced_rhs(d, d_old)

            self._zero_field(self.tmp2)

            inner_info, inner_iters, inner_rnorm = self._inner_solver.solve(
                self.rhs_free,
                self.tmp2,
                rtol=inner_rtol,
                atol=inner_atol,
                maxiter=inner_maxiter,
            )
            if self._inner_injected and self._distributed:
                # The solvers built here decide on global values; an injected one may not.
                inner_info, inner_iters, inner_rnorm = self._worst_inner_result(
                    inner_info, inner_iters, inner_rnorm
                )

            total_inner_iters += inner_iters

            if verbose >= 2:
                inner_status = "OK" if inner_info == 0 else "FAIL"
                print(
                    f"         Inner: status={inner_status}, "
                    f"iters={inner_iters:3d}, rnorm={inner_rnorm:.3e}"
                )

            if not math.isfinite(float(inner_rnorm)):
                if verbose >= 1:
                    print(f"\nNon-finite inner residual at PDAS iteration {pdas_iter}")
                return report(
                    "nonfinite",
                    min(pdas_iter + 1, max_pdas_iter),
                    total_inner_iters=total_inner_iters,
                    pg_norm=pg_norm,
                    pg_metric=pg_metric,
                    pg_n_active=pg_n_active,
                    pg_inf_norm=pg_inf,
                    violations=violations,
                    free_dofs_history=free_dofs_history,
                    active_set_flips=active_set_flips,
                )

            if inner_info != 0:
                if verbose >= 1:
                    print(f"\nInner solver failed at PDAS iteration {pdas_iter}")
                    print(f"Inner info: {inner_info}")

                return {
                    "status": "inner_failed",
                    "pdas_iters": min(pdas_iter + 1, max_pdas_iter),
                    "total_inner_iters": total_inner_iters,
                    "pg_norm": pg_norm,
                    "pg_metric": pg_metric,
                    "pg_n_active": pg_n_active,
                    "pg_inf_norm": pg_inf,
                    "atol_state": atol_state,
                    "pg_thresh": pg_thresh,
                    "violations": violations,
                    "free_dofs_history": free_dofs_history,
                    "active_set_flips": active_set_flips,
                }

            self._update_d_from_free(d, self.tmp2, self.mask_free)

            # Re-project to remove numerical drift.
            self._project_bounds(d, d_old, ub_scalar)

        if verbose >= 1:
            print(f"\nMax PDAS iterations ({max_pdas_iter}) reached")
            print(f"Final pg_norm: {pg_norm:.3e}")
            print(f"Total inner iterations: {total_inner_iters}")

        return {
            "status": "max_iters",
            "pdas_iters": max_pdas_iter,
            "total_inner_iters": total_inner_iters,
            "pg_norm": pg_norm,
            "pg_metric": pg_metric,
            "pg_n_active": pg_n_active,
            "pg_inf_norm": pg_inf,
            "atol_state": atol_state,
            "pg_thresh": pg_thresh,
            "violations": violations,
            "free_dofs_history": free_dofs_history,
            "active_set_flips": active_set_flips,
        }

    @ti.kernel
    def _initialize_mask(
        self,
        mask: ti.template(),
        value: ti.u8,
    ):
        """Fill ``mask`` with ``value``."""
        for I in ti.grouped(mask):
            if ti.static(self.layout.kind == "scalar"):
                mask[I] = value
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    mask[I][c] = value

    @ti.kernel
    def _update_d_from_free(
        self,
        d: ti.template(),
        d_free: ti.template(),
        mask: ti.template(),
    ):
        """``d = d_free`` on the free set."""
        for I in ti.grouped(d):
            if ti.static(self.layout.kind == "scalar"):
                if mask[I] == ti.u8(1):
                    d[I] = d_free[I]
            else:
                for c in ti.static(range(self.layout.vec_dim)):
                    if mask[I][c] == ti.u8(1):
                        d[I][c] = d_free[I][c]
