"""Base class for box-constrained phase-field damage solvers.

Solves ``min_d 0.5 d^T A d - b^T d`` s.t. ``lb <= d <= ub`` with a matrix-free SPD
``A``; ``lb = d_old`` (irreversibility), ``ub = 1`` or a per-dof cap field.
Entry points: :class:`ConstrainedDamageBase`, ``DamageLayout``, ``get_dot_log``.
"""

import os
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import taichi as ti

from ..utils.backend import resolve_reduce_dtype
from ..utils.collective import ReductionProvider, resolve_reductions
from ..utils.layout import Layout
from ..utils.partials import TwoPhasePartialsMixin
from ..utils.snode_trees import finalize_tree, place_each

# Opt-in call-site counter; env read once at import, zero cost when unset.
_DOT_TRACE: bool = bool(os.environ.get("TISOLVERS_DOT_TRACE", ""))

_dot_call_log = Counter() if _DOT_TRACE else None
_dot_time_log = {} if _DOT_TRACE else None


def _record_dot(solver_name: str, label: str, elapsed_s: float) -> None:
    """Increment the per-call-site counter (only when _DOT_TRACE)."""
    key = (solver_name, label)
    _dot_call_log[key] += 1  # type: ignore[index]
    _dot_time_log[key] = _dot_time_log.get(key, 0.0) + elapsed_s  # type: ignore[index]


def get_dot_log() -> dict[tuple[str, str], dict]:
    """Snapshot ``{(solver, label): {calls, total_s}}``; empty when tracing is off."""
    if not _DOT_TRACE:
        return {}
    assert _dot_call_log is not None and _dot_time_log is not None
    return {
        k: {"calls": _dot_call_log[k], "total_s": _dot_time_log.get(k, 0.0)}
        for k in set(_dot_call_log) | set(_dot_time_log)
    }


def reset_dot_log() -> None:
    """Clear the call-site log."""
    if _DOT_TRACE:
        assert _dot_call_log is not None and _dot_time_log is not None
        _dot_call_log.clear()
        _dot_time_log.clear()


DamageLayout = Layout

# Partials-bank lane map (utils.partials.TwoPhasePartialsMixin). Lane 0 MUST stay 0:
# ``_dot_partials`` and the fused kernels write it by literal.
LANE_PG_SQ = 0  #: sum of r_i^2 over the grid (r = projected-gradient residual)
LANE_PG_COUNT = 1  #: count of voxels with r_i != 0 ("moving" / not pinned)
LANE_PG_MAX = 2  #: max |r_i| over the grid
LANE_DELTA_MAX = 3  #: running max |d_new - d| across a check interval
LANE_RESTART_DOT = 4  #: g . (d_new - d), the gradient restart test
LANE_KKT_RAW_SQ = 5  #: sum |g_i|^2 over every component
LANE_KKT_FREE_SQ = 6  #: sum |g_i|^2 on KKT-free components only
LANE_KKT_FREE_COUNT = 7  #: number of KKT-free components
LANE_KKT_LOWER_COUNT = 8  #: number of lower-active components
LANE_KKT_UPPER_COUNT = 9  #: number of upper-active components
_N_DAMAGE_LANES = 10


@ti.data_oriented
class ConstrainedDamageBase(TwoPhasePartialsMixin):
    """Base for box-constrained damage solvers (FISTA, PDAS+CG, hybrid).

    Subclasses implement :meth:`allocate_workspace` and :meth:`solve`; the
    operator comes from :meth:`set_operator`, the RHS from :meth:`set_rhs`.
    """

    def __init__(
        self,
        layout: DamageLayout,
        dtype=ti.f32,
        reduction_mode: str = "kahan",
        name: str = "ConstrainedDamageSolver",
        *,
        reductions: ReductionProvider | None = None,
    ):
        """
        Args:
            dtype: field dtype; f32 by default (memory/throughput), reductions
                still accumulate in f64 where the backend has it.
            reduction_mode: ``"kahan"`` (two-phase partitioned, compensated) or
                ``"pairwise"`` (single-scalar ``ti.atomic_add``).
            reductions: a reduction provider (:mod:`tisolvers.utils.collective`); ``None``
                is the serial identity. This solver's reductions are not routed, so a
                provider with ``world_size() > 1`` raises ``DistributedReductionsUnsupported``
                before anything is allocated.
        """
        self.reductions = resolve_reductions(reductions, solver=type(self).__name__, routed=False)
        assert reduction_mode in ("pairwise", "kahan")
        assert layout.kind in ("scalar", "vector")

        self.layout = layout
        self._kind = layout.kind
        self._vdim = layout.vec_dim
        self.dtype = dtype
        self.name = name
        self.reduction_mode = reduction_mode
        self.builder = ti.FieldsBuilder()
        self._finalized = False
        self.fields = None

        self._apply_A: Callable[[Any, Any], None] | None = None
        self._rhs: Any | None = None
        # Reduction scalars: f64 even for f32 fields; ``self.dtype`` on Metal/Vulkan (no f64 in SPIR-V).
        self._reduce_dtype = resolve_reduce_dtype(self.dtype)
        self.dot_acc = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_dot_acc")
        self.dot_comp = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_dot_comp")
        self._ub_scalar = ti.field(dtype=self.dtype, name=f"{self.name}_ub_scalar")
        self._step_scalar = ti.field(dtype=self.dtype, name=f"{self.name}_step_scalar")
        self._eps_scalar = ti.field(dtype=self.dtype, name=f"{self.name}_eps_scalar")
        self._violation_count = ti.field(dtype=ti.i32, name=f"{self.name}_violation_count")
        self._pg_count = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_pg_count")
        self._pg_max = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_pg_max")
        self._delta_max = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_delta_max")
        self._restart_dot = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_restart_dot")
        self._kkt_raw_sq = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_kkt_raw_sq")
        self._kkt_free_sq = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_kkt_free_sq")
        self._kkt_free_count = ti.field(
            dtype=self._reduce_dtype, name=f"{self.name}_kkt_free_count"
        )
        self._kkt_lower_count = ti.field(
            dtype=self._reduce_dtype, name=f"{self.name}_kkt_lower_count"
        )
        self._kkt_upper_count = ti.field(
            dtype=self._reduce_dtype, name=f"{self.name}_kkt_upper_count"
        )

        self._total_elements = 1
        for d in self.layout.dims:
            self._total_elements *= d

        self._init_partials(self.builder, lanes=_N_DAMAGE_LANES)

        self.builder.place(
            self.dot_acc,
            self.dot_comp,
            self._ub_scalar,
            self._step_scalar,
            self._eps_scalar,
            self._violation_count,
            self._pg_count,
            self._pg_max,
            self._delta_max,
            self._restart_dot,
            self._kkt_raw_sq,
            self._kkt_free_sq,
            self._kkt_free_count,
            self._kkt_lower_count,
            self._kkt_upper_count,
        )
        self.tmp = self.build_field("tmp")
        self.tmp2 = self.build_field("tmp2")
        self.place_fields(self.tmp, self.tmp2)

        self.diagnostics = {
            "iterations": 0,
            "residual_norm": 0.0,
            "constraint_violations": 0,
            "wall_time": 0.0,
            "converged": False,
        }

        self.allocate_workspace()

    def finalize(self):
        """Finalize the field builder (idempotent)."""
        if self.builder is not None and not getattr(self.builder, "finalized", False):
            self.fields = finalize_tree(self.builder)
        self._finalized = getattr(self.builder, "finalized", False)
        return self.fields

    def _ensure_open_builder(self):
        if self.builder is None or getattr(self.builder, "finalized", False):
            self.builder = ti.FieldsBuilder()
            self._finalized = False

    def build_field(self, name: str):
        """Create an unplaced field matching the layout."""
        if self._kind == "scalar":
            return ti.field(dtype=self.dtype, name=name)
        else:
            return ti.Vector.field(self._vdim, dtype=self.dtype, name=name)

    def place_fields(self, *fields):
        """Place grid fields on the solver's builder, one dense node each (see ``place_each``).

        Reopens a builder if the current one is finalized, so fields placed after
        :meth:`finalize` land in a new tree.
        """
        self._ensure_open_builder()
        place_each(self.builder, self.layout.axes(), self.layout.dims, fields)

    def build_and_place(self, *names):
        """Create and place fields; return them as a list."""
        fs = [self.build_field(n) for n in names]
        self.place_fields(*fs)
        return fs

    def set_operator(self, apply_A: Callable[[Any, Any], None]):
        """Set the matrix-free operator ``apply_A(y, x)`` computing ``y = A x``."""
        self._apply_A = apply_A

    def set_rhs(self, rhs: Any):
        """Set the right-hand side field ``b``."""
        self._rhs = rhs

    def apply_A(self, y, x):
        """``y = A x``."""
        assert self._apply_A is not None, "Operator not set via set_operator()"
        self._apply_A(y, x)

    @ti.kernel
    def _assign(self, y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            y[I] = x[I]

    def copy(self, y, x):
        self._assign(y, x)

    @ti.kernel
    def _axpy(self, y: ti.template(), a: float, x: ti.template()):
        # `a` must be a runtime float, not ti.template(): a template scalar recompiles per value.
        for I in ti.grouped(y):
            y[I] += a * x[I]

    def axpy(self, y, a: float, x):
        """y = y + a * x"""
        self._axpy(y, a, x)

    @ti.kernel
    def _axpby(
        self,
        dst: ti.template(),
        a: float,
        x: ti.template(),
        b: float,
        y: ti.template(),
    ):
        for I in ti.grouped(dst):
            dst[I] = a * x[I] + b * y[I]

    def axpby(self, dst, a: float, x, b: float, y):
        self._axpby(dst, a, x, b, y)

    @ti.kernel
    def _scale(self, dst: ti.template(), scalar: float):
        for I in ti.grouped(dst):
            dst[I] = dst[I] * scalar

    def scale(self, dst, scalar: float):
        self._scale(dst, scalar)

    @ti.kernel
    def _zero_field(self, f: ti.template()):
        for I in ti.grouped(f):
            f[I] = f[I] * 0.0

    def zero_fields(self, *fs):
        for f in fs:
            self._zero_field(f)

    @ti.kernel
    def _project_box(
        self,
        d_out: ti.template(),
        d_in: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
    ):
        """``d_out = clamp(d_in, lb, ub)`` with a field ``ub``."""
        for I in ti.grouped(d_in):
            if ti.static(self._kind == "scalar"):
                d_out[I] = ti.max(lb[I], ti.min(ub[I], d_in[I]))
            else:
                for k in ti.static(range(self._vdim)):
                    d_out[I][k] = ti.max(lb[I][k], ti.min(ub[I][k], d_in[I][k]))

    def project_box(self, d_out, d_in, lb, ub):
        """Project onto ``[lb, ub]`` with a per-dof upper-bound field ``ub``.

        A per-dof ``ub`` expresses a candidate-dependent cap (``d <= k`` on
        already-failed composite voxels, ``1`` elsewhere); every ``ub``-consuming
        helper here therefore takes an optional ``ub_field``.
        """
        self._project_box(d_out, d_in, lb, ub)

    @ti.kernel
    def _project_box_scalar_ub(
        self,
        d_out: ti.template(),
        d_in: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
    ):
        """Project with a scalar upper bound ``ub[None]``."""
        for I in ti.grouped(d_in):
            if ti.static(self._kind == "scalar"):
                d_out[I] = ti.max(lb[I], ti.min(ub[None], d_in[I]))
            else:
                for k in ti.static(range(self._vdim)):
                    d_out[I][k] = ti.max(lb[I][k], ti.min(ub[None], d_in[I][k]))

    def project_box_scalar_ub(self, d_out, d_in, lb, ub_scalar: float):
        """Project onto ``[lb, ub_scalar]``."""
        if not self._finalized:
            self.finalize()

        self._ub_scalar[None] = ub_scalar
        self._project_box_scalar_ub(d_out, d_in, lb, self._ub_scalar)

    @ti.kernel
    def _compute_grad(self, g: ti.template(), Ad: ti.template(), b: ti.template()):
        """``g = Ad - b``."""
        for I in ti.grouped(g):
            g[I] = Ad[I] - b[I]

    def compute_gradient(self, g, d):
        """``g = A d - b``, the gradient of ``0.5 d^T A d - b^T d``."""
        assert self._rhs is not None, "RHS not set via set_rhs()"
        self.apply_A(self.tmp, d)
        self._compute_grad(g, self.tmp, self._rhs)

    @ti.kernel
    def _projected_grad_norm_sq_atomic(
        self,
        out: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
        step: ti.template(),
        ub_is_field: ti.template(),
    ):
        """``out = ||d - proj(d - step*g)||^2`` via one scalar atomic (``"pairwise"`` mode)."""
        out[None] = 0.0
        for I in ti.grouped(d):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub[I]
            if ti.static(self._kind == "scalar"):
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                diff = d[I] - proj_z
                ti.atomic_add(out[None], diff * diff)
            else:
                for k in ti.static(range(self._vdim)):
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    diff = d[I][k] - proj_z
                    ti.atomic_add(out[None], diff * diff)

    @ti.kernel
    def _projected_grad_norm_sq_partials(
        self,
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
        step: ti.template(),
        ub_is_field: ti.template(),
    ):
        """Two-phase projected-gradient norm² into lane 0 (one atomic per element)."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(d):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub[I]
            acc = 0.0
            if ti.static(self._kind == "scalar"):
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                diff = d[I] - proj_z
                acc = diff * diff
            else:
                for k in ti.static(range(self._vdim)):
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    diff = d[I][k] - proj_z
                    acc += diff * diff
            ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], acc)

    def _resolve_ub(self, ub_scalar, ub_field):
        """``(ub_object, ub_is_field)``: the scalar slot when ``ub_field`` is None, else the field."""
        if ub_field is None:
            self._ub_scalar[None] = float(ub_scalar)
            return self._ub_scalar, False
        return ub_field, True

    def _projected_grad_norm_sq(self, out, d, g, lb, ub, step, ub_is_field=False):
        """``out[None] = ||d - proj_{[lb,ub]}(d - step*g)||^2``."""
        if self.reduction_mode == "pairwise":
            self._projected_grad_norm_sq_atomic(out, d, g, lb, ub, step, ub_is_field)
        else:
            self._projected_grad_norm_sq_partials(d, g, lb, ub, step, ub_is_field)
            self._reduce_lane(out, self.dot_comp, 0)

    def projected_grad_norm(
        self, d, g, lb, ub_scalar: float, step: float = 1.0, *, ub_field=None
    ) -> float:
        """``||d - proj_[lb,ub](d - step*g)||``; ``ub_field`` overrides ``ub_scalar`` per dof."""
        if not self._finalized:
            self.finalize()

        if _DOT_TRACE:
            _t0 = time.perf_counter()

        self._step_scalar[None] = step
        ub, ub_is_field = self._resolve_ub(ub_scalar, ub_field)

        self._projected_grad_norm_sq(self.dot_acc, d, g, lb, ub, self._step_scalar, ub_is_field)

        if _DOT_TRACE:
            _record_dot(self.name, "projected_grad_norm", time.perf_counter() - _t0)  # type: ignore[possibly-undefined]

        return float(self.dot_acc[None]) ** 0.5

    @ti.kernel
    def _projected_grad_stats_partials(
        self,
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
        step: ti.template(),
        ub_is_field: ti.template(),
    ):
        """Lanes 0-2: ``sum r_i^2``, ``#{r_i != 0}``, ``max |r_i|`` for ``r = d - proj(d - step*g)``.

        A voxel pinned at a bound with an outward gradient clamps to itself, so
        ``r_i`` is exactly 0; the count is the number of still-moving voxels and
        ``||r||_2 / sqrt(count)`` is a grid-size-independent RMS.
        """
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[LANE_PG_SQ, c * ti.static(self._partial_stride)] = 0.0
            self.acc_partials[LANE_PG_COUNT, c * ti.static(self._partial_stride)] = 0.0
            self.acc_partials[LANE_PG_MAX, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(d):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub[I]
            acc = 0.0
            cnt = 0.0
            amax = 0.0
            if ti.static(self._kind == "scalar"):
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                diff = d[I] - proj_z
                acc = diff * diff
                if diff != 0.0:
                    cnt = 1.0
                amax = ti.abs(diff)
            else:
                for k in ti.static(range(self._vdim)):
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    diff = d[I][k] - proj_z
                    acc += diff * diff
                    if diff != 0.0:
                        cnt += 1.0
                    amax = ti.max(amax, ti.abs(diff))
            slot = self._partial_slot(self._lin_index(I))
            ti.atomic_add(self.acc_partials[LANE_PG_SQ, slot], acc)
            ti.atomic_add(self.acc_partials[LANE_PG_COUNT, slot], cnt)
            ti.atomic_max(self.acc_partials[LANE_PG_MAX, slot], amax)

    @ti.kernel
    def _projected_grad_stats_atomic(
        self,
        out_sq: ti.template(),
        out_count: ti.template(),
        out_max: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
        step: ti.template(),
        ub_is_field: ti.template(),
    ):
        """Single-scalar-atomic form of :meth:`_projected_grad_stats_partials` (``"pairwise"``)."""
        out_sq[None] = 0.0
        out_count[None] = 0.0
        out_max[None] = 0.0
        for I in ti.grouped(d):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub[I]
            acc = 0.0
            cnt = 0.0
            amax = 0.0
            if ti.static(self._kind == "scalar"):
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                diff = d[I] - proj_z
                acc = diff * diff
                if diff != 0.0:
                    cnt = 1.0
                amax = ti.abs(diff)
            else:
                for k in ti.static(range(self._vdim)):
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    diff = d[I][k] - proj_z
                    acc += diff * diff
                    if diff != 0.0:
                        cnt += 1.0
                    amax = ti.max(amax, ti.abs(diff))
            ti.atomic_add(out_sq[None], acc)
            ti.atomic_add(out_count[None], cnt)
            ti.atomic_max(out_max[None], amax)

    def projected_grad_stats(
        self, d, g, lb, ub_scalar: float, step: float = 1.0, *, ub_field=None
    ) -> tuple[float, int, float]:
        """``(||r||_2, n_active, ||r||_inf)`` for ``r = d - proj(d - step*g)``.

        ``n_active`` counts components with ``r_i != 0`` (not pinned by the box).
        """
        if not self._finalized:
            self.finalize()

        self._step_scalar[None] = step
        ub, ub_is_field = self._resolve_ub(ub_scalar, ub_field)

        if self.reduction_mode == "pairwise":
            self._projected_grad_stats_atomic(
                self.dot_acc,
                self._pg_count,
                self._pg_max,
                d,
                g,
                lb,
                ub,
                self._step_scalar,
                ub_is_field,
            )
        else:
            self._projected_grad_stats_partials(d, g, lb, ub, self._step_scalar, ub_is_field)
            self._reduce_lane(self.dot_acc, self.dot_comp, LANE_PG_SQ)
            self._reduce_lane(self._pg_count, self.dot_comp, LANE_PG_COUNT)
            self._reduce_lane_max(self._pg_max, LANE_PG_MAX)

        return (
            float(self.dot_acc[None]) ** 0.5,
            round(float(self._pg_count[None])),
            float(self._pg_max[None]),
        )

    @ti.kernel
    def _kkt_diagnostics_partials(
        self,
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
        step: ti.template(),
        ub_is_field: ti.template(),
    ):
        """Reduce the KKT lanes for one iterate/gradient pair.

        ``lower: d <= lb and g >= 0``; ``upper: d >= ub and g <= 0``; else free.
        The three counts partition the components: ``lb == ub`` with ``g == 0``
        counts as lower-active only.
        """
        for c in range(ti.static(self._num_partials)):
            slot = c * ti.static(self._partial_stride)
            self.acc_partials[LANE_PG_SQ, slot] = 0.0
            self.acc_partials[LANE_PG_COUNT, slot] = 0.0
            self.acc_partials[LANE_PG_MAX, slot] = 0.0
            self.acc_partials[LANE_KKT_RAW_SQ, slot] = 0.0
            self.acc_partials[LANE_KKT_FREE_SQ, slot] = 0.0
            self.acc_partials[LANE_KKT_FREE_COUNT, slot] = 0.0
            self.acc_partials[LANE_KKT_LOWER_COUNT, slot] = 0.0
            self.acc_partials[LANE_KKT_UPPER_COUNT, slot] = 0.0

        for I in ti.grouped(d):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub[I]
            projected_sq = 0.0
            moving_count = 0.0
            projected_max = 0.0
            raw_sq = 0.0
            free_sq = 0.0
            free_count = 0.0
            lower_count = 0.0
            upper_count = 0.0
            if ti.static(self._kind == "scalar"):
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                residual = d[I] - proj_z
                residual_sq = residual * residual
                lower_active = d[I] <= lb[I] and g[I] >= 0.0
                upper_candidate = d[I] >= ub_I and g[I] <= 0.0
                projected_sq = residual_sq
                moving_count = ti.cast(residual != 0.0, self._reduce_dtype)
                projected_max = ti.abs(residual)
                raw_sq = g[I] * g[I]
                if lower_active:
                    lower_count = 1.0
                elif upper_candidate:
                    upper_count = 1.0
                else:
                    free_sq = raw_sq
                    free_count = 1.0
            else:
                for k in ti.static(range(self._vdim)):
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    residual = d[I][k] - proj_z
                    residual_sq = residual * residual
                    lower_active = d[I][k] <= lb[I][k] and g[I][k] >= 0.0
                    upper_candidate = d[I][k] >= ub_I and g[I][k] <= 0.0
                    projected_sq += residual_sq
                    moving_count += ti.cast(residual != 0.0, self._reduce_dtype)
                    projected_max = ti.max(projected_max, ti.abs(residual))
                    raw_sq += g[I][k] * g[I][k]
                    if lower_active:
                        lower_count += 1.0
                    elif upper_candidate:
                        upper_count += 1.0
                    else:
                        free_sq += g[I][k] * g[I][k]
                        free_count += 1.0

            slot = self._partial_slot(self._lin_index(I))
            ti.atomic_add(self.acc_partials[LANE_PG_SQ, slot], projected_sq)
            ti.atomic_add(self.acc_partials[LANE_PG_COUNT, slot], moving_count)
            ti.atomic_max(self.acc_partials[LANE_PG_MAX, slot], projected_max)
            ti.atomic_add(self.acc_partials[LANE_KKT_RAW_SQ, slot], raw_sq)
            ti.atomic_add(self.acc_partials[LANE_KKT_FREE_SQ, slot], free_sq)
            ti.atomic_add(self.acc_partials[LANE_KKT_FREE_COUNT, slot], free_count)
            ti.atomic_add(self.acc_partials[LANE_KKT_LOWER_COUNT, slot], lower_count)
            ti.atomic_add(self.acc_partials[LANE_KKT_UPPER_COUNT, slot], upper_count)

    @ti.kernel
    def _kkt_diagnostics_atomic(
        self,
        out_projected_sq: ti.template(),
        out_moving_count: ti.template(),
        out_projected_max: ti.template(),
        out_raw_sq: ti.template(),
        out_free_sq: ti.template(),
        out_free_count: ti.template(),
        out_lower_count: ti.template(),
        out_upper_count: ti.template(),
        d: ti.template(),
        g: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
        step: ti.template(),
        ub_is_field: ti.template(),
    ):
        """Single-atomic twin of :meth:`_kkt_diagnostics_partials` (``"pairwise"``)."""
        out_projected_sq[None] = 0.0
        out_moving_count[None] = 0.0
        out_projected_max[None] = 0.0
        out_raw_sq[None] = 0.0
        out_free_sq[None] = 0.0
        out_free_count[None] = 0.0
        out_lower_count[None] = 0.0
        out_upper_count[None] = 0.0
        for I in ti.grouped(d):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub[I]
            projected_sq = 0.0
            moving_count = 0.0
            projected_max = 0.0
            raw_sq = 0.0
            free_sq = 0.0
            free_count = 0.0
            lower_count = 0.0
            upper_count = 0.0
            if ti.static(self._kind == "scalar"):
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                residual = d[I] - proj_z
                lower_active = d[I] <= lb[I] and g[I] >= 0.0
                upper_candidate = d[I] >= ub_I and g[I] <= 0.0
                projected_sq = residual * residual
                moving_count = ti.cast(residual != 0.0, self._reduce_dtype)
                projected_max = ti.abs(residual)
                raw_sq = g[I] * g[I]
                if lower_active:
                    lower_count = 1.0
                elif upper_candidate:
                    upper_count = 1.0
                else:
                    free_sq = raw_sq
                    free_count = 1.0
            else:
                for k in ti.static(range(self._vdim)):
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    residual = d[I][k] - proj_z
                    lower_active = d[I][k] <= lb[I][k] and g[I][k] >= 0.0
                    upper_candidate = d[I][k] >= ub_I and g[I][k] <= 0.0
                    projected_sq += residual * residual
                    moving_count += ti.cast(residual != 0.0, self._reduce_dtype)
                    projected_max = ti.max(projected_max, ti.abs(residual))
                    raw_sq += g[I][k] * g[I][k]
                    if lower_active:
                        lower_count += 1.0
                    elif upper_candidate:
                        upper_count += 1.0
                    else:
                        free_sq += g[I][k] * g[I][k]
                        free_count += 1.0

            ti.atomic_add(out_projected_sq[None], projected_sq)
            ti.atomic_add(out_moving_count[None], moving_count)
            ti.atomic_max(out_projected_max[None], projected_max)
            ti.atomic_add(out_raw_sq[None], raw_sq)
            ti.atomic_add(out_free_sq[None], free_sq)
            ti.atomic_add(out_free_count[None], free_count)
            ti.atomic_add(out_lower_count[None], lower_count)
            ti.atomic_add(out_upper_count[None], upper_count)

    def kkt_diagnostics(
        self, d, g, lb, ub_scalar: float, step: float = 1.0, *, ub_field=None
    ) -> dict[str, float | int]:
        """One-pass KKT diagnostics for a feasible iterate ``d`` and its gradient ``g``.

        ``raw_gradient_l2`` need not vanish at a bound-constrained optimum;
        ``free_set_residual_l2`` is ``||g||`` over KKT-free components. The
        projected metrics use ``r = d - P_[lb,ub](d - step*g)``, and
        ``projected_residual_rms`` divides by ``n_moving = #{r_i != 0}`` (0.0 when
        ``n_moving == 0``). Counts partition the components, ties to lower-active.
        """
        if not self._finalized:
            self.finalize()

        self._step_scalar[None] = step
        ub, ub_is_field = self._resolve_ub(ub_scalar, ub_field)
        if self.reduction_mode == "pairwise":
            self._kkt_diagnostics_atomic(
                self.dot_acc,
                self._pg_count,
                self._pg_max,
                self._kkt_raw_sq,
                self._kkt_free_sq,
                self._kkt_free_count,
                self._kkt_lower_count,
                self._kkt_upper_count,
                d,
                g,
                lb,
                ub,
                self._step_scalar,
                ub_is_field,
            )
        else:
            self._kkt_diagnostics_partials(d, g, lb, ub, self._step_scalar, ub_is_field)
            self._reduce_lane(self.dot_acc, self.dot_comp, LANE_PG_SQ)
            self._reduce_lane(self._pg_count, self.dot_comp, LANE_PG_COUNT)
            self._reduce_lane_max(self._pg_max, LANE_PG_MAX)
            self._reduce_lane(self._kkt_raw_sq, self.dot_comp, LANE_KKT_RAW_SQ)
            self._reduce_lane(self._kkt_free_sq, self.dot_comp, LANE_KKT_FREE_SQ)
            self._reduce_lane(self._kkt_free_count, self.dot_comp, LANE_KKT_FREE_COUNT)
            self._reduce_lane(self._kkt_lower_count, self.dot_comp, LANE_KKT_LOWER_COUNT)
            self._reduce_lane(self._kkt_upper_count, self.dot_comp, LANE_KKT_UPPER_COUNT)

        projected_l2 = float(self.dot_acc[None]) ** 0.5
        n_moving = round(float(self._pg_count[None]))
        return {
            "raw_gradient_l2": float(self._kkt_raw_sq[None]) ** 0.5,
            "free_set_residual_l2": float(self._kkt_free_sq[None]) ** 0.5,
            "projected_residual_l2": projected_l2,
            "projected_residual_inf": float(self._pg_max[None]),
            "projected_residual_rms": (
                projected_l2 / (float(n_moving) ** 0.5) if n_moving > 0 else 0.0
            ),
            "n_free": round(float(self._kkt_free_count[None])),
            "n_lower_active": round(float(self._kkt_lower_count[None])),
            "n_upper_active": round(float(self._kkt_upper_count[None])),
            "n_moving": n_moving,
        }

    @staticmethod
    def state_aware_residual(l2_norm: float, n_active: int, inf_norm: float) -> float:
        """``min(||r||_inf, ||r||_2 / sqrt(N_active))``; 0.0 when ``N_active == 0``.

        Both terms are grid-size independent; a fixed tolerance on ``||r||_2``
        becomes unreachable as the moving set grows.
        """
        if n_active <= 0:
            return 0.0
        rms = float(l2_norm) / (float(n_active) ** 0.5)
        return min(float(inf_norm), rms)

    @ti.kernel
    def _accumulate_delta_max(self, d_new: ti.template(), d_old_iter: ti.template()):
        """Fold ``max |d_new - d_old_iter|`` into ``LANE_DELTA_MAX`` without resetting it.

        The caller zeroes the lane once per convergence-check interval.
        """
        for I in ti.grouped(d_new):
            amax = 0.0
            if ti.static(self._kind == "scalar"):
                amax = ti.abs(d_new[I] - d_old_iter[I])
            else:
                for k in ti.static(range(self._vdim)):
                    amax = ti.max(amax, ti.abs(d_new[I][k] - d_old_iter[I][k]))
            ti.atomic_max(
                self.acc_partials[LANE_DELTA_MAX, self._partial_slot(self._lin_index(I))],
                amax,
            )

    def reset_delta_max(self) -> None:
        """Clear the running iterate-change lane (start of a check interval)."""
        if not self._finalized:
            self.finalize()
        self._zero_lane(LANE_DELTA_MAX)

    def read_delta_max(self) -> float:
        """Fold and return ``max |Δd|`` accumulated since :meth:`reset_delta_max`."""
        self._reduce_lane_max(self._delta_max, LANE_DELTA_MAX)
        return float(self._delta_max[None])

    @ti.kernel
    def _restart_dot_partials(
        self, g: ti.template(), d_new: ti.template(), d_prev_iter: ti.template()
    ):
        """``LANE_RESTART_DOT = sum_i g_i (d_new_i - d_prev_iter_i)``, lane zeroed inline."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[LANE_RESTART_DOT, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(d_new):
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = g[I] * (d_new[I] - d_prev_iter[I])
            else:
                for k in ti.static(range(self._vdim)):
                    s += g[I][k] * (d_new[I][k] - d_prev_iter[I][k])
            ti.atomic_add(
                self.acc_partials[LANE_RESTART_DOT, self._partial_slot(self._lin_index(I))], s
            )

    @ti.kernel
    def _restart_dot_and_delta_partials(
        self, g: ti.template(), d_new: ti.template(), d_prev_iter: ti.template()
    ):
        """Fused :meth:`_restart_dot_partials` + :meth:`_accumulate_delta_max` in one pass.

        ``LANE_DELTA_MAX`` is not zeroed here (see :meth:`reset_delta_max`).
        """
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[LANE_RESTART_DOT, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(d_new):
            s = 0.0
            amax = 0.0
            if ti.static(self._kind == "scalar"):
                diff = d_new[I] - d_prev_iter[I]
                s = g[I] * diff
                amax = ti.abs(diff)
            else:
                for k in ti.static(range(self._vdim)):
                    diff = d_new[I][k] - d_prev_iter[I][k]
                    s += g[I][k] * diff
                    amax = ti.max(amax, ti.abs(diff))
            slot = self._partial_slot(self._lin_index(I))
            ti.atomic_add(self.acc_partials[LANE_RESTART_DOT, slot], s)
            ti.atomic_max(self.acc_partials[LANE_DELTA_MAX, slot], amax)

    def momentum_restart_dot(self, g, d_new, d_prev_iter, accumulate_delta: bool = False) -> float:
        """``<g, d_new - d_prev_iter>``, the O'Donoghue-Candes restart test value.

        ``g`` is the gradient at the extrapolated point; a positive value means the
        momentum overshot and should be reset. The atomics order inside a slot is
        nondeterministic, so the sign can differ run-to-run only within rounding of 0.
        ``accumulate_delta`` also folds ``max |d_new - d_prev_iter|`` into
        ``LANE_DELTA_MAX`` in the same pass.
        """
        self.momentum_restart_fold(g, d_new, d_prev_iter, accumulate_delta=accumulate_delta)
        return float(self._restart_dot[None])

    def momentum_restart_fold(self, g, d_new, d_prev_iter, accumulate_delta: bool = False) -> None:
        """Device-resident :meth:`momentum_restart_dot`: folds into ``self._restart_dot``, no host read."""
        if not self._finalized:
            self.finalize()

        if accumulate_delta:
            self._restart_dot_and_delta_partials(g, d_new, d_prev_iter)
        else:
            self._restart_dot_partials(g, d_new, d_prev_iter)
        self._reduce_lane(self._restart_dot, self.dot_comp, LANE_RESTART_DOT)

    @ti.kernel
    def _count_violations(
        self,
        out: ti.template(),
        d: ti.template(),
        lb: ti.template(),
        ub: ti.template(),
        eps: ti.template(),
        ub_is_field: ti.template(),
    ):
        """Count components outside ``[lb - eps, ub + eps]``."""
        out[None] = 0
        for I in ti.grouped(d):
            ub_I = self._ub_scalar[None]
            if ti.static(ub_is_field):
                ub_I = ub[I]
            if ti.static(self._kind == "scalar"):
                violated = d[I] < lb[I] - eps[None] or d[I] > ub_I + eps[None]
                ti.atomic_add(out[None], ti.cast(violated, ti.i32))
            else:
                for k in ti.static(range(self._vdim)):
                    violated = d[I][k] < lb[I][k] - eps[None] or d[I][k] > ub_I + eps[None]
                    ti.atomic_add(out[None], ti.cast(violated, ti.i32))

    def count_constraint_violations(
        self, d, lb, ub_scalar: float, eps: float = 1e-6, *, ub_field=None
    ) -> int:
        """Number of DOFs violating ``lb <= d <= ub`` by more than ``eps`` (0 after projection).

        ``ub_field`` is a per-dof upper bound; with a cap installed this counts
        unintended bound violations, which must stay separate from the declared cap reset.
        """
        if not self._finalized:
            self.finalize()

        self._eps_scalar[None] = eps
        ub, ub_is_field = self._resolve_ub(ub_scalar, ub_field)

        self._count_violations(self._violation_count, d, lb, ub, self._eps_scalar, ub_is_field)
        return int(self._violation_count[None])

    @ti.kernel
    def _dot_pairwise(self, out: ti.template(), x: ti.template(), y: ti.template()):
        out[None] = 0.0
        for I in ti.grouped(x):
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
            else:
                for p in ti.static(range(self._vdim)):
                    s += x[I][p] * y[I][p]
            ti.atomic_add(out[None], s)

    def dot(self, x, y, _label: str = "") -> float:
        """``<x, y>``."""
        if _DOT_TRACE:
            _t0 = time.perf_counter()
        if self.reduction_mode == "pairwise":
            self._dot_pairwise(self.dot_acc, x, y)
        else:
            self._dot_two_phase(self.dot_acc, x, y)
        if _DOT_TRACE:
            _record_dot(self.name, _label or "dot", time.perf_counter() - _t0)  # type: ignore[possibly-undefined]
        return float(self.dot_acc[None])

    def norm2(self, x, _label: str = "") -> float:
        """``||x||_2``."""
        return self.dot(x, x, _label=_label or "norm2") ** 0.5

    def allocate_workspace(self):
        """Allocate solver-specific workspace fields (override)."""
        pass

    def solve(self, d, d_old, **kwargs) -> dict[str, Any]:
        """Solve in place; ``d_old`` is the lower bound. Returns a diagnostics dict."""
        raise NotImplementedError("Subclass must implement solve()")

    def get_diagnostics(self) -> dict[str, Any]:
        """Copy of the current diagnostics."""
        return self.diagnostics.copy()

    def reset_diagnostics(self):
        """Reset the diagnostic counters."""
        self.diagnostics = {
            "iterations": 0,
            "residual_norm": 0.0,
            "constraint_violations": 0,
            "wall_time": 0.0,
            "converged": False,
        }

    def print_convergence(
        self,
        iteration: int,
        res_norm: float,
        pg_norm: float | None = None,
        energy: float | None = None,
    ):
        """Print one convergence line."""
        msg = f"[{self.name}] iter={iteration:4d}  res={res_norm:.3e}"
        if pg_norm is not None:
            msg += f"  pg_norm={pg_norm:.3e}"
        if energy is not None:
            msg += f"  E={energy:.6e}"
        print(msg)
