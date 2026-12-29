"""Base class for box-constrained phase-field damage solvers.

Solves ``min_d 0.5 d^T A d - b^T d`` s.t. ``lb <= d <= ub`` with a matrix-free SPD
``A``; ``lb = d_old`` (irreversibility), ``ub = 1`` or a per-dof cap field.
Entry points: :class:`ConstrainedDamageBase`, ``DamageLayout``, ``get_dot_log``.
"""

import functools
import math
import operator
import os
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import taichi as ti

from ..utils.backend import as_local, coefficient_kernel, resolve_reduce_dtype
from ..utils.collective import (
    CollectiveSpace,
    ReductionProvider,
    admit_space,
    agree_solve_options,
    provider_rank,
    refuse_distributed_solver,
    require_operand,
)
from ..utils.layout import Layout
from ..utils.partials import TwoPhasePartialsMixin
from ..utils.reductions import finite_as, nonzero_as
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


def integer_budgets(budgets: dict[str, Any]) -> tuple[int, ...]:
    """The iteration budgets as integers; a ``TypeError`` names the first that is not one.

    ``2.0`` has the signature of ``2`` in :func:`agree_solve_options`, but ``range`` refuses it.
    """
    counts = []
    for name, value in budgets.items():
        try:
            counts.append(operator.index(value))
        except TypeError as exc:
            raise TypeError(f"{name} must be an integer, got {value!r}") from exc
    return tuple(counts)


def check_verbosity(verbose: Any) -> None:
    """Raise unless ``verbose`` can be compared with a level, as the solvers do between their
    collectives. The ranks may pass different levels."""
    bool(verbose >= 1)


def admits_itself(solve: Callable) -> Callable:
    """Mark a method that makes its own agreement, which covers all collectives inside it.

    While it runs, :meth:`ConstrainedDamageBase._admit_call` adds none.
    """

    @functools.wraps(solve)
    def run(self, *args, **kwargs):
        outer, self._admitted = self._admitted, True
        try:
            return solve(self, *args, **kwargs)
        finally:
            self._admitted = outer

    return run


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


def _checked_index(global_index: Any, layout: DamageLayout) -> tuple[int, Any]:
    """``(shift along the first axis, index field)`` of a ``global_index`` argument."""
    if global_index is None:
        return 0, None
    if isinstance(global_index, ti.ScalarField):
        if layout.ndim != 1 or tuple(global_index.shape) != tuple(layout.dims):
            raise ValueError(
                f"global_index: a field needs the shape of a 1-D layout; got "
                f"{tuple(global_index.shape)} for {tuple(layout.dims)}"
            )
        if global_index.dtype != ti.i32:
            raise ValueError(f"global_index: the field must be i32, got {global_index.dtype}")
        return 0, global_index
    try:
        return operator.index(global_index), None
    except TypeError:
        raise TypeError(
            f"global_index must be an integer or an i32 field, got {global_index!r}"
        ) from None


@ti.data_oriented
class ConstrainedDamageBase(TwoPhasePartialsMixin):
    """Base for box-constrained damage solvers (FISTA, PDAS+CG, hybrid).

    Subclasses implement :meth:`allocate_workspace` and :meth:`solve`; the
    operator comes from :meth:`set_operator`, the RHS from :meth:`set_rhs`.

    Distributed use: with a ``space`` every norm, count, maximum and inner product covers the
    owned entries of all ranks once, and every decision (step size, momentum restart, active
    set, inner and outer stop) is taken from these values, so all ranks take the same path. A
    rank may own no free entry, or no entry at all. The operator is the caller's: on every call
    it refreshes the entries of its input that the rank does not own and completes ``A x`` on
    those it owns. The start, bounds, load and majorizer are read on owned entries only. What
    a solve leaves in the other entries of ``d`` is unspecified, so refresh them before use.
    """

    #: True only on a class that computes every global reduction and every decision taken on
    #: one through the ``space`` argument. Read from the class itself, not inherited.
    ROUTES_COLLECTIVE_SPACE = False

    #: True on a class that fills a pseudo-random vector from indices. On several ranks they are the
    #: ``global_index``. Without it the rank is mixed into the local index: entries with the same
    #: local index would otherwise get the same value, and such a vector can lie in one eigenspace
    #: of ``A``.
    _SEEDS_BY_RANK = False

    def __init__(
        self,
        layout: DamageLayout,
        dtype=ti.f32,
        reduction_mode: str = "kahan",
        name: str = "ConstrainedDamageSolver",
        *,
        reductions: ReductionProvider | None = None,
        space: CollectiveSpace | None = None,
        global_index: Any = None,
    ):
        """
        Args:
            dtype: field dtype; f32 by default (memory/throughput), reductions
                still accumulate in f64 where the backend has it.
            reduction_mode: ``"kahan"`` (two-phase partitioned, compensated) or
                ``"pairwise"`` (single-scalar ``ti.atomic_add``).
            reductions: a reduction provider (:mod:`tisolvers.utils.collective`); ``None``
                is the serial identity. A provider with ``world_size() > 1`` is taken through
                ``space`` only; without one it raises ``DistributedReductionsUnsupported``
                before anything is allocated.
            space: a :class:`~tisolvers.utils.collective.CollectiveSpace` over the rank-local
                storage of the solver's fields, with their dtype (see the class docstring). A
                space of one rank that owns every stored entry gives the serial solve, bit for
                bit unless its ownership is a borrowed mask field: that one can change, so it
                is read in every reduction, and f32 products are then formed in f64.
            global_index: where the entries of this rank are in the fields of a serial solve. An
                integer is the index there, along the first axis, of the entry 0 of this rank, whose
                entries follow it without gaps (negative where that entry is a ghost before the
                first one). An i32 field of a 1-D layout holds the index of every entry, for example
                global node numbers. The pseudo-random vectors of a solver are then those of the
                serial solve; without it they depend on the partition.
        """
        self.reductions, self._deferred_error = admit_space(self, layout, dtype, reductions, space)
        self.space = space
        #: True while a method runs whose agreement covers the ones it calls.
        self._admitted = False
        self._distributed = self.reductions.world_size() > 1
        self._first_index, self._index_field = 0, None
        try:
            self._first_index, self._index_field = _checked_index(global_index, layout)
        except (TypeError, ValueError) as exc:
            if not self._distributed:
                raise
            self._deferred_error = self._deferred_error or exc
        self._index_given = global_index is not None
        self._has_index_field = self._index_field is not None  # Taichi has no ``is not``
        self._rank = 0
        if self._distributed and self._SEEDS_BY_RANK and not self._index_given:
            rank = provider_rank(self.reductions)
            if rank is None:
                refuse_distributed_solver(
                    type(self).__name__,
                    self.reductions.world_size(),
                    "its pseudo-random vectors need a global_index or the rank, and the reduction "
                    "provider has no rank() method",
                )
            self._rank = rank
        # The space only where it changes a result; else the serial kernels and calls run.
        self._owned_only = space is not None and (self._distributed or space.excludes_entries)
        self._owned_space = space if self._owned_only else None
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
        if self._owned_only:
            # Integer counts as lanes of the reduction dtype, for :meth:`_global_counts`.
            self._count_lanes = tuple(
                ti.field(dtype=self._reduce_dtype, name=f"{self.name}_count_lane_{k}")
                for k in range(2)
            )
            self.builder.place(*self._count_lanes)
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

    @ti.func
    def _global_index(self, I):
        """The index of the entry ``I`` in the fields of a serial solve (see ``global_index``)."""
        J = I
        if ti.static(self._has_index_field):
            J[0] = self._index_field[I]
        elif ti.static(self._first_index != 0):
            J[0] += self._first_index
        return J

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

    def _build_mask(self, name: str = ""):
        """An unplaced active-set mask, one u8 per component: 1 = free, 0 = active."""
        if self._kind == "scalar":
            return ti.field(dtype=ti.u8, name=name)
        return ti.Vector.field(self._vdim, dtype=ti.u8, name=name)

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

    def _check_field(self, name: str, field: Any, *, mask: bool = False) -> None:
        """Raise unless ``field`` fits the solver's layout and, except for a ``mask``, its dtype."""
        require_operand(name, field, self.layout, None if mask else self.dtype)

    def _index_option(self) -> dict[str, bool]:
        """For the agreements: whether a ``global_index`` was given."""
        return {"global_index set": self._index_given} if self._SEEDS_BY_RANK else {}

    def _admit_call(
        self,
        call: str,
        fields: dict[str, Any],
        *,
        masks: tuple = (),
        budgets: dict[str, Any] | None = None,
        verbose: Any = 0,
        **options,
    ) -> None:
        """The agreement of a public method, other than a solve, that makes collectives.

        A collective with a space: the ranks check the ``fields``, the ``masks``, ``verbose`` and
        that the iteration ``budgets`` are integers, and compare the name ``call``, the budgets
        and the ``options``, as :meth:`_admit_solve` does. Nothing inside a method that made its
        own agreement (:func:`admits_itself`).
        """
        if self.space is None or self._admitted:
            return
        budgets = budgets or {}
        problem = self._deferred_error
        try:
            integer_budgets(budgets)
            check_verbosity(verbose)
            for name, field in fields.items():
                self._check_field(name, field)
            for field in masks:
                self._check_field("mask", field, mask=True)
        except Exception as exc:
            problem = problem or exc
        solver = type(self).__name__
        agree_solve_options(
            self.space,
            solver,
            self._reduce_dtype,
            problem,
            {**budgets, **options, **self._index_option()},
            what=f"{solver}.{call}",
        )

    def _admit_box_call(self, call: str, fields: dict[str, Any], ub_field, **options) -> None:
        """:meth:`_admit_call` of a method with an upper bound, a number or a field."""
        if ub_field is not None:
            fields = {**fields, "ub_field": ub_field}
        self._admit_call(call, fields, ub_field=ub_field is not None, **options)

    def _admit_solve(
        self,
        budgets: dict[str, Any],
        fields: dict[str, Any],
        *,
        verbose: Any,
        check: Callable[[], None] | None = None,
        **options,
    ) -> tuple[int, ...]:
        """The iteration ``budgets`` as integers, or this rank's refusal of the arguments.

        ``check`` raises for options that do not fit together. With a space this is a
        collective: whatever a wrong argument raises here is sent to the other ranks, which
        also compare the budgets, the ``options`` and whether an operator and a load are set
        (see :func:`agree_solve_options`). The ``fields`` and the load are then checked too,
        because a kernel would refuse a wrong one on this rank alone.
        """
        problem = self._deferred_error
        counts: tuple[int, ...] = ()
        try:
            counts = integer_budgets(budgets)
            check_verbosity(verbose)
            if self.space is not None:
                for name, field in fields.items():
                    self._check_field(name, field)
                if self._rhs is not None:
                    self._check_field("the right-hand side", self._rhs)
            if check is not None:
                check()
        except Exception as exc:
            problem = problem or exc
        if self.space is not None:
            options = {
                **budgets,
                **options,
                "operator set": self._apply_A is not None,
                "right-hand side set": self._rhs is not None,
                **self._index_option(),
            }
            agree_solve_options(
                self.space, type(self).__name__, self._reduce_dtype, problem, options
            )
        elif problem is not None:
            raise problem
        return counts

    def _sum_over_ranks(self, *scalars) -> None:
        """Sum 0-d fields of the reduction dtype over the ranks, in place, in one collective."""
        if self._owned_space is not None:
            self._owned_space.sum_scalars(scalars)

    def _max_over_ranks(self, *scalars) -> None:
        """:meth:`_sum_over_ranks` with the maximum."""
        if self._owned_space is not None:
            self._owned_space.max_scalars(scalars)

    @ti.kernel
    def _cast_scalar(self, out: ti.template(), value: ti.template()):
        out[None] = ti.cast(value[None], self._reduce_dtype)

    def _global_counts(self, *counts) -> tuple[int, ...]:
        """Integers (0-d fields, or numbers a kernel returned) summed over the ranks, at most
        two, in one collective. Without a space they are only read."""
        if self._owned_space is None:
            return tuple(int(c if isinstance(c, int) else c[None]) for c in counts)
        lanes = self._count_lanes[: len(counts)]
        for lane, count in zip(lanes, counts, strict=True):
            if isinstance(count, int):
                lane[None] = count
            else:
                self._cast_scalar(lane, count)
        self._sum_over_ranks(*lanes)
        return tuple(int(lane[None]) for lane in lanes)

    def _global_dofs(self) -> int:
        """Number of components of the whole problem."""
        if self._owned_space is None:
            return self.layout.total_dof()
        return self._owned_space.global_size()

    @ti.kernel
    def _assign(self, y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            y[I] = x[I]

    def copy(self, y, x):
        self._assign(y, x)

    @coefficient_kernel
    def _axpy(self, y: ti.template(), a: float, x: ti.template()):
        # `a` must be a runtime float, not ti.template(): a template scalar recompiles per value.
        for I in ti.grouped(y):
            y[I] += a * x[I]

    def axpy(self, y, a: float, x):
        """y = y + a * x"""
        self._axpy(y, a, x)

    @coefficient_kernel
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

    @coefficient_kernel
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

    @ti.func
    def _upper(self, ub: ti.template(), I, k: ti.template(), ub_is_field: ti.template()):
        """Upper bound of component ``k`` at ``I``: ``_ub_scalar``, or the entry of the field
        ``ub``, which has the layout's shape and components."""
        value = self._ub_scalar[None]
        if ti.static(ub_is_field):
            if ti.static(self._kind == "scalar"):  # noqa: SIM108 -- chosen at compile time
                value = ub[I]
            else:
                value = ub[I][k]
        return value

    @ti.kernel
    def _count_nonfinite_inputs(
        self,
        d: ti.template(),
        lb: ti.template(),
        b: ti.template(),
        ub: ti.template(),
        ub_is_field: ti.template(),
    ) -> ti.i32:
        """Points where ``d``, ``lb``, ``b`` or the ``ub`` field is not finite (bit test)."""
        n = 0
        for I in ti.grouped(d):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            ok = True
            if ti.static(self._kind == "scalar"):
                if ti.static(ub_is_field):
                    ok = finite_as(ub[I], self.dtype)
                ok = (
                    ok
                    and finite_as(d[I], self.dtype)
                    and finite_as(lb[I], self.dtype)
                    and finite_as(b[I], self.dtype)
                )
            else:
                for k in ti.static(range(self._vdim)):
                    if ti.static(ub_is_field):
                        ok = ok and finite_as(ub[I][k], self.dtype)
                    ok = (
                        ok
                        and finite_as(d[I][k], self.dtype)
                        and finite_as(lb[I][k], self.dtype)
                        and finite_as(b[I][k], self.dtype)
                    )
            if not ok:
                n += 1
        return n

    def has_nonfinite_input(self, d, lb, ub_scalar: float, ub_field=None) -> bool:
        """Whether the start ``d``, the bounds or the right-hand side hold a non-finite value.

        Tested before any projection: ``max(lb, min(ub, x))`` returns the finite operand when
        the other is NaN, so the projection would replace a NaN by a feasible value.
        """
        fields = {"d": d, "lb": lb}
        if self._rhs is not None:
            fields["the right-hand side"] = self._rhs
        self._admit_box_call(
            "has_nonfinite_input",
            fields,
            ub_field,
            ub_scalar=ub_scalar,
            **{"right-hand side set": self._rhs is not None},
        )
        if ub_field is None and not math.isfinite(float(ub_scalar)):
            return True
        if not self._finalized:
            self.finalize()
        ub = ub_field if ub_field is not None else self._ub_scalar
        b = self._rhs if self._rhs is not None else d
        bad = self._count_nonfinite_inputs(d, lb, b, ub, ub_field is not None)
        return self._global_counts(bad)[0] > 0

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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            if ti.static(self._kind == "scalar"):
                ub_I = self._upper(ub, I, 0, ub_is_field)
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                diff = d[I] - proj_z
                ti.atomic_add(out[None], diff * diff)
            else:
                for k in ti.static(range(self._vdim)):
                    ub_I = self._upper(ub, I, k, ub_is_field)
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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            acc = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                ub_I = self._upper(ub, I, 0, ub_is_field)
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                diff = d[I] - proj_z
                acc = diff * diff
            else:
                for k in ti.static(range(self._vdim)):
                    ub_I = self._upper(ub, I, k, ub_is_field)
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
        self._sum_over_ranks(out)

    def projected_grad_norm(
        self, d, g, lb, ub_scalar: float, step: float = 1.0, *, ub_field=None
    ) -> float:
        """``||d - proj_[lb,ub](d - step*g)||``; ``ub_field`` overrides ``ub_scalar`` per dof."""
        self._admit_box_call(
            "projected_grad_norm",
            {"d": d, "g": g, "lb": lb},
            ub_field,
            ub_scalar=ub_scalar,
            step=step,
        )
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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            acc = as_local(0.0, self.dtype)
            cnt = 0.0
            amax = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                ub_I = self._upper(ub, I, 0, ub_is_field)
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                diff = d[I] - proj_z
                acc = diff * diff
                if nonzero_as(diff, self.dtype):
                    cnt = 1.0
                amax = ti.abs(diff)
            else:
                for k in ti.static(range(self._vdim)):
                    ub_I = self._upper(ub, I, k, ub_is_field)
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    diff = d[I][k] - proj_z
                    acc += diff * diff
                    if nonzero_as(diff, self.dtype):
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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            acc = as_local(0.0, self.dtype)
            cnt = 0.0
            amax = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                ub_I = self._upper(ub, I, 0, ub_is_field)
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                diff = d[I] - proj_z
                acc = diff * diff
                if nonzero_as(diff, self.dtype):
                    cnt = 1.0
                amax = ti.abs(diff)
            else:
                for k in ti.static(range(self._vdim)):
                    ub_I = self._upper(ub, I, k, ub_is_field)
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    diff = d[I][k] - proj_z
                    acc += diff * diff
                    if nonzero_as(diff, self.dtype):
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
        self._admit_box_call(
            "projected_grad_stats",
            {"d": d, "g": g, "lb": lb},
            ub_field,
            ub_scalar=ub_scalar,
            step=step,
        )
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
        self._sum_over_ranks(self.dot_acc, self._pg_count)
        self._max_over_ranks(self._pg_max)

        return (
            float(self.dot_acc[None]) ** 0.5,
            self._as_count(self._pg_count[None]),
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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            projected_sq = as_local(0.0, self.dtype)
            moving_count = 0.0
            projected_max = as_local(0.0, self.dtype)
            raw_sq = as_local(0.0, self.dtype)
            free_sq = as_local(0.0, self.dtype)
            free_count = 0.0
            lower_count = 0.0
            upper_count = 0.0
            if ti.static(self._kind == "scalar"):
                ub_I = self._upper(ub, I, 0, ub_is_field)
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                residual = d[I] - proj_z
                residual_sq = residual * residual
                lower_active = d[I] <= lb[I] and g[I] >= 0.0
                upper_candidate = d[I] >= ub_I and g[I] <= 0.0
                projected_sq = residual_sq
                moving_count = ti.cast(nonzero_as(residual, self.dtype), self._reduce_dtype)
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
                    ub_I = self._upper(ub, I, k, ub_is_field)
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    residual = d[I][k] - proj_z
                    residual_sq = residual * residual
                    lower_active = d[I][k] <= lb[I][k] and g[I][k] >= 0.0
                    upper_candidate = d[I][k] >= ub_I and g[I][k] <= 0.0
                    projected_sq += residual_sq
                    moving_count += ti.cast(nonzero_as(residual, self.dtype), self._reduce_dtype)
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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            projected_sq = as_local(0.0, self.dtype)
            moving_count = 0.0
            projected_max = as_local(0.0, self.dtype)
            raw_sq = as_local(0.0, self.dtype)
            free_sq = as_local(0.0, self.dtype)
            free_count = 0.0
            lower_count = 0.0
            upper_count = 0.0
            if ti.static(self._kind == "scalar"):
                ub_I = self._upper(ub, I, 0, ub_is_field)
                z = d[I] - step[None] * g[I]
                proj_z = ti.max(lb[I], ti.min(ub_I, z))
                residual = d[I] - proj_z
                lower_active = d[I] <= lb[I] and g[I] >= 0.0
                upper_candidate = d[I] >= ub_I and g[I] <= 0.0
                projected_sq = residual * residual
                moving_count = ti.cast(nonzero_as(residual, self.dtype), self._reduce_dtype)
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
                    ub_I = self._upper(ub, I, k, ub_is_field)
                    z = d[I][k] - step[None] * g[I][k]
                    proj_z = ti.max(lb[I][k], ti.min(ub_I, z))
                    residual = d[I][k] - proj_z
                    lower_active = d[I][k] <= lb[I][k] and g[I][k] >= 0.0
                    upper_candidate = d[I][k] >= ub_I and g[I][k] <= 0.0
                    projected_sq += residual * residual
                    moving_count += ti.cast(nonzero_as(residual, self.dtype), self._reduce_dtype)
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
        When the raw or the projected norm is not finite, all three projected metrics are NaN.

        With a ``space`` a collective that every rank calls with the same options; a wrong
        field on one rank, or a difference, raises on every rank.
        """
        self._admit_box_call(
            "kkt_diagnostics",
            {"d": d, "g": g, "lb": lb},
            ub_field,
            ub_scalar=ub_scalar,
            step=step,
        )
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
        self._sum_over_ranks(
            self.dot_acc,
            self._pg_count,
            self._kkt_raw_sq,
            self._kkt_free_sq,
            self._kkt_free_count,
            self._kkt_lower_count,
            self._kkt_upper_count,
        )
        self._max_over_ranks(self._pg_max)

        raw_l2 = float(self._kkt_raw_sq[None]) ** 0.5
        projected_l2 = float(self.dot_acc[None]) ** 0.5
        projected_inf = float(self._pg_max[None])
        n_moving = self._as_count(self._pg_count[None])
        # The projection replaces a NaN gradient by a bound, and a maximum can drop a NaN.
        if not (math.isfinite(raw_l2) and math.isfinite(projected_l2)):
            projected_l2 = projected_inf = float("nan")
        return {
            "raw_gradient_l2": raw_l2,
            "free_set_residual_l2": float(self._kkt_free_sq[None]) ** 0.5,
            "projected_residual_l2": projected_l2,
            "projected_residual_inf": projected_inf,
            "projected_residual_rms": (
                projected_l2 / (float(max(n_moving, 1)) ** 0.5)
                if n_moving != 0 or math.isnan(projected_l2)
                else 0.0
            ),
            "n_free": self._as_count(self._kkt_free_count[None]),
            "n_lower_active": self._as_count(self._kkt_lower_count[None]),
            "n_upper_active": self._as_count(self._kkt_upper_count[None]),
            "n_moving": n_moving,
        }

    @staticmethod
    def _as_count(value) -> int:
        """A reduced count as an integer, -1 when it is not finite.

        The norms next to it decide that a state is not finite; the count must not raise first.
        """
        value = float(value)
        return round(value) if math.isfinite(value) else -1

    @staticmethod
    def state_aware_residual(l2_norm: float, n_active: int, inf_norm: float) -> float:
        """``min(||r||_inf, ||r||_2 / sqrt(N_active))``; 0.0 when ``N_active == 0``.

        NaN when either norm is NaN, whatever the count says.

        Both terms are grid-size independent; a fixed tolerance on ``||r||_2``
        becomes unreachable as the moving set grows.
        """
        if math.isnan(l2_norm) or math.isnan(inf_norm):
            return float("nan")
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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            amax = as_local(0.0, self.dtype)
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
        self._max_over_ranks(self._delta_max)
        return float(self._delta_max[None])

    @ti.kernel
    def _restart_dot_partials(
        self, g: ti.template(), d_new: ti.template(), d_prev_iter: ti.template()
    ):
        """``LANE_RESTART_DOT = sum_i g_i (d_new_i - d_prev_iter_i)``, lane zeroed inline."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[LANE_RESTART_DOT, c * ti.static(self._partial_stride)] = 0.0

        for I in ti.grouped(d_new):
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            s = as_local(0.0, self.dtype)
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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            s = as_local(0.0, self.dtype)
            amax = as_local(0.0, self.dtype)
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
        """:meth:`momentum_restart_dot` into ``self._restart_dot``, without a host read.

        On several ranks it is summed over them first (through the host where the provider
        does not reduce on the device), so the device takes the same decision on every rank.
        """
        self._admit_call(
            "momentum_restart_fold",
            {"g": g, "d_new": d_new, "d_prev_iter": d_prev_iter},
            accumulate_delta=accumulate_delta,
        )
        if not self._finalized:
            self.finalize()

        if accumulate_delta:
            self._restart_dot_and_delta_partials(g, d_new, d_prev_iter)
        else:
            self._restart_dot_partials(g, d_new, d_prev_iter)
        self._reduce_lane(self._restart_dot, self.dot_comp, LANE_RESTART_DOT)
        self._sum_over_ranks(self._restart_dot)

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
            if ti.static(self._owned_only):
                owned = self._owned_space._is_owned(I)
                if owned == 0:
                    continue
            if ti.static(self._kind == "scalar"):
                ub_I = self._upper(ub, I, 0, ub_is_field)
                violated = d[I] < lb[I] - eps[None] or d[I] > ub_I + eps[None]
                ti.atomic_add(out[None], ti.cast(violated, ti.i32))
            else:
                for k in ti.static(range(self._vdim)):
                    ub_I = self._upper(ub, I, k, ub_is_field)
                    violated = d[I][k] < lb[I][k] - eps[None] or d[I][k] > ub_I + eps[None]
                    ti.atomic_add(out[None], ti.cast(violated, ti.i32))

    def count_constraint_violations(
        self, d, lb, ub_scalar: float, eps: float = 1e-6, *, ub_field=None
    ) -> int:
        """Number of DOFs violating ``lb <= d <= ub`` by more than ``eps`` (0 after projection).

        ``ub_field`` is a per-dof upper bound; with a cap installed this counts
        unintended bound violations, which must stay separate from the declared cap reset.
        """
        self._admit_box_call(
            "count_constraint_violations",
            {"d": d, "lb": lb},
            ub_field,
            ub_scalar=ub_scalar,
            eps=eps,
        )
        if not self._finalized:
            self.finalize()

        self._eps_scalar[None] = eps
        ub, ub_is_field = self._resolve_ub(ub_scalar, ub_field)

        self._count_violations(self._violation_count, d, lb, ub, self._eps_scalar, ub_is_field)
        return self._global_counts(self._violation_count)[0]

    @ti.kernel
    def _dot_pairwise(self, out: ti.template(), x: ti.template(), y: ti.template()):
        out[None] = 0.0
        for I in ti.grouped(x):
            s = as_local(0.0, self.dtype)
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
            else:
                for p in ti.static(range(self._vdim)):
                    s += x[I][p] * y[I][p]
            ti.atomic_add(out[None], s)

    def dot(self, x, y, _label: str = "") -> float:
        """``<x, y>``; with a space, over the owned entries of every rank."""
        if _DOT_TRACE:
            _t0 = time.perf_counter()
        if self._owned_space is not None:
            self._owned_space.dots_into((self.dot_acc,), ((x, y),))
        elif self.reduction_mode == "pairwise":
            self._dot_pairwise(self.dot_acc, x, y)
        else:
            self._dot_two_phase(self.dot_acc, x, y)
        if _DOT_TRACE:
            _record_dot(self.name, _label or "dot", time.perf_counter() - _t0)  # type: ignore[possibly-undefined]
        return float(self.dot_acc[None])

    def norm2(self, x, _label: str = "") -> float:
        """``||x||_2``."""
        return self.dot(x, x, _label=_label or "norm2") ** 0.5

    def norm2_checked(self, x, flags: tuple) -> float:
        """:meth:`norm2`, or ``InvalidResidual`` for a raised flag; with a space its
        :meth:`~tisolvers.utils.collective.CollectiveSpace.norm_checked`."""
        if self._owned_space is not None:
            return self._owned_space.norm_checked(x, flags)
        return super().norm2_checked(x, flags)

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
