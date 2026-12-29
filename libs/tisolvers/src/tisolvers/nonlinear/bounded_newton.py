"""Newton solver for a block system in which some fields have bounds (experimental, f64).

:class:`BoundedBlockNewton` solves ``R(x) = 0`` for the free values and the complementarity
conditions of the bounded ones:

* ``lower < x < upper`` and ``R = 0``, or
* ``x = lower`` and ``R >= 0``, or
* ``x = upper`` and ``R <= 0``.

Measure. The projected residual ``P`` says how far a state is from these conditions: ``P = R``
strictly between the bounds, ``min(R, 0)`` at the lower one, ``max(R, 0)`` at the upper one, and
zero for a prescribed value and where the bounds leave no room. A field has converged when the
Euclidean norm of its ``P`` is within its tolerance. This needs the residual only, no matrix and no
weight, so it judges a state the same way however it was reached.

Iteration. The residual and the distance to the bounds sort the bounded values into free and held
ones (primal-dual active set, a semismooth Newton method): ``R > c (x - lower)`` holds a value at
its lower bound, ``R < c (x - upper)`` at its upper one. The held values leave the linear system,
which is solved for all free values of all fields together. The weight ``c`` compares a distance
with a residual: ``c_i = max(1 / s_f^2, |K_ii|)`` with a direct solver, from the matrix that is
factorised for this step, and ``1 / s_f^2`` without a matrix. The line search lowers the merit, the
sum over the fields of ``(s_f |F_f|)^2`` with ``F = max(c (x - upper), min(R, c (x - lower)))``,
with the same weights at the start of the step and at every trial. The weights steer the iteration
and accept nothing.

Scaling. ``x_i = s_f y_i`` for every value of field ``f``. The linear system is the one of ``y``:
matrix ``s_i K_ij s_j``, right-hand side ``-s_i R_i``.

Fallback. With a :class:`~tisolvers.nonlinear.BlockFallback` a failed solve is followed by passes
that solve for one field at a time. The other fields are held in the way prescribed values are, so
a pass uses the same operator and matrix pattern. It uses the same linear solver too, or, with
``field_solver``, a direct solver per field on the rows and columns of that field alone.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import taichi as ti

from ..block_fallback import BlockFallback, BlockFallbackReport
from ..linear import LayoutSpec, NpCSR, as_npcsr
from ..utils.collective import CollectiveSpace, ReductionProvider, resolve_reductions
from ..utils.reductions import finite_as
from ..utils.snode_trees import OwnedFields
from .block_system import BlockOperator, BlockVector

__all__ = ["BlockNewtonResult", "BlockNewtonSettings", "BoundedBlockNewton"]

#: State of one value: solved for, kept (prescribed or not solved for now), or held at a bound.
_FREE, _FIXED, _LOWER, _UPPER = 0, 1, 2, 3

#: The solve of one field in a pass reduces its residual by this factor. The coupled tolerance
#: ends it earlier; a tighter solve would only be undone by the next field.
_FIELD_REDUCTION = 0.1
#: Two iterates or two passes are the same state when no value differs by more than this,
#: relative to its field.
_REPEATED = 1e-12
#: Coupled iterations without a new lowest measure after which a chosen fallback takes over.
_STALL_ITERATIONS = 15


@dataclass(frozen=True)
class BlockNewtonSettings:
    """Stopping rules and step control of :class:`BoundedBlockNewton`.

    Args:
        max_iters: Newton iterations after the first step of the prescribed values.
        rtol, atol: by field name; a field has converged when the norm of its projected residual
            is at most ``max(atol, rtol * reference)`` (defaults 1e-8 and 0). See
            :meth:`BoundedBlockNewton.solve` for the reference.
        max_backtracks: halvings of the step in one line search.
        max_failed_searches: line searches in a row that find no decrease before the solve
            stops. Until then the trial with the smallest merit is taken.
        linear_rtol, linear_atol, linear_maxiter: passed to the linear solver.
    """

    max_iters: int = 30
    rtol: Mapping[str, float] = field(default_factory=dict)
    atol: Mapping[str, float] = field(default_factory=dict)
    max_backtracks: int = 8
    max_failed_searches: int = 3
    linear_rtol: float = 1e-8
    linear_atol: float = 0.0
    linear_maxiter: int = 1000

    def __post_init__(self):
        if self.max_iters < 1 or self.max_backtracks < 0 or self.max_failed_searches < 1:
            raise ValueError(
                "BlockNewtonSettings: max_iters >= 1, max_backtracks >= 0 and "
                "max_failed_searches >= 1"
            )


@dataclass
class BlockNewtonResult:
    """Outcome of :meth:`BoundedBlockNewton.solve`.

    ``status`` is ``"converged"``, ``"max_iters"``, ``"line_search"`` (no decrease),
    ``"linear_solve"`` (the linear solver failed, also at a matrix that is not finite),
    ``"nonfinite"`` (the residual at the start or at every trial of a line search was not
    finite) or ``"fallback_failed"`` (the coupled solve failed and the fallback did not reach the
    tolerances either).

    ``residual_norms`` are the norms of the projected residual of the returned state, by field;
    ``tolerances`` and ``references`` are what they were compared with. ``iterations`` counts the
    Newton iterations of the coupled system. ``linear_solves`` counts every linear solve, also the
    first step of the prescribed values and those of a fallback. ``active`` is the number of values
    held at a bound. ``history`` has one entry per iterate. ``fallback`` says what the fallback
    did, and is ``None`` when it did not run. Its entries in ``history`` also have the keys
    ``phase`` (``"pass"`` or ``"resume"``), ``pass`` and, in the solve of one field, ``field``.
    """

    status: str
    iterations: int
    linear_solves: int
    residual_norms: dict[str, float]
    tolerances: dict[str, float]
    references: dict[str, float]
    increments: dict[str, float]
    active: int
    history: list[dict]
    fallback: BlockFallbackReport | None = None

    @property
    def converged(self) -> bool:
        return self.status == "converged"


@dataclass
class _Record:
    """Counts and history of one call of :meth:`BoundedBlockNewton.solve`."""

    solves: int = 0
    history: list[dict] = field(default_factory=list)

    def add(self, state: dict, **label) -> None:
        self.history.append(
            {
                "norms": dict(state["norms"]),
                "increments": dict(state.get("increments", {})),
                "active": state["active"],
                "alpha": state.get("alpha", 0.0),
                **label,
            }
        )


# ------------------------------------------------------------------------------- kernels
@ti.kernel
def _set_range(f: ti.template(), offset: ti.i32, stride: ti.i32, points: ti.i32, comps: ti.i32,
               value: ti.f64, dtype: ti.template()):  # fmt: skip
    for p in range(points):
        for c in range(comps):
            f[offset + p * stride + c] = ti.cast(value, dtype)


@ti.kernel
def _plain_start(
    x: ti.template(), out: ti.template(), fixed: ti.template(), target: ti.template(),
    bounded: ti.template(), lower: ti.template(), upper: ti.template(),
) -> ti.i32:  # fmt: skip
    """Put ``x`` between its bounds; ``out`` is ``x`` with the prescribed values at their targets.

    Returns how many prescribed values are not at their targets in ``x``. A difference of rounding
    size does not count.
    """
    moves = 0
    for i in x:
        if fixed[i] != 0:
            out[i] = target[i]
            size = ti.max(ti.abs(x[i]), ti.abs(target[i]))
            if not ti.abs(x[i] - target[i]) <= ti.f64(1e-15) * size:
                moves += 1
        else:
            if bounded[i] != 0:
                x[i] = ti.max(lower[i], ti.min(upper[i], x[i]))
            out[i] = x[i]
    return moves


@ti.kernel
def _project(
    P: ti.template(), x: ti.template(), R: ti.template(), fixed: ti.template(),
    bounded: ti.template(), lower: ti.template(), upper: ti.template(),
) -> ti.types.vector(2, ti.i32):  # fmt: skip
    """Write the projected residual.

    Returns the values held at a bound, and those that are not finite or outside their bounds.
    """
    held, bad = 0, 0
    for i in x:
        value = R[i]
        if not (finite_as(R[i], ti.f64) and finite_as(x[i], ti.f64)):
            bad += 1
        if fixed[i] != 0:
            value = ti.f64(0.0)
        elif bounded[i] != 0:
            if upper[i] <= lower[i]:
                value = ti.f64(0.0)
                held += 1
                if x[i] != lower[i]:
                    bad += 1
            elif x[i] < lower[i] or x[i] > upper[i]:
                bad += 1
            elif (x[i] == lower[i] and R[i] >= ti.f64(0.0)) or (
                x[i] == upper[i] and R[i] <= ti.f64(0.0)
            ):
                value = ti.f64(0.0)
                held += 1
        P[i] = value
    return ti.Vector([held, bad], dt=ti.i32)


@ti.kernel
def _natural(
    F: ti.template(), x: ti.template(), R: ti.template(), fixed: ti.template(),
    bounded: ti.template(), lower: ti.template(), upper: ti.template(), weight: ti.template(),
):  # fmt: skip
    """The natural residual of the merit function (module docstring)."""
    for i in F:
        value = R[i]
        if fixed[i] != 0:
            value = ti.f64(0.0)
        elif bounded[i] != 0:
            to_lower = weight[i] * (x[i] - lower[i])
            to_upper = weight[i] * (x[i] - upper[i])
            value = ti.max(to_upper, ti.min(R[i], to_lower))
            if upper[i] <= lower[i]:
                value = to_lower
        F[i] = value


@ti.kernel
def _classify(
    state: ti.template(), jump: ti.template(), x: ti.template(), R: ti.template(),
    fixed: ti.template(), bounded: ti.template(), lower: ti.template(), upper: ti.template(),
    weight: ti.template(),
):  # fmt: skip
    """Sort the values into free and held ones; ``jump`` is the known step of the held ones."""
    for i in x:
        new, step = _FREE, ti.f64(0.0)
        if fixed[i] != 0:
            new = _FIXED
        elif bounded[i] != 0:
            if R[i] > weight[i] * (x[i] - lower[i]) or upper[i] <= lower[i]:
                new, step = _LOWER, lower[i] - x[i]
            elif R[i] < weight[i] * (x[i] - upper[i]):
                new, step = _UPPER, upper[i] - x[i]
        state[i] = new
        jump[i] = step


@ti.kernel
def _keep_bounded(
    state: ti.template(), jump: ti.template(), x: ti.template(), fixed: ti.template(),
    target: ti.template(), bounded: ti.template(),
):  # fmt: skip
    """Keep every bounded value where it is and move the prescribed ones to their targets."""
    for i in x:
        state[i] = _FREE
        jump[i] = ti.f64(0.0)
        if fixed[i] != 0:
            state[i] = _FIXED
            jump[i] = target[i] - x[i]
        elif bounded[i] != 0:
            state[i] = _FIXED


@ti.kernel
def _hold_others(held: ti.template(), fixed: ti.template(), block: ti.template(), k: ti.i32):
    """Mark every value that is prescribed or belongs to another field than number ``k``."""
    for i in held:
        held[i] = 0
        if fixed[i] != 0 or block[i] != k:
            held[i] = 1


@ti.kernel
def _count_nonzero(v: ti.template()) -> ti.i32:
    n = 0
    for i in v:
        if v[i] != ti.f64(0.0):
            n += 1
    return n


@ti.kernel
def _scaled_rhs(
    b: ti.template(), R: ti.template(), Kj: ti.template(), scale: ti.template(),
    state: ti.template(),
):  # fmt: skip
    """``b = -s (R + K jump)`` on the free values, zero on the held ones."""
    for i in b:
        b[i] = ti.f64(0.0)
        if state[i] == _FREE:
            b[i] = -scale[i] * (R[i] + Kj[i])


@ti.kernel
def _scaled_free(w: ti.template(), v: ti.template(), scale: ti.template(), state: ti.template()):
    for i in w:
        w[i] = ti.f64(0.0)
        if state[i] == _FREE:
            w[i] = scale[i] * v[i]


@ti.kernel
def _scaled_rows(
    y: ti.template(), Kw: ti.template(), v: ti.template(), scale: ti.template(),
    state: ti.template(),
):  # fmt: skip
    for i in y:
        if state[i] == _FREE:
            y[i] = scale[i] * Kw[i]
        else:
            y[i] = v[i]


@ti.kernel
def _full_step(
    step: ti.template(), z: ti.template(), jump: ti.template(), scale: ti.template(),
    state: ti.template(),
):  # fmt: skip
    for i in step:
        if state[i] == _FREE:
            step[i] = scale[i] * z[i]
        else:
            step[i] = jump[i]


@ti.kernel
def _move(
    out: ti.template(), x: ti.template(), step: ti.template(), alpha: ti.f64,
    state: ti.template(), fixed: ti.template(), target: ti.template(), bounded: ti.template(),
    lower: ti.template(), upper: ti.template(),
):  # fmt: skip
    """``out = x + alpha step`` between the bounds, with the prescribed values at their targets.

    A full step puts a held value on the bound itself: ``x + (lower - x)`` can miss it by
    rounding.
    """
    for i in out:
        value = x[i] + alpha * step[i]
        if fixed[i] != 0:
            value = target[i]
        elif state[i] == _LOWER and alpha == ti.f64(1.0):
            value = lower[i]
        elif state[i] == _UPPER and alpha == ti.f64(1.0):
            value = upper[i]
        elif bounded[i] != 0:
            value = ti.max(lower[i], ti.min(upper[i], value))
        out[i] = value


@ti.kernel
def _difference(out: ti.template(), a: ti.template(), b: ti.template()):
    for i in out:
        out[i] = a[i] - b[i]


@ti.kernel
def _weigh(
    weight: ti.template(), scale: ti.template(), values: ti.types.ndarray(),
    indptr: ti.types.ndarray(), indices: ti.types.ndarray(),
) -> ti.i32:  # fmt: skip
    """``weight = max(1 / scale^2, |K_ii|)``; returns how many entries of the matrix are not finite."""
    broken = 0
    for i in weight:
        value = ti.f64(1.0) / (scale[i] * scale[i])
        for k in range(indptr[i], indptr[i + 1]):
            if not finite_as(values[k], ti.f64):
                broken += 1
            elif indices[k] == i:
                value = ti.max(value, ti.abs(values[k]))
        weight[i] = value
    return broken


@ti.kernel
def _eliminate(
    values: ti.types.ndarray(), indptr: ti.types.ndarray(), indices: ti.types.ndarray(),
    state: ti.template(), scale: ti.template(),
):  # fmt: skip
    """Scale the CSR values in place and make the held rows and columns those of the identity."""
    for i in state:
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            if state[i] != _FREE or state[j] != _FREE:
                entry = ti.f64(0.0)
                if i == j:
                    entry = ti.f64(1.0)
                values[k] = entry
            else:
                values[k] = values[k] * (scale[i] * scale[j])


@ti.kernel
def _take_entries(
    out: ti.types.ndarray(), values: ti.types.ndarray(), entries: ti.types.ndarray(),
    rows: ti.types.ndarray(), cols: ti.types.ndarray(), state: ti.template(),
    scale: ti.template(),
):  # fmt: skip
    """Copy the listed CSR values, scaled and with held rows and columns as in :func:`_eliminate`.

    ``rows`` and ``cols`` are the flat indices of each entry.
    """
    for k in range(out.shape[0]):
        i, j = rows[k], cols[k]
        entry = ti.f64(0.0)
        if state[i] == _FREE and state[j] == _FREE:
            entry = values[entries[k]] * (scale[i] * scale[j])
        elif i == j:
            entry = ti.f64(1.0)
        out[k] = entry


@ti.kernel
def _gather_field(
    out: ti.template(), flat: ti.template(), offset: ti.i32, stride: ti.i32, points: ti.i32,
    comps: ti.i32,
):  # fmt: skip
    """Copy the values of one field out of the flat vector."""
    for p in range(points):
        for c in range(comps):
            out[p * comps + c] = flat[offset + p * stride + c]


@ti.kernel
def _scatter_field(
    flat: ti.template(), values: ti.template(), offset: ti.i32, stride: ti.i32, points: ti.i32,
    comps: ti.i32,
):  # fmt: skip
    """Inverse of :func:`_gather_field`; the other fields keep their values."""
    for p in range(points):
        for c in range(comps):
            flat[offset + p * stride + c] = values[p * comps + c]


def _require_diagonal(indptr, indices, owner: str) -> None:
    n = len(indptr) - 1
    rows = np.repeat(np.arange(n), np.diff(indptr))
    stored = np.zeros(n, dtype=bool)
    stored[rows[rows == indices]] = True
    if not stored.all():
        raise ValueError(
            f"{owner}: {int((~stored).sum())} rows of the matrix store no diagonal entry; a held "
            "value needs one, a stored zero is enough"
        )


class _EliminatedSource:
    """A device source whose values are those of another source after ``eliminate``."""

    def __init__(self, inner, eliminate, owner: str):
        self._inner, self._eliminate, self._owner = inner, eliminate, owner
        self.shape = tuple(inner.shape)
        self._bound = None
        self._indptr = self._indices = None

    @property
    def indptr(self):
        return self._inner.indptr

    @property
    def indices(self):
        return self._inner.indices

    @property
    def values(self):
        return self._inner.values

    @property
    def pattern_revision(self):
        return self._inner.pattern_revision

    @property
    def device_pattern(self) -> tuple:
        """``indptr`` and ``indices`` as Taichi arrays, after :meth:`load`."""
        return self._indptr, self._indices

    def load(self) -> None:
        """Refresh the other source and leave its values as they are."""
        self._inner.refresh()
        if self._bound != self._inner.pattern_revision:
            indptr = np.ascontiguousarray(self._inner.indptr, dtype=np.int32)
            indices = np.ascontiguousarray(self._inner.indices, dtype=np.int32)
            _require_diagonal(indptr, indices, self._owner)
            self._indptr = ti.ndarray(ti.i32, shape=indptr.shape[0])
            self._indices = ti.ndarray(ti.i32, shape=indices.shape[0])
            self._indptr.from_numpy(indptr)
            self._indices.from_numpy(indices)
            self._bound = self._inner.pattern_revision

    def refresh(self) -> None:
        self.load()
        self._eliminate(self._inner.values, self._indptr, self._indices)


class _FieldMatrix:
    """The matrix of one field: its rows and columns of the assembled matrix of all fields.

    :meth:`refresh` makes it a device source, :meth:`csr` a CSR provider. ``sort`` reads the full
    matrix first, because the weights and the count of entries that are not finite come from all of
    it. ``take`` then copies the entries of the field. Their positions are found once per pattern.

    Args:
        dofs: flat indices of the field in ascending order, which keeps the columns sorted.
        source: the :class:`_EliminatedSource` of the full matrix; ``None`` on the host route.
        assembled: returns the full matrix as a host CSR; used without ``source``.
        sort: called with values, indptr and indices of the full matrix.
        take: called with the output, the full values, and position, row and column of each entry.
    """

    def __init__(self, dofs: np.ndarray, source, assembled, sort, take):
        self._dofs, self._source, self._assembled = dofs, source, assembled
        self._sort, self._take = sort, take
        self.shape = (dofs.size, dofs.size)
        self.indptr = self.indices = self.values = None
        self._entries = ()
        self._bound = None  # revision of the pattern that the entries belong to; True on the host

    @property
    def pattern_revision(self):
        return self._source.pattern_revision

    def _find(self, indptr, indices) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Set the pattern of the field; return position, flat row and flat column per entry."""
        size = len(indptr) - 1
        place = np.full(size, -1, dtype=np.int32)
        place[self._dofs] = np.arange(self._dofs.size)
        rows = np.repeat(np.arange(size, dtype=np.int32), np.diff(indptr))
        entries = np.flatnonzero((place[rows] >= 0) & (place[indices] >= 0)).astype(np.int32)
        rows, cols = rows[entries], np.asarray(indices, dtype=np.int32)[entries]
        counts = np.bincount(place[rows], minlength=self._dofs.size)
        self.indptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
        self.indices = place[cols]
        return entries, rows, cols

    def refresh(self) -> None:
        source = self._source
        source.load()
        if self._bound != source.pattern_revision:
            found = self._find(source.indptr, source.indices)
            self._entries = tuple(ti.ndarray(ti.i32, shape=a.size) for a in found)
            for array, host in zip(self._entries, found, strict=True):
                array.from_numpy(host)
            self.values = ti.ndarray(ti.f64, shape=self.indices.size)
            self._bound = source.pattern_revision
        self._sort(source.values, *source.device_pattern)
        self._take(self.values, source.values, *self._entries)

    def csr(self) -> NpCSR:
        full = self._assembled()
        if self._bound is None:
            self._entries = self._find(full.indptr, full.indices)
            self._bound = True
        self._sort(full.data, full.indptr, full.indices)
        values = np.empty(self.indices.size)
        self._take(values, full.data, *self._entries)
        return NpCSR((values, self.indices, self.indptr), shape=self.shape)


def _meets(state: dict, limits: Mapping[str, float]) -> bool:
    """Whether every field of an evaluated state is within its tolerance."""
    return all(state["norms"].get(name, math.inf) <= limit for name, limit in limits.items())


# -------------------------------------------------------------------------------- solver
class BoundedBlockNewton:
    """Semismooth Newton method with a primal-dual active set for a :class:`BlockOperator`.

    Args:
        operator: residual, blocks and, for a direct solver, the assembled matrix.
        linear_solver: a solver of :mod:`tisolvers.linear` built in f64 on
            ``operator.layout.flat_layout()``. This object gives it the scaled system without
            the held values: as an operator, and to a
            :class:`~tisolvers.linear.SparseDirectSolver` also as a matrix.
        scales: factor ``s_f`` per field (default one); see :meth:`set_scales`.
        settings: stopping rules and step control.
        reductions: reduction provider of the norms and counts. One rank only for now.
        fallback: what to do when the coupled solve fails; default nothing. Works with every
            linear solver.
        field_solver: ``field_solver(name, layout)`` returns a new direct solver in f64 on
            ``layout``, the scalar flat layout of the values of field ``name``. The passes of the
            fallback then factorise the matrix of one field instead of that of all fields. It is
            called once per field when the first pass starts, so a fallback that never runs
            costs no memory; :meth:`solve` raises ``ValueError`` there for a solver that is not
            direct, has another size or is used twice. Not used when ``linear_solver`` is
            iterative.

    Raises:
        ValueError: a direct solver with an operator that has no assembled matrix, a linear
            solver of another size, or a fallback order with other fields than the layout.
        DistributedReductionsUnsupported: ``reductions`` has more than one rank.
    """

    def __init__(
        self,
        operator: BlockOperator,
        linear_solver,
        *,
        scales: Mapping[str, float] | None = None,
        settings: BlockNewtonSettings | None = None,
        reductions: ReductionProvider | None = None,
        fallback: BlockFallback | None = None,
        field_solver: Callable[[str, LayoutSpec], object] | None = None,
    ):
        owner = type(self).__name__
        self.operator = operator
        self.layout = layout = operator.layout
        self.linear_solver = linear_solver
        self.settings = settings if settings is not None else BlockNewtonSettings()
        self.fallback = fallback if fallback is not None else BlockFallback()
        self.fallback.check_fields(layout.names)
        self._provider = resolve_reductions(reductions, solver=owner, routed=False)
        if linear_solver.layout.kind != "scalar" or linear_solver.layout.total_dof() != layout.size:
            raise ValueError(f"{owner}: the linear solver must use layout.flat_layout()")

        n = layout.size
        store = OwnedFields()
        # Iterate, start of the solve, trials, residual, measured residual, step, linear system.
        self._x, self._start, self._trial, self._best, self._R, self._F, self._step = (
            store.scalar(ti.f64, n) for _ in range(7)
        )
        self._jump, self._rhs, self._z, self._work, self._image = (
            store.scalar(ti.f64, n) for _ in range(5)
        )
        self._scale, self._target, self._lower, self._upper, self._weight = (
            store.scalar(ti.f64, n) for _ in range(5)
        )
        self._state, self._fixed, self._bounded, self._block = (
            store.scalar(ti.i32, n) for _ in range(4)
        )
        self._mask = self._fixed  # the values the solve in progress may not change
        if self.fallback.active:
            # Iterate with the lowest measure, the last two passes, the state before a resume.
            self._lowest, self._before, self._older, self._saved = (
                store.scalar(ti.f64, n) for _ in range(4)
            )
            self._held = store.scalar(ti.i32, n)
        self._store = store.finalize()
        self._xv, self._rv = BlockVector(layout), BlockVector(layout)

        self._spaces = {}
        for k, name in enumerate(layout.names):
            mask = np.zeros(n, dtype=np.int32)
            mask[layout.dofs(name).ravel()] = 1
            self._spaces[name] = CollectiveSpace(
                layout.flat_layout(), mask, self._provider, dtype=ti.f64, name=f"block_{name}"
            )
            self._fill(self._block, name, k)
        self.scales = {}
        self.set_scales(scales or {})

        linear_solver.set_operator(self._matvec)
        self._direct = bool(getattr(linear_solver, "IS_DIRECT", False))
        self._pattern = None  # indptr and indices of the first matrix on the host route
        self._sort = True  # whether the next matrix also sorts the values
        self._broken = 0  # entries of the last matrix that are not finite
        self._source = None
        self._field_solver = field_solver if self._direct else None
        self._field_systems = {}  # by field: direct solver, right-hand side, solution
        self._solving = None  # the field whose own system the next step solves; None: all fields
        if self._direct:
            if operator.device_source is not None:
                self._source = _EliminatedSource(
                    operator.device_source, self._eliminate_values, owner
                )
                linear_solver.set_device_source(self._source)
            elif operator.csr_provider is not None:
                linear_solver.set_csr_provider(self._eliminated_csr)
            else:
                raise ValueError(f"{owner}: a direct solver needs an operator with a matrix")

    # ------------------------------------------------------------------ data of the problem
    def _fill(self, flat, name: str, value: float) -> None:
        f = self.layout.fields[name]
        _set_range(flat, self.layout.offset(name), self.layout.stride(name), f.points,
                   f.components, float(value), flat.dtype)  # fmt: skip

    def _load(self, flat, name: str, values) -> None:
        """Copy an array or a Taichi field of the shape of ``name`` into the flat field."""
        data = values.to_numpy() if hasattr(values, "to_numpy") else np.asarray(values)
        dofs = self.layout.dofs(name)
        if data.size != dofs.size:
            raise ValueError(f"field {name!r} has {dofs.size} values, got {data.size}")
        host = flat.to_numpy()
        host[dofs.ravel()] = data.reshape(-1)
        flat.from_numpy(host)

    def set_scales(self, scales: Mapping[str, float]) -> None:
        """Set the factor ``s_f`` of the named fields; the others get one.

        Without a direct solver ``1 / s_f^2`` alone weighs the distance to a bound against the
        residual when the values are sorted, and should not be below the diagonal of the matrix
        (:meth:`BlockOperator.diagonal_scales`). A weight that is too small can make the
        iteration cycle; it cannot make it accept a wrong state.
        """
        for name in self.layout.names:
            value = float(scales.get(name, 1.0))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"the scale of field {name!r} must be positive, got {value!r}")
            self.scales[name] = value
            self._fill(self._scale, name, value)
            self._fill(self._weight, name, value**-2)

    def set_fixed(self, name: str, mask, values) -> None:
        """Prescribe the values of ``name`` where ``mask`` is not zero.

        Both are arrays or Taichi fields with the shape of the field.
        """
        self._load(self._fixed, name, mask)
        self._load(self._target, name, values)

    def set_bounds(self, name: str, lower, upper) -> None:
        """Bound the values of ``name``; each bound is a finite number, an array or a field."""
        self._fill(self._bounded, name, 1)
        for flat, bound in ((self._lower, lower), (self._upper, upper)):
            if isinstance(bound, (int, float)):
                if not math.isfinite(bound):
                    raise ValueError("set_bounds: a bound must be finite")
                self._fill(flat, name, float(bound))
            else:
                self._load(flat, name, bound)

    # ------------------------------------------------------------------------ linear system
    def _multiply(self, out, v) -> None:
        self._xv.from_flat(v)
        self.operator.apply(self._rv, self._xv)
        self._rv.to_flat(out)

    def _matvec(self, y, v) -> None:
        """Product with the scaled matrix without the held values."""
        _scaled_free(self._work, v, self._scale, self._state)
        self._multiply(self._image, self._work)
        _scaled_rows(y, self._image, v, self._scale, self._state)

    def _classify_values(self) -> None:
        _classify(self._state, self._jump, self._x, self._R, self._mask, self._bounded,
                  self._lower, self._upper, self._weight)  # fmt: skip

    def _sort_values(self, values, indptr, indices) -> None:
        """Weigh and sort the values with the assembled matrix at ``self._x``.

        Entries that are not finite are counted here, before the held rows, which could hide
        them, are taken out.
        """
        if self._sort:
            self._broken = int(_weigh(self._weight, self._scale, values, indptr, indices))
            self._classify_values()

    def _eliminate_values(self, values, indptr, indices) -> None:
        """Turn the assembled matrix at ``self._x`` into the scaled one without the held values.

        The weights come from the same matrix, so the values are sorted here.
        """
        self._sort_values(values, indptr, indices)
        _eliminate(values, indptr, indices, self._state, self._scale)

    def _assembled_csr(self) -> NpCSR:
        """The matrix of the last ``operator.linearize`` on the host, with values of its own."""
        csr = as_npcsr(self.operator.csr())
        if csr.shape != (self.layout.size, self.layout.size):
            raise ValueError(f"the matrix has shape {csr.shape}, the layout {self.layout.size}")
        if self._pattern is None:
            _require_diagonal(csr.indptr, csr.indices, type(self).__name__)
            self._pattern = (np.array(csr.indptr), np.array(csr.indices))
        elif not (
            np.array_equal(csr.indptr, self._pattern[0])
            and np.array_equal(csr.indices, self._pattern[1])
        ):
            # A solver of one field sees only its part of the pattern, so it could not notice.
            raise ValueError("the pattern of the assembled matrix changed; it must stay the same")
        # A copy: the provider may use its array again.
        values = np.array(csr.data, dtype=np.float64, copy=True)
        return NpCSR((values, csr.indices, csr.indptr), shape=csr.shape)

    def _eliminated_csr(self) -> NpCSR:
        """The matrix of the last ``operator.linearize`` for the linear solver."""
        csr = self._assembled_csr()
        self._eliminate_values(csr.data, csr.indptr, csr.indices)
        return csr

    # ------------------------------------------------------------------ system of one field
    def _place(self, name: str) -> tuple[int, int, int, int]:
        """Offset, stride, points and components of ``name`` in the flat vector."""
        f = self.layout.fields[name]
        return self.layout.offset(name), self.layout.stride(name), f.points, f.components

    def _take_matrix(self, out, values, entries, rows, cols) -> None:
        _take_entries(out, values, entries, rows, cols, self._state, self._scale)

    def _field_matvec(self, name: str, y, v) -> None:
        """Product with the matrix of field ``name``, for the residual check of its solver.

        Works on the flat right-hand side and solution, which :meth:`_direction` does not need
        while a solver of one field runs. It has set the solution to zero for the other fields.
        """
        place = self._place(name)
        _scatter_field(self._z, v, *place)
        self._matvec(self._rhs, self._z)
        _gather_field(y, self._rhs, *place)

    def _build_field_systems(self) -> None:
        """Make the direct solver and the vectors of every field."""
        owner = type(self).__name__
        solvers, sizes = {}, {name: self.layout.dofs(name).size for name in self.layout.names}
        for name, size in sizes.items():
            solver = self._field_solver(name, LayoutSpec(ndim=1, dims=(size,), kind="scalar"))
            if not getattr(solver, "IS_DIRECT", False):
                raise ValueError(
                    f"{owner}: field_solver must return a direct solver, got "
                    f"{type(solver).__name__} for field {name!r}"
                )
            if solver.layout.kind != "scalar" or solver.layout.total_dof() != size:
                raise ValueError(
                    f"{owner}: the solver of field {name!r} must use the layout given to "
                    f"field_solver, a scalar one of size {size}"
                )
            if any(solver is other for other in (self.linear_solver, *solvers.values())):
                raise ValueError(
                    f"{owner}: field_solver must return a new solver for field {name!r}; this one "
                    "already has another matrix"
                )
            solvers[name] = solver

        store = OwnedFields()
        systems = {
            name: (solvers[name], store.scalar(ti.f64, size), store.scalar(ti.f64, size))
            for name, size in sizes.items()
        }
        self._field_store = store.finalize()
        for name, solver in solvers.items():
            matrix = _FieldMatrix(
                self.layout.dofs(name).ravel(), self._source, self._assembled_csr,
                self._sort_values, self._take_matrix,
            )  # fmt: skip
            solver.set_operator(partial(self._field_matvec, name))
            if self._source is not None:
                solver.set_device_source(matrix)
            else:
                solver.set_csr_provider(matrix.csr)
        self._field_systems = systems

    # -------------------------------------------------------------------------------- step
    def _direction(self, sort: bool = True) -> bool:
        """Solve for the step from ``self._x``, where ``self._R`` is the residual.

        ``sort`` sorts the values into free and held ones first; without it the states and jumps
        that are set stay. The matrix is assembled and factorised here and nowhere else.
        """
        name = self._solving
        solver, rhs, z = (
            (self.linear_solver, self._rhs, self._z) if name is None else self._field_systems[name]
        )
        self._xv.from_flat(self._x)
        self.operator.linearize(self._xv)
        self._sort, self._broken = sort, 0
        if self._direct:
            # Forced: the assembly also sorts the values, which reusing old factors would skip.
            if not solver.factorize(force=True) or self._broken:
                return False
        elif sort:
            self._classify_values()
        if _count_nonzero(self._jump):
            self._multiply(self._image, self._jump)
        else:
            self._image.fill(0.0)
        _scaled_rhs(self._rhs, self._R, self._image, self._scale, self._state)
        self._z.fill(0.0)
        if name is not None:
            _gather_field(rhs, self._rhs, *self._place(name))
        s = self.settings
        info, _, _ = solver.solve(
            rhs, z, rtol=s.linear_rtol, atol=s.linear_atol, maxiter=s.linear_maxiter
        )
        if info != 0:
            return False
        if name is not None:
            _scatter_field(self._z, z, *self._place(name))
        _full_step(self._step, self._z, self._jump, self._scale, self._state)
        return True

    # -------------------------------------------------------------------------- evaluation
    def _norms(self, flat, kind: str = "l2") -> dict[str, float]:
        return {name: space.norm(flat, kind) for name, space in self._spaces.items()}

    def _scaled_size(self, norms: Mapping[str, float]) -> float:
        return math.sqrt(sum((self.scales[name] * value) ** 2 for name, value in norms.items()))

    def _evaluate(self, x) -> dict:
        """Residual at ``x`` and the norms of its projection.

        ``measure`` is one number for all fields, the scaled size of these norms. The norms are
        empty and the measure is infinite when the residual is not finite or ``x`` leaves its
        bounds.
        """
        self._xv.from_flat(x)
        self.operator.residual(self._rv, self._xv)
        self._rv.to_flat(self._R)
        counts = _project(self._F, x, self._R, self._mask, self._bounded, self._lower, self._upper)
        active, bad = (
            int(v) for v in self._provider.sum_floats(tuple(float(counts[k]) for k in range(2)))
        )
        if not bad:
            norms = self._norms(self._F)
            measure = self._scaled_size(norms)
            if math.isfinite(measure):
                return {"norms": norms, "measure": measure, "active": active}
        return {"norms": {}, "measure": math.inf, "active": active}

    def _merit(self, x) -> float:
        """Merit of ``x``, where ``self._R`` is the residual, with the weights that are set."""
        _natural(self._F, x, self._R, self._mask, self._bounded, self._lower, self._upper,
                 self._weight)  # fmt: skip
        return self._scaled_size(self._norms(self._F)) ** 2

    def residual_norms(self, x: BlockVector) -> dict[str, float]:
        """Euclidean norm per field of the projected residual at ``x``, as the tolerances see it.

        Uses the prescribed values and bounds set last. Costs one evaluation of the residual.
        ``x`` need not come from this solver, so the solution of another method can be judged by
        the same measure. A value held at a bound must be the bound itself: a value a little
        inside counts with its whole residual. Empty when the residual is not finite or a value
        is outside its bounds.
        """
        x.to_flat(self._x)
        return self._evaluate(self._x)["norms"]

    def _step_to(self, out, alpha: float) -> None:
        _move(out, self._x, self._step, alpha, self._state, self._fixed, self._target,
              self._bounded, self._lower, self._upper)  # fmt: skip

    def _search(self) -> dict | None:
        """Shorten the step until the merit falls and move ``self._x`` there.

        Without a decrease the trial with the smallest merit is taken. Returns the evaluation of
        the new iterate, or ``None`` when no trial was finite.
        """
        start = self._merit(self._x)
        alpha, best, best_alpha = 1.0, math.inf, 0.0
        for _ in range(self.settings.max_backtracks + 1):
            self._step_to(self._trial, alpha)
            state = self._evaluate(self._trial)
            merit = self._merit(self._trial) if state["norms"] else math.inf
            if merit <= (1.0 - 2e-4 * alpha) * start:
                return self._accept(self._trial, state, alpha=alpha, decreased=True)
            if merit < best:
                best, best_alpha = merit, alpha
                self._best.copy_from(self._trial)
            alpha *= 0.5
        if not math.isfinite(best):
            return None
        state = self._evaluate(self._best)  # the residual of the next step
        return self._accept(self._best, state, alpha=best_alpha, decreased=False)

    def _accept(self, trial, state: dict, **facts) -> dict:
        """Move ``self._x`` to ``trial``; ``state`` with the largest change of each field."""
        _difference(self._work, trial, self._x)
        self._x.copy_from(trial)
        return {**state, "increments": self._norms(self._work, "inf"), **facts}

    # ------------------------------------------------------------------------------- solve
    def solve(
        self,
        x: BlockVector,
        references: Mapping[str, float] | None = None,
        accepted: Mapping[str, float] | None = None,
    ) -> BlockNewtonResult:
        """Solve from ``x`` and write the last finite iterate back into it.

        The plain start is ``x`` with the prescribed values at their targets. The residual there
        is what the solve has to bring into balance, so its norm is the reference of the relative
        tolerance of every field that ``references`` leaves out. Reactions do not enter: they
        measure the load so far, not this increment.

        ``accepted`` are the tolerances at which ``x`` was accepted, the ``tolerances`` of the
        solve before. When no prescribed value moves, a plain start within them is a hold: nothing
        has changed, and it is accepted without a linear solve. They are not used when a value
        moves, however little, because they belong to another increment. Pass none when anything
        else in the residual has changed, for example a load. A plain start within the tolerances of
        this solve is accepted as well. A field with a given reference is always compared with its
        own tolerance. Without ``accepted`` and ``atol`` a solve that
        starts at its solution has a reference of rounding size and fails, and so does one with a
        field that is in balance at the plain start and not later: give a reference or ``atol``.

        Otherwise one linear step moves the prescribed values to their targets, with the bounded
        fields kept where they are, and the Newton iterations start there. A fallback, if one is
        set, takes over when any of this fails, except at a plain start whose residual is not
        finite.
        """
        s, names = self.settings, self.layout.names
        given, earlier = dict(references or {}), dict(accepted or {})
        record, report, status, iterations = _Record(), None, "", 0
        x.to_flat(self._x)
        moves = _plain_start(self._x, self._start, self._fixed, self._target, self._bounded,
                             self._lower, self._upper)  # fmt: skip
        state = self._evaluate(self._start)
        reference = {name: float(given.get(name, state["norms"].get(name, 0.0))) for name in names}
        atol = {name: float(s.atol.get(name, 0.0)) for name in names}
        limits = {
            name: max(atol[name], float(s.rtol.get(name, 1e-8)) * reference[name]) for name in names
        }
        hold = {
            name: limits[name] if name in given else max(atol[name], earlier.get(name, 0.0))
            for name in names
        }
        if not state["norms"]:
            status = "nonfinite"
        elif _meets(state, limits) or (not moves and _meets(state, hold)):
            status = "converged"
            limits = limits if _meets(state, limits) else hold
            self._x.copy_from(self._start)
            record.add(state)
        else:
            if moves:
                status, state = self._predict(record)
            if not status:
                status, iterations, state = self._iterate(state, limits, record)
            if status != "converged" and self.fallback.active:
                report, resumed, state = self._alternate(status, limits, record)
                iterations += resumed
                status = "converged" if report.reason == "converged" else "fallback_failed"

        self._xv.from_flat(self._x)
        for name in names:
            x[name].copy_from(self._xv[name])
        return BlockNewtonResult(
            status, iterations, record.solves, dict(state["norms"]), limits, reference,
            dict(state.get("increments", {})), state["active"], record.history, report,
        )  # fmt: skip

    def _predict(self, record: _Record) -> tuple[str, dict]:
        """One linear step that moves the prescribed values to their targets.

        Returns ``""`` or the status of the failure, and the evaluation of ``self._x``.
        """
        state = self._evaluate(self._x)
        if not state["norms"]:
            return "nonfinite", state
        _keep_bounded(self._state, self._jump, self._x, self._fixed, self._target, self._bounded)
        record.solves += 1
        if not self._direction(sort=False):
            return "linear_solve", state
        self._step_to(self._trial, 1.0)
        moved = self._evaluate(self._trial)
        if not moved["norms"]:
            return "nonfinite", state
        self._x.copy_from(self._trial)
        self._start.copy_from(self._trial)
        return "", moved

    def _iterate(
        self, state: dict, limits: Mapping[str, float], record: _Record, coupled: bool = True,
        **label,
    ) -> tuple[str, int, dict]:  # fmt: skip
        """Newton iterations from ``self._x``; ``state`` is its evaluation, just made.

        A coupled solve with a fallback behind it also ends as ``"stalled"``, when it returns to
        the iterate with the lowest measure or finds no lower one for a while.

        Returns the status, the number of iterations and the evaluation of the last iterate.
        """
        s = self.settings
        watch = coupled and self.fallback.active
        failed, lowest, since = 0, math.inf, 0
        for iteration in range(s.max_iters + 1):
            record.add(state, **label)
            if _meets(state, limits):
                return "converged", iteration, state
            if failed >= s.max_failed_searches:
                return "line_search", iteration, state
            if iteration == s.max_iters:
                return "max_iters", iteration, state
            if watch:
                if state["measure"] < lowest:
                    lowest, since = state["measure"], iteration
                    self._lowest.copy_from(self._x)
                elif iteration - since >= _STALL_ITERATIONS or self._is_at(self._lowest):
                    return "stalled", iteration, state
            record.solves += 1
            if not self._direction():
                return "linear_solve", iteration, state
            new = self._search()
            if new is None:
                return "nonfinite", iteration + 1, state
            failed = 0 if new["decreased"] else failed + 1
            state = new
        raise AssertionError("unreachable")

    # ---------------------------------------------------------------------------- fallback
    def _change(self, reference) -> dict[str, float]:
        """Largest change of each field since the flat field ``reference``."""
        _difference(self._work, self._x, reference)
        return self._norms(self._work, "inf")

    def _is_at(self, reference) -> bool:
        """Whether ``self._x`` is the state ``reference`` up to rounding."""
        size = self._norms(self._x, "inf")
        return all(
            change <= _REPEATED * size[name] for name, change in self._change(reference).items()
        )

    def _solve_field(
        self, name: str, limits: Mapping[str, float], record: _Record, number: int
    ) -> tuple[str, int]:
        """Solve for the free values of ``name`` alone; the status and the iterations.

        The other fields take the state of prescribed values. The solver of all fields then has
        identity rows for them; a solver of this field has no rows for them at all.
        """
        _hold_others(self._held, self._fixed, self._block, self.layout.names.index(name))
        self._mask = self._held
        self._solving = name if self._field_systems else None
        try:
            state = self._evaluate(self._x)
            if not state["norms"]:
                return "nonfinite", 0
            limit = max(limits[name], _FIELD_REDUCTION * state["norms"][name])
            label = {"phase": "pass", "pass": number, "field": name}
            status, count, _ = self._iterate(
                state, {**limits, name: limit}, record, coupled=False, **label
            )
            return status, count
        finally:
            self._mask, self._solving = self._fixed, None

    def _alternate(
        self, trigger: str, limits: Mapping[str, float], record: _Record
    ) -> tuple[BlockFallbackReport, int, dict]:
        """Staggered passes from ``self._start``, with the coupled solve after them.

        Returns the report, the coupled iterations and the evaluation of the last state.
        """
        started, solves = time.perf_counter(), record.solves
        if self._field_solver is not None and not self._field_systems:
            self._build_field_systems()
        order = self.fallback.order if self.fallback.order is not None else self.layout.names
        report = BlockFallbackReport(trigger, "max_passes", iterations=dict.fromkeys(order, 0))
        coupled, state = self._passes(report, order, limits, record)
        report.linear_solves = record.solves - solves
        report.factorisations = report.linear_solves if self._direct else 0
        report.seconds = time.perf_counter() - started
        return report, coupled, state

    def _passes(
        self, report: BlockFallbackReport, order, limits: Mapping[str, float], record: _Record
    ) -> tuple[int, dict]:
        """The passes of :meth:`_alternate`; writes their outcome into ``report``."""
        plan = self.fallback
        tol, resume, peak, coupled = plan.tol, plan.resume, 0.0, 0
        self._x.copy_from(self._start)
        self._before.copy_from(self._start)
        for number in range(1, plan.max_passes + 1):
            report.passes = number
            self._older.copy_from(self._before)
            self._before.copy_from(self._x)
            for name in order:
                status, count = self._solve_field(name, limits, record, number)
                report.iterations[name] += count
                if status != "converged":
                    report.reason = "field_failed"
                    report.failed_field, report.field_status = name, status
                    return coupled, self._evaluate(self._x)

            change, size = self._change(self._before), self._norms(self._x, "inf")
            state = {**self._evaluate(self._x), "increments": change}
            record.add(state, phase="pass", **{"pass": number})
            if _meets(state, limits):
                report.reason = "converged"
                return coupled, state
            settled = all(change[name] <= tol * size[name] for name in order)
            repeated = self._is_at(self._before) or self._is_at(self._older)
            peak = max(peak, state["measure"])
            if settled or repeated or state["measure"] <= resume * peak:
                self._saved.copy_from(self._x)
                report.resumes += 1
                status, count, state = self._iterate(
                    state, limits, record, phase="resume", **{"pass": number}
                )
                coupled += count
                if status == "converged":
                    report.reason = "converged"
                    return coupled, state
                self._x.copy_from(self._saved)
                state = self._evaluate(self._x)
                tol, resume = 0.1 * tol, 0.1 * resume
            if repeated:
                report.reason = "no_progress"
                break
        return coupled, state
