"""Deflation coarse space for near-null modes a polynomial preconditioner cannot reach.

``Q = Z S Z^T`` with ``S`` the (pseudo-)inverse of ``E = Z^T A Z``; forms
``"hybrid"`` ``z = y + P(r - A y)``, ``y = Q r`` (default, eigenvalue 1 on ``range(Z)``)
and ``"additive"`` ``z = P r + Q r``. For SPD ``A`` and ``P`` the additive form is SPD and fits
PCG; the hybrid form is not symmetric and needs GMRES, FGMRES or BiCGSTAB. Fixed linear
operators while ``Z``, ``S`` are fixed: assemble once per base linearization, never inside a
(non-flexible) solve.

On several ranks :class:`PieceCoarseSpace` takes its columns from the pieces of a domain
decomposition and :class:`PieceDeflatedPreconditioner` composes it with a preconditioner that
is qualified there.
"""

# No ``from __future__ import annotations``: the kernels take ``ti.template()`` arguments.

import logging
import math
import zlib
from collections.abc import Callable
from typing import Any

import numpy as np
import taichi as ti

from ..utils.backend import as_local, coefficient_kernel
from ..utils.collective import CollectiveFailure, CollectiveSpace, refuse_distributed_solver
from .base import PreconditionerBase, exchanges_ghosts, has_pointwise_apply

logger = logging.getLogger(__name__)


@ti.kernel
def _zero(dst: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = ti.zero(dst[I])


@coefficient_kernel
def _axpy(dst: ti.template(), a: float, x: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = dst[I] + a * x[I]


@coefficient_kernel
def _axpy_indexed(
    dst: ti.template(), coefficients: ti.template(), k: int, scale: float, x: ti.template()
):
    """``dst += scale * coefficients[k] * x`` with the coefficient read on device (no host sync)."""
    a = scale * coefficients[k]
    for I in ti.grouped(dst):
        dst[I] = dst[I] + a * x[I]


@ti.kernel
def _sub_into(dst: ti.template(), a: ti.template(), b: ti.template()):
    """``dst = a - b``; ``dst`` may alias ``b`` (the write is element-local)."""
    for I in ti.grouped(dst):
        dst[I] = a[I] - b[I]


@ti.kernel
def _copy_into(dst: ti.template(), src: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = src[I]


@ti.kernel
def _select_into(dst: ti.template(), src: ti.template(), keep: ti.template()):
    """``dst = src`` where ``keep`` is nonzero, else 0, whatever ``src`` holds there (NaN too)."""
    for I in ti.grouped(dst):
        dst[I] = ti.select(keep[I] != 0, src[I], ti.zero(src[I]))


@ti.kernel
def _divide(dst: ti.template(), by: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = dst[I] / by[I]


@ti.kernel
def _dot_vector_scalar(out: ti.template(), k: int, a: ti.template(), b: ti.template()):
    out[k] = 0.0
    for I in ti.grouped(a):
        out[k] += a[I] * b[I]


@ti.kernel
def _dot_vector_matrix(out: ti.template(), k: int, a: ti.template(), b: ti.template()):
    out[k] = 0.0
    for I in ti.grouped(a):
        out[k] += (a[I] * b[I]).sum()


@ti.kernel
def _dot_pair_scalar(out: ti.template(), i: int, j: int, a: ti.template(), b: ti.template()):
    out[i, j] = 0.0
    for I in ti.grouped(a):
        out[i, j] += a[I] * b[I]


@ti.kernel
def _dot_pair_matrix(out: ti.template(), i: int, j: int, a: ti.template(), b: ti.template()):
    out[i, j] = 0.0
    for I in ti.grouped(a):
        out[i, j] += (a[I] * b[I]).sum()


@ti.kernel
def _small_matvec(out: ti.template(), mat: ti.template(), vec: ti.template(), n: int):
    for i in range(n):
        acc = as_local(0.0, out.dtype)
        for j in range(n):
            acc += mat[i, j] * vec[j]
        out[i] = acc


@ti.kernel
def _normalise_into(dst: ti.template(), src: ti.template(), sq: ti.template(), k: int):
    """``dst = src / sqrt(sq[k])``, or zero on underflow (a breakdown leaves a zero column, not NaN)."""
    scale = as_local(0.0, dst.dtype)
    if sq[k] > 0.0:
        scale = 1.0 / ti.sqrt(sq[k])
    for I in ti.grouped(dst):
        dst[I] = scale * src[I]


def _dot_kernels(field):
    """(vector, pair) reduction kernels for a scalar or matrix layout."""
    if isinstance(field, ti.MatrixField):
        return _dot_vector_matrix, _dot_pair_matrix
    return _dot_vector_scalar, _dot_pair_scalar


def _real_invariant_columns(values, vectors, count):
    """Real spanning set of the ``count`` smallest Ritz directions.

    A conjugate pair contributes its real AND imaginary parts; two real parts
    would duplicate a column and make the Gram matrix singular.
    """
    order = np.argsort(np.abs(values.real))
    columns, taken = [], set()
    for index in order:
        if len(columns) >= count or index in taken:
            continue
        taken.add(int(index))
        vector = vectors[:, index]
        if abs(values[index].imag) <= 1.0e-14 * max(abs(values[index]), 1.0):
            columns.append(np.real(vector))
            continue
        partner = int(np.argmin(np.abs(values - np.conjugate(values[index]))))
        taken.add(partner)
        columns.append(np.real(vector))
        if len(columns) < count:
            columns.append(np.imag(vector))
    return np.stack(columns, axis=1)


class _NotPositive(ValueError):
    """``Z^T A Z`` is not finite and positive: ``A`` has no coarse inverse a PCG solve can use."""


def _coarse_inverse(E, G, rank_tol: float, drop: float):
    """``(S, report)`` from ``E = Z^T A Z`` and ``G = Z^T Z``: ``Z S Z^T`` inverts ``A`` on ``range(Z)``.

    The eigenvectors of ``G`` above ``rank_tol`` give an orthonormal basis of ``range(Z)``, so
    dependent columns are fine; directions of ``E`` below ``drop`` count as null. Dependence is
    decided on unit columns: scaled by their energies, columns in a stiff and in a soft part of
    a body would look dependent.
    """
    asymmetry = float(np.linalg.norm(E - E.T) / max(np.linalg.norm(E), np.finfo(float).tiny))
    E = 0.5 * (E + E.T)
    diagonal = np.diag(E).copy()
    if not np.all(np.isfinite(E)):
        raise _NotPositive("the coarse energy matrix Z^T A Z is not finite")
    if np.any(diagonal <= 0.0):
        raise _NotPositive(
            "a coarse column has non-positive energy z^T A z: A is not positive on "
            "range(Z), or the column is zero (a builder produced fewer columns "
            "than it reported)"
        )
    scale = 1.0 / np.sqrt(np.diag(G))
    E1 = (scale[:, None] * E) * scale[None, :]
    G1 = (scale[:, None] * G) * scale[None, :]
    G1 = 0.5 * (G1 + G1.T)
    wg, Ug = np.linalg.eigh(G1)
    keep_g = wg > rank_tol * max(float(wg.max()), np.finfo(float).tiny)
    if not keep_g.any():
        raise ValueError("the coarse space has numerical rank zero")
    T = Ug[:, keep_g] / np.sqrt(wg[keep_g])
    Eo = T.T @ E1 @ T
    Eo = 0.5 * (Eo + Eo.T)
    w, U = np.linalg.eigh(Eo)
    keep = np.abs(w) > drop * max(float(np.abs(w).max()), np.finfo(float).tiny)
    if not keep.any():
        raise ValueError("every coarse direction was dropped as numerically null")
    inner = T @ ((U[:, keep] / w[keep]) @ U[:, keep].T) @ T.T
    S = (scale[:, None] * inner) * scale[None, :]
    return S, {
        "dimension": len(E),
        "numerical_rank": int(keep_g.sum()),
        "kept": int(keep.sum()),
        # cond(E) in an orthonormal basis of range(Z) (the raw one reflects column scaling).
        "condition": float(np.abs(w).max() / np.abs(w[keep]).min()),
        "min_eigenvalue": float(w.min()),
        "max_eigenvalue": float(w.max()),
        # Non-zero: A is not symmetric on range(Z), which the projector assumes.
        "symmetry_error": asymmetry,
        "energy_min": float(diagonal.min()),
        "energy_max": float(diagonal.max()),
        "rank_tol": float(rank_tol),
        "drop": float(drop),
    }


class CoarseSpace:
    """``m`` coarse columns on the operand layout and ``Q = Z S Z^T`` applied on device.

    Columns are allocated once at ``max_dim`` and refilled in place by a builder;
    ``count`` says how many the current pass uses (never zero-padded: a zero
    column makes ``E`` singular). :meth:`assemble` costs ``count`` A applications
    and one small host transfer; :meth:`apply` has no host sync.
    """

    def __init__(
        self, *, apply_A: Callable[[Any, Any], None], make_field, max_dim: int, dtype=ti.f64
    ):
        if not callable(apply_A):
            raise ValueError("the coarse space needs an apply_A callable")
        if int(max_dim) < 1:
            raise ValueError(f"the coarse dimension must be >= 1; got {max_dim!r}")
        self.apply_A = apply_A
        self.max_dim = int(max_dim)
        self.columns = [make_field() for _ in range(self.max_dim)]
        self._w = make_field()
        self._c = ti.field(dtype, shape=(self.max_dim,))
        self._g = ti.field(dtype, shape=(self.max_dim,))
        self._S = ti.field(dtype, shape=(self.max_dim, self.max_dim))
        self._pairs = ti.field(dtype, shape=(self.max_dim, self.max_dim))
        self._dot_vector, self._dot_pair = _dot_kernels(self.columns[0])
        self.count = 0
        self.ready = False
        self.assemblies = 0
        self.apply_calls = 0
        self.A_applications = 0
        self.last_report: dict[str, Any] | None = None

    def column(self, index: int):
        """The ``index``-th coarse column, filled in place by a builder."""
        if not 0 <= int(index) < self.max_dim:
            raise IndexError(f"coarse column {index!r} outside [0, {self.max_dim})")
        return self.columns[int(index)]

    def _gram(self, count: int) -> np.ndarray:
        for j in range(count):
            for i in range(j + 1):
                self._dot_pair(self._pairs, i, j, self.columns[i], self.columns[j])
        out = self._pairs.to_numpy()[:count, :count]
        return np.triu(out) + np.triu(out, 1).T

    def _energy(self, count: int) -> np.ndarray:
        for j in range(count):
            self.apply_A(self._w, self.columns[j])
            self.A_applications += 1
            for i in range(j + 1):
                self._dot_pair(self._pairs, i, j, self.columns[i], self._w)
        out = self._pairs.to_numpy()[:count, :count]
        return np.triu(out) + np.triu(out, 1).T

    def assemble(
        self, count: int, *, rank_tol: float = 1.0e-8, drop: float = 1.0e-10
    ) -> dict[str, Any]:
        """Build ``S`` from ``Z^T Z`` and ``Z^T A Z`` on the host (the only host work per pass).

        The Gram matrix gives an orthonormal basis of ``range(Z)`` folded into ``S``,
        so dependent columns are fine. Both are scaled to columns of unit norm first.
        ``drop`` is a numerical-rank guard only: the small eigenvalues of ``E`` are
        the near-null directions the coarse space exists to carry.
        """
        count = int(count)
        if not 1 <= count <= self.max_dim:
            raise ValueError(
                f"the coarse space holds at most {self.max_dim} columns; asked for {count}"
            )
        S, report = _coarse_inverse(self._energy(count), self._gram(count), rank_tol, drop)
        padded = np.zeros((self.max_dim, self.max_dim))
        padded[:count, :count] = S
        self._S.from_numpy(np.ascontiguousarray(padded))
        self.count = count
        self.ready = True
        self.assemblies += 1
        self.last_report = {**report, "assemblies": int(self.assemblies)}
        return dict(self.last_report)

    def disable(self) -> dict[str, Any]:
        """Disable deflation for this base linearization (e.g. no band yet); reports ``disabled``."""
        self.ready = False
        self.count = 0
        self.last_report = {"dimension": 0, "disabled": True}
        return dict(self.last_report)

    def apply(self, y, r) -> None:
        """``y = Z S Z^T r`` on device only."""
        if not self.ready:
            raise ValueError(
                "the coarse space has no S: call assemble() at the base linearization "
                "before using it as a deflation"
            )
        for k in range(self.count):
            self._dot_vector(self._c, k, self.columns[k], r)
        _small_matvec(self._g, self._S, self._c, self.count)
        _zero(y)
        for k in range(self.count):
            _axpy_indexed(y, self._g, k, 1.0, self.columns[k])
        self.apply_calls += 1

    def work(self) -> dict[str, int]:
        return {
            "coarse_applications": int(self.apply_calls),
            "coarse_A_applications": int(self.A_applications),
            "coarse_assemblies": int(self.assemblies),
        }


class DeflatedPreconditioner(PreconditionerBase):
    """Base preconditioner ``P`` composed with a coarse correction on the same layout.

    Args:
        base_apply: ``base_apply(z, r)`` callable (not an object), so the caller
            can rebuild what sits underneath each base linearization.
        apply_A: the block's ``A`` action, needed by ``form="hybrid"`` only.
        form: ``"hybrid"`` (default) or ``"additive"``.
    """

    FORMS = ("hybrid", "additive")

    def __init__(
        self, base_apply, *, apply_A, coarse: CoarseSpace, make_field, form: str = "hybrid"
    ):
        if not callable(base_apply):
            raise ValueError("the deflated preconditioner needs a base_apply callable")
        if form not in self.FORMS:
            raise ValueError(f"unknown deflation form {form!r}; one of {self.FORMS}")
        if form == "hybrid" and not callable(apply_A):
            raise ValueError("the hybrid deflation form needs an apply_A callable")
        self.base_apply = base_apply
        self.apply_A = apply_A
        self.coarse = coarse
        self.form = str(form)
        self._y = make_field()
        self._t = make_field() if form == "hybrid" else None
        self.apply_calls = 0
        self.A_applications = 0

    def apply(self, z, r) -> None:
        if not self.coarse.ready:
            # No coarse space this pass: the base preconditioner exactly.
            self.base_apply(z, r)
            self.apply_calls += 1
            return
        self.coarse.apply(self._y, r)
        if self.form == "additive":
            self.base_apply(z, r)
        else:
            self.apply_A(self._t, self._y)
            self.A_applications += 1
            _sub_into(self._t, r, self._t)
            self.base_apply(z, self._t)
        _axpy(z, 1.0, self._y)
        self.apply_calls += 1

    def work(self) -> dict[str, int]:
        return {
            "deflation_applications": int(self.apply_calls),
            "deflation_A_applications": int(self.A_applications),
            **self.coarse.work(),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "object": type(self).__name__,
            "form": self.form,
            "coarse_dimension": int(self.coarse.count),
            "coarse": dict(self.coarse.last_report or {}),
        }


class PieceCoarseSpace:
    """Coarse space of the pieces of a domain decomposition: ``Q = Z S Z^T`` on several ranks.

    Every rank brings the same number of nodal modes of its own piece, for elasticity the
    rigid-body modes of :func:`~tisolvers.linear.rigid_body_modes`. A column is one mode of one
    piece, divided at each node by the number of ranks that store the node and zeroed on
    constrained components, so the columns of all pieces add up to the modes of the whole
    body. A rank stores only its own columns; the coarse matrices have one row per mode and
    rank and are equal on every rank.

    Args:
        apply_A: ``apply_A(y, x)``, the solver's operator: a collective that refreshes the
            ghosts of ``x`` and completes ``y`` on owned entries. It has to keep constrained
            components apart from the free ones.
        make_field: a field of the solver's layout (f64).
        space: the solver's :class:`~tisolvers.utils.collective.CollectiveSpace`.
        modes: ``(nodes * components, m)`` array over every stored node, ghosts included.
        rank: this rank's index; the ranks must be numbered ``0 .. world - 1``.
        exchange: object with the collectives ``refresh(field)`` (overwrite ghosts with the
            owner's value) and ``assemble(field)`` (sum the copies of each node into every
            copy). Only :attr:`exchanged_field` is passed. ``None`` only on one rank that owns
            every stored node.
        selection: field of the layout, nonzero on free components, zero on constrained ones
            and on padding. ``None``: everything is free.
        null_tol: a column is dropped, before any energy is formed, when constraints leave at
            most this fraction of its norm.

    :meth:`assemble` and :meth:`apply` are collectives. One :meth:`assemble` per tangent costs
    one ``A`` action per kept column; it needs no field per column of another rank. Geometry,
    decomposition and selection are read once; build a new object when they change.
    """

    #: Largest ``|E - E^T| / |E|`` taken for the rounding of a symmetric operator.
    SYMMETRY_TOL = 1.0e-8

    def __init__(
        self,
        *,
        apply_A: Callable[[Any, Any], None],
        make_field,
        space: CollectiveSpace,
        modes,
        rank: int = 0,
        exchange=None,
        selection=None,
        null_tol: float = 1.0e-8,
    ):
        self.space = space
        self._world = space.provider.world_size()
        if exchange is None and (self._world > 1 or space.excludes_entries):
            raise ValueError(
                "a coarse space needs an exchange on several ranks and on storage with entries "
                "the rank does not own"
            )
        self.apply_A = apply_A
        self.rank = int(rank)
        self.exchange = exchange
        self.selection = selection
        self.null_tol = float(null_tol)
        modes = np.asarray(modes, dtype=np.float64)
        self._modes = modes  # released once the columns are built
        m = modes.shape[1]
        #: The one field given to ``exchange``.
        self.exchanged_field = make_field()
        self._w = self.exchanged_field
        self._image = make_field()
        self._columns = [make_field() for _ in range(m)]
        capacity = m * self._world
        self._c = ti.field(ti.f64, shape=(capacity,))
        self._g = ti.field(ti.f64, shape=(capacity,))
        self._S = ti.field(ti.f64, shape=(capacity, capacity))
        self._E = ti.field(ti.f64, shape=(capacity, capacity))
        self._G = ti.field(ti.f64, shape=(capacity, capacity))
        self._dot_vector, self._dot_pair = _dot_kernels(self._w)
        #: ``(rank, mode)`` of every kept column, the same list on every rank.
        self.kept: list[tuple[int, int]] | None = None
        self.count = 0
        self.ready = False
        #: Whether the last :meth:`assemble` failed because the operator is not positive (or
        #: not finite) on the coarse space; the same on every rank.
        self.not_positive = False
        self.assemblies = 0
        self.apply_calls = 0
        self.A_applications = 0
        #: Report of the last :meth:`assemble`; ``None`` before the first and after a failure.
        self.last_report: dict[str, Any] | None = None

    def _sum(self, values: np.ndarray) -> np.ndarray:
        if self._world == 1:
            return values
        flat = self.space.provider.sum_floats(tuple(values.ravel().tolist()))
        return np.asarray(flat, dtype=np.float64).reshape(values.shape)

    def _mask(self, dst, src) -> None:
        if self.selection is None:
            _copy_into(dst, src)
        else:
            _select_into(dst, src, self.selection)

    def _build_columns(self) -> None:
        """Weight and mask this rank's modes; decide on every rank which columns are kept."""
        m, first = len(self._columns), self.rank * len(self._columns)
        # Row 0 counts the ranks that claim each index; rows 1 and 2 hold the squared norm of
        # each column before and after the constraints.
        rows = np.zeros((3, m * self._world))
        self._w.fill(1.0)
        if self.exchange is not None:
            self.exchange.assemble(self._w)
        for k, column in enumerate(self._columns):
            host = np.ascontiguousarray(self._modes[:, k]).reshape(column.to_numpy().shape)
            column.from_numpy(host)
            _divide(column, self._w)
            self._dot_vector(self._c, 0, column, column)
            self._mask(column, column)
            self._dot_vector(self._c, 1, column, column)
            rows[:, first + k] = 1.0, self._c[0], self._c[1]
        rows = self._sum(rows)
        if not np.all(rows[0] == 1.0):
            raise CollectiveFailure("coarse space: the ranks are not numbered 0 .. world - 1")
        if not np.all(np.isfinite(rows)):
            raise CollectiveFailure("coarse space: a mode is not finite")
        keep = np.flatnonzero(rows[2] > self.null_tol**2 * rows[1])
        self.kept = [divmod(int(j), m) for j in keep]
        self._mine = [
            (slot, self._columns[mode])
            for slot, (owner, mode) in enumerate(self.kept)
            if owner == self.rank
        ]
        self._modes = None

    def assemble(self, *, rank_tol: float = 1.0e-8, drop: float = 1.0e-12) -> dict[str, Any]:
        """Build ``S`` for the current operator; the same decisions and bits on every rank.

        With no column left (every piece fully constrained) the space is empty:
        :attr:`ready` stays false and the deflated preconditioner is its base.

        Raises:
            ValueError: on one rank, ``modes`` of the wrong shape, or an operator that is not
                symmetric positive definite on the coarse space.
            CollectiveFailure: on every rank of several, any of those on some rank.
        """
        self.ready = False
        self.not_positive = False
        self.last_report = None
        error = None
        size = math.prod(self._w.shape) * int(getattr(self._w, "n", 1))
        if self.kept is None and (self._modes.shape[0] != size or not 0 <= self.rank < self._world):
            error = ValueError(
                f"coarse space: modes have {self._modes.shape[0]} rows for {size} stored "
                f"components, or rank {self.rank} is outside 0 .. {self._world - 1}"
            )
        # The tolerances decide which columns are kept, hence how often A is applied.
        self.space.agree(
            (len(self._columns), self.null_tol, rank_tol, drop),
            error=error,
            names=("modes per rank", "null_tol", "rank_tol", "drop"),
            what="coarse space",
        )
        if self.kept is None:
            self._build_columns()
        self.count = count = len(self.kept)
        self.assemblies += 1
        if count == 0:
            self.last_report = {"dimension": 0, "disabled": True}
            return dict(self.last_report)
        self._E.fill(0.0)
        self._G.fill(0.0)
        own = dict(self._mine)
        for j in range(count):
            _zero(self._w)
            if j in own:
                _copy_into(self._w, own[j])
            if self.exchange is not None:
                self.exchange.assemble(self._w)
            for i, column in self._mine:
                self._dot_pair(self._G, i, j, column, self._w)
            self.apply_A(self._image, self._w)
            self.A_applications += 1
            self._mask(self._w, self._image)
            if self.exchange is not None:
                self.exchange.refresh(self._w)
            for i, column in self._mine:
                self._dot_pair(self._E, i, j, column, self._w)
        E, G = self._sum(
            np.stack([f.to_numpy()[:count, :count] for f in (self._E, self._G)]),
        )
        S = np.zeros((count, count))
        report: dict[str, Any] = {}
        try:
            S, report = _coarse_inverse(E, G, rank_tol, drop)
            if report["symmetry_error"] > self.SYMMETRY_TOL:
                raise ValueError(
                    "the operator is not symmetric on the coarse space (relative error "
                    f"{report['symmetry_error']:.1e})"
                )
            if report["min_eigenvalue"] < -drop * report["max_eigenvalue"]:
                raise _NotPositive("the operator is not positive on the coarse space")
            S = 0.5 * (S + S.T)
        except (ValueError, np.linalg.LinAlgError) as exc:
            error = exc
        _, (self.not_positive,) = self.space.agree_values((), (isinstance(error, _NotPositive),))
        self.space.agree((), error=error, what="coarse space")
        # Rank 0's inverse for everyone: LAPACK need not give equal bits on unlike machines.
        S = self._sum(S if self.rank == 0 else np.zeros_like(S))
        padded = np.zeros(self._S.shape)
        padded[:count, :count] = S
        self._S.from_numpy(padded)
        self.ready = True
        self.last_report = {
            **report,
            "columns_dropped": len(self._columns) * self._world - count,
            "assemblies": int(self.assemblies),
        }
        return dict(self.last_report)

    def apply(self, y, r) -> None:
        """``y = Z S Z^T r``, complete on every stored entry; ``r`` is read on owned free entries."""
        if not self.ready:
            raise ValueError("the coarse space has no S: call assemble() for this operator first")
        self._mask(self._w, r)
        if self.exchange is not None:
            self.exchange.refresh(self._w)
        self._c.fill(0.0)
        for slot, column in self._mine:
            self._dot_vector(self._c, slot, column, self._w)
        if self._world > 1:
            self.space.provider.reduce_lanes(self._c, self.count, "sum")
        _small_matvec(self._g, self._S, self._c, self.count)
        _zero(self._w)
        for slot, column in self._mine:
            _axpy_indexed(self._w, self._g, slot, 1.0, column)
        if self.exchange is not None:
            self.exchange.assemble(self._w)
        _copy_into(y, self._w)
        self.apply_calls += 1

    work = CoarseSpace.work


class PieceDeflatedPreconditioner(DeflatedPreconditioner):
    """``P + Q`` with ``Q`` from a :class:`PieceCoarseSpace`, for PCG on several ranks.

    The sum is SPD for an SPD ``P``. The hybrid form is not offered here: it is not symmetric.

    A tangent that is not positive on the coarse space (softening, buckling) has no SPD
    correction. The apply is then ``P`` until the next operator, with a warning, so the
    preconditioner stays SPD and the Krylov solver meets such a tangent as with ``P`` alone.

    Args:
        base: the preconditioner ``P``, SPD and qualified on several ranks with ghosts: a class
            with a pointwise apply (block Jacobi, diagonal) or one that sets
            ``EXCHANGES_GHOSTS``.
        coarse: the :class:`PieceCoarseSpace`; while it is empty the apply is ``P``.
        make_field: a field of the solver's layout.
        revision_provider: zero-argument callable whose value changes whenever the operator of
            ``coarse`` does, equal on every rank. While it stands, :meth:`assemble` keeps the
            coarse inverse, or the finding that the operator is not positive, and refreshes the
            base alone. ``None``: every :meth:`assemble` builds the coarse inverse.
    """

    COLLECTIVE_APPLY = True
    EXCHANGES_GHOSTS = True

    def __init__(
        self,
        base: PreconditionerBase,
        *,
        coarse: PieceCoarseSpace,
        make_field,
        revision_provider: Callable[[], object] | None = None,
    ):
        if not (has_pointwise_apply(base) or exchanges_ghosts(base)):
            refuse_distributed_solver(
                f"{type(self).__name__} with {type(base).__name__}",
                coarse.space.provider.world_size(),
                "its base has neither a pointwise apply nor one that exchanges its ghosts",
            )
        super().__init__(
            base.apply, apply_A=None, coarse=coarse, make_field=make_field, form="additive"
        )
        self.base = base
        self._revision_provider = revision_provider
        self._built_revision: object = None

    def assemble(self) -> None:
        """Refresh the base and, for a new operator, the coarse space; a collective.

        Raises:
            CollectiveFailure: on every rank of several, a base, coarse space or revision
                provider that failed on some rank, or ranks with another class of base or of
                which only some have a new operator. On one rank the failure is raised as it is.
        """
        kind = f"{type(self.base).__module__}.{type(self.base).__qualname__}"
        agree = self.coarse.space.agree
        error = revision = None
        try:
            if self._revision_provider is not None:
                revision = self._revision_provider()
        except Exception as exc:  # the peers must not wait for this rank
            error = exc
        unchanged = revision is not None and revision == self._built_revision
        # The class decides which collectives an apply makes, and a base may make some here
        # already; an unchanged operator skips those of the coarse space.
        agree(
            (zlib.crc32(kind.encode()), unchanged),
            error=error,
            names=("class of the base", "whether the operator is new"),
            what="deflated preconditioner",
        )
        try:
            self.base.assemble()
        except Exception as exc:  # whatever it is, the peers must not wait for this rank
            error = exc
        agree((), error=error, what="base preconditioner")
        if unchanged:
            return
        self._built_revision = None
        try:
            self.coarse.assemble()
        except (ValueError, CollectiveFailure) as exc:
            if not self.coarse.not_positive:
                raise
            logger.warning("no coarse correction for this operator: %s", exc)
            self.coarse.last_report = {"dimension": self.coarse.count, "disabled": True}
        self._built_revision = revision

    def apply(self, z, r) -> None:
        """``z = P r + Q r``; ``z = P r`` without a coarse inverse."""
        if self.coarse.last_report is None:
            raise RuntimeError(
                "PieceDeflatedPreconditioner.apply needs a coarse space whose assemble() succeeded"
            )
        super().apply(z, r)


class RitzCoarseSpaceBuilder:
    """Near-null Ritz vectors of ``P A`` from one short Arnoldi run (physics-agnostic).

    ``P A`` clusters near 1 where the polynomial works and near 0 on the band
    modes; that separation lets a short run resolve the bottom of the spectrum.
    The step count is the lever (measured 60 steps -> 868 iterations, 240 -> 32),
    roughly ``m ~ steps / 2.5``; memory is ``steps`` fields. The start vector goes
    through the operator once so the Krylov space lies in ``range(P A)`` (a singular
    ``A``, e.g. a Galerkin tangent, otherwise yields exact-null "Ritz" vectors);
    Ritz values below ``null_floor`` are dropped and kept columns are ``polish``ed.
    see lesson L339
    """

    def __init__(
        self,
        *,
        apply_operator: Callable[[Any, Any], None],
        make_field,
        steps: int,
        seed: int = 20260923,
        dtype=ti.f64,
        seed_through_operator: bool = True,
        null_floor: float = 1.0e-12,
        polish: bool = True,
    ):
        if not callable(apply_operator):
            raise ValueError("the Ritz builder needs the preconditioned operator action")
        if int(steps) < 2:
            raise ValueError(f"the Arnoldi run needs at least 2 steps; got {steps!r}")
        self.apply_operator = apply_operator
        self.steps = int(steps)
        self.seed = int(seed)
        self.seed_through_operator = bool(seed_through_operator)
        if not 0.0 <= float(null_floor) < 1.0:
            raise ValueError(
                f"null_floor is relative to the largest Ritz value; got {null_floor!r}"
            )
        self.null_floor = float(null_floor)
        self.polish = bool(polish)
        self.basis = [make_field() for _ in range(self.steps + 1)]
        self._w = make_field()
        self._h = ti.field(dtype, shape=(self.steps + 1,))
        self._H = np.zeros((self.steps + 1, self.steps))
        self._dot_vector, _ = _dot_kernels(self.basis[0])
        self.builds = 0
        self.operator_applications = 0
        self.last_report: dict[str, Any] | None = None

    def _seed_vector(self, field) -> None:
        arr = field.to_numpy()
        arr[...] = np.random.default_rng(self.seed + self.builds).standard_normal(arr.shape)
        field.from_numpy(np.ascontiguousarray(arr))

    def build(self, coarse: CoarseSpace, count: int) -> dict[str, Any]:
        """Fill up to ``count`` columns of ``coarse`` with the smallest Ritz vectors.

        Assemble ``report["harvested"]`` columns, which is fewer than ``count`` on
        an early Arnoldi breakdown.
        """
        count = int(count)
        if not 1 <= count <= coarse.max_dim:
            raise ValueError(
                f"asked for {count} Ritz vectors; the coarse space holds {coarse.max_dim}"
            )
        if count > self.steps:
            raise ValueError(f"asked for {count} Ritz vectors from a {self.steps}-step Arnoldi run")
        self._H[...] = 0.0
        if self.seed_through_operator:
            # basis[0] is free until the normalisation below overwrites it.
            self._seed_vector(self.basis[0])
            self.apply_operator(self._w, self.basis[0])
            self.operator_applications += 1
        else:
            self._seed_vector(self._w)
        self._dot_vector(self._h, 0, self._w, self._w)
        if not float(self._h[0]) > 0.0:
            raise ValueError(
                "the Ritz start vector is zero: the operator annihilated a random vector"
            )
        _normalise_into(self.basis[0], self._w, self._h, 0)
        used = self.steps
        for k in range(self.steps):
            self.apply_operator(self._w, self.basis[k])
            self.operator_applications += 1
            for i in range(k + 1):
                self._dot_vector(self._h, i, self.basis[i], self._w)
                _axpy_indexed(self._w, self._h, i, -1.0, self.basis[i])
            self._dot_vector(self._h, self.steps, self._w, self._w)
            _normalise_into(self.basis[k + 1], self._w, self._h, self.steps)
            column = self._h.to_numpy()
            self._H[: k + 1, k] = column[: k + 1]
            self._H[k + 1, k] = math.sqrt(max(float(column[self.steps]), 0.0))
            if not (self._H[k + 1, k] > 0.0):
                used = k + 1
                break
        H = self._H[:used, :used]
        values, vectors = np.linalg.eig(H)
        # Rounding grows null-space components where the subdiagonal is small: drop
        # Ritz values at machine zero, then polish each kept column through the operator.
        magnitude = np.abs(values)
        kept = magnitude > self.null_floor * float(magnitude.max(initial=0.0))
        dropped = int(np.count_nonzero(~kept))
        harvested = 0
        if np.any(kept):
            harvest = _real_invariant_columns(values[kept], vectors[:, kept], count)
            harvested = int(harvest.shape[1])
            for j, column in enumerate(harvest.T):
                target = coarse.column(j)
                _zero(target)
                for i in range(used):
                    if column[i] == 0.0:
                        continue
                    _axpy(target, float(column[i]), self.basis[i])
                if self.polish:
                    self.apply_operator(self._w, target)
                    self.operator_applications += 1
                    _zero(target)
                    _axpy(target, 1.0, self._w)
        self.builds += 1
        ritz = np.sort(np.abs(values.real))
        ritz_kept = np.sort(np.abs(values[kept].real))
        self.last_report = {
            "builder": "ritz",
            "arnoldi_steps": int(self.steps),
            "arnoldi_steps_used": int(used),
            "requested": int(count),
            "harvested": harvested,
            "seed_through_operator": self.seed_through_operator,
            "polished": bool(self.polish),
            "null_floor": float(self.null_floor),
            "ritz_dropped_below_floor": dropped,
            "ritz_min": float(ritz[0]),
            "ritz_max": float(ritz[-1]),
            "ritz_min_kept": float(ritz_kept[0]) if ritz_kept.size else None,
            "ritz_kept_max": (
                float(ritz_kept[min(harvested, ritz_kept.size) - 1]) if harvested else None
            ),
            "operator_applications": int(self.operator_applications),
            "builds": int(self.builds),
        }
        return dict(self.last_report)
