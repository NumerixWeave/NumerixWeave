"""Deflation coarse space for near-null modes a polynomial preconditioner cannot reach.

``Q = Z S Z^T`` with ``S`` the (pseudo-)inverse of ``E = Z^T A Z``; forms
``"hybrid"`` ``z = y + P(r - A y)``, ``y = Q r`` (default, eigenvalue 1 on ``range(Z)``)
and ``"additive"`` ``z = P r + Q r``. Fixed linear operators while ``Z``, ``S`` are
fixed: assemble once per base linearization, never inside a (non-flexible) solve.
"""

# No ``from __future__ import annotations``: the kernels take ``ti.template()`` arguments.

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import taichi as ti

from .base import PreconditionerBase


@ti.kernel
def _zero(dst: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = ti.zero(dst[I])


@ti.kernel
def _axpy(dst: ti.template(), a: float, x: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = dst[I] + a * x[I]


@ti.kernel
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
        acc = 0.0
        for j in range(n):
            acc += mat[i, j] * vec[j]
        out[i] = acc


@ti.kernel
def _normalise_into(dst: ti.template(), src: ti.template(), sq: ti.template(), k: int):
    """``dst = src / sqrt(sq[k])``, or zero on underflow (a breakdown leaves a zero column, not NaN)."""
    scale = 0.0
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
        so dependent columns are fine. ``E`` is normalised to a unit diagonal first.
        ``drop`` is a numerical-rank guard only: the small eigenvalues of ``E`` are
        the near-null directions the coarse space exists to carry.
        """
        count = int(count)
        if not 1 <= count <= self.max_dim:
            raise ValueError(
                f"the coarse space holds at most {self.max_dim} columns; asked for {count}"
            )
        E = self._energy(count)
        asymmetry = float(np.linalg.norm(E - E.T) / max(np.linalg.norm(E), np.finfo(float).tiny))
        E = 0.5 * (E + E.T)
        diagonal = np.diag(E).copy()
        if not np.all(np.isfinite(E)):
            raise ValueError("the coarse energy matrix Z^T A Z is not finite")
        if np.any(diagonal <= 0.0):
            raise ValueError(
                "a coarse column has non-positive energy z^T A z: A is not positive on "
                "range(Z), or the column is zero (a builder produced fewer columns "
                "than it reported)"
            )
        scale = 1.0 / np.sqrt(diagonal)
        E1 = (scale[:, None] * E) * scale[None, :]
        G1 = (scale[:, None] * self._gram(count)) * scale[None, :]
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
        padded = np.zeros((self.max_dim, self.max_dim))
        padded[:count, :count] = S
        self._S.from_numpy(np.ascontiguousarray(padded))
        self.count = count
        self.ready = True
        self.assemblies += 1
        self.last_report = {
            "dimension": count,
            "numerical_rank": int(keep_g.sum()),
            "kept": int(keep.sum()),
            # cond(E) of the NORMALISED matrix (the raw one reflects column scaling).
            "condition": float(np.abs(w).max() / np.abs(w[keep]).min()),
            "min_eigenvalue": float(w.min()),
            "max_eigenvalue": float(w.max()),
            # Non-zero: A is not symmetric on range(Z), which the projector assumes.
            "symmetry_error": asymmetry,
            "energy_min": float(diagonal.min()),
            "energy_max": float(diagonal.max()),
            "rank_tol": float(rank_tol),
            "drop": float(drop),
            "assemblies": int(self.assemblies),
        }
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
