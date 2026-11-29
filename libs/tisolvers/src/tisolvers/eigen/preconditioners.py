"""Fixed SPD residual preconditioners for :class:`~tisolvers.eigen.LOBPCGSolver`.

LOBPCG needs ONE fixed symmetric positive-definite linear map for the whole solve.
Actions: :class:`JacobiPreconditioner`, :class:`ChebyshevPreconditioner` (device-only,
with block forms); setup tools: :func:`estimate_lambda_max`, :func:`gershgorin_upper_bound`,
:func:`probe_spd_action`. An inner Krylov solve is rejected: it is not a linear map.
"""

# No ``from __future__ import annotations``: the kernels take ``ti.template()`` arguments.

import math
from dataclasses import dataclass

import numpy as np
import taichi as ti

from ..utils.csr_rowsums import csr_abs_row_sums
from ..utils.spd_contract import (
    DeclaredSPDAction,  # noqa: F401  (re-export; defined in utils.spd_contract)
    SPDContract,
    SPDQualificationError,
    attach_spd_preconditioner,  # noqa: F401  (re-export)
    chebyshev_coefficients,
    qualify_spd_action,
)


@ti.data_oriented
class JacobiPreconditioner:
    """``T = D^-1`` for a finite, strictly positive diagonal ``D`` (host array at setup).

    For a projected problem pass ``1`` on constrained coordinates.
    """

    operator_applications_per_apply = 0
    supports_block = True

    def __init__(self, diagonal):
        diagonal = np.asarray(diagonal, dtype=np.float64)
        if diagonal.ndim != 1 or diagonal.size < 1:
            raise ValueError("Jacobi diagonal must be a nonempty one-dimensional array")
        if not np.isfinite(diagonal).all() or np.any(diagonal <= 0.0):
            raise SPDQualificationError(
                "Jacobi requires a finite strictly positive diagonal; a nonpositive "
                "entry makes D^-1 indefinite"
            )
        inverse = 1.0 / diagonal
        if not np.isfinite(inverse).all():
            raise SPDQualificationError("Jacobi reciprocal diagonal is not representable in f64")
        self.n = int(diagonal.size)
        self.inverse = ti.field(ti.f64, shape=self.n)
        self.inverse.from_numpy(inverse)
        self.spd_contract = SPDContract("jacobi")

    @ti.kernel
    def apply(self, out: ti.template(), inp: ti.template()):
        for i in range(self.n):
            out[i] = self.inverse[i] * inp[i]

    @ti.kernel
    def apply_block(self, out: ti.template(), inp: ti.template(), columns: ti.template()):
        for i, j in ti.ndrange(self.n, columns):
            out[i, j] = self.inverse[i] * inp[i, j]


_IDENTITY, _DIAGONAL, _CALLBACK = 0, 1, 2


@ti.data_oriented
class ChebyshevPreconditioner:
    """Fixed Chebyshev approximate inverse ``T = p(M^-1 A) M^-1`` of an SPD ``A``.

    ``1 - lam p(lam) = T_k((d - lam) / c) / T_k(d / c)`` with ``d, c`` the midpoint
    and half-width of ``[lam_lo, lam_hi]`` and ``k = degree``; one application costs
    ``degree - 1`` applications of ``A`` and ``degree`` of ``inner`` (None = identity).
    ``T`` is SPD iff ``p > 0`` on the spectrum of ``M^-1 A``: ``lam_lo`` need not bound
    ``lambda_min``, but ``lam_hi`` MUST bound ``lambda_max`` -- for an even degree
    ``p <= 0`` once ``lam >= lam_lo + lam_hi``; odd degrees stay positive and are
    recommended. ``block_columns = m`` adds ``apply_block`` on ``(N, >= m)`` fields
    (``m = 3 * block_size`` for LOBPCG). ``out`` must not alias ``inp``.
    """

    def __init__(
        self,
        apply_A,
        n,
        lam_lo,
        lam_hi,
        degree,
        inner=None,
        *,
        apply_A_block=None,
        block_columns=None,
    ):
        if not callable(apply_A):
            raise ValueError("ChebyshevPreconditioner needs an apply_A(out, inp) callable")
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
            raise ValueError("degree must be a positive integer")
        lam_lo, lam_hi = float(lam_lo), float(lam_hi)
        if not (math.isfinite(lam_lo) and math.isfinite(lam_hi) and 0.0 < lam_lo < lam_hi):
            raise ValueError("interval must satisfy 0 < lam_lo < lam_hi < inf")
        if apply_A_block is not None and not callable(apply_A_block):
            raise ValueError("apply_A_block must be a callable block operator")
        if block_columns is not None and (
            isinstance(block_columns, bool)
            or not isinstance(block_columns, int)
            or block_columns < 1
        ):
            raise ValueError("block_columns must be None or a positive integer")
        self.apply_A = apply_A
        self.apply_A_block = apply_A_block
        self.block_columns = block_columns
        self.supports_block = block_columns is not None
        self.n = n
        self.degree = degree
        self.lam_lo, self.lam_hi = lam_lo, lam_hi
        self.operator_applications_per_apply = degree - 1
        self.inner_applications_per_apply = degree
        self._mode = _IDENTITY
        self._inner_apply = None
        self._scale = None
        self._inner_apply_block = None
        if inner is not None:
            self._inner_apply = qualify_spd_action(inner)
            if block_columns is not None and getattr(inner, "supports_block", False):
                self._inner_apply_block = qualify_spd_action(inner, block=True)
            if isinstance(inner, JacobiPreconditioner):
                if inner.n != n:
                    raise ValueError("inner Jacobi size does not match n")
                self._mode = _DIAGONAL
                self._scale = inner.inverse
            else:
                self._mode = _CALLBACK
        self.inner_name = None if inner is None else inner.spd_contract.name
        coefficients = np.asarray(chebyshev_coefficients(lam_lo, lam_hi, degree), np.float64)
        if not np.isfinite(coefficients).all():
            raise ValueError("Chebyshev coefficients are not finite for this interval")
        self.coefficients = coefficients
        self.coef = ti.field(ti.f64, shape=(degree, 2))
        self.coef.from_numpy(coefficients)
        self.r = ti.field(ti.f64, shape=n)
        self.s = ti.field(ti.f64, shape=n)
        self.p = ti.field(ti.f64, shape=n)
        self.w = ti.field(ti.f64, shape=n)
        if self._scale is None:
            self._scale = self.s
        self.R = self.S = self.P = self.W = None
        if block_columns is not None:
            shape = (n, block_columns)
            self.R = ti.field(ti.f64, shape=shape)
            self.P = ti.field(ti.f64, shape=shape)
            self.W = ti.field(ti.f64, shape=shape)
            if self._mode == _CALLBACK:
                self.S = ti.field(ti.f64, shape=shape)
        label = "identity" if inner is None else self.inner_name
        self.spd_contract = SPDContract(f"chebyshev[degree={degree}, inner={label}]")

    def apply(self, out, inp):
        """``out = p(M^-1 A) M^-1 inp``; a fixed launch schedule, no host reads."""
        last = self.degree - 1
        for i in range(self.degree):
            source = inp if i == 0 else self.r
            if self._mode == _CALLBACK:
                self._inner_apply(self.s, source)
            self._step(out, source, self._scale, i, self._mode)
            if i != last:
                self.apply_A(self.w, self.p)
                self._residual(source, i)

    @ti.kernel
    def _step(
        self,
        out: ti.template(),
        source: ti.template(),
        scale: ti.template(),
        i: ti.i32,
        mode: ti.template(),
    ):
        a = self.coef[i, 0]
        b = self.coef[i, 1]
        for j in range(self.n):
            s = source[j]
            if ti.static(mode == _DIAGONAL):
                s = scale[j] * source[j]
            if ti.static(mode == _CALLBACK):
                s = self.s[j]
            p = s
            if i > 0:
                p = b * self.p[j] + s
            self.p[j] = p
            if i == 0:
                out[j] = a * p
            else:
                out[j] += a * p

    @ti.kernel
    def _residual(self, source: ti.template(), i: ti.i32):
        a = self.coef[i, 0]
        for j in range(self.n):
            self.r[j] = source[j] - a * self.w[j]

    def apply_block(self, out, inp, columns):
        """``out[:, :columns] = p(M^-1 A) M^-1 inp[:, :columns]``; fixed launches, no host reads."""
        if self.block_columns is None:
            raise RuntimeError("block form needs ChebyshevPreconditioner(..., block_columns=m)")
        if columns > self.block_columns:
            raise ValueError("columns exceed the block_columns work capacity")
        last = self.degree - 1
        for i in range(self.degree):
            source = inp if i == 0 else self.R
            if self._mode == _CALLBACK:
                self._inner_block(source, columns)
            self._step_block(out, source, self._scale, i, self._mode, columns)
            if i != last:
                self._operator_block(columns)
                self._residual_block(source, i, columns)

    def _inner_block(self, source, columns):
        if self._inner_apply_block is not None:
            self._inner_apply_block(self.S, source, columns)
            return
        for j in range(columns):
            self._extract(self.s, source, j)
            self._inner_apply(self.w, self.s)
            self._insert(self.S, self.w, j)

    def _operator_block(self, columns):
        if self.apply_A_block is not None:
            self.apply_A_block(self.W, self.P, columns)
            return
        for j in range(columns):
            self._extract(self.s, self.P, j)
            self.apply_A(self.w, self.s)
            self._insert(self.W, self.w, j)

    @ti.kernel
    def _extract(self, column: ti.template(), block: ti.template(), j: ti.i32):
        for i in range(self.n):
            column[i] = block[i, j]

    @ti.kernel
    def _insert(self, block: ti.template(), column: ti.template(), j: ti.i32):
        for i in range(self.n):
            block[i, j] = column[i]

    @ti.kernel
    def _step_block(
        self,
        out: ti.template(),
        source: ti.template(),
        scale: ti.template(),
        i: ti.i32,
        mode: ti.template(),
        columns: ti.template(),
    ):
        a = self.coef[i, 0]
        b = self.coef[i, 1]
        for j, k in ti.ndrange(self.n, columns):
            s = source[j, k]
            if ti.static(mode == _DIAGONAL):
                s = scale[j] * source[j, k]
            if ti.static(mode == _CALLBACK):
                s = self.S[j, k]
            p = s
            if i > 0:
                p = b * self.P[j, k] + s
            self.P[j, k] = p
            if i == 0:
                out[j, k] = a * p
            else:
                out[j, k] += a * p

    @ti.kernel
    def _residual_block(self, source: ti.template(), i: ti.i32, columns: ti.template()):
        a = self.coef[i, 0]
        for j, k in ti.ndrange(self.n, columns):
            self.R[j, k] = source[j, k] - a * self.W[j, k]

    def describe(self):
        return {
            "kind": "chebyshev",
            "degree": self.degree,
            "lam_lo": self.lam_lo,
            "lam_hi": self.lam_hi,
            "inner": self.inner_name,
            "block_columns": self.block_columns,
            "block_operator": self.apply_A_block is not None,
            "operator_applications_per_apply": self.operator_applications_per_apply,
            "inner_applications_per_apply": self.inner_applications_per_apply,
        }


@dataclass(frozen=True)
class LambdaMaxEstimate:
    """Setup-time spectral bound for ``M^-1 A``.

    ``rayleigh`` is a lower bound of ``lambda_max`` converging from below;
    ``upper = safety * rayleigh`` is the ``lam_hi`` to pass, valid only if the
    safety factor covers the remaining gap (check ``relative_change``).
    """

    rayleigh: float
    upper: float
    safety: float
    steps: int
    relative_change: float
    history: tuple
    operator_applications: int
    inner_applications: int


@ti.data_oriented
class _PowerIteration:
    def __init__(self, n, steps):
        self.n = n
        self.v = ti.field(ti.f64, shape=n)
        self.w = ti.field(ti.f64, shape=n)
        self.z = ti.field(ti.f64, shape=n)
        self.history = ti.field(ti.f64, shape=steps)
        self.sums = ti.field(ti.f64, shape=3)

    @ti.kernel
    def reduce(self, step: ti.i32, identity: ti.i32):
        for k in range(3):
            self.sums[k] = 0.0
        for j in range(self.n):
            z = self.z[j]
            if identity:
                z = self.w[j]
                self.z[j] = z
            self.sums[0] += self.w[j] * z
            self.sums[1] += self.v[j] * self.w[j]
            self.sums[2] += z * z
        # Rayleigh quotient of M^-1 A in the A inner product: (Av, M^-1 Av)/(v, Av).
        # Sentinels: -1 nonpositive A curvature, -2 nonpositive inner curvature.
        numerator, denominator = self.sums[0], self.sums[1]
        value = numerator / denominator
        if denominator <= 0.0:
            value = -1.0
        elif numerator <= 0.0:
            value = -2.0
        self.history[step] = value

    @ti.kernel
    def normalize(self):
        for j in range(self.n):
            norm = ti.sqrt(self.sums[2])
            if norm > 0.0:
                self.v[j] = self.z[j] / norm


def estimate_lambda_max(apply_A, n, *, inner=None, steps=40, safety=1.1, seed=20261006):
    """Power iteration for ``lambda_max(M^-1 A)`` with a safety factor (setup time only).

    One ``A`` and one inner application per step, history read back once. Short
    runs under-estimate (5 steps: 15-26% low on 3-D grids; 40 steps: <= 2.5%).
    Raises :class:`SPDQualificationError` on nonpositive curvature (A or inner not SPD).
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError("steps must be an integer >= 2")
    safety = float(safety)
    if not (math.isfinite(safety) and safety >= 1.0):
        raise ValueError("safety must be a finite factor >= 1")
    inner_apply = None if inner is None else qualify_spd_action(inner)
    work = _PowerIteration(n, steps)
    start = np.random.default_rng(seed).standard_normal(n)
    work.v.from_numpy(start / np.linalg.norm(start))
    for step in range(steps):
        apply_A(work.w, work.v)
        if inner_apply is not None:
            inner_apply(work.z, work.w)
        work.reduce(step, int(inner_apply is None))
        work.normalize()
    history = work.history.to_numpy()
    if np.any(history == -1.0):
        raise SPDQualificationError("power iteration met v^T A v <= 0: A is not SPD")
    if np.any(history == -2.0):
        raise SPDQualificationError(
            "power iteration met (Av)^T M^-1 (Av) <= 0: the inner action is not SPD"
        )
    if not np.isfinite(history).all():
        raise SPDQualificationError("power iteration produced a nonfinite Rayleigh quotient")
    rayleigh = float(history.max())
    relative_change = float(abs(history[-1] - history[-2]) / history[-1])
    return LambdaMaxEstimate(
        rayleigh=rayleigh,
        upper=safety * rayleigh,
        safety=safety,
        steps=steps,
        relative_change=relative_change,
        history=tuple(float(value) for value in history),
        operator_applications=steps,
        inner_applications=0 if inner is None else steps,
    )


def gershgorin_upper_bound(matrix, inverse_diagonal=None):
    """Rigorous host bound ``lambda_max(D^-1 A) <= max_i d_i^-1 sum_j |a_ij|``.
    ``matrix`` is any CSR object (``indptr``, ``indices``, ``data``); ``inverse_diagonal``
    is ``D^-1`` (None = identity). Valid for symmetric ``A`` and positive ``D``.
    """
    indptr = np.asarray(matrix.indptr)
    rows = csr_abs_row_sums(indptr, matrix.data, indptr.size - 1, method="reduceat")
    if inverse_diagonal is not None:
        inverse_diagonal = np.asarray(inverse_diagonal, dtype=np.float64)
        if inverse_diagonal.shape != rows.shape or np.any(inverse_diagonal <= 0.0):
            raise ValueError("inverse_diagonal must be positive with one entry per row")
        rows = rows * inverse_diagonal
    return float(rows.max())


@ti.data_oriented
class _Probe:
    def __init__(self, n):
        self.n = n
        self.fields = {
            name: ti.field(ti.f64, shape=n) for name in ("x", "y", "s", "tx", "ty", "ts", "tx2")
        }

    @ti.kernel
    def add(self, out: ti.template(), a: ti.template(), b: ti.template()):
        for i in range(self.n):
            out[i] = a[i] + b[i]


def probe_spd_action(action, n, *, trials=3, seed=20261007, rtol=1e-8):
    """Setup-time check of an action on random vectors (host reads; never inside a solve).

    Tests repeatability, additivity (linearity), symmetry and positive Rayleigh
    quotients; necessary, not sufficient. Returns a report or raises
    :class:`SPDQualificationError`.
    """
    apply = action.apply if hasattr(action, "apply") else action
    if not callable(apply):
        raise ValueError("probe needs an apply(out, inp) callable")
    probe = _Probe(n)
    f = probe.fields
    rng = np.random.default_rng(seed)
    worst = {"repeat": 0.0, "additivity": 0.0, "symmetry": 0.0}
    minimum_rayleigh = math.inf
    for _ in range(trials):
        f["x"].from_numpy(rng.standard_normal(n))
        f["y"].from_numpy(rng.standard_normal(n))
        probe.add(f["s"], f["x"], f["y"])
        apply(f["tx"], f["x"])
        apply(f["ty"], f["y"])
        apply(f["ts"], f["s"])
        apply(f["tx2"], f["x"])
        x, y = f["x"].to_numpy(), f["y"].to_numpy()
        tx, ty, ts, tx2 = (f[k].to_numpy() for k in ("tx", "ty", "ts", "tx2"))
        if not all(np.isfinite(v).all() for v in (tx, ty, ts, tx2)):
            raise SPDQualificationError("probe: action returned nonfinite values")
        scale = np.linalg.norm(tx) + np.linalg.norm(ty)
        worst["repeat"] = max(worst["repeat"], np.linalg.norm(tx2 - tx) / max(scale, 1e-300))
        worst["additivity"] = max(
            worst["additivity"], np.linalg.norm(ts - tx - ty) / max(scale, 1e-300)
        )
        cross = np.linalg.norm(x) * np.linalg.norm(ty) + np.linalg.norm(y) * np.linalg.norm(tx)
        worst["symmetry"] = max(worst["symmetry"], abs(x @ ty - y @ tx) / max(cross, 1e-300))
        for v, tv in ((x, tx), (y, ty)):
            minimum_rayleigh = min(minimum_rayleigh, float(v @ tv) / float(v @ v))
    report = {**{k: float(v) for k, v in worst.items()}, "minimum_rayleigh": minimum_rayleigh}
    if worst["repeat"] > rtol:
        raise SPDQualificationError(f"probe: action is not a fixed map ({report})")
    if worst["additivity"] > rtol:
        raise SPDQualificationError(
            f"probe: action is not linear -- a variable or nonlinear inner solve ({report})"
        )
    if worst["symmetry"] > rtol:
        raise SPDQualificationError(f"probe: action is not symmetric ({report})")
    if not minimum_rayleigh > 0.0:
        raise SPDQualificationError(f"probe: nonpositive Rayleigh quotient ({report})")
    return report
