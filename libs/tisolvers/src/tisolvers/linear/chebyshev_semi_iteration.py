"""Fixed-degree Chebyshev semi-iteration :class:`PreconditionedChebyshevSemiIteration`.

``z = p_k(M^-1 A) M^-1 r`` with ``1 - lambda p_k(lambda)`` the Chebyshev polynomial
of ``[alpha, beta]``: linear (unlike an inner Krylov solve), so it fits a plain
left-preconditioned GMRES. ``beta = inflate * lambda_max`` from a power estimate,
``alpha = lower_fraction * beta``; an under-estimated ``beta`` flips sign on missed modes.
"""

# No ``from __future__ import annotations``: the kernels take ``ti.template()`` arguments.

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import taichi as ti

from ..utils.backend import coefficient_kernel
from ..utils.spd_contract import chebyshev_coefficients
from .base import PreconditionerBase


@ti.kernel
def _copy(dst: ti.template(), src: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = src[I]


@ti.kernel
def _zero(dst: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = ti.zero(dst[I])


@coefficient_kernel
def _scale(dst: ti.template(), a: float):
    for I in ti.grouped(dst):
        dst[I] = a * dst[I]


@coefficient_kernel
def _axpy(dst: ti.template(), a: float, x: ti.template()):
    for I in ti.grouped(dst):
        dst[I] = dst[I] + a * x[I]


@ti.kernel
def _sumsq_scalar(x: ti.template(), out: ti.template()):
    out[None] = 0.0
    for I in ti.grouped(x):
        out[None] += x[I] * x[I]


@ti.kernel
def _sumsq_matrix(x: ti.template(), out: ti.template()):
    out[None] = 0.0
    for I in ti.grouped(x):
        v = x[I]
        out[None] += (v * v).sum()


def _norm2(x, scratch) -> float:
    """Euclidean norm of a scalar, vector or matrix field (estimate only).

    The 0-D accumulator is the caller's: a module cache keyed on ``id(prog)`` can
    return a field of a destroyed program.
    """
    kernel = _sumsq_matrix if isinstance(x, ti.MatrixField) else _sumsq_scalar
    kernel(x, scratch)
    return math.sqrt(float(scratch[None]))


class PreconditionedChebyshevSemiIteration(PreconditionerBase):
    """``z ~= A^-1 r`` as a fixed-degree polynomial in ``M^-1 A`` applied to ``M^-1 r``.

    ``inner_apply`` is the single-application ``M^-1`` (None = identity). Call
    :meth:`estimate` once per base linearization before :meth:`apply` (which raises
    otherwise); coefficients must stay fixed inside a Krylov solve.
    """

    def __init__(
        self,
        apply_A: Callable[[Any, Any], None],
        *,
        make_field: Callable[[], Any],
        inner_apply: Callable[[Any, Any], None] | None = None,
        degree: int = 8,
        lower_fraction: float = 0.05,
        inflate: float = 1.1,
        estimate_steps: int = 24,
        seed: int = 20260922,
    ):
        if not callable(apply_A):
            raise ValueError("the Chebyshev semi-iteration needs an apply_A callable")
        if int(degree) < 1:
            raise ValueError(f"chebyshev degree must be >= 1; got {degree!r}")
        if not (0.0 < float(lower_fraction) < 1.0):
            raise ValueError(
                "chebyshev lower_fraction must satisfy 0 < f < 1 (alpha = f * beta); "
                f"got {lower_fraction!r}"
            )
        if not float(inflate) >= 1.0:
            raise ValueError(f"chebyshev inflate must be >= 1; got {inflate!r}")
        if int(estimate_steps) < 1:
            raise ValueError(f"chebyshev estimate_steps must be >= 1; got {estimate_steps!r}")
        self.apply_A = apply_A
        self.inner_apply = inner_apply
        self.degree = int(degree)
        self.lower_fraction = float(lower_fraction)
        self.inflate = float(inflate)
        self.estimate_steps = int(estimate_steps)
        self.seed = int(seed)
        self._r = make_field()
        self._z = make_field()
        self._p = make_field()
        self._w = make_field()
        self._sumsq = ti.field(ti.f64, shape=())
        self.alpha: float | None = None
        self.beta: float | None = None
        self.lambda_max: float | None = None
        self._coefficients: tuple = ()
        self.last_report: dict[str, Any] | None = None
        # The estimate's operator applications are counted in the totals and also separately.
        self.apply_calls = 0
        self.A_applications = 0
        self.inner_applications = 0
        self.estimate_A_applications = 0

    def _inner(self, z, r) -> None:
        if self.inner_apply is None:
            _copy(z, r)
        else:
            self.inner_apply(z, r)
        self.inner_applications += 1

    def _seed_vector(self, f) -> None:
        """Dense pseudo-random host seed (deterministic in ``seed``).

        A smooth seed has little Nyquist-corner content, the mode power iteration most often misses.
        """
        arr = f.to_numpy()
        arr[...] = np.random.default_rng(self.seed).standard_normal(arr.shape)
        f.from_numpy(arr)

    def estimate(self) -> dict[str, Any]:
        """Re-estimate ``lambda_max(M^-1 A)``, rebuild the coefficients and return the report.

        The report includes the history and last relative change, the evidence the
        window is converged.
        """
        v, w, z = self._p, self._w, self._z
        self._seed_vector(v)
        n = _norm2(v, self._sumsq)
        if not (n > 0.0 and math.isfinite(n)):
            raise ValueError("the Chebyshev spectral seed is zero or non-finite")
        _scale(v, 1.0 / n)
        history: list[float] = []
        lam = 0.0
        for _ in range(self.estimate_steps):
            self.apply_A(w, v)
            self.A_applications += 1
            self.estimate_A_applications += 1
            self._inner(z, w)
            lam = _norm2(z, self._sumsq)
            history.append(lam)
            if not (lam > 0.0 and math.isfinite(lam)):
                break
            _copy(v, z)
            _scale(v, 1.0 / lam)
        if not (lam > 0.0 and math.isfinite(lam)):
            raise ValueError(
                "the power iteration on M^-1 A returned a non-positive or non-finite "
                f"lambda_max ({lam!r}); the Chebyshev window cannot be built"
            )
        rel_change = (
            abs(history[-1] - history[-2]) / history[-1]
            if len(history) >= 2 and history[-1] > 0.0
            else None
        )
        self.lambda_max = float(lam)
        self.beta = self.inflate * float(lam)
        self.alpha = self.lower_fraction * self.beta
        self._coefficients = chebyshev_coefficients(self.alpha, self.beta, self.degree)
        self.last_report = {
            "lambda_max": self.lambda_max,
            "alpha": self.alpha,
            "beta": self.beta,
            "inflate": self.inflate,
            "lower_fraction": self.lower_fraction,
            "degree": self.degree,
            "estimate_steps": self.estimate_steps,
            "estimate_steps_taken": len(history),
            "estimate_relative_change": rel_change,
            "estimate_history": history,
            "band_condition": (self.beta / self.alpha) if self.alpha > 0.0 else None,
        }
        return dict(self.last_report)

    def apply(self, z, r) -> None:
        if not self._coefficients:
            raise ValueError(
                "the Chebyshev semi-iteration has no interval: call estimate() at the "
                "base linearization before using it as a preconditioner"
            )
        _copy(self._r, r)
        _zero(z)
        last = len(self._coefficients) - 1
        for i, (a, b) in enumerate(self._coefficients):
            self._inner(self._z, self._r)
            if i == 0:
                _copy(self._p, self._z)
            else:
                _scale(self._p, b)
                _axpy(self._p, 1.0, self._z)
            _axpy(z, a, self._p)
            if i != last:
                # The last degree needs no residual update.
                self.apply_A(self._w, self._p)
                self.A_applications += 1
                _axpy(self._r, -a, self._w)
        self.apply_calls += 1

    def work(self) -> dict[str, int]:
        return {
            "applications": int(self.apply_calls),
            "A_applications": int(self.A_applications),
            "inner_applications": int(self.inner_applications),
            "estimate_A_applications": int(self.estimate_A_applications),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "degree": self.degree,
            "lower_fraction": self.lower_fraction,
            "inflate": self.inflate,
            "estimate_steps": self.estimate_steps,
            "lambda_max": self.lambda_max,
            "alpha": self.alpha,
            "beta": self.beta,
        }
