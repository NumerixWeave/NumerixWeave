"""Step-length rules shared by the Newton solvers of this package.

:class:`~tisolvers.nonlinear.newton_krylov.NewtonKrylov` (on ``||F||``) and
:class:`~tisolvers.nonlinear.arc_length.ArcLengthSolver` (on the scaled bordered residual)
take their backtracking test and next step length from here, so the two line searches are
one implementation. Everything here is host arithmetic on scalars: the callers evaluate
their residuals at the trial states and pass the norms in.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def armijo_accepts(trial_norm: float, reference: float, alpha: float, c1: float) -> bool:
    """Sufficient decrease of a residual norm: ``trial < ref`` and ``trial <= (1 - c1 a) ref``.

    The strict decrease keeps a step below the resolution of the unknown (trial equal to the
    base, ``1 - c1 a`` rounding to 1) from being accepted with an unchanged norm. A
    non-finite trial is never accepted.
    """
    return trial_norm < reference and trial_norm <= (1.0 - c1 * alpha) * reference


def next_step_length(
    alpha: float, base_norm: float, trial_norm: float, rho: float, interp: str
) -> float:
    """The next trial length after a refused ``alpha``.

    ``interp == "quadratic"``: the minimiser of the quadratic through ``phi(0) = |r0|^2 / 2``,
    ``phi'(0) = -|r0|^2`` (a Newton direction) and ``phi(alpha) = |r(alpha)|^2 / 2``, kept in
    ``[0.1 alpha, 0.5 alpha]``; a degenerate model (``denom <= 0``, or a NaN trial) falls
    back to ``rho * alpha``, an infinite trial gives ``0.1 alpha``. ``"halving"``:
    ``rho * alpha``.
    """
    alpha_new = alpha * rho
    if interp == "quadratic":
        phi0 = 0.5 * base_norm * base_norm
        phi_prime0 = -base_norm * base_norm
        phi_alpha = 0.5 * trial_norm * trial_norm
        denom = phi_alpha - phi0 - alpha * phi_prime0
        # denom <= 0 means a degenerate (linear or concave) model: keep halving.
        if denom > 1e-30:
            alpha_q = -(phi_prime0) * alpha * alpha / (2.0 * denom)
            alpha_new = min(max(alpha_q, 0.1 * alpha), 0.5 * alpha)
    return alpha_new


def nonmonotone_reference(history: Sequence[float], current: float) -> float:
    """GLL reference: the largest of the last accepted norms and the current one."""
    ref = max(history) if history else current
    return max(ref, current)


class CycleDetector:
    """Flags a repeated pattern in a sequence of residual norms.

    A value that matches, to ``rtol``, the value ``lag`` entries back for some ``lag`` in
    ``2 .. window`` marks a cycle of that period (a lag of 1 is a stall, not a cycle). An
    iteration on a piecewise-smooth map can repeat a few states exactly: for example two
    neighbouring switches (a unilateral stop and a softening onset) that flip between
    iterates give a 3-cycle of residuals.
    """

    def __init__(self, window: int = 4, rtol: float = 1e-6):
        if window < 2:
            raise ValueError(f"cycle window must be >= 2; got {window}")
        if not rtol >= 0.0:
            raise ValueError(f"cycle rtol must be >= 0; got {rtol}")
        self.window = int(window)
        self.rtol = float(rtol)
        self._seen: list[float] = []

    def reset(self) -> None:
        self._seen.clear()

    def observe(self, value: float) -> int:
        """Record ``value``; return the period of the cycle it closes (0: none)."""
        period = 0
        if math.isfinite(value):
            n = len(self._seen)
            for lag in range(2, min(self.window, n) + 1):
                old = self._seen[n - lag]
                if abs(value - old) <= self.rtol * max(abs(value), abs(old)):
                    period = lag
                    break
        self._seen.append(value)
        if len(self._seen) > self.window:
            self._seen.pop(0)
        return period
