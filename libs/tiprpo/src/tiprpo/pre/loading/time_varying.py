"""Scalar load value ``v(t)`` for the ramp, cosine-ramp, cyclic and tabular load types.

Pure Python, no Taichi: the apps evaluate it on the host once per step and hand the result to
their kernels. The semantics are one contract for every app:

* ``ramp``: linear from ``start`` to ``end`` over ``[t_start, t_end]``, ``start`` before and
  ``end`` after. A zero-length ramp (``t_end <= t_start``) is a step at ``t_start``.
* ``cosine_ramp``: the same end points with half-cosine easing
  ``start + (end - start) * (1 - cos(pi * s)) / 2``, ``s`` the ramp fraction.
* ``cyclic``: ``amplitude * sin(2 pi frequency t)``; ``start`` and ``end`` are not used.
* ``tabular``: piecewise linear through ``table = [[t0, v0], [t1, v1], ...]``, the first value
  before ``t0`` and the last after the final time; an empty table is ``0``. At a knot shared by
  two intervals the earlier interval is used.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

TIME_VARYING_KINDS = ("ramp", "cosine_ramp", "cyclic", "tabular")


def _ramp_fraction(t: float, t_start: float, t_end: float) -> float | None:
    """Fraction in ``(0, 1)`` inside the ramp; ``None`` outside (the caller holds an end value)."""
    if t_end - t_start <= 0 or t <= t_start or t >= t_end:
        return None
    return (t - t_start) / (t_end - t_start)


def evaluate_time_varying(
    kind: str,
    t: float,
    *,
    start: float = 0.0,
    end: float = 0.0,
    t_start: float = 0.0,
    t_end: float = 0.0,
    frequency: float = 0.0,
    amplitude: float = 0.0,
    table: Sequence[Sequence[float]] | None = None,
) -> float:
    """Value of the load type ``kind`` at time ``t``.

    Raises:
        ValueError: ``kind`` is not one of :data:`TIME_VARYING_KINDS`.
    """
    if kind in ("ramp", "cosine_ramp"):
        frac = _ramp_fraction(t, t_start, t_end)
        if frac is None:
            if t_end - t_start <= 0:
                return end if t >= t_start else start
            return start if t <= t_start else end
        if kind == "cosine_ramp":
            frac = 0.5 * (1.0 - math.cos(math.pi * frac))
        return start + frac * (end - start)
    if kind == "cyclic":
        return amplitude * math.sin(2.0 * math.pi * frequency * t)
    if kind == "tabular":
        rows = table or []
        if not rows:
            return 0.0
        if t <= rows[0][0]:
            return rows[0][1]
        if t >= rows[-1][0]:
            return rows[-1][1]
        for i in range(len(rows) - 1):
            t0, v0 = rows[i]
            t1, v1 = rows[i + 1]
            if t0 <= t <= t1:
                frac = (t - t0) / (t1 - t0) if (t1 - t0) > 0 else 0.0
                return v0 + frac * (v1 - v0)
        return rows[-1][1]
    raise ValueError(
        f"unknown time-varying load type {kind!r}; expected one of {TIME_VARYING_KINDS}"
    )
