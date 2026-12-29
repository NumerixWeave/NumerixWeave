"""Isotropic yield radii ``R(p)`` for the J2 return map of
:mod:`ticonstit.user_law.j2_kinematic`.

A radius is a ``ti.data_oriented`` object with::

    @ti.func
    def radius(self, p, row) -> (R, dR)

``p`` is the equivalent plastic strain (f64) and ``row`` the vector of the radius's own
parameters in order. ``R`` and ``dR = dR/dp`` are f64 in Pa. Parameter values are read
from ``row`` only, never stored on the object, so new values need no new kernel.

Optional attributes, read when the law is constructed:

- ``n_params``: length of ``row`` (or pass ``n_radius`` to ``J2KinematicLaw``).
- ``p_max``: largest ``p`` the radius is defined for; absent or ``None`` means no limit.
- ``row_ok(row)``: a ``ti.func`` that is true when the parameter values are admissible. A
  false result is a domain error. Absent or ``None``, the host checks the parameters.

For ``0 <= p <= p_max`` a radius must be continuous with ``R > 0``, ``dR >= 0`` and both
finite. The map tests the last three at every point it evaluates, and that ``R`` does not
fall from one evaluated point to another; it cannot see a violation between them.
:class:`VoceRadius` is not tested, since its ``row_ok`` implies the conditions. The tests
apply to it when it has a ``p_max``, and to subclasses and instances with their own
``radius`` or ``row_ok``.

Import this module after ``ti.init()``.
"""

import taichi as ti

__all__ = ["VoceRadius", "one_minus_exp_neg"]

# Below this z, 1 - exp(-z) loses more than ~3 ulps to cancellation; the series is used.
_SERIES_LIMIT = 0.5
_SERIES_TERMS = 20  # truncation 0.5**21 / 21! ~ 1e-26


@ti.func
def one_minus_exp_neg(z):
    """``1 - exp(-z)`` for ``z >= 0`` without cancellation at small ``z``."""
    out = ti.f64(1.0) - ti.exp(-z)
    if z < ti.f64(_SERIES_LIMIT):
        acc = ti.f64(1.0)
        for j in ti.static(range(_SERIES_TERMS, 1, -1)):
            acc = ti.f64(1.0) - z / ti.f64(float(j)) * acc
        out = z * acc
    return out


@ti.func
def _voce_slope(Q, b, p):
    """``R'(p) = Q b exp(-b p)``; zero where the exponential underflows (``Q b`` alone may
    overflow, inf * 0)."""
    exp_bp = ti.exp(-b * p)
    return ti.select(exp_bp == ti.f64(0.0), ti.f64(0.0), Q * (b * exp_bp))


@ti.data_oriented
class VoceRadius:
    """``R = sigma0 + Q (1 - exp(-b p))``, ``row = (sigma0, Q, b)``."""

    n_params = 3
    p_max = None

    @ti.func
    def row_ok(self, row):
        return row[0] > ti.f64(0.0) and row[1] >= ti.f64(0.0) and row[2] >= ti.f64(0.0)

    @ti.func
    def radius(self, p, row):
        R = row[0] + row[1] * one_minus_exp_neg(row[2] * p)
        dR = _voce_slope(row[1], row[2], p)
        return R, dR
