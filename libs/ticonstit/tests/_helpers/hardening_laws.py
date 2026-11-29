"""Closed-form separable hardening laws written from their definitions, not from the library.

Each factory returns ``components(alpha, rate, T) -> (R, H, Q, R_alpha, H_rate, Q_T)`` for
``S = R(alpha) H(rate) Q(T)``. The rate factor is the law's own, unfloored: the porous
oracle applies the rate floor (``H`` evaluated at ``max(rate, floor)``, zero slope below
it). ``yield_scale`` is not included; callers multiply ``R`` and ``R_alpha`` by it.

Definitions (``T`` in kelvin):

* Voce: ``R = sigma0 + Q_inf (1 - exp(-b alpha))``, ``H = (rate/edot0)^m``,
  ``Q = exp(-alpha_T (T - T_ref))``.
* PowerLawModel: ``R = sigma0 (1 + alpha/eps0)^n``, ``H = (rate/edot0)^m``,
  ``Q = 1 - (T/T_melt)^k`` with ``T/T_melt`` clipped to ``[0, 1]`` (``Q = 1`` for ``k = 0``).
* PowerLawSimp: ``R = sigma0 + K ((alpha + p0)^n - p0^n)``, ``H = Q = 1``.
* Johnson-Cook: ``R = A + B alpha^n``, ``H = 1 + C ln(rate/edot0)``,
  ``Q = 1 - theta^m`` with ``theta = (T - T_ref)/(T_melt - T_ref)`` clipped to ``[0, 1]``.
  ``alpha`` is floored at ``1e-12`` in ``R`` (as the Johnson-Cook carrier documents), so
  ``R_alpha = B n alpha^(n-1)`` stays finite at ``alpha = 0`` for ``n < 1``.
"""

from __future__ import annotations

import math

# Smallest alpha the Johnson-Cook power is evaluated at (keeps n alpha^(n-1) finite).
JC_ALPHA_FLOOR = 1.0e-12


def _power_rate(rate, edot0, m):
    if m == 0.0:
        return 1.0, 0.0
    h = (rate / edot0) ** m
    return h, m * h / rate


def voce(sigma0, Q_inf, b, edot0, m, alpha, T_ref):
    alpha_t = alpha

    def components(a, rate, temperature):
        decay = math.exp(-b * a)
        h, h_r = _power_rate(rate, edot0, m)
        q = math.exp(-alpha_t * (temperature - T_ref))
        return sigma0 + Q_inf * (1.0 - decay), h, q, Q_inf * b * decay, h_r, -alpha_t * q

    return components


def power_law_model(sigma0, eps0, n, edot0, m, k, T_melt):
    def components(a, rate, temperature):
        base = 1.0 + a / eps0
        h, h_r = _power_rate(rate, edot0, m)
        if k == 0.0:
            q, q_t = 1.0, 0.0
        else:
            ratio = temperature / T_melt
            clipped = min(max(ratio, 0.0), 1.0)
            q = 1.0 - clipped**k
            q_t = -k * ratio ** (k - 1.0) / T_melt if 0.0 < ratio < 1.0 else 0.0
        return sigma0 * base**n, h, q, sigma0 * n * base ** (n - 1.0) / eps0, h_r, q_t

    return components


def power_law_simp(sigma0, K, n, p0=1.0e-4):
    def components(a, _rate, _temperature):
        r = sigma0 + K * ((a + p0) ** n - p0**n)
        return r, 1.0, 1.0, K * n * (a + p0) ** (n - 1.0), 0.0, 0.0

    return components


def johnson_cook(A, B, n, C, edot0, m, T_ref, T_melt):
    def components(a, rate, temperature):
        a_safe = max(a, JC_ALPHA_FLOOR)
        h = 1.0 + C * math.log(rate / edot0)
        theta = (temperature - T_ref) / (T_melt - T_ref)
        clipped = min(max(theta, 0.0), 1.0)
        q = 1.0 - clipped**m
        q_t = -m * theta ** (m - 1.0) / (T_melt - T_ref) if 0.0 < theta < 1.0 else 0.0
        return A + B * a_safe**n, h, q, B * n * a_safe ** (n - 1.0), C / rate, q_t

    return components


FACTORIES = {
    "VoceHardening": voce,
    "PowerLawModel": power_law_model,
    "PowerLawSimp": power_law_simp,
    "JohnsonCook": johnson_cook,
}


def from_card(law, params):
    """Closed-form components of the law named as in a material card's ``type``."""
    return FACTORIES[law](**dict(params))


def default_rate_floor(law, params, configured=None):
    """Rate floor the porous behaviour uses: the reference rate for Johnson-Cook, else the
    configured ``rate_floor`` or ``1e-12 edot0`` (0 for the rate-independent PowerLawSimp)."""
    if law == "JohnsonCook":
        return float(params["edot0"])
    if configured is not None:
        return float(configured)
    if law == "PowerLawSimp":
        return 0.0
    return 1.0e-12 * float(params["edot0"])
