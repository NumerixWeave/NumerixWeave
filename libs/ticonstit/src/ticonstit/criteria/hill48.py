"""Analytical Hill 1948 criterion :class:`Hill48Criterion` in raw tensorial Voigt coordinates.

Material-frame coefficients ``(F, G, H, L, M, N)``; stress ``[xx, yy, zz, xy, xz, yz]``
with tensorial shear, so the shear terms of ``q**2`` are ``2N·xy² + 2M·xz² + 2L·yz²``.
The device methods read the coefficients from ``params``, a six-vector in that order
(the ``hill48`` row of ``CRITERION_PARAM_SCHEMAS``), so a new row reuses the compiled
kernel; the constructor coefficients are the host row (``param_row``).
"""

from collections.abc import Mapping
from math import isfinite
from numbers import Real

import taichi as ti

from ..utils.exact_zero import exact_zero_like
from .base import CRITERION_DEVICE_CONTRACT, validate_parameter_mapping

_HILL_Q2_FLOOR = 1.5e-20


def _validate_coefficients(coeffs) -> tuple[float, ...]:
    """Return six finite, strictly positive Hill coefficients as host floats."""

    if isinstance(coeffs, (str, bytes)):
        raise TypeError("Hill48 coeffs must be an iterable of six real numbers.")
    try:
        values = tuple(coeffs)
    except TypeError as exc:
        raise TypeError("Hill48 coeffs must be an iterable of six real numbers.") from exc
    if len(values) != 6:
        raise ValueError(f"Hill48 coeffs must contain exactly six values, got {len(values)}.")

    validated = []
    for name, value in zip(("F", "G", "H", "L", "M", "N"), values, strict=True):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"Hill48 coefficient {name} must be a real number.")
        converted = float(value)
        if not isfinite(converted):
            raise ValueError(f"Hill48 coefficient {name} must be finite.")
        # see lesson L089 (zero coefficients give a degenerate criterion)
        if converted <= 0.0:
            raise ValueError(f"Hill48 coefficient {name} must be strictly positive.")
        validated.append(converted)
    return tuple(validated)


class Hill48Criterion:
    """Pressure-insensitive, associative Hill 1948 quadratic criterion."""

    name = "hill48"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def __init__(self, coeffs, ti_type=ti.f64):
        if ti_type not in (ti.f32, ti.f64):
            raise TypeError("Hill48 ti_type must be ti.f32 or ti.f64.")
        self.coeffs = _validate_coefficients(coeffs)
        self.float_ti = ti_type

    @property
    def param_row(self) -> tuple[float, ...]:
        """Host parameter row ``(F, G, H, L, M, N)``."""

        return self.coeffs

    def validate_params(self, params: dict) -> None:
        """Require no named per-point parameters; the row travels as ``params``."""

        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        """Six-vector ``(F, G, H, L, M, N)`` read by the device methods."""

        return ti.types.vector(6, ti_type)

    def encode_palette_row(self, row):
        """Validated parameter row from a mapping of ``F..N`` or a six-value sequence."""

        if isinstance(row, Mapping):
            row = tuple(row[name] for name in ("F", "G", "H", "L", "M", "N"))
        return list(_validate_coefficients(row))

    @ti.func
    def _metric_action(self, sigma, params):
        F = ti.cast(params[0], self.float_ti)
        G = ti.cast(params[1], self.float_ti)
        H = ti.cast(params[2], self.float_ti)
        L = ti.cast(params[3], self.float_ti)
        M = ti.cast(params[4], self.float_ti)
        N = ti.cast(params[5], self.float_ti)
        metric_sigma = exact_zero_like(sigma)
        # see lesson L090 (pairwise differences cancel hydrostatic stress)
        metric_sigma[0] = G * (sigma[0] - sigma[2]) + H * (sigma[0] - sigma[1])
        metric_sigma[1] = F * (sigma[1] - sigma[2]) + H * (sigma[1] - sigma[0])
        metric_sigma[2] = G * (sigma[2] - sigma[0]) + F * (sigma[2] - sigma[1])
        metric_sigma[3] = N * sigma[3]
        metric_sigma[4] = M * sigma[4]
        metric_sigma[5] = L * sigma[5]
        return metric_sigma

    @ti.func
    def _state(self, sigma, params):
        """Return ``(q_physical, metric_sigma, q_safe, active)``.

        ``q_physical`` is exact (0 at a hydrostatic state); the floored ``q_safe``
        is used only in derivative denominators; ``active`` is ``q**2 > 0``.
        """

        metric_sigma = self._metric_action(sigma, params)
        q_squared = sigma.dot(metric_sigma)
        for i in ti.static(range(3, 6)):
            q_squared += sigma[i] * metric_sigma[i]
        floor = ti.cast(_HILL_Q2_FLOOR, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        active = q_squared > zero
        q_physical = ti.sqrt(ti.max(q_squared, zero))
        q_safe = ti.sqrt(ti.max(q_squared, floor))
        return q_physical, metric_sigma, q_safe, active

    @ti.func
    def value(self, sigma, peeq, params):
        """Return exact Hill equivalent stress (0 at a hydrostatic apex)."""

        q_physical, _metric_sigma, _q_safe, _active = self._state(sigma, params)
        return q_physical

    @ti.func
    def value_grad(self, sigma, peeq, params):
        """Return exact equivalent stress, tensor normal, and ``q_p = 0``."""

        q_physical, metric_sigma, q_safe, active = self._state(sigma, params)
        normal = exact_zero_like(sigma)
        if active:
            normal = metric_sigma / q_safe
        q_p = exact_zero_like(q_physical)
        return q_physical, normal, q_p

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        """Return exact ``q``, analytical tensor normal, and raw Hessian."""

        q_physical, metric_sigma, q_safe, active = self._state(sigma, params)
        normal = exact_zero_like(sigma)
        hessian = sigma.outer_product(sigma)
        hessian *= ti.cast(0.0, self.float_ti)
        if active:
            normal = metric_sigma / q_safe
            q_cubed = q_safe * q_safe * q_safe
            F = ti.cast(params[0], self.float_ti)
            G = ti.cast(params[1], self.float_ti)
            H = ti.cast(params[2], self.float_ti)
            L = ti.cast(params[3], self.float_ti)
            M = ti.cast(params[4], self.float_ti)
            N = ti.cast(params[5], self.float_ti)
            # see lesson L088 (metric entries inline: ti.static needs local indices)
            for i in ti.static(range(6)):
                for j in ti.static(range(6)):
                    metric_entry = ti.cast(0.0, self.float_ti)
                    if ti.static(i == 0 and j == 0):
                        metric_entry = G + H
                    elif ti.static((i == 0 and j == 1) or (i == 1 and j == 0)):
                        metric_entry = -H
                    elif ti.static((i == 0 and j == 2) or (i == 2 and j == 0)):
                        metric_entry = -G
                    elif ti.static(i == 1 and j == 1):
                        metric_entry = F + H
                    elif ti.static((i == 1 and j == 2) or (i == 2 and j == 1)):
                        metric_entry = -F
                    elif ti.static(i == 2 and j == 2):
                        metric_entry = F + G
                    elif ti.static(i == 3 and j == 3):
                        metric_entry = N
                    elif ti.static(i == 4 and j == 4):
                        metric_entry = M
                    elif ti.static(i == 5 and j == 5):
                        metric_entry = L
                    raw_gradient_j = metric_sigma[j]
                    if ti.static(j >= 3):
                        raw_gradient_j *= 2.0
                    hessian[i, j] = (
                        metric_entry / q_safe - metric_sigma[i] * raw_gradient_j / q_cubed
                    )

        q_p = exact_zero_like(q_physical)
        n_p = exact_zero_like(sigma)
        return q_physical, normal, hessian, q_p, n_p


__all__ = ["Hill48Criterion"]
