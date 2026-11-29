"""Nixon isotropic rate-hardening law ``NixonRateHardening`` (HAND-AUTHORED TRANSITIONAL CARRIER).

Material constants are baked per instance as compile-time literals; only ``peeq``,
``edot``, temperature and yield scale vary at runtime.
"""

from collections.abc import Mapping
from numbers import Real

import numpy as np
import taichi as ti

from ..registry import register_plasticity

_REQUIRED_PARAMETERS = ("sigma0", "eps0", "n", "m", "edot0")


def _finite_real_parameter(params: Mapping[str, object], name: str) -> float:
    """Return one finite real Nixon parameter, rejecting bools and strings."""

    try:
        value = params[name]
    except KeyError:
        raise KeyError(f"Nixon hardening parameter {name!r} is required.") from None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"Nixon hardening parameter {name!r} must be a real number.")
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Nixon hardening parameter {name!r} must be finite.")
    return result


@ti.data_oriented
class NixonRateHardening:
    r"""Nixon power-law hardening with rate sensitivity.

    ``sigma_y = sigma0 (eps0 + max(peeq, 1e-15))**n (max(edot, 1e-7) / edot0)**m``.
    ``get_dH`` is zero below the rate floor and the right derivative at it. Changing a
    constant needs a new instance (new device specialization). For ``m == 0`` the rate
    factor is identically one. See lessons L380 and L381.
    """

    name = "NixonRateHardening"
    peeq_floor = 1.0e-15
    peeq_rate_floor = 1.0e-7

    def __init__(self, params_dict: Mapping[str, object], ti_type=ti.f64):
        if not isinstance(params_dict, Mapping):
            raise TypeError("Nixon hardening parameters must be a mapping.")
        if ti_type not in (ti.f32, ti.f64):
            raise TypeError("Nixon hardening ti_type must be ti.f32 or ti.f64.")

        self.float_ti = ti_type
        self.sigma0 = _finite_real_parameter(params_dict, "sigma0")
        self.eps0 = _finite_real_parameter(params_dict, "eps0")
        self.n = _finite_real_parameter(params_dict, "n")
        self.m = _finite_real_parameter(params_dict, "m")
        self.edot0 = _finite_real_parameter(params_dict, "edot0")

        if self.sigma0 <= 0.0:
            raise ValueError("Nixon hardening sigma0 must be positive.")
        if self.eps0 < 0.0:
            raise ValueError("Nixon hardening eps0 must be nonnegative.")
        if self.n < 0.0:
            raise ValueError("Nixon hardening n must be nonnegative.")
        if self.m < 0.0:
            raise ValueError("Nixon hardening m must be nonnegative.")
        if self.edot0 <= 0.0:
            raise ValueError("Nixon hardening edot0 must be positive.")

        selected_dtype = np.float32 if ti_type == ti.f32 else np.float64
        material_values = (self.sigma0, self.eps0, self.n, self.m, self.edot0)
        baked = np.asarray(
            (
                *material_values,
                self.peeq_floor,
                self.peeq_rate_floor,
            ),
            dtype=selected_dtype,
        )
        if not np.isfinite(baked).all():
            raise ValueError(
                "Nixon hardening parameters must remain finite in the selected Taichi dtype."
            )
        # See lesson L118.
        smallest_normal = np.finfo(selected_dtype).tiny
        for name, source_value, selected_value in zip(
            _REQUIRED_PARAMETERS, material_values, baked[:5], strict=True
        ):
            if source_value != 0.0 and abs(selected_value) < smallest_normal:
                raise ValueError(
                    f"Nixon hardening nonzero parameter {name!r} must remain "
                    "normal in the selected Taichi dtype."
                )
        if baked[1] + baked[5] <= 0.0 or baked[4] <= 0.0:
            raise ValueError(
                "Nixon hardening bases must remain positive in the selected Taichi dtype."
            )
        # Derived ratios can underflow with finite cards; see lessons L115-L117.
        minimum_rate_factor = selected_dtype(1.0)
        if self.m != 0.0:
            selected_rate_floor = selected_dtype(self.peeq_rate_floor)
            selected_edot0 = selected_dtype(self.edot0)
            with np.errstate(under="ignore"):
                rate_floor_ratio = selected_dtype(selected_rate_floor / selected_edot0)
            if not np.isfinite(rate_floor_ratio) or rate_floor_ratio < smallest_normal:
                raise ValueError(
                    "Nixon hardening rate-floor ratio must remain finite and at least "
                    "the smallest normal value in the selected Taichi dtype."
                )
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                minimum_rate_factor = selected_dtype(np.power(rate_floor_ratio, baked[3]))
        # See lesson L121.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            minimum_resistance = selected_dtype(
                baked[0] * selected_dtype(np.power(baked[1] + baked[5], baked[2]))
            )
        for name, minimum_component in (
            ("R", minimum_resistance),
            ("H", minimum_rate_factor),
        ):
            if not np.isfinite(minimum_component) or minimum_component < smallest_normal:
                raise ValueError(
                    f"Nixon hardening minimum source component {name} must remain "
                    "finite and normal in the selected Taichi dtype."
                )

    def make_param_type(self, ti_type):
        """Return the empty scalar runtime-parameter placeholder (material is compile-baked)."""

        return ti_type

    @ti.func
    def _is_finite(self, value):
        return not ti.math.isnan(value) and not ti.math.isinf(value)

    @ti.func
    def _guard(self, value, valid):
        result = value
        if not valid or not self._is_finite(value):
            result = ti.cast(float("nan"), self.float_ti)
        return result

    @ti.func
    def get_R(self, peeq, yield_scale=1.0):
        """Return the strain-hardening factor, including ``yield_scale``."""

        peeq_safe = ti.max(peeq, ti.cast(self.peeq_floor, self.float_ti))
        base = ti.cast(self.eps0, self.float_ti) + peeq_safe
        zero = ti.cast(0.0, self.float_ti)
        valid = self._is_finite(peeq) and self._is_finite(yield_scale)
        valid = valid and yield_scale >= zero
        resistance = zero
        if valid and yield_scale > zero:
            resistance = (
                yield_scale
                * ti.cast(self.sigma0, self.float_ti)
                * ti.pow(base, ti.cast(self.n, self.float_ti))
            )
            # Positive-component underflow breaks the separable adapter; see lesson L121.
            valid = valid and resistance > zero
        return self._guard(resistance, valid)

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        """Return the source derivative of ``R`` with respect to ``peeq``."""

        peeq_safe = ti.max(peeq, ti.cast(self.peeq_floor, self.float_ti))
        base = ti.cast(self.eps0, self.float_ti) + peeq_safe
        # See lessons L119 and L120.
        resistance = self.get_R(peeq, yield_scale)
        exponent = ti.cast(self.n, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        valid = self._is_finite(peeq) and self._is_finite(yield_scale)
        valid = valid and yield_scale >= zero
        slope = zero
        if valid and yield_scale > zero and exponent > zero:
            logarithmic_slope = exponent / base
            slope = resistance * logarithmic_slope
            if slope == zero and self._is_finite(resistance):
                log_slope = (
                    ti.log(yield_scale)
                    + ti.log(ti.cast(self.sigma0, self.float_ti))
                    + ti.log(exponent)
                    + (exponent - ti.cast(1.0, self.float_ti)) * ti.log(base)
                )
                slope = ti.exp(log_slope)
            valid = valid and slope > zero
        return self._guard(slope, valid)

    @ti.func
    def get_H(self, edot):
        """Return the source rate factor at the floored plastic strain rate."""

        factor = ti.cast(1.0, self.float_ti)
        if ti.static(self.m != 0.0):
            rate_safe = ti.max(edot, ti.cast(self.peeq_rate_floor, self.float_ti))
            ratio = rate_safe / ti.cast(self.edot0, self.float_ti)
            factor = ti.pow(ratio, ti.cast(self.m, self.float_ti))
        valid = self._is_finite(edot)
        # See lesson L121.
        valid = valid and factor > ti.cast(0.0, self.float_ti)
        return self._guard(factor, valid)

    @ti.func
    def get_dH(self, edot):
        """Differentiate clamped ``H``; select the right derivative at the floor."""

        rate_safe = ti.max(edot, ti.cast(self.peeq_rate_floor, self.float_ti))
        # See lessons L119 and L120.
        factor = self.get_H(edot)
        exponent = ti.cast(self.m, self.float_ti)
        zero = ti.cast(0.0, self.float_ti)
        valid = self._is_finite(edot)
        slope = zero
        if ti.static(self.m != 0.0):
            if valid and edot >= ti.cast(self.peeq_rate_floor, self.float_ti):
                logarithmic_slope = exponent / rate_safe
                slope = factor * logarithmic_slope
                if slope == zero and self._is_finite(factor):
                    ratio = rate_safe / ti.cast(self.edot0, self.float_ti)
                    log_slope = exponent * ti.log(ratio) + ti.log(exponent) - ti.log(rate_safe)
                    slope = ti.exp(log_slope)
                valid = valid and slope > zero
        return self._guard(slope, valid)

    @ti.func
    def get_Q(self, temperature):
        """Return the isothermal factor; temperature must nevertheless be finite."""

        one = ti.cast(1.0, self.float_ti)
        return self._guard(one, self._is_finite(temperature))

    @ti.func
    def get_dQ(self, temperature):
        """Return the zero temperature derivative for this isothermal law."""

        zero = ti.cast(0.0, self.float_ti)
        return self._guard(zero, self._is_finite(temperature))

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale=1.0):
        """Return ``R, H, Q`` and the declared strain/rate/temperature derivatives."""

        resistance = self.get_R(peeq, yield_scale)
        rate = self.get_H(edot)
        thermal = self.get_Q(temperature)
        resistance_slope = self.get_dR(peeq, yield_scale)
        rate_slope = self.get_dH(edot)
        thermal_slope = self.get_dQ(temperature)
        valid = self._is_finite(resistance) and self._is_finite(rate)
        valid = valid and self._is_finite(thermal)
        valid = valid and self._is_finite(resistance_slope)
        valid = valid and self._is_finite(rate_slope)
        valid = valid and self._is_finite(thermal_slope)
        poison = ti.cast(0.0, self.float_ti)
        if not valid:
            poison = ti.cast(float("nan"), self.float_ti)
        return (
            resistance + poison,
            rate + poison,
            thermal + poison,
            resistance_slope + poison,
            rate_slope + poison,
            thermal_slope + poison,
        )

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        """Return zero-increment flow resistance and its ``peeq`` slope."""

        resistance = self.get_R(peeq, yield_scale)
        resistance_slope = self.get_dR(peeq, yield_scale)
        thermal = self.get_Q(temperature)
        floor_rate = self.get_H(ti.cast(0.0, self.float_ti))
        flow = resistance * floor_rate * thermal
        slope = resistance_slope * floor_rate * thermal
        valid = self._is_finite(flow) and self._is_finite(slope)
        poison = ti.cast(0.0, self.float_ti)
        if not valid:
            poison = ti.cast(float("nan"), self.float_ti)
        return flow + poison, slope + poison


register_plasticity(
    "NixonRateHardening",
    NixonRateHardening,
    required=_REQUIRED_PARAMETERS,
)


__all__ = ["NixonRateHardening"]
