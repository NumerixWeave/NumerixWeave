"""Thermal expansion eigenstrain: isotropic (scalar alpha) and orthotropic (principal alphas).

Driver: temperature ``T`` [K]. Coefficients ``alpha_i`` [1/K], constant, principal values in
the material frame. Principal log strain ``e_i(T) = alpha_i (T - T_sf)`` with ``T_sf`` the
stress-free temperature, so ``F* = exp(alpha_i (T - T_sf))`` along each material axis and
``det F* = exp(tr(alpha) (T - T_sf))``.

Stress-free temperature. ``T_sf`` is its own parameter, not the ``T_ref`` of the Johnson-Cook
or Voce hardening laws: that one is the reference of thermal softening (homologous
temperature), a different physical quantity, and nothing makes the two equal. ``T_sf`` comes
from the material card key ``stress_free_temperature`` or is passed in by the caller (for
example the initial temperature of the simulation); there is no default, because a silent
default would add a uniform thermal strain to every total-form route.

Temperature-dependent alpha (not implemented; the interface does not change). Override the
three ``_axis_*`` methods:

* secant form ``e_i(T) = alpha_s,i(T) (T - T_sf)`` with ``alpha_s`` referred to ``T_sf``: the
  total is a function of ``T`` alone; compute increments as ``e_i(T1) - e_i(T0)``.
* tangent form ``de_i = alpha_t,i(T) dT``: ``e_i(T)`` is the integral of ``alpha_t`` from
  ``T_sf``; increments must be differences of that integral (its antiderivative), never
  ``alpha_t(T_mid) (T1 - T0)``, or a temperature cycle leaves a residual strain.

Either way the increment is a difference of a state function, which keeps rate-form and
total-form routes path-consistent.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np
import taichi as ti

from .base import PrincipalEigenstrain

#: Material-card key (thermal block) holding the stress-free temperature [K].
STRESS_FREE_TEMPERATURE_KEY = "stress_free_temperature"
#: Material-card key holding the isotropic coefficient [1/K]; read by ``ThermalIsotropic`` too.
ISOTROPIC_ALPHA_KEY = "thermal_expansion"
#: Material-card key holding the three principal coefficients [1/K] in the material frame.
PRINCIPAL_ALPHA_KEY = "thermal_expansion_principal"


def _finite(value, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return out


@ti.data_oriented
class ThermalExpansion(PrincipalEigenstrain):
    """Thermal expansion with constant principal coefficients.

    Args:
        alpha: scalar ``alpha`` [1/K] (isotropic) or three principal values
            ``(alpha_1, alpha_2, alpha_3)`` [1/K] along the material axes (orthotropic).
            Three equal values are treated as isotropic.
        stress_free_temperature: ``T_sf`` [K], where the eigenstrain vanishes.
        ti_type: float type of the device results.
    """

    driver = "temperature"

    def __init__(self, alpha, stress_free_temperature, ti_type=ti.f64):
        if np.ndim(alpha) == 0:
            a = _finite(alpha, "alpha")
            coeffs = (a, a, a)
        else:
            values = list(alpha)
            if len(values) != 3:
                raise ValueError("alpha must be a scalar or three principal values.")
            coeffs = tuple(_finite(v, f"alpha[{i}]") for i, v in enumerate(values))
        T_sf = _finite(stress_free_temperature, "stress_free_temperature")
        self.alpha = coeffs
        self._init_principal(
            isotropic=coeffs[0] == coeffs[1] == coeffs[2], reference=T_sf, ti_type=ti_type
        )

    @classmethod
    def isotropic(cls, alpha: float, stress_free_temperature: float, ti_type=ti.f64):
        """Isotropic expansion ``eps* = alpha (T - T_sf) I``."""
        return cls(_finite(alpha, "alpha"), stress_free_temperature, ti_type)

    @classmethod
    def orthotropic(cls, alphas: Sequence[float], stress_free_temperature: float, ti_type=ti.f64):
        """Orthotropic expansion with principal ``alphas`` along the material axes."""
        if np.ndim(alphas) != 1 or len(alphas) != 3:
            raise ValueError("orthotropic alphas must be three principal values.")
        return cls(tuple(alphas), stress_free_temperature, ti_type)

    @classmethod
    def from_material_card(
        cls,
        thermal_params: Mapping,
        stress_free_temperature: float | None = None,
        ti_type=ti.f64,
    ):
        """Build from a material card's thermal block.

        Reads ``thermal_expansion`` (scalar) or ``thermal_expansion_principal`` (three values,
        material frame), not both. ``T_sf`` comes from the card key ``stress_free_temperature``
        or the argument, not both; neither is an error.
        """
        has_iso = ISOTROPIC_ALPHA_KEY in thermal_params
        has_principal = PRINCIPAL_ALPHA_KEY in thermal_params
        if has_iso and has_principal:
            raise ValueError(
                f"material card gives both {ISOTROPIC_ALPHA_KEY!r} and {PRINCIPAL_ALPHA_KEY!r}."
            )
        if not (has_iso or has_principal):
            raise ValueError(
                f"material card gives neither {ISOTROPIC_ALPHA_KEY!r} nor {PRINCIPAL_ALPHA_KEY!r}."
            )
        on_card = thermal_params.get(STRESS_FREE_TEMPERATURE_KEY)
        if on_card is not None and stress_free_temperature is not None:
            raise ValueError(
                f"stress-free temperature given both on the card ({STRESS_FREE_TEMPERATURE_KEY!r})"
                " and by the caller."
            )
        T_sf = on_card if on_card is not None else stress_free_temperature
        if T_sf is None:
            raise ValueError(
                "thermal expansion needs a stress-free temperature: set "
                f"{STRESS_FREE_TEMPERATURE_KEY!r} on the card or pass it in."
            )
        if has_principal:
            return cls.orthotropic(thermal_params[PRINCIPAL_ALPHA_KEY], T_sf, ti_type)
        return cls.isotropic(thermal_params[ISOTROPIC_ALPHA_KEY], T_sf, ti_type)

    # Per-axis law -----------------------------------------------------------

    @ti.func
    def _alpha_vec(self):
        return ti.Vector(
            [
                ti.cast(self.alpha[0], self.float_ti),
                ti.cast(self.alpha[1], self.float_ti),
                ti.cast(self.alpha[2], self.float_ti),
            ]
        )

    @ti.func
    def _axis_strain(self, x):
        return self._alpha_vec() * (x - ti.cast(self.reference, self.float_ti))

    @ti.func
    def _axis_increment(self, x0, x1):
        # alpha (x1 - x0): equal to the difference of totals for constant alpha.
        return self._alpha_vec() * (x1 - x0)

    @ti.func
    def _axis_derivative(self, x):
        return self._alpha_vec()

    def _axis_strain_np(self, x) -> np.ndarray:
        return np.asarray(self.alpha) * (float(x) - self.reference)

    def _axis_increment_np(self, x0, x1) -> np.ndarray:
        return np.asarray(self.alpha) * (float(x1) - float(x0))

    def _axis_derivative_np(self, x) -> np.ndarray:
        return np.asarray(self.alpha, dtype=float).copy()

    def __repr__(self) -> str:
        kind = "isotropic" if self.is_isotropic else "orthotropic"
        return f"ThermalExpansion({kind}, alpha={self.alpha}, T_sf={self.reference})"


__all__ = [
    "ISOTROPIC_ALPHA_KEY",
    "PRINCIPAL_ALPHA_KEY",
    "STRESS_FREE_TEMPERATURE_KEY",
    "ThermalExpansion",
]
