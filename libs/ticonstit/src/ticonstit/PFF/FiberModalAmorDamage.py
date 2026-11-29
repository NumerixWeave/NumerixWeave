"""Small-strain fiber rupture on the modal-Amor split (``FiberModalAmorDamage``, EXPERIMENTAL).

``C_M = sum_a w_a w_a^T``: row 0 is the fiber-axis mode ``w_0 = q/sqrt(E_a)`` with
``s = q . eps_M`` the intact fiber stress; rows 1..5 split the complement. Bulk ``g(d)``
degrades only open complement rows, ``g_F(phi) = kappa_F + (1-kappa_F)(1-phi)^2`` only row 0
when ``s > 0``. Drives ``H_d = sum_{b>=1, open} c_b^2/2``, ``H_F = <s>+^2/(2 E_a)``.
"""

# No ``from __future__ import annotations``: @ti.func methods below.

import math
from collections.abc import Callable

import numpy as np
import taichi as ti

from ..utils.elastic_tensor import AxialModalAmorBasis
from .ModalAmorDamage import (
    ModalAmorModes,
    mandel_from_tensor_host,
    modal_amor_closed_flags_host,
    tensor_from_mandel_host,
)


def _check_kappa(kappa_fiber) -> float:
    value = float(kappa_fiber)
    if not math.isfinite(value) or not (0.0 < value < 1.0):
        raise ValueError(f"FiberModalAmorDamage: kappa_fiber must lie in (0, 1), got {value!r}")
    return value


@ti.data_oriented
class FiberModalAmorDamage:
    """Bulk ``d`` on the complement modes, fiber ``phi`` on the axial mode.

    ``basis_or_modes`` is an ``AxialModalAmorBasis`` or a ``ModalAmorModes`` built from one
    (shared with the drive adapter so both read one factorization); ``degradation`` /
    ``degradation_slope`` are the bulk ``@ti.func`` ``g(d)`` / ``g'(d)``.
    """

    def __init__(
        self,
        basis_or_modes,
        degradation: Callable,
        *,
        degradation_slope: Callable,
        kappa_fiber: float,
        ti_type=ti.f64,
    ) -> None:
        if isinstance(basis_or_modes, ModalAmorModes):
            modes = basis_or_modes
            if not modes.has_fiber_row:
                raise TypeError(
                    "FiberModalAmorDamage: the ModalAmorModes image was not built from an "
                    "AxialModalAmorBasis (no fiber row)."
                )
        elif isinstance(basis_or_modes, AxialModalAmorBasis):
            modes = ModalAmorModes(basis_or_modes, ti_type=ti_type)
        else:
            raise TypeError(
                "FiberModalAmorDamage requires an AxialModalAmorBasis (from "
                "axial_modal_amor_basis_from_c4) or a ModalAmorModes built from one; got "
                f"{type(basis_or_modes).__name__}."
            )
        if not callable(degradation):
            raise TypeError("FiberModalAmorDamage: degradation must be callable.")
        if not callable(degradation_slope):
            raise TypeError("FiberModalAmorDamage: degradation_slope must be callable.")
        self.modes = modes
        self.basis = modes.basis
        self.degradation = degradation
        self.degradation_slope = degradation_slope
        self.kappa_fiber = _check_kappa(kappa_fiber)
        self.float_ti = modes.float_ti
        self.uses_spectral_mechanical_split = True
        self.mechanical_degradation = "fiber_modal_amor"
        self.law_family = "axial_modal_amor (EXPERIMENTAL)"

    @ti.func
    def fiber_degradation(self, phi):
        """``g_F(phi) = kappa_F + (1 - kappa_F)(1 - phi)^2``."""
        kappa = ti.static(self.kappa_fiber)
        one_minus = 1.0 - phi
        return kappa + (1.0 - kappa) * one_minus * one_minus

    @ti.func
    def fiber_degradation_slope(self, phi):
        """``g_F'(phi) = -2 (1 - kappa_F)(1 - phi)``."""
        kappa = ti.static(self.kappa_fiber)
        return -2.0 * (1.0 - kappa) * (1.0 - phi)

    @ti.func
    def _state(self, eps):
        eps_mandel = self.modes.mandel_from_tensor(eps)
        coefficients = self.modes.modal_coefficients(eps_mandel)
        flags = self.modes.closed_flags(coefficients)
        return eps_mandel, coefficients, flags

    @ti.func
    def _omega0(self, flags, phi):
        omega0 = ti.cast(1.0, self.float_ti)
        if flags[0] <= 0.0:
            omega0 = self.fiber_degradation(phi)
        return omega0

    @ti.func
    def _stress_mandel(self, eps_mandel, coefficients, flags, g, omega0):
        out = g * (self.modes.C_mandel @ eps_mandel)
        for b in ti.static(range(1, 6)):
            if ti.static(self.modes.is_traceful[b]):
                if flags[b] > 0.0:
                    out += ((1.0 - g) * coefficients[b]) * self.modes.mode_rows[b]
        out += ((omega0 - g) * coefficients[0]) * self.modes.mode_rows[0]
        return out

    @ti.func
    def _tangent_mandel(self, flags, g, omega0):
        out = g * self.modes.C_mandel
        for b in ti.static(range(1, 6)):
            if ti.static(self.modes.is_traceful[b]):
                if flags[b] > 0.0:
                    out += (1.0 - g) * self.modes.mode_outers[b]
        out += (omega0 - g) * self.modes.mode_outers[0]
        return out

    @ti.func
    def stress(self, eps, d, phi):
        """Cauchy stress ``sigma(eps; d, phi)``."""
        eps_mandel, coefficients, flags = self._state(eps)
        g = self.degradation(d)
        omega0 = self._omega0(flags, phi)
        return self.modes.tensor_from_mandel(
            self._stress_mandel(eps_mandel, coefficients, flags, g, omega0)
        )

    @ti.func
    def eval_small_strain(self, eps, d, phi):
        """Return ``(sigma, C_alg, H_d, H_F, psi_minus)``; ``C_alg`` is a flat ``R4`` (ijkl)."""
        eps_mandel, coefficients, flags = self._state(eps)
        g = self.degradation(d)
        omega0 = self._omega0(flags, phi)
        stress_m = self._stress_mandel(eps_mandel, coefficients, flags, g, omega0)
        tangent_m = self._tangent_mandel(flags, g, omega0)
        H_d, H_F, psi_minus = self.modes.energy_parts_axial(eps_mandel)
        return (
            self.modes.tensor_from_mandel(stress_m),
            self.modes.tangent_r4(tangent_m),
            H_d,
            H_F,
            psi_minus,
        )

    @ti.func
    def apply_tangent(self, eps, d, phi, deps):
        """``C_alg : sym(deps)`` by direct modal action (closed set from ``eps``)."""
        _eps_mandel, _coefficients, flags = self._state(eps)
        g = self.degradation(d)
        omega0 = self._omega0(flags, phi)
        deps_mandel = self.modes.mandel_from_tensor(deps)
        out = g * (self.modes.C_mandel @ deps_mandel)
        for b in ti.static(range(1, 6)):
            if ti.static(self.modes.is_traceful[b]):
                if flags[b] > 0.0:
                    out += ((1.0 - g) * self.modes.mode_rows[b].dot(deps_mandel)) * (
                        self.modes.mode_rows[b]
                    )
        out += ((omega0 - g) * self.modes.mode_rows[0].dot(deps_mandel)) * self.modes.mode_rows[0]
        return self.modes.tensor_from_mandel(out)

    @ti.func
    def drives(self, eps):
        """Return ``(H_d, H_F, s)`` with ``s = q . eps_M``."""
        eps_mandel = self.modes.mandel_from_tensor(eps)
        H_d, H_F, _psi_minus = self.modes.energy_parts_axial(eps_mandel)
        s = self.modes.fiber_stress_scalar(eps_mandel)
        return H_d, H_F, s

    @ti.func
    def dstress_dd(self, eps, d):
        """``d sigma / d d = g'(d) sum_{b>=1, open} w_b c_b``."""
        _eps_mandel, coefficients, flags = self._state(eps)
        out = ti.Vector.zero(self.float_ti, 6)
        for b in ti.static(range(1, 6)):
            if flags[b] <= 0.0:
                out += coefficients[b] * self.modes.mode_rows[b]
        return self.modes.tensor_from_mandel(self.degradation_slope(d) * out)

    @ti.func
    def dstress_dphi(self, eps, phi):
        """``d sigma / d phi = g_F'(phi) [s > 0] c_0 w_0``."""
        _eps_mandel, coefficients, flags = self._state(eps)
        out = ti.Vector.zero(self.float_ti, 6)
        if flags[0] <= 0.0:
            out = (self.fiber_degradation_slope(phi) * coefficients[0]) * self.modes.mode_rows[0]
        return self.modes.tensor_from_mandel(out)

    @ti.func
    def dH_d(self, eps, deps):
        """Directional derivative of ``H_d``: ``sum_{b>=1, open at eps} c_b dc_b``."""
        _eps_mandel, coefficients, flags = self._state(eps)
        dcoefficients = self.modes.modal_coefficients(self.modes.mandel_from_tensor(deps))
        out = ti.cast(0.0, self.float_ti)
        for b in ti.static(range(1, 6)):
            if flags[b] <= 0.0:
                out += coefficients[b] * dcoefficients[b]
        return out

    @ti.func
    def dH_F(self, eps, deps):
        """Directional derivative of ``H_F``: ``[s > 0] c_0 dc_0``."""
        _eps_mandel, coefficients, flags = self._state(eps)
        dc0 = self.modes.mode_rows[0].dot(self.modes.mandel_from_tensor(deps))
        out = ti.cast(0.0, self.float_ti)
        if flags[0] <= 0.0:
            out = coefficients[0] * dc0
        return out


def _require_axial(basis) -> AxialModalAmorBasis:
    if not isinstance(basis, AxialModalAmorBasis):
        raise TypeError(
            f"fiber modal host twin requires an AxialModalAmorBasis, got {type(basis).__name__}"
        )
    return basis


def fiber_degradation_host(phi, kappa):
    """``g_F(phi) = kappa + (1 - kappa)(1 - phi)^2``."""
    one_minus = 1.0 - np.asarray(phi, dtype=np.float64)
    return kappa + (1.0 - kappa) * one_minus * one_minus


def fiber_degradation_slope_host(phi, kappa):
    """``g_F'(phi) = -2 (1 - kappa)(1 - phi)``."""
    return -2.0 * (1.0 - kappa) * (1.0 - np.asarray(phi, dtype=np.float64))


def fiber_modal_drives_host(basis, eps):
    """Host twin of :meth:`FiberModalAmorDamage.drives`: ``(H_d, H_F, s)``."""
    basis = _require_axial(basis)
    weighted = np.asarray(basis.weighted_modes, dtype=np.float64)
    coefficients = weighted @ mandel_from_tensor_host(eps)
    flags = modal_amor_closed_flags_host(basis, eps)
    H_d = float(sum(0.5 * coefficients[b] ** 2 for b in range(1, 6) if not flags[b]))
    H_F = 0.0 if flags[0] else float(0.5 * coefficients[0] ** 2)
    s = float(np.sqrt(basis.E_axial) * coefficients[0])
    return H_d, H_F, s


def fiber_modal_split_host(basis, eps, g, g_fiber):
    """Host twin of ``eval_small_strain`` given evaluated ``g(d)``, ``g_F(phi)``;
    returns ``(sigma (3, 3), C_alg_mandel (6, 6), H_d, H_F, psi_minus)``."""
    basis = _require_axial(basis)
    eps_mandel = mandel_from_tensor_host(eps)
    weighted = np.asarray(basis.weighted_modes, dtype=np.float64)
    C_mandel = np.asarray(basis.C_mandel, dtype=np.float64)
    coefficients = weighted @ eps_mandel
    flags = modal_amor_closed_flags_host(basis, eps)
    g = float(g)
    omega0 = 1.0 if flags[0] else float(g_fiber)

    H_d = 0.0
    psi_minus = 0.0
    for b in range(1, 6):
        term = 0.5 * coefficients[b] * coefficients[b]
        if flags[b]:
            psi_minus += term
        else:
            H_d += term
    term0 = 0.5 * coefficients[0] * coefficients[0]
    H_F = 0.0
    if flags[0]:
        psi_minus += term0
    else:
        H_F = term0

    stress_m = g * (C_mandel @ eps_mandel)
    tangent_m = g * C_mandel
    for b in range(1, 6):
        if flags[b]:
            v = weighted[b]
            stress_m = stress_m + ((1.0 - g) * coefficients[b]) * v
            tangent_m = tangent_m + (1.0 - g) * np.outer(v, v)
    w0 = weighted[0]
    stress_m = stress_m + ((omega0 - g) * coefficients[0]) * w0
    tangent_m = tangent_m + (omega0 - g) * np.outer(w0, w0)
    return tensor_from_mandel_host(stress_m), tangent_m, float(H_d), float(H_F), float(psi_minus)


def _positive_finite(**values) -> None:
    for name, value in values.items():
        v = float(value)
        if not math.isfinite(v) or v <= 0.0:
            raise ValueError(f"{name} must be finite and strictly positive, got {value!r}")


def _kappa_open(kappa) -> float:
    k = float(kappa)
    if not math.isfinite(k) or not (0.0 <= k < 1.0):
        raise ValueError(f"kappa must lie in [0, 1), got {kappa!r}")
    return k


def fiber_at1_length(G_F, E_axial, X_t, kappa):
    """``ell_F = 3 G_F E_a / (8 (1 - kappa) X_t^2)`` (AT1 strength identity)."""
    _positive_finite(G_F=G_F, E_axial=E_axial, X_t=X_t)
    k = _kappa_open(kappa)
    return 3.0 * float(G_F) * float(E_axial) / (8.0 * (1.0 - k) * float(X_t) ** 2)


def fiber_at1_threshold(G_F, ell, kappa):
    """``H_c = 3 G_F / (16 (1 - kappa) ell)``: AT1 onset drive."""
    _positive_finite(G_F=G_F, ell=ell)
    k = _kappa_open(kappa)
    return 3.0 * float(G_F) / (16.0 * (1.0 - k) * float(ell))
