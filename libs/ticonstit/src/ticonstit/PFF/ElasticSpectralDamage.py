"""Small-strain isotropic elasticity with the Miehe spectral damage split (``ElasticSpectralDamage``).

``psi+- = lambda/2 <tr eps>+-^2 + mu eps+- : eps+-``; only the positive part is degraded:
``sigma = g(phi) sigma+ + sigma-``, ``C_alg = g(phi) C+ + C-``. ``D eps+/D eps`` uses
divided differences; at an exactly zero root or trace the closed/lower branch is taken
for ``C+``, so FD tangent checks must not centre on those sets.

The spectral part is fixed when the kernel is compiled: the NW_Engine adapter
``positive_part_split_nw`` (one decomposition for ``eps+``, its tangent and the energies,
same coefficient rule) when ``tensor_spectral.use_native_spectral_damage`` selects it, which
it does by default on the engine in f64, else the ``tensor_spectral`` reference.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import taichi as ti

from ..utils.math_utils import R4, R4_contract_R2
from ..utils.tensor_spectral import (
    II,
    I4s,
    dyad11,
    dyad22,
    positive_part_split_nw,
    sym_eig3,
    use_native_spectral_damage,
)

# Equal to the engine's POSITIVE_PART_EQUAL_RTOL for f64, so both paths use one rule.
_POSITIVE_PART_DEGENERATE_RTOL = 1.0e-8


@ti.data_oriented
class ElasticSpectralDamage:
    """Reusable Miehe spectral response for isotropic small-strain elasticity."""

    def __init__(
        self,
        K: float,
        mu: float,
        degradation: Callable,
        *,
        ti_type=ti.f64,
    ) -> None:
        K = float(K)
        mu = float(mu)
        if not math.isfinite(K) or K <= 0.0:
            raise ValueError(f"ElasticSpectralDamage: K must be finite and > 0; got {K!r}.")
        if not math.isfinite(mu) or mu <= 0.0:
            raise ValueError(f"ElasticSpectralDamage: mu must be finite and > 0; got {mu!r}.")
        if not callable(degradation):
            raise TypeError("ElasticSpectralDamage: degradation must be callable.")
        self.K = K
        self.mu = mu
        self.Lame = K - 2.0 * mu / 3.0
        self.degradation = degradation
        self.float_ti = ti_type
        self.uses_spectral_mechanical_split = True
        self.mechanical_degradation = "spectral"

    @ti.func
    def _positive_divided_difference(self, first, second):
        """Return the stable divided difference of ``<x>+`` for one root pair."""
        gap = second - first
        pair_scale = ti.max(ti.abs(first), ti.abs(second))
        repeated = gap == 0.0
        if pair_scale > 0.0:
            repeated = repeated or (ti.abs(gap) <= _POSITIVE_PART_DEGENERATE_RTOL * pair_scale)

        coefficient = 0.0
        if repeated:
            # Analytical limit; at the exact zero/zero kink, the closed/lower branch.
            if 0.5 * (first + second) > 0.0:
                coefficient = 1.0
        else:
            coefficient = (ti.max(second, 0.0) - ti.max(first, 0.0)) / gap
        return coefficient

    @ti.func
    def _split_kinematics(self, eps):
        """Return ``(eps+, eps-, D eps+/D eps)`` for symmetric ``eps``."""
        eps_sym = 0.5 * (eps + eps.transpose())
        values, vectors = sym_eig3(eps_sym)
        eps_plus = ti.Matrix.zero(self.float_ti, 3, 3)
        derivative_plus = R4(0.0)
        for a in ti.static(range(3)):
            va = ti.Vector([vectors[0, a], vectors[1, a], vectors[2, a]], dt=self.float_ti)
            projector = dyad11(va, va)
            eps_plus += ti.max(values[a], 0.0) * projector
            for b in ti.static(range(3)):
                vb = ti.Vector([vectors[0, b], vectors[1, b], vectors[2, b]], dt=self.float_ti)
                vab = dyad11(va, vb)
                coefficient = self._positive_divided_difference(values[a], values[b])
                derivative_plus += coefficient * dyad22(vab, vab)
        return eps_sym, eps_plus, eps_sym - eps_plus, derivative_plus

    @ti.func
    def eval_small_strain(self, eps, phi):
        """Return ``(sigma, C_alg, psi_plus, psi_minus)`` at fixed ``phi``; ``C_alg`` is a flat
        ``R4`` (``i*27 + j*9 + k*3 + l``) contracting on the last pair."""
        sigma_plus, sigma_minus, C_plus, C_minus, psi_plus, psi_minus = self.split_small_strain(eps)
        g = self.degradation(phi)
        return g * sigma_plus + sigma_minus, g * C_plus + C_minus, psi_plus, psi_minus

    @ti.func
    def split_small_strain(self, eps):
        """Return ``(sigma+, sigma-, C+, C-, psi+, psi-)`` without degradation.

        ``sigma+- = d psi+-/d eps`` and ``C+- = d sigma+-/d eps``, the latter as flat ``R4``.
        """
        if ti.static(use_native_spectral_damage()):
            return self._split_small_strain_nw(eps)
        else:
            return self._split_small_strain_reference(eps)

    @ti.func
    def _split_small_strain_nw(self, eps):
        """:meth:`split_small_strain` on ``positive_part_split_nw``.

        ``eps+`` comes back in f64 and is cast to ``ti_type`` like the reference's
        accumulator; ``D eps+/D eps`` is the same flat ``R4``. The energies are the adapter's
        (trace of the roots); the stress and the trace branch of ``C+`` use the trace of
        ``eps_sym``, as in the reference.
        """
        eps_sym = 0.5 * (eps + eps.transpose())
        plus, derivative_plus, psi_plus, psi_minus = positive_part_split_nw(
            eps_sym, self.Lame, self.mu
        )
        eps_plus = ti.cast(plus, self.float_ti)
        eps_minus = eps_sym - eps_plus
        trace = eps_sym.trace()
        trace_plus = ti.max(trace, 0.0)
        trace_minus = ti.min(trace, 0.0)
        identity = ti.Matrix.identity(self.float_ti, 3)

        sigma_plus = self.Lame * trace_plus * identity + 2.0 * self.mu * eps_plus
        sigma_minus = self.Lame * trace_minus * identity + 2.0 * self.mu * eps_minus

        trace_plus_derivative = 0.0
        if trace > 0.0:
            trace_plus_derivative = 1.0
        C_plus = self.Lame * trace_plus_derivative * II() + 2.0 * self.mu * derivative_plus
        C_minus = self.Lame * (1.0 - trace_plus_derivative) * II() + 2.0 * self.mu * (
            I4s() - derivative_plus
        )
        return sigma_plus, sigma_minus, C_plus, C_minus, psi_plus, psi_minus

    @ti.func
    def _split_small_strain_reference(self, eps):
        """:meth:`split_small_strain` on the ``tensor_spectral`` reference."""
        eps_sym, eps_plus, eps_minus, derivative_plus = self._split_kinematics(eps)
        trace = eps_sym.trace()
        trace_plus = ti.max(trace, 0.0)
        trace_minus = ti.min(trace, 0.0)
        identity = ti.Matrix.identity(self.float_ti, 3)

        sigma_plus = self.Lame * trace_plus * identity + 2.0 * self.mu * eps_plus
        sigma_minus = self.Lame * trace_minus * identity + 2.0 * self.mu * eps_minus
        psi_plus = 0.5 * self.Lame * trace_plus * trace_plus + self.mu * eps_plus.norm_sqr()
        psi_minus = 0.5 * self.Lame * trace_minus * trace_minus + self.mu * eps_minus.norm_sqr()

        trace_plus_derivative = 0.0
        if trace > 0.0:
            trace_plus_derivative = 1.0
        C_plus = self.Lame * trace_plus_derivative * II() + 2.0 * self.mu * derivative_plus
        C_minus = self.Lame * (1.0 - trace_plus_derivative) * II() + 2.0 * self.mu * (
            I4s() - derivative_plus
        )
        return sigma_plus, sigma_minus, C_plus, C_minus, psi_plus, psi_minus

    @ti.func
    def apply_tangent(self, eps, phi, deps):
        """Apply the consistent fixed-``phi`` tangent to ``sym(deps)``."""
        _sigma, tangent, _psi_plus, _psi_minus = self.eval_small_strain(eps, phi)
        return R4_contract_R2(tangent, 0.5 * (deps + deps.transpose()))
