"""PF law contracts; names mirror ``ticonstit.PFF.normalize_pf_params`` (no import, INV-DG-1)."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Protocol, runtime_checkable

import numpy as np

Array = np.ndarray


@runtime_checkable
class NumpyGridField(Protocol):
    """Host-side ``from_numpy``/``to_numpy`` pair (satisfied by Taichi fields)."""

    def from_numpy(self, array: Array) -> None: ...

    def to_numpy(self) -> Array: ...


@dataclass(frozen=True)
class NumpyGridAdapter:
    """Own a f64, C-contiguous copy at an injected grid-solver boundary."""

    _values: Array

    def __post_init__(self) -> None:
        values = np.asarray(self._values, dtype=np.float64)
        if values.ndim != 3:
            raise ValueError("NumpyGridAdapter requires a three-dimensional grid.")
        if not np.all(np.isfinite(values)):
            raise ValueError("NumpyGridAdapter values must be finite.")
        object.__setattr__(self, "_values", np.ascontiguousarray(values).copy())

    @classmethod
    def from_numpy(cls, values: Array) -> NumpyGridAdapter:
        """Create an isolated adapter copy from a NumPy grid."""
        return cls(values)

    @classmethod
    def download(cls, field: NumpyGridField) -> NumpyGridAdapter:
        """Copy a grid from an injected solver field into host memory."""
        return cls.from_numpy(field.to_numpy())

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the preserved Cartesian grid layout."""
        return tuple(int(size) for size in self._values.shape)  # type: ignore[return-value]

    def to_numpy(self) -> Array:
        """Return an isolated f64, C-contiguous host copy."""
        return self._values.copy()

    def upload(self, field: NumpyGridField) -> None:
        """Copy this grid into an injected solver field."""
        field.from_numpy(self.to_numpy())


@runtime_checkable
class PFLawCallables(Protocol):
    """Custom law for :class:`PFCZMSeederFFT`: ``alpha'(d)`` and ``omega'(d)`` on f64 arrays."""

    c_alpha: float

    def dalpha(self, d: Array) -> Array: ...

    def domega(self, d: Array) -> Array: ...


@dataclass(frozen=True)
class PFCanonicalParams:
    """Normalized ``UniPF_Frac`` argpack; ``c_alpha = 0`` is ticonstit's auto-normalize sentinel."""

    Gc: float
    ell: float
    kappa: float = 1e-6
    xi: float = 1.0
    m: float = 2.0
    a1: float = 1.0
    a2: float = 0.0
    a3: float = 0.0
    eta_d: float = 0.0
    c_alpha: float = 0.0
    dev_degradation_beta: float = 1.0

    def __post_init__(self) -> None:
        names = (
            "Gc",
            "ell",
            "kappa",
            "xi",
            "m",
            "a1",
            "a2",
            "a3",
            "eta_d",
            "c_alpha",
            "dev_degradation_beta",
        )
        for name in names:
            value = float(getattr(self, name))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, value)
        if self.Gc <= 0.0 or self.ell <= 0.0:
            raise ValueError("Gc and ell must be > 0.")
        if self.m <= 0.0:
            raise ValueError("m must be > 0.")
        if self.c_alpha < 0.0:
            raise ValueError("c_alpha must be >= 0.")
        if self.dev_degradation_beta <= 0.0:
            raise ValueError("dev_degradation_beta must be > 0.")

    @property
    def Gf(self) -> float:
        """Seeder spelling for the fracture-energy coefficient."""
        return self.Gc

    @property
    def ell0(self) -> float:
        """Seeder spelling for the regularization length."""
        return self.ell

    def dalpha(self, d: Array) -> Array:
        """Evaluate ``alpha'(d) = xi + 2(1-xi)d`` in NumPy."""
        return alpha_prime_from_params(self, d)

    def domega(self, d: Array) -> Array:
        """Evaluate the unified Wu-style ``omega'(d)`` in NumPy."""
        return omega_prime_from_params(self, d)


def alpha_prime_from_params(params: PFCanonicalParams, d: Array) -> Array:
    """Return the exact ``UniPF_Frac.dalpha`` closed form for ``d``."""
    damage = np.asarray(d, dtype=float)
    return params.xi + 2.0 * (1.0 - params.xi) * damage


def omega_prime_from_params(params: PFCanonicalParams, d: Array) -> Array:
    """Return the guarded ``UniPF_Frac.domega`` closed form (zero at ``d = 1``).

    see lesson L052
    """
    damage = np.asarray(d, dtype=float)
    one_minus_d = np.maximum(0.0, 1.0 - damage)
    numerator = np.power(one_minus_d, params.m)
    omd = np.maximum(one_minus_d, 1e-30)
    numerator_prime = np.where(
        one_minus_d > 0.0,
        -params.m * np.power(omd, params.m) / omd,
        0.0,
    )
    polynomial = 1.0 + params.a2 * damage + params.a3 * damage * damage
    polynomial_prime = params.a2 + 2.0 * params.a3 * damage
    denominator = np.maximum(numerator + params.a1 * damage * polynomial, 1e-16)
    denominator_prime = numerator_prime + params.a1 * (polynomial + damage * polynomial_prime)
    return (numerator_prime * denominator - numerator * denominator_prime) / np.maximum(
        denominator * denominator, 1e-24
    )


def czm_params(
    *, Gf: float, ell0: float, ft: float, E0: float, c_alpha: float = pi
) -> PFCanonicalParams:
    """Build the legacy PF-CZM law as canonical ``UniPF_Frac`` coefficients."""
    if ft == 0.0:
        raise ValueError("ft must be nonzero for PF-CZM canonicalization.")
    lch = E0 * Gf / (ft * ft)
    return PFCanonicalParams(
        Gc=Gf,
        ell=ell0,
        xi=2.0,
        m=2.0,
        a1=(4.0 / pi) * (lch / ell0),
        a2=-0.5,
        a3=0.0,
        c_alpha=c_alpha,
    )


def at1_params(*, Gf: float, ell0: float, c_alpha: float = 8.0 / 3.0) -> PFCanonicalParams:
    """Build the AT1 parameters with ``omega(d)=(1-d)^2`` exactly."""
    return PFCanonicalParams(
        Gc=Gf,
        ell=ell0,
        xi=1.0,
        m=2.0,
        a1=2.0,
        a2=-0.5,
        a3=0.0,
        c_alpha=c_alpha,
    )


def at2_params(*, Gf: float, ell0: float, c_alpha: float = 2.0) -> PFCanonicalParams:
    """Build the AT2 parameters with ``omega(d)=(1-d)^2`` exactly."""
    return PFCanonicalParams(
        Gc=Gf,
        ell=ell0,
        xi=0.0,
        m=2.0,
        a1=2.0,
        a2=-0.5,
        a3=0.0,
        c_alpha=c_alpha,
    )


__all__ = [
    "PFCanonicalParams",
    "PFLawCallables",
    "alpha_prime_from_params",
    "at1_params",
    "at2_params",
    "czm_params",
    "omega_prime_from_params",
]
