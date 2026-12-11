"""Validated parameter rows of the hardening carriers (Taichi and the standard library only).

A carrier with typed rows exposes ``PARAM_NAMES``, ``REQUIRED_PARAMS``, ``make_params``
(an :class:`ImmutableParamRow`), ``default_param_row`` / ``default_params`` and a device
``eval_components_params(peeq, edot, T, yield_scale, params)``. The palettes and the runtime
hardening paths of GTN, the generalized GTN adapters and the anisotropic blocks read
parameters through this interface, so hand-written and generated carriers share it.
"""

import math
from numbers import Real

import taichi as ti


def coerce_finite(name, value):
    """Return ``value`` as a finite float; reject bools, non-reals and NaN/inf."""
    if isinstance(value, bool):
        raise TypeError(f"parameter {name!r} must be a real number, not a bool ({value!r})")
    if not isinstance(value, Real):
        raise TypeError(
            f"parameter {name!r} must be a real number; got {type(value).__name__} ({value!r})"
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"parameter {name!r} must be finite; got {fval!r} (NaN/inf are rejected)")
    return fval


def require_positive(model_name, row, names):
    """Reject any listed parameter that is not strictly positive (divisors, pow bases)."""
    for nm in names:
        val = row[nm]
        if not (val > 0.0):
            raise ValueError(
                f"{model_name} requires {nm} > 0 (got {val!r}); a non-positive "
                "value drives a divide-by-zero or an out-of-domain power in the "
                "return map"
            )


def require_nonneg(model_name, row, names):
    """Reject any listed parameter that is negative (e.g. ``pow(0, k<0) = inf`` at T = 0)."""
    for nm in names:
        val = row[nm]
        if val < 0.0:
            raise ValueError(
                f"{model_name} requires {nm} >= 0 (got {val!r}); a negative "
                "coefficient/exponent violates the material contract and can "
                "drive a non-finite device evaluation (e.g. pow(0, negative))"
            )


class ImmutableParamRow:
    """Validated, immutable named parameter row for a hardening carrier.

    Every key must be in ``names``; ``required`` names may not be filled from
    ``defaults``; each value goes through ``coerce_finite``. Model domain checks live
    in each carrier's ``make_params``. Indices follow ``names`` only, independent of
    orientation. ``as_vector`` gives the dense Taichi vector for ``@ti.func`` use.
    """

    __slots__ = ("_names", "_pos", "_required", "_values")

    def __init__(self, names, required, values, defaults=None):
        names = tuple(names)
        required = tuple(required)
        defaults = dict(defaults or {})

        if not isinstance(values, dict):
            raise TypeError(
                "ImmutableParamRow values must be a mapping of "
                f"{{name: float}}; got {type(values).__name__}"
            )

        name_set = set(names)
        unknown = [k for k in values if k not in name_set]
        if unknown:
            raise ValueError(f"unknown parameter(s) {sorted(unknown)} not in PARAM_NAMES {names}")
        missing_required = [k for k in required if k not in values]
        if missing_required:
            raise ValueError(
                f"missing required parameter(s) {sorted(missing_required)}; "
                f"REQUIRED_PARAMS={required}"
            )
        merged = {}
        for name in names:
            if name in values:
                merged[name] = coerce_finite(name, values[name])
            elif name in defaults:
                merged[name] = coerce_finite(name, defaults[name])
            else:
                raise ValueError(f"parameter {name!r} is neither supplied nor defaulted")

        object.__setattr__(self, "_names", names)
        object.__setattr__(self, "_required", required)
        object.__setattr__(self, "_pos", {n: i for i, n in enumerate(names)})
        object.__setattr__(self, "_values", tuple(merged[n] for n in names))

    def __setattr__(self, name, value):
        raise TypeError("ImmutableParamRow is immutable; rows may not be mutated")

    def __delattr__(self, name):
        raise TypeError("ImmutableParamRow is immutable; rows may not be mutated")

    def __setitem__(self, key, value):
        raise TypeError("ImmutableParamRow is immutable; rows may not be mutated")

    @property
    def names(self):
        return self._names

    @property
    def values(self):
        return self._values

    def index(self, name):
        """Position of ``name`` in the row."""
        return self._pos[name]

    def __getitem__(self, key):
        if isinstance(key, str):
            return self._values[self._pos[key]]
        return self._values[key]

    def __len__(self):
        return len(self._values)

    def as_dict(self):
        return {n: self._values[i] for i, n in enumerate(self._names)}

    def as_vector(self, ti_type=ti.f64):
        """Return the row as a dense Taichi vector in ``names`` order."""
        return ti.Vector(list(self._values), dt=ti_type)


def make_param_type(param_names, ti_type=ti.f64):
    """Taichi vector type carrying one hardening parameter row."""
    return ti.types.vector(len(param_names), ti_type)
