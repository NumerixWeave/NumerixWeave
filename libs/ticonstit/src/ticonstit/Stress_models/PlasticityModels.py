"""Isotropic hardening carriers: ``JohnsonCook``, ``PowerLawModel``, ``PowerLawSimp``,
``VoceHardeningModel`` and ``PureElastic``, registered under their ``MODEL_TABLE`` keys.

Flow resistance is ``R(peeq) H(edot) Q(T)``; ``eval_components`` returns
``(R, H, Q, dR, dH, dQ)``. ``eval_components_params`` evaluates the same from a
runtime parameter row in ``PARAM_NAMES`` order (one compiled kernel, many rows).
"""

import math
from numbers import Real
from typing import ClassVar

import taichi as ti


def _coerce_finite(name, value):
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


def _require_positive(model_name, row, names):
    """Reject any listed parameter that is not strictly positive (divisors, pow bases)."""
    for nm in names:
        val = row[nm]
        if not (val > 0.0):
            raise ValueError(
                f"{model_name} requires {nm} > 0 (got {val!r}); a non-positive "
                "value drives a divide-by-zero or an out-of-domain power in the "
                "return map"
            )


def _require_nonneg(model_name, row, names):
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
    ``defaults``; each value goes through ``_coerce_finite``. Model domain checks live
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
                merged[name] = _coerce_finite(name, values[name])
            elif name in defaults:
                merged[name] = _coerce_finite(name, defaults[name])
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


def _make_param_type(param_names, ti_type=ti.f64):
    """Taichi vector type carrying one hardening parameter row."""
    return ti.types.vector(len(param_names), ti_type)


@ti.data_oriented
class JohnsonCook:
    # Order fixes each parameter's index in a row and in ``default_params``.
    PARAM_NAMES = ("A", "B", "n", "C", "edot0", "m", "T_ref", "T_melt")
    REQUIRED_PARAMS = ("A", "B", "n", "C", "edot0", "m", "T_ref", "T_melt")
    _PARAM_DEFAULTS: ClassVar[dict] = {}

    @classmethod
    def make_param_type(cls, ti_type=ti.f64):
        """Taichi vector type for one Johnson-Cook parameter row."""
        return _make_param_type(cls.PARAM_NAMES, ti_type)

    @classmethod
    def make_params(cls, mapping):
        """Return a validated Johnson-Cook row; requires ``edot0 > 0``, ``m > 0`` and ``T_melt > T_ref``."""
        row = ImmutableParamRow(cls.PARAM_NAMES, cls.REQUIRED_PARAMS, mapping, cls._PARAM_DEFAULTS)
        # m > 0: the thermal factor 1 - T*^m is zero for m = 0 and removes all strength.
        _require_positive("JohnsonCook", row, ("edot0", "m"))
        _require_nonneg("JohnsonCook", row, ("B", "n", "C"))
        if not (row["T_melt"] > row["T_ref"]):
            raise ValueError(
                "JohnsonCook requires T_melt > T_ref (got "
                f"T_melt={row['T_melt']!r}, T_ref={row['T_ref']!r}); a "
                "non-positive interval makes the thermal-softening denominator "
                "degenerate"
            )
        return row

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.A = float(params_dict["A"])
        self.B = float(params_dict["B"])
        self.n = float(params_dict["n"])
        self.C = float(params_dict["C"])
        self.edot0 = float(params_dict["edot0"])
        self.m = float(params_dict["m"])
        self.T_ref = float(params_dict["T_ref"])
        self.T_melt = float(params_dict["T_melt"])
        self.default_param_row = self.make_params(
            {
                "A": self.A,
                "B": self.B,
                "n": self.n,
                "C": self.C,
                "edot0": self.edot0,
                "m": self.m,
                "T_ref": self.T_ref,
                "T_melt": self.T_melt,
            }
        )
        self.default_params = self.default_param_row.as_vector(ti_type)

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (self.A + self.B * ti.pow(ti.max(peeq, 1e-12), self.n))

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        peeq_safe = ti.max(peeq, 1e-12)
        return yield_scale * (self.B * self.n * ti.pow(peeq_safe, self.n) / peeq_safe)

    @ti.func
    def get_H(self, edot):
        edot_ratio = ti.max(edot / self.edot0, 1e-12)
        return 1.0 + self.C * ti.log(edot_ratio)

    @ti.func
    def get_dH(self, edot):
        edot_floor = 1e-12 * self.edot0
        edot_safe = ti.max(edot, edot_floor)
        return ti.select(edot > edot_floor, self.C / edot_safe, 0.0)

    @ti.func
    def get_Q(self, T):
        denom = self.T_melt - self.T_ref + 1e-30
        theta = (T - self.T_ref) / denom
        theta_c = ti.max(0.0, ti.min(theta, 1.0))
        return 1.0 - ti.pow(theta_c, self.m)

    @ti.func
    def get_dQ(self, T):
        denom = self.T_melt - self.T_ref + 1e-30
        theta = (T - self.T_ref) / denom
        inwin = (theta > 0.0) & (theta < 1.0)
        theta_safe = ti.max(theta, 1e-30)
        return ti.select(
            inwin,
            -self.m * (1.0 / theta_safe) * ti.pow(theta_safe, self.m) / denom,
            0.0,
        )

    @ti.func
    def eval_components_params(self, peeq, edot, T, yield_scale, params):
        # Mirrors get_R..get_dQ term for term (identical result for the default row).
        A = params[0]
        B = params[1]
        n = params[2]
        C = params[3]
        edot0 = params[4]
        m = params[5]
        T_ref = params[6]
        T_melt = params[7]

        peeq_safe = ti.max(peeq, 1e-12)
        R = yield_scale * (A + B * ti.pow(peeq_safe, n))
        dR = yield_scale * (B * n * ti.pow(peeq_safe, n) / peeq_safe)

        edot_ratio = ti.max(edot / edot0, 1e-12)
        rate = 1.0 + C * ti.log(edot_ratio)
        edot_floor = 1e-12 * edot0
        edot_safe = ti.max(edot, edot_floor)
        drate = ti.select(edot > edot_floor, C / edot_safe, 0.0)

        denom = T_melt - T_ref + 1e-30
        theta = (T - T_ref) / denom
        theta_c = ti.max(0.0, ti.min(theta, 1.0))
        thermal = 1.0 - ti.pow(theta_c, m)
        inwin = (theta > 0.0) & (theta < 1.0)
        theta_safe = ti.max(theta, 1e-30)
        dthermal = ti.select(
            inwin,
            -m * (1.0 / theta_safe) * ti.pow(theta_safe, m) / denom,
            0.0,
        )
        return R, rate, thermal, dR, drate, dthermal

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        return self.eval_components_params(peeq, edot, T, yield_scale, self.default_params)


@ti.data_oriented
class PowerLawModel:
    PARAM_NAMES = ("sigma0", "eps0", "n", "edot0", "m", "k", "T_melt")
    REQUIRED_PARAMS = ("sigma0", "eps0", "n", "edot0", "m", "k", "T_melt")
    _PARAM_DEFAULTS: ClassVar[dict] = {}

    @classmethod
    def make_param_type(cls, ti_type=ti.f64):
        """Taichi vector type for one PowerLawModel parameter row."""
        return _make_param_type(cls.PARAM_NAMES, ti_type)

    @classmethod
    def make_params(cls, mapping):
        """Return a validated PowerLawModel row.

        Requires ``eps0, edot0 > 0`` and ``n, m, k >= 0``; ``T_melt > 0`` only when
        ``k != 0`` (``k = 0`` disables the thermal branch, so ``T_melt = 0`` is valid).
        """
        row = ImmutableParamRow(cls.PARAM_NAMES, cls.REQUIRED_PARAMS, mapping, cls._PARAM_DEFAULTS)
        _require_positive("PowerLawModel", row, ("eps0", "edot0"))
        _require_nonneg("PowerLawModel", row, ("n", "m", "k"))
        if row["k"] != 0.0:
            _require_positive("PowerLawModel", row, ("T_melt",))
        return row

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.sigma0 = float(params_dict["sigma0"])
        self.eps0 = float(params_dict["eps0"])
        self.n = float(params_dict["n"])
        self.edot0 = float(params_dict["edot0"])
        self.m = float(params_dict["m"])
        self.k = float(params_dict["k"])
        self.T_melt = float(params_dict["T_melt"])
        self.default_param_row = self.make_params(
            {
                "sigma0": self.sigma0,
                "eps0": self.eps0,
                "n": self.n,
                "edot0": self.edot0,
                "m": self.m,
                "k": self.k,
                "T_melt": self.T_melt,
            }
        )
        self.default_params = self.default_param_row.as_vector(ti_type)

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (self.sigma0 * ti.pow(1.0 + peeq / self.eps0, self.n))

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        base = 1.0 + peeq / self.eps0
        return yield_scale * (self.sigma0 * self.n * ti.pow(base, self.n - 1.0) / self.eps0)

    @ti.func
    def get_H(self, edot):
        edot_ratio = ti.max(edot / self.edot0, 1e-12)
        return ti.pow(edot_ratio, self.m)

    @ti.func
    def get_dH(self, edot):
        edot_ratio_raw = edot / self.edot0
        edot_ratio = ti.max(edot_ratio_raw, 1e-12)
        return ti.select(
            edot_ratio_raw > 1e-12,
            self.m * ti.pow(edot_ratio, self.m - 1.0) / self.edot0,
            0.0,
        )

    @ti.func
    def get_Q(self, T):
        if ti.static(self.k == 0.0):
            return 1.0
        denom = self.T_melt + 1e-30
        tr = T / denom
        tr_c = ti.max(0.0, ti.min(tr, 1.0))
        return 1.0 - ti.pow(tr_c, self.k)

    @ti.func
    def get_dQ(self, T):
        if ti.static(self.k == 0.0):
            return 0.0
        denom = self.T_melt + 1e-30
        tr = T / denom
        inwin = (tr > 0.0) & (tr < 1.0)
        tr_safe = ti.max(tr, 1e-30)
        return ti.select(inwin, -self.k * ti.pow(tr_safe, self.k - 1.0) / denom, 0.0)

    @ti.func
    def eval_components_params(self, peeq, edot, T, yield_scale, params):
        # ``k`` is a runtime row entry here, so the static ``k == 0`` branch of get_Q
        # becomes a runtime ti.select with the same values.
        sigma0 = params[0]
        eps0 = params[1]
        n = params[2]
        edot0 = params[3]
        m = params[4]
        k = params[5]
        T_melt = params[6]

        base = 1.0 + peeq / eps0
        R = yield_scale * (sigma0 * ti.pow(base, n))
        dR = yield_scale * (sigma0 * n * ti.pow(base, n - 1.0) / eps0)

        edot_ratio_raw = edot / edot0
        edot_ratio = ti.max(edot_ratio_raw, 1e-12)
        rate = ti.pow(edot_ratio, m)
        drate = ti.select(
            edot_ratio_raw > 1e-12,
            m * ti.pow(edot_ratio, m - 1.0) / edot0,
            0.0,
        )

        denom = T_melt + 1e-30
        tr = T / denom
        tr_c = ti.max(0.0, ti.min(tr, 1.0))
        thermal = ti.select(k == 0.0, 1.0, 1.0 - ti.pow(tr_c, k))
        inwin = (tr > 0.0) & (tr < 1.0)
        tr_safe = ti.max(tr, 1e-30)
        dthermal = ti.select(
            k == 0.0,
            0.0,
            ti.select(inwin, -k * ti.pow(tr_safe, k - 1.0) / denom, 0.0),
        )
        return R, rate, thermal, dR, drate, dthermal

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        return self.eval_components_params(peeq, edot, T, yield_scale, self.default_params)


@ti.data_oriented
class PowerLawSimp:
    """Power-law hardening with a shift ``p0`` that keeps ``dR/dp`` finite at p = 0 for n < 1.

    ``R(p) = sigma0 + K [(p + p0)^n - p0^n]``, ``dR/dp = K n (p + p0)^(n-1)``. A
    ``max(peeq, 1e-12)`` floor instead gives ``dR/dp > 1e9`` Pa at the first plastic
    step (n = 0.25) and stalls the return-map line search.
    """

    PARAM_NAMES = ("sigma0", "K", "n", "p0")
    REQUIRED_PARAMS = ("sigma0", "K", "n")
    _PARAM_DEFAULTS: ClassVar[dict] = {"p0": 1e-4}

    @classmethod
    def make_param_type(cls, ti_type=ti.f64):
        """Taichi vector type for one PowerLawSimp parameter row."""
        return _make_param_type(cls.PARAM_NAMES, ti_type)

    @classmethod
    def make_params(cls, mapping):
        """Return a validated PowerLawSimp row; requires ``p0 > 0`` and ``n >= 0``."""
        row = ImmutableParamRow(cls.PARAM_NAMES, cls.REQUIRED_PARAMS, mapping, cls._PARAM_DEFAULTS)
        _require_positive("PowerLawSimp", row, ("p0",))
        _require_nonneg("PowerLawSimp", row, ("n",))
        return row

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.sigma0 = float(params_dict["sigma0"])
        self.K = float(params_dict["K"])
        self.n = float(params_dict["n"])
        self.p0 = float(params_dict.get("p0", 1e-4))
        self.default_param_row = self.make_params(
            {"sigma0": self.sigma0, "K": self.K, "n": self.n, "p0": self.p0}
        )
        self.default_params = self.default_param_row.as_vector(ti_type)

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (
            self.sigma0 + self.K * (ti.pow(peeq + self.p0, self.n) - ti.pow(self.p0, self.n))
        )

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (self.K * self.n * ti.pow(peeq + self.p0, self.n - 1.0))

    @ti.func
    def get_H(self, edot):
        return 1.0

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_Q(self, T):
        return 1.0

    @ti.func
    def get_dQ(self, T):
        return 0.0

    @ti.func
    def eval_components_params(self, peeq, edot, T, yield_scale, params):
        # No rate or thermal sensitivity, so no row entries for them.
        sigma0 = params[0]
        K = params[1]
        n = params[2]
        p0 = params[3]

        R = yield_scale * (sigma0 + K * (ti.pow(peeq + p0, n) - ti.pow(p0, n)))
        dR = yield_scale * (K * n * ti.pow(peeq + p0, n - 1.0))
        rate = 1.0
        drate = 0.0
        thermal = 1.0
        dthermal = 0.0
        return R, rate, thermal, dR, drate, dthermal

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        return self.eval_components_params(peeq, edot, T, yield_scale, self.default_params)


@ti.data_oriented
class VoceHardeningModel:
    PARAM_NAMES = ("sigma0", "Q_inf", "b", "edot0", "m", "alpha", "T_ref")
    REQUIRED_PARAMS = ("sigma0", "Q_inf", "b", "edot0", "m", "alpha", "T_ref")
    _PARAM_DEFAULTS: ClassVar[dict] = {}

    @classmethod
    def make_param_type(cls, ti_type=ti.f64):
        """Taichi vector type for one VoceHardeningModel parameter row."""
        return _make_param_type(cls.PARAM_NAMES, ti_type)

    @classmethod
    def make_params(cls, mapping):
        """Return a validated Voce row; requires ``edot0 > 0`` and ``b, m, alpha >= 0``."""
        row = ImmutableParamRow(cls.PARAM_NAMES, cls.REQUIRED_PARAMS, mapping, cls._PARAM_DEFAULTS)
        _require_positive("VoceHardeningModel", row, ("edot0",))
        _require_nonneg("VoceHardeningModel", row, ("b", "m", "alpha"))
        return row

    def __init__(self, params_dict, ti_type=ti.f64):
        self.float_ti = ti_type
        self.sigma0 = float(params_dict["sigma0"])
        self.Q_inf = float(params_dict["Q_inf"])
        self.b = float(params_dict["b"])
        self.edot0 = float(params_dict["edot0"])
        self.m = float(params_dict["m"])
        self.alpha = float(params_dict["alpha"])
        self.T_ref = float(params_dict["T_ref"])
        self.default_param_row = self.make_params(
            {
                "sigma0": self.sigma0,
                "Q_inf": self.Q_inf,
                "b": self.b,
                "edot0": self.edot0,
                "m": self.m,
                "alpha": self.alpha,
                "T_ref": self.T_ref,
            }
        )
        self.default_params = self.default_param_row.as_vector(ti_type)

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (self.sigma0 + self.Q_inf * (1.0 - ti.exp(-self.b * peeq)))

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        return yield_scale * (self.Q_inf * self.b * ti.exp(-self.b * peeq))

    @ti.func
    def get_H(self, edot):
        edot_ratio = ti.max(edot / self.edot0, 1e-12)
        return ti.pow(edot_ratio, self.m)

    @ti.func
    def get_dH(self, edot):
        edot_ratio_raw = edot / self.edot0
        edot_ratio = ti.max(edot_ratio_raw, 1e-12)
        return ti.select(
            edot_ratio_raw > 1e-12,
            self.m * ti.pow(edot_ratio, self.m - 1.0) / self.edot0,
            0.0,
        )

    @ti.func
    def get_Q(self, T):
        return ti.exp(-self.alpha * (T - self.T_ref))

    @ti.func
    def get_dQ(self, T):
        return -self.alpha * ti.exp(-self.alpha * (T - self.T_ref))

    @ti.func
    def eval_components_params(self, peeq, edot, T, yield_scale, params):
        # Mirrors get_R..get_dQ term for term.
        sigma0 = params[0]
        Q_inf = params[1]
        b = params[2]
        edot0 = params[3]
        m = params[4]
        alpha = params[5]
        T_ref = params[6]

        R = yield_scale * (sigma0 + Q_inf * (1.0 - ti.exp(-b * peeq)))
        dR = yield_scale * (Q_inf * b * ti.exp(-b * peeq))

        edot_ratio_raw = edot / edot0
        edot_ratio = ti.max(edot_ratio_raw, 1e-12)
        rate = ti.pow(edot_ratio, m)
        drate = ti.select(
            edot_ratio_raw > 1e-12,
            m * ti.pow(edot_ratio, m - 1.0) / edot0,
            0.0,
        )

        thermal = ti.exp(-alpha * (T - T_ref))
        dthermal = -alpha * ti.exp(-alpha * (T - T_ref))
        return R, rate, thermal, dR, drate, dthermal

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        return self.eval_components_params(peeq, edot, T, yield_scale, self.default_params)


@ti.data_oriented
class PureElastic:
    """Elastic-only plasticity carrier (``type: Elastic``): yield held at a 1e30 Pa sentinel.

    ``params_dict`` is accepted for interface symmetry and ignored.
    """

    _YIELD_SENTINEL: float = 1e30

    def __init__(self, params_dict=None, ti_type=ti.f64):
        self.float_ti = ti_type
        # No override of the sentinel: that would turn the no-op back into plasticity.
        del params_dict
        self.sigma0 = float(self._YIELD_SENTINEL)

    @ti.func
    def get_R(self, peeq, yield_scale: ti.f64 = 1.0):
        # Not scaled by ``yield_scale``: the sentinel must never shrink.
        return self.sigma0

    @ti.func
    def get_dR(self, peeq, yield_scale: ti.f64 = 1.0):
        return 0.0

    @ti.func
    def get_H(self, edot):
        return 1.0

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_Q(self, T):
        return 1.0

    @ti.func
    def get_dQ(self, T):
        return 0.0

    @ti.func
    def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
        R = self.get_R(peeq, yield_scale)
        dR = self.get_dR(peeq, yield_scale)
        rate = self.get_H(edot)
        drate = self.get_dH(edot)
        thermal = self.get_Q(T)
        dthermal = self.get_dQ(T)
        return R, rate, thermal, dR, drate, dthermal


from ..registry import register_plasticity  # noqa: E402 (deliberate late import)

register_plasticity("JohnsonCook", JohnsonCook)
register_plasticity("VoceHardening", VoceHardeningModel)  # key ≠ class name
register_plasticity("PowerLawModel", PowerLawModel)
register_plasticity("PowerLawSimp", PowerLawSimp)
register_plasticity("Elastic", PureElastic)  # key ≠ class name
