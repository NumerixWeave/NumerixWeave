"""Isotropic hardening carriers: ``PowerLawModel``, ``PowerLawSimp``, ``VoceHardeningModel``,
``PureElastic`` and the deprecated ``JohnsonCook`` alias of the generated Johnson–Cook law,
registered under their ``MODEL_TABLE`` keys.

Flow resistance is ``R(peeq) H(edot) Q(T)``; ``eval_components`` returns
``(R, H, Q, dR, dH, dQ)``. ``eval_components_params`` evaluates the same from a
runtime parameter row in ``PARAM_NAMES`` order (one compiled kernel, many rows).

Rate factors follow one rule, with ``x = edot/edot0``: the logarithmic law uses
``H = 1 + C ln(1 + x)`` and the power laws ``H = (1 + x)^m``. Each is 1 at ``edot = 0``, never
below 1, smooth for ``edot >= 0`` with a finite slope there, and tends to the classical
``1 + C ln x`` or ``x^m`` for ``x >> 1``. A factor floored at 1 below the reference rate has a
kink at ``edot = edot0`` that stalls the radial return at explicit time steps.
"""

import warnings
from typing import ClassVar

import taichi as ti

from ..generated.plasticity.johnson_cook import JohnsonCook as GeneratedJohnsonCook
from ..param_rows import ImmutableParamRow
from ..param_rows import make_param_type as _make_param_type
from ..param_rows import require_nonneg as _require_nonneg
from ..param_rows import require_positive as _require_positive


@ti.data_oriented
class JohnsonCook(GeneratedJohnsonCook):
    """Deprecated alias of the generated Johnson–Cook law ``JohnsonCookGenerated``.

    Same formulas, floors, rows and bits; only the key names differ:
    ``n -> n_JC``, ``C -> C_JC``, ``edot0 -> edot_ref``, ``m -> m_JC`` (``A, B, T_ref, T_melt``
    unchanged). Rows, palettes and errors use these alias names. Constructing one warns once
    per call site with a ``DeprecationWarning``; the registry name ``"JohnsonCook"`` keeps
    working for the deprecation window.
    """

    PARAM_NAMES: ClassVar[tuple] = ("A", "B", "n", "C", "edot0", "m", "T_ref", "T_melt")
    REQUIRED_PARAMS: ClassVar[tuple] = PARAM_NAMES
    MODEL_NAME: ClassVar[str] = "JohnsonCook"

    def __init__(self, params_dict, ti_type=ti.f64):
        warnings.warn(
            "ticonstit JohnsonCook (keys n, C, edot0, m) is deprecated; use the registered law "
            "'JohnsonCookGenerated' (ticonstit.generated.plasticity.JohnsonCook) with keys "
            "n_JC, C_JC, edot_ref, m_JC. The formulas and results are the same.",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(params_dict, ti_type)

    @property
    def n(self):
        return self.n_JC

    @property
    def C(self):
        return self.C_JC

    @property
    def edot0(self):
        return self.edot_ref

    @property
    def m(self):
        return self.m_JC


class _PowerRateFactor:
    """Power-law rate factor ``H = (1 + edot/edot0)^m`` and its slope, from ``self.edot0``, ``self.m``."""

    @ti.func
    def get_H(self, edot):
        # ti.max keeps a round-off negative rate from putting the base below 1.
        return ti.pow(1.0 + ti.max(edot, 0.0) / self.edot0, self.m)

    @ti.func
    def get_dH(self, edot):
        base = 1.0 + ti.max(edot, 0.0) / self.edot0
        return self.m * ti.pow(base, self.m - 1.0) / self.edot0


@ti.data_oriented
class PowerLawModel(_PowerRateFactor):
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

        rate_base = 1.0 + ti.max(edot, 0.0) / edot0
        rate = ti.pow(rate_base, m)
        drate = m * ti.pow(rate_base, m - 1.0) / edot0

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
class VoceHardeningModel(_PowerRateFactor):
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

        rate_base = 1.0 + ti.max(edot, 0.0) / edot0
        rate = ti.pow(rate_base, m)
        drate = m * ti.pow(rate_base, m - 1.0) / edot0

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
