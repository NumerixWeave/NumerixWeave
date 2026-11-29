"""Generalized anisotropic GTN porous potential: ``GeneralizedGTNParams``, ``GeneralizedAnisotropicGTNPotential``.

Stress is raw tensorial Voigt ``(xx, yy, zz, xy, xz, yz)`` in the material frame, metric
``G = diag(1,1,1,2,2,2)``, ``p = tr(sigma)/3`` (tension positive), ``m = (1,1,1,0,0,0)/3``.
``Phi = (q/S)^2 + 2 q1 f* cosh(3 q2 p / (2 S)) - (1 + q1^2 f*^2)`` with ``q`` from the
injected criterion; flow ``N = Phi_q n + Phi_p m`` (``Phi_p m`` at the apex ``q <= 32 eps S``).
The cosh band ``|a| <= 0.9 ln(max_float)`` is reported as ``admissible``, never clamped.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np
import taichi as ti

from ticonstit.criteria.base import validate_criterion_type

#: Palette column order; shared keys match ``GTN_Uni._GTN_PARAM_NAMES``.
GENERALIZED_GTN_PARAM_NAMES = (
    "q1",
    "q2",
    "q3",
    "fc",
    "ff",
    "xk",  # derived: (1/q1 - fc)/(ff - fc)
    "fstar_fail",  # derived default 0.9/q1 (GTN_Uni FSAFE/q1)
    "f_N_strain",
    "s_N_strain",
    "eps_N",
    "f_N_stress",
    "s_N_stress",
    "sig_N",
    "k_w",
)

#: Fixed return order of :meth:`GeneralizedAnisotropicGTNPotential.phi_partials`.
PHI_PARTIAL_NAMES = (
    "Phi",
    "Phi_q",
    "Phi_p",
    "Phi_S",
    "Phi_f",
    "Phi_qq",
    "Phi_qp",
    "Phi_qS",
    "Phi_qf",
    "Phi_pp",
    "Phi_pS",
    "Phi_pf",
    "Phi_SS",
    "Phi_Sf",
    "Phi_ff",
    "a",
    "admissible",
)

FSTAR_FAIL_DEFAULT_FACTOR = 0.9  # GTN_Uni FSAFE: fstar_fail = 0.9 / q1
Q3_RELATIVE_TOLERANCE = 1.0e-12  # |q3 - q1^2| <= 1e-12 max(1, q1^2)
COSH_BOUND_FACTOR = 0.9  # a_max = 0.9 ln(max_float)
APEX_EPS_FACTOR = 32.0  # apex when q <= 32 eps_dtype S


def _numpy_dtype(ti_type):
    if ti_type == ti.f64:
        return np.float64
    if ti_type == ti.f32:
        return np.float32
    raise TypeError("GeneralizedAnisotropicGTNPotential ti_type must be ti.f32 or ti.f64.")


def cosh_argument_bound(ti_type) -> float:
    """Cosh-argument admissibility bound ``0.9 ln(max_float)`` for ``ti_type``."""

    return COSH_BOUND_FACTOR * math.log(float(np.finfo(_numpy_dtype(ti_type)).max))


def apex_threshold_factor(ti_type) -> float:
    """Apex factor ``32 eps_dtype`` (apex when ``q <= factor * S``)."""

    return APEX_EPS_FACTOR * float(np.finfo(_numpy_dtype(ti_type)).eps)


def _finite_real(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"GeneralizedGTNParams.{name} must be a finite real number.")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"GeneralizedGTNParams.{name} must be a finite real number.")
    return converted


@dataclass(frozen=True)
class GeneralizedGTNParams:
    """Validated host parameter card of the generalized GTN family; raises ``ValueError``.

    ``q3`` must equal ``q1^2`` and is stored as exactly ``q1 * q1``; ``fstar_fail``
    defaults to ``0.9/q1``. A configured nucleation width must be > 0 even when its
    amplitude is 0 (the device forms ``f_N / (s_N sqrt(2 pi))``); a disabled channel
    may omit width/mean, stored as ``1.0`` / ``0.0``. ``sig_N`` is in stress units.
    """

    q1: float
    q2: float
    fc: float
    ff: float
    q3: float | None = None
    fstar_fail: float | None = None
    f_N_strain: float = 0.0
    s_N_strain: float | None = None
    eps_N: float | None = None
    f_N_stress: float = 0.0
    s_N_stress: float | None = None
    sig_N: float | None = None
    k_w: float = 0.0

    def __post_init__(self) -> None:
        def put(name, value):
            object.__setattr__(self, name, value)

        for name in ("q1", "q2", "fc", "ff", "f_N_strain", "f_N_stress", "k_w"):
            put(name, _finite_real(name, getattr(self, name)))
        for name in ("q3", "fstar_fail", "s_N_strain", "eps_N", "s_N_stress", "sig_N"):
            if getattr(self, name) is not None:
                put(name, _finite_real(name, getattr(self, name)))

        q1, q2, fc, ff = self.q1, self.q2, self.fc, self.ff
        if not (q1 > 0.0 and q2 >= 0.0):
            raise ValueError(f"q1 > 0 and q2 >= 0 required (got q1={q1}, q2={q2}).")
        if not (0.0 <= fc < ff < 1.0):
            raise ValueError(f"0 <= fc < ff < 1 required (got fc={fc}, ff={ff}).")
        fstar_u = 1.0 / q1
        if not fstar_u > fc:
            raise ValueError(f"1/q1 > fc required (Xk > 0) (got 1/q1={fstar_u}, fc={fc}).")

        q1_sq = q1 * q1
        if self.q3 is not None and abs(self.q3 - q1_sq) > Q3_RELATIVE_TOLERANCE * max(1.0, q1_sq):
            raise ValueError(
                f"explicit q3 must equal q1^2 within 1e-12 max(1, q1^2) "
                f"(got q3={self.q3}, q1^2={q1_sq})."
            )
        put("q3", q1_sq)

        if self.fstar_fail is None:
            default = FSTAR_FAIL_DEFAULT_FACTOR / q1
            if not default > fc:
                raise ValueError(
                    f"default fstar_fail = 0.9/q1 = {default} is not above fstar(fc) = fc = "
                    f"{fc}; fstar_fail must be configured explicitly "
                    f"(fstar(fc) < fstar_fail < 1/q1 required)."
                )
            put("fstar_fail", default)
        elif not (fc < self.fstar_fail < fstar_u):
            raise ValueError(
                f"fstar(fc) < fstar_fail < 1/q1 required "
                f"(got fstar_fail={self.fstar_fail}, fc={fc}, 1/q1={fstar_u})."
            )

        if self.f_N_strain < 0.0 or self.f_N_stress < 0.0:
            raise ValueError(
                "nucleation amplitudes must be nonnegative "
                f"(got f_N_strain={self.f_N_strain}, f_N_stress={self.f_N_stress})."
            )
        for amp, width, mean in (
            ("f_N_strain", "s_N_strain", "eps_N"),
            ("f_N_stress", "s_N_stress", "sig_N"),
        ):
            if getattr(self, width) is not None and not getattr(self, width) > 0.0:
                raise ValueError(
                    f"{width} > 0 required for a configured width, also when {amp} = 0 "
                    f"(got {width}={getattr(self, width)})."
                )
            enabled = getattr(self, amp) > 0.0
            if enabled:
                if getattr(self, width) is None:
                    raise ValueError(f"{width} > 0 required when {amp} > 0.")
                if getattr(self, mean) is None:
                    raise ValueError(f"{mean} must be configured (finite) when {amp} > 0.")
            if getattr(self, width) is None:
                put(width, 1.0)
            if getattr(self, mean) is None:
                put(mean, 0.0)

        if self.k_w < 0.0:
            raise ValueError(f"k_w >= 0 required (got k_w={self.k_w}).")

    @property
    def fstar_u(self) -> float:
        """Coalescence endpoint ``1/q1``."""

        return 1.0 / self.q1

    @property
    def xk(self) -> float:
        """Accelerated-coalescence slope ``(1/q1 - fc)/(ff - fc) > 0``."""

        return (self.fstar_u - self.fc) / (self.ff - self.fc)

    def row(self) -> tuple[float, ...]:
        """Palette row in :data:`GENERALIZED_GTN_PARAM_NAMES` order (derived ``xk`` included)."""

        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values["xk"] = self.xk
        return tuple(float(values[name]) for name in GENERALIZED_GTN_PARAM_NAMES)

    @classmethod
    def from_mapping(cls, mapping: Mapping) -> "GeneralizedGTNParams":
        """Build from a mapping; unknown keys (including the derived ``xk``) are rejected."""

        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(mapping) - allowed)
        if unknown:
            raise ValueError(f"GeneralizedGTNParams: unknown keys {unknown}.")
        return cls(**dict(mapping))


@ti.data_oriented
class GeneralizedAnisotropicGTNPotential:
    """Criterion-enabled porous GTN potential and its flow derivatives (device ``@ti.func`` API).

    Args:
        criterion: registered material-frame criterion; must be pressure-insensitive,
            degree-one homogeneous, associative, and carry ``ti_type`` if it declares
            ``float_ti``. Evaluated via ``value_grad_hess -> (q, n, Hn, q_alpha, n_alpha)``,
            ``n`` the tensor gradient and ``Hn[:, j] = dn/dsigma_j`` (raw, unsymmetrized).
        params: baked as compile-time scalars; ``*_p`` variants take ``(q1, q2, fc, xk)``.

    Baked constants are exact only when ``default_fp`` is at least as wide as ``ti_type``.
    """

    def __init__(self, criterion, params, ti_type=ti.f64):
        _numpy_dtype(ti_type)
        if not isinstance(params, GeneralizedGTNParams):
            raise TypeError("params must be a GeneralizedGTNParams instance.")
        if criterion is None:
            raise ValueError("GeneralizedAnisotropicGTNPotential requires a criterion component.")
        validate_criterion_type(type(criterion))
        if criterion.pressure_insensitive is not True:
            raise ValueError("The generalized GTN criterion must be pressure-insensitive.")
        if criterion.homogeneous_degree != 1:
            raise ValueError("The generalized GTN criterion must be homogeneous of degree one.")
        if criterion.associative is not True:
            raise ValueError("The generalized GTN potential requires an associative criterion.")
        criterion_dtype = getattr(criterion, "float_ti", None)
        if criterion_dtype is None and ti_type != ti.f64:
            # Bare-literal criterion code is typed by default_fp and would leak f64 into f32.
            raise ValueError(
                "criterion declares no float_ti (its device code is not dtype-generic); "
                f"only ti.f64 is supported for it, got {ti_type}."
            )
        if criterion_dtype is not None and criterion_dtype != ti_type:
            raise ValueError(
                f"criterion dtype {criterion_dtype} does not match potential dtype {ti_type}."
            )
        squared_form = getattr(criterion, "squared_form", False)
        if type(squared_form) is not bool:
            raise TypeError("criterion trait squared_form must be bool.")
        if squared_form:
            # The squared-form apex rule needs a (g2, H2) criterion method that does not exist.
            raise NotImplementedError(
                "squared_form=True criteria are not supported by the generalized GTN "
                "potential: the squared-form apex rule has no device method yet."
            )

        self.criterion = criterion
        self.params = params
        self.float_ti = ti_type
        self.squared_form = squared_form
        self.q1 = params.q1
        self.q2 = params.q2
        self.fc = params.fc
        self.ff = params.ff
        self.xk = params.xk
        self.fstar_fail = params.fstar_fail
        self.cosh_arg_max = cosh_argument_bound(ti_type)
        self.apex_factor = apex_threshold_factor(ti_type)

    @ti.func
    def fstar_p(self, f, fc, xk):
        """Effective porosity and slope with explicit ``(fc, xk)``; strict ``f > fc``, uncapped."""

        one = ti.cast(1.0, self.float_ti)
        live = f > fc
        return ti.select(live, fc + xk * (f - fc), f), ti.select(live, xk, one)

    @ti.func
    def fstar(self, f):
        """``(fstar(f), dfstar/df)``; a live candidate above ``ff`` is not capped."""

        return self.fstar_p(f, ti.cast(self.fc, self.float_ti), ti.cast(self.xk, self.float_ti))

    @ti.func
    def _cosh_sinh(self, a):
        two = ti.cast(2.0, self.float_ti)
        e_pos = ti.exp(a)
        e_neg = ti.exp(-a)
        return (e_pos + e_neg) / two, (e_pos - e_neg) / two

    @ti.func
    def _cosh_argument(self, p, S, q2):
        two = ti.cast(2.0, self.float_ti)
        c3 = ti.cast(3.0, self.float_ti)
        return c3 * q2 * p / (two * S)

    @ti.func
    def _phi_from(self, q, S, fs, ch, q1):
        """``Phi`` with the cosh term selected to exactly zero at ``fstar = 0`` (no inf/NaN leak)."""

        zero = ti.cast(0.0, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        cosh_term = ti.select(fs != zero, two * q1 * fs * ch, zero)
        q_over_s = q / S
        return q_over_s * q_over_s + cosh_term - (one + q1 * q1 * fs * fs)

    @ti.func
    def _admissible(self, fs, a):
        zero = ti.cast(0.0, self.float_ti)
        bound = ti.cast(self.cosh_arg_max, self.float_ti)
        outside = (fs != zero) and (ti.abs(a) > bound)
        return ti.select(outside, 0, 1)

    @ti.func
    def phi_p(self, q, p, S, f, q1, q2, fc, xk):
        """Palette ``Phi(q, p, S, f)`` with explicit ``(q1, q2, fc, xk)``."""

        fs, _dfs = self.fstar_p(f, fc, xk)
        a = self._cosh_argument(p, S, q2)
        ch, _sh = self._cosh_sinh(a)
        return self._phi_from(q, S, fs, ch, q1)

    @ti.func
    def phi(self, q, p, S, f):
        """GTN potential ``Phi(q, p, S, f)`` with ``q3 = q1^2``."""

        return self.phi_p(
            q,
            p,
            S,
            f,
            ti.cast(self.q1, self.float_ti),
            ti.cast(self.q2, self.float_ti),
            ti.cast(self.fc, self.float_ti),
            ti.cast(self.xk, self.float_ti),
        )

    @ti.func
    def phi_partials_p(self, q, p, S, f, q1, q2, fc, xk):
        """Palette variant of :meth:`phi_partials`."""

        zero = ti.cast(0.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        c3 = ti.cast(3.0, self.float_ti)
        c4 = ti.cast(4.0, self.float_ti)
        c4p5 = ti.cast(4.5, self.float_ti)
        c6 = ti.cast(6.0, self.float_ti)

        fs, dfs = self.fstar_p(f, fc, xk)
        a = self._cosh_argument(p, S, q2)
        ch, sh = self._cosh_sinh(a)
        live = fs != zero
        fch = ti.select(live, fs * ch, zero)
        fsh = ti.select(live, fs * sh, zero)
        s2 = S * S
        s3 = s2 * S
        s4 = s2 * s2

        phi = self._phi_from(q, S, fs, ch, q1)
        phi_q = two * q / s2
        phi_p = c3 * q1 * q2 * fsh / S
        phi_s = -two * q * q / s3 - two * q1 * a * fsh / S
        phi_f = (two * q1 * ch - two * q1 * q1 * fs) * dfs
        phi_qq = two / s2
        phi_qp = zero
        phi_qs = -c4 * q / s3
        phi_qf = zero
        phi_pp = c4p5 * q1 * q2 * q2 * fch / s2
        phi_ps = -c3 * q1 * q2 * (a * fch + fsh) / s2
        phi_pf = c3 * q1 * q2 * dfs * sh / S
        phi_ss = c6 * q * q / s4 + two * q1 * (a * a * fch + two * a * fsh) / s2
        phi_sf = -two * q1 * dfs * a * sh / S
        phi_ff = -two * q1 * q1 * dfs * dfs
        admissible = self._admissible(fs, a)
        return (
            phi,
            phi_q,
            phi_p,
            phi_s,
            phi_f,
            phi_qq,
            phi_qp,
            phi_qs,
            phi_qf,
            phi_pp,
            phi_ps,
            phi_pf,
            phi_ss,
            phi_sf,
            phi_ff,
            a,
            admissible,
        )

    @ti.func
    def phi_partials(self, q, p, S, f):
        """All first and second partials, in :data:`PHI_PARTIAL_NAMES` order.

        ``admissible`` is an ``i32`` cosh-band flag. The ``f*'``-weighted partials use
        the true cosh/sinh and may be ``inf`` at ``fstar = 0``: callers must test finiteness.
        """

        return self.phi_partials_p(
            q,
            p,
            S,
            f,
            ti.cast(self.q1, self.float_ti),
            ti.cast(self.q2, self.float_ti),
            ti.cast(self.fc, self.float_ti),
            ti.cast(self.xk, self.float_ti),
        )

    @ti.func
    def pressure(self, sigma):
        """Mean stress ``p = tr(sigma)/3 = m^T sigma`` (tension positive)."""

        return (sigma[0] + sigma[1] + sigma[2]) / ti.cast(3.0, self.float_ti)

    @ti.func
    def mean_direction(self):
        """``m = (1, 1, 1, 0, 0, 0)/3`` so that ``dp/dsigma_raw = m^T``."""

        third = ti.cast(1.0, self.float_ti) / ti.cast(3.0, self.float_ti)
        m = ti.Vector.zero(self.float_ti, 6)
        for i in ti.static(range(3)):
            m[i] = third
        return m

    @ti.func
    def value_p(self, sigma, alpha, S, f, crit_params, q1, q2, fc, xk):
        """Palette variant of :meth:`value`."""

        q, n, hn, q_alpha, n_alpha = self.criterion.value_grad_hess(sigma, alpha, crit_params)
        p = self.pressure(sigma)
        fs, _dfs = self.fstar_p(f, fc, xk)
        a = self._cosh_argument(p, S, q2)
        ch, _sh = self._cosh_sinh(a)
        phi = self._phi_from(q, S, fs, ch, q1)
        return phi, q, n, hn, q_alpha, n_alpha, p, self._admissible(fs, a)

    @ti.func
    def value(self, sigma, alpha, S, f, crit_params):
        """``(Phi, q, n, Hn, q_alpha, n_alpha, p, admissible)`` from one criterion call."""

        return self.value_p(
            sigma,
            alpha,
            S,
            f,
            crit_params,
            ti.cast(self.q1, self.float_ti),
            ti.cast(self.q2, self.float_ti),
            ti.cast(self.fc, self.float_ti),
            ti.cast(self.xk, self.float_ti),
        )

    @ti.func
    def _mean_scaled(self, c):
        """``c m`` with the shear slots set to exact zeros (never ``inf * 0``)."""

        third = ti.cast(1.0, self.float_ti) / ti.cast(3.0, self.float_ti)
        v = ti.Vector.zero(self.float_ti, 6)
        for i in ti.static(range(3)):
            v[i] = c * third
        return v

    @ti.func
    def _mean_outer_scaled(self, c):
        """``c m m^T`` with every shear row/column set to exact zeros."""

        third = ti.cast(1.0, self.float_ti) / ti.cast(3.0, self.float_ti)
        out = ti.Matrix.zero(self.float_ti, 6, 6)
        for i in ti.static(range(3)):
            for j in ti.static(range(3)):
                out[i, j] = c * third * third
        return out

    @ti.func
    def _is_apex(self, q, S):
        apex = 0
        if q <= ti.cast(self.apex_factor, self.float_ti) * S:
            apex = 1
        return apex

    @ti.func
    def flow_terms_p(self, q, n, hn, q_alpha, n_alpha, p, S, f, q1, q2, fc, xk):
        """Palette variant of :meth:`flow_terms`."""

        partials = self.phi_partials_p(q, p, S, f, q1, q2, fc, xk)
        (
            _phi,
            phi_q,
            phi_p,
            _phi_s,
            _phi_f,
            phi_qq,
            _phi_qp,
            phi_qs,
            _phi_qf,
            phi_pp,
            phi_ps,
            phi_pf,
            _phi_ss,
            _phi_sf,
            _phi_ff,
            _a,
            admissible,
        ) = partials
        two = ti.cast(2.0, self.float_ti)
        n_metric = n
        for i in ti.static(range(3, 6)):
            n_metric[i] = two * n[i]

        apex = self._is_apex(q, S)
        flow = self._mean_scaled(phi_p)
        flow_sigma = self._mean_outer_scaled(phi_pp)
        flow_alpha = ti.Vector.zero(self.float_ti, 6)
        flow_s = self._mean_scaled(phi_ps)
        flow_f = self._mean_scaled(phi_pf)  # Phi_qf = 0
        if apex == 0:
            flow += phi_q * n
            # Raw columns: dn/dsigma_j = Hn[:, j], dq/dsigma_j = (G n)_j; not symmetrized.
            flow_sigma += phi_q * hn + phi_qq * n.outer_product(n_metric)
            flow_alpha = phi_q * n_alpha + phi_qq * q_alpha * n
            flow_s += phi_qs * n
        return flow, flow_sigma, flow_alpha, flow_s, flow_f, apex, admissible, partials

    @ti.func
    def flow_terms(self, q, n, hn, q_alpha, n_alpha, p, S, f):
        """``(N, N_sigma, N_alpha, N_S, N_f, apex, admissible, partials)`` from caller-evaluated criterion outputs.

        ``partials`` is the :data:`PHI_PARTIAL_NAMES` tuple, so callers need no second ``exp`` pair.
        """

        return self.flow_terms_p(
            q,
            n,
            hn,
            q_alpha,
            n_alpha,
            p,
            S,
            f,
            ti.cast(self.q1, self.float_ti),
            ti.cast(self.q2, self.float_ti),
            ti.cast(self.fc, self.float_ti),
            ti.cast(self.xk, self.float_ti),
        )

    @ti.func
    def flow_derivatives_p(self, sigma, alpha, S, f, crit_params, q1, q2, fc, xk):
        """Palette variant of :meth:`flow_derivatives`."""

        q, n, hn, q_alpha, n_alpha = self.criterion.value_grad_hess(sigma, alpha, crit_params)
        p = self.pressure(sigma)
        flow, flow_sigma, flow_alpha, flow_s, flow_f, apex, admissible, _partials = (
            self.flow_terms_p(q, n, hn, q_alpha, n_alpha, p, S, f, q1, q2, fc, xk)
        )
        return flow, flow_sigma, flow_alpha, flow_s, flow_f, apex, admissible

    @ti.func
    def flow_derivatives(self, sigma, alpha, S, f, crit_params):
        """``(N, N_sigma, N_alpha, N_S, N_f, apex, admissible)`` at a stress state.

        ``N_sigma[i, j] = dN_i/dsigma_raw_j`` (``G N_sigma`` is symmetric). ``apex = 1``
        means the n-free apex rule was used and the tangent is not valid.
        """

        return self.flow_derivatives_p(
            sigma,
            alpha,
            S,
            f,
            crit_params,
            ti.cast(self.q1, self.float_ti),
            ti.cast(self.q2, self.float_ti),
            ti.cast(self.fc, self.float_ti),
            ti.cast(self.xk, self.float_ti),
        )

    @ti.func
    def flow_direction_terms_p(self, q, n, p, S, f, q1, q2, fc, xk):
        """Palette variant of :meth:`flow_direction_terms`."""

        fs, _dfs = self.fstar_p(f, fc, xk)
        a = self._cosh_argument(p, S, q2)
        _ch, sh = self._cosh_sinh(a)
        zero = ti.cast(0.0, self.float_ti)
        two = ti.cast(2.0, self.float_ti)
        c3 = ti.cast(3.0, self.float_ti)
        fsh = ti.select(fs != zero, fs * sh, zero)
        phi_q = two * q / (S * S)
        phi_p = c3 * q1 * q2 * fsh / S
        apex = self._is_apex(q, S)
        flow = self._mean_scaled(phi_p)
        if apex == 0:
            flow += phi_q * n
        return flow, apex, self._admissible(fs, a)

    @ti.func
    def flow_direction_terms(self, q, n, p, S, f):
        """``(N, apex, admissible)`` from ``(q, n, p)`` alone (no Hessian)."""

        return self.flow_direction_terms_p(
            q,
            n,
            p,
            S,
            f,
            ti.cast(self.q1, self.float_ti),
            ti.cast(self.q2, self.float_ti),
            ti.cast(self.fc, self.float_ti),
            ti.cast(self.xk, self.float_ti),
        )

    @ti.func
    def flow_direction_p(self, sigma, alpha, S, f, crit_params, q1, q2, fc, xk):
        """Palette variant of :meth:`flow_direction`."""

        q, n, _q_alpha = self.criterion.value_grad(sigma, alpha, crit_params)
        p = self.pressure(sigma)
        return self.flow_direction_terms_p(q, n, p, S, f, q1, q2, fc, xk)

    @ti.func
    def flow_direction(self, sigma, alpha, S, f, crit_params):
        """``(N, apex, admissible)`` with ``N = Phi_q n + Phi_p m`` (``Phi_p m`` at the apex)."""

        return self.flow_direction_p(
            sigma,
            alpha,
            S,
            f,
            crit_params,
            ti.cast(self.q1, self.float_ti),
            ti.cast(self.q2, self.float_ti),
            ti.cast(self.fc, self.float_ti),
            ti.cast(self.xk, self.float_ti),
        )


__all__ = [
    "APEX_EPS_FACTOR",
    "COSH_BOUND_FACTOR",
    "FSTAR_FAIL_DEFAULT_FACTOR",
    "GENERALIZED_GTN_PARAM_NAMES",
    "PHI_PARTIAL_NAMES",
    "Q3_RELATIVE_TOLERANCE",
    "GeneralizedAnisotropicGTNPotential",
    "GeneralizedGTNParams",
    "apex_threshold_factor",
    "cosh_argument_bound",
]
