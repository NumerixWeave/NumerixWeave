"""Nixon J2-J3 equivalent stress :class:`NixonCriterion` over a six-knot peeq card :class:`NixonParams`.

``a2, a3, a4, c`` interpolate linearly between peeq knots (C0; constant past the last knot);
``a1, a5, a6`` are fixed. Stress is raw tensorial Voigt ``[xx, yy, zz, xy, xz, yz]``. The
``*_frozen_segment`` methods take ``active_peeq``: ``== K`` selects the segment left of knot
``K``, a value in ``(K, K_next]`` the right one. Steps crossing a knot must be split there.
"""

from __future__ import annotations

import itertools
import warnings
from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real

import numpy as np
import taichi as ti

from .base import CRITERION_DEVICE_CONTRACT, validate_parameter_mapping

_TABLE_SIZE = 6
_SEGMENT_COUNT = _TABLE_SIZE - 1
_FIRST_KNOT_ABS_TOLERANCE = 1.0e-12
_SINGULARITY_ULPS = 64.0

# Admissibility: q = 3·cbrt(num)/cbrt(D), D = (a2² + a2·a3 + a3²)^{3/2} − c·a2·a3·(a2 + a3).
# D must stay > 0 inside every segment (nonlinear in the interpolated coefficients).
# The isotropic convexity band |c| ≤ 3√3/2 (Cazacu & Barlat 2004) only warns. Checks are
# opt-in because device-guard tests build inadmissible cards on purpose.
_CLASSICAL_C_CONVEXITY_BOUND = 1.5 * sqrt(3.0)
# D at/below this fraction of its scale counts as singular (matches the 64-ULP device guard).
_ADMISSIBILITY_DENOMINATOR_RELATIVE_TOLERANCE = 64.0 * float(np.finfo(np.float64).eps)
# D positive but within this relative margin -> warning.
_ADMISSIBILITY_DENOMINATOR_MARGIN = 1.0e-6
# ``a2^2+a2*a3+a3^2`` at/below this fraction of the segment's peak -> degenerate.
_ADMISSIBILITY_DEGENERATE_RELATIVE_TOLERANCE = 1.0e-12
# Dense samples per segment, on top of the exact stationary points.
_ADMISSIBILITY_SEGMENT_SAMPLES = 129
# Relative eigenvalue below -tol is real indefiniteness: convex cards sit near -1e-11,
# non-convex ones at -0.4..-1.0.
_ADMISSIBILITY_PSD_RELATIVE_TOLERANCE = 1.0e-6
_ADMISSIBILITY_PSD_ABSOLUTE_FLOOR = 1.0e-30
# Raw-Voigt metric G: value_grad_hess returns H_ss = G⁻¹·∂²q/∂σ_raw², so the
# symmetric Hessian whose PSD-ness is convexity is H_raw = G·H_ss.
_RAW_VOIGT_METRIC_DIAGONAL = (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)


class NixonAdmissibilityError(ValueError):
    """Raised when a Nixon card is inadmissible (guaranteed mid-sim NaN)."""


class NixonAdmissibilityWarning(UserWarning):
    """Warns that a Nixon card is marginal (near-singular or non-convex band)."""


_F64_STRESS_RELATIVE_STEP = 1.0e-5
_F64_STRESS_ABSOLUTE_STEP_MPA = 1.0e-7
_F64_PEEQ_RELATIVE_STEP = 1.0e-5
_F64_PEEQ_ABSOLUTE_STEP = 1.0e-8
_F32_STRESS_RELATIVE_STEP = 2.0e-3
_F32_STRESS_ABSOLUTE_STEP_MPA = 2.0e-5
_F32_PEEQ_RELATIVE_STEP = 5.0e-3
_F32_PEEQ_ABSOLUTE_STEP = 2.0e-5


def _validated_six_values(values, *, name: str) -> tuple[float, ...]:
    """Return one immutable six-value finite-real Nixon table row."""

    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of exactly six real values.")
    try:
        raw_values = tuple(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be an iterable of exactly six real values.") from exc
    if len(raw_values) != _TABLE_SIZE:
        raise ValueError(f"{name} must contain exactly six values, got {len(raw_values)}.")

    validated = []
    for index, value in enumerate(raw_values):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name}[{index}] must be a real number.")
        converted = float(value)
        if not isfinite(converted):
            raise ValueError(f"{name}[{index}] must be finite.")
        validated.append(converted)
    return tuple(validated)


def _validated_fixed_value(value, *, name: str) -> float:
    """Return one finite real fixed Nixon coefficient."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    converted = float(value)
    if not isfinite(converted):
        raise ValueError(f"{name} must be finite.")
    return converted


def _segment_denominator_profile(
    a2_lower: float,
    a2_upper: float,
    a3_lower: float,
    a3_upper: float,
    c_lower: float,
    c_upper: float,
) -> tuple[float, float, float, float]:
    """Return ``(t_worst, D_worst, scale_worst, g_min)`` over one segment, ``t ∈ [0, 1]``.

    ``D(t) = g^{3/2} − c·P`` with ``g`` quadratic and ``c·P`` quartic in ``t``.
    Candidates are the endpoints, a dense grid, and the real roots in ``[0, 1]`` of
    the squared stationarity condition ``2.25·g·g'² − ((c·P)')² = 0``; spurious
    roots from squaring are harmless because ``D`` is evaluated exactly.
    """

    a2 = np.poly1d([a2_upper - a2_lower, a2_lower])
    a3 = np.poly1d([a3_upper - a3_lower, a3_lower])
    c = np.poly1d([c_upper - c_lower, c_lower])
    g = a2 * a2 + a2 * a3 + a3 * a3
    product = a2 * a3 * (a2 + a3)
    c_product = c * product

    candidates = [0.0, 1.0]
    stationary = 2.25 * g * g.deriv() * g.deriv() - c_product.deriv() * c_product.deriv()
    stationary_coeffs = np.asarray(stationary.coeffs, dtype=np.float64)
    if stationary.order >= 1 and np.any(stationary_coeffs != 0.0):
        for root in np.roots(stationary):
            if abs(root.imag) <= 1.0e-9 and -1.0e-9 <= root.real <= 1.0 + 1.0e-9:
                candidates.append(min(1.0, max(0.0, float(root.real))))
    candidates.extend(
        float(value) for value in np.linspace(0.0, 1.0, _ADMISSIBILITY_SEGMENT_SAMPLES)
    )
    grid = np.unique(np.asarray(candidates, dtype=np.float64))

    g_values = g(grid)
    g_nonnegative = np.maximum(g_values, 0.0)
    g_three_halves = g_nonnegative**1.5
    c_product_values = c_product(grid)
    denominator_values = g_three_halves - c_product_values
    scale_values = g_three_halves + np.abs(c_product_values)

    worst = int(np.argmin(denominator_values))
    return (
        float(grid[worst]),
        float(denominator_values[worst]),
        float(scale_values[worst]),
        float(g_values.min()),
    )


def _knot_c_admissible_interval(a2: float, a3: float) -> tuple[float, float, float]:
    """Return the open ``c`` interval ``(c_lower, c_upper)`` where ``D > 0``, and ``P = a2·a3·(a2+a3)``."""

    g = a2 * a2 + a2 * a3 + a3 * a3
    product = a2 * a3 * (a2 + a3)
    g_three_halves = max(g, 0.0) ** 1.5
    if product > 0.0:
        return (-np.inf, g_three_halves / product, product)
    if product < 0.0:
        return (g_three_halves / product, np.inf, product)
    return (-np.inf, np.inf, product)


def _check_card_coefficient_admissibility(
    peeq_knots: tuple[float, ...],
    a2_values: tuple[float, ...],
    a3_values: tuple[float, ...],
    c_values: tuple[float, ...],
    *,
    strict: bool,
) -> None:
    """Check ``D > 0`` on every segment and warn outside the ``|c| ≤ 3√3/2`` band.

    ``strict=False`` demotes errors to :class:`NixonAdmissibilityWarning`.
    """

    def _fail(message: str) -> None:
        if strict:
            raise NixonAdmissibilityError(message)
        warnings.warn(message, NixonAdmissibilityWarning, stacklevel=3)

    for segment in range(_SEGMENT_COUNT):
        t_worst, denominator, scale, g_minimum = _segment_denominator_profile(
            a2_values[segment],
            a2_values[segment + 1],
            a3_values[segment],
            a3_values[segment + 1],
            c_values[segment],
            c_values[segment + 1],
        )
        g_peak = max(
            a2_values[segment] ** 2
            + a2_values[segment] * a3_values[segment]
            + a3_values[segment] ** 2,
            a2_values[segment + 1] ** 2
            + a2_values[segment + 1] * a3_values[segment + 1]
            + a3_values[segment + 1] ** 2,
        )
        peeq_worst = peeq_knots[segment] + t_worst * (peeq_knots[segment + 1] - peeq_knots[segment])
        a2_worst = a2_values[segment] + t_worst * (a2_values[segment + 1] - a2_values[segment])
        a3_worst = a3_values[segment] + t_worst * (a3_values[segment + 1] - a3_values[segment])
        c_worst = c_values[segment] + t_worst * (c_values[segment + 1] - c_values[segment])
        if g_minimum <= _ADMISSIBILITY_DEGENERATE_RELATIVE_TOLERANCE * max(g_peak, 1.0):
            _fail(
                f"Nixon card degenerate on segment {segment} "
                f"(peeq in [{peeq_knots[segment]:.6g}, "
                f"{peeq_knots[segment + 1]:.6g}]): the normalization base "
                f"a2^2+a2*a3+a3^2 reaches {g_minimum:.6g} near peeq="
                f"{peeq_worst:.6g} (a2={a2_worst:.6g}, a3={a3_worst:.6g}), so "
                "the equivalent stress vanishes (permanently elastic "
                "direction). Give a2, a3 a nonzero spread."
            )
            continue
        if denominator <= _ADMISSIBILITY_DENOMINATOR_RELATIVE_TOLERANCE * scale:
            interval = _knot_c_admissible_interval(a2_worst, a3_worst)
            _fail(
                f"Nixon card denominator non-positive on segment {segment} "
                f"(peeq in [{peeq_knots[segment]:.6g}, "
                f"{peeq_knots[segment + 1]:.6g}]): "
                f"denominator=(a2^2+a2*a3+a3^2)^1.5 - c*a2*a3*(a2+a3)="
                f"{denominator:.6g} at peeq={peeq_worst:.6g} "
                f"(a2={a2_worst:.6g}, a3={a3_worst:.6g}, c={c_worst:.6g}); "
                f"admissible c interval there is ({interval[0]:.6g}, "
                f"{interval[1]:.6g}). This card NaN-poisons mid-simulation."
            )
            continue
        if denominator <= _ADMISSIBILITY_DENOMINATOR_MARGIN * scale:
            warnings.warn(
                f"Nixon card denominator only marginally positive on segment "
                f"{segment}: denominator/scale="
                f"{denominator / scale:.3g} near peeq={peeq_worst:.6g} "
                f"(a2={a2_worst:.6g}, a3={a3_worst:.6g}, c={c_worst:.6g}). "
                "The card is near-singular and may NaN under small drift.",
                NixonAdmissibilityWarning,
                stacklevel=3,
            )

    for knot in range(_TABLE_SIZE):
        c_value = c_values[knot]
        if abs(c_value) > _CLASSICAL_C_CONVEXITY_BOUND * (1.0 + 1.0e-12):
            warnings.warn(
                f"Nixon card strength-differential c={c_value:.6g} at knot "
                f"{knot} (peeq={peeq_knots[knot]:.6g}) exceeds the classical "
                f"J2-J3 convexity band |c| <= 3*sqrt(3)/2="
                f"{_CLASSICAL_C_CONVEXITY_BOUND:.6g} (Cazacu & Barlat, Int. J. "
                "Plasticity 20 (2004) 2027-2045). The anisotropic surface may "
                "be non-convex; run the Hessian PSD spot-check to confirm.",
                NixonAdmissibilityWarning,
                stacklevel=3,
            )


@dataclass(frozen=True)
class NixonParams:
    """Immutable source-order six-knot Nixon coefficient card."""

    peeq_knots: tuple[float, ...]
    a2_values: tuple[float, ...]
    a3_values: tuple[float, ...]
    a4_values: tuple[float, ...]
    c_values: tuple[float, ...]
    a1: float
    a5: float
    a6: float

    def __post_init__(self) -> None:
        knots = _validated_six_values(self.peeq_knots, name="peeq_knots")
        if abs(knots[0]) > _FIRST_KNOT_ABS_TOLERANCE:
            raise ValueError(
                "The first peeq knot must be zero within absolute tolerance "
                f"{_FIRST_KNOT_ABS_TOLERANCE}."
            )
        for lower, upper in itertools.pairwise(knots):
            if not upper > lower:
                raise ValueError("peeq_knots must be strictly increasing.")
        knots = (0.0, *knots[1:])
        for lower, upper in itertools.pairwise(knots):
            if not upper > lower:
                raise ValueError("peeq_knots must be strictly increasing.")

        object.__setattr__(self, "peeq_knots", knots)
        for name in ("a2_values", "a3_values", "a4_values", "c_values"):
            object.__setattr__(
                self,
                name,
                _validated_six_values(getattr(self, name), name=name),
            )
        for name in ("a1", "a5", "a6"):
            object.__setattr__(
                self,
                name,
                _validated_fixed_value(getattr(self, name), name=name),
            )

    def check_admissibility(self, *, strict: bool = True) -> None:
        """Check denominator positivity on every segment, non-degeneracy, and the ``c`` band.

        Raises :class:`NixonAdmissibilityError` (warns if ``strict=False``). Surface
        convexity is checked separately by :meth:`NixonCriterion.check_hessian_psd`.
        """

        _check_card_coefficient_admissibility(
            self.peeq_knots,
            self.a2_values,
            self.a3_values,
            self.c_values,
            strict=strict,
        )


@dataclass(frozen=True)
class NixonCoefficients:
    """Complete coefficient value/slope state from one interpolation segment."""

    a1: float
    a2: float
    a3: float
    a4: float
    a5: float
    a6: float
    c: float
    da2_dpeeq: float
    da3_dpeeq: float
    da4_dpeeq: float
    dc_dpeeq: float

    @property
    def evolving_values(self) -> tuple[float, float, float, float]:
        """Return evolving values in source row order ``(a2, a3, a4, c)``."""

        return self.a2, self.a3, self.a4, self.c

    @property
    def evolving_slopes(self) -> tuple[float, float, float, float]:
        """Return ``d(a2, a3, a4, c)/dpeeq`` for the active segment."""

        return (
            self.da2_dpeeq,
            self.da3_dpeeq,
            self.da4_dpeeq,
            self.dc_dpeeq,
        )

    @property
    def fixed_values(self) -> tuple[float, float, float]:
        """Return the source-fixed values ``(a1, a5, a6)``."""

        return self.a1, self.a5, self.a6


def _validated_peeq(peeq) -> float:
    """Return a finite nonnegative equivalent plastic strain."""

    if isinstance(peeq, bool) or not isinstance(peeq, Real):
        raise TypeError("peeq must be a real number.")
    converted = float(peeq)
    if not isfinite(converted):
        raise ValueError("peeq must be finite.")
    if converted < 0.0:
        raise ValueError("peeq must be nonnegative.")
    return converted


def interpolate_nixon_coefficients(peeq, params: NixonParams) -> NixonCoefficients:
    """Interpolate Nixon coefficients and slopes; a knot uses its left segment, past the last knot slopes are 0."""

    if not isinstance(params, NixonParams):
        raise TypeError("params must be a NixonParams instance.")
    p = _validated_peeq(peeq)
    knots = params.peeq_knots
    rows = (params.a2_values, params.a3_values, params.a4_values, params.c_values)

    if p > knots[-1]:
        evolving = tuple(row[-1] for row in rows)
        slopes = (0.0, 0.0, 0.0, 0.0)
    else:
        upper_index = bisect_left(knots, p)
        segment = max(0, upper_index - 1)
        delta = knots[segment + 1] - knots[segment]
        slopes = tuple((row[segment + 1] - row[segment]) / delta for row in rows)
        offset = p - knots[segment]
        evolving = tuple(
            row[segment] + slope * offset for row, slope in zip(rows, slopes, strict=True)
        )

    a2, a3, a4, c = evolving
    da2_dpeeq, da3_dpeeq, da4_dpeeq, dc_dpeeq = slopes
    return NixonCoefficients(
        params.a1,
        a2,
        a3,
        a4,
        params.a5,
        params.a6,
        c,
        da2_dpeeq,
        da3_dpeeq,
        da4_dpeeq,
        dc_dpeeq,
    )


class NixonCriterion:
    """Source Nixon scalar with complete implicit derivative protocol."""

    name = "nixon_j2j3"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = True
    asymmetric = True
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT
    # Coefficients are only C0 in peeq: a return map must split a knot-crossing step.
    piecewise_peeq = True
    peeq_segment_count = _SEGMENT_COUNT

    def __init__(
        self,
        params: NixonParams,
        ti_type=ti.f64,
        *,
        validate_admissibility: bool = False,
    ):
        if not isinstance(params, NixonParams):
            raise TypeError("Nixon params must be a NixonParams instance.")
        if ti_type not in (ti.f32, ti.f64):
            raise TypeError("Nixon ti_type must be ti.f32 or ti.f64.")

        numpy_dtype = np.float32 if ti_type == ti.f32 else np.float64
        with np.errstate(over="ignore", invalid="ignore"):
            knots = np.asarray(params.peeq_knots, dtype=numpy_dtype)
            rows = tuple(
                np.asarray(values, dtype=numpy_dtype)
                for values in (
                    params.a2_values,
                    params.a3_values,
                    params.a4_values,
                    params.c_values,
                )
            )
            fixed = np.asarray((params.a1, params.a5, params.a6), dtype=numpy_dtype)
        if (
            not np.all(np.isfinite(knots))
            or not all(np.all(np.isfinite(row)) for row in rows)
            or not np.all(np.isfinite(fixed))
        ):
            raise ValueError("Nixon parameters must remain finite in the selected Taichi dtype.")
        if not np.all(np.diff(knots) > numpy_dtype(0.0)):
            raise ValueError(
                "Nixon peeq_knots must remain strictly increasing in the selected Taichi dtype."
            )

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            slopes = tuple(np.diff(row) / np.diff(knots) for row in rows)
        if not all(np.all(np.isfinite(row_slopes)) for row_slopes in slopes):
            raise ValueError(
                "Nixon coefficient slopes must remain finite in the selected Taichi dtype."
            )

        self.params = params
        self.float_ti = ti_type
        self.normalization_relative_tolerance = float(_SINGULARITY_ULPS * np.finfo(numpy_dtype).eps)
        self._peeq_knots = tuple(float(value) for value in knots)
        self._a2_values, self._a3_values, self._a4_values, self._c_values = (
            tuple(float(value) for value in row) for row in rows
        )
        self._a2_slopes, self._a3_slopes, self._a4_slopes, self._c_slopes = (
            tuple(float(value) for value in row) for row in slopes
        )
        self._a1, self._a5, self._a6 = (float(value) for value in fixed)
        # Smallest representable value above the final knot; as ``active_peeq`` it
        # selects the constant post-final branch (must be finite, else NaN-poisoned).
        last_knot = float(knots[-1])
        post_final = float(
            np.nextafter(numpy_dtype(last_knot), numpy_dtype(np.inf), dtype=numpy_dtype)
        )
        if not isfinite(post_final) or not post_final > last_knot:
            raise ValueError(
                "The Nixon final peeq knot has no representable successor in the "
                "selected Taichi dtype; the post-final coefficient branch could "
                "not be selected."
            )
        self.post_final_peeq_selector = post_final
        if ti_type == ti.f32:
            self.stress_relative_step = _F32_STRESS_RELATIVE_STEP
            self.stress_absolute_step = _F32_STRESS_ABSOLUTE_STEP_MPA
            self.peeq_relative_step = _F32_PEEQ_RELATIVE_STEP
            self.peeq_absolute_step = _F32_PEEQ_ABSOLUTE_STEP
        else:
            self.stress_relative_step = _F64_STRESS_RELATIVE_STEP
            self.stress_absolute_step = _F64_STRESS_ABSOLUTE_STEP_MPA
            self.peeq_relative_step = _F64_PEEQ_RELATIVE_STEP
            self.peeq_absolute_step = _F64_PEEQ_ABSOLUTE_STEP

        if validate_admissibility:
            self.validate_admissibility()

    def check_hessian_psd(self, *, peeq_samples=None, strict: bool = True) -> None:
        """Check that ``sym(G·H_ss)`` is PSD on representative stress states, one peeq per segment.

        Evaluated in f64. A relative eigenvalue below ``-1e-6`` raises
        :class:`NixonAdmissibilityError` (warns if ``strict=False``); NaN states are skipped.
        """

        evaluation = self if self.float_ti == ti.f64 else NixonCriterion(self.params, ti.f64)
        if peeq_samples is None:
            peeq_samples = _representative_peeq_samples(self.params.peeq_knots)
        states, labels = _representative_stress_states()
        sample_count = len(peeq_samples)
        state_count = len(labels)
        sigma_batch = np.repeat(states, sample_count, axis=0)
        peeq_batch = np.tile(np.asarray(peeq_samples, dtype=np.float64), state_count)

        q_out = np.zeros(sigma_batch.shape[0], dtype=np.float64)
        hessian_out = np.zeros((sigma_batch.shape[0], 6, 6), dtype=np.float64)
        _hessian_batch_kernel()(
            evaluation,
            np.ascontiguousarray(sigma_batch, dtype=np.float64),
            np.ascontiguousarray(peeq_batch, dtype=np.float64),
            q_out,
            hessian_out,
        )

        metric = np.asarray(_RAW_VOIGT_METRIC_DIAGONAL, dtype=np.float64)
        worst_relative = 0.0
        worst_message = ""
        for row in range(sigma_batch.shape[0]):
            hessian = hessian_out[row]
            if not (np.all(np.isfinite(hessian)) and isfinite(q_out[row])):
                continue
            raw_hessian = metric[:, None] * hessian
            symmetric = 0.5 * (raw_hessian + raw_hessian.T)
            eigenvalues = np.linalg.eigvalsh(symmetric)
            magnitude = max(float(np.abs(eigenvalues).max()), _ADMISSIBILITY_PSD_ABSOLUTE_FLOOR)
            relative = float(eigenvalues.min()) / magnitude
            if relative < -_ADMISSIBILITY_PSD_RELATIVE_TOLERANCE and relative < worst_relative:
                state_index = row // sample_count
                worst_relative = relative
                worst_message = (
                    f"Nixon card Hessian is not positive semidefinite: minimum "
                    f"eigenvalue {float(eigenvalues.min()):.6g} "
                    f"(relative {relative:.3g}) at stress state "
                    f"'{labels[state_index]}' "
                    f"sigma={np.array2string(sigma_batch[row], precision=4)} "
                    f"peeq={peeq_batch[row]:.6g}. The yield surface is "
                    "non-convex there; reduce the strength-differential c."
                )
        if worst_message:
            if strict:
                raise NixonAdmissibilityError(worst_message)
            warnings.warn(worst_message, NixonAdmissibilityWarning, stacklevel=2)

    def validate_admissibility(self, *, check_psd: bool = True, strict: bool = True) -> None:
        """Run :meth:`NixonParams.check_admissibility` and, unless ``check_psd=False``, :meth:`check_hessian_psd`."""

        self.params.check_admissibility(strict=strict)
        if check_psd:
            self.check_hessian_psd(strict=strict)

    def validate_params(self, params: dict) -> None:
        """Require no per-point parameters; the source card is constructor data."""

        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        """Return the scalar placeholder ``ti_type``: the whole card is baked at compile time."""

        return ti_type

    @ti.func
    def _interpolate_coefficients(self, peeq, active_peeq):
        """Evaluate coefficients at ``peeq`` on the segment selected by ``active_peeq``; invalid input poisons with NaN."""

        a2 = ti.cast(self._a2_values[-1], self.float_ti)
        a3 = ti.cast(self._a3_values[-1], self.float_ti)
        a4 = ti.cast(self._a4_values[-1], self.float_ti)
        c = ti.cast(self._c_values[-1], self.float_ti)
        da2_dpeeq = ti.cast(0.0, self.float_ti)
        da3_dpeeq = ti.cast(0.0, self.float_ti)
        da4_dpeeq = ti.cast(0.0, self.float_ti)
        dc_dpeeq = ti.cast(0.0, self.float_ti)

        for segment in ti.static(range(_SEGMENT_COUNT)):
            lower = ti.cast(self._peeq_knots[segment], self.float_ti)
            upper = ti.cast(self._peeq_knots[segment + 1], self.float_ti)
            active = active_peeq > lower and active_peeq <= upper
            if ti.static(segment == 0):
                active = active_peeq >= lower and active_peeq <= upper
            if active:
                da2_dpeeq = ti.cast(self._a2_slopes[segment], self.float_ti)
                da3_dpeeq = ti.cast(self._a3_slopes[segment], self.float_ti)
                da4_dpeeq = ti.cast(self._a4_slopes[segment], self.float_ti)
                dc_dpeeq = ti.cast(self._c_slopes[segment], self.float_ti)
                offset = peeq - lower
                a2 = ti.cast(self._a2_values[segment], self.float_ti)
                a2 += da2_dpeeq * offset
                a3 = ti.cast(self._a3_values[segment], self.float_ti)
                a3 += da3_dpeeq * offset
                a4 = ti.cast(self._a4_values[segment], self.float_ti)
                a4 += da4_dpeeq * offset
                c = ti.cast(self._c_values[segment], self.float_ti)
                c += dc_dpeeq * offset

        valid = not ti.math.isnan(active_peeq) and not ti.math.isinf(active_peeq)
        valid = valid and active_peeq >= ti.cast(0.0, self.float_ti)
        valid = valid and not ti.math.isnan(peeq) and not ti.math.isinf(peeq)
        poison = ti.select(
            valid,
            ti.cast(0.0, self.float_ti),
            ti.cast(ti.math.nan, self.float_ti),
        )
        return (
            ti.cast(self._a1, self.float_ti) + poison,
            a2 + poison,
            a3 + poison,
            a4 + poison,
            ti.cast(self._a5, self.float_ti) + poison,
            ti.cast(self._a6, self.float_ti) + poison,
            c + poison,
            da2_dpeeq + poison,
            da3_dpeeq + poison,
            da4_dpeeq + poison,
            dc_dpeeq + poison,
        )

    @ti.func
    def _scalar_is_finite(self, value):
        """Return whether a device scalar is neither NaN nor infinite."""

        return not ti.math.isnan(value) and not ti.math.isinf(value)

    @ti.func
    def _dual_multiply(self, lhs, lhs_derivative, rhs, rhs_derivative):
        """Multiply two source scalars and their seven-coordinate derivatives."""

        return (
            lhs * rhs,
            lhs_derivative * rhs + rhs_derivative * lhs,
        )

    @ti.func
    def _dual_square(self, value, derivative):
        """Square one source scalar and propagate its derivative."""

        return value * value, ti.cast(2.0, self.float_ti) * value * derivative

    @ti.func
    def _signed_cbrt(self, value):
        """Return a real cube root for either sign of a nonzero scalar."""

        root = ti.pow(ti.abs(value), ti.cast(1.0 / 3.0, self.float_ti))
        if value < ti.cast(0.0, self.float_ti):
            root = -root
        return root

    @ti.func
    def _source_equivalent_with_derivatives(self, sigma, peeq, active_peeq):
        """Return ``q`` and its derivatives in ``[xx, yy, zz, xy, xz, yz, peeq]`` (raw coordinates).

        A zero quadratic gives an all-zero object; any near-singular, non-positive
        or non-finite state gives an all-NaN object.
        """

        (
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            c,
            da2_dpeeq,
            da3_dpeeq,
            da4_dpeeq,
            dc_dpeeq,
        ) = self._interpolate_coefficients(peeq, active_peeq)

        zero = ti.cast(0.0, self.float_ti)
        one = ti.cast(1.0, self.float_ti)

        # f32 only: evaluate on σ/‖σ‖∞ (degree-1 homogeneity) so the squares and
        # cubes cannot overflow at Pa scale; f64 is left untouched so value/value_grad
        # stay bitwise-equal. Normal components enter only through their differences,
        # which are formed on the raw stress below and scaled afterwards.
        stress_norm = one
        prescale = one
        sigma_scaled = sigma
        if ti.static(self.float_ti == ti.f32):
            stress_norm = zero
            for coordinate in ti.static(range(6)):
                stress_norm = ti.max(stress_norm, ti.abs(sigma[coordinate]))
            prescale = ti.select(stress_norm > zero, stress_norm, one)
            sigma_scaled = sigma / prescale

        derivatives_zero = ti.Vector.zero(self.float_ti, 7)

        ds11 = derivatives_zero
        ds22 = derivatives_zero
        ds33 = derivatives_zero
        ds12 = derivatives_zero
        ds13 = derivatives_zero
        ds23 = derivatives_zero
        ds11[0] = one
        ds22[1] = one
        ds33[2] = one
        ds12[3] = one
        ds13[4] = one
        ds23[5] = one

        da2 = derivatives_zero
        da3 = derivatives_zero
        da4 = derivatives_zero
        dc = derivatives_zero
        da2[6] = da2_dpeeq
        da3[6] = da3_dpeeq
        da4[6] = da4_dpeeq
        dc[6] = dc_dpeeq

        s12 = sigma_scaled[3]
        # The source orders 23 before 13; canonical storage has 13 at [4], 23 at [5].
        s13 = sigma_scaled[4]
        s23 = sigma_scaled[5]

        # Difference first, scale second. GPU backends may turn the f32 division
        # into a multiply by 1/prescale and fuse one product into the subtraction,
        # fma(σi, r, -fl(σj·r)), which leaves a rounding residue instead of zero for
        # a hydrostatic state. A difference of two raw floats has no product to
        # fuse, so equal normal stresses always give exactly zero.
        s11_minus_s22 = sigma[0] - sigma[1]
        s11_minus_s33 = sigma[0] - sigma[2]
        s22_minus_s33 = sigma[1] - sigma[2]
        if ti.static(self.float_ti == ti.f32):
            s11_minus_s22 = s11_minus_s22 / prescale
            s11_minus_s33 = s11_minus_s33 / prescale
            s22_minus_s33 = s22_minus_s33 / prescale
        d_s11_minus_s22 = ds11 - ds22
        d_s11_minus_s33 = ds11 - ds33
        d_s22_minus_s33 = ds22 - ds33

        a3_d12, d_a3_d12 = self._dual_multiply(a3, da3, s11_minus_s22, d_s11_minus_s22)
        a2_d13, d_a2_d13 = self._dual_multiply(a2, da2, s11_minus_s33, d_s11_minus_s33)
        linear_1 = a3_d12 + a2_d13
        d_linear_1 = d_a3_d12 + d_a2_d13

        # = a2*s11 + a1*s22 - (a1+a2)*s33, written on differences so it is exactly
        # zero whenever the differences are.
        linear_2 = a2_d13 + a1 * s22_minus_s33
        d_linear_2 = d_a2_d13 + a1 * d_s22_minus_s33

        linear_3 = a3_d12 - a1 * s22_minus_s33
        d_linear_3 = d_a3_d12 - a1 * d_s22_minus_s33

        a4_s12, d_a4_s12 = self._dual_multiply(a4, da4, s12, ds12)
        a5_s13 = a5 * s13
        d_a5_s13 = a5 * ds13
        a6_s23 = a6 * s23
        d_a6_s23 = a6 * ds23
        a4_s12_squared, d_a4_s12_squared = self._dual_square(a4_s12, d_a4_s12)
        a5_s13_squared, d_a5_s13_squared = self._dual_square(a5_s13, d_a5_s13)
        a6_s23_squared, d_a6_s23_squared = self._dual_square(a6_s23, d_a6_s23)
        linear_1_squared, d_linear_1_squared = self._dual_square(linear_1, d_linear_1)
        linear_2_squared, d_linear_2_squared = self._dual_square(linear_2, d_linear_2)
        linear_3_squared, d_linear_3_squared = self._dual_square(linear_3, d_linear_3)
        eighteen = ti.cast(18.0, self.float_ti)
        quadratic = (
            eighteen * (a4_s12_squared + a5_s13_squared + a6_s23_squared)
            + linear_1_squared
            + linear_2_squared
            + linear_3_squared
        )
        d_quadratic = (
            eighteen * (d_a4_s12_squared + d_a5_s13_squared + d_a6_s23_squared)
            + d_linear_1_squared
            + d_linear_2_squared
            + d_linear_3_squared
        )

        product_456, d_product_456 = self._dual_multiply(a4_s12, d_a4_s12, a5_s13, d_a5_s13)
        product_456, d_product_456 = self._dual_multiply(
            product_456, d_product_456, a6_s23, d_a6_s23
        )
        cubic_1 = ti.cast(6.0, self.float_ti) * product_456
        d_cubic_1 = ti.cast(6.0, self.float_ti) * d_product_456

        shear_minus = a4_s12 - a5_s13
        d_shear_minus = d_a4_s12 - d_a5_s13
        shear_plus = a4_s12 + a5_s13
        d_shear_plus = d_a4_s12 + d_a5_s13
        cubic_2, d_cubic_2 = self._dual_multiply(
            shear_minus, d_shear_minus, shear_plus, d_shear_plus
        )
        cubic_2, d_cubic_2 = self._dual_multiply(cubic_2, d_cubic_2, s22_minus_s33, d_s22_minus_s33)
        cubic_2 *= a1
        d_cubic_2 *= a1

        a1_d23 = a1 * s22_minus_s33
        d_a1_d23 = a1 * d_s22_minus_s33
        a1_d23_squared, d_a1_d23_squared = self._dual_square(a1_d23, d_a1_d23)
        cubic_bracket_3 = (
            -ti.cast(9.0, self.float_ti) * a5_s13_squared
            + ti.cast(9.0, self.float_ti) * a6_s23_squared
            + a1_d23_squared
        )
        d_cubic_bracket_3 = (
            -ti.cast(9.0, self.float_ti) * d_a5_s13_squared
            + ti.cast(9.0, self.float_ti) * d_a6_s23_squared
            + d_a1_d23_squared
        )
        cubic_3, d_cubic_3 = self._dual_multiply(
            a3_d12, d_a3_d12, cubic_bracket_3, d_cubic_bracket_3
        )
        cubic_3 = -cubic_3
        d_cubic_3 = -d_cubic_3

        a3_d12_squared, d_a3_d12_squared = self._dual_square(a3_d12, d_a3_d12)
        cubic_bracket_4 = (
            ti.cast(9.0, self.float_ti) * a4_s12_squared
            + a3_d12_squared
            - ti.cast(9.0, self.float_ti) * a6_s23_squared
            - a1_d23_squared
        )
        d_cubic_bracket_4 = (
            ti.cast(9.0, self.float_ti) * d_a4_s12_squared
            + d_a3_d12_squared
            - ti.cast(9.0, self.float_ti) * d_a6_s23_squared
            - d_a1_d23_squared
        )
        cubic_4, d_cubic_4 = self._dual_multiply(a2, da2, cubic_bracket_4, d_cubic_bracket_4)
        cubic_4, d_cubic_4 = self._dual_multiply(cubic_4, d_cubic_4, s11_minus_s33, d_s11_minus_s33)

        cubic_5, d_cubic_5 = self._dual_multiply(
            a3_d12_squared,
            d_a3_d12_squared,
            s22_minus_s33,
            d_s22_minus_s33,
        )
        cubic_5 *= a1
        d_cubic_5 *= a1

        a2_d13_squared, d_a2_d13_squared = self._dual_square(a2_d13, d_a2_d13)
        cubic_6, d_cubic_6 = self._dual_multiply(
            a2_d13_squared, d_a2_d13_squared, linear_3, d_linear_3
        )
        cubic = (
            ti.cast(9.0, self.float_ti) * (cubic_1 + cubic_2)
            + cubic_3
            + cubic_4
            + cubic_5
            + cubic_6
        )
        d_cubic = (
            ti.cast(9.0, self.float_ti) * (d_cubic_1 + d_cubic_2)
            + d_cubic_3
            + d_cubic_4
            + d_cubic_5
            + d_cubic_6
        )

        a2_squared, d_a2_squared = self._dual_square(a2, da2)
        a3_squared, d_a3_squared = self._dual_square(a3, da3)
        a2_a3, d_a2_a3 = self._dual_multiply(a2, da2, a3, da3)
        normalization_base = a2_squared + a2_a3 + a3_squared
        d_normalization_base = d_a2_squared + d_a2_a3 + d_a3_squared
        normalization_product, d_normalization_product = self._dual_multiply(
            a2_a3, d_a2_a3, a2 + a3, da2 + da3
        )

        q = zero
        source_derivatives = derivatives_zero
        algebra_finite = self._scalar_is_finite(quadratic)
        algebra_finite = algebra_finite and self._scalar_is_finite(cubic)
        algebra_finite = algebra_finite and self._scalar_is_finite(normalization_base)
        algebra_finite = algebra_finite and normalization_base >= zero
        if algebra_finite and quadratic > zero:
            sqrt_quadratic = ti.sqrt(quadratic)
            quadratic_three_halves = quadratic * sqrt_quadratic
            d_quadratic_three_halves = ti.cast(1.5, self.float_ti) * sqrt_quadratic * d_quadratic
            sqrt_normalization = ti.sqrt(normalization_base)
            normalization_three_halves = normalization_base * sqrt_normalization
            d_normalization_three_halves = (
                ti.cast(1.5, self.float_ti) * sqrt_normalization * d_normalization_base
            )
            cubic_c, d_cubic_c = self._dual_multiply(cubic, d_cubic, c, dc)
            product_c, d_product_c = self._dual_multiply(
                normalization_product, d_normalization_product, c, dc
            )
            numerator_first = quadratic_three_halves / (
                ti.cast(54.0, self.float_ti) * ti.sqrt(ti.cast(2.0, self.float_ti))
            )
            numerator_second = cubic_c / ti.cast(27.0, self.float_ti)
            numerator = numerator_first - numerator_second
            d_numerator = d_quadratic_three_halves / (
                ti.cast(54.0, self.float_ti) * ti.sqrt(ti.cast(2.0, self.float_ti))
            ) - d_cubic_c / ti.cast(27.0, self.float_ti)
            denominator = normalization_three_halves - product_c
            d_denominator = d_normalization_three_halves - d_product_c
            numerator_scale = ti.abs(numerator_first) + ti.abs(numerator_second)
            denominator_scale = ti.abs(normalization_three_halves) + ti.abs(product_c)
            relative_tolerance = ti.cast(self.normalization_relative_tolerance, self.float_ti)
            algebra_finite = algebra_finite and self._scalar_is_finite(numerator)
            algebra_finite = algebra_finite and self._scalar_is_finite(denominator)
            algebra_finite = algebra_finite and self._scalar_is_finite(numerator_scale)
            algebra_finite = algebra_finite and self._scalar_is_finite(denominator_scale)
            algebra_finite = algebra_finite and numerator > (relative_tolerance * numerator_scale)
            algebra_finite = algebra_finite and denominator > (
                relative_tolerance * denominator_scale
            )
            if algebra_finite:
                numerator_root = self._signed_cbrt(numerator)
                denominator_root = self._signed_cbrt(denominator)
                q = ti.cast(3.0, self.float_ti) * numerator_root / denominator_root
                d_numerator_root = d_numerator / (
                    ti.cast(3.0, self.float_ti) * numerator_root * numerator_root
                )
                d_denominator_root = d_denominator / (
                    ti.cast(3.0, self.float_ti) * denominator_root * denominator_root
                )
                source_derivatives = (
                    ti.cast(3.0, self.float_ti)
                    * (d_numerator_root * denominator_root - d_denominator_root * numerator_root)
                    / (denominator_root * denominator_root)
                )

        algebra_finite = algebra_finite and self._scalar_is_finite(q)
        for coordinate in ti.static(range(7)):
            algebra_finite = algebra_finite and self._scalar_is_finite(
                source_derivatives[coordinate]
            )
        if not algebra_finite:
            poison = ti.cast(ti.math.nan, self.float_ti)
            q = poison
            for coordinate in ti.static(range(7)):
                source_derivatives[coordinate] = poison

        # Undo the f32 prescale: q and dq/dpeeq scale with stress; ∂q/∂σ is degree 0.
        if ti.static(self.float_ti == ti.f32):
            q = stress_norm * q
            source_derivatives[6] = stress_norm * source_derivatives[6]
        return q, source_derivatives

    @ti.func
    def peeq_segment_ceiling(self, peeq):
        """Return ``(ceiling, has_ceiling)``: the smallest knot strictly above ``peeq``.

        Past the final knot ``has_ceiling = 0`` and ``ceiling`` is
        :attr:`post_final_peeq_selector`. Freezing ``active_peeq`` at the ceiling
        selects the segment a forward step from ``peeq`` travels on, also on a knot.
        """

        ceiling = ti.cast(self.post_final_peeq_selector, self.float_ti)
        has_ceiling = 0
        for knot_index in ti.static(range(_TABLE_SIZE - 1, 0, -1)):
            knot = ti.cast(self._peeq_knots[knot_index], self.float_ti)
            if peeq < knot:
                ceiling = knot
                has_ceiling = 1
        return ceiling, has_ceiling

    def next_peeq_knot(self, peeq) -> tuple[float, bool]:
        """Host mirror of :meth:`peeq_segment_ceiling` using the dtype-rounded knots."""

        p = _validated_peeq(peeq)
        for knot in self._peeq_knots[1:]:
            if p < knot:
                return knot, True
        return self.post_final_peeq_selector, False

    def segment_index(self, active_peeq) -> int:
        """Return the segment index ``active_peeq`` selects (left segment at a knot; ``_SEGMENT_COUNT`` past the last knot)."""

        p = _validated_peeq(active_peeq)
        if p > self._peeq_knots[-1]:
            return _SEGMENT_COUNT
        for segment in range(_SEGMENT_COUNT):
            lower = self._peeq_knots[segment]
            upper = self._peeq_knots[segment + 1]
            if segment == 0:
                if lower <= p <= upper:
                    return segment
            elif lower < p <= upper:
                return segment
        return 0

    @ti.func
    def value(self, sigma, peeq, params):
        """Return source-transcribed Nixon equivalent stress ``q``."""

        return self.value_frozen_segment(sigma, peeq, peeq, params)

    @ti.func
    def value_frozen_segment(self, sigma, peeq, active_peeq, params):
        """:meth:`value` on the segment selected by ``active_peeq``."""

        q, _source_derivatives = self._source_equivalent_with_derivatives(sigma, peeq, active_peeq)
        return q

    @ti.func
    def value_grad(self, sigma, peeq, params):
        """Return ``q``, tensor gradient ``n``, and explicit ``q_p``."""

        return self.value_grad_frozen_segment(sigma, peeq, peeq, params)

    @ti.func
    def value_grad_frozen_segment(self, sigma, peeq, active_peeq, params):
        """:meth:`value_grad` on the segment selected by ``active_peeq``."""

        q, source_derivatives = self._source_equivalent_with_derivatives(sigma, peeq, active_peeq)
        normal = ti.Vector.zero(self.float_ti, 6)
        for coordinate in ti.static(range(6)):
            normal[coordinate] = source_derivatives[coordinate]
            if ti.static(coordinate >= 3):
                normal[coordinate] *= ti.cast(0.5, self.float_ti)
        q_p = source_derivatives[6]
        return q, normal, q_p

    @ti.func
    def _tensor_normal_from_source(self, source_derivatives):
        """Convert one guarded source derivative object to a tensor normal."""

        normal = ti.Vector.zero(self.float_ti, 6)
        for coordinate in ti.static(range(6)):
            normal[coordinate] = source_derivatives[coordinate]
            if ti.static(coordinate >= 3):
                normal[coordinate] *= ti.cast(0.5, self.float_ti)
        return normal

    @ti.func
    def _source_object_is_finite(self, q, source_derivatives):
        """Return whether one complete source scalar/derivative object is finite."""

        finite = self._scalar_is_finite(q)
        for coordinate in ti.static(range(7)):
            finite = finite and self._scalar_is_finite(source_derivatives[coordinate])
        return finite

    @ti.func
    def _stress_scale(self, sigma, q):
        """Return the dtype-local MPa scale for stress perturbations."""

        scale = ti.max(ti.abs(q), ti.cast(self.sigma_ref, self.float_ti))
        for coordinate in ti.static(range(6)):
            scale = ti.max(scale, ti.abs(sigma[coordinate]))
        return scale

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        """Return ``q``, ``n``, ``H_ss`` (FD, ``H_ss[:, j] = ∂n/∂σ_raw[j]``), ``q_p``, and ``n_p``.

        ``n_p`` is a central difference on the segment frozen at the base peeq, so
        at a knot it is one-sided. Any non-finite stencil point poisons all outputs.
        In f32, ``H_ss`` and ``n_p`` are projected onto the deviatoric subspace
        (see :meth:`_project_deviatoric`).
        """

        return self.value_grad_hess_frozen_segment(sigma, peeq, peeq, params)

    @ti.func
    def _project_deviatoric(self, hessian, n_p):
        """Return ``P H P`` and ``P n_p`` with ``P = I - e e^T / 3``, ``e = [1, 1, 1, 0, 0, 0]``.

        The criterion is pressure-insensitive, so exactly ``H e = 0``,
        ``e^T H = 0`` and ``e^T n_p = 0``. The f32 central differences break
        this at the 1e-5 level (rounding of the perturbed stress), and the
        consistent tangent passes ``H e`` through the bulk stiffness undamped
        (``A e = e``), amplified by about ``dlam * 3K * |H|`` (about 7 at
        ``dlam = 0.009``), into a 1e-4-level error in the normal-normal tangent
        block. The projection removes that component and leaves the deviatoric entries
        to their own FD error.
        """

        third = ti.cast(1.0 / 3.0, self.float_ti)
        for row in ti.static(range(6)):
            column_mean = (hessian[row, 0] + hessian[row, 1] + hessian[row, 2]) * third
            for column in ti.static(range(3)):
                hessian[row, column] -= column_mean
        for column in ti.static(range(6)):
            row_mean = (hessian[0, column] + hessian[1, column] + hessian[2, column]) * third
            for row in ti.static(range(3)):
                hessian[row, column] -= row_mean
        n_p_mean = (n_p[0] + n_p[1] + n_p[2]) * third
        for row in ti.static(range(3)):
            n_p[row] -= n_p_mean
        return hessian, n_p

    @ti.func
    def value_grad_hess_frozen_segment(self, sigma, peeq, active_peeq, params):
        """:meth:`value_grad_hess` with every stencil point on the segment selected by ``active_peeq``."""

        q, source_derivatives = self._source_equivalent_with_derivatives(sigma, peeq, active_peeq)
        normal = self._tensor_normal_from_source(source_derivatives)
        q_p = source_derivatives[6]
        hessian = ti.Matrix.zero(self.float_ti, 6, 6)
        n_p = ti.Vector.zero(self.float_ti, 6)
        complete_finite = self._source_object_is_finite(q, source_derivatives)

        zero = ti.cast(0.0, self.float_ti)
        if complete_finite and q != zero:
            scale = self._stress_scale(sigma, q)
            stress_relative_step = ti.cast(self.stress_relative_step, self.float_ti)
            stress_absolute_step = ti.cast(self.stress_absolute_step, self.float_ti)
            for column in ti.static(range(6)):
                h = (
                    stress_relative_step * ti.max(scale, ti.abs(sigma[column]))
                    + stress_absolute_step
                )
                sigma_plus = sigma
                sigma_plus[column] += h
                sigma_minus = sigma
                sigma_minus[column] -= h
                q_plus, source_plus = self._source_equivalent_with_derivatives(
                    sigma_plus, peeq, active_peeq
                )
                q_minus, source_minus = self._source_equivalent_with_derivatives(
                    sigma_minus, peeq, active_peeq
                )
                complete_finite = complete_finite and self._source_object_is_finite(
                    q_plus, source_plus
                )
                complete_finite = complete_finite and self._source_object_is_finite(
                    q_minus, source_minus
                )
                normal_plus = self._tensor_normal_from_source(source_plus)
                normal_minus = self._tensor_normal_from_source(source_minus)
                column_derivative = (normal_plus - normal_minus) / (h + h)
                for row in ti.static(range(6)):
                    hessian[row, column] = column_derivative[row]

            peeq_h = ti.cast(self.peeq_relative_step, self.float_ti) * ti.abs(peeq) + ti.cast(
                self.peeq_absolute_step, self.float_ti
            )
            q_plus, source_plus = self._source_equivalent_with_derivatives(
                sigma, peeq + peeq_h, active_peeq
            )
            q_minus, source_minus = self._source_equivalent_with_derivatives(
                sigma, peeq - peeq_h, active_peeq
            )
            complete_finite = complete_finite and self._source_object_is_finite(q_plus, source_plus)
            complete_finite = complete_finite and self._source_object_is_finite(
                q_minus, source_minus
            )
            normal_plus = self._tensor_normal_from_source(source_plus)
            normal_minus = self._tensor_normal_from_source(source_minus)
            n_p = (normal_plus - normal_minus) / (peeq_h + peeq_h)
            if ti.static(self.float_ti == ti.f32):
                hessian, n_p = self._project_deviatoric(hessian, n_p)

        if not complete_finite:
            poison = ti.cast(ti.math.nan, self.float_ti)
            q = poison
            q_p = poison
            for coordinate in ti.static(range(6)):
                normal[coordinate] = poison
                n_p[coordinate] = poison
            for row, column in ti.static(ti.ndrange(6, 6)):
                hessian[row, column] = poison

        return q, normal, hessian, q_p, n_p


_HESSIAN_BATCH_KERNEL = None


def _hessian_batch_kernel():
    """Return the cached f64 kernel filling ``q_out`` and raw ``H_ss`` for the PSD check.

    Annotations are assigned explicitly because ``from __future__ import
    annotations`` would stringize ``ti.template()``.
    """

    global _HESSIAN_BATCH_KERNEL
    if _HESSIAN_BATCH_KERNEL is not None:
        return _HESSIAN_BATCH_KERNEL

    def _evaluate_nixon_hessian_batch(criterion, sigma, peeq, q_out, hessian_out):
        for sample in range(sigma.shape[0]):
            state = ti.Vector.zero(ti.f64, 6)
            for coordinate in ti.static(range(6)):
                state[coordinate] = sigma[sample, coordinate]
            q, _normal, hessian, _q_p, _n_p = criterion.value_grad_hess(
                state, peeq[sample], peeq[sample]
            )
            q_out[sample] = q
            for row, column in ti.static(ti.ndrange(6, 6)):
                hessian_out[sample, row, column] = hessian[row, column]

    _evaluate_nixon_hessian_batch.__annotations__ = {
        "criterion": ti.template(),
        "sigma": ti.types.ndarray(dtype=ti.f64, ndim=2),
        "peeq": ti.types.ndarray(dtype=ti.f64, ndim=1),
        "q_out": ti.types.ndarray(dtype=ti.f64, ndim=1),
        "hessian_out": ti.types.ndarray(dtype=ti.f64, ndim=3),
    }
    _HESSIAN_BATCH_KERNEL = ti.kernel(_evaluate_nixon_hessian_batch)
    return _HESSIAN_BATCH_KERNEL


def _representative_peeq_samples(peeq_knots: tuple[float, ...]) -> tuple[float, ...]:
    """Return one interior peeq sample per interpolation segment."""

    return tuple(
        0.5 * (peeq_knots[segment] + peeq_knots[segment + 1]) for segment in range(_SEGMENT_COUNT)
    )


def _representative_stress_states(scale: float = 100.0):
    """Return ``(states, labels)``: uniaxial, signed shears, biaxial, a Lode sweep and one mixed state."""

    states: list[np.ndarray] = []
    labels: list[str] = []

    axes = ("xx", "yy", "zz")
    for axis_index, axis in enumerate(axes):
        for sign, tag in ((1.0, "tension"), (-1.0, "compression")):
            vector = np.zeros(6)
            vector[axis_index] = sign * scale
            states.append(vector)
            labels.append(f"uniaxial_{axis}_{tag}")

    shears = (("xy", 3), ("xz", 4), ("yz", 5))
    for name, slot in shears:
        for sign, tag in ((1.0, "pos"), (-1.0, "neg")):
            vector = np.zeros(6)
            vector[slot] = sign * scale
            states.append(vector)
            labels.append(f"shear_{name}_{tag}")

    biaxials = (
        ("xx+yy", (0, 1), (1.0, 1.0)),
        ("xx-yy", (0, 1), (1.0, -1.0)),
        ("yy+zz", (1, 2), (1.0, 1.0)),
        ("xx-zz", (0, 2), (1.0, -1.0)),
    )
    for name, slots, signs in biaxials:
        vector = np.zeros(6)
        for slot, sign in zip(slots, signs, strict=True):
            vector[slot] = sign * scale
        states.append(vector)
        labels.append(f"biaxial_{name}")

    for step in range(6):
        angle = -np.pi / 6.0 + step * (np.pi / 3.0) / 5.0
        deviatoric = (
            np.sqrt(2.0 / 3.0)
            * scale
            * np.array(
                [
                    np.cos(angle),
                    np.cos(angle - 2.0 * np.pi / 3.0),
                    np.cos(angle + 2.0 * np.pi / 3.0),
                ]
            )
        )
        vector = np.zeros(6)
        vector[:3] = deviatoric
        states.append(vector)
        labels.append(f"lode_{np.degrees(angle):.0f}deg")

    mixed = np.array([1.0, -0.5, -0.5, 0.3, -0.2, 0.1]) * scale
    states.append(mixed)
    labels.append("mixed_triaxial")

    return np.asarray(states, dtype=np.float64), labels


__all__ = [
    "NixonAdmissibilityError",
    "NixonAdmissibilityWarning",
    "NixonCoefficients",
    "NixonCriterion",
    "NixonParams",
    "interpolate_nixon_coefficients",
]
