"""Yld2011-27p criterion :class:`Yld2011Criterion` in raw tensorial material coordinates.

The 27 coefficients are three groups in order ``(12, 13, 21, 23, 31, 32, 44, 55, 66)``;
stress is ``[xx, yy, zz, xy, xz, yz]``. Derivative backends: ``source_numeric`` and the
analytic-gradient hybrid; near repeated eigenvalues the source FD path is used. The device
methods read the exponent and the coefficients from ``params``, the vector ``(exponent, 27
coefficients)`` (the ``yld2011_27p`` row of ``CRITERION_PARAM_SCHEMAS``); the source
normalization is derived from that exponent on the device, so a new row reuses the
compiled kernel.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
import taichi as ti

from ..utils.exact_zero import exact_zero_like
from .base import CRITERION_DEVICE_CONTRACT, validate_parameter_mapping
from .numerical import stress_scale
from .yld_common import (
    default_eigenvalue_gap_tolerance,
    make_stress_transformation,
    stress_transformation_from_coefficients,
    transformed_spectral_state,
    validate_eigenvalue_gap_tolerance,
)

_COEFFICIENT_COUNT = 27
_CRITERION_NAME = "yld2011_27p"
_F64_RELATIVE_STEP = 1.0e-5
_F64_ABSOLUTE_STEP_MPA = 1.0e-7
_F32_RELATIVE_STEP = 2.0e-3
_F32_ABSOLUTE_STEP_MPA = 2.0e-5
_SOURCE_NUMERIC_BACKEND = "source_numeric"
# ``analytic_grad_numeric_hess`` (Yld2004 spelling) and ``source_analytic`` select
# the same analytic-gradient + numeric-Hessian path.
_ANALYTIC_GRAD_NUMERIC_HESS_BACKEND = "analytic_grad_numeric_hess"
_SOURCE_ANALYTIC_BACKEND = "source_analytic"
_DERIVATIVE_BACKENDS = (
    _SOURCE_NUMERIC_BACKEND,
    _ANALYTIC_GRAD_NUMERIC_HESS_BACKEND,
    _SOURCE_ANALYTIC_BACKEND,
)


def _validated_exponent(exponent) -> float:
    """Return a finite real Yld exponent strictly greater than one."""

    if isinstance(exponent, bool) or not isinstance(exponent, Real):
        raise TypeError("Yld2011 exponent must be a real number.")
    converted = float(exponent)
    if not isfinite(converted) or converted <= 1.0:
        raise ValueError("Yld2011 exponent must be finite and greater than one.")
    return converted


def _validated_coefficients(coefficients) -> tuple[float, ...]:
    """Return exactly 27 finite source-ordered coefficients."""

    if isinstance(coefficients, (str, bytes)):
        raise TypeError("Yld2011 coefficients must be an iterable of exactly 27 real numbers.")
    try:
        values = tuple(coefficients)
    except TypeError as exc:
        raise TypeError(
            "Yld2011 coefficients must be an iterable of exactly 27 real numbers."
        ) from exc
    if len(values) != _COEFFICIENT_COUNT:
        raise ValueError(f"Yld2011 coefficients must contain exactly 27 values, got {len(values)}.")

    validated = []
    for index, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"Yld2011 coefficient {index} must be real.")
        converted = float(value)
        if not isfinite(converted):
            raise ValueError(f"Yld2011 coefficient {index} must be finite.")
        validated.append(converted)
    return tuple(validated)


def _source_normalization(exponent, numpy_dtype) -> float:
    """Return source normalization K represented in the target dtype."""

    bases = np.asarray((4.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0), dtype=numpy_dtype)
    weights = np.asarray((1.0, 5.0, 6.0), dtype=numpy_dtype)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        powers = np.power(bases, exponent)
        normalization = np.sum(weights * powers, dtype=numpy_dtype)
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError(
            "Yld2011 scalar normalization must remain finite and positive when "
            f"represented as {np.dtype(numpy_dtype).name}."
        )
    return float(normalization)


@dataclass(frozen=True)
class Yld2011Params:
    """Immutable source-order host parameters for Yld2011-27p."""

    exponent: float
    coefficients: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "exponent", _validated_exponent(self.exponent))
        object.__setattr__(self, "coefficients", _validated_coefficients(self.coefficients))


def _validate_for_dtype(params, ti_type) -> None:
    """Reject an exponent or coefficient that is inadmissible once narrowed to ``ti_type``."""

    numpy_dtype = np.float32 if ti_type == ti.f32 else np.float64
    with np.errstate(over="ignore", invalid="ignore"):
        narrowed_exponent = numpy_dtype(params.exponent)
    if not np.isfinite(narrowed_exponent):
        raise ValueError(
            f"Yld2011 exponent must remain finite when represented as {np.dtype(numpy_dtype).name}."
        )
    if not (narrowed_exponent > 1.0):
        raise ValueError(
            "Yld2011 exponent must remain strictly greater than 1 when "
            f"narrowed to {np.dtype(numpy_dtype).name} (host exponent "
            f"{params.exponent!r} becomes {float(narrowed_exponent)!r}); "
            "an ``a == 1`` criterion is non-smooth. Use f64 or increase "
            "the exponent margin."
        )
    make_stress_transformation(params.coefficients[0:9], dtype=numpy_dtype)
    make_stress_transformation(params.coefficients[9:18], dtype=numpy_dtype)
    make_stress_transformation(params.coefficients[18:27], dtype=numpy_dtype)
    _source_normalization(narrowed_exponent, numpy_dtype)


def _params_from_row(row):
    """``Yld2011Params`` from a schema-named mapping, a sequence or ``Yld2011Params``."""

    if isinstance(row, Yld2011Params):
        return row
    if isinstance(row, Mapping):
        from ..constitutive_palette import criterion_param_schema

        names = criterion_param_schema(_CRITERION_NAME).param_names
        values = [row[name] for name in names]
    else:
        values = list(row)
    if len(values) != 1 + _COEFFICIENT_COUNT:
        raise ValueError(
            f"Yld2011 parameter row must hold {1 + _COEFFICIENT_COUNT} values "
            f"(exponent, 27 coefficients), got {len(values)}."
        )
    return Yld2011Params(values[0], tuple(values[1:]))


class Yld2011Criterion:
    """Material-frame Yld2011-27p criterion.

    See lesson L374 (the f32-narrowed exponent must stay > 1).
    """

    name = "yld2011_27p"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    # Default chosen on CPU benchmarks only; no GPU backend compiles a Yld kernel yet.
    derivative_backend = _SOURCE_ANALYTIC_BACKEND
    device_contract = CRITERION_DEVICE_CONTRACT

    def __init__(
        self,
        params: Yld2011Params,
        ti_type=ti.f64,
        derivative_backend: str = _SOURCE_ANALYTIC_BACKEND,
        eigenvalue_gap_tolerance: float | None = None,
    ):
        if not isinstance(params, Yld2011Params):
            raise TypeError("Yld2011 params must be a Yld2011Params instance.")
        if ti_type not in (ti.f32, ti.f64):
            raise TypeError("Yld2011 ti_type must be ti.f32 or ti.f64.")
        if derivative_backend not in _DERIVATIVE_BACKENDS:
            supported = ", ".join(_DERIVATIVE_BACKENDS)
            raise ValueError(
                f"Unsupported Yld2011 derivative backend {derivative_backend!r}; "
                f"expected one of: {supported}."
            )
        _validate_for_dtype(params, ti_type)

        self.params = params
        self.float_ti = ti_type
        self.derivative_backend = derivative_backend
        # Default sqrt(eps) of the dtype, so the degeneracy switch scales with precision.
        if eigenvalue_gap_tolerance is None:
            eigenvalue_gap_tolerance = default_eigenvalue_gap_tolerance(ti_type)
        self.eigenvalue_gap_tolerance = validate_eigenvalue_gap_tolerance(eigenvalue_gap_tolerance)
        if ti_type == ti.f32:
            self.stress_relative_step = _F32_RELATIVE_STEP
            self.stress_absolute_step = _F32_ABSOLUTE_STEP_MPA
        else:
            self.stress_relative_step = _F64_RELATIVE_STEP
            self.stress_absolute_step = _F64_ABSOLUTE_STEP_MPA

    @property
    def param_row(self) -> tuple[float, ...]:
        """Host parameter row ``(exponent, 27 coefficients)`` of the constructor card."""

        return (self.params.exponent, *self.params.coefficients)

    def encode_palette_row(self, row):
        """Validated parameter row from a schema-named mapping, a sequence or ``Yld2011Params``.

        A mapping uses the ``yld2011_27p`` names of ``CRITERION_PARAM_SCHEMAS``; a
        sequence is ``(exponent, 27 coefficients)`` in source order.
        """

        params = _params_from_row(row)
        _validate_for_dtype(params, self.float_ti)
        return [params.exponent, *params.coefficients]

    @ti.func
    def _transformation(self, params, group: ti.template()):
        """Return transformation ``group`` built from the parameter row."""

        return stress_transformation_from_coefficients(params, 1 + 9 * group, self.float_ti)

    @ti.func
    def _exponent(self, params):
        return ti.cast(params[0], self.float_ti)

    @ti.func
    def _normalization(self, exponent):
        """Source normalization ``K = (4/3)^a + 5 (2/3)^a + 6 (1/3)^a`` of the row's exponent.

        Same terms and summation order as the host check :func:`_source_normalization`.
        """

        return (
            ti.pow(ti.cast(4.0 / 3.0, self.float_ti), exponent)
            + ti.cast(5.0, self.float_ti) * ti.pow(ti.cast(2.0 / 3.0, self.float_ti), exponent)
        ) + ti.cast(6.0, self.float_ti) * ti.pow(ti.cast(1.0 / 3.0, self.float_ti), exponent)

    def validate_params(self, params: dict) -> None:
        """Require no named per-point parameters; the row travels as ``params``."""

        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        """Vector ``(exponent, 27 coefficients)`` read by the device methods."""

        return ti.types.vector(1 + _COEFFICIENT_COUNT, ti_type)

    @ti.func
    def _scalar_is_finite(self, value):
        """Return whether a device scalar is neither NaN nor infinite."""

        return not ti.math.isnan(value) and not ti.math.isinf(value)

    @ti.func
    def _stress_is_finite(self, sigma):
        """Return whether every raw stress coordinate is finite."""

        finite = True
        for coordinate in ti.static(range(6)):
            finite = finite and self._scalar_is_finite(sigma[coordinate])
        return finite

    @ti.func
    def _vector_is_finite(self, vector):
        """Return whether every coordinate of a six-vector is finite."""

        finite = True
        for coordinate in ti.static(range(6)):
            finite = finite and self._scalar_is_finite(vector[coordinate])
        return finite

    @ti.func
    def _stress_poison(self, sigma):
        """Return zero for finite stress and NaN otherwise, without branching."""

        return ti.select(
            self._stress_is_finite(sigma),
            ti.cast(0.0, self.float_ti),
            ti.cast(ti.math.nan, self.float_ti),
        )

    @ti.func
    def _equivalent_stress(self, sigma, params):
        """Return the source-normalized scalar for finite material stress."""

        _transformed_1, first, _gap_1, first_active = transformed_spectral_state(
            sigma, self._transformation(params, 0), self.float_ti
        )
        _transformed_2, second, _gap_2, second_active = transformed_spectral_state(
            sigma, self._transformation(params, 1), self.float_ti
        )
        _transformed_3, third, _gap_3, third_active = transformed_spectral_state(
            sigma, self._transformation(params, 2), self.float_ti
        )
        q = exact_zero_like(first[0])
        if first_active or second_active or third_active:
            # Factor out the largest magnitude so every ti.pow argument is in [0, 1];
            # otherwise the sum overflows f32 at Pa stress scales.
            exponent = self._exponent(params)
            magnitude = q
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    magnitude = ti.max(magnitude, ti.abs(first[i] + second[j]))
                magnitude = ti.max(magnitude, ti.abs(third[i]))
            if magnitude > ti.cast(0.0, self.float_ti):
                power_sum = q
                for i in ti.static(range(3)):
                    for j in ti.static(range(3)):
                        pair_ratio = ti.abs(first[i] + second[j]) / magnitude
                        power_sum += ti.pow(pair_ratio, exponent)
                    third_ratio = ti.abs(third[i]) / magnitude
                    power_sum += ti.pow(third_ratio, exponent)
                q = magnitude * ti.pow(
                    power_sum / self._normalization(exponent),
                    ti.cast(1.0, self.float_ti) / exponent,
                )
        return q

    @ti.func
    def value(self, sigma, peeq, params):
        """Return q, or NaN when any raw stress coordinate is non-finite."""

        return self._equivalent_stress(sigma, params) + self._stress_poison(sigma)

    @ti.func
    def _stress_step(self, sigma, q, coordinate):
        """Return the dtype-aware source-central stress perturbation."""

        scale = stress_scale(sigma, q, ti.cast(self.sigma_ref, self.float_ti))
        relative = ti.cast(self.stress_relative_step, self.float_ti)
        absolute = ti.cast(self.stress_absolute_step, self.float_ti)
        return relative * ti.max(scale, ti.abs(sigma[coordinate])) + absolute

    @ti.func
    def _source_tensor_gradient(self, sigma, params):
        """Return q and ``G^-1`` times its raw-coordinate central gradient.

        One runtime loop evaluates the centre (evaluation 0, which fixes q and
        so the steps) and then the minus and plus endpoint of each coordinate,
        so the power sum is inlined once.
        """

        q = exact_zero_like(sigma[0])
        normal = exact_zero_like(sigma)
        difference = exact_zero_like(q)
        # Serial: each evaluation reads state set by an earlier one. Called from a
        # kernel's top level, an unserialised loop is offloaded as a parallel task
        # with that state in global temporaries.
        ti.loop_config(serialize=True)
        for evaluation in range(13):
            endpoint = ti.max(evaluation - 1, 0)
            coordinate = endpoint // 2
            sign_index = endpoint % 2  # 0 = minus, 1 = plus
            step = self._stress_step(sigma, q, coordinate)
            sign = ti.cast(sign_index + sign_index - 1, self.float_ti)
            point = sigma
            if evaluation > 0:
                perturbation = exact_zero_like(sigma)
                perturbation[coordinate] = step
                point = sigma + sign * perturbation
            value = self._equivalent_stress(point, params)
            if evaluation == 0:
                q = value
            else:
                if sign_index == 0:
                    difference = exact_zero_like(q)
                difference += sign * value
                if sign_index == 1:
                    normal[coordinate] = difference / (step + step)
                    if coordinate >= 3:
                        normal[coordinate] *= ti.cast(0.5, self.float_ti)
        return q, normal

    @ti.func
    def _eigenvalue_coordinate_jacobian(
        self,
        transformed,
        eigenvalues,
        transformation,
    ):
        """Differentiate simple eigenvalues with the source invariant formula."""

        first_invariant = transformed[0] + transformed[1] + transformed[2]
        second_invariant = (
            transformed[0] * transformed[1]
            + transformed[1] * transformed[2]
            + transformed[2] * transformed[0]
            - transformed[3] * transformed[3]
            - transformed[4] * transformed[4]
            - transformed[5] * transformed[5]
        )
        d_first = ti.Vector(
            [
                ti.cast(1.0, self.float_ti),
                ti.cast(1.0, self.float_ti),
                ti.cast(1.0, self.float_ti),
                ti.cast(0.0, self.float_ti),
                ti.cast(0.0, self.float_ti),
                ti.cast(0.0, self.float_ti),
            ],
            dt=self.float_ti,
        )
        d_second = ti.Vector(
            [
                transformed[1] + transformed[2],
                transformed[0] + transformed[2],
                transformed[0] + transformed[1],
                -ti.cast(2.0, self.float_ti) * transformed[3],
                -ti.cast(2.0, self.float_ti) * transformed[4],
                -ti.cast(2.0, self.float_ti) * transformed[5],
            ],
            dt=self.float_ti,
        )
        d_third = ti.Vector(
            [
                transformed[1] * transformed[2] - transformed[5] * transformed[5],
                transformed[0] * transformed[2] - transformed[4] * transformed[4],
                transformed[0] * transformed[1] - transformed[3] * transformed[3],
                ti.cast(2.0, self.float_ti)
                * (transformed[4] * transformed[5] - transformed[2] * transformed[3]),
                ti.cast(2.0, self.float_ti)
                * (transformed[3] * transformed[5] - transformed[1] * transformed[4]),
                ti.cast(2.0, self.float_ti)
                * (transformed[3] * transformed[4] - transformed[0] * transformed[5]),
            ],
            dt=self.float_ti,
        )

        jacobian = ti.Matrix.zero(self.float_ti, 3, 6)
        for eigen_index in ti.static(range(3)):
            eigenvalue = eigenvalues[eigen_index]
            denominator = (
                ti.cast(3.0, self.float_ti) * eigenvalue * eigenvalue
                - ti.cast(2.0, self.float_ti) * first_invariant * eigenvalue
                + second_invariant
            )
            transformed_gradient = (
                eigenvalue * eigenvalue * d_first - eigenvalue * d_second + d_third
            ) / denominator
            deviatoric_gradient = transformation.transpose() @ transformed_gradient
            pressure_component = (
                deviatoric_gradient[0] + deviatoric_gradient[1] + deviatoric_gradient[2]
            ) / ti.cast(3.0, self.float_ti)
            for coordinate in ti.static(range(6)):
                component = ti.cast(deviatoric_gradient[coordinate], self.float_ti)
                if coordinate < 3:
                    component -= ti.cast(pressure_component, self.float_ti)
                jacobian[eigen_index, coordinate] = component
        return jacobian

    @ti.func
    def _analytical_tensor_gradient_from_state(
        self,
        params,
        first_transformed,
        first,
        second_transformed,
        second,
        third_transformed,
        third,
    ):
        """Return q and the analytical tensor gradient for three simple spectra."""

        first_jacobian = self._eigenvalue_coordinate_jacobian(
            first_transformed,
            first,
            self._transformation(params, 0),
        )
        second_jacobian = self._eigenvalue_coordinate_jacobian(
            second_transformed,
            second,
            self._transformation(params, 1),
        )
        third_jacobian = self._eigenvalue_coordinate_jacobian(
            third_transformed,
            third,
            self._transformation(params, 2),
        )
        exponent = self._exponent(params)
        one = ti.cast(1.0, self.float_ti)
        zero = exact_zero_like(first[0])

        # Prescale so the a and a-1 powers stay in [0, 1] (no f32 overflow); it
        # cancels in the degree-0 normal.
        magnitude_scale = zero
        for first_index, second_index in ti.static(ti.ndrange(3, 3)):
            magnitude_scale = ti.max(
                magnitude_scale, ti.abs(first[first_index] + second[second_index])
            )
        for eigen_index in ti.static(range(3)):
            magnitude_scale = ti.max(magnitude_scale, ti.abs(third[eigen_index]))

        q = zero
        normal = ti.Vector.zero(self.float_ti, 6)
        if magnitude_scale > zero:
            power_sum = zero
            coordinate_gradient = ti.Vector.zero(self.float_ti, 6)
            for first_index, second_index in ti.static(ti.ndrange(3, 3)):
                signed_pair = first[first_index] + second[second_index]
                ratio = ti.abs(signed_pair) / magnitude_scale
                power_sum += ti.pow(ratio, exponent)
                slope = zero
                if ratio > zero:
                    slope = ti.pow(ratio, exponent - one)
                    if signed_pair < zero:
                        slope = -slope
                for coordinate in ti.static(range(6)):
                    coordinate_gradient[coordinate] += slope * (
                        first_jacobian[first_index, coordinate]
                        + second_jacobian[second_index, coordinate]
                    )

            for eigen_index in ti.static(range(3)):
                signed_value = third[eigen_index]
                ratio = ti.abs(signed_value) / magnitude_scale
                power_sum += ti.pow(ratio, exponent)
                slope = zero
                if ratio > zero:
                    slope = ti.pow(ratio, exponent - one)
                    if signed_value < zero:
                        slope = -slope
                for coordinate in ti.static(range(6)):
                    coordinate_gradient[coordinate] += (
                        slope * third_jacobian[eigen_index, coordinate]
                    )

            root = ti.pow(
                power_sum / self._normalization(exponent),
                one / exponent,
            )
            q = magnitude_scale * root
            normal = coordinate_gradient * (root / power_sum)
            for coordinate in ti.static(range(3, 6)):
                normal[coordinate] *= ti.cast(0.5, self.float_ti)
        return q, normal

    @ti.func
    def _simple_analytical_tensor_gradient(self, sigma, params):
        """Return an analytical endpoint gradient only for three simple spectra."""

        first_transformed, first, first_gap, first_active = transformed_spectral_state(
            sigma, self._transformation(params, 0), self.float_ti
        )
        second_transformed, second, second_gap, second_active = transformed_spectral_state(
            sigma, self._transformation(params, 1), self.float_ti
        )
        third_transformed, third, third_gap, third_active = transformed_spectral_state(
            sigma, self._transformation(params, 2), self.float_ti
        )
        simple = (
            first_active
            and second_active
            and third_active
            and first_gap > ti.cast(self.eigenvalue_gap_tolerance, self.float_ti)
            and second_gap > ti.cast(self.eigenvalue_gap_tolerance, self.float_ti)
            and third_gap > ti.cast(self.eigenvalue_gap_tolerance, self.float_ti)
        )

        q = exact_zero_like(first[0])
        normal = exact_zero_like(sigma)
        if simple:
            q, normal = self._analytical_tensor_gradient_from_state(
                params,
                first_transformed,
                first,
                second_transformed,
                second,
                third_transformed,
                third,
            )
            simple = self._scalar_is_finite(q) and self._vector_is_finite(normal)
        return q, normal, simple

    @ti.func
    def _hybrid_tensor_gradient(self, sigma, params):
        """Use one whole source gradient unless all local spectra are simple."""

        q, normal, simple = self._simple_analytical_tensor_gradient(sigma, params)
        source_fallback = not simple
        if source_fallback:
            q, normal = self._source_tensor_gradient(sigma, params)
        return q, normal, source_fallback

    @ti.func
    def _analytical_tensor_gradient(self, sigma, params):
        """Return the guarded analytical gradient or its finite source fallback."""

        q, normal, _ = self._hybrid_tensor_gradient(sigma, params)
        return q, normal

    @ti.func
    def _source_tensor_hessian(self, sigma, q, params):
        """Return ``G^-1`` times the source raw-coordinate Hessian.

        The top-level loops are serialised, so a call from a kernel's top level
        does not offload them as parallel tasks.
        """

        hessian = sigma.outer_product(sigma)
        hessian = exact_zero_like(hessian)
        steps = exact_zero_like(sigma)
        ti.loop_config(serialize=True)
        for coordinate in range(6):
            steps[coordinate] = self._stress_step(sigma, q, coordinate)

        # One looped stencil call so the power sum is inlined once: column < row
        # takes the four signed corners, column == row the two diagonal endpoints
        # (minus, then plus) on top of -2q.
        ti.loop_config(serialize=True)
        for row in range(6):
            row_perturbation = exact_zero_like(sigma)
            row_perturbation[row] = steps[row]
            for column in range(row + 1):
                column_perturbation = exact_zero_like(sigma)
                column_perturbation[column] = steps[column]
                stencil_sum = exact_zero_like(q)
                if column == row:
                    stencil_sum = -ti.cast(2.0, self.float_ti) * q
                for row_sign_index, column_sign_index in ti.ndrange(2, 2):
                    if column < row or column_sign_index == 1:
                        row_sign = ti.cast(row_sign_index + row_sign_index - 1, self.float_ti)
                        point = sigma + row_sign * row_perturbation
                        weight = ti.cast(1.0, self.float_ti)
                        if column < row:
                            column_sign = ti.cast(
                                column_sign_index + column_sign_index - 1, self.float_ti
                            )
                            point = (
                                sigma
                                + row_sign * row_perturbation
                                + column_sign * column_perturbation
                            )
                            weight = row_sign * column_sign
                        stencil_sum += weight * self._equivalent_stress(point, params)
                if column == row:
                    hessian[row, row] = stencil_sum / (steps[row] * steps[row])
                else:
                    stencil_sum /= ti.cast(4.0, self.float_ti) * steps[row] * steps[column]
                    hessian[row, column] = stencil_sum
                    hessian[column, row] = stencil_sum

        # The normal is G^-1·dq/dσ_raw, so G^-1 scales Hessian rows only.
        ti.loop_config(serialize=True)
        for row in range(3, 6):
            for column in range(6):
                hessian[row, column] *= ti.cast(0.5, self.float_ti)
        return hessian

    @ti.func
    def _hybrid_value_grad_hess(self, sigma, params):
        """Return q, the hybrid gradient and its FD Hessian, per-column backend.

        The gradient is the one of :meth:`_hybrid_tensor_gradient`. A Hessian
        column uses the analytic-gradient difference when both endpoints have
        simple spectra, else the source second difference (100-1500x less
        accurate, so it is not applied to the whole matrix). When the centre
        falls back to the source gradient, every column is a source column.

        Each heavy helper has one call site, because every inlined copy
        multiplies the compile time of the calling kernel. Evaluation 0 of the
        loop is the centre; evaluations 1-12 are the minus and plus endpoints
        of each column and run only when the centre was analytic. The source
        Hessian is computed once for both the fallback and degenerate columns.
        """

        q = exact_zero_like(sigma[0])
        normal = exact_zero_like(sigma)
        hessian = sigma.outer_product(sigma)
        hessian = exact_zero_like(hessian)
        # 1 = analytic column, 0 = source column; all zero under the fallback.
        column_is_simple = exact_zero_like(sigma)
        source_fallback = False
        needs_source_hessian = False
        column_normal = exact_zero_like(sigma)
        endpoints_simple = True
        # Serial: each evaluation reads state set by an earlier one. Called from a
        # kernel's top level, an unserialised loop is offloaded as a parallel task
        # with that state in global temporaries.
        ti.loop_config(serialize=True)
        for evaluation in range(13):
            if evaluation == 0 or not source_fallback:
                endpoint = ti.max(evaluation - 1, 0)
                column = endpoint // 2
                sign_index = endpoint % 2  # 0 = minus, 1 = plus
                step = self._stress_step(sigma, q, column)
                sign = ti.cast(sign_index + sign_index - 1, self.float_ti)
                point = sigma
                if evaluation > 0:
                    perturbation = exact_zero_like(sigma)
                    perturbation[column] = step
                    point = sigma + sign * perturbation
                point_q, point_normal, point_simple = self._simple_analytical_tensor_gradient(
                    point, params
                )
                if evaluation == 0:
                    q = point_q
                    normal = point_normal
                    source_fallback = not point_simple
                    needs_source_hessian = source_fallback
                else:
                    if sign_index == 0:
                        column_normal = exact_zero_like(sigma)
                        endpoints_simple = True
                    endpoints_simple = endpoints_simple and point_simple
                    for row in ti.static(range(6)):
                        column_normal[row] += sign * point_normal[row] / (step + step)
                    if sign_index == 1:
                        column_is_simple[column] = ti.select(
                            endpoints_simple,
                            ti.cast(1.0, self.float_ti),
                            ti.cast(0.0, self.float_ti),
                        )
                        needs_source_hessian = needs_source_hessian or (not endpoints_simple)
                        for row in ti.static(range(6)):
                            hessian[row, column] = column_normal[row]
        if source_fallback:
            q, normal = self._source_tensor_gradient(sigma, params)
        if needs_source_hessian:
            source_hessian = self._source_tensor_hessian(sigma, q, params)
            for column in range(6):
                if column_is_simple[column] == ti.cast(0.0, self.float_ti):
                    for row in ti.static(range(6)):
                        hessian[row, column] = source_hessian[row, column]
        return q, normal, hessian

    @ti.func
    def value_grad(self, sigma, peeq, params):
        """Return the selected gradient without entering any Hessian path."""

        q = exact_zero_like(sigma[0])
        normal = exact_zero_like(sigma)
        if ti.static(self.derivative_backend == _SOURCE_NUMERIC_BACKEND):
            q, normal = self._source_tensor_gradient(sigma, params)
        else:
            q, normal, _ = self._hybrid_tensor_gradient(sigma, params)
        poison = self._stress_poison(sigma)
        q += poison
        for coordinate in ti.static(range(6)):
            normal[coordinate] += poison
        q_p = poison
        return q, normal, q_p

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        """Return selected derivatives with finite supported-state fallbacks."""

        q = exact_zero_like(sigma[0])
        normal = exact_zero_like(sigma)
        hessian = sigma.outer_product(sigma)
        hessian = exact_zero_like(hessian)
        if ti.static(self.derivative_backend == _SOURCE_NUMERIC_BACKEND):
            q, normal = self._source_tensor_gradient(sigma, params)
            hessian = self._source_tensor_hessian(sigma, q, params)
        else:
            q, normal, hessian = self._hybrid_value_grad_hess(sigma, params)

        poison = self._stress_poison(sigma)
        q += poison
        for coordinate in ti.static(range(6)):
            normal[coordinate] += poison
        for row, column in ti.static(ti.ndrange(6, 6)):
            hessian[row, column] += poison
        q_p = poison
        n_p = exact_zero_like(sigma)
        for coordinate in ti.static(range(6)):
            n_p[coordinate] = poison
        return q, normal, hessian, q_p, n_p


__all__ = ["Yld2011Criterion", "Yld2011Params"]
