"""Transformed-stress and 3x3 spectral primitives shared by the Yld criteria.

Entry points: :func:`make_stress_transformation`, :func:`transformed_spectral_state`,
:func:`default_eigenvalue_gap_tolerance`. Stress is raw tensorial Voigt
``[xx, yy, zz, xy, xz, yz]``; coefficients are ordered ``(12, 13, 21, 23, 31, 32, 44, 55, 66)``.
"""

from math import isfinite
from numbers import Real

import numpy as np
import taichi as ti

from ..utils.exact_zero import exact_zero_like

TRANSFORMATION_COEFFICIENT_ORDER = (
    "c12",
    "c13",
    "c21",
    "c23",
    "c31",
    "c32",
    "c44",
    "c55",
    "c66",
)


def default_eigenvalue_gap_tolerance(ti_type=ti.f64) -> float:
    """Return ``sqrt(eps)`` of the dtype as the relative eigenvalue-gap threshold.

    Below it the simple-eigenvalue Jacobian ``1/(3λ² − 2I1λ + I2)`` loses relative
    precision, so the source finite-difference path is used instead.
    """

    numpy_dtype = np.float32 if ti_type == ti.f32 else np.float64
    return float(np.sqrt(np.finfo(numpy_dtype).eps))


def validate_eigenvalue_gap_tolerance(value) -> float:
    """Return a finite normalized spectral-gap tolerance in ``[0, 1)``."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError("Yld eigenvalue gap tolerance must be a real number.")
    converted = float(value)
    if not isfinite(converted) or converted < 0.0 or converted >= 1.0:
        raise ValueError("Yld eigenvalue gap tolerance must be finite and lie in [0, 1).")
    return converted


def _float_dtype(dtype) -> np.dtype:
    """Return a supported NumPy floating dtype for host construction."""

    try:
        resolved = np.dtype(dtype)
    except TypeError as exc:
        raise TypeError("Yld transformation dtype must be float32 or float64.") from exc
    if resolved not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError("Yld transformation dtype must be float32 or float64.")
    return resolved


def _finite_coefficients(coefficients) -> tuple[float, ...]:
    """Return exactly nine finite real source coefficients as host floats."""

    if isinstance(coefficients, (str, bytes)):
        raise TypeError("Yld transformation coefficients must be an iterable of nine real numbers.")
    try:
        values = tuple(coefficients)
    except TypeError as exc:
        raise TypeError(
            "Yld transformation coefficients must be an iterable of nine real numbers."
        ) from exc
    if len(values) != len(TRANSFORMATION_COEFFICIENT_ORDER):
        raise ValueError(
            f"Yld transformation coefficients must contain exactly nine values, got {len(values)}."
        )

    validated = []
    for name, value in zip(TRANSFORMATION_COEFFICIENT_ORDER, values, strict=True):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"Yld transformation coefficient {name} must be real.")
        converted = float(value)
        if not isfinite(converted):
            raise ValueError(f"Yld transformation coefficient {name} must be finite.")
        validated.append(converted)
    return tuple(validated)


def make_stress_transformation(coefficients, *, dtype=np.float64) -> np.ndarray:
    """Return the 6x6 source map ``L`` acting on a raw-Voigt stress deviator.

    The pressure projection is applied separately (:func:`deviatoric_stress`) so
    hydrostatic invariance does not depend on fitted row sums.
    """

    resolved_dtype = _float_dtype(dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        narrowed = np.asarray(_finite_coefficients(coefficients), dtype=resolved_dtype)
    if not np.all(np.isfinite(narrowed)):
        raise ValueError(
            "Yld transformation coefficients must remain finite when represented "
            f"as {resolved_dtype.name}."
        )

    c12, c13, c21, c23, c31, c32, c44, c55, c66 = narrowed
    transformation = np.array(
        [
            [0.0, -c12, -c13, 0.0, 0.0, 0.0],
            [-c21, 0.0, -c23, 0.0, 0.0, 0.0],
            [-c31, -c32, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, c44, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, c55, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, c66],
        ],
        dtype=resolved_dtype,
    )
    if not np.all(np.isfinite(transformation)):
        raise ValueError(
            "Yld stress transformation must remain finite when represented "
            f"as {resolved_dtype.name}."
        )
    return transformation


@ti.func
def stress_transformation_from_coefficients(
    coefficients,
    offset: ti.template(),
    ti_type: ti.template(),
):
    """Device twin of :func:`make_stress_transformation` from ``coefficients[offset:offset + 9]``."""

    zero = ti.cast(0.0, ti_type)
    c12 = coefficients[offset + 0]
    c13 = coefficients[offset + 1]
    c21 = coefficients[offset + 2]
    c23 = coefficients[offset + 3]
    c31 = coefficients[offset + 4]
    c32 = coefficients[offset + 5]
    c44 = coefficients[offset + 6]
    c55 = coefficients[offset + 7]
    c66 = coefficients[offset + 8]
    return ti.Matrix(
        [
            [zero, -c12, -c13, zero, zero, zero],
            [-c21, zero, -c23, zero, zero, zero],
            [-c31, -c32, zero, zero, zero, zero],
            [zero, zero, zero, c44, zero, zero],
            [zero, zero, zero, zero, c55, zero],
            [zero, zero, zero, zero, zero, c66],
        ],
        dt=ti_type,
    )


@ti.func
def deviatoric_stress(sigma, ti_type: ti.template()):
    """Return the raw-Voigt stress deviator without changing shear slots."""

    deviator = sigma
    one_third = ti.cast(1.0 / 3.0, ti_type)
    pressure = (sigma[0] + sigma[1] + sigma[2]) * one_third
    for i in ti.static(range(3)):
        deviator[i] -= pressure

    # Equal normal components: force an exact zero deviator so the rounded mean
    # cannot produce a spurious tiny yield value.
    if sigma[0] == sigma[1] and sigma[1] == sigma[2]:
        for i in ti.static(range(3)):
            deviator[i] = exact_zero_like(sigma[i])
    return deviator


@ti.func
def transform_deviatoric_stress(
    sigma,
    transformation,
    ti_type: ti.template(),
):
    """Apply a host-built transformation after the pressure projection."""

    return transformation @ deviatoric_stress(sigma, ti_type)


@ti.func
def symmetric_matrix_from_raw_voigt(stress):
    """Expand raw tensorial Voigt storage into a symmetric 3x3 matrix."""

    return ti.Matrix(
        [
            [stress[0], stress[3], stress[4]],
            [stress[3], stress[1], stress[5]],
            [stress[4], stress[5], stress[2]],
        ]
    )


@ti.func
def _jacobi_rotation_parameters(
    diagonal_p,
    diagonal_q,
    off_diagonal,
    ti_type: ti.template(),
):
    """Return stable tangent, cosine, and sine for a Jacobi rotation."""

    zero = ti.cast(0.0, ti_type)
    one = ti.cast(1.0, ti_type)
    two = ti.cast(2.0, ti_type)
    tangent = zero
    cosine = one
    sine = zero
    if off_diagonal != zero:
        diagonal_difference = diagonal_q - diagonal_p
        root = ti.sqrt(
            diagonal_difference * diagonal_difference
            + ti.cast(4.0, ti_type) * off_diagonal * off_diagonal
        )
        denominator = diagonal_difference + root
        if diagonal_difference < zero:
            denominator = diagonal_difference - root
        if denominator != zero:
            tangent = two * off_diagonal / denominator
            cosine = one / ti.sqrt(one + tangent * tangent)
            sine = tangent * cosine
    return tangent, cosine, sine


@ti.func
def _stable_symmetric_eigvalsh_3x3(matrix, ti_type: ti.template()):
    """Return ordered eigenvalues from eight scaled cyclic Jacobi sweeps.

    see lesson L109 (ti.sym_eig was wrong near repeated roots)
    """

    zero = ti.cast(0.0, ti_type)
    # Runtime range(8), not ti.static: same numerics, one compiled sweep body.
    scale = ti.max(
        ti.abs(matrix[0, 0]),
        ti.max(
            ti.abs(matrix[1, 1]),
            ti.max(
                ti.abs(matrix[2, 2]),
                ti.max(
                    ti.abs(matrix[0, 1]),
                    ti.max(ti.abs(matrix[0, 2]), ti.abs(matrix[1, 2])),
                ),
            ),
        ),
    )
    eigenvalues = ti.Vector([zero, zero, zero], dt=ti_type)
    if scale > zero:
        scaled = ti.Matrix.zero(ti_type, 3, 3)
        for i, j in ti.static(ti.ndrange(3, 3)):
            scaled[i, j] = ti.cast(matrix[i, j] / scale, ti_type)
        for _ in range(8):
            off_diagonal = scaled[0, 1]
            tangent, cosine, sine = _jacobi_rotation_parameters(
                scaled[0, 0], scaled[1, 1], off_diagonal, ti_type
            )
            coupling_p = scaled[2, 0]
            coupling_q = scaled[2, 1]
            scaled[0, 0] -= tangent * off_diagonal
            scaled[1, 1] += tangent * off_diagonal
            scaled[0, 1] = zero
            scaled[1, 0] = zero
            scaled[2, 0] = cosine * coupling_p - sine * coupling_q
            scaled[0, 2] = scaled[2, 0]
            scaled[2, 1] = sine * coupling_p + cosine * coupling_q
            scaled[1, 2] = scaled[2, 1]

            off_diagonal = scaled[0, 2]
            tangent, cosine, sine = _jacobi_rotation_parameters(
                scaled[0, 0], scaled[2, 2], off_diagonal, ti_type
            )
            coupling_p = scaled[1, 0]
            coupling_q = scaled[1, 2]
            scaled[0, 0] -= tangent * off_diagonal
            scaled[2, 2] += tangent * off_diagonal
            scaled[0, 2] = zero
            scaled[2, 0] = zero
            scaled[1, 0] = cosine * coupling_p - sine * coupling_q
            scaled[0, 1] = scaled[1, 0]
            scaled[1, 2] = sine * coupling_p + cosine * coupling_q
            scaled[2, 1] = scaled[1, 2]

            off_diagonal = scaled[1, 2]
            tangent, cosine, sine = _jacobi_rotation_parameters(
                scaled[1, 1], scaled[2, 2], off_diagonal, ti_type
            )
            coupling_p = scaled[0, 1]
            coupling_q = scaled[0, 2]
            scaled[1, 1] -= tangent * off_diagonal
            scaled[2, 2] += tangent * off_diagonal
            scaled[1, 2] = zero
            scaled[2, 1] = zero
            scaled[0, 1] = cosine * coupling_p - sine * coupling_q
            scaled[1, 0] = scaled[0, 1]
            scaled[0, 2] = sine * coupling_p + cosine * coupling_q
            scaled[2, 0] = scaled[0, 2]
        eigenvalues = ti.Vector([scaled[0, 0], scaled[1, 1], scaled[2, 2]], dt=ti_type)

        if eigenvalues[0] > eigenvalues[1]:
            temporary = eigenvalues[0]
            eigenvalues[0] = eigenvalues[1]
            eigenvalues[1] = temporary
        if eigenvalues[1] > eigenvalues[2]:
            temporary = eigenvalues[1]
            eigenvalues[1] = eigenvalues[2]
            eigenvalues[2] = temporary
        if eigenvalues[0] > eigenvalues[1]:
            temporary = eigenvalues[0]
            eigenvalues[0] = eigenvalues[1]
            eigenvalues[1] = temporary
        for i in ti.static(range(3)):
            eigenvalues[i] = ti.cast(eigenvalues[i] * scale, ti_type)
    return eigenvalues


@ti.func
def minimum_normalized_eigenvalue_gap(
    eigenvalues,
    ti_type: ti.template(),
):
    """Return the minimum relative eigenvalue gap in ``[0, 1]``; 0 for a zero spectrum or gaps within 64 eps."""

    scale = ti.max(
        ti.abs(eigenvalues[0]),
        ti.max(ti.abs(eigenvalues[1]), ti.abs(eigenvalues[2])),
    )
    gap = exact_zero_like(eigenvalues[0])
    zero = ti.cast(0.0, ti_type)
    one = ti.cast(1.0, ti_type)
    relative_repeated_tolerance = ti.cast(64.0 * 1.1920928955078125e-7, ti_type)
    if ti.static(ti_type == ti.f64):
        relative_repeated_tolerance = ti.cast(64.0 * 2.220446049250313e-16, ti_type)
    if scale > zero:
        gap01 = ti.abs(eigenvalues[1] - eigenvalues[0])
        gap02 = ti.abs(eigenvalues[2] - eigenvalues[0])
        gap12 = ti.abs(eigenvalues[2] - eigenvalues[1])
        gap = ti.min(gap01, ti.min(gap02, gap12)) / scale
        gap = ti.max(zero, ti.min(one, gap))
        if gap <= relative_repeated_tolerance:
            gap = zero
    return gap


@ti.func
def transformed_spectral_state(
    sigma,
    transformation,
    ti_type: ti.template(),
):
    """Return transformed stress, ordered symmetric eigenvalues, gap, and activity."""

    transformed = transform_deviatoric_stress(sigma, transformation, ti_type)
    transformed_tensor = symmetric_matrix_from_raw_voigt(transformed)
    eigenvalues = _stable_symmetric_eigvalsh_3x3(transformed_tensor, ti_type)
    gap = minimum_normalized_eigenvalue_gap(eigenvalues, ti_type)
    scale = ti.max(
        ti.abs(eigenvalues[0]),
        ti.max(ti.abs(eigenvalues[1]), ti.abs(eigenvalues[2])),
    )
    active = scale > ti.cast(0.0, ti_type)
    return transformed, eigenvalues, gap, active


__all__ = [
    "TRANSFORMATION_COEFFICIENT_ORDER",
    "default_eigenvalue_gap_tolerance",
    "deviatoric_stress",
    "make_stress_transformation",
    "minimum_normalized_eigenvalue_gap",
    "stress_transformation_from_coefficients",
    "symmetric_matrix_from_raw_voigt",
    "transform_deviatoric_stress",
    "transformed_spectral_state",
    "validate_eigenvalue_gap_tolerance",
]
