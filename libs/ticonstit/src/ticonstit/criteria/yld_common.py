"""Transformed-stress and 3x3 spectral primitives shared by the Yld criteria.

Entry points: :func:`make_stress_transformation`, :func:`transformed_spectral_state`,
:func:`default_eigenvalue_gap_tolerance`. Stress is raw tensorial Voigt
``[xx, yy, zz, xy, xz, yz]``; coefficients are ordered ``(12, 13, 21, 23, 31, 32, 44, 55, 66)``.

The eigenvalues and the eigenvalue gap of :func:`transformed_spectral_state` come from
:func:`_stable_symmetric_eigvalsh_3x3` and :func:`minimum_normalized_eigenvalue_gap` by
default. :func:`yld_spectral_selected_path` can switch a compiled kernel to the NW_Engine
ports of the same two algorithms (``ti.nw.spectral.sym_eigvals3_scaled_jacobi`` and
``eig3_min_normalized_gap``). That path is the default on the engine in f32 and f64 on x64,
arm64 and CUDA (``YLD_SPECTRAL_QUALIFIED``); it gives the same results on the states measured
so far but has run slower (see there).
The gap threshold, the fallback choice and the derivative formulas of the criteria do not
depend on the path.
"""

from math import isfinite
from numbers import Real

import numpy as np
import taichi as ti

from .. import _nw_engine
from ..utils.exact_zero import exact_zero_like
from .numerical import stress_scale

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


# NW_Engine adapter of the eigenvalue solver and the gap rule above.
#
# ``ti.nw.spectral.sym_eigvals3_scaled_jacobi`` and ``eig3_min_normalized_gap`` port
# :func:`_stable_symmetric_eigvalsh_3x3` and :func:`minimum_normalized_eigenvalue_gap`
# operation for operation: the same scale (largest absolute entry of the diagonal and upper
# triangle), the same division per entry, the same entries read (``[0, 1]``, ``[2, 0]``,
# ``[2, 1]`` for the off-diagonal part), eight sweeps of the pairs (0, 1), (0, 2), (1, 2) with
# the same tangent and the same "no rotation" conditions, the same three compare-and-swap
# steps, and the same gap formula with the 64-eps zero band. Differences:
# - Non-finite input: the engine reports it in ``status`` and returns zero eigenvalues; the
#   adapter turns that into NaN, so the state cannot pass as inactive with ``q = 0`` and the
#   criteria's finiteness checks take their fallback. The reference has no such check: its
#   result follows the backend's NaN rules for ``max`` and comparisons (NaN or zeros). The
#   criteria add NaN for non-finite stress on both paths, so only a transformed stress that
#   overflows from finite stress reaches this case.
# - Shape of the code: the engine unrolls the eight sweeps when the kernel is compiled and
#   replaces the branches of a rotation by selects; the reference keeps one runtime sweep
#   body. The arithmetic is the same, but a compiler that contracts ``a * b + c`` into a fused
#   multiply-add may do so differently in the two shapes, so the two paths can round apart.
# The adapter computes in ``ti_type``, like the reference.

YLD_SPECTRAL_OPERATIONS = (
    "spectral.sym_eigvals3_scaled_jacobi",
    "spectral.eig3_min_normalized_gap",
)

# (operation, dtype, backend) triples that take the native path by default: f32 and f64 on
# x64, arm64 and CUDA, the pairs ``tests/unit/criteria/test_yld_native_spectral.py`` compares
# with the reference. ``_nw_engine.set_path_override("reference")`` compiles the reference.
#
# Measured on a GB10 in f64, for Yld2004 and Yld2011: yield value, gradient and Hessian are
# bit-identical to the reference, and on 400 states stepped across the gap threshold no
# decision differs. The native path ran slower there: 1.23 to 1.33 times the reference's warm
# running time on CUDA and 1.03 to 1.43 times on the CPU. It compiles faster (first launch of
# the Yld2004 Hessian: 7.9 s against 12.6 s). The pairs are on despite that slowdown: every
# engine path with parity evidence is the default, and timings are compared separately.
# Identical bits on one processor do not guarantee them on another; the parity tests bound
# the difference by rounding.
YLD_SPECTRAL_QUALIFIED = frozenset(
    (operation, dtype, arch)
    for operation in YLD_SPECTRAL_OPERATIONS
    for dtype in ("f32", "f64")
    for arch in ("x64", "arm64", "cuda")
)

# The ported eigenvalue solver and gap rule exist from this engine capabilities version on.
YLD_SPECTRAL_MIN_CAPABILITIES_VERSION = 18


def _yld_spectral_engine_ready() -> bool:
    nw = _nw_engine.engine()
    return nw is not None and nw.CAPABILITIES_VERSION >= YLD_SPECTRAL_MIN_CAPABILITIES_VERSION


def yld_spectral_selected_path(dtype=ti.f64) -> str:
    """``"native"`` when every operation of ``YLD_SPECTRAL_OPERATIONS`` takes the native path
    for ``dtype``, else ``"reference"``.

    Call it while the kernel is compiled: the choice is fixed per compilation. An engine
    older than ``YLD_SPECTRAL_MIN_CAPABILITIES_VERSION`` takes the reference, and raises
    ``RuntimeError`` when the native path is forced.
    """
    ready = _yld_spectral_engine_ready()
    qualified = YLD_SPECTRAL_QUALIFIED if ready else frozenset()
    query = {
        "dtype": str(dtype),
        "arch": _nw_engine.current_arch_name(),
        "differentiated": _nw_engine.compiling_differentiated_kernel(),
    }
    paths = [_nw_engine.select_path(op, qualified, **query) for op in YLD_SPECTRAL_OPERATIONS]
    native = all(path == _nw_engine.NATIVE for path in paths)
    if native and not ready:
        raise RuntimeError(
            f"native Yld spectral helpers were requested but need NW_Engine capabilities "
            f"version >= {YLD_SPECTRAL_MIN_CAPABILITIES_VERSION}"
        )
    return _nw_engine.NATIVE if native else _nw_engine.REFERENCE


def use_native_yld_spectral(dtype=ti.f64) -> bool:
    """Compile-time switch of :func:`transformed_spectral_state` (see
    :func:`yld_spectral_selected_path` and ``YLD_SPECTRAL_QUALIFIED``)."""
    return yld_spectral_selected_path(dtype) == _nw_engine.NATIVE


@ti.func
def _engine_symmetric_eigvalsh_3x3(matrix, ti_type: ti.template()):
    """:func:`_stable_symmetric_eigvalsh_3x3` on ``ti.nw.spectral``; NaN for non-finite input."""

    eigenvalues, status = ti.nw.spectral.sym_eigvals3_scaled_jacobi(ti.cast(matrix, ti_type))
    if status != 0:
        for i in ti.static(range(3)):
            eigenvalues[i] = ti.cast(ti.math.nan, ti_type)
    return eigenvalues


@ti.func
def _engine_minimum_normalized_eigenvalue_gap(eigenvalues, ti_type: ti.template()):
    """:func:`minimum_normalized_eigenvalue_gap` on ``ti.nw.spectral``."""

    return ti.nw.spectral.eig3_min_normalized_gap(ti.cast(eigenvalues, ti_type))


@ti.func
def _ordered_eigenvalues_and_gap(matrix, ti_type: ti.template()):
    """Ordered eigenvalues and their normalized gap, on the path chosen at compilation.

    One switch serves both values, so the gap is always taken from eigenvalues of the
    same solver.
    """

    if ti.static(use_native_yld_spectral(ti_type)):
        eigenvalues = _engine_symmetric_eigvalsh_3x3(matrix, ti_type)
        return eigenvalues, _engine_minimum_normalized_eigenvalue_gap(eigenvalues, ti_type)
    else:
        eigenvalues = _stable_symmetric_eigvalsh_3x3(matrix, ti_type)
        return eigenvalues, minimum_normalized_eigenvalue_gap(eigenvalues, ti_type)


@ti.func
def transformed_spectral_state(
    sigma,
    transformation,
    ti_type: ti.template(),
):
    """Return transformed stress, ordered symmetric eigenvalues, gap, and activity."""

    transformed = transform_deviatoric_stress(sigma, transformation, ti_type)
    transformed_tensor = symmetric_matrix_from_raw_voigt(transformed)
    eigenvalues, gap = _ordered_eigenvalues_and_gap(transformed_tensor, ti_type)
    scale = ti.max(
        ti.abs(eigenvalues[0]),
        ti.max(ti.abs(eigenvalues[1]), ti.abs(eigenvalues[2])),
    )
    active = scale > ti.cast(0.0, ti_type)
    return transformed, eigenvalues, gap, active


__all__ = [
    "TRANSFORMATION_COEFFICIENT_ORDER",
    "YLD_SPECTRAL_MIN_CAPABILITIES_VERSION",
    "YLD_SPECTRAL_OPERATIONS",
    "YLD_SPECTRAL_QUALIFIED",
    "YldDeviceGuards",
    "default_eigenvalue_gap_tolerance",
    "deviatoric_stress",
    "make_stress_transformation",
    "minimum_normalized_eigenvalue_gap",
    "stress_transformation_from_coefficients",
    "symmetric_matrix_from_raw_voigt",
    "transform_deviatoric_stress",
    "transformed_spectral_state",
    "use_native_yld_spectral",
    "validate_eigenvalue_gap_tolerance",
    "yld_spectral_selected_path",
]


class YldDeviceGuards:
    """Device finiteness guards and the stress perturbation step shared by Yld2004 and Yld2011.

    The subclass provides ``float_ti``, ``sigma_ref``, ``stress_relative_step`` and
    ``stress_absolute_step``.
    """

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
    def _stress_step(self, sigma, q, coordinate):
        """Return the dtype-aware source-central stress perturbation."""

        scale = stress_scale(sigma, q, ti.cast(self.sigma_ref, self.float_ti))
        relative = ti.cast(self.stress_relative_step, self.float_ti)
        absolute = ti.cast(self.stress_absolute_step, self.float_ti)
        return relative * ti.max(scale, ti.abs(sigma[coordinate])) + absolute
