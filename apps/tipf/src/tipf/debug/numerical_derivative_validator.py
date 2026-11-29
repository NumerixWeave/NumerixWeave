"""Order-of-accuracy checks for FD stencils: :func:`validate_stencil_order`, :func:`validate_iso_divergence`.

Stencils are applied to the periodic ``f = sin(2πx)·sin(2πy)`` on ``[0, 1)²`` with
``dx = 1/N`` (periodic neighbor maps would see O(1) wrap errors otherwise); interior L2
errors are fitted on a log-log scale and pass when ``slope >= expected - 0.1``.
No future-annotations here: ``@ti.kernel`` argument annotations must be real objects.
"""

import dataclasses

import numpy as np
import taichi as ti

from tipf.stencils.iso_divergence import (
    iso_divergence_on_gradient_compact_karma,
)


@dataclasses.dataclass(frozen=True)
class OrderReport:
    """Result of an order-of-accuracy fit; ``errors`` are interior L2 errors per resolution."""

    grid_resolutions: tuple[int, ...]
    errors: tuple[float, ...]
    fitted_slope: float
    expected_order: int
    passed: bool


def _l2_interior(approx: np.ndarray, analytic: np.ndarray) -> float:
    """RMS error over interior nodes (one-cell border excluded), over all components."""
    if approx.ndim == 2:
        diff = approx[1:-1, 1:-1] - analytic[1:-1, 1:-1]
        return float(np.sqrt(np.mean(diff**2)))
    diff = approx[1:-1, 1:-1, :] - analytic[1:-1, 1:-1, :]
    return float(np.sqrt(np.mean(diff**2)))


def _fit_log_log_slope(resolutions: tuple[int, ...], errors: tuple[float, ...]) -> float:
    """Least-squares slope of ``log(error)`` against ``log(1/N)``: the observed order."""
    log_h = np.log(1.0 / np.array(resolutions, dtype=np.float64))
    log_e = np.log(np.array(errors, dtype=np.float64))
    coeffs = np.polyfit(log_h, log_e, 1)
    return float(coeffs[0])


_TWO_PI = 2.0 * np.pi


def _sinusoidal_2d(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Periodic test function ``sin(2πx) · sin(2πy)`` on ``[0,1]²``."""
    return np.sin(_TWO_PI * xx) * np.sin(_TWO_PI * yy)


def _analytic_gradient_2d(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Analytic gradient of the sinusoidal test function: shape ``(N, N, 2)``."""
    df_dx = _TWO_PI * np.cos(_TWO_PI * xx) * np.sin(_TWO_PI * yy)
    df_dy = _TWO_PI * np.sin(_TWO_PI * xx) * np.cos(_TWO_PI * yy)
    return np.stack([df_dx, df_dy], axis=-1)


def _analytic_laplacian_2d(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Analytic Laplacian ``-8π² sin(2πx) sin(2πy)`` of the test function."""
    return -8.0 * np.pi**2 * _sinusoidal_2d(xx, yy)


def validate_stencil_order(
    stencil_op: object,
    derivative_order: int,
    expected_accuracy_order: int,
    *,
    test_function: object = None,
    analytic_derivative: object = None,
    grid_resolutions: tuple[int, ...] = (32, 64, 128, 256),
) -> OrderReport:
    """Fit the observed order of ``stencil_op(f, dx)`` on a 2-D refinement study.

    ``stencil_op`` returns a scalar field or a ``(N, N, 2)`` gradient. ``derivative_order``
    (1 or 2) only picks the default analytic reference.
    """
    if test_function is None:
        test_function = _sinusoidal_2d

    if analytic_derivative is None:
        if derivative_order == 1:
            analytic_derivative = _analytic_gradient_2d
        elif derivative_order == 2:
            analytic_derivative = _analytic_laplacian_2d
        else:
            raise ValueError(
                f"No default analytic_derivative for derivative_order={derivative_order}; "
                "supply analytic_derivative explicitly."
            )

    errors = []
    for N in grid_resolutions:
        dx = 1.0 / N
        x = np.arange(N, dtype=np.float64) * dx
        xx, yy = np.meshgrid(x, x, indexing="ij")

        f = test_function(xx, yy)
        approx = stencil_op(f, dx)
        exact = analytic_derivative(xx, yy)

        errors.append(_l2_interior(approx, exact))

    slope = _fit_log_log_slope(tuple(grid_resolutions), tuple(errors))

    return OrderReport(
        grid_resolutions=tuple(grid_resolutions),
        errors=tuple(errors),
        fitted_slope=slope,
        expected_order=expected_accuracy_order,
        passed=slope >= expected_accuracy_order - 0.1,
    )


# Drivers cached by shape so repeated calls do not recompile.

_ISO_DIV_DRIVERS = {}  # type: dict


@ti.data_oriented
class _IsoDivNumpyDriver2D:
    """Numpy driver for ``iso_divergence_on_gradient_compact_karma`` with ``A = 1``.

    Then ``∇·(A∇B) = ∇²B``. One phase and one species: ``B_field`` is ``(N0, N1)`` of 1×1
    matrices, ``A_field`` ``(N0, N1, 1)``.
    """

    def __init__(self, shape: tuple[int, int]) -> None:
        N0, N1 = shape
        self._N0 = N0
        self._N1 = N1
        self.B_field = ti.Matrix.field(1, 1, dtype=ti.f64, shape=(N0, N1))
        self.A_field = ti.Matrix.field(1, 1, dtype=ti.f64, shape=(N0, N1, 1))
        self.out = ti.field(dtype=ti.f64, shape=(N0, N1))
        self.neighbor_map = ti.Struct.field(
            {"x": ti.types.vector(3, ti.int32), "y": ti.types.vector(3, ti.int32)},
            shape=(N0, N1),
        )
        self._init_neighbors()
        self._fill_A()

    @ti.kernel
    def _init_neighbors(self):
        for ii, jj in self.neighbor_map:
            for s in ti.static(range(3)):
                xi = ii - 1 + s
                yj = jj - 1 + s
                xi = xi % self._N0
                yj = yj % self._N1
                self.neighbor_map[ii, jj].x[s] = xi
                self.neighbor_map[ii, jj].y[s] = yj

    @ti.kernel
    def _fill_A(self):
        """Set ``A = 1`` everywhere."""
        for ii, jj, alpha in self.A_field:
            self.A_field[ii, jj, alpha][0, 0] = 1.0

    @ti.kernel
    def _compute(self, dx_: ti.f64):
        for ii, jj in self.out:
            self.out[ii, jj] = iso_divergence_on_gradient_compact_karma(
                self.A_field,
                self.B_field,
                ti.Vector([ii, jj]),
                self.neighbor_map,
                dx_,
                0,  # alpha
                0,  # i (species row)
                0,  # k (species col)
            )

    def run(self, B_np: np.ndarray, dx: float) -> np.ndarray:
        """Return ``∇²B`` of a 2-D numpy field via the compact stencil."""
        staged = B_np.astype(np.float64, copy=False)[..., np.newaxis, np.newaxis]
        self.B_field.from_numpy(staged)
        self._compute(float(dx))
        ti.sync()
        return self.out.to_numpy()


def _get_iso_div_driver(shape: tuple[int, int]) -> "_IsoDivNumpyDriver2D":
    key = shape
    drv = _ISO_DIV_DRIVERS.get(key)
    if drv is None:
        drv = _IsoDivNumpyDriver2D(shape)
        _ISO_DIV_DRIVERS[key] = drv
    return drv


def validate_iso_divergence(
    iso_div_op: object = None,
    grid_resolutions: tuple[int, ...] = (32, 64, 128),
) -> OrderReport:
    """Fit the observed order of the Karma-compact ``∇·(A∇B)`` stencil with ``A = 1`` (expected 2).

    Raises:
        NotImplementedError: ``iso_div_op`` is not ``None``.
    """
    if iso_div_op is not None:
        raise NotImplementedError(
            "validate_iso_divergence: custom iso_div_op override is not yet "
            "supported. Pass iso_div_op=None (the default) to use the "
            "production iso_divergence_on_gradient_compact_karma stencil."
        )
    expected_accuracy_order = 2
    errors = []

    for N in grid_resolutions:
        dx = 1.0 / N
        x = np.arange(N, dtype=np.float64) * dx
        xx, yy = np.meshgrid(x, x, indexing="ij")

        B_np = _sinusoidal_2d(xx, yy)
        analytic = _analytic_laplacian_2d(xx, yy)

        drv = _get_iso_div_driver((N, N))
        approx = drv.run(B_np, dx)

        errors.append(_l2_interior(approx, analytic))

    slope = _fit_log_log_slope(tuple(grid_resolutions), tuple(errors))

    return OrderReport(
        grid_resolutions=tuple(grid_resolutions),
        errors=tuple(errors),
        fitted_slope=slope,
        expected_order=expected_accuracy_order,
        passed=slope >= expected_accuracy_order - 0.1,
    )
