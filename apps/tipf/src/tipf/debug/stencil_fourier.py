"""Fourier-domain stencil quality: modified wavenumber (:func:`analyze_stencil_fourier`) and
isotropy (:func:`analyze_stencil_isotropy`), plus plotters. Numpy and matplotlib only.

A linear periodic stencil maps ``e^{ik·x}`` to ``S̃(k) e^{ik·x}``; it is compared with
``(ik)^m``. The anisotropy index is ``std|S̃| / mean|S̃|`` per ``|k|`` shell; 3-D directions
come from a Fibonacci sphere lattice (a lat/lon grid would over-weight the poles).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = [
    "FourierReport",
    "IsotropyReport",
    "analyze_stencil_fourier",
    "analyze_stencil_isotropy",
    "compare_stencils_fourier",
    "fibonacci_sphere",
    "plot_anisotropy_index",
    "plot_fourier_response",
    "plot_isotropy_contour",
    "plot_isotropy_polar",
]


@dataclasses.dataclass(frozen=True)
class FourierReport:
    """Modified-wavenumber report for a 1-D / axis-aligned stencil.

    ``k_values`` span ``[0, π/dx]``; ``phase_error`` is unwrapped [rad]. ``taylor_coeffs``
    fit ``S̃(k)/(ik)^m ≈ Σ c_n (k·dx)^n``; ``estimated_order_of_accuracy`` is the first
    ``n >= 1`` with ``|c_n| > 1e-6``.
    """

    k_values: np.ndarray
    S_tilde: np.ndarray
    S_tilde_exact: np.ndarray
    magnitude_error: np.ndarray
    phase_error: np.ndarray
    taylor_coeffs: np.ndarray
    estimated_order_of_accuracy: float
    derivative_order: int
    scheme_name: str = ""


@dataclasses.dataclass(frozen=True)
class IsotropyReport:
    """Angular-anisotropy report for a 2-D / 3-D stencil.

    ``S_tilde_polar[i_k, j]`` is ``S̃(k_radial_values[i_k] · directions[j])``. The index is 0
    at ``|k| = 0`` by convention; ``worst_anisotropy_direction`` has shape ``(n_k_radial, dims)``.
    """

    k_radial_values: np.ndarray
    anisotropy_index: np.ndarray
    worst_anisotropy_direction: np.ndarray
    S_tilde_polar: np.ndarray
    directions: np.ndarray
    dims: int
    n_k_radial: int
    n_k_angular: int


def _exact_continuous_symbol(k: np.ndarray, derivative_order: int) -> np.ndarray:
    """Continuous symbol ``(ik)^m`` of the m-th derivative."""
    return (1j * np.asarray(k, dtype=np.float64)) ** int(derivative_order)


def _apply_stencil_to_plane_wave_1d(
    stencil_op: Callable[[np.ndarray, float], np.ndarray],
    k: float,
    n_grid: int,
    dx: float,
) -> complex:
    """Return ``S̃(k)`` as the median of ``S(e^{ikx}) / e^{ikx}``.

    Real and imaginary parts go through the stencil separately, so it need not accept complex
    input.
    """
    x = np.arange(n_grid, dtype=np.float64) * dx
    signal = np.exp(1j * k * x)
    out_re = stencil_op(signal.real, dx)
    out_im = stencil_op(signal.imag, dx)
    out = np.asarray(out_re, dtype=np.float64) + 1j * np.asarray(out_im, dtype=np.float64)
    ratio = out / signal
    return complex(np.median(ratio.real) + 1j * np.median(ratio.imag))


def _apply_stencil_to_plane_wave_nd(
    stencil_op: Callable[[np.ndarray, float], np.ndarray],
    k_vec: np.ndarray,
    n_grid: int,
    dx: float,
) -> complex:
    """N-D :func:`_apply_stencil_to_plane_wave_1d`; the median discards cells corrupted by
    wraparound when ``k`` is not a grid mode.
    """
    dims = int(k_vec.shape[0])
    axes = [np.arange(n_grid, dtype=np.float64) * dx for _ in range(dims)]
    grids = np.meshgrid(*axes, indexing="ij")
    phase = np.zeros_like(grids[0])
    for d in range(dims):
        phase = phase + k_vec[d] * grids[d]
    signal = np.exp(1j * phase)
    out_re = stencil_op(signal.real, dx)
    out_im = stencil_op(signal.imag, dx)
    out = np.asarray(out_re, dtype=np.float64) + 1j * np.asarray(out_im, dtype=np.float64)
    ratio = out / signal
    return complex(np.median(ratio.real) + 1j * np.median(ratio.imag))


def _transfer_ratio(S_tilde: np.ndarray, k_values: np.ndarray, derivative_order: int) -> np.ndarray:
    """``S̃(k) / (ik)^m``, set to 1 at ``k = 0``."""
    ratio = np.empty_like(S_tilde, dtype=np.complex128)
    for i, k in enumerate(k_values):
        if k == 0.0:
            ratio[i] = 1.0 + 0.0j
        else:
            ratio[i] = S_tilde[i] / ((1j * k) ** derivative_order)
    return ratio


def _fit_taylor_in_kdx(
    stencil_op: Callable[[np.ndarray, float], np.ndarray],
    derivative_order: int,
    dx: float,
    n_grid: int,
    truncation_order: int,
) -> np.ndarray:
    """Fit ``S̃/(ik)^m ≈ Σ_{n<=N} c_n (k·dx)^n`` on a small-k window ``k·dx <= 0.3``.

    Fitting over the full ``[0, π/dx]`` sweep pollutes ``c_2`` with the truncated tail
    (~5e-5 for central3 with N = 8).
    """
    k_dx_fit_max = 0.3
    n_fit = max(4 * (truncation_order + 1), 32)
    z_fit = np.linspace(0.01 * k_dx_fit_max, k_dx_fit_max, n_fit)
    k_fit = z_fit / dx

    S_fit = np.empty(n_fit, dtype=np.complex128)
    for i, kk in enumerate(k_fit):
        S_fit[i] = _apply_stencil_to_plane_wave_1d(stencil_op, kk, n_grid, dx)
    ratio_fit = _transfer_ratio(S_fit, k_fit, derivative_order)

    V = np.vander(z_fit, N=truncation_order + 1, increasing=True)
    coeffs_re, *_ = np.linalg.lstsq(V, ratio_fit.real, rcond=None)
    coeffs_im, *_ = np.linalg.lstsq(V, ratio_fit.imag, rcond=None)
    return coeffs_re + 1j * coeffs_im


def _observed_order_from_taylor(taylor_coeffs: np.ndarray, tol: float = 1e-6) -> float:
    """Smallest ``n >= 1`` with ``|c_n| > tol``, else ``len(taylor_coeffs)``."""
    mags = np.abs(taylor_coeffs)
    for n in range(1, len(mags)):
        if mags[n] > tol:
            return float(n)
    return float(len(mags))


def fibonacci_sphere(n: int) -> np.ndarray:
    """Return ``n`` near-uniform unit vectors on the sphere, shape ``(n, 3)``.

    Golden-angle spiral: ``y_i = 1 - 2i/(n-1)``, azimuth ``i·π(3 - sqrt 5)``; ``n = 1`` gives
    the pole.
    """
    if n <= 0:
        raise ValueError(f"fibonacci_sphere: n must be positive, got {n}")
    if n == 1:
        return np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    phi = np.pi * (3.0 - np.sqrt(5.0))
    i = np.arange(n, dtype=np.float64)
    y = 1.0 - 2.0 * i / (n - 1)
    r = np.sqrt(np.clip(1.0 - y * y, 0.0, 1.0))
    theta = phi * i
    x = r * np.cos(theta)
    z = r * np.sin(theta)
    pts = np.stack([x, y, z], axis=1)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts


def analyze_stencil_fourier(
    stencil_op: Callable[[np.ndarray, float], np.ndarray],
    *,
    derivative_order: int,
    n_k: int = 64,
    n_grid: int = 256,
    dx: float = 1.0,
    taylor_truncation_order: int = 8,
    scheme_name: str = "",
) -> FourierReport:
    """Modified-wavenumber analysis of a linear, periodic 1-D stencil ``stencil_op(f, dx)``.

    ``n_k`` wavenumbers sample ``[0, π/dx]`` on an ``n_grid``-point signal.
    """
    if derivative_order < 0:
        raise ValueError(f"derivative_order must be non-negative, got {derivative_order}")
    if n_k < 2:
        raise ValueError(f"n_k must be >= 2, got {n_k}")
    k_max = np.pi / dx
    k_values = np.linspace(0.0, k_max, n_k, dtype=np.float64)

    S_tilde = np.empty(n_k, dtype=np.complex128)
    for i, k in enumerate(k_values):
        S_tilde[i] = _apply_stencil_to_plane_wave_1d(stencil_op, k, n_grid, dx)

    S_tilde_exact = _exact_continuous_symbol(k_values, derivative_order)
    magnitude_error = np.abs(S_tilde) - np.abs(S_tilde_exact)
    phase_meas = np.unwrap(np.angle(S_tilde))
    phase_ref = np.unwrap(np.angle(S_tilde_exact))
    phase_error = phase_meas - phase_ref

    taylor_coeffs = _fit_taylor_in_kdx(
        stencil_op,
        derivative_order,
        dx,
        n_grid,
        taylor_truncation_order,
    )
    order = _observed_order_from_taylor(taylor_coeffs)

    return FourierReport(
        k_values=k_values,
        S_tilde=S_tilde,
        S_tilde_exact=S_tilde_exact,
        magnitude_error=magnitude_error,
        phase_error=phase_error,
        taylor_coeffs=taylor_coeffs,
        estimated_order_of_accuracy=order,
        derivative_order=int(derivative_order),
        scheme_name=scheme_name,
    )


def _angular_unit_vectors(dims: int, n_angular: int) -> np.ndarray:
    """Equiangular circle for ``dims = 2``, Fibonacci sphere for ``dims = 3``."""
    if dims == 2:
        theta = np.linspace(0.0, 2.0 * np.pi, n_angular, endpoint=False)
        return np.stack([np.cos(theta), np.sin(theta)], axis=1)
    if dims == 3:
        return fibonacci_sphere(n_angular)
    raise ValueError(f"isotropy analysis requires dims in (2, 3), got {dims}")


def analyze_stencil_isotropy(
    stencil_op: Callable[[np.ndarray, float], np.ndarray],
    *,
    derivative_order: int,
    dims: Literal[2, 3],
    n_k_radial: int = 32,
    n_k_angular: int = 64,
    k_max: float | None = None,
    n_grid: int = 256,
    dx: float = 1.0,
) -> IsotropyReport:
    """Sample ``S̃`` on ``n_k_radial`` shells up to ``k_max`` (default ``π/dx``) and
    ``n_k_angular`` directions each.

    ``derivative_order`` does not enter the anisotropy index.
    """
    if dims not in (2, 3):
        raise ValueError(f"dims must be 2 or 3, got {dims}")
    if k_max is None:
        k_max = float(np.pi / dx)

    k_radial = np.linspace(0.0, k_max, n_k_radial, dtype=np.float64)
    directions = _angular_unit_vectors(int(dims), int(n_k_angular))

    aniso = np.zeros(n_k_radial, dtype=np.float64)
    worst_dir = np.zeros((n_k_radial, dims), dtype=np.float64)
    S_tilde_polar = np.zeros((n_k_radial, n_k_angular), dtype=np.complex128)

    for i_k, k_mag in enumerate(k_radial):
        if k_mag == 0.0:
            aniso[i_k] = 0.0
            worst_dir[i_k] = directions[0]
            S_tilde_polar[i_k, :] = 0.0
            continue
        S_mags = np.empty(n_k_angular, dtype=np.float64)
        S_complex = np.empty(n_k_angular, dtype=np.complex128)
        for j, u in enumerate(directions):
            k_vec = k_mag * u
            S = _apply_stencil_to_plane_wave_nd(stencil_op, k_vec, n_grid, dx)
            S_complex[j] = S
            S_mags[j] = abs(S)
        S_tilde_polar[i_k, :] = S_complex
        mean_mag = S_mags.mean()
        std_mag = S_mags.std()
        if mean_mag > 0.0:
            aniso[i_k] = std_mag / mean_mag
        else:
            aniso[i_k] = 0.0
        dev = np.abs(S_mags - mean_mag)
        j_worst = int(np.argmax(dev))
        worst_dir[i_k] = directions[j_worst]

    return IsotropyReport(
        k_radial_values=k_radial,
        anisotropy_index=aniso,
        worst_anisotropy_direction=worst_dir,
        S_tilde_polar=S_tilde_polar,
        directions=directions,
        dims=int(dims),
        n_k_radial=int(n_k_radial),
        n_k_angular=int(n_k_angular),
    )


def plot_fourier_response(report: FourierReport, *, ax: Axes | None = None) -> Figure:
    """Plot ``|S̃(k)|`` and the phase error; ``ax`` is ignored."""
    _ = ax
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(
        report.k_values,
        np.abs(report.S_tilde),
        label="|S̃(k)| (measured)",
        lw=1.5,
    )
    axes[0].plot(
        report.k_values,
        np.abs(report.S_tilde_exact),
        ls="--",
        label="|S̃_exact(k)|",
        lw=1.0,
    )
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("|S̃(k)|")
    axes[0].set_title("Magnitude response")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(report.k_values, report.phase_error, lw=1.5)
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("phase error (rad)")
    axes[1].set_title("Phase error")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(
        f"Modified-wavenumber: {report.scheme_name or 'stencil'}"
        f" (order m={report.derivative_order})"
    )
    fig.tight_layout()
    return fig


def plot_isotropy_polar(
    report: IsotropyReport,
    *,
    k_fraction: float = 0.5,
    k_index: int | None = None,
) -> Figure:
    """Polar plot of ``|S̃|`` on one shell (``k_index``, else ``k_fraction`` of the range).

    Raises:
        NotImplementedError: ``dims != 2``.
    """
    if not (0.0 < k_fraction <= 1.0):
        raise ValueError(f"k_fraction must lie in (0, 1], got {k_fraction}")
    if report.dims != 2:
        raise NotImplementedError(
            f"plot_isotropy_polar is 2-D only; got dims={report.dims}.  "
            "Use plot_isotropy_contour for a planar slice or "
            "plot_anisotropy_index for the radial-shell profile."
        )
    n_kr = report.n_k_radial
    i_k = round(k_fraction * (n_kr - 1)) if k_index is None else int(k_index)
    i_k = max(1, min(n_kr - 1, i_k))

    theta = np.arctan2(report.directions[:, 1], report.directions[:, 0])
    order = np.argsort(theta)
    theta_sorted = theta[order]
    mags_sorted = np.abs(report.S_tilde_polar[i_k, order])
    theta_closed = np.concatenate([theta_sorted, theta_sorted[:1] + 2.0 * np.pi])
    mags_closed = np.concatenate([mags_sorted, mags_sorted[:1]])

    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="polar")
    ax.plot(theta_closed, mags_closed, lw=1.5)
    k_mag = float(report.k_radial_values[i_k])
    k_max = float(report.k_radial_values.max())
    frac = k_mag / k_max if k_max > 0.0 else 0.0
    ax.set_title(
        f"|S̃(k_vec)| at |k|/k_max = {frac:.2f} (shell {i_k}/{n_kr - 1}, "
        f"anisotropy_index = {report.anisotropy_index[i_k]:.3g})"
    )
    fig.tight_layout()
    return fig


def plot_isotropy_contour(report: IsotropyReport, *, slice_axis: int | None = None) -> Figure:
    """Filled contours of ``|S̃(k_x, k_y)|`` on the report's polar sample lattice.

    Raises:
        NotImplementedError: ``dims != 2`` (the Fibonacci lattice has no coplanar ring).
    """
    _ = slice_axis
    if report.dims != 2:
        raise NotImplementedError(
            f"plot_isotropy_contour is 2-D only; got dims={report.dims}.  "
            "Rerun analyze_stencil_isotropy with dims=2 on a planar "
            "projection of the stencil to recover a (k_x, k_y) view."
        )
    k_r = report.k_radial_values
    dirs = report.directions
    kx = k_r[:, None] * dirs[None, :, 0]
    ky = k_r[:, None] * dirs[None, :, 1]
    mag = np.abs(report.S_tilde_polar)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    cf = ax.contourf(kx, ky, mag, levels=20, cmap="viridis")
    ax.contour(kx, ky, mag, levels=10, colors="k", linewidths=0.4, alpha=0.4)
    fig.colorbar(cf, ax=ax, label="|S̃(k_x, k_y)|")
    ax.set_xlabel("k_x")
    ax.set_ylabel("k_y")
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(
        f"|S̃(k_x, k_y)| contour (dims={report.dims}, "
        f"n_k_radial={report.n_k_radial}, n_k_angular={report.n_k_angular})"
    )
    fig.tight_layout()
    return fig


def plot_anisotropy_index(reports: dict[str, IsotropyReport]) -> Figure:
    """Overlay the anisotropy index against ``|k| / max|k|`` for several stencils."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, rep in reports.items():
        k_ny = float(rep.k_radial_values.max())
        if k_ny == 0.0:
            continue
        ax.plot(
            rep.k_radial_values / k_ny,
            rep.anisotropy_index,
            label=name,
            lw=1.5,
        )
    ax.set_xlabel("|k| / k_Nyquist")
    ax.set_ylabel("anisotropy_index")
    ax.set_title("Anisotropy index — stencil comparison")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def compare_stencils_fourier(
    reports: dict[str, FourierReport],
) -> Figure:
    """Overlay magnitude and phase error of several reports; the exact curve is the first report's."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, rep in reports.items():
        axes[0].plot(rep.k_values, np.abs(rep.S_tilde), label=name, lw=1.5)
        axes[1].plot(rep.k_values, rep.phase_error, label=name, lw=1.5)
    first = next(iter(reports.values()))
    axes[0].plot(
        first.k_values,
        np.abs(first.S_tilde_exact),
        ls="--",
        color="k",
        lw=1.0,
        label="|S̃_exact|",
    )
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("|S̃(k)|")
    axes[0].set_title("Magnitude")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("phase error")
    axes[1].set_title("Phase error")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")
    fig.suptitle("Fourier-domain stencil comparison")
    fig.tight_layout()
    return fig
