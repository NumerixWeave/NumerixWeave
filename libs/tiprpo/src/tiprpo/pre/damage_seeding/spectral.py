"""Pure spectral-grid helpers used by phase-field damage seeders.

Spacing is a scalar ``h`` (cubic voxels) or an ``(hx, hy, hz)`` triplet.
see lesson L229 (cubic fftfreq misweighted anisotropic grids)
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray
Spacing = float | tuple[float, float, float]


def _normalize_spacing(value: Spacing) -> tuple[float, float, float]:
    """Broadcast a scalar (or 0-d array) spacing to ``(h, h, h)``; pass a triplet through."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        scalar = float(value)
        return (scalar, scalar, scalar)
    if isinstance(value, (tuple, list, np.ndarray)):
        components = tuple(float(v) for v in value)
        if len(components) != 3:
            raise ValueError(
                "spacing must be a scalar or a length-3 (hx, hy, hz) sequence; "
                f"got {len(components)} values."
            )
        return components
    scalar = float(value)
    return (scalar, scalar, scalar)


def _coerce_spacing(value: Spacing) -> Spacing:
    """Validate a finite, positive spacing; return a float for scalar input, else a triplet."""
    is_scalar = not isinstance(value, (tuple, list, np.ndarray)) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    )
    hx, hy, hz = _normalize_spacing(value)
    if not (np.isfinite(hx) and np.isfinite(hy) and np.isfinite(hz)):
        raise ValueError("spacing must be finite.")
    if hx <= 0.0 or hy <= 0.0 or hz <= 0.0:
        raise ValueError(
            "spacing must be > 0." if is_scalar else "spacing must be > 0 on every axis."
        )
    return hx if is_scalar else (hx, hy, hz)


def _make_xyz_mesh(
    origin: Array, h: Spacing, shape: tuple[int, int, int], ds: int
) -> tuple[Array, Array, Array]:
    """Return a downsampled uniform-grid mesh for visualization."""
    hx, hy, hz = _normalize_spacing(h)
    nx, ny, nz = shape
    ix = np.arange(0, nx, ds)
    iy = np.arange(0, ny, ds)
    iz = np.arange(0, nz, ds)
    X = origin[0] + ix[:, None, None] * hx
    Y = origin[1] + iy[None, :, None] * hy
    Z = origin[2] + iz[None, None, :] * hz
    grid_shape = (len(ix), len(iy), len(iz))
    return (
        np.broadcast_to(X, grid_shape),
        np.broadcast_to(Y, grid_shape),
        np.broadcast_to(Z, grid_shape),
    )


def _fft_grad_and_lap(d_grid: Array, h: Spacing) -> tuple[Array, Array]:
    """Evaluate the periodic FFT gradient and Laplacian of a scalar grid."""
    hx, hy, hz = _normalize_spacing(h)
    nx, ny, nz = d_grid.shape
    d_hat = np.fft.fftn(d_grid)
    kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=hx)
    ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=hy)
    kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=hz)
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = KX * KX + KY * KY + KZ * KZ
    grad = np.stack(
        (
            np.fft.ifftn(1j * KX * d_hat).real,
            np.fft.ifftn(1j * KY * d_hat).real,
            np.fft.ifftn(1j * KZ * d_hat).real,
        ),
        axis=-1,
    )
    return grad, np.fft.ifftn(-k2 * d_hat).real


def _trilinear_interpolate(
    *, grid_values: Array, origin: Array, h: Spacing, points: Array
) -> Array:
    """Interpolate scalar values from a uniform three-dimensional grid.

    Points outside the grid take the value of the nearest boundary point (the cell
    weights are clamped to [0, 1]); they are never linearly extrapolated, so a seed
    field stays within the range of its grid values.
    """
    gv = np.asarray(grid_values, dtype=float)
    if gv.ndim != 3:
        raise ValueError("grid_values must be a 3D scalar grid.")

    hx, hy, hz = _normalize_spacing(h)
    nx, ny, nz = gv.shape
    p = np.asarray(points, dtype=float)
    fx = (p[:, 0] - origin[0]) / hx
    fy = (p[:, 1] - origin[1]) / hy
    fz = (p[:, 2] - origin[2]) / hz
    i0 = np.clip(np.floor(fx).astype(int), 0, nx - 2)
    j0 = np.clip(np.floor(fy).astype(int), 0, ny - 2)
    k0 = np.clip(np.floor(fz).astype(int), 0, nz - 2)
    tx = np.clip(fx - i0, 0.0, 1.0)
    ty = np.clip(fy - j0, 0.0, 1.0)
    tz = np.clip(fz - k0, 0.0, 1.0)
    i1, j1, k1 = i0 + 1, j0 + 1, k0 + 1

    c000, c100 = gv[i0, j0, k0], gv[i1, j0, k0]
    c010, c110 = gv[i0, j1, k0], gv[i1, j1, k0]
    c001, c101 = gv[i0, j0, k1], gv[i1, j0, k1]
    c011, c111 = gv[i0, j1, k1], gv[i1, j1, k1]
    c00 = c000 * (1 - tx) + c100 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    return (c00 * (1 - ty) + c10 * ty) * (1 - tz) + (c01 * (1 - ty) + c11 * ty) * tz


def _normalize_band_cells(value: int | tuple[int, int, int]) -> tuple[int, int, int]:
    """Broadcast a scalar band-cell width to ``(bx, by, bz)``, or pass a triplet through."""
    if isinstance(value, (tuple, list, np.ndarray)):
        components = tuple(int(v) for v in value)
        if len(components) != 3:
            raise ValueError(
                "band_cells must be a scalar or a length-3 (bx, by, bz) sequence; "
                f"got {len(components)} values."
            )
        return components
    scalar = int(value)
    return (scalar, scalar, scalar)


def _make_edge_window(shape: tuple[int, int, int], band_cells: int | tuple[int, int, int]) -> Array:
    """Cosine-taper window damping all faces; ``band_cells`` in voxels, scalar or per axis."""

    def taper_1d(n: int, band: int) -> Array:
        taper = np.ones(n, dtype=float)
        # Cap at n // 2: wider bands make the two ramps overlap (or fail to broadcast).
        band = max(min(int(band), n // 2), 1)
        ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, band)))
        taper[:band] = ramp
        taper[-band:] = ramp[::-1]
        return taper

    bx, by, bz = _normalize_band_cells(band_cells)
    nx, ny, nz = shape
    return (
        taper_1d(nx, bx)[:, None, None]
        * taper_1d(ny, by)[None, :, None]
        * taper_1d(nz, bz)[None, None, :]
    )
