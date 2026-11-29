"""Integer phase-array sources for FFT/FD micromechanics.

Entry points: :func:`random_spheres` (seeded rejection sampling of non-overlapping
spheres), :func:`voxel_file` and :func:`voxel_file_spacing` (``.npz`` loaders).
Arrays are indexed ``(nx, ny, nz)``; phase 0 is the matrix.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

# Above this volume fraction rejection sampling gets slow; it still terminates.
_VOLUME_FRACTION_SOFT_CAP: float = 0.6


def _create_bin_sphere(
    matrix_size: tuple[int, int, int],
    center: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Return a 0/1 mask of voxels within ``radius`` of ``center`` (voxel units)."""
    coords = np.ogrid[: matrix_size[0], : matrix_size[1], : matrix_size[2]]
    distance = np.sqrt(
        (coords[0] - center[0]) ** 2 + (coords[1] - center[1]) ** 2 + (coords[2] - center[2]) ** 2
    )
    return 1 * (distance <= radius)


def random_spheres(
    dims: tuple[int, int, int],
    nphases: int,
    volume_fraction: float,
    r_min: float,
    r_max: float,
    seed: int,
) -> np.ndarray:
    """Generate a 3-D phase array of randomly placed, non-overlapping spheres.

    Matrix is phase 0; each accepted sphere gets phase 1 (``nphases == 2``) or a
    uniform draw from ``[1, nphases)``. Sampling stops once the inclusion volume
    fraction exceeds ``volume_fraction``; above 0.6 a ``UserWarning`` is issued.
    Radii are voxel units; centres are drawn in ``[-1, dims[i] - 1)`` so edge
    spheres may overhang the lower index. Identical ``seed`` gives identical output.

    Raises:
        ValueError: ``volume_fraction`` outside ``(0, 1)``, ``r_min > r_max`` or
            ``nphases < 2``.
    """
    if nphases < 2:
        raise ValueError(f"nphases must be >= 2 (got {nphases})")
    if not (0.0 < volume_fraction < 1.0):
        raise ValueError(f"volume_fraction must lie in (0, 1) (got {volume_fraction})")
    if r_min > r_max:
        raise ValueError(f"r_min ({r_min}) must be <= r_max ({r_max})")

    if volume_fraction > _VOLUME_FRACTION_SOFT_CAP:
        warnings.warn(
            "rejection sampling slow above target=0.6 "
            f"(requested volume_fraction={volume_fraction})",
            UserWarning,
            stacklevel=2,
        )

    rng = np.random.default_rng(seed)
    micro_phase = np.zeros(dims, dtype=np.int32)
    n_voxels = micro_phase.size

    while int((micro_phase != 0).sum()) / n_voxels <= volume_fraction:
        r = float(rng.uniform(low=r_min, high=r_max))
        sphere_center = np.array(
            [
                rng.integers(low=-1, high=dims[0] - 1),
                rng.integers(low=-1, high=dims[1] - 1),
                rng.integers(low=-1, high=dims[2] - 1),
            ]
        ).reshape(3, 1)
        sphere = _create_bin_sphere(dims, sphere_center, r)
        if np.any(micro_phase[sphere == 1] != 0):
            continue
        phase_label = 1 if nphases == 2 else int(rng.integers(low=1, high=nphases))
        micro_phase[sphere == 1] = phase_label

    return micro_phase


def voxel_file(path: str | Path) -> np.ndarray:
    """Load a phase array from an ``.npz`` (key ``phase``, else ``data``, else first).

    Non-integer data is cast to ``np.int32``.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"voxel file not found: {p}")

    if p.suffix.lower() != ".npz":
        raise ValueError(f"voxel_file expects a .npz path; got: {p}")

    with np.load(p) as archive:
        keys = list(archive.keys())
        if not keys:
            raise ValueError(f"npz archive is empty: {p}")
        for preferred in ("phase", "data"):
            if preferred in keys:
                arr = archive[preferred]
                break
        else:
            arr = archive[keys[0]]
        arr = np.array(arr)

    if not np.issubdtype(arr.dtype, np.integer):
        arr = arr.astype(np.int32)
    return arr


def voxel_file_spacing(path: str | Path) -> tuple[float, float, float] | None:
    """Return the optional advisory ``spacing`` ``(dx, dy, dz)`` of a voxel ``.npz``.

    Returns ``None`` when absent. The solver deck's grid spacing stays
    authoritative; this exists so callers can cross-check it. Raises
    ``ValueError`` unless ``spacing`` is three finite positive numbers.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"voxel file not found: {p}")
    if p.suffix.lower() != ".npz":
        raise ValueError(f"voxel_file_spacing expects a .npz path; got: {p}")

    with np.load(p) as archive:
        if "spacing" not in archive:
            return None
        spacing = np.asarray(archive["spacing"], dtype=np.float64).reshape(-1)

    if spacing.size != 3:
        raise ValueError(f"{p}: 'spacing' must hold 3 values (dx, dy, dz); got {spacing.size}")
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0.0):
        raise ValueError(
            f"{p}: 'spacing' must be finite and strictly positive; got {spacing.tolist()}"
        )
    return (float(spacing[0]), float(spacing[1]), float(spacing[2]))


__all__ = [
    "random_spheres",
    "voxel_file",
    "voxel_file_spacing",
]
