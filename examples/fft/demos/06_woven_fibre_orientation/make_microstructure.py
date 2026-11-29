"""Generate the plain-weave tow microstructure for demo 06.

Produces ``microstructure.npz`` with an integer ``phase`` array on the demo grid:

    phase 0  — isotropic matrix (Neo-Hookean / J2-elastic background)
    phase 1  — warp tows  (fibre axis tilted +theta in-plane, +crimp out-of-plane)
    phase 2  — weft tows   (fibre axis tilted -theta in-plane, -crimp out-of-plane)

The weave is a classic plain (1/1) interlace: warp tows run along ``y`` in
``x``-columns, weft tows run along ``x`` in ``y``-rows, and successive columns
swap which z-layer they occupy so the two tow families pass over/under one
another. This is the *geometry* only — the per-tow fibre **orientation** is
supplied separately by the ``orientation`` palette in ``config.yaml`` (the
per-phase ``orient_id == f(mat_id)`` mechanism from P4-1), NOT baked into the
voxel array. See ``README.md`` (Orientation source) for the rationale.

Run from anywhere:

    uv run python examples/fft/demos/06_woven_fibre_orientation/make_microstructure.py

The committed ``microstructure.npz`` is the deterministic output of this script
(``GRID = (24, 24, 24)``); re-run it only if you change the weave geometry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

GRID = (24, 24, 24)  # voxels; small enough for a quick CPU finite-strain solve.
TOW_WIDTH = 4  # tow cross-section width (voxels)
TOW_GAP = 1  # matrix gap between adjacent tows (voxels)
TOW_THICK = 3  # tow thickness in z (voxels per layer)


def make_plain_weave(
    grid: tuple[int, int, int] = GRID,
    tow_width: int = TOW_WIDTH,
    tow_gap: int = TOW_GAP,
    tow_thick: int = TOW_THICK,
) -> np.ndarray:
    """Return an integer phase array (0 matrix, 1 warp, 2 weft) for a plain weave."""
    nx, ny, nz = grid
    phase = np.zeros(grid, dtype=np.int32)  # 0 = matrix everywhere to start
    period = tow_width + tow_gap
    z_mid = nz // 2
    z_up = z_mid + 1  # upper interlace layer
    z_dn = z_mid - tow_thick  # lower interlace layer

    # Warp tows: constant-x bands spanning all y. Even columns ride the upper
    # layer, odd columns ride the lower layer (the 1/1 interlace).
    for ci, xs in enumerate(range(tow_gap, nx - tow_width, period)):
        z0 = z_up if (ci % 2 == 0) else z_dn
        phase[xs : xs + tow_width, :, z0 : z0 + tow_thick] = 1

    # Weft tows: constant-y bands spanning all x, on the OPPOSITE layer to the
    # warp at each crossover so the families interlace. Only fill voxels that are
    # still matrix (do not overwrite a warp tow at a crossover).
    for ci, ys in enumerate(range(tow_gap, ny - tow_width, period)):
        z0 = z_dn if (ci % 2 == 0) else z_up
        block = phase[:, ys : ys + tow_width, z0 : z0 + tow_thick]
        block[block == 0] = 2
        phase[:, ys : ys + tow_width, z0 : z0 + tow_thick] = block

    return phase


def main() -> None:
    phase = make_plain_weave()
    out = Path(__file__).parent / "microstructure.npz"
    np.savez_compressed(out, phase=phase)
    frac = [float(np.mean(phase == i)) for i in (0, 1, 2)]
    print(f"wrote {out}  shape={phase.shape}")
    print(f"volume fractions  matrix={frac[0]:.3f}  warp={frac[1]:.3f}  weft={frac[2]:.3f}")


if __name__ == "__main__":
    main()
