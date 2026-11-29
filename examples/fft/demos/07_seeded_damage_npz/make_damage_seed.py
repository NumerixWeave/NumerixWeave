"""Generate the seeded-flaw ``damage_seed.npz`` for demo 07.

Produces a ``(nx, ny, nz)`` float64 ``damage`` array carrying a smooth
planar-notch phase-field seed: a thin crack plane (normal along ``x``,
the loading axis) spanning half the ``y`` extent, with a Gaussian
falloff away from the plane and a rounded, radially-smoothed crack
tip. This is the ``physics.damage.initial_damage[].type: voxel`` input
consumed by ``run.py`` via ``config.yaml`` (see
``tifft.Sim_managers.config.schema.InitialDamageVoxelConfig`` and
``tifft.Sim_managers.initial_damage._load_voxel_npz``).

Peak seed value ``D0 = 0.9`` sits below 1.0 so the box-constrained
phi-solver (FISTA) still has room to drive the flaw to full separation
under load; the crack-plane half-width (``SEED_ELL``) and tip-rounding
radius (``TIP_ELL``) are both O(1 voxel) so the seed is sharp relative
to the phase-field length scale ``ell`` in ``config.yaml`` (2 voxels),
letting the PF operator do the physical regularization rather than the
seed itself.

Run from anywhere:

    uv run python examples/fft/demos/07_seeded_damage_npz/make_damage_seed.py

The committed ``damage_seed.npz`` is the deterministic output of this
script (``GRID = (32, 32, 16)``, matching ``config.yaml``'s
``grid.dims``); re-run it only if you change the notch geometry.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

GRID = (32, 32, 16)  # voxels; matches config.yaml grid.dims
SPACING = 0.0625  # matches config.yaml grid.spacing
D0 = 0.9  # peak seeded damage (leaves room for FISTA to grow it toward 1.0)
SEED_ELL = SPACING  # crack-plane half-width (1 voxel): thin relative to PF ell
TIP_ELL = 2.0 * SPACING  # crack-tip rounding radius (2 voxels)


def make_planar_notch(
    grid: tuple[int, int, int] = GRID,
    spacing: float = SPACING,
    d0: float = D0,
    seed_ell: float = SEED_ELL,
    tip_ell: float = TIP_ELL,
) -> np.ndarray:
    """Return a ``(nx, ny, nz)`` seeded-damage array for a planar notch.

    The notch lies in the plane ``x == xc`` (normal along the ``x``
    loading axis, so uniaxial ``eps_xx`` tension opens it in Mode I)
    and spans ``y <= yc`` (half the domain, all of ``z``) so it
    terminates in a finite crack tip at ``y == yc`` rather than
    spanning the full periodic cross-section.
    """
    nx, ny, nz = grid
    xs = (np.arange(nx) + 0.5) * spacing
    ys = (np.arange(ny) + 0.5) * spacing
    zs = (np.arange(nz) + 0.5) * spacing
    x, y, _z = np.meshgrid(xs, ys, zs, indexing="ij")

    xc = xs[nx // 2]
    yc = ys[ny // 2 - 1]

    dx = x - xc
    in_crack = y <= yc
    dy_beyond_tip = np.where(in_crack, 0.0, y - yc)

    r2 = dx**2 + dy_beyond_tip**2
    ell = np.where(in_crack, seed_ell, tip_ell)
    d = d0 * np.exp(-r2 / ell**2)
    return d


def main() -> None:
    damage = make_planar_notch()
    out = Path(__file__).parent / "damage_seed.npz"
    np.savez_compressed(out, damage=damage)
    print(f"wrote {out}  shape={damage.shape}  max={damage.max():.3f}")
    print(f"seeded voxel fraction (d > 0.01) = {float(np.mean(damage > 0.01)):.4f}")


if __name__ == "__main__":
    main()
