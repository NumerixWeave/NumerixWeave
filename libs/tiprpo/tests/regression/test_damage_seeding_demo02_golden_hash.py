"""Golden for the damage-seeding demo 02 penny-crack and curved-band seeds.

The committed ``_golden/demo02_seeds.npz`` holds per-field f64 reductions plus a
strided subsample (the full fields are ~7.5 MB), compared at rtol=1e-10.
Regenerate with ``_capture_demo02_golden.py`` only for a reviewed numerics change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tiprpo.pre.damage_seeding import PF_PatternSeeder, PFCZMSeederFFT

GOLDEN = Path(__file__).resolve().parents[1] / "_golden" / "demo02_seeds.npz"

# ~4096 strided points span the crack band and the quiet far field.
_SUBSAMPLE_TARGET = 4096


def summarize_field(field: np.ndarray) -> dict[str, np.ndarray]:
    """f64 reductions (sum, L2, min, max, mean) plus a fixed-stride subsample; no counts."""
    flat = np.ascontiguousarray(field).ravel()
    stats = np.array(
        [flat.sum(), float(np.linalg.norm(flat)), flat.min(), flat.max(), flat.mean()],
        dtype=np.float64,
    )
    step = max(1, flat.size // _SUBSAMPLE_TARGET)
    sample = flat[::step].copy()
    return {"stats": stats, "sample": sample}


def compute_demo02_seeds() -> dict[str, np.ndarray]:
    """Demo-02 penny and curved-band seed fields (shared with the capture script)."""
    ell0 = 0.5e-3
    spacing = ell0 / 3.0
    seeder = PFCZMSeederFFT(ell0=ell0, Gf=100.0, ft=3.0e6, E0=30.0e9)
    patterns = PF_PatternSeeder(seeder)

    penny_shape = (96, 96, 96)
    penny_axis = np.arange(penny_shape[0], dtype=float) * spacing
    X, Y, Z = np.meshgrid(penny_axis, penny_axis, penny_axis, indexing="ij")
    penny_points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    penny_centre = np.array(penny_shape, dtype=float) * spacing * 0.5
    penny = patterns.run_penny(
        d0=0.98,
        xyz=penny_centre,
        Npoints=penny_points,
        center=penny_centre,
        normal=np.array([0.0, 0.0, 1.0]),
        radius=6.0 * ell0,
        ell0=ell0,
        profile="gaussian",
        grid_size=penny_shape,
        spacing=spacing,
        residual_tol=1e-4,
    ).result.d_points

    curved_shape = (96, 96, 64)
    curved_axes = [np.arange(size, dtype=float) * spacing for size in curved_shape]
    X, Y, Z = np.meshgrid(*curved_axes, indexing="ij")
    curved_points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    curved_centre = np.array(curved_shape, dtype=float) * spacing * 0.5
    curved = patterns.run_curved_band(
        d0=0.99,
        xyz=curved_centre,
        Npoints=curved_points,
        center=curved_centre,
        normal=np.array([0.0, 0.0, 1.0]),
        radius=10.0 * ell0,
        tx=1.5 * ell0,
        ty=1.0e3 * ell0,
        tz=ell0,
        ell0=ell0,
        profile="gaussian",
        grid_size=curved_shape,
        spacing=spacing,
        residual_tol=1e-4,
    ).result.d_points

    return {"penny": penny, "curved": curved}


def test_demo02_seeds_match_the_golden():
    assert GOLDEN.is_file(), (
        f"golden baseline missing: {GOLDEN}; regenerate with _capture_demo02_golden.py"
    )
    fields = compute_demo02_seeds()

    assert fields["penny"].dtype == np.float64
    assert fields["curved"].dtype == np.float64

    with np.load(GOLDEN) as golden:
        for name in ("penny", "curved"):
            summary = summarize_field(fields[name])
            np.testing.assert_allclose(
                summary["stats"],
                golden[f"{name}_stats"],
                rtol=1e-10,
                atol=1e-12,
                err_msg=f"{name} summary-stat drift",
            )
            np.testing.assert_allclose(
                summary["sample"],
                golden[f"{name}_sample"],
                rtol=1e-10,
                atol=1e-12,
                err_msg=f"{name} subsample drift",
            )
