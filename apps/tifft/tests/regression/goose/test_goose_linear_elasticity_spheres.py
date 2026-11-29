"""tifft vs GooseFFT linear elasticity on a 32^3 even grid with seeded spheres (demo 04).

The even grid exercises the Nyquist path; the random spheres give a full homogenized tensor.
Reference: GooseFFT ``small-strain/spherical-inclusions/linear_elasticity_even.py`` (MIT).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
DEMO = REPO / "examples/fft/demos/04_linear_elasticity_spheres"
DATA = REPO / "apps/tifft/tests/regression/data"
SUMMARY = DATA / "goose_le_spheres_even_summary.npz"
PHASE = DATA / "goose_le_spheres_even_phase.npz"


def test_demo_microstructure_matches_golden_phase() -> None:
    demo_phase = np.load(DEMO / "microstructure.npz")["phase"]
    gold_phase = np.load(PHASE)["phase"]
    np.testing.assert_array_equal(demo_phase, gold_phase)


def test_homogenized_stress_matches_goose(run_homogenization, tmp_path: Path) -> None:
    """The full 3x3 tensor is checked: the random spheres make the off-shear terms physical."""
    g = np.load(SUMMARY)
    res = run_homogenization(DEMO, tmp_path)

    np.testing.assert_allclose(res["eps"], g["eps_hom"], rtol=1e-6, atol=1e-9)
    # atol covers the ~1e-5 off-shear components (dominant <sig_xy> ~= 1.16e-2).
    np.testing.assert_allclose(res["sig"], g["sig_hom"], rtol=1e-5, atol=1e-7)
