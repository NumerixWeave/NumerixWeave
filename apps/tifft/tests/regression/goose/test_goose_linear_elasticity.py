"""tifft vs GooseFFT small-strain linear elasticity (31^3, demo 03): homogenized <sig>/<eps> match the golden.

Reference: GooseFFT ``small-strain/linear-elasticity.py`` (tdegeus/GooseFFT, MIT).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
DEMO = REPO / "examples/fft/demos/03_linear_elasticity_homogenization"
DATA = REPO / "apps/tifft/tests/regression/data"
SUMMARY = DATA / "goose_linear_elasticity_summary.npz"
PHASE = DATA / "goose_linear_elasticity_phase.npz"


def test_demo_microstructure_matches_golden_phase() -> None:
    demo_phase = np.load(DEMO / "microstructure.npz")["phase"]
    gold_phase = np.load(PHASE)["phase"]
    np.testing.assert_array_equal(demo_phase, gold_phase)


def test_homogenized_stress_matches_goose(run_homogenization, tmp_path: Path) -> None:
    g = np.load(SUMMARY)
    res = run_homogenization(DEMO, tmp_path)

    # Applied macro strain is reproduced exactly (eps_xy = 0.01).
    np.testing.assert_allclose(res["eps"], g["eps_hom"], rtol=1e-6, atol=1e-9)
    # Homogenized shear stress matches the reference (<sig_xy> ~= 8.0594e-3).
    np.testing.assert_allclose(res["sig"], g["sig_hom"], rtol=1e-5, atol=1e-7)
