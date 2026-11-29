"""tifft vs GooseFFT finite-strain St. Venant-Kirchhoff hyperelasticity (31^3, demo 05).

Homogenized <P>/<F> under the single large shear F[0,1]+=1 match the golden to ~1e-5.
Reference: GooseFFT ``finite-strain/hyperelasticity.py`` (tdegeus/GooseFFT, MIT).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[5]
DEMO = REPO / "examples/fft/demos/05_hyperelasticity_homogenization"
DATA = REPO / "apps/tifft/tests/regression/data"
SUMMARY = DATA / "goose_hyperelasticity_summary.npz"
PHASE = DATA / "goose_hyperelasticity_phase.npz"


class TestGooseHyperelasticity:
    def test_demo_microstructure_matches_golden_phase(self) -> None:
        demo_phase = np.load(DEMO / "microstructure.npz")["phase"]
        gold_phase = np.load(PHASE)["phase"]
        np.testing.assert_array_equal(demo_phase, gold_phase)

    def test_homogenized_pk1_matches_goose(self, run_homogenization_pk1, tmp_path: Path) -> None:
        g = np.load(SUMMARY)
        res = run_homogenization_pk1(DEMO, tmp_path)

        # Applied macro deformation gradient is reproduced exactly: <F> = I+DbarF
        # with the single large shear <F[0,1]> = 1.0 (the Green projector
        # preserves the macro mean to the CG tolerance).
        np.testing.assert_allclose(res["F"], g["F_hom"], rtol=1e-5, atol=1e-9)
        assert res["F"][0, 1] == pytest.approx(1.0, rel=1e-5)

        # Homogenized 1st Piola–Kirchhoff stress matches the reference golden
        # (<P[0,1]> ≈ 1.1342, <P[0,0]> ≈ 0.7183).
        np.testing.assert_allclose(res["P"], g["P_hom"], rtol=1e-5, atol=1e-6)
        assert res["P"][0, 1] == pytest.approx(1.13418, rel=1e-4)
        assert res["P"][0, 0] == pytest.approx(0.71826, rel=1e-4)
