"""Demo 26 postprocess: the shear-band count of a ring is a prominence count of d_s peaks."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMO_DIR = _REPO_ROOT / "examples" / "fem" / "demos" / "26_zhang2023_expanding_shell"


@pytest.fixture(scope="module")
def pp():
    spec = importlib.util.spec_from_file_location("postprocess_26", _DEMO_DIR / "postprocess.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ring(n: int, centers: list[int], background: float, width: int = 3) -> np.ndarray:
    """Triangular bands (peak 1.0, half-width ``width`` samples) on a flat background."""
    x = np.full(n, background)
    for c in centers:
        for k in range(-width, width + 1):
            if 0 <= c + k < n:
                x[c + k] = max(
                    x[c + k], background + (1.0 - background) * (1 - abs(k) / (width + 1))
                )
    return x


CENTERS = [20, 45, 70, 95, 120]


def test_isolated_bands_on_zero_background(pp) -> None:
    assert pp.count_bands(_ring(150, CENTERS, 0.0)) == 5


def test_same_bands_on_a_damaged_background(pp) -> None:
    ring = _ring(150, CENTERS, 0.6)
    assert np.all(ring > 0.5)  # a d_s > 0.5 run count would see a single run
    assert pp.count_bands(ring) == 5


def test_flat_saturated_ring_has_no_band(pp) -> None:
    assert pp.count_bands(np.full(150, 0.95)) == 0
    assert pp.count_bands(np.zeros(150)) == 0


def test_peak_on_a_symmetry_plane_is_half_a_band(pp) -> None:
    ring = _ring(150, [0, 60, 149], 0.0)
    assert pp.count_bands(ring) == 0.5 + 1 + 0.5
    # a plateau touching the plane counts as the same half band
    plateau = _ring(150, [60], 0.0)
    plateau[:3] = 1.0
    assert pp.count_bands(plateau) == 0.5 + 1


def test_noise_below_the_prominence_threshold_is_ignored(pp) -> None:
    rng = np.random.default_rng(0)
    ring = 0.6 + rng.uniform(-0.05, 0.05, 400)  # peak-to-peak 0.1 < threshold
    assert pp.count_bands(ring) == 0
    ring = _ring(400, [100, 200, 300], 0.6) + rng.uniform(-0.03, 0.03, 400)
    assert pp.count_bands(ring) == 3
    assert pp.count_bands(ring, prominence=0.9) == 0


def test_damage_features_reports_background_and_both_planes(pp) -> None:
    """Three z planes: one ring per plane at 10 % depth, with count, median and hot fraction."""
    n_th, n_r = 60, 3
    th = np.linspace(0.0, 0.5 * np.pi, n_th)
    depths = np.array([0.0, 0.1, 1.0])
    rows = []
    for z in (0.0, 1e-5, 2e-5):
        for dep in depths:
            r = pp.R_INNER + dep * (pp.R_OUTER - pp.R_INNER)
            rows.append(np.column_stack([r * np.cos(th), r * np.sin(th), np.full(n_th, z)]))
    X = np.concatenate(rows)
    ds = np.zeros(len(X))
    ring_ds = _ring(n_th, [15, 30, 45], 0.6, width=2)
    for k in range(3):
        ds[(k * n_r + 1) * n_th : (k * n_r + 2) * n_th] = ring_ds
    frame = {
        "X": X,
        "step": 1,
        "time": 1e-6,
        "phi_shear": ds,
        "phi_spall": np.zeros(len(X)),
    }
    feats, _ = pp.damage_features(frame)
    for suffix in ("", "_mid_z"):
        assert feats[f"asb_bands_per_quarter{suffix}"] == 3
        assert feats[f"asb_background_ds_median{suffix}"] == pytest.approx(0.6)
        assert feats[f"asb_fraction_ds_gt_0p5{suffix}"] == pytest.approx(1.0)
    assert feats["asb_prominence_threshold"] == pp.ASB_PROMINENCE

    # two z levels (one element layer): a single value, no mid-plane keys
    keep = X[:, 2] < 1.5e-5
    one_layer = dict(frame, X=X[keep], phi_shear=ds[keep], phi_spall=np.zeros(keep.sum()))
    feats, _ = pp.damage_features(one_layer)
    assert "asb_bands_per_quarter_mid_z" not in feats
    assert feats["asb_bands_per_quarter"] == 3
