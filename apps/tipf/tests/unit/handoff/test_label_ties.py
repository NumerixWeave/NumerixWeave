"""``dump_label_handoff`` labels a rounding-level tie with the lowest phase index.

A mirror-symmetric two-grain state has a row where ``phi_0 == phi_1`` up to rounding;
backends differ in that rounding, and a plain ``argmax`` labelled the row by whichever
phase the ulp noise favoured (pf/01a, pf/01b on CUDA vs arm64).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tipf.Sim_managers.handoff import LABEL_FILENAME, LABEL_TIE_ATOL, dump_label_handoff

_NX, _NY = 8, 9  # odd ny: row 4 is the mirror row


def _mirror_phis() -> np.ndarray:
    """Grain 0 above and grain 1 below the mirror row ``y = 4``; phase 2 absent."""
    y = np.arange(_NY, dtype=np.float64)
    phi0_y = 0.5 * (1.0 + np.tanh(0.75 * (y - (_NY - 1) / 2)))
    phi0 = np.broadcast_to(phi0_y, (_NX, _NY))
    phis = np.stack([phi0, phi0[:, ::-1], np.zeros((_NX, _NY))], axis=-1)
    assert np.array_equal(phis[..., 0], phis[:, ::-1, 1])
    return phis


def _ulp_noise(phis: np.ndarray, seed: int) -> np.ndarray:
    """Move each fraction of phases 0 and 1 by -1, 0 or +1 ulp."""
    steps = np.random.default_rng(seed).integers(-1, 2, size=phis.shape)
    steps[..., 2] = 0
    up = np.nextafter(phis, np.inf)
    down = np.nextafter(phis, -np.inf)
    return np.where(steps > 0, up, np.where(steps < 0, down, phis))


def _labels(phis: np.ndarray, tmp_path: Path, tag: str) -> np.ndarray:
    path = tmp_path / f"{tag}_{LABEL_FILENAME}"
    dump_label_handoff(path, phis)
    with np.load(path) as data:
        return data["phase"]


@pytest.mark.parametrize("seed", range(4))
def test_mirror_tie_labels_are_noise_independent(tmp_path: Path, seed: int) -> None:
    clean = _mirror_phis()
    reference = _labels(clean, tmp_path, "clean")
    np.testing.assert_array_equal(reference[:, _NY // 2], 0)  # tie: lowest index
    np.testing.assert_array_equal(reference[:, : _NY // 2], 1)
    np.testing.assert_array_equal(reference[:, _NY // 2 + 1 :], 0)

    noisy = _ulp_noise(clean, seed)
    assert np.abs(noisy - clean).max() < LABEL_TIE_ATOL
    np.testing.assert_array_equal(_labels(noisy, tmp_path, f"noisy{seed}"), reference)


def test_plain_argmax_flips_on_the_noise() -> None:
    """Non-vacuity: the same noise moves a plain ``argmax`` off the tie label."""
    clean = _mirror_phis()
    flipped = [
        bool((np.argmax(_ulp_noise(clean, seed), axis=-1)[:, _NY // 2] != 0).any())
        for seed in range(4)
    ]
    assert any(flipped)


def test_resolved_difference_still_picks_the_maximum(tmp_path: Path) -> None:
    """A gap well above LABEL_TIE_ATOL is not a tie."""
    phis = np.array([[[0.5 - 1.0e-6, 0.5 + 1.0e-6, 0.0], [0.2, 0.3, 0.5]]])
    np.testing.assert_array_equal(_labels(phis, tmp_path, "gap"), [[1, 2]])
