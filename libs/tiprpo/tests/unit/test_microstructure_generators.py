"""Voxel microstructure generators: ``random_spheres``, ``voxel_file`` and ``voxel_file_spacing``."""

from __future__ import annotations

import numpy as np
import pytest

from tiprpo.pre import voxel_file, voxel_file_spacing
from tiprpo.pre.microstructure import random_spheres

_SEED = 20260507


class TestRandomSpheres:
    def test_same_seed_reproduces_and_another_seed_differs(self) -> None:
        kwargs = {
            "dims": (32, 32, 32),
            "nphases": 2,
            "volume_fraction": 0.15,
            "r_min": 2.0,
            "r_max": 4.0,
            "seed": _SEED,
        }
        a = random_spheres(**kwargs)

        assert a.shape == (32, 32, 32)
        assert np.issubdtype(a.dtype, np.integer)
        assert np.array_equal(a, random_spheres(**kwargs))
        assert not np.array_equal(a, random_spheres(**{**kwargs, "seed": _SEED + 1}))

    def test_volume_fraction_within_five_percent(self) -> None:
        phase = random_spheres(
            dims=(64, 64, 64), nphases=2, volume_fraction=0.30, r_min=4.0, r_max=8.0, seed=_SEED
        )
        assert float((phase != 0).mean()) == pytest.approx(0.30, abs=0.05)

    def test_every_inclusion_phase_appears_and_labels_stay_in_range(self) -> None:
        nphases = 4
        phase = random_spheres(
            dims=(48, 48, 48),
            nphases=nphases,
            volume_fraction=0.40,
            r_min=3.0,
            r_max=6.0,
            seed=_SEED,
        )
        assert int(phase.min()) >= 0
        assert int(phase.max()) < nphases
        assert set(range(1, nphases)) <= {int(v) for v in np.unique(phase)}


@pytest.fixture
def phase_array() -> np.ndarray:
    rng = np.random.default_rng(20260821)
    return rng.integers(low=0, high=3, size=(4, 5, 2), dtype=np.int32)


class TestVoxelFile:
    def test_rejects_non_npz_path(self, tmp_path) -> None:
        npy_path = tmp_path / "phase.npy"
        np.save(npy_path, np.zeros((4, 4, 4), dtype=np.int32))
        with pytest.raises(ValueError, match=r"\.npz"):
            voxel_file(npy_path)

    def test_spacing_key_does_not_disturb_the_phase_array(self, tmp_path, phase_array) -> None:
        p = tmp_path / "both.npz"
        np.savez_compressed(p, phase=phase_array, spacing=np.array([1.0, 2.0, 3.0]))

        loaded = voxel_file(p)

        np.testing.assert_array_equal(loaded, phase_array)
        assert np.issubdtype(loaded.dtype, np.integer)


class TestVoxelFileSpacing:
    """The optional ``spacing`` key: ``(dx, dy, dz)`` stored next to the phase array."""

    def test_returns_none_when_key_absent(self, tmp_path, phase_array) -> None:
        p = tmp_path / "no_spacing.npz"
        np.savez_compressed(p, phase=phase_array)
        assert voxel_file_spacing(p) is None

    def test_reads_anisotropic_spacing_in_stored_order(self, tmp_path, phase_array) -> None:
        p = tmp_path / "aniso.npz"
        np.savez_compressed(
            p,
            phase=phase_array,
            spacing=np.array([0.00634765625, 0.0125, 0.02224609375], dtype=np.float64),
        )

        spacing = voxel_file_spacing(p)

        assert spacing == (0.00634765625, 0.0125, 0.02224609375)
        assert isinstance(spacing, tuple)
        assert all(isinstance(v, float) for v in spacing)

    def test_rejects_wrong_length(self, tmp_path, phase_array) -> None:
        p = tmp_path / "bad_len.npz"
        np.savez_compressed(p, phase=phase_array, spacing=np.array([1.0, 2.0]))
        with pytest.raises(ValueError, match="must hold 3 values"):
            voxel_file_spacing(p)

    @pytest.mark.parametrize(
        "bad", [np.array([1.0, 0.0, 1.0]), np.array([1.0, np.nan, 1.0])], ids=["zero", "nan"]
    )
    def test_rejects_nonpositive_or_nonfinite(self, tmp_path, phase_array, bad) -> None:
        p = tmp_path / "bad_val.npz"
        np.savez_compressed(p, phase=phase_array, spacing=bad)
        with pytest.raises(ValueError, match="finite and strictly positive"):
            voxel_file_spacing(p)

    def test_missing_file_raises(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError, match="voxel file not found"):
            voxel_file_spacing(tmp_path / "nope.npz")

    def test_non_npz_suffix_raises(self, tmp_path) -> None:
        p = tmp_path / "phase.npy"
        p.write_bytes(b"not an npz")
        with pytest.raises(ValueError, match=r"expects a \.npz path"):
            voxel_file_spacing(p)
