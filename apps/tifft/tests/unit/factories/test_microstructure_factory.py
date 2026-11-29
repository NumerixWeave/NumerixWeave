"""``MicrostructureFactory``: random spheres, voxel files and composite-boxel bundles."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from composite_boxel_decks import FIXTURE_ROOT, combo_params_payload

from tifft.Sim_managers.config.schema import GridConfig
from tifft.Sim_managers.factories import GridFactory, MicrostructureFactory
from tifft.Sim_managers.factories.grid_factory import GridMetadata
from tiprpo.pre.microstructure.schema import MicrostructureConfig

_BASE_RANDOM_SPHERES = {
    "type": "random_spheres",
    "params": {
        "dims": (16, 16, 16),
        "nphases": 2,
        "volume_fraction": 0.10,
        "r_min": 2.0,
        "r_max": 3.0,
        "seed": 42,
    },
}


def _expected_runtime_ids(name: str) -> np.ndarray:
    expected = json.loads((FIXTURE_ROOT / name / "expected.json").read_text())
    return np.asarray(expected["runtime_material_id_xyz"], dtype=np.int32)


def test_random_spheres_is_a_deterministic_int32_phase_array() -> None:
    cfg = MicrostructureConfig.model_validate(_BASE_RANDOM_SPHERES)
    arr = MicrostructureFactory.build(cfg)
    assert arr.shape == (16, 16, 16)
    assert arr.dtype == np.int32
    assert {0, 1}.issuperset(set(np.unique(arr).tolist()))
    np.testing.assert_array_equal(arr, MicrostructureFactory.build(cfg))


def test_grid_metadata_must_match_the_microstructure_dims() -> None:
    cfg = MicrostructureConfig.model_validate(_BASE_RANDOM_SPHERES)
    grid = GridFactory.build(GridConfig(dims=(16, 16, 16), spacing=1.0))
    assert MicrostructureFactory.build(cfg, grid=grid).shape == (16, 16, 16)
    bad_grid = GridFactory.build(GridConfig(dims=(32, 32, 32), spacing=1.0))
    with pytest.raises(ValueError, match="do not match"):
        MicrostructureFactory.build(cfg, grid=bad_grid)


def test_voxel_file_loads_a_saved_npz_array(tmp_path: Path) -> None:
    fixture = np.zeros((4, 4, 4), dtype=np.int32)
    fixture[1:3, 1:3, 1:3] = 1
    npz_path = tmp_path / "phase.npz"
    np.savez(npz_path, phase=fixture)
    cfg = MicrostructureConfig.model_validate(
        {"type": "voxel_file", "params": {"path": str(npz_path)}}
    )
    np.testing.assert_array_equal(MicrostructureFactory.build(cfg), fixture)


class TestCompositeBoxelBundle:
    @pytest.fixture(autouse=True)
    def _needs_h5py(self):
        pytest.importorskip("h5py")

    @pytest.mark.parametrize("name", ["planar_x", "four_phase_slabs"])
    def test_runtime_material_ids_match_the_fixture(self, name) -> None:
        cfg = MicrostructureConfig.model_validate(combo_params_payload(name))
        rid = _expected_runtime_ids(name)
        np.testing.assert_array_equal(MicrostructureFactory.build(cfg), rid)
        bundle = MicrostructureFactory.build_bundle(cfg)
        np.testing.assert_array_equal(bundle.runtime_material_id, rid)
        grid = GridMetadata(
            dims=tuple(bundle.coarse_shape_xyz), spacing=(1.0, 1.0, 1.0), periodic=True
        )
        np.testing.assert_array_equal(MicrostructureFactory.build(cfg, grid=grid), rid)

    def test_grid_dims_mismatch_is_rejected(self) -> None:
        cfg = MicrostructureConfig.model_validate(combo_params_payload("planar_x"))
        bad = GridMetadata(dims=(99, 99, 99), spacing=(1.0, 1.0, 1.0), periodic=True)
        match = r"GridMetadata dims \(99, 99, 99\) do not match composite-boxel coarse shape \(3, 2, 2\)"
        with pytest.raises(ValueError, match=match):
            MicrostructureFactory.build_bundle(cfg, grid=bad)
        with pytest.raises(ValueError, match=match):
            MicrostructureFactory.build(cfg, grid=bad)

    def test_relative_paths_resolve_against_config_dir(self, tmp_path: Path) -> None:
        src = FIXTURE_ROOT / "planar_x"
        for name in ("labels.npz", "combo_0_to_1.h5"):
            (tmp_path / name).write_bytes((src / name).read_bytes())
        cfg = MicrostructureConfig.model_validate(
            {
                "type": "composite_boxel_bundle",
                "params": {
                    "phase_ids": [0, 1, 2, 3],
                    "fine_phase_labels": {
                        "path": "labels.npz",
                        "dataset": "phases",
                        "axis_order": "xyz",
                    },
                    "block_shape": [4, 2, 2],
                    "pair_results": [
                        {"plus_phase": 0, "minus_phase": 1, "path": "combo_0_to_1.h5"}
                    ],
                },
            }
        )
        expected = _expected_runtime_ids("planar_x")
        bundle = MicrostructureFactory.build_bundle(cfg, config_dir=tmp_path)
        np.testing.assert_array_equal(bundle.runtime_material_id, expected)
        np.testing.assert_array_equal(
            MicrostructureFactory.build(cfg, config_dir=tmp_path), expected
        )
        with pytest.raises(ValueError, match="fine_phase_labels path not found"):
            MicrostructureFactory.build_bundle(cfg)

    def test_build_bundle_rejects_a_non_composite_microstructure(self) -> None:
        cfg = MicrostructureConfig.model_validate(
            {
                "type": "random_spheres",
                "params": {
                    "dims": (8, 8, 8),
                    "nphases": 2,
                    "volume_fraction": 0.1,
                    "r_min": 1.0,
                    "r_max": 2.0,
                    "seed": 1,
                },
            }
        )
        with pytest.raises(ValueError, match="composite_boxel_bundle"):
            MicrostructureFactory.build_bundle(cfg)
