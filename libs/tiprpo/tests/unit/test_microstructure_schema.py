"""``MicrostructureConfig`` validators for the random_spheres, voxel_file and order_parameter_voxel members."""

from __future__ import annotations

from pathlib import Path

import pydantic
import pytest

from tiprpo.pre.microstructure import MicrostructureConfig, OrderParameterVoxelParams

_BASE_PARAMS = {
    "dims": (16, 16, 16),
    "nphases": 2,
    "volume_fraction": 0.25,
    "r_min": 2.0,
    "r_max": 4.0,
    "seed": 42,
}


def _spheres(**overrides) -> MicrostructureConfig:
    return MicrostructureConfig(type="random_spheres", params={**_BASE_PARAMS, **overrides})


class TestRandomSpheresParams:
    @pytest.mark.parametrize("bad_vf", [0.0, 1.0, 1.5])
    def test_volume_fraction_must_lie_strictly_inside_zero_one(self, bad_vf) -> None:
        with pytest.raises(pydantic.ValidationError):
            _spheres(volume_fraction=bad_vf)

    def test_interior_volume_fraction_is_accepted(self) -> None:
        assert _spheres(volume_fraction=0.99).params.volume_fraction == 0.99

    def test_radius_ordering(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            _spheres(r_min=5.0, r_max=2.0)
        cfg = _spheres(r_min=3.0, r_max=3.0)
        assert cfg.params.r_min == cfg.params.r_max

    def test_seed_is_required_and_zero_is_valid(self) -> None:
        params_no_seed = {k: v for k, v in _BASE_PARAMS.items() if k != "seed"}
        with pytest.raises(pydantic.ValidationError):
            MicrostructureConfig(type="random_spheres", params=params_no_seed)
        assert _spheres(seed=0).params.seed == 0


class TestVoxelFileParams:
    def test_path_is_required(self, tmp_path: Path) -> None:
        with pytest.raises(pydantic.ValidationError):
            MicrostructureConfig(type="voxel_file", params={})
        cfg = MicrostructureConfig(type="voxel_file", params={"path": str(tmp_path / "phase.npz")})
        assert Path(cfg.params.path).suffix == ".npz"


class TestOrderParameterVoxelParams:
    def test_discriminates_and_round_trips(self, tmp_path: Path) -> None:
        cfg = MicrostructureConfig(
            type="order_parameter_voxel",
            params={"path": str(tmp_path / "state.npz"), "fields": ["phis", "c", "c_i"]},
        )
        assert isinstance(cfg.params, OrderParameterVoxelParams)
        assert cfg.params.fields == ("phis", "c", "c_i")

        reloaded = MicrostructureConfig(**cfg.model_dump())
        assert reloaded.type == cfg.type
        assert reloaded.params.fields == cfg.params.fields
        assert Path(reloaded.params.path) == Path(cfg.params.path)

    def test_rejects_unknown_field_name(self, tmp_path: Path) -> None:
        with pytest.raises(pydantic.ValidationError):
            MicrostructureConfig(
                type="order_parameter_voxel",
                params={"path": str(tmp_path / "state.npz"), "fields": ["invalid_field"]},
            )

    def test_path_is_required(self) -> None:
        with pytest.raises(pydantic.ValidationError):
            MicrostructureConfig(type="order_parameter_voxel", params={})
