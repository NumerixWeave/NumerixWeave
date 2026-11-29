"""Opt-in Metal smoke lane for tiprpo: damage seeding and voxel averages on Metal f32 vs CPU.

Runs only on macOS arm64 with ``TI_BACKEND=metal`` or ``NW_METAL_LANE=1`` (see
docs/testing_strategy.md, "Metal smoke lane").
"""

import gc
import os
import platform
import sys

import numpy as np
import pytest
import taichi as ti

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _metal_lane_enabled() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    return (
        os.environ.get("TI_BACKEND", "").strip().lower() == "metal"
        or os.environ.get("NW_METAL_LANE", "") == "1"
    )


pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(
        not _metal_lane_enabled(),
        reason="Metal lane: macOS arm64 with TI_BACKEND=metal or NW_METAL_LANE=1",
    ),
]

NX = NY = NZ = 24


@pytest.fixture(autouse=True)
def _reset_taichi():
    yield
    gc.collect()
    ti.reset()


def _init(arch_name: str) -> None:
    gc.collect()
    ti.reset()
    ti.init(arch=getattr(ti, arch_name), default_fp=ti.f32, **_TI_CACHE, log_level=ti.ERROR)


def _seed(arch_name: str) -> np.ndarray:
    from tiprpo.pre.damage_seeding import draw_gaussians_with_poisson, seed_damage_with_gaussians

    _init(arch_name)
    n = NX * NY * NZ
    position = ti.Vector.field(3, dtype=ti.f32, shape=n)
    damage = ti.field(dtype=ti.f32, shape=n)
    axes = (np.arange(k, dtype=np.float32) for k in (NX, NY, NZ))
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(n, 3)
    position.from_numpy(grid.astype(np.float32))
    params = draw_gaussians_with_poisson(
        K=8,
        min_corner=np.full(3, 3.0, np.float32),
        max_corner=np.array([NX - 3, NY - 3, NZ - 3], np.float32),
        min_distance=5.0,
        ranges={
            "cx": (2, 4),
            "cy": (2, 4),
            "cz": (2, 4),
            "dx": (1.5, 3.0),
            "dy": (1.5, 3.0),
            "dz": (1.5, 3.0),
            "steepness": (12, 18),
        },
        seed=2025,
    )
    seed_damage_with_gaussians(
        position=position,
        damage=damage,
        params_np=params,
        grid_cell_size=4.0,
        default_steepness=15.0,
        gaussian_threshold=1e-4,
        pad=2.0,
    )
    return damage.to_numpy().astype(np.float64)


def test_gaussian_damage_seeding_metal_matches_cpu():
    ref = _seed("cpu")
    got = _seed("metal")
    assert ref.max() > 0.1  # the seeds landed
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-5)  # measured 1e-6 at 48^3


def _averages(arch_name: str, tmp_path) -> tuple[np.ndarray, float]:
    from tiprpo.post.output_manager import Output

    _init(arch_name)
    out = Output(1, (4, 4, 4), output_folder=str(tmp_path / arch_name), default_fp=ti.f32)
    tensor = ti.Matrix.field(3, 3, ti.f32, shape=(4, 4, 4))
    scalar = ti.field(ti.f32, shape=(4, 4, 4))
    rng = np.random.default_rng(0)
    tensor.from_numpy(rng.uniform(-1, 1, (4, 4, 4, 3, 3)).astype(np.float32))
    scalar.from_numpy(rng.uniform(0, 1, (4, 4, 4)).astype(np.float32))
    return np.asarray(out.homogenize_tensor(0, tensor).to_numpy()), float(
        out.homogenize_scalar(0, scalar)
    )


def test_output_voxel_averages_in_f32_on_metal(tmp_path):
    ref_t, ref_s = _averages("cpu", tmp_path)
    got_t, got_s = _averages("metal", tmp_path)
    np.testing.assert_allclose(got_t, ref_t, rtol=1e-5, atol=1e-6)
    assert got_s == pytest.approx(ref_s, rel=1e-5)
