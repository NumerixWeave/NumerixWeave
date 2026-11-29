"""``DamageSeeder`` parameter upload: fewer Gaussians than ``max_K`` and both field precisions."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti

from tiprpo.pre.damage_seeding import DamageSeeder, UniformNodeGrid

PARAMS = np.array(
    [
        [1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.3, 0.3, 0.3, 15.0],
        [2.0, 2.0, 2.0, 0.4, 0.4, 0.4, 0.2, 0.2, 0.2, 12.0],
    ]
)


def _seeder(fp, max_k: int) -> DamageSeeder:
    n_nodes = 27
    position = ti.Vector.field(3, dtype=fp, shape=(n_nodes,))
    damage = ti.field(dtype=fp, shape=(n_nodes,))
    coords = np.stack(np.meshgrid(*(np.arange(3.0),) * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    position.from_numpy(coords.astype(ti.lang.util.to_numpy_type(fp)))
    grid = UniformNodeGrid(position, cell_size=1.5, pad=0.5)
    return DamageSeeder(position, damage, grid, max_K=max_k)


@pytest.mark.parametrize("fp", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_load_gaussians_accepts_fewer_rows_than_max_k(fp) -> None:
    # from_numpy needs the full field shape, so K < max_K must be zero-padded upstream
    gc.collect()
    ti.init(arch=ti.cpu)
    seeder = _seeder(fp, max_k=5)

    seeder.load_gaussians(PARAMS)

    assert seeder.K[None] == 2
    np.testing.assert_allclose(seeder.p0.to_numpy()[:2], PARAMS[:, 0:3])
    np.testing.assert_allclose(seeder.steep.to_numpy(), [15.0, 12.0, 0.0, 0.0, 0.0])
    seeder.reset_damage()
    seeder.accumulate_all()
    assert np.isfinite(seeder.damage.to_numpy()).all()


def test_load_gaussians_truncates_to_max_k() -> None:
    gc.collect()
    ti.init(arch=ti.cpu)
    seeder = _seeder(ti.f32, max_k=1)

    seeder.load_gaussians(PARAMS)

    assert seeder.K[None] == 1
    np.testing.assert_allclose(seeder.steep.to_numpy(), [15.0])
