"""``KKSModel.owned_diagnostics``: the inventory and energy sums are accurate and reproducible.

A single shared f64 accumulator (one atomic add per cell) is off the exact sum by about a
hundred ulps already at 10^5 cells, and its rounding depends on the thread schedule. The line
sums finished with ``math.fsum`` stay within a few ulps of ``math.fsum`` over all cells and
give the same value on every call. The fields are filled with values like a KKS run's
(``c`` near a constant, which is where the shared accumulator is biased).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from kks_fixture import build_kks, kks_dict

ULPS = 2
SIMPLEX_ERROR = 3.0 / 4096.0


@pytest.fixture
def model(tmp_path, skip_if_no_taichi):
    d = kks_dict()
    d["physical_domain"] = (360.0e-9, 300.0e-9)
    m = build_kks(d, tmp_path / "diag")
    shape = tuple(m.c.shape)
    assert math.prod(shape) > 100_000, shape
    rng = np.random.default_rng(20261127)
    m.c.from_numpy((0.05 + 1.0e-3 * rng.standard_normal(shape))[..., None])
    m.energy_density.from_numpy(rng.random(shape))
    # Phase fractions on a 1/16 grid, so every cell sum is exact; one cell is off by 3/4096.
    phis = np.zeros((*shape, m.phases))
    phis[..., 0] = rng.integers(0, 8, shape) / 16.0
    phis[..., 1] = rng.integers(0, 8, shape) / 16.0
    phis[..., 2] = 1.0 - phis[..., 0] - phis[..., 1]
    phis[shape[0] // 3, shape[1] // 2, 2] += SIMPLEX_ERROR
    m.phis.from_numpy(phis)
    return m


def _within_ulps(value: float, exact: float, ulps: int = ULPS) -> bool:
    return abs(value - exact) <= ulps * math.ulp(exact)


def test_inventory_and_energy_match_fsum_within_a_few_ulps(model) -> None:
    diag = model.owned_diagnostics()
    c = model.c.to_numpy()[..., 0]
    inventory = math.fsum(c.ravel().tolist())
    assert _within_ulps(diag["inventory"][0], inventory), (
        diag["inventory"][0] - inventory,
        math.ulp(inventory),
    )
    energy_sum = math.fsum(model.energy_density.to_numpy().ravel().tolist())
    energy = diag["energy"] / float(model.dx) ** model.dims
    assert _within_ulps(energy, energy_sum, ULPS + 1), (energy - energy_sum, math.ulp(energy_sum))


def test_simplex_error_is_the_largest_cell_deviation(model) -> None:
    assert model.owned_diagnostics()["simplex_error"] == SIMPLEX_ERROR


def test_repeated_calls_give_identical_values(model) -> None:
    first = model.owned_diagnostics()
    for _ in range(3):
        assert model.owned_diagnostics() == first
    assert isinstance(first["inventory"], tuple) and len(first["inventory"]) == model.species
    assert all(isinstance(first[key], float) for key in ("energy", "simplex_error"))
