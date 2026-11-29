"""Dependency-free seeding contracts: canonical CZM/AT1/AT2 laws, the ``d = d_seed * s`` map, ``NumpyGridAdapter``."""

from __future__ import annotations

from math import pi

import numpy as np
import pytest

from tiprpo.pre.damage_seeding.contracts import (
    NumpyGridAdapter,
    PFCanonicalParams,
    PFLawCallables,
    at1_params,
    at2_params,
    czm_params,
    omega_prime_from_params,
)
from tiprpo.pre.damage_seeding.relaxation import (
    damage_from_solver_coordinates,
    damage_to_solver_coordinates,
)


def _reference_czm_omega_prime(
    d: np.ndarray, *, ell0: float, Gf: float, ft: float, E0: float
) -> np.ndarray:
    lch = E0 * Gf / (ft * ft)
    a1 = (4.0 / pi) * (lch / ell0)
    denominator = (1.0 - d) ** 2 + a1 * d * (1.0 - d / 2.0)
    return -a1 * (1.0 - d) / np.power(denominator, 2.0)


def test_czm_at1_at2_derivatives_match_hand_derived_references() -> None:
    d = np.array([0.0, 0.125, 0.5, 0.875], dtype=np.float64)
    czm = czm_params(Gf=1.2, ell0=0.3, ft=1.0, E0=100.0)

    assert isinstance(czm, PFCanonicalParams)
    assert isinstance(czm, PFLawCallables)
    np.testing.assert_allclose(czm.dalpha(d), 2.0 - 2.0 * d, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        czm.domega(d),
        _reference_czm_omega_prime(d, ell0=0.3, Gf=1.2, ft=1.0, E0=100.0),
        rtol=1e-10,
        atol=1e-12,
    )

    at1 = at1_params(Gf=1.2, ell0=0.3)
    at2 = at2_params(Gf=1.2, ell0=0.3)
    np.testing.assert_allclose(at1.dalpha(d), np.ones_like(d), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(at2.dalpha(d), 2.0 * d, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(at1.domega(d), -2.0 * (1.0 - d), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(at2.domega(d), -2.0 * (1.0 - d), rtol=1e-10, atol=1e-12)


def test_omega_prime_is_flat_at_and_beyond_full_damage() -> None:
    params = czm_params(Gf=1.2, ell0=0.3, ft=1.0, E0=100.0)
    derivative = omega_prime_from_params(params, np.array([0.9, 1.0, 1.1]))

    assert derivative[0] < 0.0
    np.testing.assert_array_equal(derivative[1:], np.zeros(2))


def test_seed_cap_substitution_maps_variable_bounds_and_solution_back() -> None:
    """``d = d_seed * s`` turns the variable cap ``d <= d_seed`` into ``0 <= s <= 1``."""
    d_seed = np.array([[[0.0, 0.2], [0.5, 0.9]]], dtype=np.float64)
    damage = np.array([[[0.0, 0.1], [0.5, 0.45]]], dtype=np.float64)

    scaled = damage_to_solver_coordinates(damage, d_seed)

    np.testing.assert_allclose(scaled, [[[0.0, 0.5], [1.0, 0.5]]])
    np.testing.assert_allclose(damage_from_solver_coordinates(scaled, d_seed), damage)
    np.testing.assert_allclose(damage_from_solver_coordinates(np.ones_like(scaled), d_seed), d_seed)
    np.testing.assert_allclose(
        damage_to_solver_coordinates(d_seed + 5e-15, d_seed),
        np.array([[[0.0, 1.0], [1.0, 1.0]]]),
    )
    np.testing.assert_allclose(
        damage_from_solver_coordinates(np.ones_like(scaled) + 5e-15, d_seed), d_seed
    )

    with pytest.raises(ValueError, match="0 <= d <= d_seed"):
        damage_to_solver_coordinates(d_seed + 1e-12, d_seed)
    with pytest.raises(ValueError, match="0 <= s <= 1"):
        damage_from_solver_coordinates(np.full_like(d_seed, 1.01), d_seed)


def test_numpy_grid_adapter_copies_at_the_solver_boundary() -> None:
    class FakeGrid:
        def __init__(self) -> None:
            self.values: np.ndarray | None = None

        def from_numpy(self, values: np.ndarray) -> None:
            self.values = values.copy()

        def to_numpy(self) -> np.ndarray:
            assert self.values is not None
            return self.values.copy()

    source = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    adapter = NumpyGridAdapter.from_numpy(source)
    source[...] = -1.0

    field = FakeGrid()
    adapter.upload(field)
    assert field.values is not None
    assert adapter.shape == (2, 3, 4)
    np.testing.assert_array_equal(field.values, np.arange(24, dtype=np.float64).reshape(2, 3, 4))

    field.values[0, 0, 0] = 99.0
    downloaded = NumpyGridAdapter.download(field)
    field.values[...] = -2.0
    assert downloaded.to_numpy()[0, 0, 0] == 99.0
