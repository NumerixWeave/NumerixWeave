"""``Utils.Econst``: (E, nu) <-> (K, G) conversions, closed forms and round trips."""

import itertools

import numpy as np
import pytest

from tifft.Utils.Econst import E_nu_from_K_G, K_G_from_E_nu


def test_K_G_from_E_nu_closed_form_and_lame_consistency():
    young, nu = 200.0, 0.3
    bulk, shear = K_G_from_E_nu(young, nu)
    assert bulk == pytest.approx(young / (3.0 * (1.0 - 2.0 * nu)), abs=1e-10)
    assert shear == pytest.approx(young / (2.0 * (1.0 + nu)), abs=1e-10)
    lame = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    assert bulk - 2.0 * shear / 3.0 == pytest.approx(lame, abs=1e-8)
    assert K_G_from_E_nu(young, 0.0) == pytest.approx((young / 3.0, young / 2.0), abs=1e-10)


def test_E_nu_from_K_G_closed_form():
    bulk, shear = 166.67, 76.92
    young, nu = E_nu_from_K_G(bulk, shear)
    assert young == pytest.approx(9.0 * bulk * shear / (3.0 * bulk + shear), abs=1e-10)
    assert nu == pytest.approx((3.0 * bulk - 2.0 * shear) / (2.0 * (3.0 * bulk + shear)), abs=1e-10)


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.49])
def test_round_trip_E_nu(nu):
    E_back, nu_back = E_nu_from_K_G(*K_G_from_E_nu(200.0, nu))
    assert (E_back, nu_back) == pytest.approx((200.0, nu), abs=1e-8)


@pytest.mark.parametrize(("K", "G"), [(166.67, 76.92), (1000.0, 400.0)])
def test_round_trip_K_G(K, G):
    assert K_G_from_E_nu(*E_nu_from_K_G(K, G)) == pytest.approx((K, G), abs=1e-8)


def test_bulk_modulus_diverges_toward_incompressibility():
    bulk = [K_G_from_E_nu(100.0, nu)[0] for nu in (0.4, 0.45, 0.48, 0.49, 0.499)]
    assert all(a < b for a, b in itertools.pairwise(bulk))


def test_array_inputs_are_elementwise():
    E = np.array([100.0, 200.0, 300.0])
    nu = np.array([0.2, 0.3, 0.4])
    K, G = K_G_from_E_nu(E, nu)
    assert isinstance(K, np.ndarray) and isinstance(G, np.ndarray)
    for i in range(3):
        assert (K[i], G[i]) == pytest.approx(K_G_from_E_nu(E[i], nu[i]), abs=1e-10)
