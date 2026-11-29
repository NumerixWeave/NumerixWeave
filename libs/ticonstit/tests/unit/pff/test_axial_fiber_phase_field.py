"""Constitutive verification of the penalty-free Wu--Nguyen axial split."""

import math

import numpy as np
import pytest

from ticonstit.AxialFiberPhaseField import (
    axial_projection,
    axial_response,
    axial_tensile_energy,
    wu_nguyen_length_limit,
)
from ticonstit.PFF.normalize_pf_params import normalize_pf_params
from ticonstit.PFF.UniPF_Frac import (
    alpha_host,
    degradation_host,
    domega_host,
    omega_host,
)
from ticonstit.utils.elastic_tensor import mandel_to_tensor4


def _anisotropic_stiffness() -> np.ndarray:
    """Deterministic SPD Mandel stiffness with axial/transverse coupling."""
    A = np.array(
        [
            [17.0, 2.0, -1.0, 0.8, 0.2, -0.3],
            [1.0, 12.0, 1.5, -0.4, 0.5, 0.2],
            [0.5, -1.0, 10.0, 0.3, -0.2, 0.7],
            [0.3, 0.2, -0.1, 8.0, 0.4, -0.2],
            [-0.2, 0.4, 0.1, -0.3, 7.0, 0.6],
            [0.1, -0.3, 0.5, 0.2, -0.4, 6.0],
        ]
    )
    return mandel_to_tensor4(A.T @ A + 25.0 * np.eye(6))


def _sym(values) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64).reshape(3, 3)
    return 0.5 * (x + x.T)


def test_axial_tangent_matches_finite_difference_and_is_major_symmetric() -> None:
    C = _anisotropic_stiffness()
    a = np.array([0.8, -0.3, 0.52])
    a /= np.linalg.norm(a)
    eps = 0.012 * np.outer(a, a) + _sym(np.arange(9) - 4.0) * 2.0e-4
    direction = _sym([0.2, -0.4, 0.7, 0.1, -0.3, 0.5, 0.6, -0.2, 0.4])
    stress, tangent, *_ = axial_response(C, a, eps, 0.23)
    step = 2.0e-7
    plus = axial_response(C, a, eps + step * direction, 0.23)[0]
    minus = axial_response(C, a, eps - step * direction, 0.23)[0]
    fd = (plus - minus) / (2.0 * step)
    exact = np.einsum("ijkl,kl->ij", tangent, direction)
    np.testing.assert_allclose(fd, exact, rtol=2.0e-9, atol=2.0e-9)
    np.testing.assert_allclose(stress, np.einsum("ijkl,kl->ij", tangent, eps), rtol=1e-13)
    np.testing.assert_allclose(tangent, tangent.transpose(2, 3, 0, 1), atol=1e-13)


def test_damage_preserves_compression_and_complementary_anisotropic_response() -> None:
    C = _anisotropic_stiffness()
    a = np.array([0.31, 0.91, -0.27])
    a /= np.linalg.norm(a)
    Q, E_a = axial_projection(C, a)
    compression = -0.01 * np.outer(a, a)
    intact_compression = np.einsum("ijkl,kl->ij", C, compression)
    for degradation in (1.0, 0.4, 1.0e-5):
        stress, tangent, active_energy, passive_energy, branch = axial_response(
            C, a, compression, degradation
        )
        np.testing.assert_allclose(stress, intact_compression, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(tangent, C, rtol=1e-13, atol=1e-13)
        assert not branch and active_energy == 0.0 and passive_energy > 0.0

    trial = _sym([0.2, -0.6, 0.1, 0.4, 0.7, -0.3, 0.2, 0.8, -0.5])
    complementary = trial - float(np.einsum("ij,ij->", Q, trial)) * np.outer(a, a) / E_a
    assert np.einsum("ij,ij->", Q, complementary) == pytest.approx(0.0, abs=2e-13)
    intact = np.einsum("ijkl,kl->ij", C, complementary)
    damaged = axial_response(C, a, complementary, 1.0e-6)[0]
    np.testing.assert_allclose(damaged, intact, rtol=1e-13, atol=1e-13)


def test_wu_linear_calibration_has_ell_independent_onset_and_fracture_energy() -> None:
    E_a, strength, G_f = 260_759.94, 1_682.6, 2.0
    H_crit = strength * strength / (2.0 * E_a)
    ell_limit = wu_nguyen_length_limit(E_a, G_f, strength)
    assert ell_limit == pytest.approx(0.1564, rel=5e-4)
    curves = []
    for ell in (0.02, 0.065, 0.12):
        assert ell < ell_limit
        p = normalize_pf_params(
            {
                "model": "wu_pfczm",
                "Gc": G_f,
                "ell": ell,
                "ft": strength,
                "softening": "linear",
            },
            elastic_E=E_a,
        )
        assert p["a1"] >= 1.5
        local_phase_slope = domega_host(0.0, p["m"], p["a1"], p["a2"], p["a3"]) * H_crit
        local_phase_slope += 2.0 * G_f / (math.pi * ell)
        assert local_phase_slope == pytest.approx(0.0, abs=2e-12)

        # Reconstruct the stationary 1-D cohesive response from alpha and
        # omega themselves (Wu--Nguyen first integral), rather than imposing
        # the expected triangle. d=dmax(1-u^2) removes the tip singularity.
        nodes, weights = np.polynomial.legendre.leggauss(180)
        u = 0.5 * (nodes + 1.0)
        weights = 0.5 * weights
        maxima = np.linspace(1.0e-3, 0.999, 121)
        traction, opening = [], []
        for dmax in maxima:
            omega_max = float(omega_host(dmax, p["m"], p["a1"], p["a2"], p["a3"]))
            alpha_max = float(alpha_host(dmax, p["xi"]))
            ratio_max = 1.0 / omega_max - 1.0
            sigma = math.sqrt(2.0 * E_a * G_f / (p["c_alpha"] * ell) * alpha_max / ratio_max)
            damage = dmax * (1.0 - u * u)
            omega = omega_host(damage, p["m"], p["a1"], p["a2"], p["a3"])
            ratio = 1.0 / omega - 1.0
            radicand = alpha_host(damage, p["xi"]) - alpha_max * ratio / ratio_max
            integral = np.sum(
                weights * 2.0 * dmax * u * ratio / np.sqrt(np.maximum(radicand, 1e-300))
            )
            traction.append(sigma)
            opening.append(2.0 * ell * sigma / E_a * integral)
        traction = np.asarray([strength, *traction, 0.0])
        opening = np.asarray([0.0, *opening, 2.0 * G_f / strength])
        d_curve = np.asarray([0.0, *maxima, 1.0])
        np.testing.assert_allclose(traction, strength * (1.0 - d_curve), rtol=2e-9)
        np.testing.assert_allclose(opening, 2.0 * G_f / strength * d_curve, rtol=5e-7, atol=5e-12)
        assert np.trapezoid(traction, opening) == pytest.approx(G_f, rel=5e-7)
        curves.append((traction, opening))
    for traction, opening in curves[1:]:
        np.testing.assert_allclose(traction, curves[0][0], rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(opening, curves[0][1], rtol=5e-7, atol=5e-12)

    # The continuum calibration above is the ideal kappa=0 law. Production
    # retains an explicit small residual floor, so d=1 carries kappa rather
    # than being claimed as an exactly traction-free cohesive endpoint.
    p_floor = normalize_pf_params(
        {
            "model": "wu_pfczm",
            "Gc": G_f,
            "ell": 0.065,
            "ft": strength,
            "softening": "linear",
            "kappa": 1.0e-4,
        },
        elastic_E=E_a,
    )
    assert degradation_host(
        1.0,
        p_floor["kappa"],
        p_floor["m"],
        p_floor["a1"],
        p_floor["a2"],
        p_floor["a3"],
    ) == pytest.approx(1.0e-4)


def test_requested_high_strength_card_is_outside_the_convex_length_regime() -> None:
    E_a, strength, G_f, ell = 260_759.94, 2_000.0, 0.2, 0.065
    limit = wu_nguyen_length_limit(E_a, G_f, strength)
    assert limit == pytest.approx(0.011067, rel=5e-5)
    p = normalize_pf_params(
        {"model": "wu_pfczm", "Gc": G_f, "ell": ell, "ft": strength},
        elastic_E=E_a,
    )
    assert p["a1"] == pytest.approx(0.2553922, rel=5e-7)
    assert ell > limit and p["a1"] < 1.5


def test_axial_energy_uses_positive_effective_axial_stress() -> None:
    C = _anisotropic_stiffness()
    a = np.array([1.0, 0.2, -0.1])
    a /= np.linalg.norm(a)
    tension = 0.003 * np.outer(a, a)
    assert axial_tensile_energy(C, a, tension) > 0.0
    assert axial_tensile_energy(C, a, -tension) == 0.0
