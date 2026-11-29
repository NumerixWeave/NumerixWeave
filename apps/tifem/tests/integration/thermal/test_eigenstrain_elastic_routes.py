"""Thermal eigenstrain on the elastic integrator: small strain and Total Lagrangian (SVK and a
stateless hyperelastic law), single material, through ``UnifiedSimManager.run()``.

A bar of unit HEX8 at a uniform temperature ``T0 = 400 K`` (insulated, so it stays uniform)
with ``stress_free_temperature = 300 K`` and ``alpha = 1.2e-5 /K`` (``theta = alpha dT``):

- free expansion (symmetry planes only): zero stress; small-strain total strain ``theta``,
  Green-Lagrange ``(e^{2 theta} - 1)/2`` under TL;
- fully clamped: ``sigma = -3 K theta I`` (small strain); TL ``F = I`` so ``F_mech = e^{-theta} I``
  and the Cauchy stress is the law's at ``F_mech``;
- uniaxially clamped (``u_x = 0``, free laterally): ``sigma_xx = -E theta`` (small strain);
- without ``physics.mechanics.eigenstrains`` the same card (expansion and all) gives exactly the
  stress of a card without expansion.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ALPHA, T_SF, T0 = 1.2e-5, 300.0, 400.0
THETA = ALPHA * (T0 - T_SF)
SCALE = eb.E_PA * THETA  # stress scale [Pa]
RTOL = 1e-10


def _field(mgr, name):
    return mgr.fields.to_original_numpy(name)


def _run(tmp_path, case, *, formulation="small_strain", eigenstrains=("thermal",), **card_kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, **card_kw)],
        eb.dirichlet(case, 2),
        eigenstrains=eigenstrains,
        t0=T0,
        formulation=formulation,
    )
    return eb.run(raw)


def _assert_stress(stress, expected):
    expected = np.broadcast_to(np.asarray(expected, dtype=float), stress.shape)
    np.testing.assert_allclose(stress, expected, rtol=RTOL, atol=RTOL * SCALE)


@pytest.mark.parametrize("case", ["free", "clamped", "uniaxial"])
def test_small_strain_thermal_eigenstrain(tmp_path, case):
    mgr = _run(tmp_path, case)
    stress, strain = _field(mgr, "Stress"), _field(mgr, "Strain")
    if case == "free":
        _assert_stress(stress, 0.0)
        np.testing.assert_allclose(
            strain,
            np.broadcast_to([THETA] * 3 + [0.0] * 3, strain.shape),
            rtol=RTOL,
            atol=RTOL * THETA,
        )
    elif case == "clamped":
        p = -3.0 * eb.BULK * THETA
        _assert_stress(stress, [p, p, p, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(strain, 0.0, atol=1e-14)
    else:
        _assert_stress(stress, [-eb.E_PA * THETA, 0.0, 0.0, 0.0, 0.0, 0.0])
        lateral = (1.0 + eb.NU) * THETA
        np.testing.assert_allclose(
            strain,
            np.broadcast_to([0.0, lateral, lateral, 0.0, 0.0, 0.0], strain.shape),
            rtol=RTOL,
            atol=RTOL * THETA,
        )


def _svk_cauchy_clamped():
    """Cauchy stress of SVK at F = I with F_mech = e^{-theta} I (one value on the diagonal)."""
    lam = eb.E_PA * eb.NU / ((1 + eb.NU) * (1 - 2 * eb.NU))
    mu = eb.E_PA / (2 * (1 + eb.NU))
    g = np.exp(-THETA)
    e_m = 0.5 * (g * g - 1.0)
    s_m = (3 * lam + 2 * mu) * e_m  # PK2 on the intermediate configuration
    # sigma = (1/J_m) F_m S_m F_m^T with J_m = g^3.
    return g * g * s_m / g**3


@pytest.mark.parametrize("case", ["free", "clamped"])
def test_total_lagrangian_svk_thermal_eigenstrain(tmp_path, case):
    mgr = _run(tmp_path, case, formulation="total_lagrangian")
    stress, strain = _field(mgr, "Stress"), _field(mgr, "Strain")
    if case == "free":
        _assert_stress(stress, 0.0)
        e = 0.5 * (np.exp(2 * THETA) - 1.0)
        np.testing.assert_allclose(
            strain, np.broadcast_to([e] * 3 + [0.0] * 3, strain.shape), rtol=1e-9, atol=1e-9 * THETA
        )
    else:
        p = _svk_cauchy_clamped()
        _assert_stress(stress, [p, p, p, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_flag_off_ignores_the_expansion_coefficient(tmp_path, formulation):
    """No eigenstrains listed: a card with alpha gives exactly the stress of a card without it,
    and the build warns that the coefficient has no mechanical effect."""
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))

    def stress(alpha, sub):
        raw = eb.bar_config(
            mesh,
            tmp_path / sub,
            [eb.card(0, alpha=alpha, t_sf=None)],
            eb.dirichlet("pulled", 2, end=2e-3),
            eigenstrains=(),
            t0=T0,
            formulation=formulation,
        )
        return _field(eb.run(raw), "Stress").copy()

    from tifem.Sim_managers.factories.operator_factory import UnreadThermalExpansionWarning

    with pytest.warns(UnreadThermalExpansionWarning, match="no mechanical effect"):
        s_alpha = stress(ALPHA, "a")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnreadThermalExpansionWarning)
        s_zero = stress(0.0, "z")
    assert np.array_equal(s_alpha, s_zero)
    assert np.abs(s_alpha).max() > 1e6
