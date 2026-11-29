"""Thermal eigenstrain on the single stateless ``eval_pk2`` Total Lagrangian routes.

Two laws, each one material on a two-element HEX8 bar at a uniform temperature (insulated):
an anisotropic elastic card (``Elastic.model: anisotropic``, St. Venant-Kirchhoff in the material
frame of its orientation) and a Neo-Hookean card (``HyperElastic.model: neo_hookean``). With
``theta = alpha (T0 - T_sf)``:

- free expansion on symmetry planes: zero stress and ``F = F* = e^theta I``, so the Green-Lagrange
  strain is ``(e^{2 theta} - 1) / 2``;
- fully clamped, isotropic expansion: ``F = I`` and ``F_mech = e^{-theta} I``. Neo-Hookean
  ``sigma = K (J_m - 1) I`` with ``J_m = e^{-3 theta}`` (the isochoric part vanishes); anisotropic
  ``sigma = e^theta C : E_m``, ``E_m = (e^{-2 theta} - 1)/2 I``;
- fully clamped, orthotropic expansion along an Euler-rotated card frame ``R``:
  ``F* = R diag(e^{alpha_i dT}) R^T``, ``F_mech = F*^-1``, and the Cauchy stress is the law's at
  ``F_mech`` (NumPy reference from the energy);
- the assembled tangent applied to a direction equals the central difference of the assembled
  internal force at a random displacement and a non-uniform temperature.

The anisotropic stiffness is given in the engineering-shear Voigt order of the card
(``C_voigt``); the reference builds the fourth-order tensor from it by index pairs.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ALPHA, T_SF, T0 = 1.2e-5, 300.0, 450.0
THETA = ALPHA * (T0 - T_SF)
ALPHAS = (1.0e-5, 2.5e-5, -4.0e-6)
EULER = (0.37, -1.1, 2.3)
MU, KAPPA = 7.7e10, 1.67e11
C_ANISO = 1e10 * np.array(
    [
        [20.0, 4.0, 3.0, 0.0, 0.0, 0.0],
        [4.0, 15.0, 3.5, 0.0, 0.0, 0.0],
        [3.0, 3.5, 12.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],
    ]
)
RTOL = 1e-10
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
LAWS = ("anisotropic", "neo_hookean")


def _card(law, *, principal=None, rotated=False):
    card = eb.card(0, alpha=ALPHA, t_sf=T_SF, principal=principal)
    if law == "anisotropic":
        card["Elastic"] = {"model": "anisotropic", "C_voigt": C_ANISO.tolist(), "rho": eb.RHO}
        card["orientation"] = eb.rotated_orientation(*(EULER if rotated else (0.0, 0.0, 0.0)))
    else:
        card.pop("Elastic")
        card["type"] = "HyperElastic"
        card["Physical"] = {"rho": eb.RHO}
        card["HyperElastic"] = {"model": "neo_hookean", "mu": MU, "kappa": KAPPA}
        if rotated:
            card["orientation"] = eb.rotated_orientation(*EULER)
    return card


def _raw(tmp_path, law, case, **card_kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    return eb.bar_config(
        mesh,
        tmp_path / "out",
        [_card(law, **card_kw)],
        eb.dirichlet(case, 2),
        t0=T0,
        formulation="total_lagrangian",
    )


def _R():
    from ticonstit.orientation import R_from_euler_xyz

    return R_from_euler_xyz(*EULER)


def _c4(R):
    """Fourth-order stiffness of ``C_ANISO`` rotated to the global frame by ``R``."""
    pairs = {tuple(sorted(pair)): k for k, pair in enumerate(_VOIGT)}
    index = np.array([[pairs[tuple(sorted((i, j)))] for j in range(3)] for i in range(3)])
    local = C_ANISO[index[:, :, None, None], index[None, None, :, :]]
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, local)


def _law_cauchy(law, F_m, R):
    """Cauchy stress of the law at ``F_m`` (NumPy, from the energy densities)."""
    J = np.linalg.det(F_m)
    if law == "anisotropic":
        E = 0.5 * (F_m.T @ F_m - np.eye(3))
        S = np.einsum("ijkl,kl->ij", _c4(R), E)
        P = F_m @ S
    else:
        finvt = np.linalg.inv(F_m).T
        i1 = np.sum(F_m * F_m)
        P = MU * J ** (-2.0 / 3.0) * (F_m - i1 * finvt / 3.0) + KAPPA * J * (J - 1.0) * finvt
    return P @ F_m.T / J


def _check(stress, ref):
    ref = np.asarray(ref, dtype=float)
    scale = np.abs(ref).max()
    assert scale > 1e7
    np.testing.assert_allclose(
        stress, np.broadcast_to(ref, stress.shape), rtol=RTOL, atol=RTOL * scale
    )


@pytest.mark.parametrize("law", LAWS)
def test_free_expansion_is_stress_free(tmp_path, law):
    mgr = eb.run(_raw(tmp_path, law, "free"))
    stress, strain = (mgr.fields.to_original_numpy(n) for n in ("Stress", "Strain"))
    np.testing.assert_allclose(stress, 0.0, atol=RTOL * eb.E_PA * THETA)
    e = 0.5 * (np.exp(2 * THETA) - 1.0)
    np.testing.assert_allclose(
        strain, np.broadcast_to([e] * 3 + [0.0] * 3, strain.shape), rtol=1e-9, atol=1e-9 * THETA
    )


@pytest.mark.parametrize("law", LAWS)
def test_clamped_isotropic_expansion(tmp_path, law):
    mgr = eb.run(_raw(tmp_path, law, "clamped"))
    g = np.exp(-THETA)
    if law == "neo_hookean":
        p = KAPPA * (g**3 - 1.0)
        ref = [p, p, p, 0.0, 0.0, 0.0]
    else:
        ref = eb.voigt(_law_cauchy(law, g * np.eye(3), np.eye(3)))
        # Closed form for the identity frame: e^theta C : E_m.
        e_m = 0.5 * (g * g - 1.0)
        closed = np.exp(THETA) * np.concatenate([C_ANISO[:3, :3].sum(axis=1) * e_m, np.zeros(3)])
        np.testing.assert_allclose(ref, closed, rtol=1e-13, atol=1e-13 * np.abs(closed).max())
    _check(mgr.fields.to_original_numpy("Stress"), ref)


@pytest.mark.parametrize("law", LAWS)
def test_clamped_rotated_orthotropic_expansion(tmp_path, law):
    mgr = eb.run(_raw(tmp_path, law, "clamped", principal=ALPHAS, rotated=True))
    R = _R()
    F_star = R @ np.diag(np.exp(np.asarray(ALPHAS) * (T0 - T_SF))) @ R.T
    ref = eb.voigt(_law_cauchy(law, np.linalg.inv(F_star), R))
    _check(mgr.fields.to_original_numpy("Stress"), ref)


@pytest.mark.parametrize("law", LAWS)
def test_tangent_matches_finite_difference_of_the_force(tmp_path, law):
    mgr = eb.build(_raw(tmp_path, law, "free", principal=ALPHAS, rotated=True))
    op = mgr.components.fe_operators["mechanical"]
    integ, sim = op.integrator, op.sim
    assert integ._eig_on and integ._eig_oriented
    n = sim.Displacement.shape[0]
    rng = np.random.default_rng(11)
    u0 = rng.normal(scale=2e-3, size=(n, 3))
    v = rng.normal(size=(n, 3))
    sim.Temperature.from_numpy(rng.uniform(350.0, 550.0, size=n))

    def force(u):
        sim.Displacement.from_numpy(u)
        sim.Force.fill(0.0)
        integ.Calc_Inner_Force()
        return sim.Force.to_numpy()

    h = 1e-7
    fd = (force(u0 + h * v) - force(u0 - h * v)) / (2 * h)
    sim.Displacement.from_numpy(u0)
    force(u0)
    integ.Calc_Element_Stiffness()
    x = ti.Vector.field(3, ti.f64, shape=n)
    y = ti.Vector.field(3, ti.f64, shape=n)
    x.from_numpy(v)
    integ.Mat_Vec_Ku(x, y)
    np.testing.assert_allclose(y.to_numpy(), fd, rtol=1e-6, atol=1e-6 * np.abs(fd).max())
    # The eigenstrain changes the response at this state (otherwise the check proves nothing).
    eig_force = force(u0)
    sim.Temperature.from_numpy(np.full(n, T_SF))
    assert np.abs(force(u0) - eig_force).max() > 1e-3 * np.abs(eig_force).max()


@pytest.mark.parametrize("law", LAWS)
def test_implicit_dynamic_is_refused(tmp_path, law):
    """Implicit dynamics is checked on the constant-stiffness elastic routes only."""
    raw = _raw(tmp_path, law, "clamped")
    raw["physics"]["mechanics"]["analysis_type"] = "implicit_dynamic"
    raw["solver"]["time"]["integrator"] = {"type": "newmark_average_accel"}
    raw["solver"].pop("damage")
    with pytest.raises((NotImplementedError, RuntimeError), match="implicit_dynamic"):
        eb.build(raw)
