"""Orthotropic thermal eigenstrain in a rotated material frame, and the consistent tangent.

- Fully clamped bar, orthotropic ``alpha_i`` along the axes of an Euler-rotated card frame ``R``:
  small strain ``sigma = -C : (R diag(alpha_i dT) R^T)``; Total Lagrangian (SVK) the Cauchy stress
  of the law at ``F_mech = R diag(exp(-alpha_i dT)) R^T``. NumPy references.
- The assembled element tangent applied to a direction equals the central difference of the
  internal force, at a non-uniform temperature and a random displacement, on the small-strain
  and SVK routes: the tangent is that of the mechanical response, pulled back.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

T_SF, T0 = 300.0, 450.0
ALPHAS = (1.0e-5, 2.5e-5, -4.0e-6)
EULER = (0.37, -1.1, 2.3)
RTOL = 1e-10


def _R():
    from ticonstit.orientation import R_from_euler_xyz

    return R_from_euler_xyz(*EULER)


def _raw(tmp_path, formulation, *, case="clamped", t0=T0):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    card = eb.card(0, principal=ALPHAS, t_sf=T_SF, orientation=eb.rotated_orientation(*EULER))
    return eb.bar_config(
        mesh, tmp_path / "out", [card], eb.dirichlet(case, 2), t0=t0, formulation=formulation
    )


def _reference(formulation):
    R = _R()
    dT = T0 - T_SF
    C = eb.isotropic_c6()
    if formulation == "small_strain":
        eps_star = R @ np.diag(np.asarray(ALPHAS) * dT) @ R.T
        return -C @ eb.voigt(eps_star)
    F_m = R @ np.diag(np.exp(-np.asarray(ALPHAS) * dT)) @ R.T
    E_m = 0.5 * (F_m.T @ F_m - np.eye(3))
    S_m = eb.sym(C @ eb.voigt(E_m))
    return eb.voigt(F_m @ S_m @ F_m.T / np.linalg.det(F_m))


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_clamped_rotated_orthotropic_expansion(tmp_path, formulation):
    mgr = eb.run(_raw(tmp_path, formulation))
    stress = mgr.fields.to_original_numpy("Stress")
    ref = _reference(formulation)
    scale = np.abs(ref).max()
    assert scale > 1e7
    np.testing.assert_allclose(
        stress, np.broadcast_to(ref, stress.shape), rtol=RTOL, atol=RTOL * scale
    )


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_tangent_matches_finite_difference_of_the_force(tmp_path, formulation):
    mgr = eb.build(_raw(tmp_path, formulation, case="free"))
    op = mgr.components.fe_operators["mechanical"]
    integ, sim = op.integrator, op.sim
    assert integ._eig_on and integ._eig_oriented
    n = sim.Displacement.shape[0]
    rng = np.random.default_rng(7)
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
    Kv = y.to_numpy()
    np.testing.assert_allclose(Kv, fd, rtol=1e-6, atol=1e-6 * np.abs(fd).max())
    # The eigenstrain changes the response at this state (otherwise the check proves nothing).
    eig_free = force(u0)
    sim.Temperature.from_numpy(np.full(n, T_SF))
    assert np.abs(force(u0) - eig_free).max() > 1e-3 * np.abs(eig_free).max()
