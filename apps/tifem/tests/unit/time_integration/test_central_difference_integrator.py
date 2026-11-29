"""CentralDifferenceIntegrator on a 1-DOF spring-mass: buffer integrity, accuracy, energy."""

# No `from __future__ import annotations`: it breaks Taichi kernel annotations.

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.Time_integration.integrators import CentralDifferenceIntegrator

pytestmark = pytest.mark.kernel


class _SpringMass:
    """f_int = k u, f_ext = 0, no damping."""

    def __init__(self, k):
        self.k = k

    def compute_external_force(self, t, out):
        out[0] = 0.0

    def compute_internal_force(self, u, v, out):
        out[0] = self.k * float(u[0])


def _integrator(k=1.0, m=1.0, dt=0.01, u0=1.0, v0=0.0):
    dof = SimpleNamespace(
        ndof=1,
        is_fixed=ti.field(ti.i32, shape=1),
        u_prescribed=ti.field(ti.f64, shape=1),
        lumped_mass=ti.field(ti.f64, shape=1),
        lumped_mass_inv=ti.field(ti.f64, shape=1),
    )
    dof.lumped_mass[0] = m
    dof.lumped_mass_inv[0] = 1.0 / m
    integrator = CentralDifferenceIntegrator(
        model=_SpringMass(k), dof_manager=dof, dt=dt, dtype=ti.f64
    )
    integrator.set_initial_state(u0=[u0], v0=[v0])
    return integrator


def _step(integrator):
    integrator.predictor()
    integrator.explicit_update()
    integrator.update_kinematics()
    integrator.commit()


@pytest.mark.parametrize("steps_before", [0, 1])
def test_explicit_update_writes_a_tmp_and_leaves_a_n_untouched(steps_before):
    integrator = _integrator()
    for _ in range(steps_before):
        _step(integrator)
    a_n = float(integrator.a_n[0])

    integrator.predictor()
    integrator.explicit_update()

    assert float(integrator.a_n[0]) == a_n
    if steps_before == 0:
        # a = (f_ext - k u0) / m = -1 for k = m = u0 = 1
        np.testing.assert_allclose(float(integrator.a_tmp[0]), -1.0, atol=1e-12)


def test_multi_step_matches_harmonic_oscillator():
    dt, n_steps = 0.01, 200
    integrator = _integrator(dt=dt)
    times, u = [0.0], [1.0]
    for _ in range(n_steps):
        _step(integrator)
        times.append(integrator.t)
        u.append(float(integrator.u_n[0]))

    np.testing.assert_allclose(u, np.cos(np.array(times)), rtol=0.0, atol=0.01)


def test_undamped_energy_is_conserved():
    k, m, u0, v0 = 4.0, 2.0, 0.5, 1.0
    integrator = _integrator(k=k, m=m, dt=0.005, u0=u0, v0=v0)
    e0 = 0.5 * m * v0**2 + 0.5 * k * u0**2
    energies = []
    for _ in range(400):
        _step(integrator)
        u, v = float(integrator.u_n[0]), float(integrator.v_n[0])
        energies.append(0.5 * m * v**2 + 0.5 * k * u**2)

    np.testing.assert_allclose(energies, e0, rtol=0.02, atol=0.02)
