"""Explicit Newmark on a unit-mass spring (omega = 100): CFL stability and gamma damping.

Below the critical step 2/omega the energy stays bounded, above it it grows;
gamma > 1/2 adds numerical damping.
"""

import itertools

import numpy as np
import pytest


@pytest.fixture
def oscillator_setup(taichi_initialized):
    """Create configurable oscillator for stability tests."""
    if taichi_initialized is None:
        pytest.skip("Taichi not available")

    ti = taichi_initialized

    class OscillatorSetup:
        def __init__(self, mass=1.0, stiffness=10000.0):
            self.mass = mass
            self.stiffness = stiffness
            self.omega = np.sqrt(stiffness / mass)
            self.cfl_dt = 2.0 / self.omega  # Critical time step

            self.dof = self._create_dof(ti, mass)
            self.model = self._create_model(ti, stiffness)

        def _create_dof(self, ti, mass):
            class DOF:
                def __init__(self):
                    self.ndof = 1
                    self.is_fixed = ti.field(ti.i8, shape=1)
                    self.u_prescribed = ti.field(ti.f64, shape=1)
                    self.mass = ti.field(ti.f64, shape=1)
                    self.mass_inv = ti.field(ti.f64, shape=1)

                    self.mass.fill(mass)
                    self.mass_inv.fill(1.0 / mass)

            return DOF()

        def _create_model(self, ti, stiffness):
            k = stiffness

            @ti.data_oriented
            class Model:
                def __init__(self):
                    self.k = k

                def compute_external_force(self, t, out):
                    self._fill(out, 0.0)

                def compute_internal_force(self, u, v, out):
                    self._spring(u, out)

                def apply_M(self, x, out):
                    self._copy(x, out)

                def apply_K_tangent(self, x, out, u, v):
                    self._stiff(x, out)

                @ti.kernel
                def _fill(self, out: ti.template(), val: ti.f64):
                    for i in out:
                        out[i] = val

                @ti.kernel
                def _spring(self, u: ti.template(), out: ti.template()):
                    for i in out:
                        out[i] = self.k * u[i]

                @ti.kernel
                def _copy(self, x: ti.template(), out: ti.template()):
                    for i in out:
                        out[i] = x[i]

                @ti.kernel
                def _stiff(self, x: ti.template(), out: ti.template()):
                    for i in out:
                        out[i] = self.k * x[i]

            return Model()

        def kinetic_energy(self, v):
            return 0.5 * self.mass * v**2

        def potential_energy(self, u):
            return 0.5 * self.stiffness * u**2

        def total_energy(self, u, v):
            return self.kinetic_energy(v) + self.potential_energy(u)

    return OscillatorSetup


def _run(setup, dt_ratio, gamma, n_steps, blowup=None):
    """Step from (u, v) = (1, 0); return the energy history (stops early past ``blowup``)."""
    from tifem.Time_integration import ExplicitNewmark

    integrator = ExplicitNewmark(setup.model, setup.dof, dt=dt_ratio * setup.cfl_dt, gamma=gamma)
    integrator.set_initial_state([1.0], [0.0])
    energies = []
    for _ in range(n_steps):
        integrator.step()
        energy = setup.total_energy(integrator.u_n[0], integrator.v_n[0])
        energies.append(energy)
        if blowup is not None and (not np.isfinite(energy) or energy > blowup):
            break
    return np.asarray(energies)


def _steps_for(setup, dt_ratio, periods):
    return int(periods * (2 * np.pi / setup.omega) / (dt_ratio * setup.cfl_dt))


@pytest.mark.parametrize(
    ("dt_ratio", "periods", "max_growth"),
    [(0.5, 10, 0.5), (0.95, 3, 15.0)],
)
def test_bounded_below_cfl(oscillator_setup, dt_ratio, periods, max_growth):
    """Energy stays finite; the bound is loose because amplitude error grows like (dt omega)^2."""
    setup = oscillator_setup()
    energies = _run(setup, dt_ratio, 0.5, _steps_for(setup, dt_ratio, periods))
    e0 = setup.total_energy(1.0, 0.0)
    assert np.all(np.isfinite(energies))
    assert (energies.max() - e0) / e0 < max_growth


def test_unstable_above_cfl(oscillator_setup):
    setup = oscillator_setup()
    e0 = setup.total_energy(1.0, 0.0)
    energies = _run(setup, 1.5, 0.5, _steps_for(setup, 1.5, 10), blowup=1e6 * e0)
    assert not np.isfinite(energies[-1]) or energies[-1] > 10 * e0


def test_gamma_above_half_stabilises_a_step_past_cfl(oscillator_setup):
    e_05 = _run(oscillator_setup(), 1.02, 0.5, 500, blowup=1e10)[-1]
    e_06 = _run(oscillator_setup(), 1.02, 0.6, 500, blowup=1e10)[-1]
    if np.isfinite(e_05):
        assert e_06 <= e_05
    else:
        assert np.isfinite(e_06)


def test_gamma_above_half_dissipates_energy_over_time(oscillator_setup):
    setup = oscillator_setup()
    steps_per_period = _steps_for(setup, 0.5, 1)
    energies = _run(setup, 0.5, 0.6, 10 * steps_per_period)
    per_period = energies[steps_per_period - 1 :: steps_per_period]
    assert np.mean(per_period[5:]) < np.mean(per_period[:5])


def test_larger_gamma_damps_more(oscillator_setup):
    finals = []
    for gamma in (0.5, 0.6, 0.7, 0.8):
        setup = oscillator_setup()
        finals.append(_run(setup, 0.5, gamma, _steps_for(setup, 0.5, 20))[-1])
    for weaker, stronger in itertools.pairwise(finals):
        assert stronger <= weaker * 1.01
