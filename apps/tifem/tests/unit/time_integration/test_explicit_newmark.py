"""ExplicitNewmark: parameter validation, CFL dt, predictor/acceleration/velocity kernels."""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.Time_integration import ExplicitNewmark


def _dof_manager(mass, *, with_inverse=True):
    """Lumped-mass DOF manager; ``with_inverse=False`` forces the mass-division path."""
    mass = np.asarray(mass, dtype=np.float64)
    ndof = mass.size
    dm = SimpleNamespace(
        ndof=ndof,
        is_fixed=ti.field(ti.i32, shape=ndof),
        u_prescribed=ti.field(ti.f64, shape=ndof),
        mass=ti.field(ti.f64, shape=ndof),
        mass_inv=None,
        lumped_mass=None,
        lumped_mass_inv=None,
    )
    dm.mass.from_numpy(mass)
    if with_inverse:
        dm.mass_inv = ti.field(ti.f64, shape=ndof)
        dm.mass_inv.from_numpy(1.0 / mass)
    return dm


@ti.data_oriented
class _SpringModel:
    """f_int = k u, f_ext = constant."""

    def __init__(self, stiffness=1.0, f_ext=0.0):
        self.stiffness = stiffness
        self.f_ext = f_ext

    def compute_external_force(self, t, out):
        self._fill(out, self.f_ext)

    def compute_internal_force(self, u, v, out):
        self._spring(u, out, self.stiffness)

    @ti.kernel
    def _fill(self, out: ti.template(), val: ti.f64):
        for i in out:
            out[i] = val

    @ti.kernel
    def _spring(self, u: ti.template(), out: ti.template(), k: ti.f64):
        for i in out:
            out[i] = k * u[i]


def _integrator(ndof=5, *, mass=1.0, stiffness=1.0, f_ext=0.0, dt=1e-3, gamma=0.5):
    dof = _dof_manager(np.broadcast_to(np.asarray(mass, dtype=np.float64), (ndof,)).copy())
    return ExplicitNewmark(_SpringModel(stiffness, f_ext), dof, dt=dt, gamma=gamma)


@pytest.mark.parametrize("gamma", [0.5, 0.6, 1.0])
def test_valid_gamma_accepted_with_beta_zero_and_no_solve(gamma):
    integrator = _integrator(gamma=gamma)
    assert integrator.gamma == gamma
    assert integrator.beta == 0.0
    assert integrator.needs_solve() is False


@pytest.mark.parametrize("gamma", [0.4, 1.5])
def test_gamma_outside_half_to_one_raises(gamma):
    with pytest.raises(ValueError, match="gamma must be in range"):
        _integrator(gamma=gamma)


def test_cfl_dt_formula_and_scaling():
    dt = ExplicitNewmark.compute_cfl_dt(0.001, 5000.0, safety=0.8)
    assert np.isclose(dt, 0.8 * 0.001 / 5000.0)
    assert np.isclose(ExplicitNewmark.compute_cfl_dt(0.002, 5000.0, safety=0.8), 2 * dt)
    assert np.isclose(ExplicitNewmark.compute_cfl_dt(0.001, 10000.0, safety=0.8), 0.5 * dt)
    assert ExplicitNewmark.compute_cfl_dt(0.001, 5000.0) > 0


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((0.0, 5000.0), "h_min must be positive"),
        ((0.001, -5000.0), "c_max must be positive"),
        ((0.001, 5000.0, 0.0), "safety must be positive"),
    ],
)
def test_cfl_dt_rejects_non_positive_inputs(args, match):
    with pytest.raises(ValueError, match=match):
        ExplicitNewmark.compute_cfl_dt(*args)


@pytest.mark.kernel
def test_predictor_formula_per_dof():
    ndof, dt = 10, 0.001
    integrator = _integrator(ndof, dt=dt)
    u0 = np.arange(ndof, dtype=np.float64)
    v0 = 2.0 * u0
    a0 = 3.0 * u0
    integrator.u_n.from_numpy(u0)
    integrator.v_n.from_numpy(v0)
    integrator.a_n.from_numpy(a0)

    integrator.predictor()

    np.testing.assert_allclose(integrator.u_np1.to_numpy(), u0 + dt * v0 + 0.5 * dt * dt * a0)


def _accelerate(integrator, u0=0.0):
    integrator.u_n.fill(u0)
    integrator.v_n.fill(0.0)
    integrator.a_n.fill(0.0)
    integrator.u_np1.fill(u0)
    integrator.v_np1.fill(0.0)
    integrator._compute_net_force()
    integrator.explicit_update()
    return integrator.a_np1.to_numpy()


@pytest.mark.kernel
def test_acceleration_is_mass_inverse_times_net_force():
    masses = np.arange(1, 6, dtype=np.float64)
    integrator = ExplicitNewmark(
        _SpringModel(stiffness=0.0, f_ext=10.0), _dof_manager(masses), dt=1e-3
    )
    np.testing.assert_allclose(_accelerate(integrator), 10.0 / masses)


@pytest.mark.kernel
def test_acceleration_subtracts_internal_force():
    integrator = _integrator(stiffness=100.0)
    np.testing.assert_allclose(_accelerate(integrator, u0=0.1), -100.0 * 0.1)


@pytest.mark.kernel
def test_acceleration_with_tiny_mass_uses_inverse_without_precision_loss():
    integrator = _integrator(mass=1e-10, stiffness=0.0, f_ext=1.0)
    np.testing.assert_allclose(_accelerate(integrator), 1e10, rtol=1e-6)


@pytest.mark.kernel
@pytest.mark.parametrize("gamma", [0.5, 0.6])
def test_velocity_update_weights_accelerations_by_gamma(gamma):
    dt = 0.001
    integrator = _integrator(dt=dt, gamma=gamma)
    integrator.v_n.fill(10.0)
    integrator.a_n.fill(100.0)
    integrator.a_np1.fill(50.0)

    integrator.update_kinematics()

    expected = 10.0 + dt * ((1.0 - gamma) * 100.0 + gamma * 50.0)
    np.testing.assert_allclose(integrator.v_np1.to_numpy(), expected)


@pytest.mark.kernel
def test_zero_and_subnormal_mass_entries_give_finite_acceleration():
    integrator = ExplicitNewmark(
        SimpleNamespace(), _dof_manager([0.0, 1e-40, 2.0], with_inverse=False), dt=1e-4
    )
    integrator.tmp0.from_numpy(np.array([1.0, 1.0, 2.0]))

    integrator._compute_acceleration_with_mass_diag()

    a = integrator.a_np1.to_numpy()
    assert np.all(np.isfinite(a))
    assert a[2] == pytest.approx(1.0, abs=1e-10)


def test_step_dt_reaches_kernels_after_first_compile():
    """``step(dt)`` with a new dt takes effect: a free mass moves by v (dt1 + dt2), not 2 v dt1."""
    integrator = _integrator(ndof=3, stiffness=0.0, dt=1e-3)
    v0 = np.array([1.0, -2.0, 0.5])
    integrator.v_n.from_numpy(v0)
    integrator.step(1e-3)
    integrator.step(2.5e-4)
    np.testing.assert_allclose(integrator.u_n.to_numpy(), v0 * (1e-3 + 2.5e-4), rtol=1e-12)
