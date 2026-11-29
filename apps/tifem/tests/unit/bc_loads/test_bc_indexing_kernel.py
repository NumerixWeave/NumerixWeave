"""TimeIntegratorBase rebuilds fixed-DOF index lists and applies the fused K_eff."""

import numpy as np
import pytest
import taichi as ti

from tifem.Time_integration.integrators import TimeIntegratorBase


class DummyDofManager:
    def __init__(self, ndof: int):
        self.ndof = ndof
        self.is_fixed = ti.field(ti.i8, shape=ndof)
        self.u_prescribed = ti.field(ti.f64, shape=ndof)
        self.is_fixed.fill(0)
        self.u_prescribed.fill(0.0)


@ti.data_oriented
class DummyModelNoDamping:
    def __init__(self, scale_m: float = 1.0, scale_k: float = 1.0):
        self.scale_m = scale_m
        self.scale_k = scale_k

    @ti.kernel
    def apply_M(self, x: ti.template(), out: ti.template()):
        for i in out:
            out[i] = ti.f64(self.scale_m) * x[i]

    @ti.kernel
    def apply_K_tangent(
        self,
        x: ti.template(),
        out: ti.template(),
        _u_hat: ti.template(),
        _v_hat: ti.template(),
    ):
        for i in out:
            out[i] = ti.f64(self.scale_k) * x[i]


@ti.data_oriented
class DummyModelWithDamping(DummyModelNoDamping):
    def __init__(self, scale_m: float = 1.0, scale_d: float = 1.0, scale_k: float = 1.0):
        super().__init__(scale_m=scale_m, scale_k=scale_k)
        self.scale_d = scale_d

    @ti.kernel
    def apply_D(self, x: ti.template(), out: ti.template()):
        for i in out:
            out[i] = ti.f64(self.scale_d) * x[i]


@pytest.fixture
def simple_integrator_setup(skip_if_no_taichi):
    dof_manager = DummyDofManager(ndof=8)
    model = DummyModelNoDamping()
    integrator = TimeIntegratorBase(model, dof_manager, dt=1.0)
    return model, dof_manager, integrator


@pytest.mark.taichi
@pytest.mark.tier_b
def test_integrator_rebuild_bc_indices(simple_integrator_setup):
    _, dof_manager, integrator = simple_integrator_setup
    assert integrator.num_fixed_dofs == 0

    is_fixed = dof_manager.is_fixed.to_numpy()
    is_fixed[[2, 3, 4]] = 1
    dof_manager.is_fixed.from_numpy(is_fixed)

    integrator.rebuild_bc_indices()
    assert integrator.num_fixed_dofs == 3

    prescribed = dof_manager.u_prescribed.to_numpy()
    prescribed[[2, 3, 4]] = 0.0
    dof_manager.u_prescribed.from_numpy(prescribed)

    u_values = np.full(dof_manager.ndof, 99.0)
    integrator.u_np1.from_numpy(u_values)
    integrator.enforce_dirichlet_u(integrator.u_np1)

    updated = integrator.u_np1.to_numpy()
    np.testing.assert_allclose(updated[[2, 3, 4]], 0.0)
    assert updated[0] == pytest.approx(99.0)


@pytest.mark.taichi
@pytest.mark.tier_b
def test_fused_keff_compile_time_branching(skip_if_no_taichi):
    ndof = 5
    x = ti.field(ti.f64, shape=ndof)
    out = ti.field(ti.f64, shape=ndof)
    x.from_numpy(np.arange(ndof, dtype=np.float64))

    dof_manager = DummyDofManager(ndof=ndof)

    model_with_d = DummyModelWithDamping(scale_m=1.0, scale_d=2.0, scale_k=3.0)
    integrator_with_d = TimeIntegratorBase(model_with_d, dof_manager, dt=1.0)
    integrator_with_d.cM = 1.0
    integrator_with_d.cD = 1.0
    integrator_with_d.cK = 1.0
    integrator_with_d.apply_Keff(x, out, use_fused=True)

    expected_with_d = 6.0 * x.to_numpy()
    np.testing.assert_allclose(out.to_numpy(), expected_with_d)

    model_no_d = DummyModelNoDamping(scale_m=1.0, scale_k=3.0)
    integrator_no_d = TimeIntegratorBase(model_no_d, dof_manager, dt=1.0)
    integrator_no_d.cM = 1.0
    integrator_no_d.cK = 1.0
    integrator_no_d.apply_Keff(x, out, use_fused=True)

    expected_no_d = 4.0 * x.to_numpy()
    np.testing.assert_allclose(out.to_numpy(), expected_no_d)
