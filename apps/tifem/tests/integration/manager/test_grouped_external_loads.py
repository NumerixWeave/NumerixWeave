"""Check that grouped mechanics applies tangent-bearing loads once and shares load scratch."""

from types import SimpleNamespace

import numpy as np
import taichi as ti

from tifem.bc_loads import BCContext, ExternalLoadBase


class _MechanicalContribution:
    def __init__(self, scale):
        self.scale = scale

    def apply_A(self, v, state, out):
        out.from_numpy(out.to_numpy() + self.scale * v.to_numpy())

    def update_operator(self, state, policy=None):
        return None


class _LinearLoad(ExternalLoadBase):
    def __init__(self, scale):
        super().__init__(name="linear")
        self.scale = scale
        self.calls = 0
        self.refreshes = 0

    def assemble_fext(self, state, out_fext, *, add=True):
        return None

    def contributes_tangent(self):
        return True

    def apply_Kext(self, v, state, out):
        self.calls += 1
        out.from_numpy(out.to_numpy() + self.scale * v.to_numpy())

    def update_tangent(self, state):
        self.refreshes += 1


def test_grouped_operator_subtracts_load_tangent_and_reuses_scratch():
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

    sim = SimpleNamespace(Force=ti.Vector.field(3, dtype=ti.f64, shape=2))
    groups = (_MechanicalContribution(2.0), _MechanicalContribution(3.0))
    op = GroupedMechanicalOperator(groups, sim=sim)
    rebuilt = GroupedMechanicalOperator(groups, sim=sim)
    assert rebuilt._external_work is op._external_work

    v = ti.Vector.field(3, dtype=ti.f64, shape=2)
    y = ti.Vector.field(3, dtype=ti.f64, shape=2)
    direction = np.arange(6, dtype=np.float64).reshape(2, 3)
    v.from_numpy(direction)
    op.apply_A(v, sim, y)
    np.testing.assert_array_equal(y.to_numpy(), 5.0 * direction)

    load = _LinearLoad(0.5)
    op.bc_context = BCContext(loads=[load])
    op.update_operator(sim)
    assert load.refreshes == 1
    op.apply_A(v, sim, y)
    # K_total = K_int - K_ext
    np.testing.assert_allclose(y.to_numpy(), 4.5 * direction, rtol=0, atol=1e-14)
    assert load.calls == 1
