"""Check that grouped mechanics refuses tangent-bearing loads and shares load scratch."""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.bc_loads import BCContext
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator


class _MechanicalContribution:
    def __init__(self, scale):
        self.scale = scale

    def apply_A(self, v, state, out):
        out.from_numpy(out.to_numpy() + self.scale * v.to_numpy())


class _LinearLoad:
    def __init__(self, scale):
        self.scale = scale
        self.calls = 0

    def contributes_tangent(self):
        return True

    def apply_Kext(self, v, state, out):
        self.calls += 1
        out.from_numpy(out.to_numpy() + self.scale * v.to_numpy())


def test_grouped_operator_refuses_tangent_loads_and_reuses_scratch():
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
    with pytest.raises(NotImplementedError, match="external-load tangents"):
        op.apply_A(v, sim, y)
    with pytest.raises(NotImplementedError, match="external-load tangents"):
        op.update_operator(sim)
    assert load.calls == 0
