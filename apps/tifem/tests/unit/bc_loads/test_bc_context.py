"""BCContext fans build/assemble_fext/apply_Kext out to its constraints and loads."""

import numpy as np
import taichi as ti

from tifem.bc_loads.constraints import ConstraintPolicyBase
from tifem.bc_loads.loads import ExternalLoadBase, NodalLoadScalar
from tifem.bc_loads.manager import BCContext


class NoCallConstraints(ConstraintPolicyBase):
    def project_free(self, x, out):
        raise RuntimeError("project_free should not be called")

    def lift(self, x_hat, state, out_full):
        raise RuntimeError("lift should not be called")

    def apply_state(self, x_full, state):
        raise RuntimeError("apply_state should not be called")


def test_bc_context_assemble_fext_add_flag():
    n = 4
    out = ti.field(ti.f64, shape=(n,))
    out.from_numpy(np.ones(n, dtype=np.float64))

    idx = ti.Vector.field(1, ti.i32, shape=(1,))
    vals = ti.field(ti.f64, shape=(1,))
    idx.from_numpy(np.array([[2]], dtype=np.int32))
    vals.from_numpy(np.array([3.0], dtype=np.float64))
    load = NodalLoadScalar(idx, vals)

    ctx = BCContext(constraints=NoCallConstraints(), loads=[load])

    ctx.assemble_fext(None, out, add=False)
    expected = np.zeros(n, dtype=np.float64)
    expected[2] = 3.0
    assert np.allclose(out.to_numpy(), expected)

    ctx.assemble_fext(None, out, add=True)
    expected[2] += 3.0
    assert np.allclose(out.to_numpy(), expected)


class BuildTrackingConstraints(ConstraintPolicyBase):
    def __init__(self):
        super().__init__(name="build_tracking")
        self.calls = []

    def build(self, state):
        self.calls.append(state)

    def project_free(self, x, out):
        raise RuntimeError("project_free should not be called")

    def lift(self, x_hat, state, out_full):
        raise RuntimeError("lift should not be called")

    def apply_state(self, x_full, state):
        raise RuntimeError("apply_state should not be called")


class BuildTrackingLoad(ExternalLoadBase):
    def __init__(self, name):
        super().__init__(name=name)
        self.calls = []

    def build(self, state):
        self.calls.append(state)

    def assemble_fext(self, state, out_fext, *, add: bool = True):
        raise RuntimeError("assemble_fext should not be called")

    def apply_Kext(self, v, state, out_y):
        raise RuntimeError("apply_Kext should not be called")


def test_bc_context_build_invokes_constraints_and_loads():
    constraint = BuildTrackingConstraints()
    load_a = BuildTrackingLoad("A")
    load_b = BuildTrackingLoad("B")
    ctx = BCContext(constraints=constraint, loads=[load_a, load_b])

    state = object()
    ctx.build(state)

    assert constraint.calls == [state]
    assert load_a.calls == [state]
    assert load_b.calls == [state]


@ti.data_oriented
class DummyTangentLoad(ExternalLoadBase):
    def __init__(self, alpha: float):
        super().__init__(name="dummy_tangent")
        self.alpha = alpha

    def contributes_tangent(self) -> bool:
        return True

    @ti.kernel
    def _apply(self, v: ti.template(), out_y: ti.template()):
        for I in ti.grouped(v):
            out_y[I] += self.alpha * v[I]

    def apply_Kext(self, v, state, out_y):
        self._apply(v, out_y)

    def assemble_fext(self, state, out_fext, *, add: bool = True):
        raise RuntimeError("assemble_fext should not be called")


class NoTangentLoad(ExternalLoadBase):
    def assemble_fext(self, state, out_fext, *, add: bool = True):
        raise RuntimeError("assemble_fext should not be called")

    def apply_Kext(self, v, state, out_y):
        raise RuntimeError("apply_Kext should not be called")


def test_bc_context_apply_kext_skips_non_tangent_loads():
    n = 4
    v = ti.field(ti.f64, shape=(n,))
    out = ti.field(ti.f64, shape=(n,))
    v_vals = np.random.randn(n)
    v.from_numpy(v_vals)
    out.from_numpy(np.ones(n, dtype=np.float64))

    load_a = DummyTangentLoad(alpha=2.0)
    load_b = DummyTangentLoad(alpha=-0.5)
    load_skip = NoTangentLoad()
    ctx = BCContext(loads=[load_a, load_skip, load_b])

    ctx.apply_Kext(v, None, out, add=False)
    expected = (2.0 - 0.5) * v_vals
    assert np.allclose(out.to_numpy(), expected)

    ctx.apply_Kext(v, None, out, add=True)
    expected = expected + (2.0 - 0.5) * v_vals
    assert np.allclose(out.to_numpy(), expected)
