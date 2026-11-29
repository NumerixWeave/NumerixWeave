"""Constraint policies project, lift and enforce Dirichlet values without mutating their inputs."""

import numpy as np
import taichi as ti

from tifem.bc_loads.constraints import (
    DirichletNodesScalar,
    DirichletNodesVector,
    IdentityConstraints,
)


def test_identity_constraints_copy_without_mutation():
    x = ti.field(ti.f64, shape=(10,))
    out = ti.field(ti.f64, shape=(10,))
    arr = np.random.randn(10)
    x.from_numpy(arr.copy())

    bc = IdentityConstraints()
    bc.project_free(x, out)
    assert np.allclose(out.to_numpy(), arr)
    assert np.allclose(x.to_numpy(), arr)

    bc.lift(x, None, out)
    assert np.allclose(out.to_numpy(), arr)
    assert np.allclose(x.to_numpy(), arr)


def test_dirichlet_scalar_project_lift_apply():
    n = 6
    x = ti.field(ti.f64, shape=(n,))
    out = ti.field(ti.f64, shape=(n,))
    tmp = ti.field(ti.f64, shape=(n,))
    mask = ti.field(ti.i32, shape=(n,))
    xD = ti.field(ti.f64, shape=(n,))

    bc = DirichletNodesScalar(mask, xD)

    x_vals = np.arange(n, dtype=np.float64)
    x.from_numpy(x_vals)
    bc.set_dirichlet(np.array([[1], [4]], dtype=np.int32), np.array([10.0, -2.0]))

    bc.project_free(x, out)
    o = out.to_numpy()
    assert o[1] == 0.0 and o[4] == 0.0
    assert np.allclose(o[[0, 2, 3, 5]], np.array([0, 2, 3, 5], dtype=np.float64))
    assert np.allclose(x.to_numpy(), x_vals)

    bc.lift(x, None, out)
    o = out.to_numpy()
    assert o[1] == 10.0 and o[4] == -2.0
    assert np.allclose(o[[0, 2, 3, 5]], np.array([0, 2, 3, 5], dtype=np.float64))
    assert np.allclose(x.to_numpy(), x_vals)

    tmp.from_numpy(np.arange(n, dtype=np.float64))
    bc.apply_state(tmp, None)
    t = tmp.to_numpy()
    assert t[1] == 10.0 and t[4] == -2.0
    assert np.allclose(t[[0, 2, 3, 5]], np.array([0, 2, 3, 5], dtype=np.float64))

    bc.project_free(out, tmp)
    once = tmp.to_numpy()
    bc.project_free(tmp, out)
    assert np.allclose(once, out.to_numpy())


def test_dirichlet_scalar_build_hook_updates_prescribed_values():
    n = 3
    x_hat = ti.field(ti.f64, shape=(n,))
    out = ti.field(ti.f64, shape=(n,))
    mask = ti.field(ti.i32, shape=(n,))
    xD = ti.field(ti.f64, shape=(n,))

    class TimeDependentDirichlet(DirichletNodesScalar):
        def __init__(self, mask_field, xD_field, xD0):
            super().__init__(mask_field, xD_field, name="time_dirichlet")
            self.xD0 = np.array(xD0, dtype=np.float64)

        def build(self, state):
            self.xD.from_numpy(float(state.t) * self.xD0)

    bc = TimeDependentDirichlet(mask, xD, xD0=[1.0, -2.0, 3.5])
    bc.set_dirichlet(
        np.array([[0], [1], [2]], dtype=np.int32),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
    )

    class State:
        def __init__(self, t):
            self.t = t

    x_hat.from_numpy(np.zeros(n, dtype=np.float64))

    bc.build(State(0.0))
    bc.lift(x_hat, None, out)
    assert np.allclose(out.to_numpy(), np.zeros(n, dtype=np.float64))

    bc.build(State(1.0))
    bc.lift(x_hat, None, out)
    assert np.allclose(out.to_numpy(), np.array([1.0, -2.0, 3.5]))


def test_dirichlet_vector_constrains_only_selected_components():
    n = 5
    dim = 3
    u = ti.Vector.field(dim, ti.f64, shape=(n,))
    out = ti.Vector.field(dim, ti.f64, shape=(n,))
    tmp = ti.Vector.field(dim, ti.f64, shape=(n,))
    mask = ti.Vector.field(dim, ti.i32, shape=(n,))
    uD = ti.Vector.field(dim, ti.f64, shape=(n,))

    bc = DirichletNodesVector(mask, uD)

    u.from_numpy(np.random.randn(n, dim))
    u_np = u.to_numpy().copy()

    idx = np.array([[1], [3]], dtype=np.int32)
    vals = np.array([[10.0, 0.0], [0.0, -7.0]], dtype=np.float64)
    bc.set_dirichlet(idx, [0, 2], vals)

    bc.project_free(u, out)
    o = out.to_numpy()
    assert o[1, 0] == 0.0
    assert o[3, 2] == 0.0
    assert np.allclose(o[1, 1], u_np[1, 1])
    assert np.allclose(o[3, 1], u_np[3, 1])
    assert np.allclose(u.to_numpy(), u_np)

    bc.lift(u, None, out)
    o = out.to_numpy()
    assert o[1, 0] == 10.0
    assert o[3, 2] == -7.0
    assert np.allclose(o[0], u_np[0])

    tmp.from_numpy(u_np)
    bc.apply_state(tmp, None)
    t = tmp.to_numpy()
    assert t[1, 0] == 10.0
    assert t[3, 2] == -7.0
    assert np.allclose(t[1, 1], u_np[1, 1])
    assert np.allclose(t[3, 1], u_np[3, 1])

    bc.project_free(out, tmp)
    once = tmp.to_numpy()
    bc.project_free(tmp, out)
    assert np.allclose(once, out.to_numpy())


def test_dirichlet_vector_set_dirichlet_matches_reference_loop_for_two_regions():
    nnodes = 12
    dim = 3
    mask = ti.Vector.field(dim, ti.i32, shape=(nnodes,))
    xD = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
    mask.fill(0)
    xD.fill(0.0)
    constraint = DirichletNodesVector(mask, xD)

    regions = [
        (
            np.array([[2], [5], [7]], dtype=np.int32),
            [0, 2],
            np.array([[0.012, 0.036], [0.024, 0.048], [0.060, 0.072]], dtype=np.float64),
        ),
        (
            np.array([[4], [9]], dtype=np.int32),
            [1],
            np.array([[-0.003], [-0.006]], dtype=np.float64),
        ),
    ]
    for nodes, comps, vals in regions:
        constraint.set_dirichlet(nodes, comps, vals)

    ref_mask = np.zeros((nnodes, dim), dtype=np.int32)
    ref_xD = np.zeros((nnodes, dim), dtype=np.float64)
    for nodes, comps, vals in regions:
        for k in range(nodes.shape[0]):
            for ci, c in enumerate(comps):
                ref_mask[nodes[k, 0], c] = 1
                ref_xD[nodes[k, 0], c] = vals[k, ci]

    np.testing.assert_array_equal(mask.to_numpy(), ref_mask)
    np.testing.assert_allclose(xD.to_numpy(), ref_xD, rtol=1e-15, atol=0.0)


def test_dirichlet_vector_set_dirichlet_empty_input_is_noop():
    dim = 3
    mask = ti.Vector.field(dim, ti.i32, shape=(4,))
    xD = ti.Vector.field(dim, ti.f64, shape=(4,))
    mask.fill(0)
    xD.fill(0.0)
    constraint = DirichletNodesVector(mask, xD)

    constraint.set_dirichlet(np.zeros((0, 1), dtype=np.int32), [0, 1], np.zeros((0, 2)))

    assert mask.to_numpy().sum() == 0
    assert xD.to_numpy().sum() == 0.0
