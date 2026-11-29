"""Nodal and surface-integral loads assemble f_ext with additive or overwrite semantics."""

import numpy as np
import taichi as ti

from tifem.bc_loads.loads import NodalLoadScalar, NodalLoadVector, SurfaceIntegralLoad
from tifem.bc_loads.providers import SurfaceLoadProvider


class _UniformProvider:
    """One 2-node face, one QP of weight ``w``, N = 0.5 per node, constant traction."""

    def __init__(self, weight, traction):
        self.weight = weight
        self.t = np.asarray(traction, dtype=np.float64)

    def n_faces(self):
        return 1

    def face_nodes(self, face_id):
        return [0, 1]

    def n_qp(self, face_id):
        return 1

    def qp_weight(self, face_id, q):
        return self.weight

    def shape_N(self, face_id, q, a):
        return 0.5

    def traction(self, face_id, q, state):
        return self.t


def test_nodal_load_scalar_accumulation():
    n = 4
    out = ti.field(ti.f64, shape=(n,))

    idx = ti.Vector.field(1, ti.i32, shape=(2,))
    vals = ti.field(ti.f64, shape=(2,))
    idx.from_numpy(np.array([[1], [3]], dtype=np.int32))
    vals.from_numpy(np.array([2.0, -1.5], dtype=np.float64))

    out.fill(0.0)
    NodalLoadScalar(idx, vals).assemble_fext(None, out, add=True)
    expected = np.zeros(n, dtype=np.float64)
    expected[1] = 2.0
    expected[3] = -1.5
    assert np.allclose(out.to_numpy(), expected)

    idx2 = ti.Vector.field(1, ti.i32, shape=(1,))
    vals2 = ti.field(ti.f64, shape=(1,))
    idx2.from_numpy(np.array([[1]], dtype=np.int32))
    vals2.from_numpy(np.array([0.5], dtype=np.float64))

    NodalLoadScalar(idx2, vals2).assemble_fext(None, out, add=True)
    expected[1] += 0.5
    assert np.allclose(out.to_numpy(), expected)


def test_nodal_load_vector_accumulation():
    n = 4
    dim = 3
    out = ti.Vector.field(dim, ti.f64, shape=(n,))

    idx = ti.Vector.field(1, ti.i32, shape=(2,))
    vals = ti.Vector.field(dim, ti.f64, shape=(2,))
    idx.from_numpy(np.array([[0], [2]], dtype=np.int32))
    vals.from_numpy(np.array([[1.0, 0.0, -1.0], [0.5, 2.0, 3.0]], dtype=np.float64))

    out.fill(0.0)
    NodalLoadVector(idx, vals).assemble_fext(None, out, add=True)
    expected = np.zeros((n, dim), dtype=np.float64)
    expected[0] = [1.0, 0.0, -1.0]
    expected[2] = [0.5, 2.0, 3.0]
    assert np.allclose(out.to_numpy(), expected)

    idx2 = ti.Vector.field(1, ti.i32, shape=(1,))
    vals2 = ti.Vector.field(dim, ti.f64, shape=(1,))
    idx2.from_numpy(np.array([[2]], dtype=np.int32))
    vals2.from_numpy(np.array([[0.5, 0.0, 0.5]], dtype=np.float64))

    NodalLoadVector(idx2, vals2).assemble_fext(None, out, add=True)
    expected[2] += [0.5, 0.0, 0.5]
    assert np.allclose(out.to_numpy(), expected)


def test_surface_integral_load_single_face():
    out = ti.Vector.field(3, ti.f64, shape=(2,))
    load = SurfaceIntegralLoad(_UniformProvider(2.0, [5.0, -1.0, 0.0]), [0])
    out.fill(0.0)
    load.assemble_fext(None, out, add=True)

    expected = np.array([[5.0, -1.0, 0.0], [5.0, -1.0, 0.0]])
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-10, atol=1e-14)


def test_surface_integral_load_accumulates_across_faces_with_shared_node():
    n_nodes = 3
    out = ti.Vector.field(3, ti.f64, shape=(n_nodes,))

    class MultiProvider:
        def n_faces(self):
            return 2

        def face_nodes(self, face_id):
            return [0, 1] if face_id == 0 else [1, 2]

        def n_qp(self, face_id):
            return 1 if face_id == 0 else 2

        def qp_weight(self, face_id, q):
            return 1.0 if face_id == 0 else 0.5

        def shape_N(self, face_id, q, a):
            if face_id == 0:
                return 0.5
            return {(0, 0): 0.25, (0, 1): 0.75, (1, 0): 0.6, (1, 1): 0.4}[(q, a)]

        def traction(self, face_id, q, state):
            if face_id == 0:
                return np.array([1.0, 0.0, 0.0])
            return np.array([0.0, 2.0, 0.0])

    load = SurfaceIntegralLoad(MultiProvider(), [0, 1])
    out.fill(0.0)
    load.assemble_fext(None, out, add=True)

    expected = np.zeros((n_nodes, 3))
    expected[0] += [0.5, 0.0, 0.0]
    expected[1] += [0.5, 0.0, 0.0]
    expected[1] += [0.0, 0.25, 0.0]
    expected[2] += [0.0, 0.75, 0.0]
    expected[1] += [0.0, 0.6, 0.0]
    expected[2] += [0.0, 0.4, 0.0]
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-10, atol=1e-14)


def test_surface_integral_load_add_flag_overwrites_or_accumulates():
    out = ti.Vector.field(3, ti.f64, shape=(2,))
    load = SurfaceIntegralLoad(_UniformProvider(1.0, [2.0, 0.0, 0.0]), [0])

    out.fill([10.0, 10.0, 10.0])
    load.assemble_fext(None, out, add=False)
    expected = np.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(out.to_numpy(), [expected, expected], rtol=1e-10, atol=1e-14)

    out.fill([1.0, 2.0, 3.0])
    load.assemble_fext(None, out, add=True)
    expected_add = np.array([2.0, 2.0, 3.0])
    np.testing.assert_allclose(out.to_numpy(), [expected_add, expected_add], rtol=1e-10, atol=1e-14)


def test_surface_load_provider_protocol_is_structural():
    assert isinstance(_UniformProvider(1.0, [0.0, 0.0, 0.0]), SurfaceLoadProvider)

    class IncompleteProvider:
        def n_faces(self):
            return 0

    assert not isinstance(IncompleteProvider(), SurfaceLoadProvider)
