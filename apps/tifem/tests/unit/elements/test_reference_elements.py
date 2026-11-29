"""Reference elements HEX8 (reduced/full), HEX20, Tet4, Tet10: topology, shape functions, Gauss rules, precomputed tables."""

import itertools

import numpy as np
import pytest
import taichi as ti

from tifem.Ref_elements.HEX8 import Hexahedron8R
from tifem.Ref_elements.HEX20 import Hex20
from tifem.Ref_elements.Tet4 import Tet4
from tifem.Ref_elements.Tet10 import Tet10

_C = 1.0 / np.sqrt(3.0)
_HEX_FULL_GPS = [[*xyz, 1.0] for xyz in itertools.product([-_C, _C], repeat=3)]
_G1 = (5.0 - np.sqrt(5.0)) / 20.0
_H1 = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
_HEX_POINTS = [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (-0.3, 0.7, -0.2), (1.0, 1.0, 1.0)]
_TET_POINTS = [(0.25, 0.25, 0.25), (0.1, 0.2, 0.3), (0.5, 0.3, 0.1), (0.0, 0.0, 0.0)]

# name, factory, (d, nverts, nGP, nFaces, nEdges), sample points, expected Gauss rows (x, y, z, w)
ELEMENTS = {
    "hex8_reduced": (
        lambda: Hexahedron8R(reducedI=True),
        (3, 8, 1, 6, 12),
        _HEX_POINTS,
        [[0.0, 0.0, 0.0, 8.0]],
    ),
    "hex8_full": (
        lambda: Hexahedron8R(reducedI=False),
        (3, 8, 8, 6, 12),
        _HEX_POINTS,
        _HEX_FULL_GPS,
    ),
    "hex20": (Hex20, (3, 20, 8, 6, 12), _HEX_POINTS, _HEX_FULL_GPS),
    "tet4": (Tet4, (3, 4, 1, 4, 6), _TET_POINTS, [[0.25, 0.25, 0.25, 1.0 / 6.0]]),
    "tet10": (
        Tet10,
        (3, 10, 4, 4, 6),
        _TET_POINTS,
        [
            [_G1, _G1, _G1, 1.0 / 24.0],
            [_H1, _G1, _G1, 1.0 / 24.0],
            [_G1, _H1, _G1, 1.0 / 24.0],
            [_G1, _G1, _H1, 1.0 / 24.0],
        ],
    ),
}


@pytest.fixture(params=list(ELEMENTS), ids=list(ELEMENTS))
def case(request):
    factory, topology, points, gps = ELEMENTS[request.param]
    return request.param, factory(), topology, points, np.array(gps)


def _shape_functions(elem, x, y, z):
    """(N, dN, sum_i N_i X_i) at a reference point."""
    nv = elem.nverts
    N_out = ti.field(ti.f64, shape=(nv,))
    dN_out = ti.field(ti.f64, shape=(nv, 3))
    pos_out = ti.field(ti.f64, shape=(3,))

    @ti.kernel
    def run():
        N = elem.ShapeFunction(x, y, z)
        dN = elem.get_dN(x, y, z)
        pos = ti.math.vec3(0.0)
        for i in ti.static(range(nv)):
            N_out[i] = N[i]
            pos += N[i] * elem.verts[i]
            for k in ti.static(range(3)):
                dN_out[i, k] = dN[i, k]
        for k in ti.static(range(3)):
            pos_out[k] = pos[k]

    run()
    return N_out.to_numpy(), dN_out.to_numpy(), pos_out.to_numpy()


def _sorted_rows(a):
    a = np.asarray(a, dtype=np.float64)
    return a[np.lexsort(np.round(a, 12).T[::-1])]


def test_topology_counts(case):
    _name, elem, (d, nverts, nGP, nFaces, nEdges), _pts, _gps = case
    assert (elem.d, elem.nverts, elem.nGP, elem.nFaces, elem.nEdges) == (
        d,
        nverts,
        nGP,
        nFaces,
        nEdges,
    )


def test_vertices_faces_and_edges():
    hex8 = Hexahedron8R(reducedI=True)
    np.testing.assert_allclose(
        hex8.verts.to_numpy(),
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
    )
    assert hex8.Faceid[0].to_numpy().tolist() == [0, 4, 7, 3]
    assert hex8.Faceid[1].to_numpy().tolist() == [1, 2, 6, 5]
    assert hex8.Faceid[4].to_numpy().tolist() == [0, 3, 2, 1]
    assert hex8.Faceid[5].to_numpy().tolist() == [4, 5, 6, 7]
    assert hex8.Edgeid[0].to_numpy().tolist() == [0, 1]
    assert hex8.Edgeid[11].to_numpy().tolist() == [3, 7]

    hex20 = Hex20().verts.to_numpy()
    np.testing.assert_allclose(
        hex20[[0, 7, 8, 19]], [[-1, -1, -1], [-1, 1, 1], [0, -1, -1], [-1, 1, 0]]
    )

    tet4 = Tet4()
    np.testing.assert_allclose(tet4.verts.to_numpy(), [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert tet4.Faceid[0].to_numpy().tolist() == [1, 2, 3]
    assert tet4.Faceid[3].to_numpy().tolist() == [0, 1, 2]

    tet10 = Tet10().verts.to_numpy()
    np.testing.assert_allclose(
        tet10[[0, 3, 4, 9]], [[0, 0, 0], [0, 0, 1], [0.5, 0, 0], [0, 0.5, 0.5]]
    )


def test_shape_functions_partition_unity_and_reproduce_linear_fields(case):
    _name, elem, _topo, points, _gps = case
    for x, y, z in points:
        N, _dN, pos = _shape_functions(elem, x, y, z)
        assert N.sum() == pytest.approx(1.0, abs=1e-10)
        np.testing.assert_allclose(pos, [x, y, z], atol=1e-12)


def test_shape_function_derivatives_match_central_differences(case):
    """``get_dN`` is the derivative of ``ShapeFunction`` (Tet10 had dN_5/dx = 4x, not 4y)."""
    _name, elem, _topo, points, _gps = case
    step = 1e-6
    for x, y, z in points:
        _N, dN, _pos = _shape_functions(elem, x, y, z)
        np.testing.assert_allclose(dN.sum(axis=0), 0.0, atol=1e-10)
        for k in range(3):
            dp = np.zeros(3)
            dp[k] = step
            Np, _, _ = _shape_functions(elem, *(np.array([x, y, z]) + dp))
            Nm, _, _ = _shape_functions(elem, *(np.array([x, y, z]) - dp))
            np.testing.assert_allclose(dN[:, k], (Np - Nm) / (2 * step), atol=1e-7)


def test_shape_function_derivatives_hex8_center_and_tet4_constant():
    hex8 = Hexahedron8R(reducedI=True)
    _N, dN, _pos = _shape_functions(hex8, 0.0, 0.0, 0.0)
    np.testing.assert_allclose(dN, 0.125 * hex8.verts.to_numpy(), atol=1e-10)

    tet4 = Tet4()
    expected = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    for x, y, z in [(0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.1, 0.2, 0.3)]:
        _N, dN, _pos = _shape_functions(tet4, x, y, z)
        np.testing.assert_allclose(dN, expected, atol=1e-12)


def test_gauss_points_and_weights(case):
    _name, elem, _topo, _pts, gps = case
    np.testing.assert_allclose(
        _sorted_rows(elem.GPs.to_numpy()), _sorted_rows(gps), rtol=1e-10, atol=1e-12
    )


def test_precomputed_gauss_point_tables_match_on_the_fly_values(case):
    _name, elem, _topo, _pts, _gps = case
    nGP, nv = elem.nGP, elem.nverts
    N_err = ti.field(ti.f64, shape=(nGP, nv))
    dN_err = ti.field(ti.f64, shape=(nGP, nv, 3))

    @ti.kernel
    def compute_errors():
        for gp in range(nGP):
            x = elem.GPs[gp][0]
            y = elem.GPs[gp][1]
            z = elem.GPs[gp][2]
            N_fly = elem.ShapeFunction(x, y, z)
            dN_fly = elem.get_dN(x, y, z)
            N_pre = elem.SF_at_GP(gp)
            dN_pre = elem.dN_at_GP(gp)
            for i in ti.static(range(nv)):
                N_err[gp, i] = ti.abs(N_pre[i] - N_fly[i])
                for j in ti.static(range(3)):
                    dN_err[gp, i, j] = ti.abs(dN_pre[i, j] - dN_fly[i, j])

    compute_errors()
    assert N_err.to_numpy().max() < 1e-12
    assert dN_err.to_numpy().max() < 1e-12
