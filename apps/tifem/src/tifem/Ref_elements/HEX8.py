import numpy as np
import taichi as ti

"""
* MHexahedron
 *
 *          v
 *   3----------2
 *   |\\     ^   |\
 *   | \\    |   | \
 *   |  \\   |   |  \
 *   |   7------+---6
 *   |   |  +-- |-- | -> u
 *   0---+---\\--1   |
 *    \\  |    \\  \\  |
 *     \\ |     \\  \\ |
 *      \\|      w  \\|
 *       4----------5
 *
 */
"""

# Natural coordinates of the eight nodes, in the element's node order.
HEX8_NODE_SIGNS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)


def hex8_gauss_rule(n_per_axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Tensor Gauss-Legendre rule on [-1, 1]^3: points (n^3, 3) and weights (n^3,)."""
    x, w = np.polynomial.legendre.leggauss(int(n_per_axis))
    pts = np.array([[a, b, c] for a in x for b in x for c in x], dtype=np.float64)
    wts = np.array([wa * wb * wc for wa in w for wb in w for wc in w], dtype=np.float64)
    return pts, wts


def hex8_natural_gradients(points: np.ndarray) -> np.ndarray:
    """Host twin of ``Hexahedron8R.get_dN``: dN_a/dxi at ``points`` (n, 3), shape (n, 8, 3)."""
    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    s = HEX8_NODE_SIGNS
    # factors (1 + s_a,k xi_k), shape (n, 8)
    fx = 1.0 + p[:, None, 0] * s[None, :, 0]
    fy = 1.0 + p[:, None, 1] * s[None, :, 1]
    fz = 1.0 + p[:, None, 2] * s[None, :, 2]
    dN = np.empty((p.shape[0], 8, 3), dtype=np.float64)
    dN[:, :, 0] = 0.125 * s[None, :, 0] * fy * fz
    dN[:, :, 1] = 0.125 * s[None, :, 1] * fx * fz
    dN[:, :, 2] = 0.125 * s[None, :, 2] * fx * fy
    return dN


@ti.data_oriented
class Hexahedron8R:
    """Linear 8-node hexahedron (1-point reduced or 2x2x2 rule); used mainly for fast tests."""

    def __init__(self, reducedI=True, ti_type=ti.f64):
        self.float_ti = ti_type
        self.d = 3
        if reducedI:
            self.nGP = 1
        else:
            self.nGP = 8

        self.nverts = 8

        self.F_nGP = 1
        self.F_nverts = 4  # number of vertices on the faces
        self.nFaces = 6
        self.nEdges = 12
        self.F_nedges = 4
        self.E_nverts = 2

        self.Faceid = ti.Vector.field(n=self.F_nverts, dtype=ti.i32, shape=(self.nFaces))
        self.Edgeid = ti.Vector.field(n=self.E_nverts, dtype=ti.i32, shape=(self.nEdges))
        self.Face_Eid = ti.Matrix.field(
            n=self.F_nedges, m=self.E_nverts, dtype=ti.i32, shape=(self.nFaces)
        )

        self.verts = ti.Vector.field(n=self.d, dtype=self.float_ti, shape=(self.nverts,))
        self.GPs = ti.Vector.field(
            n=self.d + 1, dtype=self.float_ti, shape=(self.nGP,)
        )  # (xi, eta, zeta, weight) per GP

        self.Nodal_contrib = ti.types.vector(self.nverts, self.float_ti)
        self.dN = ti.types.matrix(self.nverts, self.d, self.float_ti)

        # Precomputed shape function tables (filled after fill_GPs)
        self.N_qp = ti.field(dtype=self.float_ti, shape=(self.nGP, self.nverts))
        self.dN_qp = ti.field(dtype=self.float_ti, shape=(self.nGP, self.nverts, self.d))

        self.fill_verts()
        if reducedI:
            self.fill_GPsR()
        else:
            self.fill_GPs()
        self._precompute_SF_at_GPs()

    def fill_verts(self):
        verts = HEX8_NODE_SIGNS.copy()
        self.Faceid[0] = ti.Vector([0, 4, 7, 3])
        self.Faceid[1] = ti.Vector([1, 2, 6, 5])
        self.Faceid[2] = ti.Vector([0, 1, 5, 4])
        self.Faceid[3] = ti.Vector([2, 3, 7, 6])
        self.Faceid[4] = ti.Vector([0, 3, 2, 1])
        self.Faceid[5] = ti.Vector([4, 5, 6, 7])

        self.Edgeid[0] = ti.Vector([0, 1])
        self.Edgeid[1] = ti.Vector([1, 2])
        self.Edgeid[2] = ti.Vector([2, 3])
        self.Edgeid[3] = ti.Vector([3, 0])
        self.Edgeid[4] = ti.Vector([4, 5])
        self.Edgeid[5] = ti.Vector([5, 6])
        self.Edgeid[6] = ti.Vector([6, 7])
        self.Edgeid[7] = ti.Vector([7, 4])
        self.Edgeid[8] = ti.Vector([0, 4])
        self.Edgeid[9] = ti.Vector([1, 5])
        self.Edgeid[10] = ti.Vector([2, 6])
        self.Edgeid[11] = ti.Vector([3, 7])

        self.Face_Eid.from_numpy(
            np.asarray(
                [
                    [[0, 4], [4, 7], [7, 3], [3, 0]],
                    [[1, 2], [2, 6], [6, 5], [5, 1]],
                    [[0, 1], [1, 5], [5, 4], [4, 0]],
                    [[2, 3], [3, 7], [7, 6], [6, 2]],
                    [[0, 3], [3, 2], [2, 1], [1, 0]],
                    [[4, 5], [5, 6], [6, 7], [7, 4]],
                ],
                dtype=np.int32,
            )
        )

        self.verts.from_numpy(verts)

    @ti.func
    def ShapeFunction(self, x, y, z):
        return self.Nodal_contrib(
            [
                0.125 * (1.0 - x) * (1.0 - y) * (1.0 - z),
                0.125 * (1.0 + x) * (1.0 - y) * (1.0 - z),
                0.125 * (1.0 + x) * (1.0 + y) * (1.0 - z),
                0.125 * (1.0 - x) * (1.0 + y) * (1.0 - z),
                0.125 * (1.0 - x) * (1.0 - y) * (1.0 + z),
                0.125 * (1.0 + x) * (1.0 - y) * (1.0 + z),
                0.125 * (1.0 + x) * (1.0 + y) * (1.0 + z),
                0.125 * (1.0 - x) * (1.0 + y) * (1.0 + z),
            ]
        )

    @ti.func
    def get_dN(self, x, y, z):
        c = 0.125
        return self.dN(
            [
                [
                    -c * (1.0 - y) * (1.0 - z),
                    -c * (1.0 - x) * (1.0 - z),
                    -c * (1.0 - y) * (1.0 - x),
                ],
                [
                    c * (1.0 - y) * (1.0 - z),
                    -c * (1 + x) * (1 - z),
                    -c * (1 - y) * (1 + x),
                ],
                [
                    c * (1 + y) * (1.0 - z),
                    c * (1 + x) * (1 - z),
                    -c * (1 + y) * (1 + x),
                ],
                [
                    -c * (1.0 + y) * (1.0 - z),
                    c * (1.0 - x) * (1.0 - z),
                    -c * (1.0 - x) * (1.0 + y),
                ],
                [
                    -c * (1.0 - y) * (1.0 + z),
                    -c * (1.0 - x) * (1.0 + z),
                    c * (1.0 - x) * (1.0 - y),
                ],
                [
                    c * (1.0 - y) * (1.0 + z),
                    -c * (1.0 + x) * (1.0 + z),
                    c * (1.0 + x) * (1.0 - y),
                ],
                [
                    c * (1.0 + y) * (1.0 + z),
                    c * (1.0 + x) * (1.0 + z),
                    c * (1.0 + x) * (1.0 + y),
                ],
                [
                    -c * (1.0 + y) * (1.0 + z),
                    c * (1.0 - x) * (1.0 + z),
                    c * (1.0 - x) * (1.0 + y),
                ],
            ]
        )

    @ti.kernel
    def _precompute_SF_at_GPs(self):
        """Precompute shape function values and derivatives at all Gauss points."""
        for gp in range(self.nGP):
            x = self.GPs[gp][0]
            y = self.GPs[gp][1]
            z = self.GPs[gp][2]
            N = self.ShapeFunction(x, y, z)
            dN_val = self.get_dN(x, y, z)
            for i in range(self.nverts):
                self.N_qp[gp, i] = N[i]
                for j in ti.static(range(self.d)):
                    self.dN_qp[gp, i, j] = dN_val[i, j]

    @ti.func
    def SF_at_GP(self, GPi):
        """Return precomputed shape function values at Gauss point GPi."""
        N = self.Nodal_contrib(0.0)
        for i in ti.static(range(self.nverts)):
            N[i] = self.N_qp[GPi, i]
        return N

    @ti.func
    def dN_at_GP(self, GPi):
        """Return precomputed shape function derivatives at Gauss point GPi."""
        dN_val = self.dN(0.0)
        for i in ti.static(range(self.nverts)):
            for j in ti.static(range(self.d)):
                dN_val[i, j] = self.dN_qp[GPi, i, j]
        return dN_val

    def fill_GPsR(self):
        xyzw = np.empty([self.nGP, 4])
        xyzw[:, 0] = [0]
        xyzw[:, 1] = [0]
        xyzw[:, 2] = [0]
        xyzw[:, 3] = [8.0]
        self.GPs.from_numpy(xyzw.astype(np.float64))

    def fill_GPs(self):
        xyzw = np.empty([self.nGP, 4])
        c = 1.0 / np.sqrt(3.0)
        xyzw[:, 0] = [-c, -c, -c, -c, c, c, c, c]
        xyzw[:, 1] = [-c, -c, c, c, -c, -c, c, c]
        xyzw[:, 2] = [-c, c, -c, c, -c, c, -c, c]
        xyzw[:, 3] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.GPs.from_numpy(xyzw.astype(np.float64))
