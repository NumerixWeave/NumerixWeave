import numpy as np
import taichi as ti

"""
* MTetrahedron10
 *
 *              2
 *            ,/|`\
 *          ,/  |  `\
 *        ,6    '.   `5
 *      ,/       8     `\
 *    ,/         |       `\
 *   0--------4--'.--------1
 *    `\\.         |      ,/
 *       `\\.      |    ,9
 *          `7.   '. ,/
 *             `\\. |/
 *                `3
 *
map[10] = {0, 1, 2, 3, 4, 5, 6, 7, 9, 8};
 """


@ti.data_oriented
class Tet10:
    def __init__(self, ti_type=ti.f64):
        self.float_ti = ti_type
        self.d = 3
        self.nGP = 4

        self.nverts = 10

        self.F_nGP = 1  # number of Gauss points on the faces
        self.F_nverts = 6  # number of vertices on the faces
        self.nFaces = 4
        self.nEdges = 6
        self.F_nedges = 3
        self.E_nverts = 3  # number of vertices on the edges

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
        self.fill_GPs()
        self._precompute_SF_at_GPs()

    def fill_verts(self):
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [
                    0.5,
                    0.0,
                    0.0,
                ],
                [0.5, 0.5, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.5, 0.0, 0.5],
                [0.0, 0.5, 0.5],
            ],
            dtype=np.float64,
        )
        self.Faceid[0] = ti.Vector([0, 3, 2, 7, 9, 6])
        self.Faceid[1] = ti.Vector([0, 1, 3, 4, 8, 7])
        self.Faceid[2] = ti.Vector([0, 2, 1, 6, 5, 4])
        self.Faceid[3] = ti.Vector([1, 2, 3, 5, 9, 8])

        self.Edgeid[0] = ti.Vector([0, 1, 4])
        self.Edgeid[1] = ti.Vector([1, 2, 5])
        self.Edgeid[2] = ti.Vector([2, 0, 6])
        self.Edgeid[3] = ti.Vector([0, 3, 7])
        self.Edgeid[4] = ti.Vector([1, 3, 8])
        self.Edgeid[5] = ti.Vector([2, 3, 9])

        self.Face_Eid.from_numpy(
            np.asarray(
                [
                    [[0, 3, 7], [3, 2, 9], [2, 0, 6]],
                    [[0, 1, 4], [1, 3, 8], [3, 0, 7]],
                    [[0, 2, 6], [2, 1, 5], [1, 0, 4]],
                    [[1, 2, 5], [2, 3, 9], [3, 1, 8]],
                ],
                dtype=np.int32,
            )
        )

        self.verts.from_numpy(verts)

    @ti.func
    def ShapeFunction(self, x, y, z):
        omxyz = 1.0 - x - y - z
        return self.Nodal_contrib(
            [
                omxyz * (2.0 * omxyz - 1.0),
                x * (2.0 * x - 1.0),
                y * (2.0 * y - 1.0),
                z * (2.0 * z - 1.0),
                4.0 * x * omxyz,
                4.0 * x * y,
                4.0 * y * omxyz,
                4.0 * z * omxyz,
                4.0 * z * x,
                4.0 * z * y,
            ]
        )

    @ti.func
    def get_dN(self, x, y, z):
        c = 4.0
        c1 = c * (x + y + z) - 3.0
        c2 = c * (1.0 - x - y - z)
        return self.dN(
            [
                [c1, c1, c1],
                [c * x - 1.0, 0.0, 0.0],
                [0.0, c * y - 1.0, 0.0],
                [0.0, 0.0, c * z - 1.0],
                [c2 - c * x, -c * x, -c * x],
                [c * y, c * x, 0.0],  # see lesson L20261106-2e90
                [-c * y, c2 - c * y, -c * y],
                [-c * z, -c * z, c2 - c * z],
                [c * z, 0.0, c * x],
                [0.0, c * z, c * y],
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

    def fill_GPs(self):
        xyzw = np.empty([self.nGP, 4])
        g1 = (5.0 - np.sqrt(5.0)) / 20.0
        h1 = (5.0 + 3.0 * np.sqrt(5.0)) / 20.0
        w1 = 1.0 / 24.0
        xyzw[:, 0] = [g1, h1, g1, g1]
        xyzw[:, 1] = [g1, g1, h1, g1]
        xyzw[:, 2] = [g1, g1, g1, h1]
        xyzw[:, 3] = [w1, w1, w1, w1]
        self.GPs.from_numpy(xyzw.astype(np.float64))
