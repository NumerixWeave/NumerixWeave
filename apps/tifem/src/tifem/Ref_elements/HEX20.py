import numpy as np
import taichi as ti

"""
/*
 * MHexahedron20
 *
 *   3----13----2
 *   |\\         |\
 *   | 15       | 14
 *   9  \\       11 \
 *   |   7----19+---6
 *   |   |      |   |
 *   0---+-8----1   |
 *    \\  17      \\  18
 *    10 |        12|
 *      \\|         \\|
 *       4----16----5
 *
 */

INP/VTK file:
map[20] = {0,  1, 2,  3,  4,  5,  6,  7,  8,  11,
            13, 9, 16, 18, 19, 17, 10, 12, 14, 15};
UNV:
map[20] = {0,  8,  1, 11, 2, 13, 3, 9,  10, 12,
            14, 15, 4, 16, 5, 18, 6, 19, 7,  17};

"""


@ti.data_oriented
class Hex20:
    def __init__(self, Mfull=True, ti_type=ti.f64, *, full_stiffness=False):
        self.float_ti = ti_type
        self.d = 3
        self.nGP = 27 if full_stiffness else 8
        self.nverts = 20

        self.F_nGP = 4  # 2x2 rule per face
        self.F_nverts = 8  # faces treated as quad8 for tractions
        self.nFaces = 6
        self.nEdges = 12
        self.F_nedges = 4
        self.E_nverts = 3

        self.Faceid = ti.Vector.field(n=self.F_nverts, dtype=ti.i32, shape=(6))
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
        if not full_stiffness:
            self.fill_GPs()
        if Mfull or full_stiffness:
            self.nGP_Full = 27
            # The full stiffness and mass rules use the same quadrature table.
            self.GPs_Full = (
                self.GPs
                if full_stiffness
                else ti.Vector.field(n=self.d + 1, dtype=self.float_ti, shape=(self.nGP_Full,))
            )
            self.fillGP_full()
        self._precompute_SF_at_GPs()

    def fill_verts(self):
        verts = np.array(
            [
                [-1, -1, -1],
                [1, -1, -1],
                [1, 1, -1],
                [-1, 1, -1],
                [-1, -1, 1],
                [1, -1, 1],
                [1, 1, 1],
                [-1, 1, 1],
                [0, -1, -1],
                [1, 0, -1],
                [0, 1, -1],
                [-1, 0, -1],
                [0, -1, 1],
                [1, 0, 1],
                [0, 1, 1],
                [-1, 0, 1],
                [-1, -1, 0],
                [1, -1, 0],
                [1, 1, 0],
                [-1, 1, 0],
            ],
            dtype=np.float64,
        )

        self.Faceid[0] = ti.Vector([0, 4, 7, 3, 16, 15, 19, 11])
        self.Faceid[1] = ti.Vector([1, 2, 6, 5, 9, 18, 13, 17])
        self.Faceid[2] = ti.Vector([0, 1, 5, 4, 8, 17, 12, 16])
        self.Faceid[3] = ti.Vector([2, 3, 7, 6, 10, 19, 14, 18])
        self.Faceid[4] = ti.Vector([0, 3, 2, 1, 11, 10, 9, 8])
        self.Faceid[5] = ti.Vector([4, 5, 6, 7, 12, 13, 14, 15])

        self.Edgeid[0] = ti.Vector([0, 1, 8])
        self.Edgeid[1] = ti.Vector([1, 2, 9])
        self.Edgeid[2] = ti.Vector([2, 3, 10])
        self.Edgeid[3] = ti.Vector([3, 0, 11])
        self.Edgeid[4] = ti.Vector([4, 5, 12])
        self.Edgeid[5] = ti.Vector([5, 6, 13])
        self.Edgeid[6] = ti.Vector([6, 7, 14])
        self.Edgeid[7] = ti.Vector([7, 4, 15])
        self.Edgeid[8] = ti.Vector([0, 4, 16])
        self.Edgeid[9] = ti.Vector([1, 5, 17])
        self.Edgeid[10] = ti.Vector([2, 6, 18])
        self.Edgeid[11] = ti.Vector([3, 7, 19])

        self.Face_Eid.from_numpy(
            np.asarray(
                [
                    [[0, 4, 16], [4, 7, 15], [7, 3, 19], [3, 0, 11]],
                    [[1, 2, 9], [2, 6, 18], [6, 5, 13], [5, 1, 17]],
                    [[0, 1, 8], [1, 5, 17], [5, 4, 12], [4, 0, 16]],
                    [[2, 3, 10], [3, 7, 19], [7, 6, 14], [6, 2, 18]],
                    [[0, 3, 11], [3, 2, 10], [2, 1, 9], [1, 0, 8]],
                    [[4, 5, 12], [5, 6, 13], [6, 7, 14], [7, 4, 15]],
                ],
                dtype=np.int32,
            )
        )
        self.verts.from_numpy(verts)

    @ti.func
    def ShapeFunction(self, x, y, z):
        xm = 1.0 - x
        ym = 1.0 - y
        zm = 1.0 - z
        xp = 1.0 + x
        yp = 1.0 + y
        zp = 1.0 + z
        omx2 = 1.0 - x * x
        omy2 = 1.0 - y * y
        omz2 = 1.0 - z * z
        return self.Nodal_contrib(
            [
                xm * ym * zm * (-2.0 - x - y - z) / 8.0,
                xp * ym * zm * (-2.0 + x - y - z) / 8.0,
                xp * yp * zm * (-2.0 + x + y - z) / 8.0,
                xm * yp * zm * (-2.0 - x + y - z) / 8.0,
                xm * ym * zp * (-2.0 - x - y + z) / 8.0,
                xp * ym * zp * (-2.0 + x - y + z) / 8.0,
                xp * yp * zp * (-2.0 + x + y + z) / 8.0,
                xm * yp * zp * (-2.0 - x + y + z) / 8.0,
                omx2 * ym * zm / 4.0,
                xp * omy2 * zm / 4.0,
                omx2 * yp * zm / 4.0,
                xm * omy2 * zm / 4.0,
                omx2 * ym * zp / 4.0,
                xp * omy2 * zp / 4.0,
                omx2 * yp * zp / 4.0,
                xm * omy2 * zp / 4.0,
                xm * ym * omz2 / 4.0,
                xp * ym * omz2 / 4.0,
                xp * yp * omz2 / 4.0,
                xm * yp * omz2 / 4.0,
            ]
        )

    @ti.func
    def get_dN(self, x, y, z):
        xm = 1.0 - x
        ym = 1.0 - y
        zm = 1.0 - z
        xp = 1.0 + x
        yp = 1.0 + y
        zp = 1.0 + z
        omx2 = 1.0 - x * x
        omy2 = 1.0 - y * y
        omz2 = 1.0 - z * z
        return self.dN(
            [
                [
                    -xm * ym * zm / 8.0 - ym * (-2.0 - x - y - z) * zm / 8.0,
                    -xm * ym * zm / 8.0 - xm * (-2.0 - x - y - z) * zm / 8.0,
                    -xm * ym * (-2.0 - x - y - z) / 8.0 - xm * ym * zm / 8.0,
                ],
                [
                    xp * ym * zm / 8.0 + ym * (-2.0 + x - y - z) * zm / 8.0,
                    -xp * ym * zm / 8.0 - xp * (-2.0 + x - y - z) * zm / 8.0,
                    -xp * ym * (-2.0 + x - y - z) / 8.0 - xp * ym * zm / 8.0,
                ],
                [
                    xp * yp * zm / 8.0 + yp * (-2.0 + x + y - z) * zm / 8.0,
                    xp * yp * zm / 8.0 + xp * (-2.0 + x + y - z) * zm / 8.0,
                    -xp * yp * (-2.0 + x + y - z) / 8.0 - xp * yp * zm / 8.0,
                ],
                [
                    -xm * yp * zm / 8.0 - yp * (-2.0 - x + y - z) * zm / 8.0,
                    xm * yp * zm / 8.0 + xm * (-2.0 - x + y - z) * zm / 8.0,
                    -xm * yp * (-2.0 - x + y - z) / 8.0 - xm * yp * zm / 8.0,
                ],
                [
                    -xm * ym * zp / 8.0 - ym * (-2.0 - x - y + z) * zp / 8.0,
                    -xm * ym * zp / 8.0 - xm * (-2.0 - x - y + z) * zp / 8.0,
                    xm * ym * (-2.0 - x - y + z) / 8.0 + xm * ym * zp / 8.0,
                ],
                [
                    xp * ym * zp / 8.0 + ym * (-2.0 + x - y + z) * zp / 8.0,
                    -xp * ym * zp / 8.0 - xp * (-2.0 + x - y + z) * zp / 8.0,
                    xp * ym * (-2.0 + x - y + z) / 8.0 + xp * ym * zp / 8.0,
                ],
                [
                    xp * yp * zp / 8.0 + yp * (-2.0 + x + y + z) * zp / 8.0,
                    xp * yp * zp / 8.0 + xp * (-2.0 + x + y + z) * zp / 8.0,
                    xp * yp * (-2.0 + x + y + z) / 8.0 + xp * yp * zp / 8.0,
                ],
                [
                    -xm * yp * zp / 8.0 - yp * (-2.0 - x + y + z) * zp / 8.0,
                    xm * yp * zp / 8.0 + xm * (-2.0 - x + y + z) * zp / 8.0,
                    xm * yp * (-2.0 - x + y + z) / 8.0 + xm * yp * zp / 8.0,
                ],
                [-x * ym * zm / 2.0, -omx2 * zm / 4.0, -omx2 * ym / 4.0],
                [omy2 * zm / 4.0, -xp * y * zm / 2.0, -xp * omy2 / 4.0],
                [-x * yp * zm / 2.0, omx2 * zm / 4.0, -omx2 * yp / 4.0],
                [-omy2 * zm / 4.0, -xm * y * zm / 2.0, -xm * omy2 / 4.0],
                [-x * ym * zp / 2.0, -omx2 * zp / 4.0, omx2 * ym / 4.0],
                [omy2 * zp / 4.0, -xp * y * zp / 2.0, xp * omy2 / 4.0],
                [-x * yp * zp / 2.0, omx2 * zp / 4.0, omx2 * yp / 4.0],
                [-omy2 * zp / 4.0, -xm * y * zp / 2.0, xm * omy2 / 4.0],
                [-ym * omz2 / 4.0, -xm * omz2 / 4.0, -xm * ym * z / 2.0],
                [ym * omz2 / 4.0, -xp * omz2 / 4.0, -xp * ym * z / 2.0],
                [yp * omz2 / 4.0, xp * omz2 / 4.0, -xp * yp * z / 2.0],
                [-yp * omz2 / 4.0, xm * omz2 / 4.0, -xm * yp * z / 2.0],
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
        xyzw = np.empty([8, 4])
        c = 1.0 / np.sqrt(3.0)
        xyzw[:, 0] = [-c, c, -c, c, -c, c, -c, c]
        xyzw[:, 1] = [-c, -c, c, c, -c, -c, c, c]
        xyzw[:, 2] = [-c, -c, -c, -c, c, c, c, c]
        xyzw[:, 3] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        self.GPs.from_numpy(xyzw.astype(np.float64))

    def fillGP_full(self):
        xyzw = np.empty([27, 4])
        c1 = 5 / 9
        c2 = 8 / 9
        alpha = np.sqrt(3 / 5)
        wg1 = c1**3
        wg2 = c1**2 * c2
        wg3 = c1 * c2**2
        wg4 = c2**3

        xyzw[0:27:3, 0] = -alpha
        xyzw[1:27:3, 0] = 0.0
        xyzw[2:27:3, 0] = alpha

        xyzw[0:3, 1] = -alpha
        xyzw[3:6, 1] = 0.0
        xyzw[6:9, 1] = +alpha
        xyzw[9:12, 1] = -alpha
        xyzw[12:15, 1] = 0.0
        xyzw[15:18, 1] = +alpha
        xyzw[18:21, 1] = -alpha
        xyzw[21:24, 1] = 0.0
        xyzw[24:27, 1] = +alpha

        xyzw[0:9, 2] = -alpha
        xyzw[9:18, 2] = 0.0
        xyzw[18:27, 2] = +alpha

        xyzw[:, 3] = [
            wg1,
            wg2,
            wg1,
            wg2,
            wg3,
            wg2,
            wg1,
            wg2,
            wg1,
            wg2,
            wg3,
            wg2,
            wg3,
            wg4,
            wg3,
            wg2,
            wg3,
            wg2,
            wg1,
            wg2,
            wg1,
            wg2,
            wg3,
            wg2,
            wg1,
            wg2,
            wg1,
        ]

        self.GPs_Full.from_numpy(xyzw.astype(np.float64))
