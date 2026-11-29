import numpy as np
import taichi as ti


@ti.data_oriented
class Tet4:
    """Linear 4-node tetrahedron on the unit reference simplex, one-point Gauss rule.

    gmsh node order: 0 = origin, 1 on u, 2 on v, 3 on w. Face k holds the nodes
    opposite node k: {1,2,3}, {0,2,3}, {0,1,3}, {0,1,2}. ``GPs`` rows are (x, y, z, w).
    """

    def __init__(self, ti_type=ti.f64):
        self.float_ti = ti_type
        self.d = 3
        self.nGP = 1
        self.nverts = 4
        self.F_nverts = 3
        self.nFaces = 4
        self.nEdges = 6
        self.Faceid = ti.Vector.field(n=self.F_nverts, dtype=ti.i32, shape=(self.nFaces))
        self.verts = ti.Vector.field(n=self.d, dtype=self.float_ti, shape=(self.nverts,))
        self.GPs = ti.Vector.field(n=4, dtype=self.float_ti, shape=(self.nGP,))
        self.Nodal_contrib = ti.types.vector(self.nverts, self.float_ti)
        self.dN = ti.types.matrix(self.nverts, self.d, self.float_ti)

        self.N_qp = ti.field(dtype=self.float_ti, shape=(self.nGP, self.nverts))
        self.dN_qp = ti.field(dtype=self.float_ti, shape=(self.nGP, self.nverts, self.d))

        self.fill_verts()
        self.fill_GPs()
        self._precompute_SF_at_GPs()

    def fill_verts(self):
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)

        self.Faceid[0] = ti.Vector([1, 2, 3])
        self.Faceid[1] = ti.Vector([0, 2, 3])
        self.Faceid[2] = ti.Vector([0, 1, 3])
        self.Faceid[3] = ti.Vector([0, 1, 2])
        self.verts.from_numpy(verts)

    def fill_GPs(self):
        xyzw = np.empty([1, 4])
        c = 1.0 / 4.0
        w = 1.0 / 6.0
        xyzw[:] = [c, c, c, w]
        self.GPs.from_numpy(xyzw.astype(np.float64))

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

    @ti.func
    def ShapeFunction(self, x, y, z):
        return self.Nodal_contrib([1.0 - x - y - z, x, y, z])

    @ti.func
    def get_dN(self, x, y, z):
        return self.dN([-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
