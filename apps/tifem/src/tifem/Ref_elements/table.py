"""Reference element built from a checked ``element/1`` table: ``TableReferenceElement``.

It offers what the class reference elements offer (``nGP``, ``nverts``, ``verts``, ``GPs``,
the point tables ``N_qp`` and ``dN_qp``, ``ShapeFunction`` and ``get_dN`` at any point,
``SF_at_GP`` and ``dN_at_GP``), and the table's mass rule beside its stiffness rule
(``nGP_Full``, ``GPs_Full``, ``SF_at_mass_GP``, ``dN_at_mass_GP``).

At the points of a rule ``N`` and ``dN`` are the table's values rebuilt from the basis; at
any other point the shape functions are evaluated from the same monomial basis:
``N_a(x) = sum_b P_b(x) V^-1[b][a]``. The table's point order is kept, since
state is stored in that order. f64 only.
"""

import numpy as np
import taichi as ti


@ti.func
def _power(v, e: ti.template()):
    """``v ** e`` for a compile-time integer ``e >= 0``, as a product."""
    r = ti.f64(1.0)
    for _ in ti.static(range(e)):
        r *= v
    return r


@ti.data_oriented
class TableReferenceElement:
    """Reference element of an ``ElementTable`` (``ticonstit.user_law.element_table``)."""

    def __init__(self, table, ti_type=ti.f64):
        if ti_type != ti.f64:
            raise ValueError(
                f"element {table.name!r} from a table runs in f64 only (got {ti_type!r})"
            )
        self.table = table
        self.float_ti = ti.f64
        self.d = 3
        self.nverts = int(table.n_nodes)
        self.nGP = int(table.stiffness.size)
        self.nGP_Full = int(table.mass.size)
        self.faces = table.faces
        self.edges = table.edges
        self.nFaces = len(table.faces)
        self.nEdges = len(table.edges)
        self._exponents = tuple(tuple(int(e) for e in b) for b in table.basis)

        n, d = self.nverts, self.d
        self.Nodal_contrib = ti.types.vector(n, ti.f64)
        self.dN = ti.types.matrix(n, d, ti.f64)
        self.verts = ti.Vector.field(n=d, dtype=ti.f64, shape=(n,))
        self.GPs = ti.Vector.field(n=d + 1, dtype=ti.f64, shape=(self.nGP,))
        self.GPs_Full = ti.Vector.field(n=d + 1, dtype=ti.f64, shape=(self.nGP_Full,))
        self.N_qp = ti.field(dtype=ti.f64, shape=(self.nGP, n))
        self.dN_qp = ti.field(dtype=ti.f64, shape=(self.nGP, n, d))
        self.N_qp_mass = ti.field(dtype=ti.f64, shape=(self.nGP_Full, n))
        self.dN_qp_mass = ti.field(dtype=ti.f64, shape=(self.nGP_Full, n, d))
        self.coefficients = ti.field(dtype=ti.f64, shape=(len(self._exponents), n))

        self.verts.from_numpy(np.ascontiguousarray(table.node_coords, dtype=np.float64))
        for field, rule in ((self.GPs, table.stiffness), (self.GPs_Full, table.mass)):
            field.from_numpy(np.column_stack([rule.points, rule.weights]).astype(np.float64))
        self.N_qp.from_numpy(np.ascontiguousarray(table.stiffness.N, dtype=np.float64))
        self.dN_qp.from_numpy(np.ascontiguousarray(table.stiffness.dN, dtype=np.float64))
        self.N_qp_mass.from_numpy(np.ascontiguousarray(table.mass.N, dtype=np.float64))
        self.dN_qp_mass.from_numpy(np.ascontiguousarray(table.mass.dN, dtype=np.float64))
        self.coefficients.from_numpy(np.ascontiguousarray(table.coefficients, dtype=np.float64))

    @ti.func
    def ShapeFunction(self, x, y, z):
        """``N_a`` at the reference point ``(x, y, z)``, from the basis."""
        N = self.Nodal_contrib(ti.f64(0.0))
        for b in ti.static(range(len(self._exponents))):
            i, j, k = ti.static(self._exponents[b])
            p = _power(x, i) * _power(y, j) * _power(z, k)
            for a in ti.static(range(self.nverts)):
                N[a] += p * self.coefficients[b, a]
        return N

    @ti.func
    def get_dN(self, x, y, z):
        """``dN_a / dxi_k`` at the reference point ``(x, y, z)``, from the basis."""
        dN = self.dN(ti.f64(0.0))
        for b in ti.static(range(len(self._exponents))):
            i, j, k = ti.static(self._exponents[b])
            grad = ti.Vector([ti.f64(0.0), ti.f64(0.0), ti.f64(0.0)])
            if ti.static(i > 0):
                grad[0] = ti.cast(i, ti.f64) * _power(x, i - 1) * _power(y, j) * _power(z, k)
            if ti.static(j > 0):
                grad[1] = ti.cast(j, ti.f64) * _power(x, i) * _power(y, j - 1) * _power(z, k)
            if ti.static(k > 0):
                grad[2] = ti.cast(k, ti.f64) * _power(x, i) * _power(y, j) * _power(z, k - 1)
            for a in ti.static(range(self.nverts)):
                for c in ti.static(range(3)):
                    dN[a, c] += grad[c] * self.coefficients[b, a]
        return dN

    @ti.func
    def SF_at_GP(self, GPi):
        """``N`` at point ``GPi`` of the stiffness rule."""
        N = self.Nodal_contrib(ti.f64(0.0))
        for i in ti.static(range(self.nverts)):
            N[i] = self.N_qp[GPi, i]
        return N

    @ti.func
    def dN_at_GP(self, GPi):
        """``dN`` at point ``GPi`` of the stiffness rule."""
        dN = self.dN(ti.f64(0.0))
        for i in ti.static(range(self.nverts)):
            for j in ti.static(range(self.d)):
                dN[i, j] = self.dN_qp[GPi, i, j]
        return dN

    @ti.func
    def SF_at_mass_GP(self, GPi):
        """``N`` at point ``GPi`` of the mass rule."""
        N = self.Nodal_contrib(ti.f64(0.0))
        for i in ti.static(range(self.nverts)):
            N[i] = self.N_qp_mass[GPi, i]
        return N

    @ti.func
    def dN_at_mass_GP(self, GPi):
        """``dN`` at point ``GPi`` of the mass rule."""
        dN = self.dN(ti.f64(0.0))
        for i in ti.static(range(self.nverts)):
            for j in ti.static(range(self.d)):
                dN[i, j] = self.dN_qp_mass[GPi, i, j]
        return dN
