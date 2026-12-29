"""Coupled assembly of displacement and damage: ``MonolithicPFAssembler`` (experimental).

Small strain, one elastic law with one phase-field model, f64. With the drive ``H = psi+(eps)``
of the present strain:

* ``R_u = int B^T sigma(eps, d) dV``;
* ``R_d = int (a0(d) + s0(d, H)) N + k0 grad N . grad d dV``.

One kernel writes the element matrices of all four blocks, one the residuals and one applies a
block. Element dofs are node-major with the damage last: ``4 i + c``, ``c = 0, 1, 2`` for the
displacement and ``c = 3`` for the damage.

HEX20 takes the reaction ``a0 + s0`` at the nodes, as ``PFIntegratorBase.PF_R`` does: with
``W_gi = N_i^2 / sum_j N_j^2``, ``m_i = int W_i dV`` and ``Hbar_i = int W_i H dV`` it is
``m_i a0(d_i) + s0(d_i, Hbar_i)``. The stress still reads the damage interpolated to the Gauss
point, so the matrix of HEX20 is not symmetric for any split.
"""

import taichi as ti

from ticonstit.PFF.elastic_damage_point import ElasticDamagePoint

#: Dofs per node: three displacements and the damage.
NODE_DOFS = 4


@ti.data_oriented
class MonolithicPFAssembler:
    """Residual, element matrices and block products of the coupled system.

    Args:
        sim: the simulation fields: ``element``, ``ICON``, ``position``, ``Vol0``.
        law: the constitutive law of every element (see
            :class:`ticonstit.PFF.elastic_damage_point.ElasticDamagePoint`).

    Attributes:
        tangent: element matrices ``(NELM, 4 nverts, 4 nverts)`` in the element order of
            ``sim.ICON``.
    """

    def __init__(self, sim, law):
        self.sim = sim
        self.element = sim.element
        self.point = ElasticDamagePoint(law)
        self.nverts = int(sim.element.nverts)
        self.nelm = int(sim.NELM)
        self.nodal_reaction = self.nverts == 20
        ndof = NODE_DOFS * self.nverts
        self.tangent = ti.field(ti.f64)
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, (self.nelm, ndof, ndof)).place(self.tangent)
        builder.finalize()

    # ------------------------------------------------------------------ point helpers
    @ti.func
    def _gather_u(self, e, u: ti.template()):
        return ti.Matrix.rows([u[self.sim.ICON[e, i]] for i in range(self.nverts)])

    @ti.func
    def _gather_d(self, e, d: ti.template()):
        return ti.Vector([d[self.sim.ICON[e, i]] for i in range(self.nverts)])

    @ti.func
    def _volume(self, e, g):
        return self.sim.Vol0[e, g] * self.element.GPs[g][3]

    @ti.func
    def _strain(self, U, dN):
        """Small strain (xx, yy, zz, xy, xz, yz) with tensorial shears."""
        G = U.transpose() @ dN
        half = ti.f64(0.5)
        return ti.Vector(
            [
                G[0, 0],
                G[1, 1],
                G[2, 2],
                half * (G[0, 1] + G[1, 0]),
                half * (G[0, 2] + G[2, 0]),
                half * (G[1, 2] + G[2, 1]),
            ]
        )

    @ti.func
    def _force_operator(self, dN, i):
        """3 x 6 map from a Voigt stress to the force ``sigma . grad N_i`` on node ``i``."""
        x, y, z, o = dN[i, 0], dN[i, 1], dN[i, 2], ti.f64(0.0)
        return ti.Matrix([[x, o, o, y, z, o], [o, y, o, x, o, z], [o, o, z, o, x, y]])

    @ti.func
    def _strain_operator(self, dN, j):
        """6 x 3 map from the displacement of node ``j`` to the strain of :meth:`_strain`."""
        x, y, z, o = dN[j, 0], dN[j, 1], dN[j, 2], ti.f64(0.0)
        hx, hy, hz = ti.f64(0.5) * x, ti.f64(0.5) * y, ti.f64(0.5) * z
        return ti.Matrix([[x, o, o], [o, y, o], [o, o, z], [hy, hx, o], [hz, o, hx], [o, hz, hy]])

    @ti.func
    def _reaction_weights(self, SF):
        """Share of each node in the reaction of one Gauss point: ``N_i``, or ``W_gi`` for HEX20."""
        W = SF
        if ti.static(self.nodal_reaction):
            total = SF.dot(SF)
            for i in ti.static(range(self.nverts)):
                W[i] = SF[i] * SF[i] / total
        return W

    # ------------------------------------------------------------------------ residual
    def residual(self, R_u, R_d, u, d) -> None:
        """Overwrite ``R_u`` and ``R_d`` with the residuals at ``u`` and ``d``."""
        R_u.fill(0.0)
        R_d.fill(0.0)
        self._residual(R_u, R_d, u, d)

    @ti.kernel
    def _residual(self, R_u: ti.template(), R_d: ti.template(), u: ti.template(), d: ti.template()):
        """Add the residuals of every element."""
        ti.loop_config(block_dim=256)
        for e in range(self.nelm):
            xyz = self.sim.get_el_pos(e)
            U = self._gather_u(e, u)
            D = self._gather_d(e, d)
            r_d = ti.Vector.zero(ti.f64, self.nverts)
            r_u = ti.Matrix.zero(ti.f64, self.nverts, 3)
            m = ti.Vector.zero(ti.f64, self.nverts)
            H = ti.Vector.zero(ti.f64, self.nverts)
            for g in range(self.element.nGP):
                SF = self.element.SF_at_GP(g)
                _J, dN = self.element.Jacobian_mat(g, xyz)
                W = self._reaction_weights(SF)
                dV = self._volume(e, g)
                strain = self._strain(U, dN)
                d_g = SF.dot(D)
                sigma, _C, _ds = self.point.stress(strain, d_g)
                psi, _slope = self.point.drive(strain)
                a0, k0, s0 = self.point.pf.phase_coeffs(d_g, psi)
                flux = k0 * dV * (dN.transpose() @ D)
                for i in range(self.nverts):
                    force = dV * (self._force_operator(dN, i) @ sigma)
                    for c in ti.static(range(3)):
                        r_u[i, c] += force[c]
                        r_d[i] += dN[i, c] * flux[c]
                    if ti.static(self.nodal_reaction):
                        m[i] += dV * W[i]
                        H[i] += dV * W[i] * psi
                    else:
                        r_d[i] += dV * W[i] * (a0 + s0)
            for i in range(self.nverts):
                if ti.static(self.nodal_reaction):
                    a0, _k0, s0 = self.point.pf.phase_coeffs(D[i], H[i])
                    r_d[i] += m[i] * a0 + s0
                node = self.sim.ICON[e, i]
                R_u[node] += ti.Vector([r_u[i, 0], r_u[i, 1], r_u[i, 2]])
                R_d[node] += r_d[i]

    # ------------------------------------------------------------------------- tangent
    def assemble_tangent(self, u, d) -> None:
        """Write the element matrices at ``u`` and ``d`` into :attr:`tangent`."""
        self._assemble_tangent(u, d)

    @ti.kernel
    def _assemble_tangent(self, u: ti.template(), d: ti.template()):
        """Exact derivatives of ``_residual``, block by block:

        * ``K_uu = int B^T (d sigma/d eps) B dV``;
        * ``K_ud = int B^T (d sigma/d d) N dV``;
        * ``K_du = int W g'(d) (d psi+/d eps) B dV``, ``d`` at the node for HEX20;
        * ``K_dd = int K N N + k0 grad N . grad N dV``, the reaction part diagonal for HEX20.
        """
        ti.loop_config(block_dim=256)
        for e in range(self.nelm):
            xyz = self.sim.get_el_pos(e)
            U = self._gather_u(e, u)
            D = self._gather_d(e, d)
            m = ti.Vector.zero(ti.f64, self.nverts)
            H = ti.Vector.zero(ti.f64, self.nverts)
            for p in range(NODE_DOFS * self.nverts):
                for q in range(NODE_DOFS * self.nverts):
                    self.tangent[e, p, q] = ti.f64(0.0)
            for g in range(self.element.nGP):
                SF = self.element.SF_at_GP(g)
                _J, dN = self.element.Jacobian_mat(g, xyz)
                W = self._reaction_weights(SF)
                dV = self._volume(e, g)
                strain = self._strain(U, dN)
                d_g = SF.dot(D)
                _sigma, C, dsigma_dd = self.point.stress(strain, d_g)
                psi, slope = self.point.drive(strain)
                K_reaction, _a0, k0, _s0 = self.point.pf.phase_tangent_coeffs_raw(d_g, psi)
                g_slope = self.point.pf.degradation_slope(d_g)
                for j in range(self.nverts):
                    dsigma = C @ self._strain_operator(dN, j)
                    dpsi = self._force_operator(dN, j) @ slope
                    for i in range(self.nverts):
                        F = self._force_operator(dN, i)
                        K_uu = dV * (F @ dsigma)
                        K_ud = dV * SF[j] * (F @ dsigma_dd)
                        row = dV * W[i] * g_slope
                        if ti.static(self.nodal_reaction):
                            row = dV * W[i] * self.point.pf.degradation_slope(D[i])
                        K_dd = ti.f64(0.0)
                        for c in ti.static(range(3)):
                            K_dd += k0 * dV * dN[i, c] * dN[j, c]
                        if ti.static(not self.nodal_reaction):
                            K_dd += dV * K_reaction * SF[i] * SF[j]
                        for a in ti.static(range(3)):
                            for b in ti.static(range(3)):
                                self._add(e, 4 * i + a, 4 * j + b, K_uu[a, b])
                            self._add(e, 4 * i + a, 4 * j + 3, K_ud[a])
                            self._add(e, 4 * i + 3, 4 * j + a, row * dpsi[a])
                        self._add(e, 4 * i + 3, 4 * j + 3, K_dd)
                if ti.static(self.nodal_reaction):
                    for i in range(self.nverts):
                        m[i] += dV * W[i]
                        H[i] += dV * W[i] * psi
            if ti.static(self.nodal_reaction):
                for i in range(self.nverts):
                    # K_a is per volume and H an integral, so their sizes depend on the units:
                    # each part is evaluated alone, never as a difference of the two.
                    K_a, _a, _k, _s = self.point.pf.phase_tangent_coeffs_raw(D[i], ti.f64(0.0))
                    K_h = H[i] * self.point.pf.degradation_curvature(D[i])
                    self._add(e, 4 * i + 3, 4 * i + 3, m[i] * K_a + K_h)

    @ti.func
    def _add(self, e, p, q, value):
        # Only the loop over ``e`` is parallel, so an entry has one writer.
        self.tangent[e, p, q] = self.tangent[e, p, q] + value

    # ------------------------------------------------------------------------ products
    def blocks(self) -> dict:
        """``{(row, column): apply(y, v)}`` of the last :meth:`assemble_tangent`."""
        # First local dof of the field and its number of components.
        place = {"u": (0, 3), "d": (3, 1)}

        def product(row, column):
            def apply(y, v):
                y.fill(0.0)
                self._apply(y, v, *place[row], *place[column])

            return apply

        return {(row, column): product(row, column) for row in place for column in place}

    @ti.kernel
    def _apply(
        self, y: ti.template(), v: ti.template(), row: ti.template(), n_row: ti.template(),
        column: ti.template(), n_column: ti.template(),
    ):  # fmt: skip
        """Add ``K v`` of one block to ``y``."""
        for e, i in ti.ndrange(self.nelm, self.nverts):
            for a in ti.static(range(n_row)):
                total = ti.f64(0.0)
                for j in range(self.nverts):
                    node = self.sim.ICON[e, j]
                    for b in ti.static(range(n_column)):
                        entry = self.tangent[e, 4 * i + row + a, 4 * j + column + b]
                        if ti.static(n_column == 1):
                            total += entry * v[node]
                        else:
                            total += entry * v[node][b]
                if ti.static(n_row == 1):
                    y[self.sim.ICON[e, i]] += total
                else:
                    y[self.sim.ICON[e, i]][a] += total

    def fracture_load(self, y) -> None:
        """Overwrite ``y`` with ``Gc / (c_alpha ell) int W dV``, the size of a fracture residual."""
        params = self.point.pf.Params
        y.fill(0.0)
        self._nodal_volume(y, float(params.Gc) / (float(params.c_alpha) * float(params.ell)))

    @ti.kernel
    def _nodal_volume(self, y: ti.template(), factor: ti.f64):
        """Add ``factor int W dV``."""
        for e in range(self.nelm):
            for g in range(self.element.nGP):
                W = self._reaction_weights(self.element.SF_at_GP(g))
                dV = self._volume(e, g)
                for i in range(self.nverts):
                    y[self.sim.ICON[e, i]] += factor * dV * W[i]
