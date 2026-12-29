"""Tangent action ``K v`` evaluated at the quadrature points: ``QuadratureTangentMixin``.

No element matrix is stored. Every application gathers the nodal vector of an element, forms
at each point the stress change ``dP`` along ``dH = grad v`` and scatters its nodal forces::

    J = X^T D,   dH = (v^T D) J^-1,   F = I + (U^T D) J^-1,   f_a = w V0 (dP J^-T) D_a
    small strain:       dP = C : sym(dH)
    total Lagrangian:   dP = F (C : sym(F^T dH)) + dH S
    consistent:         dP = (dP/dF) : dH

with ``D = dN/dxi`` the reference table; the action does not form ``dN/dX``. ``C`` maps a
tensorial strain to a stress (shear columns x2, the ``get_Lmat`` form on this route), and
``dH S`` is present with ``_geometric_stiffness``. The result is the product with the element
matrices of the stored tangent, equal to round-off and not bit for bit.

An integrator takes part with two methods. ``_qt_point_form`` names what a point keeps, a key
of ``POINT_VALUES`` or "" for nothing. ``_qt_store_points`` evaluates the law once per update
of the tangent and hands every point's stress and stiffness to ``_qt_keep_point``, or writes its
``dP/dF`` to ``_qt_points``. No application evaluates a law.

What is kept between updates of the tangent:

- constant stiffness (small strain, St.-Venant-Kirchhoff): nothing per point; under total
  Lagrangian the nodal displacement of the last update, because the displacement may move
  while the tangent is held (line search, ``tangent_update_freq``);
- a stiffness field under small strain: nothing, it is read from the law;
- "symmetric", for any other total-Lagrangian elastic law, an eigenstrain, and the plastic
  tangents that are symmetric: ``S`` and the upper triangle of ``M C`` per point (27 values).
  ``M = diag(1, 1, 1, 2, 2, 2)`` makes ``M C`` symmetric for a law with a stored energy. A
  stiffness field is given as numbers and may miss that symmetry; it is refused if it does by
  more than round-off (``refuse_asymmetric_stiffness``);
- "unsymmetric": ``S`` and the whole of ``C`` (42 values), also for the logarithmic-strain laws;
- "pk1": the derivative ``dP/dF`` (81 values), which holds the stress terms too. No
  displacement is kept with it;
- hourglass control under total Lagrangian: the rotation of the mean deformation gradient per
  element, whose polar iteration would otherwise run in every application.
"""

import numpy as np
import taichi as ti

#: Values per point of a kept response: S (6), then the upper triangle of M C (21) or C by rows
#: (36); or dP/dF, flat ``[27 i + 9 j + 3 k + l] = dP_ij/dF_kl``.
POINT_VALUES = {"symmetric": 27, "unsymmetric": 42, "pk1": 81}


def refuse_asymmetric_stiffness(C, dtype):
    """Raise ``ValueError`` if a Pattern-1 stiffness field is not symmetric to round-off.

    ``C`` has the shape ``(elements, points, 6, 6)``. Entries ``ij`` and ``ji`` of a point may
    differ by ``1e-12 sqrt(C_ii C_jj)``, or by eight units of round-off where ``dtype`` is
    coarser. ``sqrt(C_ii C_jj)`` bounds ``|C_ij|`` in a positive definite matrix, so a large
    entry elsewhere does not hide the difference.
    """
    size = np.sqrt(np.abs(np.diagonal(C, axis1=-2, axis2=-1)))
    rtol = max(1.0e-12, 8.0 * float(np.finfo(np.float32 if dtype == ti.f32 else np.float64).eps))
    difference = np.abs(C - np.swapaxes(C, -1, -2))
    refused = difference > rtol * size[..., :, None] * size[..., None, :]
    if refused.any():
        element, gp, i, j = (int(k) for k in np.argwhere(refused)[0])
        raise ValueError(
            "physics.mechanics.element_tangent='quadrature' keeps one triangle of the stiffness "
            f"of a point, but C_voigt[{i}, {j}] and C_voigt[{j}, {i}] differ by "
            f"{difference[element, gp, i, j]:.3e} at (element, gp) = ({element}, {gp}). Make "
            "the stiffness symmetric, or use element_tangent='stored'."
        )


#: Position of ``(M C)[r, c]`` among the point values, for either triangle.
_MC = tuple(
    tuple(6 + 6 * min(r, c) - min(r, c) * (min(r, c) - 1) // 2 + abs(r - c) for c in range(6))
    for r in range(6)
)


class QuadratureTangentMixin:
    """The action, diagonal and nodal blocks of a tangent without ``Sim.Ktangent``."""

    # Python values read by ti.static; enable_quadrature_tangent sets them before the first JIT.
    _quadrature_tangent = False
    # Key of POINT_VALUES, or "" when the constant or small-strain field stiffness is read.
    _qt_form = ""
    # The action reads the deformation gradient of the last update.
    _qt_needs_F = False
    # Rows of the matrix form of a point's moduli: C is 6x6, dP/dF 9x9.
    _qt_rows = 6
    # Elements of the launch: the group's own, or all.
    _qt_count = 0
    _qt_points = None
    _qt_displacement = None
    # Whether this integrator allocated _qt_displacement, and so copies into it.
    _qt_owns_displacement = False
    _qt_rotation = None
    # Fill count of the stiffness field whose symmetry was checked last.
    _qt_checked_fill = None

    def enable_quadrature_tangent(self, displacement=None):
        """Apply the tangent at the quadrature points and store no element matrix.

        Call after every route flag, the hourglass and eigenstrain bindings and the material
        group, and before the first kernel JIT. ``displacement`` is the nodal field that keeps
        the displacement of the last update under total Lagrangian. Allocated here when not
        given. The groups of one operator share the field of the first group, which updates
        first and is the only one that copies into it. Raises ``NotImplementedError`` for a
        route without this tangent, and where a point's values would take more memory than
        the element matrix.
        """
        form = self._qt_point_form()
        if self._hg_factored_tangent:
            raise NotImplementedError(
                "the quadrature-point tangent already applies the hourglass stabilisation from "
                "its factors; leave the factored hourglass tangent off"
            )
        if self.dim != 3 or getattr(self.Sim.element, "IS_ENG", None) != 0.5:
            raise NotImplementedError(
                "the quadrature-point tangent needs a 3-D element with tensorial shear strains"
            )
        ngp, nverts = self.Sim.element.nGP, self.nverts
        kept, matrix = POINT_VALUES.get(form, 0) * ngp, (3 * nverts) ** 2
        if kept > matrix:
            raise NotImplementedError(
                f"the quadrature-point tangent would keep {kept} values per element ({ngp} points, "
                f"form '{form}'), more than the {matrix} of the stored element matrix; use "
                "element_tangent='stored', or on HEX8 another tl_tangent"
            )
        self._qt_form = form
        self._qt_rows = 9 if form == "pk1" else 6
        self._qt_count = int(self._group_elem.shape[0]) if self._grouped else self.NELM
        self._qt_needs_F = self._formulation == "total_lagrangian" and form != "pk1"
        if form:
            self._qt_points = ti.Vector.field(
                POINT_VALUES[form], self.float_ti, shape=(self._qt_count, ngp)
            )
        if self._qt_needs_F:
            if displacement is None:
                displacement = ti.Vector.field(3, self.float_ti, shape=(self.Sim.Nnodes,))
                self._qt_owns_displacement = True
            self._qt_displacement = displacement
            if self._hourglass_control:
                self._qt_rotation = ti.Matrix.field(3, 3, self.float_ti, shape=self._qt_count)
        self._quadrature_tangent = True

    def _qt_point_form(self) -> str:
        """What a point keeps; raises ``NotImplementedError`` on a route without this tangent."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement the quadrature-point tangent"
        )

    def _qt_store_points(self):
        """Evaluate the law at the current state and keep the response of every owned point."""
        if self._qt_form:
            self._qt_point_range(self._qt_count)

    def _qt_refuse_asymmetric_field(self):
        """Check a stiffness field once per fill, before one triangle of it is kept."""
        law = self.Sim.Constit
        field = getattr(getattr(law, "StressModel", None), "elastic", law)
        if field.n_fills != self._qt_checked_fill:
            refuse_asymmetric_stiffness(field.get_C_voigt(), self.float_ti)
            self._qt_checked_fill = field.n_fills

    def _qt_update(self):
        """Linearise at ``Sim.Displacement`` and add the diagonal to ``Sim.GlobalDiag``."""
        if getattr(self, "_gp_indexed_eval_pk2", False):
            self._qt_refuse_asymmetric_field()
        if self._qt_owns_displacement:
            self._qt_displacement.copy_from(self.Sim.Displacement)
        if self._qt_rotation is not None:
            self._qt_rotation_range(self._qt_count)
        self._qt_store_points()
        self._qt_diagonal_range(self._qt_count, self.Sim.GlobalDiag, False)

    @ti.kernel
    def _qt_rotation_range(self, stop: ti.i32):
        """Keep the rotation of the mean deformation gradient of every owned element."""
        ti.loop_config(block_dim=256)
        for index in range(stop):
            element = self._element_from_range(index)
            U = self._qt_gather(self._qt_displacement, element)
            R, _Ubar, _Z, _qhat, _detF = self._hg_tl_frame(element, U)
            self._qt_rotation[index] = R

    @ti.func
    def _qt_hourglass_state(self, index, element, U, F):
        """``_hg_tl_state`` with the kept rotation in place of the polar iteration."""
        R = self._qt_rotation[index]
        Ubar, Z, qhat = self._hg_tl_frame_at(element, U, F, R)
        g = self._hg_apply_A(element, qhat)
        n = self._hg_rotation_reaction(Z, qhat, g)
        return R, Ubar, Z, qhat, g, n

    @ti.kernel
    def _qt_point_range(self, stop: ti.i32):
        """Keep the response of every owned point; an inadmissible point keeps zeros.

        ``_tl_pk2_at`` raises the kinematic status for such a point, and the assembled tangent
        leaves it out in the same way.
        """
        ti.loop_config(block_dim=256)
        for index, GPi in ti.ndrange(stop, self.Sim.element.nGP):
            element = self._element_from_range(index)
            S, C6, valid = self._tl_pk2_at(element, GPi)
            if valid:
                self._qt_keep_point(index, GPi, S, C6)
            else:
                self._qt_points[index, GPi] = ti.Vector.zero(
                    self.float_ti, POINT_VALUES[self._qt_form]
                )

    @ti.func
    def _qt_keep_point(self, index, GPi, S: ti.template(), C: ti.template()):
        """Keep the PK2 stress and the stiffness of point ``GPi`` of the ``index``-th element."""
        values = ti.Vector.zero(self.float_ti, POINT_VALUES[self._qt_form])
        S_v = self.Sim.element.to_voigt(S)
        for k in ti.static(range(6)):
            values[k] = S_v[k]
        for r, c in ti.static(ti.ndrange(6, 6)):
            if ti.static(self._qt_form == "unsymmetric"):
                values[ti.static(6 + 6 * r + c)] = C[r, c]
            elif ti.static(c >= r):
                m_r = ti.static(1.0 if r < 3 else 2.0)
                m_c = ti.static(1.0 if c < 3 else 2.0)
                values[ti.static(_MC[r][c])] = self.float_ti(0.5) * (
                    self.float_ti(m_r) * C[r, c] + self.float_ti(m_c) * C[c, r]
                )
        self._qt_points[index, GPi] = values

    # ---------------------------------------------------------------- one point

    @ti.func
    def _qt_gather(self, field: ti.template(), element):
        """Nodal values (nverts, 3) of a 3-vector field on one element."""
        V = ti.Matrix.zero(self.float_ti, self.nverts, 3)
        for a in ti.static(range(self.nverts)):
            node = self.Sim.ICON[element, a]
            for c in ti.static(range(3)):
                V[a, c] = field[node][c]
        return V

    @ti.func
    def _qt_response(self, index, element, GPi, F):
        """PK2 stress and moduli of one point as of the last update.

        The stress is zero where the action does not read it (small strain, no geometric
        stiffness, or the "pk1" form, whose moduli are ``C[3 i + j, 3 k + l] = dP_ij/dF_kl``).
        """
        S = ti.Matrix.zero(self.float_ti, 3, 3)
        C = ti.Matrix.zero(self.float_ti, self._qt_rows, self._qt_rows)
        if ti.static(self._qt_form == "pk1"):
            A = self._qt_points[index, GPi]
            for m, n in ti.static(ti.ndrange(9, 9)):
                C[m, n] = A[ti.static(9 * m + n)]
        elif ti.static(self._qt_form != ""):
            values = self._qt_points[index, GPi]
            S_v = ti.Vector.zero(self.float_ti, 6)
            for k in ti.static(range(6)):
                S_v[k] = values[k]
            S = self.Sim.element.from_voigt(S_v)
            for r, c in ti.static(ti.ndrange(6, 6)):
                if ti.static(self._qt_form == "unsymmetric"):
                    C[r, c] = values[ti.static(6 + 6 * r + c)]
                else:
                    inv_m = ti.static(1.0 if r < 3 else 0.5)
                    C[r, c] = self.float_ti(inv_m) * values[ti.static(_MC[r][c])]
        elif ti.static(self._gp_indexed_small_strain):
            C = self.Sim.Constit.get_Lmat_gp(element, GPi)
        elif ti.static(self._use_pattern2_law):
            C = self._pattern2_law.C_pattern2
        else:
            C = self._constant_law.StressModel.elastic.get_Lmat(self._constant_law.is_eng)
            if ti.static(self._formulation == "total_lagrangian" and self._geometric_stiffness):
                S = self.Sim.element.from_voigt(C @ self.Sim.element.green_strain_from_F(F))
        return S, C

    @ti.func
    def _qt_stress_change(self, dH, F, S, C):
        """``dP`` along the displacement gradient ``dH`` (reference configuration)."""
        dP = ti.Matrix.zero(self.float_ti, 3, 3)
        if ti.static(self._qt_form == "pk1"):
            for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
                dP[i, j] += C[3 * i + j, 3 * k + l] * dH[k, l]
        elif ti.static(self._formulation == "total_lagrangian"):
            FtdH = F.transpose() @ dH
            dE = self.Sim.element.to_voigt(self.float_ti(0.5) * (FtdH + FtdH.transpose()))
            dP = F @ self.Sim.element.from_voigt(C @ dE)
            if ti.static(self._geometric_stiffness):
                dP += dH @ S
        else:
            eps = self.Sim.element.to_voigt(self.float_ti(0.5) * (dH + dH.transpose()))
            dP = self.Sim.element.from_voigt(C @ eps)
        return dP

    # ---------------------------------------------------------------- action

    @ti.kernel
    def _qt_matvec_range(self, stop: ti.i32, x: ti.template(), Ax: ti.template()):
        """``K x`` of the owned elements; the caller zeroes ``Ax`` for a grouped operator.

        A recorded point failure that voids the tangent makes the product zero, as in the
        stored route.
        """
        if ti.static(not self._grouped):
            Ax.fill(0.0)
        ti.loop_config(block_dim=256)
        for index in range(stop):
            if self._tl_assembly_rejected() != 0:
                continue
            element = self._element_from_range(index)
            v = self._qt_gather(x, element)
            U = ti.Matrix.zero(self.float_ti, self.nverts, 3)
            if ti.static(self._qt_needs_F):
                U = self._qt_gather(self._qt_displacement, element)
            f = ti.Matrix.zero(self.float_ti, self.nverts, 3)
            if ti.static(self._hourglass_control):
                # Mean-gradient point over V0, then the stabilisation from its factors.
                gbar = self._hg_gbar[element]
                F = self._hg_mean_F(element, U)
                S, C = self._qt_response(index, element, 0, F)
                dP = self._qt_stress_change(v.transpose() @ gbar, F, S, C)
                f += self._hg_vol[element] * (gbar @ dP.transpose())
                f_h = ti.Vector.zero(self.float_ti, 24)
                if ti.static(self._formulation == "total_lagrangian"):
                    R, Ubar, Z, qhat, g, n = self._qt_hourglass_state(index, element, U, F)
                    b = self._hg_H[element] @ g - self._hg_rows_cross(n, gbar, 8)
                    f_h = self._hg_tl_jvp(element, R, Ubar, Z.inverse(), qhat, g, n, b, v)
                else:
                    f_h = self._hg_stabilisation_force(element, v)
                for a, c in ti.static(ti.ndrange(8, 3)):
                    f[a, c] += f_h[3 * a + c]
            else:
                X = self.Sim.get_el_pos(element)
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    D = self.Sim.element.dN_at_GP(GPi)
                    Jinv = (X.transpose() @ D).inverse()
                    dV = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                    F = ti.Matrix.identity(self.float_ti, 3)
                    if ti.static(self._qt_needs_F):
                        F += (U.transpose() @ D) @ Jinv
                    S, C = self._qt_response(index, element, GPi, F)
                    dP = self._qt_stress_change((v.transpose() @ D) @ Jinv, F, S, C)
                    f += dV * (D @ (Jinv @ dP.transpose()))
            for a in ti.static(range(self.nverts)):
                node = self.Sim.ICON[element, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(Ax[node][c], f[a, c])

    # ---------------------------------------------------------------- diagonal

    @ti.func
    def _qt_add_node_block(self, K: ti.template(), a, grad, dV, F, S, C):
        """Add the 3x3 block of node ``a`` of one point: the action on its three unit vectors."""
        for j in ti.static(range(3)):
            dH = ti.Matrix.zero(self.float_ti, 3, 3)
            for k in ti.static(range(3)):
                dH[j, k] = grad[k]
            column = dV * (self._qt_stress_change(dH, F, S, C) @ grad)
            for i in ti.static(range(3)):
                K[3 * a + i, j] += column[i]

    @ti.kernel
    def _qt_diagonal_range(self, stop: ti.i32, out: ti.template(), blocks: ti.template()):
        """Add the nodal 3x3 diagonal blocks of ``K`` (``blocks``) or only its diagonal to ``out``.

        ``out`` is a nodal 3x3 or 3-vector field, zeroed by the caller.
        """
        ti.loop_config(block_dim=256)
        for index in range(stop):
            if self._tl_assembly_rejected() != 0:
                continue
            element = self._element_from_range(index)
            U = ti.Matrix.zero(self.float_ti, self.nverts, 3)
            if ti.static(self._qt_needs_F):
                U = self._qt_gather(self._qt_displacement, element)
            # Row 3a + i, column j: entry (i, j) of the block of node a.
            K = ti.Matrix.zero(self.float_ti, 3 * self.nverts, 3)
            if ti.static(self._hourglass_control):
                gbar = self._hg_gbar[element]
                F = self._hg_mean_F(element, U)
                S, C = self._qt_response(index, element, 0, F)
                for a in range(8):
                    grad = ti.Vector([gbar[a, 0], gbar[a, 1], gbar[a, 2]])
                    self._qt_add_node_block(K, a, grad, self._hg_vol[element], F, S, C)
                if ti.static(self._formulation == "total_lagrangian"):
                    R, Ubar, Z, qhat, g, n = self._qt_hourglass_state(index, element, U, F)
                    Zi = Z.inverse()
                    b = self._hg_H[element] @ g - self._hg_rows_cross(n, gbar, 8)
                    for col in range(24):
                        dU = ti.Matrix.zero(self.float_ti, 8, 3)
                        dU[col // 3, col % 3] = self.float_ti(1.0)
                        df = self._hg_tl_jvp(element, R, Ubar, Zi, qhat, g, n, b, dU)
                        for i in ti.static(range(3)):
                            K[3 * (col // 3) + i, col % 3] += df[3 * (col // 3) + i]
                else:
                    H = self._hg_H[element]
                    for a in range(8):
                        for i, j in ti.static(ti.ndrange(3, 3)):
                            K[3 * a + i, j] += self._hg_stiffness_entry(
                                element, H, 3 * a + i, 3 * a + j
                            )
            else:
                X = self.Sim.get_el_pos(element)
                for GPi in ti.ndrange(self.Sim.element.nGP):
                    D = self.Sim.element.dN_at_GP(GPi)
                    Jinv = (X.transpose() @ D).inverse()
                    dV = self.Sim.Vol0[element, GPi] * self.Sim.element.GPs[GPi][3]
                    F = ti.Matrix.identity(self.float_ti, 3)
                    if ti.static(self._qt_needs_F):
                        F += (U.transpose() @ D) @ Jinv
                    S, C = self._qt_response(index, element, GPi, F)
                    for a in range(self.nverts):
                        D_a = ti.Vector([D[a, 0], D[a, 1], D[a, 2]])
                        self._qt_add_node_block(K, a, Jinv.transpose() @ D_a, dV, F, S, C)
            for a in range(self.nverts):
                node = self.Sim.ICON[element, a]
                for i, j in ti.static(ti.ndrange(3, 3)):
                    if ti.static(blocks):
                        ti.atomic_add(out[node][i, j], K[3 * a + i, j])
                    elif ti.static(i == j):
                        ti.atomic_add(out[node][i], K[3 * a + i, i])
