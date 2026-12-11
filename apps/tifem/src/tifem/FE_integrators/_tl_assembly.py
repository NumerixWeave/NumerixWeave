"""Per-Gauss-point Total-Lagrangian residual and tangent helpers: ``TLAssemblerMixin``.

f_int = (B + BNL)^T M S_v vol0, K_mat = (B + BNL)^T M C (B + BNL) vol0 and
K_geo = G^T diag(S, S, S) G vol0, with M = diag(1,1,1,2,2,2) the Voigt metric. Callers
pass the raw Voigt stress and tangent: M is applied inside, so pre-multiplying weights
the shear 4x. ``self._geometric_stiffness`` (bool, set before JIT) gates K_geo statically.
``_tl_accumulate_pk1`` assembles the unsymmetric grad(N)^T (dP/dF) grad(N) vol0 instead.
"""

import taichi as ti


class TLAssemblerMixin:
    """Material-agnostic TL assembly helpers; callers supply S, C, B, BNL, G and vol0 per Gauss point.

    Shapes resolve at compile time, so any element type works. Use ``_tl_total_tangent`` (or
    ``_tl_accumulate_tangent``) so the geometric term cannot lose its ``ti.static`` gate.
    """

    # Compile-time switch so tests can compare against the original store calls.
    _native_tangent_store = True
    # Compile-time user opt-in: with the selected-path store, take the engine Mandel transform
    # on every backend that provides it, not only on the qualified ones. Set per integrator
    # before the first JIT (``optimization.native_gtn_tangent_store`` on the classical GTN).
    _native_tangent_store_opt_in = False

    @ti.func
    def _rotate_store_tangent(self, C, R):
        if ti.static(self._native_tangent_store):
            return self._kinematics.rotate_tangent_selected_path(
                C, R, self._native_tangent_store_opt_in
            )
        return self._kinematics.update_Cep_from_MID(C, R)

    @ti.func
    def _push_store_tangent(self, C, F):
        if ti.static(self._native_tangent_store):
            return self._kinematics.push_spatial_c_to_material_C_selected_path(
                C, F, self._native_tangent_store_opt_in
            )
        return self._kinematics.push_spatial_c_to_material_C(C, F)

    @ti.func
    def _voigt_metric_like(self, scalar):
        """6x6 Voigt metric diag(1,1,1,2,2,2) in the dtype of ``scalar`` (keeps f32 routes f32)."""
        zero = scalar * 0
        M = ti.Matrix.zero(zero.element_type(), 6, 6)
        for i in ti.static(range(3)):
            M[i, i] = 1
            M[i + 3, i + 3] = 2
        return M

    @ti.func
    def _tl_internal_force(self, S_voigt, B, BNL, vol0):
        """Internal-force contribution (B + BNL)^T M S_voigt vol0, (3*nverts,).

        ``S_voigt`` is the raw PK2 Voigt stress (xx, yy, zz, xy, xz, yz); B, BNL are (6, 3*nverts).
        """
        M = self._voigt_metric_like(S_voigt[0])
        return (B + BNL).transpose() @ (M @ S_voigt) * vol0

    @ti.func
    def _tl_material_tangent(self, C_mat, B, BNL, vol0):
        """Material tangent (B + BNL)^T M C_mat (B + BNL) vol0, (3*nverts, 3*nverts).

        Symmetric only if M C_mat is (true for isotropic and normal/shear-block tangents).
        """
        BB = B + BNL
        M = self._voigt_metric_like(C_mat[0, 0])
        return BB.transpose() @ (M @ C_mat) @ BB * vol0

    @ti.func
    def _tl_geometric_tangent(self, S_pk2, G, vol0):
        """Geometric tangent G^T S_hat G vol0 with S_hat = diag(S_pk2, S_pk2, S_pk2) (9x9).

        ``G`` is (9, 3*nverts) from ``Element_class_TL.get_G``; no Voigt metric. Not gated:
        the caller owns the ``ti.static(self._geometric_stiffness)`` check.
        """
        # Zero seeded from S_pk2 so S_hat follows the element float type (f32 demos).
        zero = S_pk2[0, 0] * 0
        S_hat = ti.Matrix.zero(zero.element_type(), 9, 9)
        for blk in ti.static(range(3)):
            for a in ti.static(range(3)):
                for b in ti.static(range(3)):
                    S_hat[3 * blk + a, 3 * blk + b] = S_pk2[a, b]
        return G.transpose() @ S_hat @ G * vol0

    @ti.func
    def _tl_total_tangent(self, C_mat, B, BNL, S_pk2, G, vol0):
        """Consistent TL tangent K_mat + K_geo, with K_geo compiled in only if ``self._geometric_stiffness``."""
        K = self._tl_material_tangent(C_mat, B, BNL, vol0)
        if ti.static(self._geometric_stiffness):
            K = K + self._tl_geometric_tangent(S_pk2, G, vol0)
        return K

    @ti.func
    def _tl_accumulate_material(self, element, C_mat, B, BNL, vol0):
        """Add one Gauss point's material tangent into ``Sim.Ktangent[element]`` (caller zeroes it first).

        A local (ndof, ndof) matrix (60x60 at HEX20) and the chained matmul fully unroll and blow
        up the Taichi 1.7.4 compile; two-stage contraction with only the 6 / 9 dims unrolled
        compiles in ~2 s. ``_tl_total_tangent`` serves the small-element unit tests and the ``K_local`` routes.
        """
        BB = B + BNL
        ndof = ti.static(B.m)
        # Stage 1: MCB = (M C_mat) BB, (6, ndof).
        MCB = ti.Matrix.zero(C_mat[0, 0].element_type(), 6, B.m)
        for j in range(ndof):
            for ll in ti.static(range(6)):
                metric = ti.static(1.0 if ll < 3 else 2.0)
                acc = C_mat[0, 0] * 0
                for k in ti.static(range(6)):
                    acc += metric * C_mat[ll, k] * BB[k, j]
                MCB[ll, j] = acc
        # Stage 2: Ktangent += BB^T MCB vol0.
        for i, j in ti.ndrange(ndof, ndof):
            s = C_mat[0, 0] * 0
            for ll in ti.static(range(6)):
                s += BB[ll, i] * MCB[ll, j]
            self.Sim.Ktangent[element, i, j] += s * vol0

    @ti.func
    def _tl_accumulate_geometric(self, element, S_pk2, G, vol0):
        """Add one Gauss point's geometric tangent G^T S_hat G vol0 into ``Sim.Ktangent[element]``.

        Not gated here: the caller wraps both the ``S_pk2`` / ``G`` evaluation and this call in
        ``ti.static(self._geometric_stiffness)`` so the off-toggle path pays for neither (see #338).
        No Voigt metric; two-stage contraction as in ``_tl_accumulate_material``.
        """
        ndof = ti.static(G.m)
        zero3 = S_pk2[0, 0] * 0
        S_hat = ti.Matrix.zero(zero3.element_type(), 9, 9)
        for blk in ti.static(range(3)):
            for a in ti.static(range(3)):
                for b in ti.static(range(3)):
                    S_hat[3 * blk + a, 3 * blk + b] = S_pk2[a, b]
        SG = ti.Matrix.zero(zero3.element_type(), 9, G.m)
        for j in range(ndof):
            for a in ti.static(range(9)):
                acc = zero3
                for b in ti.static(range(9)):
                    acc += S_hat[a, b] * G[b, j]
                SG[a, j] = acc
        for i, j in ti.ndrange(ndof, ndof):
            sg = zero3
            for a in ti.static(range(9)):
                sg += G[a, i] * SG[a, j]
            self.Sim.Ktangent[element, i, j] += sg * vol0

    @ti.func
    def _tl_accumulate_pk1(self, element, A, dN_dX, vol0):
        """Add one Gauss point's first-elasticity tangent into ``Sim.Ktangent[element]`` (caller zeroes it first).

        K[3a + i, 3b + k] += sum_{j, l} dN_a/dX_j A_ijkl dN_b/dX_l vol0, with ``A`` the flat
        ``[i*27 + j*9 + k*3 + l] = dP_ij/dF_kl`` (81) and ``dN_dX`` the reference gradients
        (nverts, 3). ``A`` already holds the initial-stress part, so no K_geo is added, and no
        symmetry is assumed. Two stages per node b, with only the 3-dims unrolled.
        """
        nverts = ti.static(dN_dX.n)
        zero = A[0] * dN_dX[0, 0] * 0
        for b in range(nverts):
            # Stage 1: T_ijk = sum_l A_ijkl dN_b/dX_l.
            T = ti.Vector.zero(zero.element_type(), 27)
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                acc = zero
                for l in ti.static(range(3)):
                    acc += A[i * 27 + j * 9 + k * 3 + l] * dN_dX[b, l]
                T[i * 9 + j * 3 + k] = acc
            # Stage 2: K[3a + i, 3b + k] += sum_j dN_a/dX_j T_ijk vol0.
            for a in range(nverts):
                for i, k in ti.static(ti.ndrange(3, 3)):
                    s = zero
                    for j in ti.static(range(3)):
                        s += dN_dX[a, j] * T[i * 9 + j * 3 + k]
                    self.Sim.Ktangent[element, 3 * a + i, 3 * b + k] += s * vol0

    @ti.func
    def _tl_accumulate_tangent(self, element, C_mat, B, BNL, S_pk2, G, vol0):
        """Material tangent plus (``ti.static``-gated) geometric tangent into ``Sim.Ktangent[element]``.

        For callers that already hold ``S_pk2`` and ``G``. Call sites on the hot path should call
        ``_tl_accumulate_material`` and gate ``S_pk2`` / ``G`` plus ``_tl_accumulate_geometric``
        themselves, so ``geometric_stiffness=False`` skips ``get_G`` and the PK2 conversion.
        """
        self._tl_accumulate_material(element, C_mat, B, BNL, vol0)
        if ti.static(self._geometric_stiffness):
            self._tl_accumulate_geometric(element, S_pk2, G, vol0)
