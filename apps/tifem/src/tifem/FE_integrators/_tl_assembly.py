"""Per-Gauss-point Total-Lagrangian residual and tangent helpers: ``TLAssemblerMixin``.

f_int = (B + BNL)^T M S_v vol0, K_mat = (B + BNL)^T M C (B + BNL) vol0 and
K_geo = G^T diag(S, S, S) G vol0, with M = diag(1,1,1,2,2,2) the Voigt metric. Callers
pass the raw Voigt stress and tangent: M is applied inside, so pre-multiplying weights
the shear 4x. ``self._geometric_stiffness`` (bool, set before JIT) gates K_geo statically.
``_tl_accumulate_pk1`` assembles the unsymmetric grad(N)^T (dP/dF) grad(N) vol0 instead.
``_tl_assemble_split`` stores either tangent with one thread per 3x3 node block where
``_native_stiffness.split_assembly`` selects it.
"""

import taichi as ti

from . import _native_stiffness

# Voigt row of each symmetric tensor component, in the order (xx, yy, zz, xy, xz, yz).
_VOIGT = ((0, 3, 4), (3, 1, 5), (4, 5, 2))


class TLAssemblerMixin:
    """TL assembly from point stresses, tangents, reference gradients and displacements.

    The caller owns the local block and gates geometric work before evaluating stress.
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

    def _stiffness_is_eng(self):
        """Shear factor of the element (``IS_ENG``), or ``None`` when no element is attached."""
        element = getattr(getattr(self, "Sim", None), "element", None)
        return getattr(element, "IS_ENG", None)

    def _use_native_block(self, operation, dtype, mirrored=False):
        """Compile-time choice of the engine stiffness blocks for this integrator."""
        return _native_stiffness.use_native(
            operation, dtype, self._stiffness_is_eng(), mirrored=mirrored
        )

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
    def _tl_block_deformation_gradient(self, dN_dX, U):
        """F = I + U^T dN_dX, without the det F <= 0 count of ``Element.get_DefGrad``."""
        F = U.transpose() @ dN_dX
        for i in ti.static(range(3)):
            F[i, i] += 1
        return F

    def _native_material(self, dtype, nverts, mirrored=False):
        operation = _native_stiffness.material_operation(dtype, nverts)
        return self._use_native_block(operation, dtype, mirrored)

    @ti.func
    def _store_tangent(self, element, K: ti.template()):
        for i, j in ti.ndrange(K.n, K.m):
            self.Sim.Ktangent[element, i, j] = K[i, j]

    @ti.func
    def _tl_accumulate_material(self, K: ti.template(), C, grad, U, weight):
        if ti.static(self._native_material(C[0, 0].element_type(), grad.n)):
            F = self._tl_block_deformation_gradient(grad, U)
            self._native_material_point(K, C, weight, grad, F, True)
        else:
            B = self.Sim.element.get_B_from_grad(grad)
            BNL = self.Sim.element.get_BNL_from_grad(grad, U)
            self._reference_material_point(K, C, B + BNL, weight, False)

    @ti.func
    def _small_strain_point(self, K: ti.template(), C, B, weight, mirror: ti.template()):
        if ti.static(self._native_material(C[0, 0].element_type(), B.m // 3, mirror)):
            # Normal B rows hold the unscaled gradients, including mean-gradient elements.
            grad = ti.Matrix.zero(B[0, 0].element_type(), B.m // 3, 3)
            for a in range(B.m // 3):
                for i in ti.static(range(3)):
                    grad[a, i] = B[i, 3 * a + i]
            self._native_material_point(
                K, C, weight, grad, ti.Matrix.identity(C[0, 0].element_type(), 3), False
            )
            if ti.static(mirror):
                for i in range(K.n):
                    for j in range(i):
                        K[j, i] = K[i, j]
        else:
            self._reference_material_point(K, C, B, weight, mirror)

    @ti.func
    def _reference_material_point(self, K: ti.template(), C, B, weight, mirror: ti.template()):
        """Form one column of M C B, then contract it against the rows of B transpose."""
        for j in range(B.m):
            h = ti.Vector.zero(C[0, 0].element_type(), 6)
            for l in ti.static(range(6)):
                for k in ti.static(range(6)):
                    h[l] += C[l, k] * B[k, j]
                if ti.static(l >= 3):
                    h[l] *= 2
            start = 0
            if ti.static(mirror):
                start = j
            for i in range(start, B.m):
                s = C[0, 0] * 0
                for l in ti.static(range(6)):
                    s += B[l, i] * h[l]
                K[i, j] += s * weight
                if ti.static(mirror):
                    K[j, i] = K[i, j]

    @ti.func
    def _native_material_point(self, K: ti.template(), C, weight, grad, F, tl: ti.template()):
        for b in range(grad.n):
            gb = _native_stiffness.node_grad(grad, b)
            H = ti.Matrix.zero(C[0, 0].element_type(), 6, 3)
            if ti.static(not _native_stiffness.single_pair(C[0, 0].element_type(), grad.n)):
                if ti.static(tl):
                    H = ti.nw.elements.stiffness_column(
                        gb, C, weight, storage=_native_stiffness.STORAGE, F=F
                    )
                else:
                    H = ti.nw.elements.stiffness_column(
                        gb, C, weight, storage=_native_stiffness.STORAGE
                    )
            # Unrolling HEX20 helped isolated CUDA columns, but the f64 CPU
            # compile with inline column arithmetic rose from 26 to 94 seconds.
            for a in range(grad.n):
                ga = _native_stiffness.node_grad(grad, a)
                block = ti.Matrix.zero(K[0, 0].element_type(), 3, 3)
                for i, k in ti.static(ti.ndrange(3, 3)):
                    block[i, k] = K[3 * a + i, 3 * b + k]
                if ti.static(_native_stiffness.single_pair(C[0, 0].element_type(), grad.n)):
                    if ti.static(tl):
                        base = ti.nw.elements.stiffness_block(
                            ga, gb, C, weight, storage=_native_stiffness.STORAGE
                        )
                        block += F @ base @ F.transpose()
                    else:
                        block = ti.nw.elements.stiffness_block_accumulate(
                            block, ga, gb, C, weight, storage=_native_stiffness.STORAGE
                        )
                elif ti.static(tl):
                    block = ti.nw.elements.stiffness_block_accumulate_from_column(block, ga, H, F=F)
                else:
                    block = ti.nw.elements.stiffness_block_accumulate_from_column(block, ga, H)
                for i, k in ti.static(ti.ndrange(3, 3)):
                    K[3 * a + i, 3 * b + k] = block[i, k]

    @ti.func
    def _tl_accumulate_geometric(self, K: ti.template(), S, grad, weight):
        """Each node pair contributes the same scalar to three diagonal components."""
        for b in range(grad.n):
            sg = S @ _native_stiffness.node_grad(grad, b)
            for a in range(grad.n):
                value = _native_stiffness.node_grad(grad, a).dot(sg) * weight
                for i in ti.static(range(3)):
                    K[3 * a + i, 3 * b + i] += value

    @ti.func
    def _tl_accumulate_pk1(self, K: ti.template(), A, dN_dX, vol0):
        """Unsymmetric dP/dF includes initial stress. A[27i + 9j + 3k + l] = dP_ij/dF_kl."""
        if ti.static(
            self._use_native_block(_native_stiffness.PK1_STIFFNESS_BLOCK, A[0].element_type())
        ):
            self._tl_accumulate_pk1_native(K, A, dN_dX, vol0)
        else:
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
                        K[3 * a + i, 3 * b + k] += s * vol0

    @ti.func
    def _tl_accumulate_pk1_native(self, K: ti.template(), A, grad, weight):
        for b in range(grad.n):
            gb = _native_stiffness.node_grad(grad, b)
            H = ti.Matrix.zero(A[0].element_type(), 9, 3)
            if ti.static(not _native_stiffness.single_pair(A[0].element_type(), grad.n, pk1=True)):
                H = ti.nw.elements.pk1_stiffness_column(
                    gb, A, weight, storage=_native_stiffness.PK1_STORAGE
                )
            for a in range(grad.n):
                ga = _native_stiffness.node_grad(grad, a)
                block = ti.Matrix.zero(K[0, 0].element_type(), 3, 3)
                for i, k in ti.static(ti.ndrange(3, 3)):
                    block[i, k] = K[3 * a + i, 3 * b + k]
                if ti.static(_native_stiffness.single_pair(A[0].element_type(), grad.n, pk1=True)):
                    block = ti.nw.elements.pk1_stiffness_block_accumulate(
                        block, ga, gb, A, weight, storage=_native_stiffness.PK1_STORAGE
                    )
                else:
                    block = ti.nw.elements.pk1_stiffness_block_accumulate_from_column(block, ga, H)
                for i, k in ti.static(ti.ndrange(3, 3)):
                    K[3 * a + i, 3 * b + k] = block[i, k]

    # --- Split assembly -----------------------------------------------------------------
    # One thread per element keeps a 28.8 kB HEX20 f64 block live. The split form stores the
    # gradients and weighted columns of every point, then reduces one 3x3 block per thread
    # over the points. Each block is written once, so Ktangent needs no zeroing.
    #
    # PK1 and PK2 tangents share the workspace and the reduction. A column is dP/du_b, the
    # 9x3 derivative of the first Piola-Kirchhoff stress in the displacement of node b:
    # dP/dF grad(N_b) for PK1, and F dS + (grad(N_b) . S) I for PK2, which holds the material
    # and the geometric part. Only the total-Lagrangian routes use it. Small-strain tangents,
    # composite boxels among them, and one-point hourglass elements keep the element loop.

    def _tl_tangent_is_pk1(self) -> bool:
        """True when the bound total-Lagrangian route contracts dP/dF instead of dS/dE."""
        return bool(getattr(self, "_tl_tangent_consistent", False))

    def _split_selected(self, pk1: bool) -> bool:
        """Host-side choice of the split form for this integrator's element and dtype."""
        element = self.Sim.element
        operation = (
            _native_stiffness.PK1_STIFFNESS_BLOCK if pk1 else _native_stiffness.STIFFNESS_COLUMN
        )
        return _native_stiffness.split_assembly(
            operation, self.float_ti, element.nverts, element.nGP, self._stiffness_is_eng()
        )

    def _tl_split_route(self) -> bool:
        """True when this integrator's tangent is total Lagrangian and takes the split form."""
        return (
            self._formulation == "total_lagrangian"
            and not getattr(self, "_hourglass_control", False)
            and self._split_selected(self._tl_tangent_is_pk1())
        )

    def setup_tangent_workspace(self):
        """Allocate the split workspace when this route uses it; call after the route flags."""
        if self._tl_split_route():
            self._split_workspace()

    def _split_workspace(self):
        """The simulation's split workspace; grouped integrators and both tangents share it.

        Builders request it when they select the split form, so a step only looks it up.
        """
        from tifem.Sim_managers.allocation.execution_storage import ExecutionStorageRegistry

        element = self.Sim.element
        batch = _native_stiffness.split_batch(self.float_ti, element.nverts, element.nGP)
        rows = max(1, min(batch, self.Sim.NELM))
        storage = ExecutionStorageRegistry.for_simulation(self.Sim)
        return storage.split_workspace(rows, element.nverts, element.nGP, self.float_ti)

    def _tl_assemble_split(self, stop, pk1: bool):
        """Store the tangent of range entries ``[0, stop)`` and scatter its diagonal.

        The point data come from ``_tl_pk1_at`` or ``_tl_pk2_at``. Fills both triangles, as
        the total-Lagrangian element loops do: neither tangent is symmetric in general.
        Start and count are runtime arguments, so a partial last pass reuses the compiled
        kernel.
        """
        ws = self._split_workspace()
        for start in range(0, stop, ws.rows):
            self._tl_split_pass(start, min(ws.rows, stop - start), pk1, ws.grads, ws.columns)

    @ti.func
    def _element_from_range(self, index):
        element = index
        if ti.static(self._grouped):
            element = self._group_elem[index]
        return element

    @ti.func
    def _tl_pk2_at(self, element, GPi):
        """PK2 stress, dS/dE (6x6, shear columns doubled) and validity of one point.

        This version reads the ``_tl_Spk2`` / ``_tl_Cmat`` scratch of the two-pass routes;
        integrators without that scratch evaluate their law here. An invalid point adds
        nothing.
        """
        return self._tl_Spk2[element, GPi], self._tl_Cmat[element, GPi], True

    @ti.func
    def _tl_assembly_rejected(self):
        """Nonzero when a recorded point failure voids this assembly, which then stores nothing."""
        return 0

    @ti.func
    def _tl_pk1_column(self, gb, A, weight):
        """H[3i + j, k] = weight sum_l A[27i + 9j + 3k + l] gb[l]."""
        H = ti.Matrix.zero(A[0].element_type(), 9, 3)
        if ti.static(
            self._use_native_block(_native_stiffness.PK1_STIFFNESS_BLOCK, A[0].element_type())
        ):
            H = ti.nw.elements.pk1_stiffness_column(
                gb, A, weight, storage=_native_stiffness.PK1_STORAGE
            )
        else:
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                acc = A[i * 27 + j * 9 + k * 3] * gb[0]
                for l in ti.static(range(1, 3)):
                    acc += A[i * 27 + j * 9 + k * 3 + l] * gb[l]
                H[3 * i + j, k] = acc * weight
        return H

    @ti.func
    def _tl_pk2_stress_column(self, gb, C, F, weight):
        """dS[r, k] = weight dS_r/du_bk, the 6x3 Voigt derivative of the PK2 stress.

        C (B + BNL) with tensorial shear rows (``IS_ENG`` 0.5), the convention of ``C``.
        """
        dS = ti.Matrix.zero(C[0, 0].element_type(), 6, 3)
        if ti.static(
            _native_stiffness.use_native(
                _native_stiffness.STIFFNESS_COLUMN,
                C[0, 0].element_type(),
                self._stiffness_is_eng(),
            )
        ):
            dS = ti.nw.elements.stiffness_column(
                gb, C, weight, storage=_native_stiffness.STORAGE, F=F
            )
        else:
            Bb = ti.Matrix.zero(C[0, 0].element_type(), 6, 3)
            half = ti.cast(ti.f64(0.5), C[0, 0].element_type())
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                # The two halves of a shear row come from (i, j) and (j, i).
                if ti.static(i == j):
                    Bb[i, k] = F[k, i] * gb[i]
                else:
                    Bb[ti.static(_VOIGT[i][j]), k] += half * F[k, i] * gb[j]
            dS = C @ Bb * weight
        return dS

    @ti.func
    def _tl_pk2_column(self, gb, S, C, F, weight):
        """H[3i + j, k] = sum_l F_il dS_lj/du_bk + delta_ik weight (S gb)_j."""
        dS = self._tl_pk2_stress_column(gb, C, F, weight)
        H = ti.Matrix.zero(C[0, 0].element_type(), 9, 3)
        for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
            acc = F[i, 0] * dS[ti.static(_VOIGT[0][j]), k]
            for l in ti.static(range(1, 3)):
                acc += F[i, l] * dS[ti.static(_VOIGT[l][j]), k]
            H[3 * i + j, k] = acc
        if ti.static(self._geometric_stiffness):
            sg = S @ gb * weight
            for i, j in ti.static(ti.ndrange(3, 3)):
                H[3 * i + j, i] += sg[j]
        return H

    @ti.func
    def _tl_block_from_column(self, block, ga, H):
        """block[i, k] + sum_j ga[j] H[3i + j, k]."""
        out = block
        if ti.static(
            self._use_native_block(_native_stiffness.PK1_STIFFNESS_BLOCK, H[0, 0].element_type())
        ):
            out = ti.nw.elements.pk1_stiffness_block_accumulate_from_column(block, ga, H)
        else:
            for i, k in ti.static(ti.ndrange(3, 3)):
                for j in ti.static(range(3)):
                    out[i, k] += ga[j] * H[3 * i + j, k]
        return out

    @ti.kernel
    def _tl_split_pass(
        self,
        start: ti.i32,
        count: ti.i32,
        pk1: ti.template(),
        grads: ti.template(),
        columns: ti.template(),
    ):
        nverts = ti.static(self.Sim.element.nverts)
        ngp = ti.static(self.Sim.element.nGP)
        ti.loop_config(block_dim=256)
        for slot, q in ti.ndrange(count, ngp):
            element = self._element_from_range(start + slot)
            w = self.Sim.Vol0[element, q] * self.Sim.element.GPs[q][3]
            _J, grad = self.Sim.element.Jacobian_mat(q, self.Sim.get_el_pos(element))
            if ti.static(pk1):
                A = self._tl_pk1_at(element, q)
                for b in range(nverts):
                    gb = _native_stiffness.node_grad(grad, b)
                    grads[slot, q, b] = gb
                    columns[slot, b, q] = self._tl_pk1_column(gb, A, w)
            else:
                F = self._tl_block_deformation_gradient(grad, self.Sim.getU(element))
                S, C, valid = self._tl_pk2_at(element, q)
                for b in range(nverts):
                    gb = _native_stiffness.node_grad(grad, b)
                    grads[slot, q, b] = gb
                    H = ti.Matrix.zero(self.float_ti, 9, 3)
                    if valid:
                        H = self._tl_pk2_column(gb, S, C, F, w)
                    columns[slot, b, q] = H

        # Runs after the first loop completes. Threads of one (slot, b) share its columns.
        ti.loop_config(block_dim=256)
        for slot, b, a in ti.ndrange(count, nverts, nverts):
            if self._tl_assembly_rejected() == 0:
                element = self._element_from_range(start + slot)
                block = ti.Matrix.zero(self.float_ti, 3, 3)
                for q in range(ngp):
                    block = self._tl_block_from_column(
                        block, grads[slot, q, a], columns[slot, b, q]
                    )
                for i, k in ti.static(ti.ndrange(3, 3)):
                    self.Sim.Ktangent[element, 3 * a + i, 3 * b + k] = block[i, k]
                if a == b:
                    node = self.Sim.ICON[element, a]
                    for i in ti.static(range(3)):
                        ti.atomic_add(self.Sim.GlobalDiag[node][i], block[i, i])
