"""One-point HEX8 hourglass stabilisation applied from stored factors: ``HourglassAssemblerMixin``.

Per element the integrator stores H (8, 4), A (12, 12, packed upper triangle), the mean
gradients and V0. Small strain: f_h = Q A Q^T u_e with Q = H (x) I3, applied as three
contractions, and K_h formed in registers. Total Lagrangian: the objective energy
Pi_h = 1/2 qhat^T A qhat with qhat_k = R^T sum_a H_ak u_a, R the polar rotation of the mean
deformation gradient; force and tangent are its exact derivatives. Incremental TL form
(explicit VPF route): a per-element generalised force g, g_n+1 = c g_n + s A dqhat with the
step's stiffness scale s and c = min(1, s_n+1 / s_n), applied through the same conjugate force;
stored energy, work and dissipation are tracked so that W_h = E_h + D_h, D_h non-decreasing
(see docs/apps/tifem/workflows/hourglass-control.md). Host integrators set
``_hourglass_control`` before the first JIT; ``_hg_base_energy`` is supplied by the integrator.

``enable_hourglass_factored_tangent`` is an opt-in alternative for the small-strain tangent: K_h
stays out of the element tangent and every consumer of the tangent takes the stabilisation part
from the factors.
"""

import numpy as np
import taichi as ti
import taichi.math as tm

# Packed upper triangle of the 12x12 hourglass matrix A (row by row).
HG_PACKED = 78
# Mean deformations with det(Fbar) at or below this have no usable polar rotation.
HG_DET_FBAR_MIN = 1.0e-10
# Scaled-Newton polar iterations (quadratic convergence; f64 round-off for moderate stretch).
_POLAR_ITERS = 14


def hg_packed_index(r: int, c: int) -> int:
    """Position of A[r, c] in the packed upper triangle (same order as ``pack_symmetric``)."""
    lo, hi = min(r, c), max(r, c)
    return lo * 12 - (lo * (lo - 1)) // 2 + hi - lo


class HourglassAssemblerMixin:
    """Factor storage, binding and element-level apply of the HEX8 hourglass stabilisation."""

    def _hg_init(self):
        self._hourglass_control = False
        self._hg_H = None
        self._hg_A = None
        self._hg_gbar = None
        self._hg_vol = None
        self._hg_energy = None
        # Incremental (state-scaled) TL form; set by ``_hg_enable_incremental_state``.
        self._hg_incremental = False
        # K_h applied from the factors instead of assembled; set by
        # ``enable_hourglass_factored_tangent``.
        self._hg_factored_tangent = False

    def _hourglass_route_error(self):
        """Return a message if this integrator's configured route cannot carry the stabilisation."""
        return "this integrator does not implement hourglass control"

    def enable_hourglass_control(self, basis, stabilisation, mean_gradients, volume):
        """Bind the per-element factors before the first kernel JIT.

        ``basis`` H (NELM, 8, 4), ``stabilisation`` A (NELM, 12, 12, symmetric),
        ``mean_gradients`` (NELM, 8, 3) and ``volume`` (NELM,) in ``Sim.ICON`` order, from
        ``tifem.Elements.hex8_hourglass.hex8_hourglass_stiffness``. A is stored packed.
        """
        from tifem.Elements.hex8_hourglass import pack_symmetric

        message = self._hourglass_route_error()
        if message:
            raise NotImplementedError(f"hourglass control: {message}")
        if self.nverts != 8 or self.dim != 3 or int(self.Sim.element.nGP) != 1:
            raise NotImplementedError(
                "hourglass control needs the one-point 3-D HEX8 "
                f"(nverts={self.nverts}, dim={self.dim}, nGP={self.Sim.element.nGP})."
            )
        arrays = {
            "basis": (np.ascontiguousarray(basis, dtype=np.float64), (self.NELM, 8, 4)),
            "stabilisation": (
                np.ascontiguousarray(stabilisation, dtype=np.float64),
                (self.NELM, 12, 12),
            ),
            "mean_gradients": (
                np.ascontiguousarray(mean_gradients, dtype=np.float64),
                (self.NELM, 8, 3),
            ),
            "volume": (np.ascontiguousarray(volume, dtype=np.float64), (self.NELM,)),
        }
        for name, (arr, shape) in arrays.items():
            if arr.shape != shape:
                raise ValueError(f"{name} has shape {arr.shape}, expected {shape}")
        A = arrays["stabilisation"][0]
        asym = np.abs(A - np.swapaxes(A, 1, 2)).max()
        if asym > 1e-12 * max(np.abs(A).max(), 1e-300):
            raise ValueError(
                f"stabilisation matrix A is not symmetric (max |A - A^T| = {asym:.3e})"
            )
        self._hg_H = ti.Matrix.field(8, 4, self.float_ti, shape=self.NELM)
        self._hg_A = ti.field(self.float_ti, shape=(self.NELM, HG_PACKED))
        self._hg_gbar = ti.Matrix.field(8, 3, self.float_ti, shape=self.NELM)
        self._hg_vol = ti.field(self.float_ti, shape=self.NELM)
        self._hg_energy = ti.Vector.field(2, self.float_ti, shape=self.NELM)
        self._hg_H.from_numpy(arrays["basis"][0])
        self._hg_A.from_numpy(pack_symmetric(A))
        self._hg_gbar.from_numpy(arrays["mean_gradients"][0])
        self._hg_vol.from_numpy(arrays["volume"][0])
        self._hourglass_control = True

    def _hourglass_factored_tangent_error(self):
        """Return a message if this integrator cannot apply K_h from the factors."""
        return "this integrator applies the stabilisation tangent in assembled form only"

    def enable_hourglass_factored_tangent(self):
        """Apply the stabilisation tangent as H (A (H^T u)) instead of assembling K_h.

        Experimental, opt-in and off by default (``mesh.hourglass_tangent: factored`` with
        ``allow_experimental: true``). Call after
        ``enable_hourglass_control`` and before the first kernel JIT. With it on, the element
        tangent ``Sim.Ktangent`` holds the mean-gradient bulk part only, and the stabilisation
        part reaches each consumer of the tangent from the factors H and A:

        - ``Mat_Vec_Ku`` adds the factored product to the bulk product;
        - ``Sim.GlobalDiag`` (scalar Jacobi) receives the diagonal of K_h at each assembly;
        - ``assemble_block_jacobi`` adds the nodal 3x3 blocks of K_h;
        - ``hourglass_element_stiffness`` gives the dense K_h on the host, for a consumer
          that needs whole element matrices (the global CSR matrix of the AMG preconditioner).

        The operator equals the assembled one to round-off, not bit for bit. A reader of
        ``Sim.Ktangent`` that is not in this list sees no stabilisation.

        Status: not qualified as a default. Measured on a GB10 in f64 for one tangent assembly
        followed by K applications, at 4,096 and 262,144 elements, the time of this form over
        the assembled form was 0.25 and 0.54 (K = 1), 0.41 and 0.78 (K = 10), 0.77 and 1.04
        (K = 50) on CUDA, and 0.23 and 0.23 (K = 1), 0.72 and 0.68 (K = 10), 1.26 and 1.17
        (K = 50) on the CPU. It is faster when a tangent is applied a few times and slower
        when it is applied many times, because the assembly it saves is paid back by a second
        pass over the elements in every application. The first launch is slower (1.87 s
        against 1.51 s on CUDA), since two more kernels are compiled.

        The small-strain operator assembles its tangent once and reuses it until the stiffness
        changes, so the number of applications per assembly is large on the only route this
        form covers, and it is expected to be slower than the assembled form there.

        Needed before it can be a default: the measured number of Krylov applications per
        tangent assembly on real decks, and the total-Lagrangian route, whose tangent depends on the element rotation and is still
        assembled column by column.
        """
        if not self._hourglass_control:
            raise RuntimeError(
                "the factored hourglass tangent needs enable_hourglass_control first"
            )
        message = self._hourglass_factored_tangent_error()
        if message:
            raise NotImplementedError(f"factored hourglass tangent: {message}")
        self._hg_factored_tangent = True

    def hourglass_element_stiffness(self):
        """Dense K_h = Q A Q^T per element (NELM, 24, 24) on the host, node-major, from the factors."""
        if not self._hourglass_control:
            raise RuntimeError("hourglass control is not enabled on this integrator")
        from tifem.Elements.hex8_hourglass import hourglass_stiffness_matrix

        packed = self._hg_A.to_numpy()
        rows, cols = np.triu_indices(12)
        A = np.empty((self.NELM, 12, 12))
        A[:, rows, cols] = packed
        A[:, cols, rows] = packed
        return hourglass_stiffness_matrix(self._hg_H.to_numpy(), A)

    @ti.kernel
    def _hg_add_block_diagonal(self, D: ti.template()):
        """Atomic-add the nodal 3x3 diagonal blocks of K_h into the (NNODES,) 3x3 field ``D``."""
        ti.loop_config(block_dim=256)
        for element, a in ti.ndrange(self.NELM, 8):
            H = self._hg_H[element]
            node = self.Sim.ICON[element, a]
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    ti.atomic_add(
                        D[node][i, j], self._hg_stiffness_entry(element, H, 3 * a + i, 3 * a + j)
                    )

    def hourglass_energies(self):
        """Per-element energies (NELM, 2) at ``Sim.Displacement``: base (column 0) and Pi_h (column 1).

        Column 0 is the base element's stored energy where the route has one (elastic), NaN
        otherwise; column 1 is the stabilisation energy. Their sum is the element energy.
        """
        if not self._hourglass_control:
            raise RuntimeError("hourglass control is not enabled on this integrator")
        if self._hg_incremental:
            out = np.full((self.NELM, 2), np.nan)
            out[:, 1] = self._hg_ew.to_numpy()[:, 0]
            return out
        self._hourglass_energy_kernel()
        return self._hg_energy.to_numpy()

    def hourglass_energy_balance(self):
        """Per-element (NELM, 3) of the incremental form: stored E_h, work W_h, dissipated D_h.

        ``W_h = E_h + D_h`` with ``D_h`` non-decreasing: the stabilisation never returns more
        work than it received. State of the last ``Calc_Inner_Force`` (not yet committed).
        """
        if not (self._hourglass_control and self._hg_incremental):
            raise RuntimeError("the incremental hourglass state is not enabled on this integrator")
        ew = self._hg_ew.to_numpy()
        return np.stack([ew[:, 0], ew[:, 1], ew[:, 1] - ew[:, 0]], axis=1)

    def hourglass_stiffness_scale(self):
        """Per-element stiffness scale s (NELM,) of the last ``Calc_Inner_Force``."""
        if not (self._hourglass_control and self._hg_incremental):
            raise RuntimeError("the incremental hourglass state is not enabled on this integrator")
        return self._hg_s.to_numpy()

    def _hg_enable_incremental_state(self):
        """Allocate the per-element incremental state (current and archived) before the first JIT.

        ``g`` (4x3) is the corotated generalised hourglass force, ``s`` the stiffness scale of
        the elastic A (1 = elastic, undamaged), ``ew`` = (stored E_h, work W_h).
        """
        n = self.NELM
        self._hg_g = ti.Matrix.field(4, 3, self.float_ti, shape=n)
        self._hg_g0 = ti.Matrix.field(4, 3, self.float_ti, shape=n)
        self._hg_s = ti.field(self.float_ti, shape=n)
        self._hg_s0 = ti.field(self.float_ti, shape=n)
        self._hg_ew = ti.Vector.field(2, self.float_ti, shape=n)
        self._hg_ew0 = ti.Vector.field(2, self.float_ti, shape=n)
        self._hg_s.fill(1.0)
        self._hg_s0.fill(1.0)
        self._hg_incremental = True

    def commit_hourglass_state(self):
        """Archive the incremental state of an accepted step (no-op without it)."""
        if self._hourglass_control and self._hg_incremental:
            self._hg_commit_kernel()

    @ti.kernel
    def _hg_commit_kernel(self):
        for element in range(self.NELM):
            self._hg_g0[element] = self._hg_g[element]
            self._hg_s0[element] = self._hg_s[element]
            self._hg_ew0[element] = self._hg_ew[element]

    @ti.kernel
    def _hourglass_energy_kernel(self):
        for element in range(self.NELM):
            U = self.Sim.getU(element)
            stab = U[0, 0] * 0
            if ti.static(self._formulation == "total_lagrangian"):
                stab = self._hg_tl_energy(element, U)
            else:
                stab = 0.5 * self._hg_nodal_vector(U).dot(self._hg_stabilisation_force(element, U))
            base = self._hg_base_energy(element, U)
            self._hg_energy[element] = ti.Vector([base, stab], self.float_ti)

    # ---------------------------------------------------------------- shared helpers

    @ti.func
    def _hg_nodal_vector(self, U):
        """Flatten nodal values (8, 3) to the node-major dof vector (3a + i)."""
        v = self.Sim.element.NvecU(0.0)
        for a in ti.static(range(8)):
            for c in ti.static(range(3)):
                v[3 * a + c] = U[a, c]
        return v

    @ti.func
    def _hg_A_entry(self, element, r, c):
        """A[r, c] from the packed upper triangle, for runtime indices."""
        lo = ti.min(r, c)
        hi = ti.max(r, c)
        return self._hg_A[element, lo * 12 - (lo * (lo - 1)) // 2 + hi - lo]

    @ti.func
    def _hg_apply_A(self, element, q):
        """A q for a 4x3 amplitude matrix (row k = mode k); returns the 4x3 result."""
        p = ti.Matrix.zero(self.float_ti, 4, 3)
        for r in range(12):
            acc = q[0, 0] * 0
            for c in ti.static(range(12)):
                acc += self._hg_A_entry(element, r, c) * q[c // 3, c % 3]
            p[r // 3, r % 3] = acc
        return p

    # ---------------------------------------------------------------- small strain

    @ti.func
    def _hg_stabilisation_force(self, element, U):
        """f_h = Q A Q^T u_e (node-major, 24) as q = H^T U, p = A q, f = H p; K_h is never formed."""
        H = self._hg_H[element]
        p = self._hg_apply_A(element, H.transpose() @ U)
        return self._hg_nodal_vector(H @ p)

    @ti.func
    def _hg_stiffness_entry(self, element, H, row, col):
        """K_h[row, col] = sum_{k, m} H[a, k] A[3k + i, 3m + j] H[b, m] (a, i = row // 3, row % 3)."""
        a, i = row // 3, row % 3
        b, j = col // 3, col % 3
        acc = H[0, 0] * 0
        for k in ti.static(range(4)):
            for m in ti.static(range(4)):
                acc += H[a, k] * self._hg_A_entry(element, 3 * k + i, 3 * m + j) * H[b, m]
        return acc

    # ---------------------------------------------------------------- total Lagrangian

    @ti.func
    def _hg_mean_F(self, element, U):
        """Mean deformation gradient Fbar = I + U^T gbar."""
        return U.transpose() @ self._hg_gbar[element] + tm.eye(3)

    @ti.func
    def _hg_polar_rotation(self, F):
        """Rotation of F = R U by scaled Newton iteration (F must have det > 0)."""
        R = F
        for _ in range(_POLAR_ITERS):
            Ri = R.inverse()
            gamma = ti.sqrt(ti.sqrt(Ri.norm_sqr() / R.norm_sqr()))
            R = 0.5 * (gamma * R + Ri.transpose() / gamma)
        return R

    @ti.func
    def _hg_axial(self, M):
        """axial(skew(M)), so that skew(M) v = axial x v."""
        return 0.5 * ti.Vector([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])

    @ti.func
    def _hg_hat(self, v):
        return ti.Matrix(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], self.float_ti
        )

    @ti.func
    def _hg_row(self, M, k):
        return ti.Vector([M[k, 0], M[k, 1], M[k, 2]])

    @ti.func
    def _hg_rows_cross(self, v, M, rows: ti.template()):
        """Matrix whose row r is v x M[r, :]."""
        out = ti.Matrix.zero(self.float_ti, rows, 3)
        for r in ti.static(range(rows)):
            c = v.cross(self._hg_row(M, r))
            for j in ti.static(range(3)):
                out[r, j] = c[j]
        return out

    @ti.func
    def _hg_tl_frame(self, element, U):
        """R, Ubar, Z, qhat (4x3) and det(Fbar): the objective frame of the amplitudes at U."""
        F = self._hg_mean_F(element, U)
        detF = F.determinant()
        R = tm.eye(3)
        if detF > HG_DET_FBAR_MIN:
            R = self._hg_polar_rotation(F)
        Ubar, Z, qhat = self._hg_tl_frame_at(element, U, F, R)
        return R, Ubar, Z, qhat, detF

    @ti.func
    def _hg_tl_frame_at(self, element, U, F, R):
        """Ubar, Z and qhat of ``_hg_tl_frame`` for a known mean gradient ``F`` and rotation ``R``."""
        Ubar = R.transpose() @ F
        Ubar = 0.5 * (Ubar + Ubar.transpose())
        Z = Ubar.trace() * tm.eye(3) - Ubar
        qhat = (self._hg_H[element].transpose() @ U) @ R
        return Ubar, Z, qhat

    @ti.func
    def _hg_rotation_reaction(self, Z, qhat, g):
        """n = Z^-1 sum_k qhat_k x g_k: the rotation's reaction to the generalised force g."""
        s = ti.Vector.zero(self.float_ti, 3)
        for k in ti.static(range(4)):
            s += self._hg_row(qhat, k).cross(self._hg_row(g, k))
        return Z.inverse() @ s

    @ti.func
    def _hg_tl_state(self, element, U):
        """R, Ubar, Z, qhat (4x3), g = A qhat (4x3), n and det(Fbar) for the objective energy."""
        R, Ubar, Z, qhat, detF = self._hg_tl_frame(element, U)
        g = self._hg_apply_A(element, qhat)
        n = self._hg_rotation_reaction(Z, qhat, g)
        return R, Ubar, Z, qhat, g, n, detF

    @ti.func
    def _hg_tl_energy(self, element, U):
        _R, _Ub, _Z, qhat, g, _n, detF = self._hg_tl_state(element, U)
        e = U[0, 0] * 0
        for k in ti.static(range(4)):
            e += 0.5 * self._hg_row(qhat, k).dot(self._hg_row(g, k))
        if detF <= HG_DET_FBAR_MIN:
            e = tm.nan
        return e

    @ti.func
    def _hg_tl_conjugate_force(self, element, R, g, n, detF):
        """f_a = R (sum_k H_ak g_k - n x gbar_a), the force conjugate to g through dqhat.

        NaN (and a det(F) count) when det(Fbar) <= threshold.
        """
        b = self._hg_H[element] @ g - self._hg_rows_cross(n, self._hg_gbar[element], 8)
        f = self._hg_nodal_vector(b @ R.transpose())
        if detF <= HG_DET_FBAR_MIN:
            ti.atomic_add(self.Sim.element._detF_inv_count[None], 1)
            f = f * tm.nan
        return f

    @ti.func
    def _hg_tl_force(self, element, U):
        """Objective elastic stabilisation force, the gradient of Pi_h = 1/2 qhat . A qhat."""
        R, _Ub, _Z, _qhat, g, n, detF = self._hg_tl_state(element, U)
        return self._hg_tl_conjugate_force(element, R, g, n, detF)

    @ti.func
    def _hg_incremental_force(self, element, U_n, U_np1, s_np1):
        """Incremental objective force at U_np1 from the archived (g, s, E, W); writes the new state.

        ``c = min(1, s_np1 / s_n)``; ``g = c g_n + s_np1 A (qhat_np1 - qhat_n)``. At fixed
        amplitudes the stored energy 1/2 g (s A)^-1 g goes from E_n to
        ``E_n min(s_n, s_np1) / max(s_n, s_np1) <= E_n``; the step's work is the trapezoid
        ``1/2 (c g_n + g) . dq``. Hence W_h = E_h + D_h with D_h non-decreasing.
        """
        _Rn, _Ubn, _Zn, qhat_n, _detn = self._hg_tl_frame(element, U_n)
        R, _Ub, Z, qhat, detF = self._hg_tl_frame(element, U_np1)
        s_n = self._hg_s0[element]
        s_hi = ti.max(s_n, s_np1)
        ratio = 1.0
        if s_hi > 0.0:
            ratio = ti.min(s_n, s_np1) / s_hi
        c = 1.0
        if s_np1 < s_n:
            c = ratio
        g_c = c * self._hg_g0[element]
        dq = qhat - qhat_n
        Adq = self._hg_apply_A(element, dq)
        g = g_c + s_np1 * Adq
        dW = (g_c * dq).sum() + 0.5 * s_np1 * (dq * Adq).sum()
        ew0 = self._hg_ew0[element]
        self._hg_g[element] = g
        self._hg_s[element] = s_np1
        self._hg_ew[element] = ti.Vector([ew0[0] * ratio + dW, ew0[1] + dW], self.float_ti)
        n = self._hg_rotation_reaction(Z, qhat, g)
        return self._hg_tl_conjugate_force(element, R, g, n, detF)

    @ti.func
    def _hg_tl_jvp(self, element, R, Ubar, Zi, qhat, g, n, b, dU):
        """Directional derivative of the objective hourglass force along dU (node-major, 24).

        Takes the state of ``_hg_tl_state`` (with ``Zi = Z^-1`` and the force factor ``b``) so the
        polar decomposition is evaluated once per element, not once per direction.
        """
        H = self._hg_H[element]
        gbar = self._hg_gbar[element]
        B = R.transpose() @ (dU.transpose() @ gbar)
        om = 2.0 * (Zi @ self._hg_axial(B))
        dqhat = (H.transpose() @ dU) @ R - self._hg_rows_cross(om, qhat, 4)
        dg = self._hg_apply_A(element, dqhat)
        dUbar = B - self._hg_hat(om) @ Ubar
        dZ = dUbar.trace() * tm.eye(3) - dUbar
        ds = ti.Vector.zero(self.float_ti, 3)
        for k in ti.static(range(4)):
            ds += self._hg_row(dqhat, k).cross(self._hg_row(g, k))
            ds += self._hg_row(qhat, k).cross(self._hg_row(dg, k))
        dn = Zi @ (ds - dZ @ n)
        db = H @ dg - self._hg_rows_cross(dn, gbar, 8)
        df = (self._hg_rows_cross(om, b, 8) + db) @ R.transpose()
        return self._hg_nodal_vector(df)

    @ti.func
    def _hg_tl_add_tangent(self, K: ti.template(), element, U):
        """Add the objective stabilisation tangent to the local block column by column."""
        R, Ubar, Z, qhat, g, n, _detF = self._hg_tl_state(element, U)
        Zi = Z.inverse()
        b = self._hg_H[element] @ g - self._hg_rows_cross(n, self._hg_gbar[element], 8)
        for col in range(24):
            dU = ti.Matrix.zero(self.float_ti, 8, 3)
            dU[col // 3, col % 3] = 1.0
            df = self._hg_tl_jvp(element, R, Ubar, Zi, qhat, g, n, b, dU)
            for row in range(24):
                K[row, col] += df[row]
