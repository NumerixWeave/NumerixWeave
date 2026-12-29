"""Corotational kinematics for TL elements: ``TLCorotated``.

Second-order tensors are packed in tensorial Voigt order [xx, yy, zz, xy, xz, yz]
(shear entries unscaled); tangents are rotated and pushed in Mandel space.
"""

from math import sqrt

import taichi as ti
import taichi.math as tm

from ticonstit.utils import native_inverse3, native_tensor

#: (row, column) of each tensorial-Voigt slot [xx, yy, zz, xy, xz, yz].
_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


@ti.data_oriented
class TLCorotated:
    """Hughes-Winget mid-frame stress/tangent rotation and Voigt/Mandel conversions."""

    def __init__(self, float_ti=ti.f64):
        self.float_ti = float_ti
        self.I3 = ti.Matrix([[1.0, 0, 0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], float_ti)
        self.mat6x6 = ti.types.matrix(6, 6, self.float_ti)
        self.vec6 = ti.types.vector(6, self.float_ti)
        self.rt2 = sqrt(2.0)
        # EV[a]: unscaled tensorial-Voigt bases; EV[3..5] = e_i⊗e_j + e_j⊗e_i (xy, xz, yz).
        self.EV = ti.Matrix.field(3, 3, dtype=self.float_ti, shape=6)
        self._init_voigt_tensorial_basis()

    @ti.func
    def get_I3(self):
        return ti.Matrix.identity(self.float_ti, 3)

    @ti.func
    def sym(self, A):
        return 0.5 * (A + A.transpose())

    @ti.func
    def skew(self, A):
        return 0.5 * (A - A.transpose())

    @ti.kernel
    def _init_voigt_tensorial_basis(self):
        for a in range(6):
            self.EV[a] = ti.Matrix.zero(self.float_ti, 3, 3)

        self.EV[0][0, 0] = 1.0
        self.EV[1][1, 1] = 1.0
        self.EV[2][2, 2] = 1.0

        self.EV[3][0, 1] = 1.0
        self.EV[3][1, 0] = 1.0
        self.EV[4][0, 2] = 1.0
        self.EV[4][2, 0] = 1.0
        self.EV[5][1, 2] = 1.0
        self.EV[5][2, 1] = 1.0

    @ti.func
    def hw_deltaR_from_L(self, L, dt):
        W = self.skew(L)
        Om = W * dt
        return (self.I3 - 0.5 * Om).inverse() @ (self.I3 + 0.5 * Om)

    @ti.func
    def hw_halfstep_R(self, L, dt):
        W = self.skew(L)
        Om = W * (0.5 * dt)
        return (self.I3 - 0.5 * Om).inverse() @ (self.I3 + 0.5 * Om)

    @ti.func
    def to_voigt_tensorial_2nd(self, A):
        return ti.Vector([A[0, 0], A[1, 1], A[2, 2], A[0, 1], A[0, 2], A[1, 2]])

    @ti.func
    def from_voigt_tensorial_2nd(self, v):
        A = tm.mat3(0.0)
        A[0, 0], A[1, 1], A[2, 2] = v[0], v[1], v[2]
        A[0, 1] = A[1, 0] = v[3]
        A[0, 2] = A[2, 0] = v[4]
        A[1, 2] = A[2, 1] = v[5]
        return A

    @ti.func
    def mandel_basis(self, k):
        E = tm.mat3(0.0)
        rt2 = ti.static(self.rt2)
        if k == 0:
            E[0, 0] = 1.0
        elif k == 1:
            E[1, 1] = 1.0
        elif k == 2:
            E[2, 2] = 1.0
        elif k == 3:
            E[0, 1] = 1 / rt2
            E[1, 0] = 1 / rt2
        elif k == 4:
            E[0, 2] = 1 / rt2
            E[2, 0] = 1 / rt2
        else:
            E[1, 2] = 1 / rt2
            E[2, 1] = 1 / rt2
        return E

    @ti.func
    def double_contract(self, A, B):
        s = 0.0
        for i, j in ti.static(ti.ndrange(3, 3)):
            s += A[i, j] * B[i, j]
        return s

    @ti.func
    def T_from_Q_mandel(self, Q):
        T = self.mat6x6(0.0)
        # Rotated bases depend only on b; hoisted so the unrolled IR stays small.
        Eb_rot = ti.static([Q @ self.mandel_basis(b) @ Q.transpose() for b in range(6)])
        for a in ti.static(range(6)):
            Ea = self.mandel_basis(a)
            for b in ti.static(range(6)):
                T[a, b] = self.double_contract(Eb_rot[b], Ea)
        return T

    @ti.func
    def P_diag(self):
        v = self.vec6(0.0)
        v[0], v[1], v[2] = 1.0, 1.0, 1.0
        s2 = ti.static(self.rt2)
        v[3], v[4], v[5] = s2, s2, s2
        return v

    @ti.func
    def Pinv_diag(self):
        v = self.vec6(0.0)
        v[0], v[1], v[2] = 1.0, 1.0, 1.0
        invs2 = 1.0 / self.rt2
        v[3], v[4], v[5] = invs2, invs2, invs2
        return v

    @ti.func
    def scale_left_right_diag(self, M, dL, dR):
        N = self.mat6x6(0.0)
        for i, j in ti.static(ti.ndrange(6, 6)):
            N[i, j] = dL[i] * M[i, j] * dR[j]
        return N

    @ti.func
    def T_mandel_to_voigt(self, TM):
        return self.scale_left_right_diag(TM, self.Pinv_diag(), self.P_diag())

    @ti.func
    def rotate_tangent_voigt_tensorial(self, C_V, Q):
        C_M = self.C_voigt_tensorial_to_mandel(C_V)
        T_M = self.T_from_Q_mandel(Q)
        C_Mr = T_M @ C_M @ T_M.transpose()
        return self.C_mandel_to_voigt_tensorial(C_Mr)

    @ti.func
    def transform_tangent_voigt_tensorial(
        self,
        C_V,
        A,
        factor=1.0,
        symmetrise: ti.template() = False,
        opt_in: ti.template() = False,
    ):
        """Transform all four legs and apply any major symmetrisation in Mandel coordinates.

        ``opt_in`` is the user opt-in of ``native_tensor.selected_path``."""
        C_M = ti.cast(self.C_voigt_tensorial_to_mandel(C_V), C_V.element_type())
        result = factor * native_tensor.tensor4_transform_mandel(C_M, A, opt_in)
        if ti.static(symmetrise):
            result = 0.5 * (result + result.transpose())
        return self.C_mandel_to_voigt_tensorial(result)

    @ti.func
    def rotate_tangent_selected_path(self, C_V, Q, opt_in: ti.template() = False):
        """Rotate a raw Voigt tangent; the engine Mandel transform when it is selected.

        ``opt_in`` selects the engine transform on any backend that provides it (see
        ``native_tensor.selected_path``)."""
        if ti.static(native_tensor.selected_path(C_V.element_type(), "mandel", opt_in) == "native"):
            return self.transform_tangent_voigt_tensorial(C_V, Q, 1.0, False, opt_in)
        return self.rotate_tangent_voigt_tensorial(C_V, Q)

    @ti.func
    def push_spatial_c_to_material_C_selected_path(self, C_V, F, opt_in: ti.template() = False):
        """Pull a spatial tangent back to the material frame; ``opt_in`` as in
        :meth:`rotate_tangent_selected_path`."""
        if ti.static(native_tensor.selected_path(C_V.element_type(), "mandel", opt_in) == "native"):
            if ti.static(native_inverse3.use_native(F)):
                Finv, J, _status = native_inverse3.native_inverse3_det(F)
                return self.transform_tangent_voigt_tensorial(C_V, Finv, J, True, opt_in)
            return self.transform_tangent_voigt_tensorial(
                C_V, F.inverse(), F.determinant(), True, opt_in
            )
        # The reference applies J before T C Tᵀ. Calling it directly keeps bit-identical results.
        return self.push_spatial_c_to_material_C(C_V, F)

    @ti.func
    def C_voigt_tensorial_to_mandel(self, CV):
        # C_M = P C_V P^{-1}
        return self.scale_left_right_diag(CV, self.P_diag(), self.Pinv_diag())

    @ti.func
    def C_mandel_to_voigt_tensorial(self, CM):
        # C_V = P^{-1} C_M P
        return self.scale_left_right_diag(CM, self.Pinv_diag(), self.P_diag())

    @ti.func
    def kinematics_and_rotation(self, dUdt, dN_dxyz, dt):
        L = dUdt.transpose() @ dN_dxyz  # ∇_x v
        D = self.sym(L)

        dR = self.hw_deltaR_from_L(L, dt)
        R_half = self.hw_halfstep_R(L, dt)

        return L, D, dR, R_half

    @ti.func
    def hw_increment(self, F_n, F):
        """Midpoint increment of a step from ``F_n`` to ``F``: ``(H, E, R, A_inv, Fm_inv)``.

        ``H = (F - F_n) F_m^-1`` with ``F_m = (F_n + F) / 2`` is ``dt`` times the midpoint
        velocity gradient, ``E = sym H`` the strain increment (``dt`` times the unrotated
        midpoint rate the law receives), and ``R = A^-1 (I + skew(H) / 4)``,
        ``A = I - skew(H) / 4``, the half-step rotation of ``hw_halfstep_R``. ``A_inv`` and
        ``Fm_inv`` are returned for ``hw_pk1_direction``.
        """
        I3 = self.get_I3()
        Fm_inv = (0.5 * (F_n + F)).inverse()
        H = (F - F_n) @ Fm_inv
        Om = self.skew(H)
        A_inv = (I3 - 0.25 * Om).inverse()
        R = A_inv @ (I3 + 0.25 * Om)
        return H, self.sym(H), R, A_inv, Fm_inv

    @ti.func
    def hw_pk1_direction(
        self,
        dF,
        F_inv,
        J,
        H,
        R,
        A_inv,
        Fm_inv,
        sigma_n_mid,
        eig_inc_mid,
        sigma_end,
        dsig_dsig_n,
        dsig_dstrain,
    ):
        """Directional derivative ``dP`` of the corotational PK1 stress along ``dF``.

        Differentiates the whole step map at fixed ``F_n`` and accepted state:
        ``sigma_mid = U(sigma_n_mid, E - eig_inc_mid)`` with ``sigma_n_mid = R sigma_n R^T``,
        ``sigma_end = R sigma_mid R^T``, ``P = J sigma_end F^-T``, and ``H``, ``R``, ``A_inv``,
        ``Fm_inv`` from ``hw_increment``. ``eig_inc_mid = R X R^T`` is the eigenstrain increment
        in the midpoint frame, ``X`` fixed in the start frame (zero without an eigenstrain; an
        isotropic one has no derivative and drops out). ``dsig_dsig_n`` and ``dsig_dstrain`` are
        the 6x6 tensorial-Voigt Jacobians of the mid-frame update ``U`` in its carried stress and
        strain increment. The midpoint gradient and both half-step rotations vary with ``dF``,
        so the result holds the initial-stress stiffness as well; nothing is added to it at
        assembly.
        """
        I3 = self.get_I3()
        RT = R.transpose()
        dH = (I3 - 0.5 * H) @ dF @ Fm_inv
        dE = self.sym(dH)
        # w = dR R^T is skew, and d(R X R^T) = w (R X R^T) - (R X R^T) w for fixed X.
        w = A_inv @ (0.25 * self.skew(dH)) @ (I3 + R) @ RT
        dsigma_n_mid = w @ sigma_n_mid - sigma_n_mid @ w
        dE_mech = dE - (w @ eig_inc_mid - eig_inc_mid @ w)

        dsigma_mid = self.from_voigt_tensorial_2nd(
            dsig_dsig_n @ self.to_voigt_tensorial_2nd(dsigma_n_mid)
            + dsig_dstrain @ self.to_voigt_tensorial_2nd(dE_mech)
        )
        dsigma_end = w @ sigma_end - sigma_end @ w + R @ dsigma_mid @ RT

        F_invT = F_inv.transpose()
        P = J * sigma_end @ F_invT
        return (
            J * (dsigma_end + (F_inv @ dF).trace() * sigma_end) @ F_invT
            - P @ dF.transpose() @ F_invT
        )

    @ti.func
    def stress_to_voigt_MID(self, sigma_n_spatial_voigt, D_spatial, R_half):
        """Start-of-step stress and rate in the midpoint frame, for the local update.

        ``sigma_n`` (end frame of the last converged step) is rotated by ``R_half`` (n -> mid);
        ``update_stress_voigt_from_MID`` rotates the result by ``R_half`` again, so the carry is
        the full incremental rotation ``R_half^2`` and stays objective. ``D_spatial`` is
        ``sym(grad_x v)`` on the midpoint configuration, which is already the midpoint-frame
        rate, so it is returned unrotated and the update is
        ``sigma_{n+1} = R_half (R_half sigma_n R_half^T + C : D dt) R_half^T``, second order in
        the step. Rotating ``D`` by ``R_half`` as well would put the increment half a step ahead
        of the carried stress and make every path whose spin and stretch do not commute first
        order. A material frame handed to the law next to this rate must be the midpoint one,
        ``R_half Q_n``. see lesson L20261114-0qf7
        """
        sigma_n_spatial = self.from_voigt_tensorial_2nd(sigma_n_spatial_voigt)
        sigma_mid_n = R_half @ sigma_n_spatial @ R_half.transpose()

        Dv = self.to_voigt_tensorial_2nd(D_spatial)
        sigv_prev = self.to_voigt_tensorial_2nd(sigma_mid_n)
        return sigv_prev, Dv

    @ti.func
    def update_stress_voigt_from_MID(self, sigv_mid_np1, R_half):
        sigma_mid_np1 = self.from_voigt_tensorial_2nd(sigv_mid_np1)
        sigma_end_np1 = R_half @ sigma_mid_np1 @ R_half.transpose()
        sigv_final_voigt = self.to_voigt_tensorial_2nd(sigma_end_np1)
        return sigv_final_voigt

    @ti.func
    def update_Cep_from_MID(self, Cep_mid_voigt, R_half):
        """Rotate the midpoint-frame tangent of the local update to the end frame (all four legs).

        The caller pushes the result with the end-of-step ``F``. Both legs of the strain side
        are rotated, not only the stress side: ``sym(dF F_mid^-1)`` differs from the end-frame
        rate ``sym(dF F^-1)`` by about one half-step rotation, which this accounts for to
        leading order. The displacement derivative of ``R_half`` itself is omitted.
        """
        Cep_v_end = self.rotate_tangent_voigt_tensorial(Cep_mid_voigt, R_half)
        return Cep_v_end

    @ti.func
    def spatial_to_PK2(self, sigma_spatial, F):
        Finv = F * 0
        J = F[0, 0] * 0
        if ti.static(native_inverse3.use_native(F)):
            Finv, J, _status = native_inverse3.native_inverse3_det(F)
        else:
            J = F.determinant()
            Finv = F.inverse()
        return J * (Finv @ sigma_spatial @ Finv.transpose())

    @ti.func
    def push_spatial_c_to_material_C(self, C_spatial_6, F):
        """Push a spatial tangent (tensorial Voigt) to the material tangent conjugate to PK2.

        C_IJKL = J Finv_Ii Finv_Jj c_ijkl Finv_Kk Finv_Ll, built as C = J T c T^T with
        T[A,a] = E_A : (Finv E_a Finv^T) in the orthonormal Mandel basis, so T = I at F = I
        (the unnormalised Voigt basis would double-count shear). The result is symmetrised,
        which spoils asymmetric tangents (e.g. Jaumann-rate GTN) in Newton-Krylov.
        """
        Finv = F * 0
        J = F[0, 0] * 0
        if ti.static(native_inverse3.use_native(F)):
            Finv, J, _status = native_inverse3.native_inverse3_det(F)
        else:
            Finv = F.inverse()
            J = F.determinant()
        C_M = self.C_voigt_tensorial_to_mandel(C_spatial_6)
        # Mandel push operator; the pushed bases depend only on a and are hoisted out of the A-loop.
        pushed = ti.static([Finv @ self.mandel_basis(a) @ Finv.transpose() for a in range(6)])
        T = self.mat6x6(0.0)
        for A in ti.static(range(6)):
            EA = self.mandel_basis(A)
            for a in ti.static(range(6)):
                s = 0.0
                for ii, jj in ti.static(ti.ndrange(3, 3)):
                    s += EA[ii, jj] * pushed[a][ii, jj]
                T[A, a] = s
        C_M_mat = J * T @ C_M @ T.transpose()
        C_M_mat = 0.5 * (C_M_mat + C_M_mat.transpose())
        return self.C_mandel_to_voigt_tensorial(C_M_mat)

    @ti.func
    def pullback_stress_modulus(self, S, F, symmetric: ti.template()):
        """Fixed-sigma part of dS/dE for S = J F^-1 sigma F^-T, as a tensorial-Voigt 6x6 (dS_v = C dE_v).

        dS = S (C^-1 : dE) - C^-1 dE S - S dE C^-1 with C = F^T F: the variation of the PK2
        pull-back at fixed Cauchy stress along a stretch dE (#929). The skew part of F^T dF pairs
        with the stress-rotation spin term (#333) and is left out. ``symmetric=True`` replaces
        S (C^-1 : dE) by its major-symmetric part (S (C^-1 : dE) + C^-1 (S : dE)) / 2, so M C
        stays symmetric (CG-safe). Derivation: docs/apps/tifem/workflows/fem-demos.md.
        """
        Finv = F.inverse()
        Cinv = Finv @ Finv.transpose()
        Cs = self.mat6x6(0.0)
        for b in ti.static(range(6)):
            # Unscaled tensorial-Voigt basis tensor of slot b (both shear entries set).
            i, j = ti.static(_VOIGT_PAIRS[b])
            dE = ti.Matrix.zero(self.float_ti, 3, 3)
            dE[i, j] = 1.0
            dE[j, i] = 1.0
            cinv_dE = Cinv[i, j]
            s_dE = S[i, j]
            if ti.static(i != j):
                cinv_dE = cinv_dE + Cinv[j, i]
                s_dE = s_dE + S[j, i]
            dS = -(Cinv @ dE @ S) - (S @ dE @ Cinv)
            if ti.static(symmetric):
                dS += 0.5 * (S * cinv_dE + Cinv * s_dE)
            else:
                dS += S * cinv_dE
            for a in ti.static(range(6)):
                p, q = ti.static(_VOIGT_PAIRS[a])
                Cs[a, b] = dS[p, q]
        return Cs

    @ti.func
    def apply_A_PK1(
        self,
        Cep_spatial_voigt,  # 6x6 tensorial Voigt, rotated to end frame
        sigma_spatial,  # 3x3 Cauchy at n+1 (end frame)
        F,  # 3x3 at n+1
        dF,
    ):  # 3x3 virtual gradient in reference frame
        """Return δP for a virtual δF (reference frame) in TL/PK1 form, using the spatial tangent c.

        δP = J [c : sym(δF F⁻¹) + σ tr(sym(δF F⁻¹))] F⁻ᵀ − τ F⁻ᵀ δFᵀ F⁻ᵀ, τ = Jσ.
        Element stiffness: K_ab += ∇_X N_a : δP(e_k ⊗ ∇_X N_b) w0.
        """
        Finv = F * 0
        FinvT = F * 0
        J = F[0, 0] * 0
        if ti.static(native_inverse3.use_native(F)):
            Finv, J, _status = native_inverse3.native_inverse3_det(F)
            FinvT = Finv.transpose()
        else:
            Finv = F.inverse()
            FinvT = Finv.transpose()
            J = F.determinant()
        tau = J * sigma_spatial

        X = dF @ Finv
        d_sym = 0.5 * (X + X.transpose())

        # δσ = c : d_sym on flat Voigt vectors; nested lists would compile in O(n^4).
        d_sym_v = self.vec6(
            [
                d_sym[0, 0],
                d_sym[1, 1],
                d_sym[2, 2],
                d_sym[0, 1],
                d_sym[0, 2],
                d_sym[1, 2],
            ]
        )

        dsig_v = Cep_spatial_voigt @ d_sym_v

        dsig = self.from_voigt_tensorial_2nd(dsig_v)

        tr_d = d_sym[0, 0] + d_sym[1, 1] + d_sym[2, 2]
        dsig += sigma_spatial * tr_d

        mat_part = (J * dsig) @ FinvT

        geo_part = -(tau @ FinvT) @ (dF.transpose() @ FinvT)

        return mat_part + geo_part
