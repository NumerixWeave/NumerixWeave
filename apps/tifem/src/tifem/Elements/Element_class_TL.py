"""Continuum element wrapper over a reference element: ``Element``.

Provides Gauss-point kinematics (F, C, E, B, B_NL, G) and the ``Domain_*`` per-Gauss-point
integrands. Strains use tensorial Voigt [xx, yy, zz, xy, xz, yz]; IS_ENG = 0.5 (tensorial)
or 1.0 (engineering) scales the shear rows of B.
"""

import logging

import numpy as np
import taichi as ti
import taichi.math as tm

from ticonstit.utils import native_inverse3
from tifem.utils.math_utils import swap_indices

logger = logging.getLogger(__name__)


@ti.data_oriented
class Element:
    """Element kinematics and integrands built on a reference element ``RefE`` (HEX8/HEX20/Tet4/Tet10)."""

    def __init__(self, RefE, IS_ENG="Tensorial"):
        if IS_ENG == "Tensorial":
            self.IS_ENG = 0.5
        else:
            self.IS_ENG = 1.0
        self.RefE = RefE
        self.get_dN = RefE.get_dN
        self.float_ti = RefE.float_ti
        self.d = RefE.d
        self.nGP = RefE.nGP
        self.nverts = RefE.nverts
        self.ndof = RefE.nverts * RefE.d
        if self.nverts == 20:
            self.nGP_full = RefE.nGP_Full
            self.GPs_Full = RefE.GPs_Full
        self.verts = RefE.verts
        self.GPs = RefE.GPs
        self.Nodal_contrib = RefE.Nodal_contrib
        self.dN = RefE.dN  # nverts,d
        self.SF = RefE.ShapeFunction
        # Precomputed shape-function tables at the Gauss points.
        self.SF_at_GP = RefE.SF_at_GP
        self.dN_at_GP = RefE.dN_at_GP
        self.N_qp = RefE.N_qp
        self.dN_qp = RefE.dN_qp

        # Voigt double-contraction metric diag(1,1,1,2,2,2) for sigma:eps under tensorial Voigt
        # storage; kept as numpy and materialised in _fill_Gvoigt, since a bare ti.Matrix literal
        # fails without a live Taichi runtime (e.g. a mocked manager).
        self._Gvoigt_np = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
            ],
            dtype=np.float64,
        )
        self._Gvoigt_type = ti.types.matrix(6, 6, self.float_ti)
        self._fill_Gvoigt()

        self.Voigt = ti.types.vector(6, self.float_ti)
        self.mat3x3 = ti.types.matrix(3, 3, self.float_ti)
        self.mat2x2 = ti.types.matrix(2, 2, self.float_ti)
        self.mat2x3 = ti.types.matrix(2, 3, self.float_ti)
        self.vecVars = ti.types.vector(6, self.float_ti)
        self.Nvec = ti.types.vector(self.nverts, self.float_ti)  # per-node scalars
        self.NvecU = ti.types.vector(self.d * self.nverts, self.float_ti)
        self.N3vec = ti.types.matrix(self.nverts, 3, self.float_ti)
        self.N2vec = ti.types.matrix(self.nverts, 2, self.float_ti)
        self.Btype = ti.types.matrix(6, self.nverts * self.d, self.float_ti)
        # K_geo = int G^T S_hat G dV0 with G (9, 3*nverts); see get_G.
        self.Gtype = ti.types.matrix(9, self.nverts * self.d, self.float_ti)
        self.Ktype = ti.types.matrix(self.nverts * self.d, self.nverts * self.d, self.float_ti)
        self.MassMech = ti.types.matrix(self.nverts * self.d, self.nverts * self.d, self.float_ti)
        self.MassT = ti.types.matrix(self.nverts, self.nverts, self.float_ti)
        self.GPvars = ti.types.vector(self.nGP, self.float_ti)
        self.GPxyz = ti.types.matrix(self.nGP, 3, self.float_ti)

        # GPU-safe det(F) <= 0 counter, read on the host (print() is silent on CUDA/Metal).
        self._detF_inv_count = ti.field(ti.i32, ())

    def _fill_Gvoigt(self):
        """Materialise ``_Gvoigt`` from ``_Gvoigt_np``; separate from ``__init__`` so construction needs no Taichi runtime."""
        self._Gvoigt = self._Gvoigt_type(self._Gvoigt_np)

    def reset_detF_warnings(self):
        """Reset the element-inversion counter to 0 before a kernel launch."""
        self._detF_inv_count[None] = 0

    def check_detF_warnings(self) -> int:
        """Return (and log a warning for) the number of det(F) <= 0 events since the last reset."""
        count = int(self._detF_inv_count[None])
        if count > 0:
            logger.warning(
                "det(F) <= 0 detected at %d Gauss point(s) — element inversion occurred",
                count,
            )
        return count

    @ti.func
    def val_at_GP(self, GPi, Nodal_values):
        """Interpolate nodal values (nverts, d) to Gauss point ``GPi``."""
        SFs = self.SF_at_GP(GPi)
        return SFs @ Nodal_values  # [nverts,1]@[nverts,d] = [1,d]

    @ti.func
    def valGrad_at_GP(self, GPi, Nodes_xyz, Nodal_values):
        """Gradient (3, d) of nodal values at Gauss point ``GPi``, w.r.t. the coordinates ``Nodes_xyz``."""
        _J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        return dN_dxyz.transpose() @ Nodal_values  # [3,nverts]@[nverts,d] = [3,d]

    @ti.func
    def get_GPxyz(self, Nodes_xyz):
        """Gauss-point coordinates (nGP, 3) from nodal coordinates (nverts, 3)."""
        GPxyz = self.GPxyz(0.0)
        for GPi in ti.static(range(self.nGP)):
            SF = self.SF_at_GP(GPi)
            GPxyz[GPi, :] = SF @ Nodes_xyz
        return GPxyz

    @ti.func
    def Jacobian_mat(self, GPi, Nodes_xyz):
        """Return J = dx/dxi (3, 3) and dN/dx (nverts, 3) at Gauss point ``GPi``."""
        SF_diff = self.dN_at_GP(GPi)  # nverts,3
        J = Nodes_xyz.transpose() @ SF_diff  # [3,20]@[20,3] = [3,3]
        Jinv = J * 0
        if ti.static(native_inverse3.use_native(J)):
            # Singular J: NaN inverse (engine capabilities >= 45) or J.inverse()'s inf/NaN.
            Jinv = native_inverse3.native_inverse3(J)
        else:
            Jinv = J.inverse()
        dN_dxyz = SF_diff @ Jinv
        return J, dN_dxyz  # J->[dim,dim] dN_dxyz->[nverts,,dim]

    @ti.func
    def get_DefGrad(self, GPi, Nodes_xyz, U):
        """Deformation gradient F = I + dU/dX at Gauss point ``GPi``.

        Returns ``(detJ, dN_dX, F, detF)``; detJ is the reference volume factor. A
        ``detF <= 0`` increments ``_detF_inv_count`` (see ``check_detF_warnings``).
        """
        J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        F = U.transpose() @ dN_dxyz + tm.eye(3)
        detF = F.determinant()
        if detF <= 0.0:
            ti.atomic_add(self._detF_inv_count[None], 1)
        return J.determinant(), dN_dxyz, F, detF

    @ti.func
    def count_nonpositive_detF(self, detF):
        """The ``detF <= 0`` count of ``get_DefGrad``, for a caller that forms F itself."""
        if detF <= self.float_ti(0.0):
            ti.atomic_add(self._detF_inv_count[None], 1)

    @ti.func
    def get_C(self, GPi, Nodes_xyz, U):
        """Right Cauchy-Green tensor C = F^T F; returns ``(C, F, detJ)``."""
        Jdet, _dN_dxyz, F, _detF = self.get_DefGrad(GPi, Nodes_xyz, U)
        C = F.transpose() @ F
        return C, F, Jdet

    @ti.func
    def get_Metric(self, F):
        C = F.transpose() @ F
        GCOV = self.to_voigt(C)
        GCNT = self.to_voigt(C.inv())
        Jac = F.determinant()
        return GCOV, GCNT, Jac

    @ti.func
    def to_voigt(self, mat):
        """Symmetric 3x3 tensor to Voigt [xx, yy, zz, xy, xz, yz] (same as ``tifem.utils.math_utils``)."""
        return ti.Vector(
            [mat[0, 0], mat[1, 1], mat[2, 2], mat[0, 1], mat[0, 2], mat[1, 2]],
            self.float_ti,
        )

    @ti.func
    def from_voigt(self, vec):
        """Convert a Voigt vector back to a symmetric 3x3 tensor."""
        return ti.Matrix(
            [
                [vec[0], vec[3], vec[4]],
                [vec[3], vec[1], vec[5]],
                [vec[4], vec[5], vec[2]],
            ],
            self.float_ti,
        )

    @ti.func
    def get_E(self, GPi, Nodes_xyz, U):
        """Green-Lagrange strain in Voigt form (tensorial shear); returns ``(E, F, detJ)``."""
        C, F, Jdet = self.get_C(GPi, Nodes_xyz, U)
        Evoigt = (1.0 / 2.0) * ti.Vector(
            [C[0, 0] - 1.0, C[1, 1] - 1.0, C[2, 2] - 1.0, C[0, 1], C[0, 2], C[1, 2]]
        )
        return Evoigt, F, Jdet

    @ti.func
    def green_strain_from_F(self, F):
        E = 0.5 * (F.transpose() @ F - tm.eye(3))
        Evoigt = ti.Vector([E[0, 0], E[1, 1], E[2, 2], E[0, 1], E[0, 2], E[1, 2]])

        return Evoigt

    @ti.func
    def get_Edot(self, GPi, Nodes_xyz, U1, U2, dt):
        """Green-Lagrange strain rate from U1 (t) and U2 (t + dt), Voigt form.

        Returns ``(Edot, F, Fdot, detJ)`` with Fdot = (U2 - U1)^T dN/dX / dt and Edot = sym(F^T Fdot).
        """
        Jdet, dN_dxyz, F, _detF = self.get_DefGrad(GPi, Nodes_xyz, U1)
        FD = (U2 - U1).transpose() @ dN_dxyz / dt
        Dmat = F.transpose() @ FD
        Edot = ti.Vector(
            [
                Dmat[0, 0],
                Dmat[1, 1],
                Dmat[2, 2],
                0.5 * (Dmat[0, 1] + Dmat[1, 0]),
                0.5 * (Dmat[0, 2] + Dmat[2, 0]),
                0.5 * (Dmat[1, 2] + Dmat[2, 1]),
            ]
        )
        return Edot, F, FD, Jdet

    @ti.func
    def get_B(self, GPi, Nodes_xyz):
        """Linear strain-displacement matrix B (6, 3*nverts) w.r.t. ``Nodes_xyz``; shear rows scaled by IS_ENG."""
        _J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        return self.get_B_from_grad(dN_dxyz)

    @ti.func
    def get_B_from_grad(self, dN_dxyz):
        """B (6, 3*nverts) from given shape-function gradients (nverts, 3), e.g. element mean gradients."""
        B = self.Btype(0.0)
        for i in ti.static(range(self.nverts)):
            col_u = 3 * i
            col_v = 3 * i + 1
            col_w = 3 * i + 2
            dN_dx = dN_dxyz[i, 0]
            dN_dy = dN_dxyz[i, 1]
            dN_dz = dN_dxyz[i, 2]

            B[0, col_u] = dN_dx
            B[1, col_v] = dN_dy
            B[2, col_w] = dN_dz
            # Shear rows: IS_ENG * (du_i/dx_j + du_j/dx_i).
            B[3, col_u] = self.IS_ENG * dN_dy
            B[3, col_v] = self.IS_ENG * dN_dx
            B[4, col_w] = self.IS_ENG * dN_dx
            B[4, col_u] = self.IS_ENG * dN_dz
            B[5, col_v] = self.IS_ENG * dN_dz
            B[5, col_w] = self.IS_ENG * dN_dy
        return B  # [6x3nverts]

    @ti.func
    def get_BNL(self, GPi, Nodes_xyz, U):
        """Nonlinear strain-displacement matrix B_NL (6, 3*nverts) for E_NL = 1/2 grad(u)^T grad(u).

        ``U`` is the nodal displacement matrix (nverts, 3); shear rows are scaled by IS_ENG.
        """
        _J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        return self.get_BNL_from_grad(dN_dxyz, U)

    @ti.func
    def get_BNL_from_grad(self, dN_dxyz, U):
        """B_NL (6, 3*nverts) from given gradients (nverts, 3) and nodal displacements U (nverts, 3)."""
        BNL = self.Btype(0.0)
        disp_grad = U.transpose() @ dN_dxyz

        for i in ti.static(range(self.nverts)):
            col_u = 3 * i
            col_v = 3 * i + 1
            col_w = 3 * i + 2
            dN_dx = dN_dxyz[i, 0]
            dN_dy = dN_dxyz[i, 1]
            dN_dz = dN_dxyz[i, 2]

            # Normal rows: disp_grad[:, k] * dN/dx_k.
            BNL[0, col_u] = disp_grad[0, 0] * dN_dx
            BNL[0, col_v] = disp_grad[1, 0] * dN_dx
            BNL[0, col_w] = disp_grad[2, 0] * dN_dx

            BNL[1, col_u] = disp_grad[0, 1] * dN_dy
            BNL[1, col_v] = disp_grad[1, 1] * dN_dy
            BNL[1, col_w] = disp_grad[2, 1] * dN_dy

            BNL[2, col_u] = disp_grad[0, 2] * dN_dz
            BNL[2, col_v] = disp_grad[1, 2] * dN_dz
            BNL[2, col_w] = disp_grad[2, 2] * dN_dz

            # Shear rows, scaled by IS_ENG.
            BNL[3, col_u] = self.IS_ENG * (disp_grad[0, 0] * dN_dy + disp_grad[0, 1] * dN_dx)
            BNL[3, col_v] = self.IS_ENG * (disp_grad[1, 0] * dN_dy + disp_grad[1, 1] * dN_dx)
            BNL[3, col_w] = self.IS_ENG * (disp_grad[2, 0] * dN_dy + disp_grad[2, 1] * dN_dx)

            BNL[4, col_u] = self.IS_ENG * (disp_grad[0, 0] * dN_dz + disp_grad[0, 2] * dN_dx)
            BNL[4, col_v] = self.IS_ENG * (disp_grad[1, 0] * dN_dz + disp_grad[1, 2] * dN_dx)
            BNL[4, col_w] = self.IS_ENG * (disp_grad[2, 0] * dN_dz + disp_grad[2, 2] * dN_dx)

            BNL[5, col_u] = self.IS_ENG * (disp_grad[0, 1] * dN_dz + disp_grad[0, 2] * dN_dy)
            BNL[5, col_v] = self.IS_ENG * (disp_grad[1, 1] * dN_dz + disp_grad[1, 2] * dN_dy)
            BNL[5, col_w] = self.IS_ENG * (disp_grad[2, 1] * dN_dz + disp_grad[2, 2] * dN_dy)

        return BNL  # [6x3nverts]

    @ti.func
    def get_G(self, GPi, Nodes_xyz):
        """Geometric-gradient operator G (9, 3*nverts) for K_geo = int G^T S_hat G dV0.

        Built from reference dN/dX; rows 3a..3a+2 hold (dN_i/dX, dN_i/dY, dN_i/dZ) in the column
        of dof component a of node i (same dof order as ``get_B``). With S_hat = diag(S, S, S)
        built by the caller from the 3x3 PK2 stress,
        K_geo[3i+a, 3j+b] = delta_ab dN_i/dX^T S dN_j/dX.
        """
        _J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        return self.get_G_from_grad(dN_dxyz)

    @ti.func
    def get_G_from_grad(self, dN_dxyz):
        """G (9, 3*nverts) from given shape-function gradients (nverts, 3)."""
        G = self.Gtype(0.0)
        for i in ti.static(range(self.nverts)):
            col_u = 3 * i
            col_v = 3 * i + 1
            col_w = 3 * i + 2
            dN_dx = dN_dxyz[i, 0]
            dN_dy = dN_dxyz[i, 1]
            dN_dz = dN_dxyz[i, 2]

            G[0, col_u] = dN_dx
            G[1, col_u] = dN_dy
            G[2, col_u] = dN_dz
            G[3, col_v] = dN_dx
            G[4, col_v] = dN_dy
            G[5, col_v] = dN_dz
            G[6, col_w] = dN_dx
            G[7, col_w] = dN_dy
            G[8, col_w] = dN_dz
        return G  # [9x3nverts]

    @ti.func
    def get_small_strain(self, GPi, Nodes_xyz, U):
        # Strain w.r.t. the reference configuration (pass dU to get an increment).
        B = self.get_B(GPi, Nodes_xyz)
        dUverts = self.NvecU(0.0)
        for nod in ti.static(range(self.nverts)):
            dUverts[nod * self.d] += U[nod, 0]
            dUverts[nod * self.d + 1] += U[nod, 1]
            dUverts[nod * self.d + 2] += U[nod, 2]
        return B, B @ dUverts

    @ti.func
    def get_small_strain_inc(self, GPi, Nodes_xyz, U, dU):
        # Strain increment dU w.r.t. the updated configuration Nodes_xyz + U.
        B = self.get_B(GPi, Nodes_xyz + U)
        dUverts = self.NvecU(0.0)

        for nod in ti.static(range(self.nverts)):
            dUverts[nod * self.d] += dU[nod, 0]
            dUverts[nod * self.d + 1] += dU[nod, 1]
            dUverts[nod * self.d + 2] += dU[nod, 2]
        return B @ dUverts

    @ti.func
    def get_Edot_dev(self, G_cov, G_cnt, Edot):
        """Equivalent deviatoric strain rate sqrt(2/3 Edot_dev : Edot_dev) using the metric tensors (Voigt)."""
        hyd3 = (Edot.dot(G_cnt) + Edot[3:].dot(G_cnt[3:])) / 3.0  # Edot_ij g^ij
        SEVCO = Edot - (hyd3) * G_cov
        SEVCN = swap_indices(SEVCO, G_cnt)
        Edot_dev = ti.sqrt(ti.abs((2.0 / 3.0) * (SEVCO.dot(SEVCN) + SEVCO[3:].dot(SEVCN[3:]))))
        return Edot_dev

    """
    Function Names:
        - Functions starting with Domain_ are used to compute the integrals over the domain of the element
        - Functions starting with Face_ are used to compute the integrals over the faces of the element (not implemented yet)
        - Functions starting with Edge_ are used to compute the integrals over the edges of the element (not implemented yet)

    List of Functions:

        - Domain_Scalar - computes the integral of the shape functions times a  scalar in the GPs
        - Domain_SF_Scalar - computes the integral of the shape functions times a  scalar in the GPs
        - Domain_SF_Vec - computes the integral of the shape functions times a  vector in the GPs
        - Domain_Grad_Vec - computes the integral of the grad ofa vector in the GPs
        - Domain_B_Tensor_voigt - computes the integral of the Bmatrix times a vector in the GPs
        - Domain_B_Tensor_B - computes the integral of the Bmatrix times a tensor times B already at the gauss points
        - Domain_grad_scalar_grad - computes the integral of the SF gradient times a nodal scalar times the SF gradient
        - Domain_SF_Scalar_SF - computes the integral of the shape functions times a scalar(at GPs) times SF
        - Domain_SF_Tensor_SF - computes the integral of the shape functions times a tensor(at GPs) times SF


    """

    @ti.func
    def Domain_Scalar(self, GPi, scalar_val, Jdet):
        """Interpolated scalar times detJ * w at Gauss point ``GPi`` (one GP's contribution)."""
        GPval = self.val_at_GP(GPi, scalar_val)

        return GPval * Jdet * self.GPs[GPi][3]

    @ti.func
    def Domain_SF_Scalar(self, GPi, scalar_val, Jdet):
        """N_m * (interpolated nodal scalar) * detJ * w at Gauss point ``GPi``; shape (nverts,)."""
        SFs = self.SF_at_GP(GPi)
        GPval = SFs @ scalar_val
        return SFs * GPval * Jdet * self.GPs[GPi][3]

    @ti.func
    def Domain_SF_GScalar(self, GPi, GPval, Jdet):
        """N_m * (Gauss-point scalar) * detJ * w at Gauss point ``GPi``; shape (nverts,)."""
        SFs = self.SF_at_GP(GPi)
        return SFs * GPval * Jdet * self.GPs[GPi][3]

    @ti.func
    def Domain_SF_Vec(self, GPi, Vec_val, Jdet):
        """N_m ⊗ (interpolated nodal vector) * detJ * w at Gauss point ``GPi``; shape (nverts, vecsize)."""
        SFs = self.SF_at_GP(GPi)
        GPvec = SFs @ Vec_val
        return SFs.outer_product(GPvec) * Jdet * self.GPs[GPi][3]

    @ti.func
    def Domain_Grad_GVec(self, GPi, GPvec, Nodes_xyz):
        """dN/dx @ (Gauss-point gradient vector) * detJ * w at Gauss point ``GPi``."""
        J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        return dN_dxyz @ GPvec * J.determinant() * self.GPs[GPi][3]

    @ti.func
    def Domain_Grad_Vec(self, GPi, Vec_val, Nodes_xyz):
        """Gradient of a nodal vector field times detJ * w at Gauss point ``GPi``."""
        J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        GP_grad = dN_dxyz.transpose() @ Vec_val

        return GP_grad * J.determinant() * self.GPs[GPi][3]

    @ti.func
    def Domain_B_Tensor_voigt(self, GPi, B, Tvoigt, Jdet):
        """Residual contribution B^T G sigma_v detJ w for tensorial-Voigt stress.

        G = diag(1,1,1,2,2,2) (``_Gvoigt``); without it the shear terms are underweighted by 2.
        """
        return B.transpose() @ (self._Gvoigt @ Tvoigt) * Jdet * self.GPs[GPi][3]

    @ti.func
    def Volume_B_Tensor_voigt(self, B, Tvoigt, vol):
        """Residual contribution B^T G sigma_v vol over a given volume (no quadrature weight applied)."""
        return B.transpose() @ (self._Gvoigt @ Tvoigt) * vol

    @ti.func
    def Domain_B_Tensor_B(self, GPi, B, Tvoigt, Jdet):
        """Stiffness contribution B^T D B detJ w for a Voigt tangent ``Tvoigt`` at Gauss point ``GPi``."""
        return B.transpose() @ (Tvoigt @ B) * Jdet * self.GPs[GPi][3]

    @ti.func
    def Domain_grad_scalar_grad(self, GPi, scalar_val, Nodes_xyz):
        """dN/dx dN/dx^T * (interpolated nodal scalar) * detJ * w, e.g. a thermal conductivity matrix."""
        GPval = self.val_at_GP(GPi, scalar_val)
        J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        return dN_dxyz @ dN_dxyz.transpose() * GPval * J.determinant() * self.GPs[GPi][3]

    @ti.func
    def Domain_grad_Gscalar_grad(self, GPi, GPval, Nodes_xyz):
        """dN/dx dN/dx^T * (Gauss-point scalar) * detJ * w, e.g. a thermal conductivity matrix."""
        J, dN_dxyz = self.Jacobian_mat(GPi, Nodes_xyz)
        return dN_dxyz @ dN_dxyz.transpose() * GPval * J.determinant() * self.GPs[GPi][3]

    @ti.func
    def Domain_SF_Scalar_SF(self, GPi, scalar_val, Jdet):
        """N ⊗ N * (interpolated nodal scalar) * detJ * w, e.g. a mass matrix."""
        SF = self.SF_at_GP(GPi)
        GPval = SF @ scalar_val
        return SF.outer_product(SF) * GPval * Jdet * self.GPs[GPi][3]

    @ti.func
    def Domain_SF_GScalar_SF(self, GPi, GPval, Jdet):
        """N ⊗ N * (Gauss-point scalar) * detJ * w, e.g. a mass matrix."""
        SF = self.SF_at_GP(GPi)
        return SF.outer_product(SF) * GPval * Jdet * self.GPs[GPi][3]

    @ti.func
    def Domain_SF_Tensor_SF(self, GPi, GPTensor, Jdet):
        """Block matrix (d*nverts, d*nverts) with blocks N_i N_j * GPTensor at Gauss point ``GPi``."""
        Rtemp = self.Ktype(0.0)
        SF = self.SF_at_GP(GPi)
        for i_node in ti.static(range(self.nverts)):
            for j_node in ti.static(range(self.nverts)):
                ni_nj_factor = SF[i_node] * SF[j_node]
                for a_comp in ti.static(range(self.d)):
                    for b_comp in ti.static(range(self.d)):
                        row_idx = self.d * i_node + a_comp
                        col_idx = self.d * j_node + b_comp
                        Rtemp[row_idx, col_idx] = ni_nj_factor * GPTensor[a_comp, b_comp]

        return Rtemp
