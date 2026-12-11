"""3-D cohesive interface element bonding two solid faces: ``CohesiveInterface``.

Nodes 0..nface-1 are the bottom face, nface..2*nface-1 the top face (paired one-to-one),
3 DOF/node; the opening is delta = x_top - x_bot. The local frame and surface Jacobian
use the current midsurface (X + U), so rigid rotations give no traction. A
``ticonstit.Cohesive.CohesiveLaw`` is called inline in the force/stiffness kernels.

The tangent is kept in one of two forms, chosen at construction (``tangent=``):
``"assembled"`` (default) stores the dense element matrix ``Ktangent``; ``"matrix_free"``
stores one weighted 3x3 modulus per Gauss point and applies ``sum_gp N_a (D_gp (N_b u_b))``.
"""

import numpy as np
import taichi as ti

from ticonstit.Cohesive import CohesiveInput


@ti.data_oriented
class CohesiveInterface:
    """Full-3-D cohesive interface element (2*nface nodes, 3 DOF/node)."""

    TANGENT_FORMS = ("assembled", "matrix_free")

    def __init__(
        self, n_elements, face=None, law=None, rule=None, dtype=ti.f64, tangent="assembled"
    ):
        """Build the element over ``n_elements`` cohesive elements.

        Args:
            face: face provider (``FaceQuad8`` / ``FaceQuad4``); defaults to
                ``FaceQuad8(rule="newton_cotes")``, since nodal integration avoids the serendipity
                traction oscillation.
            law: ticonstit ``CohesiveLaw``; its ``@ti.func update`` is inlined in the kernels.
            rule: quadrature rule for the default face only; ignored when ``face`` is given.
            tangent: ``"assembled"`` allocates the dense ``Ktangent``
                (``(6*nface)**2`` scalars per element). ``"matrix_free"`` allocates
                ``tangent_gp`` instead (``9*nGP`` scalars per element); ``Ktangent`` and
                ``Calc_Element_Stiffness_Cohesive`` are then unavailable and raise.
        """
        if tangent not in self.TANGENT_FORMS:
            raise ValueError(
                f"CohesiveInterface tangent must be one of {self.TANGENT_FORMS}; got {tangent!r}."
            )
        if face is None:
            # Deferred import: default face provider.
            from tifem.Ref_elements.face_elements import FaceQuad8

            face = FaceQuad8(rule=(rule if rule is not None else "newton_cotes"))

        if law is None:
            raise ValueError(
                "CohesiveInterface requires a cohesive law object (ticonstit "
                "CohesiveLaw); none was supplied."
            )

        self.n_elements = int(n_elements)
        self.face = face
        self.law = law
        self.dtype = dtype
        self.matrix_free_tangent = tangent == "matrix_free"

        self.nface = int(face.nverts)
        self.nnodes = 2 * self.nface
        self.ndof = 3
        self.nGP = int(face.nGP)
        self.n_eldof = self.nnodes * self.ndof

        N_qp = np.zeros((self.nGP, self.nface), dtype=np.float64)
        dN_qp = np.zeros((self.nGP, self.nface, 2), dtype=np.float64)
        gp_w = np.asarray(face.GP_weights, dtype=np.float64).reshape(self.nGP)
        for g, (xi, eta) in enumerate(face.GP_coords):
            N_qp[g, :] = np.asarray(face.ShapeFunction(xi, eta)).reshape(self.nface)
            dN_qp[g, :, :] = np.asarray(face.get_dN(xi, eta)).reshape(self.nface, 2)

        self.N_qp = ti.field(dtype=dtype, shape=(self.nGP, self.nface))
        self.dN_qp = ti.field(dtype=dtype, shape=(self.nGP, self.nface, 2))
        self.gp_w = ti.field(dtype=dtype, shape=(self.nGP,))
        self.N_qp.from_numpy(N_qp)
        self.dN_qp.from_numpy(dN_qp)
        self.gp_w.from_numpy(gp_w)

        # Committed (accepted-step) history, read by the force and tangent passes.
        self.max_delta = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        self.damage = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        # Trial history staged by the force pass, so line-search / JVP residual probes stay
        # idempotent; promoted only on an accepted step. see lesson L001
        self.max_delta_new = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))
        self.damage_new = ti.field(dtype=dtype, shape=(self.n_elements, self.nGP))

        self.f_elem = ti.Vector.field(3, dtype=dtype, shape=(self.n_elements, self.nnodes))

        # Exactly one tangent store exists; the other is None.
        self._Ktangent = None
        self.tangent_gp = None
        if self.matrix_free_tangent:
            # Symmetric global-frame modulus times (quadrature weight * surface Jacobian).
            self.tangent_gp = ti.Matrix.field(3, 3, dtype=dtype, shape=(self.n_elements, self.nGP))
        else:
            self._Ktangent = ti.field(
                dtype=dtype, shape=(self.n_elements, self.n_eldof, self.n_eldof)
            )

        self.connectivity = ti.field(dtype=ti.i32, shape=(self.n_elements, self.nnodes))

        self.max_delta.fill(0.0)
        self.damage.fill(0.0)
        self.max_delta_new.fill(0.0)
        self.damage_new.fill(0.0)
        self.f_elem.fill(0.0)
        if self.matrix_free_tangent:
            self.tangent_gp.fill(0.0)
        else:
            self._Ktangent.fill(0.0)

    @property
    def Ktangent(self):
        """Dense element tangent ``(n_elements, n_eldof, n_eldof)``; assembled form only."""
        if self._Ktangent is None:
            raise RuntimeError(
                "CohesiveInterface was built with tangent='matrix_free': the dense element "
                "matrix Ktangent is not stored, so it cannot be read or assembled "
                "(Calc_Element_Stiffness_Cohesive). Use Calc_Tangent_Points_Cohesive, "
                "tangent_matvec_accumulate and tangent_diag_accumulate, or build the element "
                "with tangent='assembled'."
            )
        return self._Ktangent

    def set_connectivity(self, connectivity_array):
        """Load connectivity (n_elements, 2*nface): bottom-face nodes, then the paired top-face nodes."""
        conn = np.asarray(connectivity_array, dtype=np.int32)
        if conn.ndim != 2:
            raise ValueError(
                f"Connectivity array must be 2-D with shape "
                f"({self.n_elements}, {self.nnodes}); got ndim={conn.ndim}, "
                f"shape={conn.shape}."
            )
        if conn.shape[0] != self.n_elements or conn.shape[1] != self.nnodes:
            raise ValueError(
                f"Connectivity array has invalid shape {conn.shape}; expected "
                f"({self.n_elements}, {self.nnodes})."
            )
        if (conn < 0).any():
            raise ValueError(
                "Connectivity array contains negative node indices, which are invalid."
            )
        self.connectivity.from_numpy(conn)

    @ti.func
    def _midsurface_kinematics(self, X: ti.template(), U: ti.template(), elem, gp):
        """Current-config midsurface kinematics at one Gauss point.

        Returns ``(delta_local, R, detJ)``: the opening in the local frame (n, s1, s2), the
        rotation with rows ``[n; s1; s2]`` (``delta_local = R @ delta``), and ``|g1 x g2|``.
        The midsurface is the face average, so the frame is symmetric in the two faces.
        """
        x_mid = ti.Vector.zero(self.dtype, 3)
        g1 = ti.Vector.zero(self.dtype, 3)  # d x_mid / d xi
        g2 = ti.Vector.zero(self.dtype, 3)  # d x_mid / d eta
        delta = ti.Vector.zero(self.dtype, 3)  # x_top - x_bot
        for k in ti.static(range(self.nface)):
            nb = self.connectivity[elem, k]
            nt = self.connectivity[elem, self.nface + k]
            xb = X[nb] + U[nb]
            xt = X[nt] + U[nt]
            xm = 0.5 * (xb + xt)
            N = self.N_qp[gp, k]
            dNxi = self.dN_qp[gp, k, 0]
            dNeta = self.dN_qp[gp, k, 1]
            x_mid += N * xm
            g1 += dNxi * xm
            g2 += dNeta * xm
            delta += N * (xt - xb)

        # Current-config normal and surface Jacobian.
        cross = g1.cross(g2)
        detJ = cross.norm()
        normal = cross / (detJ + 1e-30)

        # Orthonormal in-plane axes: s1 along g1, s2 = n x s1.
        s1 = g1 / (g1.norm() + 1e-30)
        s2 = normal.cross(s1)

        R = ti.Matrix.zero(self.dtype, 3, 3)
        for c in ti.static(range(3)):
            R[0, c] = normal[c]
            R[1, c] = s1[c]
            R[2, c] = s2[c]

        delta_local = R @ delta
        return delta_local, R, detJ

    @ti.kernel
    def _force_pass1(self, X: ti.template(), U: ti.template(), dt: ti.f64):
        """Pass 1: per-element traction integration into ``f_elem`` (no atomics)."""
        for elem in range(self.n_elements):
            for a in ti.static(range(self.nnodes)):
                self.f_elem[elem, a] = ti.Vector.zero(self.dtype, 3)

            for gp in range(self.nGP):
                delta_local, R, detJ = self._midsurface_kinematics(X, U, elem, gp)
                delta_n = delta_local[0]
                delta_s1 = delta_local[1]
                delta_s2 = delta_local[2]
                delta_s = ti.sqrt(delta_s1 * delta_s1 + delta_s2 * delta_s2)

                # The law reads the committed history and its update goes to the trial buffers.
                inp = CohesiveInput(
                    delta_n=delta_n,
                    delta_s=delta_s,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=dt,
                    eta=0.0,
                )
                out = self.law.update(inp)

                self.max_delta_new[elem, gp] = out.delta_max_out
                self.damage_new[elem, gp] = out.damage_out

                # Split the effective shear traction back onto s1, s2 along the shear direction.
                inv_ds = 1.0 / (delta_s + 1e-30)
                T_local = ti.Vector(
                    [
                        out.T_n,
                        out.T_s * delta_s1 * inv_ds,
                        out.T_s * delta_s2 * inv_ds,
                    ],
                    self.dtype,
                )
                T_global = R.transpose() @ T_local

                w = self.gp_w[gp] * detJ
                for k in ti.static(range(self.nface)):
                    Nk = self.N_qp[gp, k]
                    fk = Nk * T_global * w
                    # delta = x_top - x_bot: the top face gets +N T, the bottom face -N T.
                    self.f_elem[elem, k] += -fk
                    self.f_elem[elem, self.nface + k] += fk

    @ti.kernel
    def _force_pass2(self, Force: ti.template()):
        """Pass 2: atomic-scatter ``f_elem`` into the global force vector."""
        for elem in range(self.n_elements):
            for a in ti.static(range(self.nnodes)):
                node = self.connectivity[elem, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(Force[node][c], self.f_elem[elem, a][c])

    @ti.kernel
    def _promote_history(self):
        """Promote the trial history into the committed history (accepted step)."""
        for elem, gp in ti.ndrange(self.n_elements, self.nGP):
            self.max_delta[elem, gp] = self.max_delta_new[elem, gp]
            self.damage[elem, gp] = self.damage_new[elem, gp]

    def Calc_Inner_Force_Cohesive(self, X, U, Force, dt=0.0, commit=True):
        """Compute and scatter cohesive internal forces into ``Force`` (``+=``; caller zeroes it).

        ``commit=True`` promotes the staged trial history at once, for monotone direct drivers.
        The FE-operator residual passes ``commit=False`` so line-search and JVP probes are
        idempotent, and calls ``commit_history`` after a converged step.
        see lesson L001
        """
        self._force_pass1(X, U, dt)
        self._force_pass2(Force)
        if commit:
            self._promote_history()

    def commit_history(self, X=None, U=None, dt=0.0):
        """Promote the trial history to the committed history on an accepted step.

        Pass both ``X`` and ``U`` to re-evaluate the trial history at the accepted displacement
        first, or neither to promote the last staged trial; passing one raises ``ValueError``.
        see lesson L002
        """
        if (X is None) != (U is None):
            raise ValueError(
                "commit_history requires either both X and U (re-evaluate the "
                "trial history at that accepted displacement before promoting) "
                "or neither (promote the already-staged trial history); got "
                "exactly one of X / U."
            )
        if X is not None:
            self._force_pass1(X, U, dt)
        self._promote_history()

    @ti.kernel
    def Calc_Element_Stiffness_Cohesive(self, X: ti.template(), U: ti.template(), dt: ti.f64):
        """Assemble the dense per-element cohesive tangent into ``Ktangent``.

        The law's 2x2 (n, s) tangent is embedded in a 3x3 (n, s1, s2) modulus along the shear
        direction m, rotated as D = R^T D_local R and symmetrised, then
        K[a,b] = sum_gp s_ab N_a N_b D detJ w, with s_ab = +1 for same-face and -1 for
        opposite-face node pairs. At delta_s = 0 the shear block falls back to (1-d) K_s.
        see lesson L003
        """
        for elem in range(self.n_elements):
            for i, j in ti.ndrange(self.n_eldof, self.n_eldof):
                self.Ktangent[elem, i, j] = 0.0

            for gp in range(self.nGP):
                delta_local, R, detJ = self._midsurface_kinematics(X, U, elem, gp)
                delta_n = delta_local[0]
                delta_s1 = delta_local[1]
                delta_s2 = delta_local[2]
                delta_s = ti.sqrt(delta_s1 * delta_s1 + delta_s2 * delta_s2)

                inp = CohesiveInput(
                    delta_n=delta_n,
                    delta_s=delta_s,
                    delta_max_in=self.max_delta[elem, gp],
                    damage_in=self.damage[elem, gp],
                    dt=dt,
                    eta=0.0,
                )
                out = self.law.update(inp)

                # Shear-shear block: tangent dTs_ds along m, secant T_s/delta_s transverse to it.
                # At delta_s -> 0, m and the secant vanish and would leave the sliding DOFs
                # rank-deficient (issue #424), so fall back to the isotropic (1-d) K_s, which is the
                # delta_s -> 0+ limit; the n-s coupling vanishes there too.
                delta_ref = ti.sqrt(delta_n * delta_n + delta_s * delta_s)
                tol_ds = 1e-9 * delta_ref + 1e-30

                D_local = ti.Matrix.zero(self.dtype, 3, 3)
                D_local[0, 0] = out.dTn_dn
                if delta_s > tol_ds:
                    inv_ds = 1.0 / delta_s
                    m1 = delta_s1 * inv_ds
                    m2 = delta_s2 * inv_ds
                    Ts_sec = out.T_s * inv_ds
                    D_local[0, 1] = out.dTn_ds * m1
                    D_local[0, 2] = out.dTn_ds * m2
                    D_local[1, 0] = out.dTs_dn * m1
                    D_local[2, 0] = out.dTs_dn * m2
                    ds_minus_sec = out.dTs_ds - Ts_sec
                    D_local[1, 1] = Ts_sec + ds_minus_sec * m1 * m1
                    D_local[1, 2] = ds_minus_sec * m1 * m2
                    D_local[2, 1] = ds_minus_sec * m2 * m1
                    D_local[2, 2] = Ts_sec + ds_minus_sec * m2 * m2
                else:
                    # Shear direction undefined: isotropic in-plane elastic secant (1-d) K_s.
                    D_local[1, 1] = out.dTs_ds
                    D_local[2, 2] = out.dTs_ds

                D = R.transpose() @ D_local @ R
                D = 0.5 * (D + D.transpose())

                w = self.gp_w[gp] * detJ

                # Node a -> face index ka, sign sa (+1 top, -1 bottom).
                for a in range(self.nnodes):
                    ka = a if a < self.nface else a - self.nface
                    sa = -1.0 if a < self.nface else 1.0
                    Na = self.N_qp[gp, ka]
                    for b in range(self.nnodes):
                        kb = b if b < self.nface else b - self.nface
                        sb = -1.0 if b < self.nface else 1.0
                        Nb = self.N_qp[gp, kb]
                        coef = sa * sb * Na * Nb * w
                        for ci in ti.static(range(3)):
                            for cj in ti.static(range(3)):
                                self.Ktangent[elem, a * 3 + ci, b * 3 + cj] += coef * D[ci, cj]

    @ti.func
    def _weighted_point_tangent(self, X: ti.template(), U: ti.template(), elem, gp, dt):
        """Symmetric global-frame modulus at one Gauss point, times ``gp_w * detJ``.

        The same modulus as in ``Calc_Element_Stiffness_Cohesive`` (committed history,
        isotropic shear fallback at ``delta_s -> 0``); the two must stay in step.
        """
        delta_local, R, detJ = self._midsurface_kinematics(X, U, elem, gp)
        delta_n = delta_local[0]
        delta_s1 = delta_local[1]
        delta_s2 = delta_local[2]
        delta_s = ti.sqrt(delta_s1 * delta_s1 + delta_s2 * delta_s2)

        inp = CohesiveInput(
            delta_n=delta_n,
            delta_s=delta_s,
            delta_max_in=self.max_delta[elem, gp],
            damage_in=self.damage[elem, gp],
            dt=dt,
            eta=0.0,
        )
        out = self.law.update(inp)

        delta_ref = ti.sqrt(delta_n * delta_n + delta_s * delta_s)
        tol_ds = 1e-9 * delta_ref + 1e-30

        D_local = ti.Matrix.zero(self.dtype, 3, 3)
        D_local[0, 0] = out.dTn_dn
        if delta_s > tol_ds:
            inv_ds = 1.0 / delta_s
            m1 = delta_s1 * inv_ds
            m2 = delta_s2 * inv_ds
            Ts_sec = out.T_s * inv_ds
            D_local[0, 1] = out.dTn_ds * m1
            D_local[0, 2] = out.dTn_ds * m2
            D_local[1, 0] = out.dTs_dn * m1
            D_local[2, 0] = out.dTs_dn * m2
            ds_minus_sec = out.dTs_ds - Ts_sec
            D_local[1, 1] = Ts_sec + ds_minus_sec * m1 * m1
            D_local[1, 2] = ds_minus_sec * m1 * m2
            D_local[2, 1] = ds_minus_sec * m2 * m1
            D_local[2, 2] = Ts_sec + ds_minus_sec * m2 * m2
        else:
            D_local[1, 1] = out.dTs_ds
            D_local[2, 2] = out.dTs_ds

        D = R.transpose() @ D_local @ R
        return 0.5 * (D + D.transpose()) * (self.gp_w[gp] * detJ)

    @ti.kernel
    def Calc_Tangent_Points_Cohesive(self, X: ti.template(), U: ti.template(), dt: ti.f64):
        """Store the weighted modulus of every Gauss point in ``tangent_gp`` (matrix-free form).

        It takes the place of ``Calc_Element_Stiffness_Cohesive``: the stored moduli stay
        fixed, and with them the operator, until the next call.
        """
        for elem in range(self.n_elements):
            for gp in range(self.nGP):
                self.tangent_gp[elem, gp] = self._weighted_point_tangent(X, U, elem, gp, dt)

    @ti.kernel
    def tangent_matvec_accumulate(self, x: ti.template(), out_y: ti.template()):
        """Add ``K x`` of the stored point moduli into ``out_y`` (matrix-free form).

        Per Gauss point the jump ``sum_k N_k (x_top_k - x_bot_k)`` is multiplied by the
        modulus; the result goes to the top face with ``+N_k`` and the bottom face with ``-N_k``.
        """
        for elem in range(self.n_elements):
            local = ti.Matrix.zero(self.dtype, self.nface, 3)
            for gp in range(self.nGP):
                jump = ti.Vector.zero(self.dtype, 3)
                for k in ti.static(range(self.nface)):
                    jump += self.N_qp[gp, k] * (
                        x[self.connectivity[elem, self.nface + k]] - x[self.connectivity[elem, k]]
                    )
                traction = self.tangent_gp[elem, gp] @ jump
                for k in ti.static(range(self.nface)):
                    for c in ti.static(range(3)):
                        local[k, c] += self.N_qp[gp, k] * traction[c]
            for k in ti.static(range(self.nface)):
                for c in ti.static(range(3)):
                    ti.atomic_add(out_y[self.connectivity[elem, k]][c], -local[k, c])
                    ti.atomic_add(out_y[self.connectivity[elem, self.nface + k]][c], local[k, c])

    @ti.kernel
    def tangent_diag_accumulate(self, global_diag: ti.template()):
        """Add the tangent diagonal of the stored point moduli into ``global_diag``.

        Both nodes of a pair get ``sum_gp N_k^2 D_gp[c, c]``, which is the diagonal of the
        dense element matrix.
        """
        for elem in range(self.n_elements):
            for k in ti.static(range(self.nface)):
                diag = ti.Vector.zero(self.dtype, 3)
                for gp in range(self.nGP):
                    N2 = self.N_qp[gp, k] * self.N_qp[gp, k]
                    for c in ti.static(range(3)):
                        diag[c] += N2 * self.tangent_gp[elem, gp][c, c]
                for c in ti.static(range(3)):
                    ti.atomic_add(global_diag[self.connectivity[elem, k]][c], diag[c])
                    ti.atomic_add(global_diag[self.connectivity[elem, self.nface + k]][c], diag[c])
