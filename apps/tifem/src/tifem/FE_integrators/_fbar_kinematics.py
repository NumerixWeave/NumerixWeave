"""Element dilatation for the F-bar HEX8 (de Souza Neto et al. 1996): ``FBarKinematicsMixin``.

F-bar replaces each Gauss point's volume change by one element dilatation ``J_bar``,
``F_bar = (J_bar / J)^(1/3) F``: the isochoric part stays the GP's own. ``_fbar_mode`` picks
``J_bar``: ``"centroid"`` (``det F`` at xi = 0) or ``"volume_average"`` (``v / V0`` over the
element's quadrature). ``None`` (default) compiles every F-bar branch away. It is a Python
value read by ``ti.static``, so the factory sets it before the first JIT.

``_fbar_element`` also returns the dilatation gradient ``g_bar`` (nverts, 3) with
``d ln J_bar = sum_a g_bar_a . du_a`` in the configuration ``X + U``. It gives both the
dilatation rate ``tr D_bar = sum_a g_bar_a . v_a`` and the dilatation term of the variationally
consistent internal force. The derivation is in docs/apps/tifem/workflows/fbar-hex8.md.
"""

import taichi as ti
import taichi.math as tm

from ticonstit.utils import native_inverse3


class FBarKinematicsMixin:
    """F-bar element dilatation; needs ``self.Sim`` (element, ``Vol0``) only."""

    # None | "centroid" | "volume_average"; set before the first JIT.
    _fbar_mode = None

    @property
    def _fbar(self):
        """True when F-bar kinematics are compiled in."""
        return self._fbar_mode is not None

    @ti.func
    def _fbar_element(self, element, Nodes_xyz, U):
        """``(J_bar, g_bar)`` of an element at displacement ``U`` (nverts, 3).

        ``Nodes_xyz`` are the reference coordinates. Centroid: ``J_bar = det F(0)``,
        ``g_bar = grad_x N(0)``. Volume average: ``J_bar = sum_g w J0 J / sum_g w J0`` and
        ``g_bar = sum_g w J0 J grad_x N / sum_g w J0 J`` (the current-volume mean gradient).
        """
        eye = tm.eye(3)
        J_bar = U[0, 0] * 0.0 + 1.0
        g_bar = U * 0.0
        if ti.static(self._fbar_mode == "centroid"):
            dN_dxi = self.Sim.element.get_dN(0.0, 0.0, 0.0)
            J_ref = Nodes_xyz.transpose() @ dN_dxi
            if ti.static(native_inverse3.use_native(J_ref)):
                dN_dX = dN_dxi @ native_inverse3.native_inverse3(J_ref)
                F = U.transpose() @ dN_dX + eye
                Finv, J_bar, _status = native_inverse3.native_inverse3_det(F)
                g_bar = dN_dX @ Finv
            else:
                dN_dX = dN_dxi @ J_ref.inverse()
                F = U.transpose() @ dN_dX + eye
                J_bar = F.determinant()
                g_bar = dN_dX @ F.inverse()
        elif ti.static(self._fbar_mode == "volume_average"):
            v_sum = J_bar * 0.0
            V_sum = J_bar * 0.0
            for GPi in range(self.Sim.element.nGP):
                dN_dxi = self.Sim.element.dN_at_GP(GPi)
                J_ref = Nodes_xyz.transpose() @ dN_dxi
                if ti.static(native_inverse3.use_native(J_ref)):
                    J_ref_inv, det_J_ref, _status_ref = native_inverse3.native_inverse3_det(J_ref)
                    dN_dX = dN_dxi @ J_ref_inv
                    F = U.transpose() @ dN_dX + eye
                    Finv, detF, _status = native_inverse3.native_inverse3_det(F)
                    w0 = self.Sim.element.GPs[GPi][3] * det_J_ref
                    v_sum += w0 * detF
                    V_sum += w0
                    g_bar += (w0 * detF) * (dN_dX @ Finv)
                else:
                    dN_dX = dN_dxi @ J_ref.inverse()
                    F = U.transpose() @ dN_dX + eye
                    detF = F.determinant()
                    w0 = self.Sim.element.GPs[GPi][3] * J_ref.determinant()
                    v_sum += w0 * detF
                    V_sum += w0
                    g_bar += (w0 * detF) * (dN_dX @ F.inverse())
            J_bar = v_sum / V_sum
            g_bar = g_bar / v_sum
        return J_bar, g_bar
