"""Kinematic eigenstrain coupling (``EigenstrainCoupling``): the call just before a stress update.

The adapter turns the kinematic quantity an integrator has formed into the MECHANICAL one the
constitutive law must receive. It never touches the law, so it works with any law.

=========================  ===============================================================
kinematic form             mechanical quantity
=========================  ===============================================================
small strain, total        ``eps_mech = eps - eps*(x)``                     (``small_strain``)
small strain, increment    ``d eps_mech = d eps - (eps*(x1) - eps*(x0))``  (``strain_increment``)
rate form (hypoelastic)    ``D_mech = D - (eps*(x1) - eps*(x0)) / dt``     (``rate_of_deformation``)
finite strain, total       ``F_mech = F F*^-1``, ``F* = exp(eps*(x))``     (``deformation_gradient``)
=========================  ===============================================================

Finite strain, back to the reference configuration. A law given ``F_mech`` returns its PK2
stress ``S_mech`` and tangent ``dS_mech/dE_mech`` on the stress-free intermediate
configuration. A Total Lagrangian caller that assembles over the reference configuration needs
``S = det(F*) F*^-1 S_mech F*^-T`` (:meth:`pk2_from_mechanical`; the Cauchy stress of ``F`` and
``S`` equals the law's Cauchy stress of ``F_mech`` and ``S_mech``) and, since
``E_mech = F*^-T (E - E*) F*^-1`` with ``E* = (F*^T F* - I)/2``, the tangent
``C_IJKL = det(F*) G_Ii G_Jj G_Kk G_Ll C_mech,ijkl`` with ``G = F*^-1``
(:meth:`pk2_tangent_from_mechanical`). ``F*`` is symmetric, so both are congruences by ``G``.
Feeding ``S_mech`` straight to a reference-configuration assembly is wrong by
``det(F*) F*^-2``: about ``1 + alpha dT`` for isotropic thermal expansion.

Voigt vectors are raw tensorial ``(xx, yy, zz, xy, xz, yz)``; ``x``, ``x0``, ``x1`` are driver
vectors of length ``bundle.n_slots`` (slot ``k`` = ``bundle.drivers[k]``; temperature in K);
``dt`` in s. With no eigenstrain (``has_eigenstrain`` False, a Python bool resolved by
``ti.static``) every method returns its input unchanged and the call compiles to nothing.

Frames. ``Q`` maps the material frame of the eigenstrain to the frame of the kinematic quantity:

* small strain and Total Lagrangian total forms: ``Q = R``, the material -> global orientation
  (constant). In ``F = F_mech F*`` the stretch ``F*`` acts on the reference configuration, so it
  is expressed in the reference (global) frame like ``OrientedModel``'s ``R``.
* rate form with a rotating frame (Hughes-Winget). ``Q_n`` is the material -> spatial rotation
  at ``t_n``, carried like the stress: the stress update
  ``sigma_{n+1} = R_half (R_half sigma_n R_half^T + d sigma) R_half^T`` carries a material
  tensor ``Q_n A Q_n^T`` to ``Q_{n+1} A Q_{n+1}^T`` with ``Q_{n+1} = R_half R_half Q_n``
  (:meth:`advance_rate_frame`; start from ``R``). The eigenstrain increment must be in the frame
  of the ``D dt`` the law receives. The second-order update passes ``D_mid`` (``sym(grad v)`` on
  the midpoint configuration) unrotated (tifem ``TLCorotated``); its material frame is the
  midpoint one, ``Q = R_half Q_n`` (:meth:`rate_frame`), which is also the frame of the carried
  stress inside the law. With that frame a freely expanding rotating body and a body whose
  shape is held while it rotates both converge at second order in the step. An integrator that
  rotated ``D_mid`` once more by ``R_half`` would need ``Q = R_half R_half Q_n`` instead, and
  its stress update would only be first order whenever spin and stretch do not commute.

  For an isotropic eigenstrain ``Q`` is never read and the increment has no displacement
  derivative. For an orthotropic one ``R_half`` depends on the velocity gradient, so the
  increment rotated by ``R_half`` does acquire a displacement derivative in a consistent tangent.

Equation of state. For a law that owns the volumetric response (an EOS taking the pressure from
the total volume) build the bundle in ``"deviatoric"`` mode and give the law the total volume
with no thermal volume term (see ``bundle``); only ``dev(eps*)`` is removed from the deviatoric
kinematics and isotropic thermal expansion contributes exactly zero. A law whose pressure comes
from an elastic bulk modulus needs ``"total"`` mode.
"""

import numpy as np
import taichi as ti

from ..utils.elastic_tensor import VOIGT_INDICES
from .base import as_rotation_np, sym_to_voigt, sym_to_voigt_np
from .bundle import EigenstrainBundle, ZeroEigenstrain


@ti.func
def _sym_congruence_voigt(G, float_ti: ti.template()):
    """6x6 ``T`` with ``voigt(G A G) = T voigt(A)`` for symmetric ``A`` and symmetric ``G``.

    Raw tensorial Voigt on both sides; a shear column collects both off-diagonal entries.
    """
    T = ti.Matrix.zero(float_ti, 6, 6)
    for a in ti.static(range(6)):
        i, j = ti.static(VOIGT_INDICES[a])
        for b in ti.static(range(6)):
            k, l = ti.static(VOIGT_INDICES[b])
            if ti.static(k == l):
                T[a, b] = G[i, k] * G[j, k]
            else:
                T[a, b] = G[i, k] * G[j, l] + G[i, l] * G[j, k]
    return T


def _pattern2_to_r4_np(C6) -> np.ndarray:
    """Minor-symmetric 3x3x3x3 tensor of a Pattern-2 Voigt tangent (shear columns doubled)."""
    C6 = np.asarray(C6, dtype=float)
    C4 = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            v = C6[a, b] / (1.0 if k == l else 2.0)
            C4[i, j, k, l] = C4[j, i, k, l] = C4[i, j, l, k] = C4[j, i, l, k] = v
    return C4


def _r4_to_pattern2_np(C4) -> np.ndarray:
    """Pattern-2 Voigt matrix of a minor-symmetric 3x3x3x3 tensor."""
    C6 = np.zeros((6, 6))
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for b, (k, l) in enumerate(VOIGT_INDICES):
            C6[a, b] = C4[i, j, k, l] * (1.0 if k == l else 2.0)
    return C6


@ti.data_oriented
class EigenstrainCoupling:
    """Stress-free kinematic correction around an already-built :class:`EigenstrainBundle`.

    Args:
        bundle: the eigenstrain bundle, or ``None`` for no eigenstrain.
    """

    def __init__(self, bundle: EigenstrainBundle | None = None, ti_type=ti.f64):
        self.bundle = bundle if bundle is not None else ZeroEigenstrain(ti_type)
        self.float_ti = self.bundle.float_ti
        self.has_eigenstrain = not self.bundle.is_zero

    @classmethod
    def none(cls, ti_type=ti.f64) -> "EigenstrainCoupling":
        """The pass-through coupling (no eigenstrain configured)."""
        return cls(None, ti_type)

    @classmethod
    def from_contributions(
        cls, contributions, *, deviatoric_only: bool = False, ti_type=ti.f64
    ) -> "EigenstrainCoupling":
        """Coupling over ``contributions``; ``deviatoric_only`` for EOS-composed materials."""
        mode = "deviatoric" if deviatoric_only else "total"
        return cls(EigenstrainBundle(contributions, mode, ti_type), ti_type)

    @property
    def drivers(self) -> tuple[str, ...]:
        """Driver names in slot order (empty without eigenstrain)."""
        return self.bundle.drivers

    @property
    def n_slots(self) -> int:
        """Length of the driver vectors the device methods expect."""
        return self.bundle.n_slots

    # Device ---------------------------------------------------------------

    @ti.func
    def rate_frame(self, R_half, Q_n):
        """``R_half Q_n``: material frame of the midpoint configuration (see Frames).

        The law frame of an increment formed from the midpoint rate ``D_mid``.
        """
        return R_half @ Q_n

    @ti.func
    def advance_rate_frame(self, R_half, Q_n):
        """``Q_{n+1} = R_half R_half Q_n``: the material rotation carried like the stress."""
        return R_half @ (R_half @ Q_n)

    @ti.func
    def small_strain(self, eps, x, Q):
        """``eps - eps*(x)`` for a Voigt total small strain."""
        out = eps
        if ti.static(self.has_eigenstrain):
            out = eps - sym_to_voigt(self.bundle.strain(x, Q))
        return out

    @ti.func
    def small_strain_tensor(self, eps, x, Q):
        """``eps - eps*(x)`` for a 3x3 total small strain."""
        out = eps
        if ti.static(self.has_eigenstrain):
            out = eps - self.bundle.strain(x, Q)
        return out

    @ti.func
    def strain_increment(self, deps, x0, x1, Q):
        """``d eps - (eps*(x1) - eps*(x0))`` for a Voigt strain increment."""
        out = deps
        if ti.static(self.has_eigenstrain):
            out = deps - sym_to_voigt(self.bundle.increment(x0, x1, Q))
        return out

    @ti.func
    def rate_of_deformation(self, D, x0, x1, dt, Q):
        """``D - (eps*(x1) - eps*(x0)) / dt`` for a Voigt rate of deformation [1/s]; ``dt > 0``."""
        out = D
        if ti.static(self.has_eigenstrain):
            out = D - sym_to_voigt(self.bundle.increment(x0, x1, Q)) / dt
        return out

    @ti.func
    def deformation_gradient(self, F, x, Q):
        """``F F*^-1(x)``: the mechanical deformation gradient of ``F = F_mech F*``."""
        out = F
        if ti.static(self.has_eigenstrain):
            out = F @ self.bundle.stretch_inv(x, Q)
        return out

    @ti.func
    def pk2_from_mechanical(self, S_mech, x, Q):
        """``det(F*) F*^-1 S_mech F*^-T``: reference-configuration PK2 of a law's 3x3 ``S_mech``."""
        out = S_mech
        if ti.static(self.has_eigenstrain):
            G = self.bundle.stretch_inv(x, Q)
            out = (1.0 / G.determinant()) * (G @ S_mech @ G)
        return out

    @ti.func
    def pk2_tangent_from_mechanical(self, C6_mech, x, Q):
        """Reference-configuration ``dS/dE`` of a law's Pattern-2 ``dS_mech/dE_mech`` (6x6).

        Pattern-2 is the tifem / ticonstit tangent layout: raw tensorial Voigt stress over raw
        tensorial Voigt strain, shear columns doubled. Returns ``det(F*) T C6_mech T`` with
        ``T`` the Voigt congruence by ``G = F*^-1``.
        """
        out = C6_mech
        if ti.static(self.has_eigenstrain):
            G = self.bundle.stretch_inv(x, Q)
            T = _sym_congruence_voigt(G, self.float_ti)
            out = (1.0 / G.determinant()) * (T @ C6_mech @ T)
        return out

    @ti.func
    def log_volume_ratio(self, log_J, x, Q):
        """``ln J - tr eps*(x)``: logarithmic volume change of ``F_mech`` from that of ``F``."""
        out = log_J
        if ti.static(self.has_eigenstrain):
            e = self.bundle.strain(x, Q)
            out = log_J - (e[0, 0] + e[1, 1] + e[2, 2])
        return out

    # Host twins -----------------------------------------------------------

    def pk2_from_mechanical_np(self, S_mech, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`pk2_from_mechanical`."""
        S_mech = np.asarray(S_mech, dtype=float)
        if not self.has_eigenstrain:
            return S_mech.copy()
        G = self.bundle.stretch_inv_np(x, Q)
        return np.linalg.det(np.linalg.inv(G)) * (G @ S_mech @ G.T)

    def pk2_tangent_from_mechanical_np(self, C6_mech, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`pk2_tangent_from_mechanical`, through the full 4-tensor."""
        C6_mech = np.asarray(C6_mech, dtype=float)
        if not self.has_eigenstrain:
            return C6_mech.copy()
        G = self.bundle.stretch_inv_np(x, Q)
        C4 = np.einsum("Ii,Jj,Kk,Ll,ijkl->IJKL", G, G, G, G, _pattern2_to_r4_np(C6_mech))
        return _r4_to_pattern2_np(C4 / np.linalg.det(G))

    def log_volume_ratio_np(self, log_J, x, Q=None) -> float:
        """Host twin of :meth:`log_volume_ratio`."""
        if not self.has_eigenstrain:
            return float(log_J)
        return float(log_J) - float(np.trace(self.bundle.strain_np(x, Q)))

    def rate_frame_np(self, R_half, Q_n) -> np.ndarray:
        """Host twin of :meth:`rate_frame`."""
        return as_rotation_np(R_half) @ as_rotation_np(Q_n)

    def advance_rate_frame_np(self, R_half, Q_n) -> np.ndarray:
        """Host twin of :meth:`advance_rate_frame`."""
        R_half = as_rotation_np(R_half)
        return R_half @ (R_half @ as_rotation_np(Q_n))

    def small_strain_np(self, eps, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`small_strain`."""
        eps = np.asarray(eps, dtype=float)
        if not self.has_eigenstrain:
            return eps.copy()
        return eps - sym_to_voigt_np(self.bundle.strain_np(x, Q))

    def small_strain_tensor_np(self, eps, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`small_strain_tensor`."""
        eps = np.asarray(eps, dtype=float)
        if not self.has_eigenstrain:
            return eps.copy()
        return eps - self.bundle.strain_np(x, Q)

    def strain_increment_np(self, deps, x0, x1, Q=None) -> np.ndarray:
        """Host twin of :meth:`strain_increment`."""
        deps = np.asarray(deps, dtype=float)
        if not self.has_eigenstrain:
            return deps.copy()
        return deps - sym_to_voigt_np(self.bundle.increment_np(x0, x1, Q))

    def rate_of_deformation_np(self, D, x0, x1, dt, Q=None) -> np.ndarray:
        """Host twin of :meth:`rate_of_deformation`."""
        D = np.asarray(D, dtype=float)
        if not self.has_eigenstrain:
            return D.copy()
        return D - sym_to_voigt_np(self.bundle.increment_np(x0, x1, Q)) / float(dt)

    def deformation_gradient_np(self, F, x, Q=None) -> np.ndarray:
        """Host twin of :meth:`deformation_gradient`."""
        F = np.asarray(F, dtype=float)
        if not self.has_eigenstrain:
            return F.copy()
        return F @ self.bundle.stretch_inv_np(x, Q)


__all__ = ["EigenstrainCoupling"]
