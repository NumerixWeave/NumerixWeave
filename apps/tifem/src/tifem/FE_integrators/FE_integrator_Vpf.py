"""Phase-field integrator for the explicit-dynamic viscoplastic pipeline.

All PF kernels (``PF_R``, ``PF_K``, ``Mat_Vec_KPhi``, ``Precon_KPhi``) come from
``PFIntegratorBase``; the mechanical update lives in ``MechanicalVPFIntegrator``.
"""

import taichi as ti

from ._pf_base import PFIntegratorBase


@ti.data_oriented
class ViscoplasticPFIntegrator(PFIntegratorBase):
    """Viscoplastic phase-field integrator; ``PFIntegratorBase`` reading the mechanics' ``Stress_eff``."""

    def __init__(self, Sim, *, constitutive=None, element_ids=None):
        super().__init__(Sim, constitutive=constitutive, element_ids=element_ids)
        # MechanicalVPFIntegrator carries the effective stress; the ASB drive reads it directly.
        self._bind_effective_stress(getattr(Sim, "Stress_eff", None))

    """
    -PF_R : phase field residual
        R1-> g`(\\phi)N_iH + \frac{G_c}{2c_w\\ell}\frac{w`(\\phi)}{2}N_i
        R2-> \frac{G_c}{2c_w\\ell}\\left[ + \\ell^2(\\mathbf{B}_i)^T\nabla\\phi\right]
        with \nabla\\phi being B@phi

    -PF_K : phase field stiffness matrix

        calculate the elemental Pf stiffness matrix
        we start with kvec \frac{G_c l}{2c_w}
        this is actually a constant but the value of G_c is a function of the material
        next we need k2vec
        \\left(g``(\\phi)H + \frac{G_c}{4c_w\\ell}w``(\\phi)\right) N_iN_j
        meaning we need to collect g'', w'' and H from the constitutive class

        Calculate the element stiffness matrix for a PF-Fracture problem.
        kvec: First part of the stiffness at the nodes \frac{G_c l}{2c_w} -> k B_i^T B_j dV
        k2vec: Second part of the stiffness at the nodes g''(φ)H +\frac{G_c}{4c_w l}w''(φ) -> k2 N_i N_j dV
        $K_{ij}^{\\phi} = \frac{\\partial R_i^{\\phi}}{\\partial \\phi_j} = \\int_{\\Omega} \\left\\{ \\left(g``(\\phi)H + \frac{G_c}{4c_w\\ell}w``(\\phi)\right) N_iN_j + \frac{G_c\\ell}{2c_w}B_i^TB_j \right\\} dV $

    """
