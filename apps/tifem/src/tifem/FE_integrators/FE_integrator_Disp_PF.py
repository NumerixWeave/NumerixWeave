"""Re-export of the plastic ``MechanicalPFIntegrator`` under its pre-split module name.

New code should import ``FE_integrator_Disp_PF_Plastic`` / ``FE_integrator_Disp_PF_Elastic``
directly or go through the operator factory, which picks one by ``has_plasticity``.
"""

from .FE_integrator_Disp_PF_Plastic import MechanicalPFIntegrator

__all__ = ["MechanicalPFIntegrator"]
