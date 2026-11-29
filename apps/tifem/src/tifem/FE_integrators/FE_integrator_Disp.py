"""Re-export of the plastic ``MechanicalIntegrator`` under its pre-split module name.

New code should import ``FE_integrator_Disp_Plastic`` / ``FE_integrator_Disp_Elastic``
directly or go through the operator factory, which picks one by ``has_plasticity``.
"""

from .FE_integrator_Disp_Plastic import MechanicalIntegrator

__all__ = ["MechanicalIntegrator"]
