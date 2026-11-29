"""Finite-element integrators for displacement, phase-field, thermal and coupled problems.

``*Elastic`` / ``*Plastic`` variants are chosen by the operator factory from
``has_plasticity``; the unsuffixed ``MechanicalIntegrator`` / ``MechanicalPFIntegrator``
names re-export the plastic variants.
"""

from .FE_integrator_Disp import MechanicalIntegrator
from .FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as MechanicalIntegratorElastic,
)
from .FE_integrator_Disp_GTN import (
    MechanicalIntegrator as MechanicalIntegratorGTN,
)
from .FE_integrator_Disp_PF import MechanicalPFIntegrator
from .FE_integrator_Disp_PF_Elastic import (
    MechanicalPFIntegrator as MechanicalPFIntegratorElastic,
)
from .FE_integrator_Disp_PF_Plastic import (
    MechanicalPFIntegrator as MechanicalPFIntegratorPlastic,
)
from .FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as MechanicalIntegratorPlastic,
)
from .FE_integrator_Disp_VPF import MechanicalVPFIntegrator
from .FE_integrator_Thermal import ThermalIntegrator
from .FE_integrator_Vpf import ViscoplasticPFIntegrator

# Aliases used by operator_factory imports.
FE_integrator_Disp_PF = MechanicalPFIntegrator
FE_integrator_Vpf = ViscoplasticPFIntegrator

__all__ = [
    "FE_integrator_Disp_PF",
    "FE_integrator_Vpf",
    "MechanicalIntegrator",
    "MechanicalIntegratorElastic",
    "MechanicalIntegratorGTN",
    "MechanicalIntegratorPlastic",
    "MechanicalPFIntegrator",
    "MechanicalPFIntegratorElastic",
    "MechanicalPFIntegratorPlastic",
    "MechanicalVPFIntegrator",
    "ThermalIntegrator",
    "ViscoplasticPFIntegrator",
]
