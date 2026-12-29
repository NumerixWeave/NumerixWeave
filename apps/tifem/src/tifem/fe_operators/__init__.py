"""Unified matrix-free FE operator interface for single-field systems.

Entry points: :class:`FEOperatorBase`, :class:`FEOpWork`, :class:`LayoutSpec`,
:class:`SwitchableFEOperator`, :class:`BCHandler`, and the integrator adapters. Systems of
several fields use ``tisolvers.nonlinear.BlockOperator``.
"""

from .adapters import (
    MechanicalOperatorPartial,
    PhaseFieldOperatorPartial,
    ThermalOperatorMatrixFree,
    ThermalOperatorPartial,
    create_thermal_operator,
)
from .base import FEOperatorBase, FEOpWork
from .bc import BCHandler
from .layouts import LayoutSpec
from .switchable import SwitchableFEOperator
from .tangent_csr import (
    MixedElementAssemblyError,
    apply_dirichlet_identity_rows,
    assemble_global_tangent_csr,
    effective_rhs,
)

__all__ = [
    "BCHandler",
    "FEOpWork",
    "FEOperatorBase",
    "LayoutSpec",
    "MechanicalOperatorPartial",
    "MixedElementAssemblyError",
    "PhaseFieldOperatorPartial",
    "SwitchableFEOperator",
    "ThermalOperatorMatrixFree",
    "ThermalOperatorPartial",
    "apply_dirichlet_identity_rows",
    "assemble_global_tangent_csr",
    "create_thermal_operator",
    "effective_rhs",
]

__version__ = "0.1.0"
