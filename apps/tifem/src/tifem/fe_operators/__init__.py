"""Unified matrix-free FE operator interface for single-field and block multi-field systems.

Entry points: :class:`FEOperatorBase`, :class:`FEOpWork`, :class:`BlockLayout`,
:class:`LayoutSpec`, :class:`SwitchableFEOperator`, :class:`BlockOperator`,
:class:`CouplingOperatorBase`, :class:`BCHandler`, and the integrator adapters.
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
from .block import BlockOperator
from .couplings import CouplingOperatorBase
from .layouts import BlockLayout, LayoutSpec
from .switchable import SwitchableFEOperator
from .tangent_csr import (
    MixedElementAssemblyError,
    apply_dirichlet_identity_rows,
    assemble_global_tangent_csr,
    effective_rhs,
)

__all__ = [
    "BCHandler",
    "BlockLayout",
    "BlockOperator",
    "CouplingOperatorBase",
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
