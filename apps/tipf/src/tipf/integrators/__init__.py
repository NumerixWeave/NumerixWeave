"""Time integrators (:class:`ForwardEulerIntegrator`, :class:`IMEXIntegrator`) and the
matrix-free operator adapters that feed tisolvers (``StencilLaplacianOperator``,
``HelmholtzOperator``, ``LiftedDirichletOperator``, ``FieldAdapter``, ``scalar_layout``).

The stiff IMEX part is solved by tisolvers MINRES/GMRES, never in this package (INV-IMP-4).
"""

from __future__ import annotations

from tipf.integrators.base import TimeIntegrator
from tipf.integrators.forward_euler import ForwardEulerIntegrator
from tipf.integrators.imex import IMEXIntegrator, IMEXStepResult
from tipf.integrators.implicit_c import (
    ImplicitConcentrationOptions,
    ImplicitConcentrationResult,
    LinearlyImplicitConcentrationStage,
    default_implicit_c_rtol,
)
from tipf.integrators.operators import (
    FieldAdapter,
    HelmholtzOperator,
    LiftedDirichletOperator,
    StencilLaplacianOperator,
    StencilLaplacianOperator2D,
    VariableCoefficientHelmholtzOperator,
    scalar_layout,
)
from tipf.integrators.subcycle import (
    SubcycledConcentrationStage,
    SubcyclePolicy,
    SubcycleResult,
)

__all__ = [
    "FieldAdapter",
    "ForwardEulerIntegrator",
    "HelmholtzOperator",
    "IMEXIntegrator",
    "IMEXStepResult",
    "ImplicitConcentrationOptions",
    "ImplicitConcentrationResult",
    "LiftedDirichletOperator",
    "LinearlyImplicitConcentrationStage",
    "StencilLaplacianOperator",
    "StencilLaplacianOperator2D",
    "SubcyclePolicy",
    "SubcycleResult",
    "SubcycledConcentrationStage",
    "TimeIntegrator",
    "VariableCoefficientHelmholtzOperator",
    "default_implicit_c_rtol",
    "scalar_layout",
]
