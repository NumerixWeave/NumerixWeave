"""Factories that turn typed config sections into runtime objects.

Thin adapters only: numerics live in ticonstit/tisolvers, I/O and microstructure in tiprpo.
"""

from __future__ import annotations

from tifft.Sim_managers.factories.fft_backend_factory import (
    FFTBackend,
    FFTBackendFactory,
)
from tifft.Sim_managers.factories.grid_factory import GridFactory, GridMetadata
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.factories.microstructure_factory import (
    MicrostructureFactory,
)
from tifft.Sim_managers.factories.operator_factory import OperatorFactory
from tifft.Sim_managers.factories.output_factory import (
    OutputFactory,
    TifftOutputManager,
)
from tifft.Sim_managers.factories.solver_factory import (
    BOX_CONSTRAINED_DAMAGE_SOLVERS,
    SolverBundle,
    SolverFactory,
    imposes_damage_bounds,
)

__all__ = [
    "BOX_CONSTRAINED_DAMAGE_SOLVERS",
    "FFTBackend",
    "FFTBackendFactory",
    "GridFactory",
    "GridMetadata",
    "MaterialFactory",
    "MicrostructureFactory",
    "OperatorFactory",
    "OutputFactory",
    "SolverBundle",
    "SolverFactory",
    "TifftOutputManager",
    "imposes_damage_bounds",
]
