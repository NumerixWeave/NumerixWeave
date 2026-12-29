"""Config sub-package: the Pydantic v2 :class:`SimConfig` root model, its block models
and the :func:`load_sim_config` YAML/JSON loader.
"""

from __future__ import annotations

from tipf.Sim_managers.config.loader import (
    SUPPORTED_VERSIONS,
    ConfigError,
    ConfigLoader,
    load_sim_config,
)
from tipf.Sim_managers.config.schema import (
    DEFAULT_TEMPERATURE_K,
    AnisotropyConfig,
    BCConfig,
    BCKind,
    FaceBCConfig,
    FaceName,
    FieldBCConfig,
    GridConfig,
    MaterialsConfig,
    OptimizationConfig,
    OutputConfig,
    ParallelConfig,
    PhaseInteractionParams,
    PhaseSpeciesParams,
    PhysicsConfig,
    RestartConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
    resolve_initial_condition,
    resolve_temperature,
)

__all__ = [
    "DEFAULT_TEMPERATURE_K",
    "SUPPORTED_VERSIONS",
    "AnisotropyConfig",
    "BCConfig",
    "BCKind",
    "ConfigError",
    "ConfigLoader",
    "FaceBCConfig",
    "FaceName",
    "FieldBCConfig",
    "GridConfig",
    "MaterialsConfig",
    "OptimizationConfig",
    "OutputConfig",
    "ParallelConfig",
    "PhaseInteractionParams",
    "PhaseSpeciesParams",
    "PhysicsConfig",
    "RestartConfig",
    "SimConfig",
    "SolverConfig",
    "TimeConfig",
    "load_sim_config",
    "resolve_initial_condition",
    "resolve_temperature",
]
