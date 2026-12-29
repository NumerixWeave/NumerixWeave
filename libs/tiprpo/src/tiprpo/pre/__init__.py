"""Curated preprocessing API; import public symbols from here, not the subpackages."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "CohesiveInsertion",
    "CompositeBoxelBundleParams",
    "DamagePattern",
    "DamagePatterns3D",
    "DamageSeeder",
    "FinePhaseLabels",
    "MeshTopology",
    "MicrostructureConfig",
    "OrderParameterVoxelParams",
    "PFAT1SeederFFT",
    "PFAT1SeedingResult",
    "PFAT2SeederFFT",
    "PFAT2SeedingResult",
    "PFCZMSeederFFT",
    "PFCZMSeedingResult",
    "PF_PatternSeeder",
    "PairResultEntry",
    "PatternRunResult",
    "QuadratureTable",
    "RandomSpheresParams",
    "UniformNodeGrid",
    "VoxelFileParams",
    "damage_profile",
    "draw_gaussians_with_poisson",
    "evaluate_time_varying",
    "insert_cohesive_interface",
    "order_parameter_voxel",
    "point_set_box",
    "poisson_disk_3d",
    "random_spheres",
    "seed_damage_with_gaussians",
    "voxel_file",
    "voxel_file_spacing",
    "write_cohesive_mesh",
]

_EXPORTS = {
    "CohesiveInsertion": ("tiprpo.pre.mesh.cohesive_insertion", "CohesiveInsertion"),
    "insert_cohesive_interface": (
        "tiprpo.pre.mesh.cohesive_insertion",
        "insert_cohesive_interface",
    ),
    "point_set_box": ("tiprpo.pre.mesh.cohesive_insertion", "point_set_box"),
    "write_cohesive_mesh": ("tiprpo.pre.mesh.cohesive_insertion", "write_cohesive_mesh"),
    "CompositeBoxelBundleParams": (
        "tiprpo.pre.microstructure",
        "CompositeBoxelBundleParams",
    ),
    "DamagePattern": ("tiprpo.pre.damage_seeding", "DamagePattern"),
    "DamagePatterns3D": ("tiprpo.pre.damage_seeding", "DamagePatterns3D"),
    "DamageSeeder": ("tiprpo.pre.damage_seeding", "DamageSeeder"),
    "FinePhaseLabels": ("tiprpo.pre.microstructure", "FinePhaseLabels"),
    "MeshTopology": ("tiprpo.pre.mesh.topology", "MeshTopology"),
    "MicrostructureConfig": ("tiprpo.pre.microstructure", "MicrostructureConfig"),
    "OrderParameterVoxelParams": ("tiprpo.pre.microstructure", "OrderParameterVoxelParams"),
    "PairResultEntry": ("tiprpo.pre.microstructure", "PairResultEntry"),
    "PFAT1SeederFFT": ("tiprpo.pre.damage_seeding", "PFAT1SeederFFT"),
    "PFAT1SeedingResult": ("tiprpo.pre.damage_seeding", "PFAT1SeedingResult"),
    "PFAT2SeederFFT": ("tiprpo.pre.damage_seeding", "PFAT2SeederFFT"),
    "PFAT2SeedingResult": ("tiprpo.pre.damage_seeding", "PFAT2SeedingResult"),
    "PFCZMSeederFFT": ("tiprpo.pre.damage_seeding", "PFCZMSeederFFT"),
    "PFCZMSeedingResult": ("tiprpo.pre.damage_seeding", "PFCZMSeedingResult"),
    "PF_PatternSeeder": ("tiprpo.pre.damage_seeding", "PF_PatternSeeder"),
    "PatternRunResult": ("tiprpo.pre.damage_seeding", "PatternRunResult"),
    "QuadratureTable": ("tiprpo.pre.mesh.quadrature_table", "QuadratureTable"),
    "RandomSpheresParams": ("tiprpo.pre.microstructure", "RandomSpheresParams"),
    "UniformNodeGrid": ("tiprpo.pre.damage_seeding", "UniformNodeGrid"),
    "VoxelFileParams": ("tiprpo.pre.microstructure", "VoxelFileParams"),
    "damage_profile": ("tiprpo.pre.damage_seeding", "damage_profile"),
    "draw_gaussians_with_poisson": ("tiprpo.pre.damage_seeding", "draw_gaussians_with_poisson"),
    "evaluate_time_varying": ("tiprpo.pre.loading", "evaluate_time_varying"),
    "order_parameter_voxel": ("tiprpo.pre.microstructure", "order_parameter_voxel"),
    "poisson_disk_3d": ("tiprpo.pre.damage_seeding", "poisson_disk_3d"),
    "random_spheres": ("tiprpo.pre.microstructure", "random_spheres"),
    "seed_damage_with_gaussians": ("tiprpo.pre.damage_seeding", "seed_damage_with_gaussians"),
    "voxel_file": ("tiprpo.pre.microstructure", "voxel_file"),
    "voxel_file_spacing": ("tiprpo.pre.microstructure", "voxel_file_spacing"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve the curated public surface without eager optional imports."""
    try:
        module_name, exported_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), exported_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose the documented API to interactive inspection."""
    return sorted([*globals(), *__all__])
