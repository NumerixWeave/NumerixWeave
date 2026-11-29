"""Pre-seed the phase-field damage variable ``phi`` (a.k.a. ``d``) before a run.

Pattern seeders (``PF_PatternSeeder``, ``PFCZMSeederFFT``, ``SeederFactory`` from
``DamageSeedingConfig``) solve ``div(q) + Q(d) = 0`` on a local FFT grid; the
Gaussian-blob seeders (``DamageSeeder``, ``seed_damage_with_gaussians``) are
Taichi-backed and resolved lazily, so importing this package never imports Taichi.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .factory import SeederFactory
from .pattern_seeder import PatternRunResult, PF_PatternSeeder
from .patterns import DamagePattern, DamagePatterns3D, damage_profile
from .pf_at import PFAT1SeederFFT, PFAT1SeedingResult, PFAT2SeederFFT, PFAT2SeedingResult
from .pf_czm import PFCZMSeederFFT
from .quality import PFCZMSeedingResult
from .resolution import (
    MIN_SEED_ELL_OVER_H,
    SEED_FAMILIES,
    check_seed_family,
    check_seed_resolution,
    seed_node_spacing,
)
from .schema import DamageSeedingConfig

if TYPE_CHECKING:
    from .gaussian import (
        DamageSeeder,
        UniformNodeGrid,
        draw_gaussians_with_poisson,
        poisson_disk_3d,
        seed_damage_with_gaussians,
    )

__all__ = [
    "MIN_SEED_ELL_OVER_H",
    "SEED_FAMILIES",
    "DamagePattern",
    "DamagePatterns3D",
    "DamageSeeder",
    "DamageSeedingConfig",
    "PFAT1SeederFFT",
    "PFAT1SeedingResult",
    "PFAT2SeederFFT",
    "PFAT2SeedingResult",
    "PFCZMSeederFFT",
    "PFCZMSeedingResult",
    "PF_PatternSeeder",
    "PatternRunResult",
    "SeederFactory",
    "UniformNodeGrid",
    "check_seed_family",
    "check_seed_resolution",
    "damage_profile",
    "draw_gaussians_with_poisson",
    "poisson_disk_3d",
    "seed_damage_with_gaussians",
    "seed_node_spacing",
]

#: Resolved on first access (PEP 562): app config layers import this package
#: and must stay Taichi-free at import time.
_GAUSSIAN_EXPORTS = frozenset(
    {
        "DamageSeeder",
        "UniformNodeGrid",
        "draw_gaussians_with_poisson",
        "poisson_disk_3d",
        "seed_damage_with_gaussians",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily resolve the Gaussian-blob (Taichi) surface without eager imports."""
    if name == "gaussian":
        return import_module(f"{__name__}.gaussian")
    if name in _GAUSSIAN_EXPORTS:
        value = getattr(import_module(f"{__name__}.gaussian"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Expose the documented API to interactive inspection."""
    return sorted({*globals(), *__all__})
