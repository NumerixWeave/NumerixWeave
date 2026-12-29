"""Voxel-domain partitioning for tifft; implementation in ``material_domain_manager``."""

from __future__ import annotations

from tifft.domains.material_domain_manager import (
    PHYS_ASB,
    PHYS_ELASTIC,
    PHYS_EOS,
    PHYS_PFF,
    PHYS_PLASTIC,
    PHYS_SPALL,
    CompositeCohesiveDomainData,
    CompositeMixtureDomainData,
    CompositePairDomainData,
    DofMap,
    GlobalMaterialFacts,
    MaterialDomainManager,
    VoxelDomain,
    YarnCohesiveDomainData,
)

__all__ = [
    "PHYS_ASB",
    "PHYS_ELASTIC",
    "PHYS_EOS",
    "PHYS_PFF",
    "PHYS_PLASTIC",
    "PHYS_SPALL",
    "CompositeCohesiveDomainData",
    "CompositeMixtureDomainData",
    "CompositePairDomainData",
    "DofMap",
    "GlobalMaterialFacts",
    "MaterialDomainManager",
    "VoxelDomain",
    "YarnCohesiveDomainData",
]
