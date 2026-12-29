"""Preconditioners module - physics-based preconditioners."""

from .Eps_hom import EpsHom, HomogeneousElasticGreenPreconditioner
from .Eps_hom_damage import DamageAwareJFFTPreconditioner, EpsHomDamage
from .slab_green import SlabElasticGreenPreconditioner, SlabGreenJacobiPreconditioner

__all__ = [
    "DamageAwareJFFTPreconditioner",
    "EpsHom",
    "EpsHomDamage",
    "HomogeneousElasticGreenPreconditioner",
    "SlabElasticGreenPreconditioner",
    "SlabGreenJacobiPreconditioner",
]
