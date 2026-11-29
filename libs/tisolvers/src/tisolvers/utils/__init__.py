"""Reusable layout, reduction, and mixed-vector utilities."""

from .compatible_basis import CompatibleCoordinateBasis, independent_compatible_basis
from .energy_block import EnergyBlockNorms, EnergyBlockVector, EnergyVectorSpace
from .energy_block_ti import TaichiEnergyBlockVector

__all__ = [
    "CompatibleCoordinateBasis",
    "EnergyBlockNorms",
    "EnergyBlockVector",
    "EnergyVectorSpace",
    "TaichiEnergyBlockVector",
    "independent_compatible_basis",
]
