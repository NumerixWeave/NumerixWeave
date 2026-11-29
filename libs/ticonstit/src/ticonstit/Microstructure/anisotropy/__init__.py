"""Anisotropy strategy kernels: ``AnisotropyKernel``, ``IsotropicAnisotropy``, ``CubicAnisotropy``.

Callers dispatch with ``ti.static(isinstance(kernel, IsotropicAnisotropy))`` so the
isotropic case compiles the anisotropic branch away.
"""

from ticonstit.Microstructure.anisotropy.base import AnisotropyKernel
from ticonstit.Microstructure.anisotropy.cubic import CubicAnisotropy
from ticonstit.Microstructure.anisotropy.isotropic import IsotropicAnisotropy

__all__ = [
    "AnisotropyKernel",
    "CubicAnisotropy",
    "IsotropicAnisotropy",
]
