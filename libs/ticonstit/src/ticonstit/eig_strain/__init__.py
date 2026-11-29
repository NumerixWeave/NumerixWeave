"""Eigenstrains: stress-free strains removed from the kinematics before any constitutive law.

``ThermalExpansion`` (driver: temperature) is the first contribution; ``EigenstrainBundle``
sums contributions at compile time (``ZeroEigenstrain`` is the empty one) and
``EigenstrainCoupling`` is the adapter an integrator calls just before its stress update.
Importing this package creates no Taichi objects.
"""

from .base import (
    EIGENSTRAIN_DEVICE_CONTRACT,
    RAW_TENSORIAL_VOIGT_ORDER,
    EigenstrainDeviceContract,
    PrincipalEigenstrain,
    validate_eigenstrain_type,
)
from .bundle import MODES, EigenstrainBundle, ZeroEigenstrain
from .coupling import EigenstrainCoupling
from .thermal import (
    ISOTROPIC_ALPHA_KEY,
    PRINCIPAL_ALPHA_KEY,
    STRESS_FREE_TEMPERATURE_KEY,
    ThermalExpansion,
)

__all__ = [
    "EIGENSTRAIN_DEVICE_CONTRACT",
    "ISOTROPIC_ALPHA_KEY",
    "MODES",
    "PRINCIPAL_ALPHA_KEY",
    "RAW_TENSORIAL_VOIGT_ORDER",
    "STRESS_FREE_TEMPERATURE_KEY",
    "EigenstrainBundle",
    "EigenstrainCoupling",
    "EigenstrainDeviceContract",
    "PrincipalEigenstrain",
    "ThermalExpansion",
    "ZeroEigenstrain",
    "validate_eigenstrain_type",
]
