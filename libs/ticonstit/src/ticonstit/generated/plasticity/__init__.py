"""Hand-authored transitional plasticity-law carriers; provenance is in ``../_manifest.json``.

Re-exports the six carrier classes. ``JohnsonCook`` here registers as
``"JohnsonCookGenerated"`` and owns the Johnson–Cook formulas;
``Stress_models.PlasticityModels.JohnsonCook`` (``"JohnsonCook"``) is its deprecated alias.
"""

from ticonstit.generated.plasticity.armstrong_frederick import ArmstrongFrederick
from ticonstit.generated.plasticity.chaboche import Chaboche
from ticonstit.generated.plasticity.johnson_cook import JohnsonCook
from ticonstit.generated.plasticity.swift_voce import SwiftVoce
from ticonstit.generated.plasticity.tabulated_isotropic import TabulatedIsotropic
from ticonstit.generated.plasticity.zerilli_armstrong import ZerilliArmstrong

__all__ = [
    "ArmstrongFrederick",
    "Chaboche",
    "JohnsonCook",
    "SwiftVoce",
    "TabulatedIsotropic",
    "ZerilliArmstrong",
]
