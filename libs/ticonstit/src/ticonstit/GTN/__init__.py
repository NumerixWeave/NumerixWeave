"""GTN (Gurson-Tvergaard-Needleman) hook objects injected into the GTN stress integrator.

Hooks are ``@ti.data_oriented`` objects whose ``@ti.func`` methods inline into the
integrator kernel: ``FStarTvergaard`` (f*), nucleation (``StrainNucleationGaussian``,
``StressNucleationGaussian``, ``ZeroNucleation``, ``NucleationBundle``), ``GursonGrowth``,
the cosh potential ``GursonTvergaardNeedleman``, and the generalized anisotropic
family (``GeneralizedGTNParams``, ``GeneralizedAnisotropicGTNPotential``).
"""

from ticonstit.GTN.fstar_models import FStarTvergaard
from ticonstit.GTN.generalized_anisotropic import (
    GeneralizedAnisotropicGTNPotential,
    GeneralizedGTNParams,
)
from ticonstit.GTN.nucleation_models import (
    NucleationBundle,
    StrainNucleationGaussian,
    StressNucleationGaussian,
    ZeroNucleation,
)
from ticonstit.GTN.porous_potential import GursonTvergaardNeedleman
from ticonstit.GTN.void_growth import GursonGrowth

__all__ = [
    "FStarTvergaard",
    "GeneralizedAnisotropicGTNPotential",
    "GeneralizedGTNParams",
    "GursonGrowth",
    "GursonTvergaardNeedleman",
    "NucleationBundle",
    "StrainNucleationGaussian",
    "StressNucleationGaussian",
    "ZeroNucleation",
]
