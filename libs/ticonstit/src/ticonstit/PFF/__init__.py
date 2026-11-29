"""Phase-field fracture models, strain-energy splits and anisotropic length-scale helpers."""

from .aniso_ell import (
    ell_axes_are_isotropic,
    ell_field_from_gradient,
    ell_of_direction,
    ell_ratio_field,
    normalize_ell_axes,
    surface_energy_per_area,
)
from .decomposition_adapter import ASB, COUPLED, SPALL
from .normalize_pf_params import normalize_pf_params
from .SEdecomposition import StrainEnergyDecomposition
from .UniPF_Frac import UniPF_Frac

__all__ = [
    "ASB",
    "COUPLED",
    "SPALL",
    "StrainEnergyDecomposition",
    "UniPF_Frac",
    "ell_axes_are_isotropic",
    "ell_field_from_gradient",
    "ell_of_direction",
    "ell_ratio_field",
    "normalize_ell_axes",
    "normalize_pf_params",
    "surface_energy_per_area",
]
