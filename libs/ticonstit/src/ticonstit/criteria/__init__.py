"""Yield criteria: the immutable name table ``CRITERION_TABLE`` and the shipped classes.

Table entries are unbound :class:`CriterionSpec` s; :func:`bind_criterion` returns a
new table. Criteria are compile-time template objects; there is no runtime dispatch id.
"""

from types import MappingProxyType

from .base import (
    CRITERION_DEVICE_CONTRACT,
    RAW_TENSORIAL_VOIGT_ORDER,
    CriterionDeviceContract,
    CriterionProtocol,
    CriterionSpec,
    CriterionTraits,
    bind_criterion,
    criterion_param_values,
    is_scalar_placeholder,
    make_criterion_param_field,
    validate_criterion_type,
    validate_parameter_mapping,
)
from .hill48 import Hill48Criterion
from .j2 import J2Criterion
from .nixon_j2j3 import NixonCriterion, NixonParams
from .yld2004 import Yld2004Criterion, Yld2004Params
from .yld2011 import Yld2011Criterion, Yld2011Params

_FIXED_TRAITS = CriterionTraits()
_NIXON_TRAITS = CriterionTraits(evolving=True, asymmetric=True)

CRITERION_TABLE = MappingProxyType(
    {
        "j2": CriterionSpec("j2", _FIXED_TRAITS),
        "hill48": CriterionSpec("hill48", _FIXED_TRAITS),
        "yld2004_18p": CriterionSpec("yld2004_18p", _FIXED_TRAITS),
        "yld2011_27p": CriterionSpec("yld2011_27p", _FIXED_TRAITS),
        "nixon_j2j3": CriterionSpec("nixon_j2j3", _NIXON_TRAITS),
    }
)

__all__ = [
    "CRITERION_DEVICE_CONTRACT",
    "CRITERION_TABLE",
    "RAW_TENSORIAL_VOIGT_ORDER",
    "CriterionDeviceContract",
    "CriterionProtocol",
    "CriterionSpec",
    "CriterionTraits",
    "Hill48Criterion",
    "J2Criterion",
    "NixonCriterion",
    "NixonParams",
    "Yld2004Criterion",
    "Yld2004Params",
    "Yld2011Criterion",
    "Yld2011Params",
    "bind_criterion",
    "criterion_param_values",
    "is_scalar_placeholder",
    "make_criterion_param_field",
    "validate_criterion_type",
    "validate_parameter_mapping",
]
