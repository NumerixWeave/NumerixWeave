"""Bridge from the ``log_strain_associative`` YAML model to the ``HenckyAssociativePlasticity`` brick.

Entry points: ``criterion_component`` (material-frame criterion from a ``Criterion:``
block, default J2), ``behaviour_config`` and the table marker ``LogStrainAssociative``.
Criteria own no orientation; stress is raw tensorial Voigt ``(xx, yy, zz, xy, xz, yz)``.
Yld cards stay in physical source order ``(c12, ..., c66)``; the criterion maps the shears.
"""

# No ``from __future__ import annotations``: it breaks ``ti.template()`` resolution.
from collections.abc import Mapping
from types import MappingProxyType

import taichi as ti

# Load-bearing import: registers HenckyAssociativePlasticity (``import ticonstit.bricks`` does not).
from .bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
from .constitutive_palette import criterion_param_schema
from .criteria import (
    Hill48Criterion,
    J2Criterion,
    NixonCriterion,
    NixonParams,
    Yld2004Criterion,
    Yld2004Params,
    Yld2011Criterion,
    Yld2011Params,
)

FINITE_STRAIN_BEHAVIOUR_NAME = "HenckyAssociativePlasticity"

FINITE_STRAIN_MODEL_NAME = "log_strain_associative"

#: Criterion used when the ``HyperElastic`` block has no (or a ``None``) ``Criterion``.
DEFAULT_CRITERION_CONFIG = MappingProxyType({"model": "j2"})


def _flatten_criterion_config(criterion_config):
    """Flatten ``{"model", ...}`` or ``{"model", "params": {...}}`` into one mapping.

    A key given in both places raises rather than letting one silently win.
    """

    if not isinstance(criterion_config, Mapping):
        raise TypeError(
            f"Criterion configuration must be a mapping, got {type(criterion_config).__name__}."
        )
    nested = criterion_config.get("params")
    flat = {key: value for key, value in criterion_config.items() if key != "params"}
    if nested is None:
        return flat
    if not isinstance(nested, Mapping):
        raise TypeError(f"Criterion 'params' must be a mapping, got {type(nested).__name__}.")
    duplicated = sorted(set(nested) & set(flat))
    if duplicated:
        raise ValueError(
            f"Criterion parameter(s) {duplicated} are given both inline and "
            "under 'params'; declare each parameter exactly once."
        )
    return {**flat, **nested}


def _criterion_optional_kwargs(config, criterion_name, required, optional):
    """Return the optional constructor kwargs; missing required or unknown keys raise.

    ``None`` counts as absent for required keys.
    """

    if not isinstance(config, Mapping):
        raise TypeError(f"Criterion configuration must be a mapping, got {type(config).__name__}.")
    missing = [key for key in required if config.get(key) is None]
    if missing:
        raise ValueError(
            f"Criterion {criterion_name!r} is missing required parameter(s) "
            f"{missing}; expected all of {list(required)}."
        )
    accepted = {"model", *required, *optional}
    unknown = sorted(set(config) - accepted)
    if unknown:
        raise ValueError(
            f"Criterion {criterion_name!r} does not accept parameter(s) "
            f"{unknown}; accepted keys are {sorted(accepted)}."
        )
    return {key: config[key] for key in optional if config.get(key) is not None}


def _j2_criterion(config, *, ti_type):
    """Parameter-free von Mises criterion (``ti_type`` is not a J2 ctor arg)."""

    _criterion_optional_kwargs(config, "j2", (), ())
    return J2Criterion()


def _hill48_criterion(config, *, ti_type):
    """Hill 1948 from flat ``(F, G, H, L, M, N)``; ``L -> yz``, ``M -> xz``, ``N -> xy``."""

    schema = criterion_param_schema("hill48")
    _criterion_optional_kwargs(config, "hill48", schema.required, ())
    coeffs = tuple(config[name] for name in schema.param_names)
    return Hill48Criterion(coeffs, ti_type)


def _yld2004_criterion(config, *, ti_type):
    """Yld2004-18p criterion from a physical source-order card."""

    optional = ("derivative_backend", "eigenvalue_gap_tolerance")
    kwargs = _criterion_optional_kwargs(
        config, "yld2004_18p", ("exponent", "coefficients"), optional
    )
    params = Yld2004Params(exponent=config["exponent"], coefficients=config["coefficients"])
    return Yld2004Criterion(params, ti_type, **kwargs)


def _yld2011_criterion(config, *, ti_type):
    """Yld2011-27p criterion from a physical source-order card."""

    optional = ("derivative_backend", "eigenvalue_gap_tolerance")
    kwargs = _criterion_optional_kwargs(
        config, "yld2011_27p", ("exponent", "coefficients"), optional
    )
    params = Yld2011Params(exponent=config["exponent"], coefficients=config["coefficients"])
    return Yld2011Criterion(params, ti_type, **kwargs)


_NIXON_CARD_KEYS = (
    "peeq_knots",
    "a2_values",
    "a3_values",
    "a4_values",
    "c_values",
    "a1",
    "a5",
    "a6",
)


def _nixon_criterion(config, *, ti_type):
    """Nixon J2-J3 criterion from a six-knot coefficient card."""

    kwargs = _criterion_optional_kwargs(
        config, "nixon_j2j3", _NIXON_CARD_KEYS, ("validate_admissibility",)
    )
    params = NixonParams(**{key: config[key] for key in _NIXON_CARD_KEYS})
    return NixonCriterion(params, ti_type, **kwargs)


# Load-time table: no criterion name is ever branched on inside a kernel.
_CRITERION_CONSTRUCTORS = MappingProxyType(
    {
        "j2": _j2_criterion,
        "hill48": _hill48_criterion,
        "yld2004_18p": _yld2004_criterion,
        "yld2011_27p": _yld2011_criterion,
        "nixon_j2j3": _nixon_criterion,
    }
)

#: Must equal the brick's ``compatibility.criteria`` (asserted by test, not at import).
SUPPORTED_CRITERIA = frozenset(_CRITERION_CONSTRUCTORS)


def criterion_component(criterion_config=None, *, ti_type=ti.f64):
    """Construct the material-frame criterion from a ``HyperElastic.Criterion`` block.

    ``None``, ``{}`` or ``model: None`` select J2; any other non-mapping raises
    ``TypeError`` and an unknown ``model`` raises ``ValueError`` (never a silent
    von Mises fallback). ``ti_type`` matters: Yld finite-difference steps and gap
    tolerances depend on it.
    """

    if criterion_config is None:
        config = dict(DEFAULT_CRITERION_CONFIG)
    else:
        config = _flatten_criterion_config(criterion_config)
    declared_model = config.get("model")
    if declared_model is None:
        declared_model = DEFAULT_CRITERION_CONFIG["model"]
    name = str(declared_model).lower()
    try:
        constructor = _CRITERION_CONSTRUCTORS[name]
    except KeyError:
        raise ValueError(
            f"Criterion model {name!r} is not recognized for finite-strain "
            f"model {FINITE_STRAIN_MODEL_NAME!r}. "
            f"Available: {sorted(SUPPORTED_CRITERIA)}"
        ) from None
    return constructor(config, ti_type=ti_type)


def behaviour_config(model_config):
    """Shallow copy of the ``HyperElastic`` block with ``model`` set to the registered brick name."""

    if not isinstance(model_config, Mapping):
        raise TypeError(
            "HyperElastic model configuration must be a mapping, got "
            f"{type(model_config).__name__}."
        )
    return {**model_config, "model": FINITE_STRAIN_BEHAVIOUR_NAME}


class LogStrainAssociative:
    """Table marker for ``log_strain_associative``; never instantiated.

    Keeps the finite-strain table authoritative over the YAML name while the
    built object is the registered brick :attr:`BEHAVIOUR_NAME`. ``__init__`` raises
    so a builder path that falls through to ``cls(**params)`` fails loudly.
    """

    BEHAVIOUR_NAME = FINITE_STRAIN_BEHAVIOUR_NAME
    #: For introspection only; construction goes through the registry.
    BEHAVIOUR_CLASS = HenckyAssociativePlasticityBlock

    def __init__(self, *args, **kwargs):
        raise TypeError(
            f"{type(self).__name__} is a table marker for the "
            f"{FINITE_STRAIN_MODEL_NAME!r} YAML model, not a constitutive law; "
            "it is never instantiated. Build the model through "
            "ticonstit.Mat_Obj_builder.build_material(...) / "
            "build_hyperelastic_objects(...), which composes the registered "
            f"{FINITE_STRAIN_BEHAVIOUR_NAME!r} behaviour brick."
        )


__all__ = [
    "DEFAULT_CRITERION_CONFIG",
    "FINITE_STRAIN_BEHAVIOUR_NAME",
    "FINITE_STRAIN_MODEL_NAME",
    "SUPPORTED_CRITERIA",
    "LogStrainAssociative",
    "behaviour_config",
    "criterion_component",
]
