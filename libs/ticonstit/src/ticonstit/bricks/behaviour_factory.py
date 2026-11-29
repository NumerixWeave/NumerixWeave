"""Registry-backed host construction of complete behaviours (``build_*_behaviour``).

Resolves normalized behaviour/criterion configuration only: no material parsing, constitutive
equation, orientation transform, field allocation or kernel dispatch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from inspect import signature
from typing import Any

from ticonstit import registry
from ticonstit.criteria import criterion_param_values

from .behaviour_contracts import (
    EVP_BEHAVIOUR_CONTRACT,
    FINITE_STRAIN_BEHAVIOUR_CONTRACT,
    BehaviourCompatibility,
)
from .substepping import SubstepPolicy

DEFAULT_EVP_BEHAVIOUR_BY_CRITERION = {
    "j2": "J2RadialReturn",
    "hill48": "AssociativeAnisotropicPlasticity",
    "yld2004_18p": "AssociativeAnisotropicPlasticity",
    "yld2011_27p": "AssociativeAnisotropicPlasticity",
    "nixon_j2j3": "AssociativeAnisotropicPlasticity",
}

_EVP_BEHAVIOUR_OPTIONS = {
    "J2RadialReturn": frozenset(
        {
            "max_iter",
            "tol",
            "armijo_max_iter",
            "armijo_alpha",
            "max_substeps",
            "cut_factor",
        }
    ),
    "AssociativeAnisotropicPlasticity": frozenset(
        {
            "max_iter",
            "rel_tol",
            "abs_tol",
            "line_search_steps",
            "derivative_mode",
            "substepping",
        }
    ),
}


def _config_block(material: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    block = material.get(name)
    if block is None:
        return {}
    if not isinstance(block, Mapping):
        raise TypeError(f"{name} must be a normalized mapping, got {type(block).__name__}.")
    return block


def _criterion_name_from_material(material: Mapping[str, Any]) -> str:
    criterion = _config_block(material, "Criterion")
    return str(criterion.get("model", "j2")).lower()


def _component_name(component: object, *, role: str) -> str:
    if isinstance(component, str):
        return component.lower()
    if isinstance(component, Mapping):
        value = component.get("model", component.get("name"))
        if value is not None:
            return str(value).lower()
    for attribute in ("model", "name"):
        value = getattr(component, attribute, None)
        if value is not None:
            return str(value).lower()
    raise ValueError(f"Normalized {role} component must expose a model or name.")


def _normalize_evp_behaviour_options(
    material: Mapping[str, Any], *, behaviour_name: str
) -> dict[str, Any]:
    """Validate and normalize the explicit behaviour solver options."""

    # see lesson L106
    behaviour = _config_block(material, "Behaviour")
    unknown_fields = sorted(set(behaviour).difference({"model", "options"}))
    if unknown_fields:
        raise ValueError(f"Unsupported Behaviour field(s): {unknown_fields}.")

    # Schemas serialize an options-less Behaviour as ``options: None``; treat it as empty.
    raw_options = behaviour.get("options")
    if raw_options is None:
        raw_options = {}
    if not isinstance(raw_options, Mapping):
        raise TypeError(
            f"Behaviour.options must be a normalized mapping, got {type(raw_options).__name__}."
        )
    supported = _EVP_BEHAVIOUR_OPTIONS.get(behaviour_name, frozenset())
    unknown_options = sorted(set(raw_options).difference(supported))
    if unknown_options:
        raise ValueError(
            f"Unsupported {behaviour_name} option(s): {unknown_options}; "
            f"supported={sorted(supported)}."
        )

    options = dict(raw_options)
    if "substepping" in options:
        substepping = options.pop("substepping")
        if not isinstance(substepping, Mapping):
            raise TypeError(
                "Behaviour.options.substepping must be a normalized mapping, got "
                f"{type(substepping).__name__}."
            )
        unknown_substepping = sorted(set(substepping).difference({"max_substeps", "cut_factor"}))
        if unknown_substepping:
            raise ValueError(
                f"Unsupported Behaviour.options.substepping field(s): {unknown_substepping}."
            )
        options["substep_policy"] = SubstepPolicy(**substepping)
    return options


def infer_evp_behaviour_name(material: Mapping[str, Any]) -> str:
    """Choose the explicit EVP brick or the criterion-compatible default."""

    if not isinstance(material, Mapping):
        raise TypeError(f"material must be a normalized mapping, got {type(material).__name__}.")
    behaviour = _config_block(material, "Behaviour")
    if behaviour.get("model") is not None:
        return str(behaviour["model"])

    criterion_name = _criterion_name_from_material(material)
    try:
        return DEFAULT_EVP_BEHAVIOUR_BY_CRITERION[criterion_name]
    except KeyError:
        raise ValueError(f"No default EVP behaviour for criterion {criterion_name!r}.") from None


def validate_evp_behaviour_compatibility(
    material: Mapping[str, Any], *, behaviour_name: str | None = None
) -> str:
    """Resolve the EVP behaviour name and check Criterion/Behaviour compatibility and options.

    Constructs nothing and allocates no Taichi field; a material without Criterion/Behaviour
    blocks resolves to ``"J2RadialReturn"``. Returns the resolved behaviour name.
    """

    if behaviour_name is None:
        behaviour_name = infer_evp_behaviour_name(material)
    spec = _registered_behaviour(behaviour_name, EVP_BEHAVIOUR_CONTRACT)
    criterion_name = _criterion_name_from_material(material)
    compatibility = getattr(spec.cls, "compatibility", None)
    if not isinstance(compatibility, BehaviourCompatibility) or not compatibility.criteria:
        raise ValueError(
            f"Brick {behaviour_name!r} must declare valid non-empty "
            "BehaviourCompatibility metadata."
        )
    if criterion_name not in compatibility.criteria:
        raise ValueError(
            f"Brick {behaviour_name!r} is not compatible with criterion "
            f"{criterion_name!r}; supported={sorted(compatibility.criteria)}."
        )
    _normalize_evp_behaviour_options(material, behaviour_name=behaviour_name)
    return behaviour_name


def _registered_behaviour(name: str, expected_contract: str):
    spec = registry.get("brick", name)
    if spec.contract != expected_contract:
        raise ValueError(
            f"Brick {name!r} has contract {spec.contract!r}; expected {expected_contract!r}."
        )
    return spec


def _validate_compatibility(
    *,
    behaviour_name: str,
    behaviour_cls: type,
    criterion_name: str,
    criterion: object | None,
    stress_model: object | None,
    hardening: object | None,
) -> None:
    compatibility = getattr(behaviour_cls, "compatibility", None)
    if not isinstance(compatibility, BehaviourCompatibility) or not compatibility.criteria:
        raise ValueError(
            f"Brick {behaviour_name!r} must declare valid non-empty "
            "BehaviourCompatibility metadata."
        )
    if criterion_name not in compatibility.criteria:
        raise ValueError(
            f"Brick {behaviour_name!r} is not compatible with criterion "
            f"{criterion_name!r}; supported={sorted(compatibility.criteria)}."
        )
    if criterion is None:
        raise ValueError(f"Brick {behaviour_name!r} requires a criterion component.")
    if compatibility.requires_stress_model and stress_model is None:
        raise ValueError(f"Brick {behaviour_name!r} requires a stress_model component.")
    if compatibility.requires_hardening and hardening is None:
        raise ValueError(f"Brick {behaviour_name!r} requires a hardening component.")


def _construct(behaviour_name: str, contract: str, behaviour_cls: type, **kwargs):
    try:
        signature(behaviour_cls).bind(**kwargs)
    except TypeError as exc:
        raise TypeError(
            f"Brick {behaviour_name!r} does not satisfy {contract} constructor: {exc}"
        ) from None
    return behaviour_cls(**kwargs)


def build_evp_behaviour(
    material: Mapping[str, Any],
    *,
    stress_model: object,
    criterion: object,
    context: object,
):
    """Resolve and construct an ``EVPBehaviour_v1`` registered brick."""

    behaviour_name = infer_evp_behaviour_name(material)
    spec = _registered_behaviour(behaviour_name, EVP_BEHAVIOUR_CONTRACT)
    if criterion is None:
        raise ValueError(f"Brick {behaviour_name!r} requires a criterion component.")
    # Compatibility follows the component the brick will use; see lesson L105
    criterion_name = _component_name(criterion, role="criterion")
    _validate_compatibility(
        behaviour_name=behaviour_name,
        behaviour_cls=spec.cls,
        criterion_name=criterion_name,
        criterion=criterion,
        stress_model=stress_model,
        hardening=None,
    )
    options = _normalize_evp_behaviour_options(material, behaviour_name=behaviour_name)
    try:
        ti_type = context.ti_type
    except AttributeError:
        raise ValueError("EVP behaviour context must expose the selected ti_type.") from None
    return _construct(
        behaviour_name,
        EVP_BEHAVIOUR_CONTRACT,
        spec.cls,
        stress_model=stress_model,
        criterion=criterion,
        context=context,
        ti_type=ti_type,
        **options,
    )


def build_finite_strain_behaviour(
    model_config: Mapping[str, Any],
    *,
    criterion: object,
    hardening: object,
    context: object,
):
    """Resolve and construct a ``FiniteStrainBehaviour_v1`` registered brick."""

    if not isinstance(model_config, Mapping):
        raise TypeError(
            f"model_config must be a normalized mapping, got {type(model_config).__name__}."
        )
    if model_config.get("model") is None:
        raise ValueError("Finite-strain behaviour configuration requires model.")

    behaviour_name = str(model_config["model"])
    criterion_name = _component_name(criterion, role="criterion")
    if criterion_name == "nixon_j2j3":
        raise NotImplementedError(
            "Finite-strain criterion 'nixon_j2j3' is not ready; knot splitting, "
            "diagnostics, reference-substep agreement, and consistent tangent "
            "semantics are not implemented."
        )
    spec = _registered_behaviour(behaviour_name, FINITE_STRAIN_BEHAVIOUR_CONTRACT)
    _validate_compatibility(
        behaviour_name=behaviour_name,
        behaviour_cls=spec.cls,
        criterion_name=criterion_name,
        criterion=criterion,
        stress_model=None,
        hardening=hardening,
    )
    return _construct(
        behaviour_name,
        FINITE_STRAIN_BEHAVIOUR_CONTRACT,
        spec.cls,
        model_config=model_config,
        criterion=criterion,
        hardening=hardening,
        context=context,
    )


SPATIAL_POROUS_CORE_OPTIONS = frozenset(
    {
        "max_iter",
        "rel_tol",
        "abs_tol",
        "line_search_steps",
        "failure_partition_K",
        "failure_residual_tol",
        "failure_fraction_tol",
        "failure_max_bisections",
        "tol_phi",
    }
)


def spatial_porous_options(material):
    """Normalize only host construction options of the porous behaviour."""
    behaviour = _config_block(material, "Behaviour")
    unknown = sorted(set(behaviour) - {"model", "options"})
    if unknown:
        raise ValueError(f"Unsupported Behaviour field(s): {unknown}")
    raw = behaviour.get("options")
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise TypeError("Behaviour.options must be a normalized mapping")
    allowed = SPATIAL_POROUS_CORE_OPTIONS | {"mode", "rate_floor", "gtn_parameters", "pf_combined"}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unsupported spatial porous Behaviour.options: {unknown}")
    options = dict(raw)
    if options.get("mode", "implicit") not in ("implicit", "explicit"):
        raise ValueError("spatial porous mode must be implicit or explicit")
    if not isinstance(options.get("pf_combined", False), bool):
        raise TypeError("pf_combined must be bool")
    extra = options.get("gtn_parameters")
    if extra is not None and not isinstance(extra, Mapping):
        raise TypeError("Behaviour.options.gtn_parameters must be a mapping")
    return options


def spatial_porous_hardening(carrier, rate_floor=None):
    """Wrap a plastic carrier for the porous core, with the rate floor its law requires.

    Voce, PowerLawModel and PowerLawSimp keep the power-law adapter (rate factor
    ``(max(rate, floor)/edot0)^m``, default floor ``1e-12 edot0``). Johnson-Cook uses its own
    logarithmic rate factor with the floor at the reference rate ``edot0``: no rate effect
    below it, so the factor never drops below one. Any other carrier is refused.
    """
    from ticonstit.GTN.generalized_palette import (
        GeneralizedCarrierHardening,
        GeneralizedPowerLawHardening,
    )
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook

    if type(carrier) in GeneralizedPowerLawHardening.CARRIERS:
        return GeneralizedPowerLawHardening(carrier, rate_floor=rate_floor)
    if type(carrier) is JohnsonCook:
        if rate_floor is not None and rate_floor != carrier.edot0:
            raise ValueError(
                "Johnson-Cook porous hardening floors the rate at its reference rate edot0; "
                f"Behaviour.options.rate_floor={rate_floor!r} differs from edot0={carrier.edot0!r}"
            )
        return GeneralizedCarrierHardening(
            carrier, rate_floor=carrier.edot0, floor_at_reference_rate=True
        )
    raise TypeError(
        "Spatial porous hardening supports VoceHardening, PowerLawModel, PowerLawSimp and "
        f"JohnsonCook carriers; got {type(carrier).__name__}"
    )


def spatial_porous_heat_factor(stress_model):
    """``QT / (rho cp)`` of the adiabatic heating, or 0.0 when ``QT_factor`` is zero.

    ``rho`` is the dense matrix density (``Elastic.rho``) and ``cp`` the specific heat; both
    must be finite and positive when heating is on.
    """
    thermal = getattr(stress_model, "thermal", None)
    qt = float(getattr(thermal, "QT", 0.0) or 0.0)
    if qt == 0.0:
        return 0.0
    rho = float(getattr(stress_model.elastic, "rho", 0.0) or 0.0)
    cp = float(getattr(thermal, "Cp", 0.0) or 0.0)
    if not math.isfinite(qt) or qt < 0.0:
        raise ValueError(f"QT_factor must be finite and nonnegative (got {qt!r})")
    if not (math.isfinite(rho) and rho > 0.0 and math.isfinite(cp) and cp > 0.0):
        raise ValueError(
            "Adiabatic heating (QT_factor > 0) of the porous behaviour needs a positive "
            f"density Elastic.rho and specific heat (got rho={rho!r}, cp={cp!r})"
        )
    return qt / (rho * cp)


def build_spatial_porous_behaviour(material, *, stress_model, criterion, params, coupling, context):
    """Resolve and compose the porous brick through its registry contract (no reconstruction)."""
    from .behaviour_contracts import SPATIAL_POROUS_BEHAVIOUR_CONTRACT

    name = _config_block(material, "Behaviour").get("model")
    if name is None:
        raise ValueError("Spatial porous behaviour requires an explicit Behaviour.model")
    spec = _registered_behaviour(str(name), SPATIAL_POROUS_BEHAVIOUR_CONTRACT)
    options = spatial_porous_options(material)
    hardening = spatial_porous_hardening(stress_model.plastic, options.get("rate_floor"))
    _validate_compatibility(
        behaviour_name=str(name),
        behaviour_cls=spec.cls,
        criterion_name=_component_name(criterion, role="criterion"),
        criterion=criterion,
        stress_model=stress_model,
        hardening=hardening,
    )
    # The criterion row (Hill48, Yld) or the scalar placeholder (J2, Nixon) is the host value
    # the holder writes into its one-row parameter field and passes as ``params``.
    criterion.validate_params({})
    row = criterion_param_values(criterion)
    criterion_params = 0.0 if row is None else row
    built = _construct(
        str(name),
        SPATIAL_POROUS_BEHAVIOUR_CONTRACT,
        spec.cls,
        criterion=criterion,
        hardening=hardening,
        elastic=stress_model.elastic,
        params=params,
        coupling=coupling,
        context=context,
        ti_type=context.ti_type,
        mode=options.get("mode", "implicit"),
        criterion_params=criterion_params,
        core_options={key: options[key] for key in SPATIAL_POROUS_CORE_OPTIONS if key in options},
        heat_factor=spatial_porous_heat_factor(stress_model),
    )

    # Application metadata protocol: the exact component container.
    built.StressModel = stress_model
    return built


__all__ = [
    "DEFAULT_EVP_BEHAVIOUR_BY_CRITERION",
    "build_evp_behaviour",
    "build_finite_strain_behaviour",
    "build_spatial_porous_behaviour",
    "infer_evp_behaviour_name",
    "spatial_porous_hardening",
    "spatial_porous_heat_factor",
    "spatial_porous_options",
    "validate_evp_behaviour_compatibility",
]
