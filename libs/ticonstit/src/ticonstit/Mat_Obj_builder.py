"""Material-dict -> constitutive-object builders.

Entry points: :func:`build_material` / :func:`build_materials` route a material
dict to a registered family (``evp`` default, ``gtn``, ``cohesive``,
``hyperelastic``); ``build_*_objects`` are fixed-family shims. Matrix plasticity
laws always resolve through ``ticonstit.registry`` (INV-IMP-4).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import taichi as ti

# Idempotent: registers the MechDSL-generated laws even when imported standalone.
from . import (
    generated as _generated,  # noqa: F401 — import side effect: auto-register generated laws
)
from . import registry
from .bricks.behaviour_factory import (
    build_finite_strain_behaviour,
    build_spatial_porous_behaviour,
    infer_evp_behaviour_name,
    spatial_porous_options,
    validate_evp_behaviour_compatibility,
)
from .bricks.damage_coupling import DEFAULT_DEVIATORIC_SPALL_CLOSURE

# Imported by name so the ``_build_evp`` delegation is patchable here.
from .EVP_Uni import constitutive_model
from .GTN_Uni import GTNParamPalette
from .GTN_Uni import constitutive_model as gtn_constitutive_model
from .HyperElastic import HyperElasticHGO, HyperElasticNeoHookean, StVenantKirchhoff
from .HyperElasticNeoHookeanLogJ import HyperElasticNeoHookeanLogJ

# Import side effect: registers the ``HenckyAssociativePlasticity`` brick.
from .LogStrainAssociative import (
    LogStrainAssociative,
)
from .LogStrainAssociative import (
    behaviour_config as _log_strain_behaviour_config,
)
from .LogStrainAssociative import (
    criterion_component as _log_strain_criterion_component,
)
from .LogStrainHill import LogStrainHill
from .LogStrainJ2 import LogStrainJ2
from .PFF.decomposition_adapter import ASB, COUPLED, MODAL_AMOR, SPALL, SPECTRAL
from .PFF.ElasticSpectralDamage import ElasticSpectralDamage
from .PFF.ModalAmorDamage import ModalAmorDamage, ModalAmorModes
from .PFF.normalize_pf_params import _resolve_volumetric_tangent, normalize_pf_params
from .PFF.pf_drive import PFDrive, resolve_pf_drive_spec
from .PFF.SEdecomposition import StrainEnergyDecomposition
from .PFF.UniPF_Frac import UniPF_Frac
from .Stress_models import SM_factory
from .Stress_models.ElasticAnisotropic import ElasticAnisotropic
from .Stress_models.ElasticField import ElasticField
from .Stress_models.ElasticIsotropic import ElasticIsotropic

# Load-bearing: registers the plasticity laws and re-exports their names here.
from .Stress_models.PlasticityModels import (  # noqa: F401
    JohnsonCook,
    PowerLawModel,
    PowerLawSimp,
    PureElastic,
    VoceHardeningModel,
)
from .Stress_models.ThermalIsotropic import ThermalIsotropic
from .utils.elastic_tensor import isotropic_C4_from_KG, modal_amor_basis_from_c4


class _RegistryTableView(Mapping):
    """Live, read-only ``{name: cls}`` view over ``registry.table(kind)``; re-read on every access."""

    def __init__(self, kind: str) -> None:
        self._kind = kind

    def __getitem__(self, key):
        return registry.table(self._kind)[key]

    def __iter__(self):
        return iter(registry.table(self._kind))

    def __len__(self):
        return len(registry.table(self._kind))

    def __repr__(self):
        return f"_RegistryTableView({self._kind!r})"


# Deprecated: use ``registry.get("plasticity", name).cls``.
MODEL_TABLE = _RegistryTableView("plasticity")


def _resolve_plasticity_cls(name, *, material_id=None):
    """Resolve a plasticity law name via the registry; ValueError listing laws if unknown."""
    try:
        return registry.get("plasticity", name).cls
    except KeyError:
        where = f" (material {material_id!r})" if material_id is not None else ""
        raise ValueError(
            f"Unknown plasticity law {name!r}{where}. Available: {registry.list_laws('plasticity')}"
        ) from None


# Raise-site error texts in this module are asserted by tests; keep them verbatim.


def _missing_keys(config, required):
    """Keys of *required* absent from *config*, in order."""
    return [k for k in required if k not in config]


def _resolve_elastic_cls(elastic_config):
    """Map ``Elastic.model`` (``isotropic`` default, ``anisotropic``, ``field``) to its class."""
    elastic_kind = str(elastic_config.get("model", "isotropic")).lower()
    if elastic_kind == "isotropic":
        return ElasticIsotropic
    if elastic_kind == "anisotropic":
        return ElasticAnisotropic
    if elastic_kind == "field":
        return ElasticField
    raise ValueError(f"Elastic model '{elastic_kind}' is not recognized.")


def _build_eos(m, ti_type):
    """Build the EOS object, or ``None`` when ``EOS`` is absent or ``None``."""
    if m.get("EOS") is None:
        return None
    eos_params = m["EOS"]["params"]
    eos_type = m["EOS"]["eos_type"]
    energy = m["EOS"].get("energy", "plastic_work")
    from .EOS.EOS_functions import EOS_functions

    return EOS_functions(eos_params, eos_type, float_ti=ti_type, energy=energy)


def _build_modal_amor_modes(elastic_config, elastic_model, *, use_eos, ti_type):
    """Build the one modal-Amor basis shared by the PF drive and :class:`ModalAmorDamage`.

    Uses the elastic law's global-frame ``C4`` (any fixed ``R`` already applied).
    Built once: a second decomposition would break ``sigma = d psi / d eps``.
    """
    if use_eos:
        raise ValueError(
            "modal_amor does not support an EOS-coupled material; its split is a "
            "property of the small-strain stiffness alone."
        )
    if elastic_model is ElasticAnisotropic:
        C4 = ElasticAnisotropic(elastic_config, ti_type=ti_type).C4_tensor_np
    elif elastic_model is ElasticIsotropic:
        isotropic = ElasticIsotropic(elastic_config, ti_type=ti_type)
        C4 = isotropic_C4_from_KG(isotropic.K, isotropic.mu)
    else:
        raise ValueError(
            "modal_amor requires an isotropic or anisotropic small-strain elastic "
            f"law; got {getattr(elastic_model, '__name__', elastic_model)!r}."
        )
    return ModalAmorModes(modal_amor_basis_from_c4(C4), ti_type=ti_type)


def _split_drive(raw):
    """``(params without "drive", drive block or None)``; the drive is not a ``UniPF_Frac`` key."""
    raw = dict(raw)
    return raw, raw.pop("drive", None)


def material_plasticity_traits(m) -> tuple[bool, bool]:
    """``(has_plasticity, pressure_dependent_plasticity)`` of a material dict, for the PF drive.

    Read from the class of the family the dict routes to: ``gtn`` (porous, pressure-dependent),
    ``evp`` (radial-return J2 with any flow-stress law; ``type: Elastic`` has no plasticity).
    Other families carry no plasticity.
    """
    family = _detect_family(m)
    if family == "gtn":
        if (m.get("Behaviour") or {}).get("model") is not None:
            from .bricks.generalized_gtn_behaviour import GeneralizedAnisotropicGTNBehaviour

            return True, GeneralizedAnisotropicGTNBehaviour.pressure_dependent_plasticity
        return True, gtn_constitutive_model.pressure_dependent_plasticity
    if family == "evp":
        return m.get("type") != "Elastic", constitutive_model.pressure_dependent_plasticity
    return False, False


def _attach_pf_drive(model, driver, drive_raw, raw_params, drive_context):
    """Resolve one driver's ``drive`` block and attach it as ``model.drive`` (``PFDrive``).

    ``drive_context`` carries the material facts the rules need (plasticity, pressure
    dependence, EOS, Taylor-Quinney factor, moduli); ``None`` (legacy callers) attaches nothing.
    The cold EOS energy uses the calibration's volumetric modulus, so drive and ``l_ch`` agree.
    """
    if drive_context is None:
        if drive_raw is not None:
            raise ValueError("PF drive block given, but this builder does not resolve drives")
        return
    eos = drive_context.get("eos")
    spec = resolve_pf_drive_spec(
        driver,
        drive_raw,
        has_plasticity=drive_context["has_plasticity"],
        pressure_dependent_plasticity=drive_context["pressure_dependent_plasticity"],
        has_eos=eos is not None,
    )
    K_vol = None
    if spec.eos_energy == "cold":
        K_vol = _resolve_volumetric_tangent(
            raw_params,
            elastic_K=drive_context.get("elastic_K"),
            eos_Kvol=drive_context.get("eos_Kvol"),
        )
    model.drive = PFDrive(
        spec,
        taylor_quinney=drive_context.get("taylor_quinney", 0.0),
        K_vol=K_vol,
        eos=eos,
    )


def _build_pf_models(
    pf,
    *,
    use_eos,
    elastic_E,
    elastic_K,
    eos_Kvol,
    ti_type,
    modal_amor_modes=None,
    drive_context=None,
):
    """Build the ``UniPF_Frac`` list for a ``PF_model`` block.

    ``pf_type``: ``asb`` (dev drive), ``spall`` (vol+), ``spectral`` (Miehe),
    ``modal_amor`` (stiffness eigenmodes, Amor limit; needs ``modal_amor_modes``),
    or ``coupled`` (two models, ``[asb, spall]`` — indexed positionally). For ``asb`` /
    ``spall`` / ``coupled`` each model gets its resolved ``drive`` (see :func:`_attach_pf_drive`).
    """
    pf_models = []
    Damage_type = pf["pf_type"]  # asb, spall, spectral, modal_amor, coupled
    if Damage_type in ("spectral", "modal_amor") and "drive" in (pf.get("params") or {}):
        raise ValueError(f"pf_type={Damage_type!r} takes no drive block (asb/spall/coupled only)")
    if Damage_type == "asb":
        raw, drive_raw = _split_drive(pf["params"])
        decomp = ASB(StrainEnergyDecomposition(ti_type=ti_type))
        pf_params = normalize_pf_params(
            raw,
            elastic_E=elastic_E,
            elastic_K=elastic_K,
            eos_Kvol=eos_Kvol,
        )
        pf_models.append(
            UniPF_Frac(
                pf_params,
                decomp_adapter=decomp,
                drive_mode="dev",
                ti_type=ti_type,
            )
        )
        _attach_pf_drive(pf_models[-1], "shear", drive_raw, raw, drive_context)
    elif Damage_type == "spall":
        raw, drive_raw = _split_drive(pf["params"])
        decomp = SPALL(StrainEnergyDecomposition(ti_type=ti_type), use_EOS=use_eos)
        pf_params = normalize_pf_params(
            raw,
            elastic_E=elastic_E,
            elastic_K=elastic_K,
            eos_Kvol=eos_Kvol,
        )
        pf_models.append(
            UniPF_Frac(
                pf_params,
                decomp_adapter=decomp,
                drive_mode="vol+",
                ti_type=ti_type,
            )
        )
        _attach_pf_drive(pf_models[-1], "spall", drive_raw, raw, drive_context)
    elif Damage_type == "spectral":
        decomp = SPECTRAL(StrainEnergyDecomposition(ti_type=ti_type))
        pf_params = normalize_pf_params(
            pf["params"],
            elastic_E=elastic_E,
            elastic_K=elastic_K,
            eos_Kvol=eos_Kvol,
        )
        pf_models.append(
            UniPF_Frac(
                pf_params,
                decomp_adapter=decomp,
                drive_mode="vol+",  # "vol+" dispatch = read strain
                ti_type=ti_type,
            )
        )
    elif Damage_type == "modal_amor":
        if modal_amor_modes is None:
            raise ValueError(
                "pf_type='modal_amor' requires a precomputed ModalAmorBasis; the "
                "caller must build it once from this material's stiffness and pass "
                "modal_amor_modes=... so the drive and the mechanical response "
                "share one decomposition."
            )
        decomp = MODAL_AMOR(StrainEnergyDecomposition(ti_type=ti_type), modal_amor_modes)
        pf_params = normalize_pf_params(
            pf["params"],
            elastic_E=elastic_E,
            elastic_K=elastic_K,
            eos_Kvol=eos_Kvol,
        )
        pf_models.append(
            UniPF_Frac(
                pf_params,
                decomp_adapter=decomp,
                drive_mode="vol+",  # "vol+" dispatch = read strain
                ti_type=ti_type,
            )
        )
    elif Damage_type == "coupled":
        decomp_asb = COUPLED(
            StrainEnergyDecomposition(ti_type=ti_type),
            use_EOS=use_eos,
            drive_mode="dev",
        )
        raw_asb, drive_asb = _split_drive(pf["params"]["asb"])
        pf_params_asb = normalize_pf_params(
            raw_asb,
            elastic_E=elastic_E,
            elastic_K=elastic_K,
            eos_Kvol=eos_Kvol,
        )
        pf_models.append(
            UniPF_Frac(
                pf_params_asb,
                decomp_adapter=decomp_asb,
                drive_mode="dev",
                ti_type=ti_type,
            )
        )
        _attach_pf_drive(pf_models[-1], "shear", drive_asb, raw_asb, drive_context)
        decomp_spall = COUPLED(
            StrainEnergyDecomposition(ti_type=ti_type),
            use_EOS=use_eos,
            drive_mode="vol+",
        )
        raw_spall, drive_spall = _split_drive(pf["params"]["spall"])
        pf_params_spall = normalize_pf_params(
            raw_spall,
            elastic_E=elastic_E,
            elastic_K=elastic_K,
            eos_Kvol=eos_Kvol,
        )
        pf_models.append(
            UniPF_Frac(
                pf_params_spall,
                decomp_adapter=decomp_spall,
                drive_mode="vol+",
                ti_type=ti_type,
            )
        )
        _attach_pf_drive(pf_models[-1], "spall", drive_spall, raw_spall, drive_context)
    else:
        raise ValueError(f"PF damage type {Damage_type} not recognized.")
    return pf_models


# Family registry: separate from ``ticonstit.registry`` (law classes); a family is
# a builder function. ``register_family`` never overwrites an existing name.


@dataclass(frozen=True)
class _BuildContext:
    """Cross-family build knobs; ``Stress_Update_Flag`` is used by ``evp`` only.

    ``gtn_coalesced_response`` is read by the classical ``gtn`` family only: what its implicit
    return does with a coalesced point (``GTN_Uni.constitutive_model``).
    """

    is_eng: int = 2
    Stress_Update_Flag: str = "Closest_Point_Projection"
    Use_Is: bool = False
    ti_type: Any = ti.f64
    gtn_coalesced_response: str = "frozen"


@dataclass(frozen=True)
class FamilyBuilder:
    """A material family: block-presence ``detect`` predicate (``None`` = default) + ``build``."""

    name: str
    detect: Callable[[dict], bool] | None
    build: Callable[[dict, _BuildContext], object]


_FAMILY_BUILDERS: dict[str, FamilyBuilder] = {}
_FAMILY_DETECT_ORDER: list[str] = []
_DEFAULT_FAMILY = "evp"


def register_family(builder: FamilyBuilder, *, detect_before: str | None = None):
    """Register a material family; ValueError on a duplicate name.

    ``detect_before`` places the predicate ahead of that family's in the detection order.
    """
    if builder.name in _FAMILY_BUILDERS:
        raise ValueError(
            f"Duplicate material family {builder.name!r} already registered. "
            f"Available: {list_families()}"
        )
    if builder.detect is None and detect_before is not None:
        raise ValueError(
            f"Cannot specify detect_before={detect_before!r} for a family "
            f"with no detection predicate (detect=None)."
        )
    if builder.detect is not None:
        if detect_before is None:
            _FAMILY_DETECT_ORDER.append(builder.name)
        else:
            if detect_before not in _FAMILY_DETECT_ORDER:
                raise ValueError(
                    f"detect_before={detect_before!r} names no registered "
                    f"detecting family. Detection order: {_FAMILY_DETECT_ORDER}"
                )
            _FAMILY_DETECT_ORDER.insert(_FAMILY_DETECT_ORDER.index(detect_before), builder.name)
    _FAMILY_BUILDERS[builder.name] = builder


def list_families() -> list[str]:
    """Sorted names of all registered material families."""
    return sorted(_FAMILY_BUILDERS)


def _unregister_family_for_tests(name: str) -> None:
    """Remove a family registration. Test isolation only."""
    _FAMILY_BUILDERS.pop(name, None)
    if name in _FAMILY_DETECT_ORDER:
        _FAMILY_DETECT_ORDER.remove(name)


def _detect_family(m) -> str:
    """Explicit ``"family"`` key, else first matching predicate, else ``evp``."""
    fam = m.get("family")
    if fam is not None:
        return str(fam)
    for name in _FAMILY_DETECT_ORDER:
        if _FAMILY_BUILDERS[name].detect(m):
            return name
    return _DEFAULT_FAMILY


def build_material(
    m,
    *,
    family: str | None = None,
    is_eng=2,
    Stress_Update_Flag="Closest_Point_Projection",
    Use_Is: bool = False,
    ti_type=ti.f64,
    gtn_coalesced_response: str = "frozen",
):
    """Build one constitutive object from a material dict.

    Routing: ``family=``, else ``m["family"]``, else block presence (``GTN`` ->
    gtn, ``Cohesive`` -> cohesive, ``HyperElastic`` -> hyperelastic, else evp).
    Returns the family's native object type. ``gtn_coalesced_response`` is the caller's choice
    for coalesced points of a classical GTN card with the implicit update; other cards ignore it.
    """
    name = family if family is not None else _detect_family(m)
    try:
        family_builder = _FAMILY_BUILDERS[name]
    except KeyError:
        raise ValueError(
            f"Unknown material family {name!r}. Available: {list_families()}"
        ) from None
    ctx = _BuildContext(
        is_eng=is_eng,
        Stress_Update_Flag=Stress_Update_Flag,
        Use_Is=Use_Is,
        ti_type=ti_type,
        gtn_coalesced_response=gtn_coalesced_response,
    )
    return family_builder.build(m, ctx)


def build_materials(
    materials,
    *,
    family: str | None = None,
    is_eng=2,
    Stress_Update_Flag="Closest_Point_Projection",
    Use_Is: bool = False,
    ti_type=ti.f64,
    gtn_coalesced_response: str = "frozen",
):
    """Build ``{material_id: object}``; each material routes independently unless ``family=``."""
    return {
        m["id"]: build_material(
            m,
            family=family,
            is_eng=is_eng,
            Stress_Update_Flag=Stress_Update_Flag,
            Use_Is=Use_Is,
            ti_type=ti_type,
            gtn_coalesced_response=gtn_coalesced_response,
        )
        for m in materials
    }


def _taylor_quinney(m) -> float:
    """The material's Taylor-Quinney factor as ``ThermalIsotropic`` reads it (0 when absent)."""
    return float((m.get("Thermal") or {}).get("QT_factor", 0.0))


def _build_evp(m, ctx: _BuildContext):
    """Build one ``EVP_Uni.constitutive_model`` (default family): StressModel + EVP integrator."""
    # StressModel reads Plastic/Thermal unconditionally; default them on a copy.
    if m.get("type") == "Elastic":
        m = {
            **m,
            "Plastic": m.get("Plastic") or {},
            "Thermal": m.get("Thermal") or {},
        }
    # Load-time Criterion/Behaviour compatibility gate; the name itself is unused below.
    behaviour_name = infer_evp_behaviour_name(m)
    validate_evp_behaviour_compatibility(m, behaviour_name=behaviour_name)
    material_id = m["id"]
    thermal_model = ThermalIsotropic
    plasticity_model = _resolve_plasticity_cls(m["type"], material_id=material_id)
    # Scalar isotropic moduli for PF parameter normalization.
    _elastic_E = None
    _elastic_K = None
    elastic_config = m.get("Elastic") or {}
    if "E" in elastic_config and "nu" in elastic_config:
        _E = float(elastic_config["E"])
        _nu = float(elastic_config["nu"])
        _elastic_E = _E
        _elastic_K = _E / (3.0 * (1.0 - 2.0 * _nu))
    elif "K" in elastic_config and "G" in elastic_config:
        _elastic_K = float(elastic_config["K"])
        _elastic_G = float(elastic_config["G"])
        _elastic_E = 9.0 * _elastic_K * _elastic_G / (3.0 * _elastic_K + _elastic_G)
    eos = _build_eos(m, ctx.ti_type)
    use_eos = eos is not None
    _eos_Kvol = eos.volumetric_tangent_reference() if use_eos else None
    # Before the PF models: the modal-Amor basis needs this stiffness.
    elastic_model = _resolve_elastic_cls(elastic_config)
    pf_block = m.get("PF_model") or {}
    mechanical_degradation = str(pf_block.get("mechanical_degradation", "isotropic")).lower()
    modal_amor_modes = None
    if "modal_amor" in (str(pf_block.get("pf_type", "")).lower(), mechanical_degradation):
        modal_amor_modes = _build_modal_amor_modes(
            elastic_config,
            elastic_model,
            use_eos=use_eos,
            ti_type=ctx.ti_type,
        )

    if m.get("PF_model") is not None:
        pf_models = _build_pf_models(
            m["PF_model"],
            use_eos=use_eos,
            elastic_E=_elastic_E,
            elastic_K=_elastic_K,
            eos_Kvol=_eos_Kvol,
            ti_type=ctx.ti_type,
            modal_amor_modes=modal_amor_modes,
            drive_context={
                "has_plasticity": m.get("type") != "Elastic",
                "pressure_dependent_plasticity": constitutive_model.pressure_dependent_plasticity,
                "eos": eos,
                "eos_Kvol": _eos_Kvol,
                "elastic_K": _elastic_K,
                "taylor_quinney": _taylor_quinney(m),
            },
        )
    else:
        pf_models = None

    MaterialModel = SM_factory.StressModel(
        m,
        elastic_model,
        thermal_model,
        plasticity_model,
        PF_model=pf_models,
        EOS=eos,
        ti_type=ctx.ti_type,
    )
    model = constitutive_model(
        MaterialModel,
        ctx.is_eng,
        Stress_Update_Flag=ctx.Stress_Update_Flag,
        Use_Is=ctx.Use_Is,
        ti_type=ctx.ti_type,
        deviatoric_spall_closure=pf_block.get(
            "deviatoric_spall_closure", DEFAULT_DEVIATORIC_SPALL_CLOSURE
        ),
    )
    if mechanical_degradation == "spectral":
        if m.get("type") != "Elastic" or elastic_model is not ElasticIsotropic:
            raise ValueError(
                "mechanical_degradation='spectral' requires a stateless isotropic "
                "small-strain Elastic material; anisotropic and plastic materials "
                "are unsupported."
            )
        if use_eos:
            raise ValueError(
                "mechanical_degradation='spectral' does not support an EOS-coupled material."
            )
        if pf_models is None or len(pf_models) != 1:
            raise ValueError(
                "mechanical_degradation='spectral' requires exactly one phase-field model."
            )
        spectral = ElasticSpectralDamage(
            MaterialModel.elastic.K,
            MaterialModel.elastic.mu,
            pf_models[0].degradation,
            ti_type=ctx.ti_type,
        )
        # Capability markers: apps dispatch through these, the object owns the algebra.
        model.spectral_pf = spectral
        model.eval_spectral_pf = spectral.eval_small_strain
        model.apply_spectral_pf_tangent = spectral.apply_tangent
        model.uses_spectral_mechanical_split = True
        model.mechanical_degradation = "spectral"
    elif mechanical_degradation == "modal_amor":
        if m.get("type") != "Elastic":
            raise ValueError(
                "mechanical_degradation='modal_amor' requires a stateless small-strain "
                "Elastic material (isotropic or anisotropic); plastic and finite-strain "
                "materials are unsupported."
            )
        if use_eos:
            raise ValueError(
                "mechanical_degradation='modal_amor' does not support an EOS-coupled material."
            )
        if pf_models is None or len(pf_models) != 1:
            raise ValueError(
                "mechanical_degradation='modal_amor' requires exactly one phase-field model."
            )
        # dev_degradation_beta != 1 degrades the traceless modes with a second g.
        dev_degradation = None
        if pf_models[0].has_dev_degradation:
            dev_degradation = pf_models[0].degradation_dev
        modal = ModalAmorDamage(
            modal_amor_modes,
            pf_models[0].degradation,
            dev_degradation=dev_degradation,
            ti_type=ctx.ti_type,
        )
        # Reuses the spectral dispatch seam; ``mechanical_degradation="spectral"`` means Miehe.
        model.modal_amor_pf = modal
        model.modal_amor_basis = modal.basis
        model.eval_spectral_pf = modal.eval_small_strain
        model.apply_spectral_pf_tangent = modal.apply_tangent
        model.uses_spectral_mechanical_split = True
        model.mechanical_degradation = "modal_amor"
        # With split degradation, history H stores the effective drive, not raw psi+.
        model.has_dev_degradation = bool(pf_models[0].has_dev_degradation)
        model.dev_degradation_beta = float(pf_models[0].Params.dev_degradation_beta)
    return model


def build_material_objects(
    materials,
    is_eng=2,
    Stress_Update_Flag="Closest_Point_Projection",
    Use_Is: bool = False,
    ti_type=ti.f64,
):
    """Return ``{material_id: model}``: gtn if a ``GTN`` block is present, else evp.

    Unlike :func:`build_materials`, ``Cohesive``/``HyperElastic`` blocks still route to evp.
    """
    material_objects = {}
    for m in materials:
        family = "gtn" if m.get("GTN") is not None else "evp"
        material_objects[m["id"]] = build_material(
            m,
            family=family,
            is_eng=is_eng,
            Stress_Update_Flag=Stress_Update_Flag,
            Use_Is=Use_Is,
            ti_type=ti_type,
        )
    return material_objects


# GTN: matrix flow stress comes from ``StressModel.eval_components`` of any
# registered plasticity law (INV-IMP-4); only scalar parameters vary per group.
# Strain-nucleation aliases: eps_N (mean) / nucleation_strain, s_N (std) / gaussian_width.
_GTN_EPS_N_ALIASES = ("eps_N", "nucleation_strain")
_GTN_S_N_ALIASES = ("s_N", "gaussian_width")

# Tolerated but ignored by the law: they belong to the FE assembly.
_GTN_RESERVED_KEYS = (
    "initial_void_fraction",
    "update_flag",
    "nucleation_mode",
    "corrector",
)

_GTN_UPDATE_FLAG_MAP = {
    "implicit": "Implicit",
    "rate_tangent": "Rate_Tangent",
}

# Rate-tangent inner corrector: Δλ-Picard (default) or PHICHK σ̄-Newton.
_GTN_CORRECTOR_VALUES = ("picard", "newton_sbar")


def _gtn_alias_get(gtn_block: dict, aliases, default=None):
    """Value of the first alias present in ``gtn_block``, else ``default``."""
    for key in aliases:
        if key in gtn_block:
            return gtn_block[key]
    return default


_GTN_STRESS_NUCLEATION_KEYS = ("f_N", "s_N", "sig_N")


def _parse_stress_nucleation_block(block) -> dict | None:
    """Stress-law parameters of ``GTN.stress_nucleation`` for the classical law, or ``None``.

    Absent or ``enabled: false`` -> ``None`` (strain nucleation only). Enabled needs all of
    ``f_N`` (nucleable fraction), ``s_N`` and ``sig_N`` (width and mean of ``sigma_bar + p``,
    in the model's stress unit); none has a default, because a strain-scale default width
    read as a stress would be a near-delta law.
    """
    if block is None:
        return None
    if not isinstance(block, Mapping):
        raise TypeError("GTN.stress_nucleation must be a mapping")
    unknown = sorted(set(block) - {"enabled", *_GTN_STRESS_NUCLEATION_KEYS})
    if unknown:
        raise ValueError(f"Unsupported stress nucleation fields: {unknown}")
    enabled = block.get("enabled", True)
    if not isinstance(enabled, bool):
        raise TypeError("stress_nucleation.enabled must be bool")
    if not enabled:
        return None
    missing = [key for key in _GTN_STRESS_NUCLEATION_KEYS if block.get(key) is None]
    if missing:
        raise ValueError(
            f"GTN.stress_nucleation is enabled but {missing} are not set; give f_N, and s_N "
            "and sig_N in stress units."
        )
    return {
        "f_N_stress": float(block["f_N"]),
        "s_N_stress": float(block["s_N"]),
        "sig_N": float(block["sig_N"]),
    }


def _parse_gtn_block(gtn_block: dict) -> dict:
    """Normalise a ``GTN`` block to Tvergaard + Chu-Needleman params (aliases resolved).

    ``q3``/``sig_N`` stay ``None`` when absent so downstream defaults apply.
    """
    required = ("q1", "q2", "fc", "ff")
    missing = _missing_keys(gtn_block, required)
    if missing:
        raise ValueError(
            f"GTN block is missing required parameter(s) {missing}; "
            f"expected all of {list(required)}."
        )
    out = {
        "q1": float(gtn_block["q1"]),
        "q2": float(gtn_block["q2"]),
        "q3": None if gtn_block.get("q3") is None else float(gtn_block["q3"]),
        "fc": float(gtn_block["fc"]),
        "ff": float(gtn_block["ff"]),
        "f_N": float(gtn_block.get("f_N", 0.04)),
        "s_N": float(_gtn_alias_get(gtn_block, _GTN_S_N_ALIASES, 0.1)),
        "eps_N": float(_gtn_alias_get(gtn_block, _GTN_EPS_N_ALIASES, 0.3)),
        "sig_N": None if gtn_block.get("sig_N") is None else float(gtn_block["sig_N"]),
    }
    return out


def _build_single_gtn(
    m: dict,
    is_eng=2,
    Use_Is: bool = False,
    ti_type=ti.f64,
    coalesced_response: str = "frozen",
):
    """Build one ``GTN_Uni.constitutive_model`` over the matrix law ``m["type"]``.

    One parameter group per ``GTN`` block; ``update_flag`` is ``implicit`` or
    ``rate_tangent``. An enabled ``GTN.stress_nucleation`` block switches on the stress law
    (``sig_N``, ``f_N_stress``, ``s_N_stress``) in the model and its palette group.
    ``local_tol_res`` / ``local_tol_inc`` set the law's local return tolerances (absent or
    ``None`` keeps the dtype defaults). A ``PF_model`` block is ignored here (no GTN+PF
    coupling). ``coalesced_response`` reaches the model for the implicit update without a
    ``PF_model`` block; the rate-tangent update and phase-field cards keep the frozen point.
    ``coalescence_drop_strain`` is the plastic strain over which a coalesced point then loses its
    strength (absent keeps the law's default); a frozen point does not read it.
    """
    gtn_block = m["GTN"]
    params = _parse_gtn_block(gtn_block)
    stress = _parse_stress_nucleation_block(gtn_block.get("stress_nucleation"))
    if stress is not None:
        if params["sig_N"] is not None:
            raise ValueError(
                f"GTN material {m['id']!r} sets sig_N both at the top level and in "
                "stress_nucleation; set it in stress_nucleation only."
            )
        params["sig_N"] = stress["sig_N"]
    stress_kwargs = (
        {}
        if stress is None
        else {"f_N_stress": stress["f_N_stress"], "s_N_stress": stress["s_N_stress"]}
    )

    mat_type = m["type"]
    plasticity_model = _resolve_plasticity_cls(mat_type, material_id=m["id"])

    elastic_model = _resolve_elastic_cls(m.get("Elastic") or {})
    eos = _build_eos(m, ti_type)

    MaterialModel = SM_factory.StressModel(
        m,
        elastic_model,
        ThermalIsotropic,
        plasticity_model,
        PF_model=None,
        EOS=eos,
        ti_type=ti_type,
    )

    groups = [
        {
            "q1": params["q1"],
            "q2": params["q2"],
            "q3": params["q3"],
            "fc": params["fc"],
            "ff": params["ff"],
            "f_N": params["f_N"],
            "s_N": params["s_N"],
            "eps_N": params["eps_N"],
            **({} if params["sig_N"] is None else {"sig_N": params["sig_N"]}),
            **stress_kwargs,
        }
    ]
    palette = GTNParamPalette(groups, group_ids=[0])

    update_flag = str(gtn_block.get("update_flag", "implicit")).lower()
    if update_flag not in _GTN_UPDATE_FLAG_MAP:
        raise ValueError(
            f"GTN material {m['id']!r} has update_flag={update_flag!r}; "
            f"expected one of {sorted(_GTN_UPDATE_FLAG_MAP)}."
        )
    gtn_update_flag = _GTN_UPDATE_FLAG_MAP[update_flag]

    # Ignored by the implicit return map; validated here for a material-named error.
    corrector = str(gtn_block.get("corrector", "picard")).lower()
    if corrector not in _GTN_CORRECTOR_VALUES:
        raise ValueError(
            f"GTN material {m['id']!r} has corrector={corrector!r}; "
            f"expected one of {sorted(_GTN_CORRECTOR_VALUES)}."
        )

    if gtn_update_flag != "Implicit" or m.get("PF_model") is not None:
        coalesced_response = "frozen"

    return gtn_constitutive_model(
        MaterialModel,
        is_eng,
        GTN_Update_Flag=gtn_update_flag,
        rate_tangent_corrector=corrector,
        Use_Is=Use_Is,
        ti_type=ti_type,
        q1=params["q1"],
        q2=params["q2"],
        q3=params["q3"],
        fc=params["fc"],
        ff=params["ff"],
        f_N=params["f_N"],
        s_N=params["s_N"],
        eps_N=params["eps_N"],
        sig_N=params["sig_N"],
        param_palette=palette,
        tol_res=gtn_block.get("local_tol_res"),
        tol_inc=gtn_block.get("local_tol_inc"),
        coalesced_response=coalesced_response,
        coalescence_drop_strain=gtn_block.get("coalescence_drop_strain"),
        **stress_kwargs,
    )


def _build_generalized_gtn(m, ctx):
    """Compose normalized components; the registered brick owns all mechanics."""
    from dataclasses import fields

    from .bricks.damage_coupling import PFDamageCoupling
    from .bricks.generalized_gtn_behaviour import GeneralizedAnisotropicGTNBehaviour
    from .GTN.generalized_anisotropic import GeneralizedGTNParams

    options = spatial_porous_options(m)
    block = m["GTN"]
    if not isinstance(block, Mapping):
        raise TypeError("GTN must be a normalized mapping")
    supported = {
        "q1",
        "q2",
        "q3",
        "fc",
        "ff",
        "f_N",
        "s_N",
        "eps_N",
        "sig_N",
        "nucleation_strain",
        "gaussian_width",
        "initial_void_fraction",
        "update_flag",
        "corrector",
        "stress_nucleation",
        "palette",
        "per_gp_f_N_strain",
        "per_gp_f_N_stress",
        "shear",
        "gld",
        "eos",
    }
    unknown = sorted(set(block) - supported)
    if unknown:
        raise ValueError(
            f"Unsupported generalized GTN field(s): {unknown}; use Behaviour.options.gtn_parameters"
        )
    for flag in ("palette", "per_gp_f_N_strain", "per_gp_f_N_stress", "shear", "gld", "eos"):
        if block.get(flag) not in (None, False):
            raise ValueError(f"Generalized GTN does not support enabled GTN.{flag}")
    if (
        block.get("update_flag", "implicit") != "implicit"
        or block.get("corrector", "picard") != "picard"
    ):
        raise ValueError(
            "Generalized GTN selects its integration mode through Behaviour.options.mode"
        )
    if m.get("EOS") is not None:
        raise ValueError("Generalized GTN does not support EOS")
    canonical = _parse_gtn_block(block)
    values = {key: block[key] for key in ("q1", "q2", "fc", "ff")}
    values.update(
        q3=block.get("q3"),
        f_N_strain=block.get("f_N", canonical["f_N"]),
        s_N_strain=_gtn_alias_get(block, _GTN_S_N_ALIASES, canonical["s_N"]),
        eps_N=_gtn_alias_get(block, _GTN_EPS_N_ALIASES, canonical["eps_N"]),
    )
    stress = block.get("stress_nucleation")
    if stress is not None:
        if not isinstance(stress, Mapping):
            raise TypeError("GTN.stress_nucleation must be a mapping")
        unknown = sorted(set(stress) - {"enabled", "f_N", "s_N", "sig_N"})
        if unknown:
            raise ValueError(f"Unsupported stress nucleation fields: {unknown}")
        if not isinstance(stress.get("enabled", True), bool):
            raise TypeError("stress_nucleation.enabled must be bool")
        if stress.get("enabled", True):
            values.update(
                f_N_stress=stress.get("f_N", 0.04),
                s_N_stress=stress.get("s_N"),
                sig_N=stress.get("sig_N"),
            )
    extra = options.get("gtn_parameters") or {}
    unknown = sorted(set(extra) - {f.name for f in fields(GeneralizedGTNParams)})
    if unknown:
        raise ValueError(f"Unsupported generalized GTN parameters: {unknown}")
    duplicate = sorted(set(extra) & {"q1", "q2", "q3", "fc", "ff"})
    if duplicate:
        raise ValueError(f"GTN parameters {duplicate} must be configured in GTN only")
    # A nucleation value the GTN card sets may not be replaced from Behaviour.options: the
    # override would silently win over the card. Values the card leaves unset (the stress
    # channel without GTN.stress_nucleation, fstar_fail, k_w) stay configurable here.
    card_sets = {
        "f_N_strain": "f_N" in block,
        "s_N_strain": any(key in block for key in _GTN_S_N_ALIASES),
        "eps_N": any(key in block for key in _GTN_EPS_N_ALIASES),
    }
    stress_on = "f_N_stress" in values
    card_sets.update(f_N_stress=stress_on, s_N_stress=stress_on, sig_N=stress_on)
    overridden = sorted(key for key in extra if card_sets.get(key, False))
    if overridden:
        raise ValueError(
            f"Behaviour.options.gtn_parameters {overridden} would override values set in the "
            "GTN card; configure them in GTN only"
        )
    params = GeneralizedGTNParams(**{**values, **extra})
    criterion = _log_strain_criterion_component(m.get("Criterion"), ti_type=ctx.ti_type)
    elastic_config = m.get("Elastic") or {}
    if elastic_config.get("R") is not None:
        import numpy as np

        from .Stress_models.ElasticAnisotropic import _validate_rotation

        rotation = np.asarray(elastic_config["R"], dtype=float)
        _validate_rotation(rotation)
        if not np.array_equal(rotation, np.eye(3)):
            raise ValueError("Generalized GTN orientation is external; Elastic.R must be identity")

    stress_model = SM_factory.StressModel(
        {**m, "Thermal": m.get("Thermal") or {}},
        _resolve_elastic_cls(elastic_config),
        ThermalIsotropic,
        _resolve_plasticity_cls(m["type"], material_id=m["id"]),
        PF_model=None,
        EOS=None,
        ti_type=ctx.ti_type,
    )
    pf = m.get("PF_model")
    coupling = PFDamageCoupling()
    if pf is not None:
        if not isinstance(pf, Mapping):
            raise TypeError("PF_model must be a normalized mapping")
        mode = pf.get("pf_type")
        if mode not in ("asb", "spall", "coupled"):
            raise ValueError("Generalized GTN supports only asb/spall/coupled PF models")
        if pf.get("mechanical_degradation", "isotropic") != "isotropic":
            raise ValueError("Generalized GTN requires isotropic PF mechanical degradation")
        E = elastic_config.get("E")
        K = elastic_config.get("K")
        if E is not None and "nu" in elastic_config:
            K = E / (3 * (1 - 2 * elastic_config["nu"]))
        elif K is not None and "G" in elastic_config:
            E = 9 * K * elastic_config["G"] / (3 * K + elastic_config["G"])
        models = _build_pf_models(
            pf,
            use_eos=False,
            elastic_E=E,
            elastic_K=K,
            eos_Kvol=None,
            ti_type=ctx.ti_type,
            drive_context={
                "has_plasticity": True,
                "pressure_dependent_plasticity": (
                    GeneralizedAnisotropicGTNBehaviour.pressure_dependent_plasticity
                ),
                "eos": None,
                "elastic_K": K,
                "taylor_quinney": _taylor_quinney(m),
            },
        )
        coupling = PFDamageCoupling(
            pf_asb=models[0] if mode in ("asb", "coupled") else None,
            pf_spall=models[-1] if mode in ("spall", "coupled") else None,
            has_asb=mode in ("asb", "coupled"),
            has_spall=mode in ("spall", "coupled"),
            combined=options.get("pf_combined", False),
            deviatoric_spall_closure=pf.get(
                "deviatoric_spall_closure", DEFAULT_DEVIATORIC_SPALL_CLOSURE
            ),
        )
    elif options.get("pf_combined", False):
        raise ValueError("pf_combined requires dual PF models")
    if options.get("pf_combined", False) and not (coupling.has_asb and coupling.has_spall):
        raise ValueError("pf_combined requires dual PF models")
    return build_spatial_porous_behaviour(
        m,
        stress_model=stress_model,
        criterion=criterion,
        params=params,
        coupling=coupling,
        context=ctx,
    )


def _build_gtn(m, ctx: _BuildContext):
    """gtn family: generalized brick when ``Behaviour.model`` is set, else :func:`_build_single_gtn`."""
    behaviour = m.get("Behaviour")
    if behaviour is not None:
        if not isinstance(behaviour, Mapping):
            raise TypeError("Behaviour must be a normalized mapping")
        if behaviour.get("model") is not None:
            return _build_generalized_gtn(m, ctx)
    return _build_single_gtn(
        m,
        is_eng=ctx.is_eng,
        Use_Is=ctx.Use_Is,
        ti_type=ctx.ti_type,
        coalesced_response=ctx.gtn_coalesced_response,
    )


def build_gtn_objects(
    materials,
    is_eng=2,
    Use_Is: bool = False,
    ti_type=ti.f64,
):
    """Return ``{material_id: GTN model}``; every material must carry a ``GTN`` block."""
    material_objects = {}
    for m in materials:
        if m.get("GTN") is None:
            raise ValueError(
                f"Material {m['id']!r} has no 'GTN' block; "
                "build_gtn_objects requires a GTN material."
            )
        material_objects[m["id"]] = build_material(
            m,
            family="gtn",
            is_eng=is_eng,
            Use_Is=Use_Is,
            ti_type=ti_type,
        )
    return material_objects


def _build_cohesive(m, ctx: _BuildContext):
    """cohesive family: one ``CohesiveLaw`` (``law_kind`` ``bilinear`` default or ``bk``)."""
    from .Cohesive import CohesiveLaw

    required_keys = ("sigma_n", "sigma_s", "G_Ic", "G_IIc", "K_n", "K_s")

    material_id = m["id"]
    if m.get("Cohesive") is None:
        raise ValueError(
            f"Material {material_id!r} has no 'Cohesive' block; "
            "build_cohesive_objects requires a cohesive material."
        )
    cohesive_config = m["Cohesive"]
    missing = _missing_keys(cohesive_config, required_keys)
    if missing:
        raise ValueError(
            f"Cohesive material {material_id!r} is missing required "
            f"parameter(s) {missing}; expected all of {list(required_keys)}."
        )
    law_kind = cohesive_config.get("law_kind", "bilinear")
    return CohesiveLaw(params=cohesive_config, law_kind=law_kind, ti_type=ctx.ti_type)


def build_cohesive_objects(materials, ti_type=ti.f64):
    """Return ``{material_id: CohesiveLaw}``; pass the sim precision as ``ti_type``."""
    return build_materials(materials, family="cohesive", ti_type=ti_type)


FINITE_STRAIN_MODEL_TABLE = {
    "neo_hookean": HyperElasticNeoHookean,
    # A different strain energy from ``neo_hookean`` (log-J volumetric term).
    "neo_hookean_logj": HyperElasticNeoHookeanLogJ,
    "stvenant_kirchhoff": StVenantKirchhoff,
    "log_strain_j2": LogStrainJ2,
    "hgo": HyperElasticHGO,
    "log_strain_hill": LogStrainHill,
    # Every other criterion reaches finite strain through this entry + ``Criterion``.
    "log_strain_associative": LogStrainAssociative,
}

_FINITE_STRAIN_PARAMS = {
    "neo_hookean": ("mu", "kappa"),
    # ``None``: special-cased builder.
    "neo_hookean_logj": None,
    "stvenant_kirchhoff": ("K", "mu"),
    "log_strain_j2": ("K", "mu", "H", "tauy0"),
    "hgo": None,
    "log_strain_hill": None,
    "log_strain_associative": None,
}


def _resolve_finite_strain_cls(name, *, material_id=None):
    """Resolve a finite-strain law name from :data:`FINITE_STRAIN_MODEL_TABLE`.

    The table is authoritative so a registry entry cannot hijack a shipped name;
    a name only in the ``finite_strain`` registry is not buildable and raises.
    """
    if name in FINITE_STRAIN_MODEL_TABLE:
        return FINITE_STRAIN_MODEL_TABLE[name]
    registered = registry.list_laws("finite_strain")
    available = sorted(set(registered) | set(FINITE_STRAIN_MODEL_TABLE))
    where = f" (material {material_id!r})" if material_id is not None else ""
    if name in registered:
        raise ValueError(
            f"Finite-strain model {name!r}{where} is registered but not yet "
            f"buildable by Mat_Obj_builder (finite-strain params are "
            f"table-driven, not registry-driven). Available: {available}"
        )
    raise ValueError(
        f"Finite-strain model {name!r}{where} is not recognized. Available: {available}"
    )


def _build_hgo(model_config: dict, R=None, *, ti_type=ti.f64) -> "HyperElasticHGO":
    """Build ``HyperElasticHGO`` in the material frame.

    ``R`` is accepted and ignored: the FE integrator applies ``R_palette[orient_id]``,
    so baking it here would rotate twice.
    """
    required_keys = ("mu", "kappa", "fibers")
    missing = _missing_keys(model_config, required_keys)
    if missing:
        raise ValueError(
            f"Finite-strain model 'hgo' is missing required parameter(s) {missing}; "
            f"expected all of {list(required_keys)}."
        )
    fibers_raw = model_config["fibers"]
    if not fibers_raw:
        raise ValueError("hgo model requires at least one fibre family in 'fibers'.")

    _fibre_keys = ("a0", "k1", "k2")
    fibers = []
    for i, fam in enumerate(fibers_raw):
        fam_missing = _missing_keys(fam, _fibre_keys)
        if fam_missing:
            raise ValueError(
                f"hgo model fibre family #{i} is missing required key(s) "
                f"{fam_missing}; each fibre family needs all of {list(_fibre_keys)}."
            )
        fibers.append({"a0": list(fam["a0"]), "k1": fam["k1"], "k2": fam["k2"]})

    return HyperElasticHGO(
        mu=model_config["mu"],
        kappa=model_config["kappa"],
        fibers=fibers,
        ti_type=ti_type,
    )


def _build_neo_hookean_logj(model_config: dict, *, ti_type=ti.f64) -> "HyperElasticNeoHookeanLogJ":
    """Build the log-J Neo-Hookean from ``{lam, mu}`` or ``{E, nu}``, never a mixture."""
    lame_keys = {"lam", "mu"} & set(model_config)
    e_nu_keys = {"E", "nu"} & set(model_config)
    if lame_keys and e_nu_keys:
        raise ValueError(
            "Finite-strain model 'neo_hookean_logj' accepts either the Lamé "
            "pair (lam, mu) or the engineering pair (E, nu), never a mixture; "
            f"got {sorted(lame_keys | e_nu_keys)}."
        )
    if lame_keys:
        missing = _missing_keys(model_config, ("lam", "mu"))
        if missing:
            raise ValueError(
                f"Finite-strain model 'neo_hookean_logj' is missing required "
                f"parameter(s) {missing}; expected all of ['lam', 'mu']."
            )
        return HyperElasticNeoHookeanLogJ(
            lam=float(model_config["lam"]),
            mu=float(model_config["mu"]),
            ti_type=ti_type,
        )
    missing = _missing_keys(model_config, ("E", "nu"))
    if missing:
        raise ValueError(
            f"Finite-strain model 'neo_hookean_logj' is missing required "
            f"parameter(s) {missing}; expected either ['lam', 'mu'] or "
            f"['E', 'nu']."
        )
    return HyperElasticNeoHookeanLogJ.from_E_nu(
        E=float(model_config["E"]),
        nu=float(model_config["nu"]),
        ti_type=ti_type,
    )


def _build_log_strain_hill(model_config: dict, R=None, *, ti_type=ti.f64) -> "LogStrainHill":
    """Build ``LogStrainHill`` in the material frame; ``R`` is accepted and ignored (see :func:`_build_hgo`)."""
    # Hc is Hill's H coefficient (H is the hardening modulus).
    required_keys = ("K", "mu", "H", "tauy0", "F", "G", "Hc", "L", "M", "N")
    missing = _missing_keys(model_config, required_keys)
    if missing:
        raise ValueError(
            f"Finite-strain model 'log_strain_hill' is missing required "
            f"parameter(s) {missing}; expected all of {list(required_keys)}."
        )
    coeffs = (
        float(model_config["F"]),
        float(model_config["G"]),
        float(model_config["Hc"]),
        float(model_config["L"]),
        float(model_config["M"]),
        float(model_config["N"]),
    )
    return LogStrainHill(
        K=model_config["K"],
        mu=model_config["mu"],
        H=model_config["H"],
        tauy0=model_config["tauy0"],
        coeffs=coeffs,
        R=None,
        ti_type=ti_type,
    )


def _build_log_strain_associative(model_config: dict, *, ti_type=ti.f64):
    """Build a material-frame criterion and a registry hardening law, then compose the brick.

    ``Criterion`` defaults to ``{"model": "j2"}``; ``Plastic["type"]`` must name a
    registered plasticity law (INV-IMP-4). The registry chooses the behaviour.
    """
    criterion = _log_strain_criterion_component(model_config.get("Criterion"), ti_type=ti_type)

    plastic_config = model_config.get("Plastic")
    if not plastic_config:
        raise ValueError(
            "Finite-strain model 'log_strain_associative' requires a "
            "'Plastic' hardening block (the registered behaviour declares "
            "requires_hardening=True); expected a mapping carrying the "
            "hardening law 'type' plus its parameters."
        )
    if not isinstance(plastic_config, Mapping):
        raise TypeError(
            "Finite-strain model 'log_strain_associative' expects the 'Plastic' "
            f"block as a mapping, got {type(plastic_config).__name__}."
        )
    hardening_name = plastic_config.get("type")
    if hardening_name is None:
        raise ValueError(
            "Finite-strain model 'log_strain_associative' requires a "
            "hardening law name in Plastic['type'] (a registered 'plasticity' "
            f"law). Available: {registry.list_laws('plasticity')}"
        )
    hardening_cls = _resolve_plasticity_cls(hardening_name)
    hardening = hardening_cls(plastic_config, ti_type=ti_type)

    return build_finite_strain_behaviour(
        _log_strain_behaviour_config(model_config),
        criterion=criterion,
        hardening=hardening,
        context=_BuildContext(ti_type=ti_type),
    )


def _build_hyperelastic(m, ctx: _BuildContext):
    """hyperelastic family: one finite-strain law from ``HyperElastic.model``.

    ``ctx.ti_type`` reaches every law, so a table entry must accept ``ti_type``.
    The ``math_utils.R4`` / ``r4_to_voigt6`` tangent carriers remain f64-only.
    """
    material_id = m["id"]
    model_config = m.get("HyperElastic") or {}
    model_name = str(model_config.get("model", "neo_hookean")).lower()
    # Validates the name before dispatch, including for the special-cased builders.
    cls = _resolve_finite_strain_cls(model_name, material_id=material_id)

    if model_name == "hgo":
        return _build_hgo(model_config, ti_type=ctx.ti_type)
    if model_name == "neo_hookean_logj":
        return _build_neo_hookean_logj(model_config, ti_type=ctx.ti_type)
    if model_name == "log_strain_hill":
        return _build_log_strain_hill(model_config, ti_type=ctx.ti_type)
    if model_name == "log_strain_associative":
        return _build_log_strain_associative(model_config, ti_type=ctx.ti_type)

    required = _FINITE_STRAIN_PARAMS[model_name]
    missing = _missing_keys(model_config, required)
    if missing:
        raise ValueError(
            f"Finite-strain model '{model_name}' is missing required "
            f"parameter(s) {missing}; expected all of {list(required)}."
        )
    kwargs = {k: model_config[k] for k in required}

    # Unconditional: a law without ``ti_type`` must fail here, not silently run f64.
    return cls(**kwargs, ti_type=ctx.ti_type)


def build_hyperelastic_objects(materials):
    """Return ``{material_id: finite-strain law}``, built in the material frame at f64.

    Use :func:`build_materials` for another dtype. Required keys per ``model``:
    ``neo_hookean`` mu, kappa; ``neo_hookean_logj`` lam, mu or E, nu;
    ``stvenant_kirchhoff`` K, mu; ``log_strain_j2`` K, mu, H, tauy0; ``hgo`` mu,
    kappa, fibers [{a0, k1, k2}]; ``log_strain_hill`` K, mu, H, tauy0, F, G, Hc,
    L, M, N; ``log_strain_associative`` Plastic (+ optional Criterion).
    """
    return build_materials(materials, family="hyperelastic")


# Detection order = registration order: gtn, cohesive, hyperelastic; evp is the
# default. A block explicitly set to ``None`` counts as absent.
register_family(FamilyBuilder("gtn", lambda m: m.get("GTN") is not None, _build_gtn))
register_family(FamilyBuilder("cohesive", lambda m: m.get("Cohesive") is not None, _build_cohesive))
register_family(
    FamilyBuilder(
        "hyperelastic",
        lambda m: m.get("HyperElastic") is not None,
        _build_hyperelastic,
    )
)
register_family(FamilyBuilder("evp", None, _build_evp))
