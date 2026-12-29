"""Resolve bulk material participation before constructing simulation fields."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from tifem.Sim_managers.config.predicates import (
    _FINITE_STRAIN_PLASTIC_MODELS,
    ROOM_TEMPERATURE_K,
    has_cohesive_interface,
    material_requires_specific_heat,
    uses_partial_explicit_spall,
    uses_partial_spall_history,
)

if TYPE_CHECKING:
    from tifem.Mesh.DomainManager import DomainInfo
    from tifem.Sim_managers.config.schema import (
        MaterialConfig,
        PhysicsConfig,
        SimConfig,
        ThermalConfig,
    )

logger = logging.getLogger(__name__)

PFChannel = Literal["spall", "shear"]
_PF_CHANNELS: dict[str, tuple[PFChannel, ...]] = {
    "asb": ("shear",),
    "spall": ("spall",),
    "coupled": ("spall", "shear"),
    # The split drives assemble through the spall channel (``PF_Spall``, drive_mode "vol+").
    "spectral": ("spall",),
    "modal_amor": ("spall",),
}


@dataclass(frozen=True)
class RetainedTemperature:
    """Initial GP temperature and local heating when no thermal PDE advances the domain."""

    initial_kelvin: float
    adiabatic_heating: bool


@dataclass(frozen=True)
class MaterialTraits:
    """Card traits and active physics, resolved independently of kernel qualification."""

    is_cohesive: bool
    mechanics_active: bool
    rate_form_plasticity: bool
    finite_strain_history: bool
    gtn: bool
    active_gtn: bool
    eos: bool
    declared_pf_channels: tuple[PFChannel, ...]
    active_pf_channels: tuple[PFChannel, ...]
    thermal_pde: bool
    retained_temperature: RetainedTemperature | None


def _active_damage_model(physics: PhysicsConfig | None) -> str | None:
    damage = getattr(physics, "damage", None)
    return getattr(damage, "model", None) if getattr(damage, "enabled", False) else None


def initial_thermal_temperature(material: MaterialConfig, thermal: ThermalConfig | None) -> float:
    """Resolve the initial temperature from the material or the global fallback."""
    value = getattr(getattr(material, "Thermal", None), "initial_temperature", None)
    return float(
        value if value is not None else getattr(thermal, "initial_temperature", ROOM_TEMPERATURE_K)
    )


def resolve_material_traits(
    material: MaterialConfig, physics: PhysicsConfig | None
) -> MaterialTraits:
    """Resolve declared law traits and active bulk channels for one material."""
    is_cohesive = getattr(material, "Cohesive", None) is not None
    mechanics = getattr(physics, "mechanics", None)
    mechanics_active = not is_cohesive and bool(getattr(mechanics, "enabled", True))
    gtn = getattr(material, "GTN", None) is not None
    pf = getattr(material, "PF_model", None)
    declared_pf_channels = _PF_CHANNELS.get(getattr(pf, "pf_type", None), ())
    damage_model = _active_damage_model(physics)
    active_pf_channels = (
        declared_pf_channels
        if mechanics_active and not gtn and damage_model in {"phase_field", "auto"}
        else ()
    )
    thermal = getattr(physics, "thermal", None)
    card_thermal = getattr(material, "Thermal", None)
    thermal_enabled = bool(getattr(thermal, "enabled", False))
    thermal_pde = (
        not is_cohesive and thermal_enabled and bool(getattr(card_thermal, "enabled", True))
    )
    retained = (
        RetainedTemperature(
            initial_kelvin=initial_thermal_temperature(material, thermal),
            adiabatic_heating=mechanics_active and material_requires_specific_heat(material),
        )
        if not is_cohesive and not thermal_pde and (mechanics_active or thermal_enabled)
        else None
    )
    finite_strain = getattr(material, "HyperElastic", None)
    return MaterialTraits(
        is_cohesive=is_cohesive,
        mechanics_active=mechanics_active,
        rate_form_plasticity=getattr(material, "Plastic", None) is not None and not gtn,
        finite_strain_history=getattr(finite_strain, "model", None)
        in _FINITE_STRAIN_PLASTIC_MODELS,
        gtn=gtn,
        active_gtn=gtn and mechanics_active and damage_model in {"gtn", "auto"},
        eos=getattr(material, "EOS", None) is not None,
        declared_pf_channels=declared_pf_channels,
        active_pf_channels=active_pf_channels,
        thermal_pde=thermal_pde,
        retained_temperature=retained,
    )


def supports_checked_grouped_fourier_config(config: SimConfig) -> bool:
    """Check options for one grouped mechanical and Fourier solve per step.

    The checked trial rolls back the heat state with the mechanical trial, so the Krylov
    methods, the mechanical preconditioner, Newmark parameters, cutback and the number of
    cards do not enter here. The checked thermal increment runs with the Jacobi preconditioner
    or none. Maxwell–Cattaneo relaxation is refused because the trial covers Fourier heat only.
    A nonzero thermal expansion (isotropic or principal) is refused too: this checked trial has
    not been verified with a thermal eigenstrain on its rate-form groups, and without
    ``physics.mechanics.eigenstrains`` nothing reads the coefficient. The owners are PowerLaw
    cards, with isotropic Elastic cards allowed beside at least one of them.
    """
    physics = config.physics
    mechanics = physics.mechanics
    thermal = physics.thermal
    time = config.solver.time
    mech_solver = config.solver.mechanical
    thermal_solver = config.solver.thermal
    opt = config.optimization
    boundary = config.boundary_conditions
    dt = time.total / time.n_steps if time.n_steps else time.dt
    if (
        not mechanics.enabled
        or mechanics.analysis_type != "implicit_dynamic"
        or mechanics.formulation != "small_strain"
        or getattr(physics.damage, "enabled", False)
        or thermal is None
        or not thermal.enabled
        or thermal.coupling != "staggered"
        or not 0.0 < thermal.initial_temperature < math.inf
        or mech_solver is None
        or thermal_solver is None
        or thermal_solver.type != "implicit"
        or thermal_solver.preconditioner not in {"none", "diagonal"}
        or time.integrator.type != "newmark_average_accel"
        or not isinstance(dt, (float, int))
        or not 0.0 < dt < math.inf
        or time.adaptive.enabled
        or config.solver.n_T_skip != 1
        or config.mesh.element_type != "hex8"
        or config.mesh.dim != 3
        or config.mesh.integration != "full"
        or config.mesh.volumetric != "standard"
        or config.mesh.hourglass_control != "none"
        or has_cohesive_interface(config.mesh)
        or getattr(config.output.element_dump, "enabled", False)
        or opt.ti_type != "f64"
        or boundary.loads
        or boundary.initial_velocity
        or not all(
            dbc.field == "displacement" and dbc.after_ramp == "hold" for dbc in boundary.dirichlet
        )
        or len(config.materials) < 2
    ):
        return False

    # Elastic owners run the constant elastic integrator: they conduct and produce no heat.
    if not any(card.type == "PowerLawModel" for card in config.materials):
        return False
    for card in config.materials:
        elastic = card.Elastic
        material_thermal = card.Thermal
        if (
            card.type not in ("PowerLawModel", "Elastic")
            or elastic is None
            or elastic.model != "isotropic"
            or (card.Plastic is None) != (card.type == "Elastic")
            or any(
                getattr(card, name) is not None
                for name in ("Behaviour", "Criterion", "EOS", "GTN", "HyperElastic", "PF_model")
            )
            or card.yield_scatter_std != 0.0
            or card.yield_scatter_halfwidth != 0.0
            or material_thermal is None
            or not material_thermal.enabled
            or material_thermal.thermal_expansion != 0.0
            or material_thermal.thermal_expansion_principal is not None
            or material_thermal.tau_relaxation is not None
            or not isinstance(material_thermal.conductivity, (float, int))
            or not 0.0 < material_thermal.conductivity < math.inf
        ):
            return False
    return True


def supports_standalone_fourier(
    config: SimConfig,
    *,
    heat_flux: bool = False,
    prescribed_temperature: bool = False,
    radiation: bool = False,
) -> bool:
    """Check fixed-step standalone Fourier with the requested boundary mode."""
    mesh = config.mesh
    physics = config.physics
    thermal = config.solver.thermal
    if thermal is None:
        return False
    explicit = thermal.type == "explicit" and thermal.preconditioner in {"none", "diagonal"}
    # Any thermal Krylov method solves the symmetric backward-Euler system, with the Jacobi
    # preconditioner or none.
    backward_euler = thermal.type == "implicit" and thermal.preconditioner in {"none", "diagonal"}
    time = config.solver.time
    boundary = config.boundary_conditions
    temperature_boundary = (
        (
            (explicit or backward_euler)
            and not heat_flux
            and bool(boundary.dirichlet)
            and all(
                bc.field == "temperature"
                and bc.components is None
                and bc.after_ramp == "hold"
                and isinstance(bc.value, (float, int))
                and 0.0 < bc.value < math.inf
                for bc in boundary.dirichlet
            )
            and not any(
                getattr(card.Thermal, "initial_temperature", None) is not None
                for card in config.materials
            )
        )
        if prescribed_temperature
        else not boundary.dirichlet
    )
    # Radiation and tabulated conductivity are verified with Jacobi CG only.
    verified_cg = thermal.linear_solver == "cg" and thermal.preconditioner == "diagonal"
    if radiation:
        loads_allowed = (
            backward_euler
            and verified_cg
            and not heat_flux
            and not prescribed_temperature
            and bool(boundary.loads)
            and all(load.type == "radiation" for load in boundary.loads)
            and mesh.volumetric == "standard"
            and mesh.hourglass_control == "none"
            and not any(
                getattr(card.Thermal, "initial_temperature", None) is not None
                for card in config.materials
            )
        )
    elif heat_flux:
        loads_allowed = all(load.type == "heat_flux" for load in boundary.loads)
    else:
        loads_allowed = not boundary.loads
    fixed_dt = time.dt
    if time.n_steps is not None:
        fixed_dt = time.total / time.n_steps if time.n_steps > 0 else 0.0
    return (
        not physics.mechanics.enabled
        and not getattr(physics.damage, "enabled", False)
        and physics.thermal.coupling == "sequential"
        and math.isfinite(physics.thermal.initial_temperature)
        and physics.thermal.initial_temperature > 0.0
        and (explicit or backward_euler)
        and isinstance(fixed_dt, (int, float))
        and math.isfinite(fixed_dt)
        and fixed_dt > 0.0
        and not time.adaptive.enabled
        and not time.cutback.enabled
        and config.solver.n_T_skip == 1
        and config.optimization.ti_type == "f64"
        and config.optimization.field_allocation == "global"
        and mesh.element_type == "hex8"
        and mesh.dim == 3
        and mesh.integration == "full"
        and not has_cohesive_interface(mesh)
        and not getattr(config.output.element_dump, "enabled", False)
        and temperature_boundary
        and loads_allowed
        and not boundary.initial_velocity
        and all(
            card.type == "Elastic"
            and card.Plastic is None
            and card.EOS is None
            and card.GTN is None
            and card.PF_model is None
            for card in config.materials
        )
    )


def is_plain_spall_at2(card: MaterialConfig) -> bool:
    """Return whether the card uses canonical AT2 with the default elastic drive."""
    model = card.PF_model
    if (
        card.type != "Elastic"
        or getattr(card.Elastic, "model", None) != "isotropic"
        or card.HyperElastic is not None
        or card.Behaviour is not None
        or model is None
        or model.pf_type != "spall"
        or model.deviatoric_spall_closure != "none"
        or model.params is None
    ):
        return False
    params = model.params
    # model='at2_miehe' normalises to exactly these canonical coefficients.
    at2 = params.model == "at2_miehe" or (
        params.model == "canonical"
        and (params.xi, params.m, params.a1, params.a2, params.a3) == (0.0, 2.0, 2.0, -0.5, 0.0)
        and params.c_alpha == 2.0
    )
    return at2 and params.eta_d == 0.0 and params.drive is None


def _supports_partial_spall_history(config: SimConfig, cards: list[MaterialConfig]) -> bool:
    # Check owner count before reading route options. See lesson L20261111-mex5.
    if len(cards) != 3:
        return False
    physics = config.physics
    damage = physics.damage
    solver = config.solver.damage
    mechanics = physics.mechanics
    mechanical = config.solver.mechanical
    mesh = config.mesh
    options = config.optimization
    active = [card for card in cards if card.PF_model is not None]
    return (
        uses_partial_spall_history(physics)
        and len(active) == 2
        and all(is_plain_spall_at2(card) for card in active)
        and (active[0].Elastic.E, active[0].Elastic.nu, active[0].PF_model)
        != (active[1].Elastic.E, active[1].Elastic.nu, active[1].PF_model)
        and all(
            card.type == "Elastic"
            and getattr(card.Elastic, "model", None) == "isotropic"
            and card.yield_scatter_std == card.yield_scatter_halfwidth == 0.0
            and all(
                getattr(card, name) is None
                for name in (
                    "orientation",
                    "GTN",
                    "EOS",
                    "Cohesive",
                    "Criterion",
                    "Plastic",
                    "Behaviour",
                    "HyperElastic",
                )
            )
            for card in cards
        )
        and damage.initial_damage is None
        and damage.coupling == "staggered"
        and damage.pf_viscosity == damage.pf_viscosity_asb == 0.0
        and not damage.erosion.enabled
        and mechanics.enabled
        and mechanics.analysis_type == "quasi_static"
        and mechanics.formulation == "small_strain"
        and not getattr(physics.thermal, "enabled", False)
        and mesh.dim == 3
        and mesh.element_type == "hex8"
        and mesh.integration == "full"
        and mesh.volumetric == "standard"
        and mesh.hourglass_control == "none"
        and not has_cohesive_interface(mesh)
        and not getattr(config.output.element_dump, "enabled", False)
        and options.ti_type == "f64"
        and options.field_allocation in {"global", "adaptive"}
        and mechanical.type == "newton_krylov"
        and mechanical.linear_solver == "cg"
        and mechanical.preconditioner == "diagonal"
        and mechanical.load_predictor == "none"
        and solver is not None
        and solver.type == "staggered_iteration"
        and solver.on_stagger_failure == "raise"
        and solver.phi_solver.type == "cg"
        and solver.phi_solver.preconditioner in {"none", "diagonal"}
        and solver.phi_solver.reduction_mode == "kahan"
        and not config.solver.time.adaptive.enabled
        and config.solver.time.cutback.enabled
        and all(
            bc.field in {"displacement", "phase_field"} and bc.after_ramp == "hold"
            for bc in config.boundary_conditions.dirichlet
        )
        and all(
            load.type in {"traction", "body_force"} for load in config.boundary_conditions.loads
        )
    )


def _log_card_laws(config: SimConfig, owners: list, damage_model: str | None) -> None:
    """Log each card's law, active damage law and element count when a damage model is on.

    A card without a damage block runs undamaged beside damaged cards, so a forgotten block
    is not an error; this line is where it shows.
    """
    if damage_model is None or damage_model == "none":
        return
    counts: dict[int, int] = {}
    for domain, card, _ in owners:
        counts[card.id] = counts.get(card.id, 0) + int(getattr(domain, "nelem", 0))
    seen: set[int] = set()
    for _, card, traits in owners:
        if card.id in seen:
            continue
        seen.add(card.id)
        if traits.active_gtn:
            behaviour = getattr(getattr(card, "Behaviour", None), "model", None)
            law = "generalized GTN" if behaviour == "GeneralizedAnisotropicGTN" else "GTN"
        elif traits.active_pf_channels:
            law = f"phase field ({', '.join(traits.active_pf_channels)})"
        else:
            law = "none"
        logger.info(
            "material ID %s: law %s, damage law %s, %d elements",
            card.id,
            getattr(card, "type", None),
            law,
            counts[card.id],
        )


def validate_domain_material_routes(config: SimConfig, domains: Iterable[DomainInfo]) -> None:
    """Refuse owner/channel combinations the global operator and strategy cannot run."""
    from tifem.Sim_managers.config.schema import ConductivityTable

    physics = getattr(config, "physics", None)
    damage = getattr(physics, "damage", None)
    damage_model = _active_damage_model(physics)
    requested_pf = getattr(damage, "pf_type", None)
    thermal = getattr(physics, "thermal", None)
    expected_pf = _PF_CHANNELS.get(requested_pf)
    domains = list(domains)
    first_pf: tuple[PFChannel, ...] | None = None
    owners = [
        (
            domain,
            config.materials[domain.mat],
            resolve_material_traits(config.materials[domain.mat], physics),
        )
        for domain in domains
    ]
    if any(getattr(card, "HyperElastic", None) is not None for _, card, _ in owners):
        from tifem.Sim_managers.config.predicates import log_strain_card_problems

        cards = [config.materials[index] for index in sorted({domain.mat for domain in domains})]
        problems = log_strain_card_problems(config, cards)
        if problems:
            raise NotImplementedError("; ".join(problems))
    thermal_solver = getattr(getattr(config, "solver", None), "thermal", None)
    if getattr(thermal_solver, "type", None) == "implicit_mcv":
        relaxation_by_owner = {
            card.id: getattr(card.Thermal, "tau_relaxation", None)
            for _, card, traits in owners
            if traits.thermal_pde and getattr(card, "Thermal", None) is not None
        }
        if len(set(relaxation_by_owner.values())) > 1:
            raise NotImplementedError(
                "implicit_mcv requires a common Thermal.tau_relaxation across active domains. "
                "Unequal relaxation needs a conservative heat-flux/interface formulation. "
                f"Active material relaxation times: {dict(sorted(relaxation_by_owner.items()))}"
            )
    boundary = getattr(config, "boundary_conditions", None)
    heat_flux = any(
        getattr(load, "type", None) == "heat_flux" for load in getattr(boundary, "loads", ()) or ()
    )
    radiation = any(
        getattr(load, "type", None) == "radiation" for load in getattr(boundary, "loads", ()) or ()
    )
    if radiation and (
        not getattr(thermal, "enabled", False)
        or not all(traits.thermal_pde for _, _, traits in owners)
        or not supports_standalone_fourier(config, radiation=True)
    ):
        raise NotImplementedError(
            "Radiation requires fully active standalone f64 full HEX8, fixed-step "
            "linearized backward Euler with CG and diagonal preconditioning, positive finite "
            "initial Kelvin temperature, and only radiative loads on convex planar exterior faces."
        )
    regional_temperature = any(
        getattr(getattr(card, "Thermal", None), "initial_temperature", None) is not None
        for card in config.materials
    )
    tabulated_conductivity = any(
        isinstance(getattr(getattr(card, "Thermal", None), "conductivity", None), ConductivityTable)
        for card in config.materials
    )
    if tabulated_conductivity and (
        not getattr(thermal, "enabled", False)
        or not all(traits.thermal_pde for _, _, traits in owners)
        or not regional_temperature
        or not supports_standalone_fourier(config)
        or config.solver.thermal.type != "implicit"
        or config.solver.thermal.linear_solver != "cg"
        or config.solver.thermal.preconditioner != "diagonal"
    ):
        raise NotImplementedError(
            "Tabulated conductivity requires fully active standalone f64 full HEX8 "
            "Fourier backward Euler with CG and diagonal preconditioning, fixed steps, "
            "owner initial temperatures, and natural insulation."
        )
    if regional_temperature:
        grouped_owner_initialization = (
            supports_checked_grouped_fourier_config(config)
            and {card.id for _, card, _ in owners} == {card.id for card in config.materials}
            and all(traits.thermal_pde for _, _, traits in owners)
        )
        if (
            not getattr(thermal, "enabled", False)
            or not any(traits.thermal_pde for _, _, traits in owners)
            or not (
                supports_standalone_fourier(config, heat_flux=heat_flux)
                or grouped_owner_initialization
            )
        ):
            raise NotImplementedError(
                "Thermal.initial_temperature requires standalone Fourier or fully prescribed "
                "checked grouped mechanics–Fourier on full 3D HEX8 with a fixed step."
            )
    if heat_flux and (
        not getattr(thermal, "enabled", False)
        or not any(traits.thermal_pde for _, _, traits in owners)
        or not supports_standalone_fourier(config, heat_flux=True)
    ):
        raise NotImplementedError(
            "heat_flux requires fixed-step standalone Fourier on full 3D HEX8 with a finite "
            "scalar exterior heat flux and no prescribed temperature or other loads."
        )
    prescribed_temperature = any(
        getattr(bc, "field", None) == "temperature"
        for bc in getattr(boundary, "dirichlet", ()) or ()
    )
    partial_thermal = (
        getattr(thermal, "enabled", False)
        and any(traits.thermal_pde for _, _, traits in owners)
        and any(not traits.thermal_pde for _, _, traits in owners)
        and supports_standalone_fourier(
            config, heat_flux=heat_flux, prescribed_temperature=prescribed_temperature
        )
    )
    if damage_model == "auto":
        cards_by_id = {card.id: card for _, card, _ in owners}
        if uses_partial_explicit_spall(physics):
            channels = {card.id: traits.active_pf_channels for _, card, traits in owners}
            if (
                len(cards_by_id) != len(config.materials)
                or len(cards_by_id) != 2
                or list(channels.values()).count(("spall",)) != 1
                or list(channels.values()).count(()) != 1
                or any(card.type != "JohnsonCook" for card in cards_by_id.values())
            ):
                raise NotImplementedError(
                    "Explicit damage.model='auto' requires one Zhang-spall Johnson–Cook "
                    "owner and one phase-inactive Johnson–Cook owner"
                )
        elif len(cards_by_id) != len(config.materials) or not _supports_partial_spall_history(
            config, list(cards_by_id.values())
        ):
            details = ", ".join(
                f"material ID {card.id} in domain {domain.did}" for domain, card, _ in owners
            )
            raise NotImplementedError(
                f"damage.model='auto' ({details}) requires two distinct isotropic Elastic "
                "canonical AT2 spall owners and one undamaged isotropic Elastic owner. "
                "This route requires full 3D HEX8 small-strain f64 quasi-static mechanics, "
                "held displacement and phase_field conditions, Kahan CG history with optional "
                "diagonal, strict stagger "
                "convergence and cutback."
            )
    if damage_model == "gtn" and not any(traits.active_gtn for _, _, traits in owners):
        raise ValueError("damage.model='gtn' requires a GTN law on at least one active bulk domain")
    mechanics = getattr(physics, "mechanics", None)
    formulation = getattr(mechanics, "formulation", None)
    deletion_knobs = sorted(
        {"gp_failure_fraction", "ramp_window"} & set(getattr(damage, "model_fields_set", ()))
    )
    if (
        damage_model == "gtn"
        and deletion_knobs
        and getattr(mechanics, "analysis_type", "explicit_dynamic") != "explicit_dynamic"
    ):
        # Implicit GTN steps evaluate the return map only: no point is deleted and no force
        # is ramped out, so the knobs would be ignored.
        raise ValueError(
            f"damage.{' and damage.'.join(deletion_knobs)} set GTN element deletion, which "
            "acts on explicit dynamics only; implicit GTN steps delete no element. Remove "
            "the setting or run explicit dynamics"
        )
    if damage_model == "gtn" and formulation not in (None, "total_lagrangian"):
        # Small strain exists in the per-card (grouped) classical GTN integrators only, on
        # explicit dynamics and quasi-static steps. Every other GTN integrator has
        # total-Lagrangian corotational kinematics and does not read the formulation, so
        # another value would run that update under another name.
        small_strain_route = (
            formulation == "small_strain"
            and getattr(mechanics, "analysis_type", None) in ("explicit_dynamic", "quasi_static")
            and len({card.id for _, card, _ in owners}) > 1
            and not any(
                getattr(getattr(card, "Behaviour", None), "model", None)
                == "GeneralizedAnisotropicGTN"
                for _, card, _ in owners
            )
        )
        if not small_strain_route:
            raise ValueError(
                f"damage.model='gtn' requires physics.mechanics.formulation='total_lagrangian' "
                f"(got {formulation!r}): the GTN integrators implement the total-Lagrangian "
                "corotational update, and small strain only for classical GTN cards on "
                "explicit dynamics or quasi-static steps in a run with several material cards"
            )
    _log_card_laws(config, owners, damage_model)
    for domain, card, traits in owners:
        owner = f"material ID {card.id} in domain {domain.did}"
        if traits.is_cohesive:
            raise ValueError(f"{owner}: cohesive material cannot own a bulk domain")
        if getattr(thermal, "enabled", False) and not traits.thermal_pde and not partial_thermal:
            raise NotImplementedError(
                f"{owner}: Thermal.enabled=False requires domain-restricted thermal assembly "
                "and retained GP temperature. The supported envelope requires at least one "
                "active thermal domain, f64 full 3D HEX8, global allocation, standalone "
                "Fourier (explicit, or backward Euler with Jacobi preconditioning) "
                "at a fixed step with natural insulation, constant exterior heat flux, "
                "or held positive temperature, "
                "solver.time.cutback.enabled=false, and no adaptive stepping or subcycling."
            )
        if not traits.mechanics_active:
            if damage_model in {"gtn", "phase_field"}:
                raise NotImplementedError(f"{owner}: {damage_model} requires active mechanics")
            continue
        if damage_model == "none" and (traits.gtn or traits.declared_pf_channels):
            raise ValueError(f"{owner}: damage.model='none' conflicts with its damage law")
        if damage_model == "gtn" and not traits.active_gtn:
            # A card without a damage law runs undamaged beside the GTN cards. A card that
            # declares the other family is never run undamaged.
            if getattr(card, "PF_model", None) is not None:
                raise ValueError(
                    f"{owner}: damage.model='gtn' conflicts with its phase-field law; under "
                    "'gtn' a card carries a GTN law or no damage law"
                )
            continue
        if damage_model != "phase_field":
            continue
        if traits.gtn:
            raise ValueError(
                f"{owner}: damage.model='phase_field' conflicts with its GTN law; under "
                "'phase_field' a card carries a phase-field law"
            )
        active = traits.active_pf_channels
        if not active:
            raise NotImplementedError(
                f"{owner}: damage.model='phase_field' requires a phase-field law on every "
                "active bulk domain"
            )
        if expected_pf is not None and active != expected_pf:
            raise ValueError(
                f"{owner}: damage.pf_type={requested_pf!r} conflicts with material "
                f"PF channels {active}"
            )
        if requested_pf is None and len(active) > 1:
            raise NotImplementedError(
                f"{owner}: dual phase-field channels require damage.pf_type='coupled' "
                "for the global operator"
            )
        if first_pf is not None and active != first_pf:
            raise NotImplementedError(
                f"{owner}: PF channels {active} differ from {first_pf}; "
                "the global phase-field operator uses one channel selection"
            )
        first_pf = active
