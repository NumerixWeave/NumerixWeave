"""Config predicates shared by allocation, strategies and factories (``has_plasticity``, ``has_gtn``, ...).

Each predicate tolerates partially stubbed configs and returns False for missing attributes.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tifem.Sim_managers.allocation.field_registry import AllocationRoute
    from tifem.Sim_managers.config.schema import SimConfig


#: Room temperature in K, the absolute units every hardening ``get_Q(T)`` expects. Lives
#: here because schema must stay Taichi-free and FE_integrators cannot import Sim_managers
#: at module scope. 0 K is not a neutral default: JohnsonCook loses thermal softening and
#: Voce's ``exp(-alpha (T - T_ref))`` blows up.
ROOM_TEMPERATURE_K = 293.15


def _uses_partial_spall(physics: object, approach: str) -> bool:
    damage = getattr(physics, "damage", None)
    return bool(
        getattr(damage, "enabled", False)
        and getattr(damage, "model", None) == "auto"
        and getattr(damage, "pf_type", None) == "spall"
        and getattr(damage, "solver_approach", None) == approach
    )


def uses_partial_spall_history(physics: object) -> bool:
    """Whether the input requests per-owner participation in one spall history field."""
    return _uses_partial_spall(physics, "history")


def uses_partial_explicit_spall(physics: object) -> bool:
    """Whether the input requests a forward-Euler spall field on some owners."""
    return _uses_partial_spall(physics, "explicit")


def hp_multigrid_release_refusal(config: SimConfig) -> str | None:
    """Why ``config`` cannot use ``hp_multigrid``, or None when the combination is safe.

    The mechanical AMG preconditioner copies the Dirichlet mask to the host once when it is
    wired and builds its free-DOF selection and constrained tangent from that copy. A
    displacement condition with ``after_ramp='release'`` later clears the mask on the device and
    nothing refreshes the copy, so the preconditioner would keep the released DOFs fixed.
    Explicit dynamics never builds the preconditioner and is not refused. Every route that wires
    ``hp_multigrid`` for mechanics reports this same reason.
    """
    physics = getattr(config, "physics", None)
    mechanics = getattr(physics, "mechanics", None)
    mechanical = getattr(getattr(config, "solver", None), "mechanical", None)
    bc = getattr(config, "boundary_conditions", None)
    if (
        getattr(mechanics, "analysis_type", None) == "explicit_dynamic"
        or getattr(mechanical, "preconditioner", None) != "hp_multigrid"
        or not any(
            getattr(d, "after_ramp", None) == "release" for d in getattr(bc, "dirichlet", ())
        )
    ):
        return None
    return (
        "a Dirichlet condition with after_ramp='release' cannot be combined with the "
        "hp_multigrid preconditioner: it captures the Dirichlet mask at setup and would "
        "precondition with stale constraints after the release"
    )


def has_plasticity(config: SimConfig) -> bool:
    """True if any material carries a ``Plastic`` block; a missing ``materials`` counts as False."""
    materials = getattr(config, "materials", ())
    return any(getattr(mat, "Plastic", None) is not None for mat in materials)


def mechanical_tangent_policy(config: SimConfig) -> dict[str, bool] | None:
    """The ``update_operator`` policy that keeps the mechanical tangent at the current state.

    A small-strain operator assembles its tangent once and reuses it unless the call passes
    ``{"force": True}``. With a plastic card the tangent follows the plastic state, and with
    phase-field damage the stiffness is degraded by the current phase field, so every solve
    must rebuild it, one assembly per call; reusing the first one turns Newton into a
    fixed-point iteration that can stall or diverge. An elastic small-strain run without
    damage keeps its constant tangent, and other formulations rebuild on every call anyway:
    both get ``None``. see lesson L491
    """
    physics = getattr(config, "physics", None)
    mechanics = getattr(physics, "mechanics", None)
    if getattr(mechanics, "formulation", None) != "small_strain":
        return None
    damage = getattr(physics, "damage", None)
    phase_field = bool(getattr(damage, "enabled", False)) and (
        getattr(damage, "model", None) == "phase_field"
    )
    if has_plasticity(config) or phase_field:
        return {"force": True}
    return None


def uses_rate_form_eigenstrain_rotation(config: SimConfig) -> bool:
    """True iff the corotational rate form carries a per-point material rotation (``EigRot``).

    Needed by an orthotropic thermal expansion on the Total Lagrangian rate-form plastic route
    (implicit mechanics, or explicit dynamics with the thermal PDE off): its increment is
    expressed in ``R_half Q_n`` with ``Q_n`` carried like the stress. Isotropic expansion never
    reads a frame.
    """
    physics = getattr(config, "physics", None)
    mechanics = getattr(physics, "mechanics", None)
    eigenstrains = getattr(mechanics, "eigenstrains", None)
    if not isinstance(eigenstrains, (list, tuple)) or "thermal" not in eigenstrains:
        return False
    if getattr(mechanics, "formulation", None) != "total_lagrangian":
        return False
    analysis = getattr(mechanics, "analysis_type", None)
    thermal_on = bool(getattr(getattr(physics, "thermal", None), "enabled", False))
    if analysis not in ("quasi_static", "implicit_dynamic") and not (
        analysis == "explicit_dynamic" and not thermal_on
    ):
        return False
    if not has_plasticity(config):
        return False
    for mat in getattr(config, "materials", ()) or ():
        principal = getattr(getattr(mat, "Thermal", None), "thermal_expansion_principal", None)
        if principal is not None and len({float(a) for a in principal}) > 1:
            return True
    return False


def has_gtn(config: SimConfig) -> bool:
    """True if ``physics.damage.model == "gtn"``.

    GTN must route to the GTN integrator: its constitutive object lacks the
    ``Closest_Point_Projection`` / ``get_Cep_cpp*`` interface the EVP integrator calls.
    """
    physics = getattr(config, "physics", None)
    damage = getattr(physics, "damage", None) if physics is not None else None
    if damage is None:
        return False
    if getattr(damage, "enabled", True) is False:
        return False
    return getattr(damage, "model", None) == "gtn"


#: Hardening laws of the grouped generalized-GTN route, by card ``type``.
GROUPED_GENERALIZED_GTN_LAWS = ("VoceHardening", "PowerLawModel", "PowerLawSimp", "JohnsonCook")
#: Criteria of the grouped generalized-GTN route (the ones its manager-level test covers).
GROUPED_GENERALIZED_GTN_CRITERIA = ("hill48", "yld2004_18p", "yld2011_27p")


def uses_grouped_generalized_gtn(config: SimConfig) -> bool:
    """Select the owned state for two or more explicit generalized-GTN porous cards.

    Each card is an isotropic-elastic porous material with its own moduli, density and
    specific heat, one of :data:`GROUPED_GENERALIZED_GTN_LAWS` (any rate sensitivity and
    thermal softening the card expresses), strain nucleation and adiabatic heating
    (``QT_factor``) allowed, and a criterion from :data:`GROUPED_GENERALIZED_GTN_CRITERIA`.
    Stress nucleation, the reserved GTN blocks, palettes, per-point nucleation,
    ``Behaviour.options`` beyond ``mode``/``max_iter``/``rel_tol`` (so no ``gtn_parameters``),
    yield scatter, thermal expansion (it would act without eigenstrains) and non-porous
    blocks are refused, as are the run settings listed in the body.
    """
    from tifem.Sim_managers.config.schema import (
        JohnsonCookParams,
        PowerLawRateParams,
        PowerLawSimpleParams,
        SimConfig,
        VoceHardeningParams,
    )

    if not isinstance(config, SimConfig) or len(config.materials) < 2 or not has_gtn(config):
        return False

    plastic_params = {
        "VoceHardening": VoceHardeningParams,
        "PowerLawModel": PowerLawRateParams,
        "PowerLawSimp": PowerLawSimpleParams,
        "JohnsonCook": JohnsonCookParams,
    }

    def supported_card(card):
        elastic, plastic, gtn = card.Elastic, card.Plastic, card.GTN
        thermal, criterion_cfg, behaviour = card.Thermal, card.Criterion, card.Behaviour
        if behaviour is None or behaviour.model != "GeneralizedAnisotropicGTN":
            return False
        options = behaviour.options or {}
        return (
            card.type in GROUPED_GENERALIZED_GTN_LAWS
            and isinstance(plastic, plastic_params[card.type])
            and elastic is not None
            and elastic.model == "isotropic"
            and all(math.isfinite(value) for value in (elastic.E, elastic.nu))
            and material_resolves_density(card)
            and material_resolves_specific_heat(card)
            and (
                thermal is None
                or (
                    thermal.thermal_expansion == 0.0 and thermal.thermal_expansion_principal is None
                )
            )
            and gtn is not None
            and 0.0 < gtn.initial_void_fraction < gtn.ff < 1.0
            and 0.0 <= gtn.fc < gtn.ff
            and all(math.isfinite(value) and value > 0.0 for value in (gtn.q1, gtn.q2))
            and all(
                getattr(gtn, name) is None
                for name in ("palette", "stress_nucleation", "shear", "gld", "eos")
            )
            and not gtn.per_gp_f_N_strain
            and not gtn.per_gp_f_N_stress
            and criterion_cfg is not None
            and criterion_cfg.model in GROUPED_GENERALIZED_GTN_CRITERIA
            and options.get("mode") == "explicit"
            and options.keys() <= {"mode", "max_iter", "rel_tol"}
            and all(
                getattr(card, name) is None
                for name in ("EOS", "PF_model", "HyperElastic", "Cohesive")
            )
            and card.yield_scatter_std == card.yield_scatter_halfwidth == 0.0
        )

    physics, mesh, options, solver = config.physics, config.mesh, config.optimization, config.solver
    mechanics, time, bc = physics.mechanics, solver.time, config.boundary_conditions
    return (
        mechanics.enabled
        and mechanics.analysis_type == "explicit_dynamic"
        and mechanics.formulation == "total_lagrangian"
        and solver.mechanical.type == "explicit_central_diff"
        and isinstance(time.dt, (float, int))
        and math.isfinite(time.dt)
        and time.dt > 0.0
        and time.n_steps is None
        and not time.adaptive.enabled
        and not physics.damage.erosion.enabled
        and not getattr(physics.thermal, "enabled", False)
        and mesh.element_type == "hex8"
        and mesh.dim == 3
        and mesh.integration == "full"
        and mesh.volumetric == "standard"
        and mesh.hourglass_control == "none"
        and mesh.cohesive_block is None
        and not getattr(config.output.element_dump, "enabled", False)
        and options.ti_type == "f64"
        and options.field_allocation in {"global", "adaptive"}
        and not bc.initial_velocity
        and all(load.type == "traction" for load in bc.loads)
        and all(dbc.field == "displacement" and dbc.after_ramp == "hold" for dbc in bc.dirichlet)
        and all(supported_card(card) for card in config.materials)
    )


def material_requires_specific_heat(mat: object) -> bool:
    """True iff *mat* has a ``Plastic`` or ``GTN`` block: Taylor-Quinney heating needs ``cp`` even when adiabatic."""
    return getattr(mat, "Plastic", None) is not None or getattr(mat, "GTN", None) is not None


def requires_specific_heat(config: SimConfig) -> bool:
    """True if any material needs a specific heat ``cp`` (driven by material blocks, not by thermal.enabled)."""
    materials = getattr(config, "materials", ())
    return any(material_requires_specific_heat(mat) for mat in materials)


def material_resolves_density(mat: object) -> bool:
    """True iff *mat* has a finite positive ``Physical.rho`` (legacy ``Elastic.rho`` / ``EOS.rho0`` seed it)."""
    physical = getattr(mat, "Physical", None)
    rho = getattr(physical, "rho", None)
    try:
        return rho is not None and math.isfinite(float(rho)) and float(rho) > 0.0
    except (TypeError, ValueError):
        return False


def material_resolves_specific_heat(mat: object) -> bool:
    """True iff *mat* has ``Physical.cp`` after reconciliation (``Thermal.specific_heat`` seeds it)."""
    physical = getattr(mat, "Physical", None)
    return physical is not None and getattr(physical, "cp", None) is not None


# Finite-strain (multiplicative) plastic laws with their own be/ep GP history, bound via
# ticonstit's FINITE_STRAIN_MODEL_TABLE (no ``Plastic`` block, so has_plasticity is False).
# Keep in sync with the table entries whose built object sets ``requires_history = True``.
_FINITE_STRAIN_PLASTIC_MODELS = frozenset(
    {"log_strain_j2", "log_strain_hill", "log_strain_associative"}
)

# Subset of _FINITE_STRAIN_PLASTIC_MODELS built as FiniteStrainBehaviour_v1 bricks: their
# ``eval_pk2`` returns ∂S/∂F (R4), not the 6×6 ∂S/∂E the elastic history route expects,
# so they must use the plastic integrator's STATE route.
_FINITE_STRAIN_STATE_MODELS = frozenset({"log_strain_associative"})


def has_finite_strain_plasticity(config: SimConfig) -> bool:
    """True if any ``HyperElastic`` model is a finite-strain plastic law needing ``be_t`` / ``ep_t`` GP history.

    Distinct from the rate-form ``Plastic`` route (:func:`has_plasticity`). Missing
    attributes count as False.
    """
    return _any_hyperelastic_model_in(config, _FINITE_STRAIN_PLASTIC_MODELS)


def has_finite_strain_state_plasticity(config: SimConfig) -> bool:
    """True if any material is a ``FiniteStrainBehaviour_v1`` brick (``_FINITE_STRAIN_STATE_MODELS``).

    Such materials route to the plastic integrator's grouped finite-strain TL route even
    though they carry no ``Plastic`` block. Missing attributes count as False.
    """
    return _any_hyperelastic_model_in(config, _FINITE_STRAIN_STATE_MODELS)


def _any_hyperelastic_model_in(config: SimConfig, names: frozenset[str]) -> bool:
    """True iff some material's ``HyperElastic.model`` is in *names* (defensive)."""
    materials = getattr(config, "materials", ())
    for mat in materials:
        he = getattr(mat, "HyperElastic", None)
        if he is not None and getattr(he, "model", None) in names:
            return True
    return False


# PF drive: which per-driver drive blocks a material carries, by PF_model.pf_type.
_PF_DRIVE_SLOTS = {"asb": (("shear", None),), "spall": (("spall", None),)}
_PF_DRIVE_SLOTS["coupled"] = (("shear", "asb"), ("spall", "spall"))

#: GP fields the resolved drives need, allocated only when some driver uses them: the
#: accumulated plastic works and the EOS path-integral state (energy + internal energy).
PF_DRIVE_FIELDS = ("W_p_dev", "W_p_vol_tensile", "psi_vol_eos_full", "E_int_eos")


def uses_crack_normal_spall_closure(config: SimConfig) -> bool:
    """True iff some material's ``PF_model.deviatoric_spall_closure`` is a crack-normal closure.

    The experimental ``crack_normal`` closure (ticonstit ``CRACK_NORMAL_SPALL_CLOSURES``); its
    per-GP crack normal ``CrackN`` is route-gated by ``allocation_route``.
    """
    from ticonstit.bricks.damage_coupling import closure_uses_crack_normal

    for mat in getattr(config, "materials", ()) or ():
        pf = getattr(mat, "PF_model", None)
        if pf is not None and closure_uses_crack_normal(
            getattr(pf, "deviatoric_spall_closure", "none")
        ):
            return True
    return False


def material_pf_drive_specs(mat: object) -> dict:
    """Resolved ``{driver: PFDriveSpec}`` of a material's ``PF_model`` (empty without one).

    The rules (defaults, plasticity / pressure-dependence / EOS checks) are ticonstit's
    ``resolve_pf_drive_spec``, fed with the plasticity traits of the family the material builds
    to; imported lazily so the schema module stays Taichi-free at import.

    Raises:
        ValueError: a drive block violates the rules.
    """
    pf = getattr(mat, "PF_model", None)
    params = getattr(pf, "params", None)
    slots = _PF_DRIVE_SLOTS.get(getattr(pf, "pf_type", None))
    if pf is None or params is None or slots is None:
        return {}
    from ticonstit.Mat_Obj_builder import material_plasticity_traits
    from ticonstit.PFF.pf_drive import resolve_pf_drive_spec

    behaviour = getattr(mat, "Behaviour", None)
    traits_input = {
        "type": getattr(mat, "type", None),
        "GTN": {} if getattr(mat, "GTN", None) is not None else None,
        "Cohesive": {} if getattr(mat, "Cohesive", None) is not None else None,
        "HyperElastic": {} if getattr(mat, "HyperElastic", None) is not None else None,
        "Behaviour": {"model": getattr(behaviour, "model", None)} if behaviour else None,
    }
    has_plasticity, pressure_dependent = material_plasticity_traits(traits_input)
    specs = {}
    for driver, attr in slots:
        sub = params if attr is None else getattr(params, attr, None)
        drive = getattr(sub, "drive", None)
        raw = None if drive is None else drive.model_dump(exclude_none=True)
        specs[driver] = resolve_pf_drive_spec(
            driver,
            raw,
            has_plasticity=has_plasticity,
            pressure_dependent_plasticity=pressure_dependent,
            has_eos=getattr(mat, "EOS", None) is not None,
        )
    return specs


def pf_drive_field_names(config: SimConfig) -> frozenset[str]:
    """Names in :data:`PF_DRIVE_FIELDS` the configured PF drives need (empty without phase field).

    ``E_int_eos`` is also needed by any EOS material on the explicit PF route, whose return
    reads the EOS internal energy from it.
    """
    damage = getattr(getattr(config, "physics", None), "damage", None)
    if damage is None or not getattr(damage, "enabled", False):
        return frozenset()
    if getattr(damage, "model", None) != "phase_field":
        return frozenset()
    names: set[str] = set()
    # The explicit PF route carries the EOS pressure, whose internal energy is E_int_eos.
    mechanics = getattr(getattr(config, "physics", None), "mechanics", None)
    explicit = getattr(mechanics, "analysis_type", None) == "explicit_dynamic"
    for mat in getattr(config, "materials", ()) or ():
        if explicit and getattr(mat, "EOS", None) is not None:
            names.add("E_int_eos")
        for driver, spec in material_pf_drive_specs(mat).items():
            if spec.plastic:
                names.add("W_p_dev" if driver == "shear" else "W_p_vol_tensile")
            if spec.elastic and spec.eos_energy == "full":
                names.update(("psi_vol_eos_full", "E_int_eos"))
    return frozenset(names)


def allocation_route(config: SimConfig) -> AllocationRoute:
    """Route flags of the registry's route-gated fields (``field_registry.AllocationRoute``).

    Only an explicit-dynamics run without thermal coupling drops anything (thermal coupling
    selects the staggered strategy, which keeps the full set):

    * ``mech_tangent`` off: no Newton solve assembles ``Ktangent`` / ``GlobalDiag`` / ``dU``,
      unless ``output.element_dump`` recomputes the tangent;
    * on the explicit phase-field mechanics (``MechanicalVPFIntegrator``, i.e. phase field
      without GTN): ``eprate`` off (write-only there), ``small_strain_archive`` off on the TL
      formulation (``Stress0`` / ``Strain0`` are read only by its small-strain branch), and
      ``pf_matrix`` off with ``solver_approach: explicit`` (the forward-Euler sweep reads no
      ``K_phi``);
    * on that forward-Euler sweep (``ExplicitForwardEulerPFFStrategy``, no stagger loop):
      ``step_archive`` off (``Velocity0`` / ``Stress_eff0`` / ``Phi0(_shear)`` alias their
      current fields; each is read only before the step overwrites it) and ``pf_increment`` off
      (``dPhi(_shear)`` is identically zero there).

    ``crack_normal`` (the experimental crack-normal spall closure's ``CrackN``) is the one flag
    that is on only where it is read: the explicit phase-field mechanics with a material that
    selects the closure.
    """
    from tifem.Sim_managers.allocation.field_registry import AllocationRoute

    physics = getattr(config, "physics", None)
    mechanics = getattr(physics, "mechanics", None)
    thermal = getattr(physics, "thermal", None)
    has_thermal = thermal is not None and bool(getattr(thermal, "enabled", False))
    explicit = (
        mechanics is not None
        and bool(getattr(mechanics, "enabled", False))
        and getattr(mechanics, "analysis_type", None) == "explicit_dynamic"
        and not has_thermal
    )
    damage = getattr(physics, "damage", None)
    has_pf = (
        damage is not None
        and bool(getattr(damage, "enabled", False))
        and getattr(damage, "model", None) == "phase_field"
    ) or uses_partial_explicit_spall(physics)
    vpf = explicit and has_pf and not has_gtn(config)
    dump_cfg = getattr(getattr(config, "output", None), "element_dump", None)
    element_dump = dump_cfg is not None and bool(getattr(dump_cfg, "enabled", False))
    forward_euler = vpf and getattr(damage, "solver_approach", None) == "explicit"
    return AllocationRoute(
        mech_tangent=not explicit or element_dump,
        pf_matrix=not forward_euler,
        small_strain_archive=not (
            vpf and getattr(mechanics, "formulation", None) == "total_lagrangian"
        ),
        eprate=not vpf,
        material=has_thermal,
        crack_normal=vpf and uses_crack_normal_spall_closure(config),
        step_archive=not forward_euler,
        pf_increment=not forward_euler,
    )
