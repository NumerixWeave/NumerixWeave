"""Which configurations a decomposed run accepts, the same for both decompositions.

Taichi-free at import and a pure function of the config, so every rank reaches the same
answer without communicating: the config schema calls :func:`centroid_slab_refusals` while
validating, and the manager may call it again at setup before it allocates anything.

Admitted routes (:func:`admitted_route`), each f64, on a 3-D mesh of one element family
(:data:`ELEMENT_FAMILY`: HEX8 with the full 2x2x2 rule, HEX20, TET4 or TET10; a homogeneous
HEX20 mesh builds its eight-point stiffness whatever ``mesh.integration`` says) with standard
volumetric kinematics, one material card, without the thermal PDE. Explicit dynamics, total
Lagrangian:

- ``"elastic"``: an isotropic ``Elastic`` card without damage (``ExplicitDynamicStrategy``);
- ``"powerlaw_spall"``: a ``PowerLawModel`` card without an equation of state, with
  forward-Euler spall phase-field damage (``damage.model: phase_field``,
  ``solver_approach: explicit``, ``pf_type: spall``; ``ExplicitForwardEulerPFFStrategy``)
  without erosion or damage subcycling;
- ``"johnsoncook_coupled"``: a ``JohnsonCook`` card with a Gruneisen ``EOS`` block and two
  forward-Euler damage fields, spall and shear (``pf_type: coupled``, ``solver_approach:
  explicit``), coupled through the combined damage (``pf_coupling: coupled``), on HEX8 only,
  without damage subcycling, with element erosion in either ``mode``. The shear block is
  ``canonical`` and the spall block ``zhang_spall_pfczm`` calibrated with the EOS modulus, with
  the drive terms of :data:`COUPLED_DRIVES` (the model of Zhang et al. 2023, demo fem/26). Their
  scalar parameters are free. The card may scatter its yield stress per element with a seed:
  every rank draws the stream of the whole mesh and keeps its own elements.

Implicit (:data:`IMPLICIT_ANALYSES`: quasi-static, or Newmark dynamics), by
Newton with any Krylov method and the preconditioners of :data:`IMPLICIT_PRECONDITIONERS`, with
the stored or the quadrature-point tangent:

- ``"elastic"``: an isotropic ``Elastic`` card without damage, small strain or total Lagrangian;
  on HEX8 also the one-point rule with hourglass control;
- ``"hyperelastic"``: a ``HyperElastic`` card of a stateless law
  (:data:`IMPLICIT_HYPERELASTIC_MODELS`) without damage, total Lagrangian;
- ``"plastic"``: a card with a ``Plastic`` block, J2 with any hardening law, small strain or total
  Lagrangian; with the one-point HEX8 rule and hourglass control only what a serial run takes:
  ``PowerLawSimp`` or ``PowerLawModel``, small strain and quasi-static;
- ``"gtn"``: the same card with a ``GTN`` block and ``damage.model: gtn``, total Lagrangian and
  quasi-static, without hourglass control;
- ``"elastic_fracture"``: quasi-static only, an isotropic ``Elastic`` card with one phase field,
  staggered with the mechanics (``damage.model: phase_field``, ``solver_approach: damage_solver``
  or ``history``), small strain or total Lagrangian. Every ``PF_model`` of the serial route with
  one phase field runs, the tension/compression splits included, and so does every
  ``phi_solver.type``. The one-point HEX8, two phase fields, the monolithic coupling, additive
  Schwarz and the pairwise sums of the damage solver are refused.

Without damage otherwise. ``Law`` and log-strain cards, multigrid and additive Schwarz, arc-length
path following and the residual round-off floor are refused there. The config schema refuses the direct solver.

Everything else has no distributed implementation yet and is refused by name. Among the
refusals: f32 (the device predictor and corrector are f64 only; f64 also keeps the
displacement-rate velocity conditions on their device path, never the host path),
``damage.model: auto`` (partial phase support and its trial-failure latch),
``physics.damage.initial_damage`` (every seed kind; seeding runs on the rank's piece), erosion
outside the coupled route, damage subcycling,
``Elastic.model: field`` (read in global element order), the variants of the routes no
distributed test covers (one-point HEX8 with hourglass control in explicit runs, F-bar, an
anisotropic ``Elastic`` card, the spall closure variants (``mean_stress_unilateral``, ``crack_normal``), a
Plastic or HyperElastic block on an ``Elastic`` card, thermal eigenstrains, prescribed damage,
``after_ramp: release``; on the spall route an equation of state, yield scatter, a PF drive
block and a card drive other than spall; on the coupled route decoupled damage fields, the
``full`` EOS energy, other shear or spall models and drive terms, yield scatter without a seed,
and ``HyperElastic``, ``GTN``, ``Behaviour``, ``Criterion`` and ``orientation`` blocks),
cohesive blocks, a velocity condition with ``after_ramp: contact``, ``contact.rollers``,
checkpoints with element erosion (they do not hold its state), element dumps, ``debug.check_nan_inf``
(its rank-local raise), pressure on a mesh other than HEX8 (the serial pressure load is HEX8
only), and a node set named by both a nodal load (``traction``, ``body_force``) and another
condition (a piece keeps only owned nodes in a nodal-load set).

:func:`assert_parallel_default_fp` is the runtime half: Taichi's ``default_fp`` must be f64,
since TiFEM allocates some fields (the time step) with the runtime default.

Some conditions are facts of the built model rather than of the config (the grouped
explicit route); the manager checks those itself. What the routes need from the distributed
layer (field footprints, node ownership, exchange order) is not checked here: the runtime
declares it and compares it on every rank before it builds the exchange schedules
(:func:`tifem.parallel.runtime.route_requirements`). None of the refusals here is a
capability of the distributed layer; each names a model, an option or a condition without a
distributed implementation or test.
"""

from __future__ import annotations

from typing import Any, Literal

DECOMPOSITION = "centroid_slab"
DECOMPOSITIONS = (DECOMPOSITION, "recursive_bisection")
"""The values of ``parallel.decomposition`` that split the mesh. What a run may contain does not
depend on which one it is."""

ELASTIC_ROUTE = "elastic"
POWERLAW_SPALL_ROUTE = "powerlaw_spall"
COUPLED_ROUTE = "johnsoncook_coupled"
HYPERELASTIC_ROUTE = "hyperelastic"
ELASTIC_FRACTURE_ROUTE = "elastic_fracture"
PLASTIC_ROUTE = "plastic"
GTN_ROUTE = "gtn"
IMPLICIT_ANALYSES = ("quasi_static", "implicit_dynamic")
"""The values of ``physics.mechanics.analysis_type`` that solve with Newton."""
COARSE_PRECONDITIONER = "block_jacobi_coarse"
"""Block Jacobi with the coarse correction of the pieces' rigid-body modes. Experimental."""
BLOCK_PRECONDITIONERS = ("block_jacobi", COARSE_PRECONDITIONER)
"""The preconditioners that factor the completed 3x3 nodal blocks."""
IMPLICIT_PRECONDITIONERS = ("none", "diagonal", *BLOCK_PRECONDITIONERS)
"""The preconditioners whose apply needs no neighbour's rows, or exchanges them itself."""
IMPLICIT_HYPERELASTIC_MODELS = ("neo_hookean", "stvenant_kirchhoff", "hgo")
"""The ``HyperElastic`` laws without history."""
ELEMENT_FAMILY = ("hex8", "hex20", "tet4", "tet10")
"""The element types a decomposed mesh may have, one per mesh."""

COUPLED_ELEMENT_FAMILY = ("hex8",)
"""The element types with a distributed test on the coupled spall and shear route."""

COUPLED_DRIVES = {
    "asb": {"elastic": True, "plastic": True, "plastic_work": "full", "eos_energy": None},
    "spall": {"elastic": True, "plastic": False, "plastic_work": "stored", "eos_energy": "full"},
}
"""The drive terms of each damage field on the coupled route, by ``PF_model.params`` block. An
unset ``spall.drive.plastic`` means false."""

Route = Literal[
    "elastic",
    "hyperelastic",
    "plastic",
    "gtn",
    "elastic_fracture",
    "powerlaw_spall",
    "johnsoncook_coupled",
]


def _is_implicit(config: Any) -> bool:
    return config.physics.mechanics.analysis_type in IMPLICIT_ANALYSES


def _damage_enabled(damage: Any) -> bool:
    return bool(
        damage is not None
        and getattr(damage, "enabled", False)
        and getattr(damage, "model", "none") != "none"
    )


def _is_plastic(card: Any) -> bool:
    """Whether ``card`` runs a rate-form plastic law (its type then names the hardening law)."""
    return getattr(card, "Plastic", None) is not None and card.type not in (
        "Elastic",
        "HyperElastic",
        "Law",
    )


def admitted_route(config: Any) -> Route | None:
    """The admitted route ``config`` selects, or ``None`` when it selects none.

    Only the material and damage selection is looked at here; :func:`centroid_slab_refusals`
    checks the rest.
    """
    materials = list(getattr(config, "materials", ()) or ())
    if len(materials) != 1:
        return None
    card_type = materials[0].type
    damage = config.physics.damage
    if _is_implicit(config) and _is_plastic(materials[0]):
        porous = getattr(materials[0], "GTN", None) is not None
        if not _damage_enabled(damage):
            return None if porous else PLASTIC_ROUTE
        return GTN_ROUTE if porous and damage.model == "gtn" else None
    if not _damage_enabled(damage):
        if card_type == "HyperElastic" and _is_implicit(config):
            return HYPERELASTIC_ROUTE
        return ELASTIC_ROUTE if card_type == "Elastic" else None
    if _is_implicit(config):
        fracture = (
            config.physics.mechanics.analysis_type == "quasi_static"
            and card_type == "Elastic"
            and damage.model == "phase_field"
            and damage.solver_approach in ("history", "damage_solver")
        )
        return ELASTIC_FRACTURE_ROUTE if fracture else None
    if (
        card_type == "PowerLawModel"
        and damage.model == "phase_field"
        and damage.solver_approach == "explicit"
        and damage.pf_type == "spall"
    ):
        return POWERLAW_SPALL_ROUTE
    if (
        card_type == "JohnsonCook"
        and damage.model == "phase_field"
        and damage.solver_approach == "explicit"
        and damage.pf_type == "coupled"
    ):
        return COUPLED_ROUTE
    return None


def centroid_slab_refusals(config: Any) -> tuple[str, ...]:
    """Return one message per reason ``config`` cannot run decomposed; empty when it can.

    ``config`` is a ``SimConfig`` or anything with the same attributes. A config whose
    ``parallel.decomposition`` is not one of :data:`DECOMPOSITIONS` gives no refusal. The
    messages name config paths and are in a fixed order, so every rank formats the same error.
    """
    parallel = getattr(config, "parallel", None)
    if getattr(parallel, "decomposition", "none") not in DECOMPOSITIONS:
        return ()
    reasons: list[str] = []
    ti_type = config.optimization.ti_type
    if ti_type != "f64":
        reasons.append(
            f"optimization.ti_type={ti_type!r}: f64 only (the device predictor and corrector "
            "are f64 only)"
        )
    mesh = config.mesh
    if mesh.element_type not in ELEMENT_FAMILY:
        reasons.append(
            f"mesh.element_type={mesh.element_type!r}: one element family per mesh, "
            "hex8, hex20, tet4 or tet10"
        )
    if mesh.dim != 3:
        reasons.append(f"mesh.dim={mesh.dim}: 3-D meshes only")
    integration = getattr(mesh, "integration", "full")
    implicit = _is_implicit(config)
    stabilised = getattr(mesh, "hourglass_control", "none") != "none"
    if mesh.element_type == "hex8" and integration != "full" and not (implicit and stabilised):
        reasons.append(
            f"mesh.integration={integration!r} (hourglass_control="
            f"{getattr(mesh, 'hourglass_control', 'none')!r}): the full 2x2x2 rule only; the "
            "one-point HEX8 has no distributed test"
        )
    if getattr(mesh, "volumetric", "standard") != "standard":
        reasons.append(
            f"mesh.volumetric={mesh.volumetric!r}: standard kinematics only; F-bar has no "
            "distributed test"
        )
    if getattr(mesh, "cohesive_block", None) is not None:
        reasons.append("mesh.cohesive_block: cohesive elements have no exchange design yet")
    elif isinstance(getattr(mesh, "precrack_block", None), str):
        reasons.append("mesh.precrack_block: cohesive elements have no exchange design yet")
    mechanics = config.physics.mechanics
    formulations = ("total_lagrangian", "small_strain") if implicit else ("total_lagrangian",)
    if mechanics.formulation not in formulations:
        reasons.append(
            f"physics.mechanics.formulation={mechanics.formulation!r}: "
            f"{' or '.join(formulations)} only"
        )
    solver = config.solver.mechanical.type
    preconditioner = config.solver.mechanical.preconditioner
    if not implicit and preconditioner == COARSE_PRECONDITIONER:
        reasons.append(
            f"solver.mechanical.preconditioner={preconditioner!r}: an explicit run solves no "
            "linear system"
        )
    integrator = config.solver.time.integrator.type
    if implicit:
        reasons.extend(_implicit_refusals(config))
    elif solver != "explicit_central_diff" or integrator != "central_difference":
        reasons.append(
            f"solver.mechanical.type={solver!r}, solver.time.integrator.type={integrator!r}: "
            "the distributed step is the central difference one, 'explicit_central_diff' with "
            "'central_difference'"
        )
    thermal = config.physics.thermal
    if thermal is not None and thermal.enabled:
        reasons.append("physics.thermal.enabled: the thermal PDE has no distributed route yet")
    if getattr(mechanics, "eigenstrains", None):
        reasons.append(
            f"physics.mechanics.eigenstrains={list(mechanics.eigenstrains)}: the thermal "
            "eigenstrain driven by the Gauss-point temperature has no distributed test"
        )

    materials = list(config.materials)
    # The law and the integrator follow the cards that own elements of the piece. With several
    # cards they could differ between the ranks; the owners would have to be found on all ranks.
    if len(materials) != 1:
        reasons.append(f"materials: one material card only, got {len(materials)}")
    route = admitted_route(config)
    if len(materials) == 1 and route is None:
        reasons.append(_route_refusal(config))
    if route == COUPLED_ROUTE:
        reasons.extend(_coupled_refusals(config))
    if route == ELASTIC_FRACTURE_ROUTE:
        reasons.extend(_fracture_refusals(config))
    for card in materials:
        if (card.yield_scatter_std or card.yield_scatter_halfwidth) and route != COUPLED_ROUTE:
            reasons.append(
                f"material id={card.id}: yield_scatter_std/yield_scatter_halfwidth (per-element "
                "yield scatter has a distributed test on the coupled JohnsonCook route only)"
            )
        elastic_model = getattr(card.Elastic, "model", None)
        if elastic_model == "field":
            reasons.append(
                f"material id={card.id}: Elastic.model='field' (per-element stiffness read in "
                "global element order)"
            )
        elif elastic_model == "anisotropic":
            reasons.append(
                f"material id={card.id}: Elastic.model='anisotropic' has no distributed test"
            )
        if getattr(card, "EOS", None) is not None and route != COUPLED_ROUTE:
            reasons.append(
                f"material id={card.id}: an EOS block (the equation of state has a "
                "distributed test on the coupled JohnsonCook route only)"
            )
        if card.type == "Elastic" and (
            getattr(card, "Plastic", None) is not None
            or getattr(card, "HyperElastic", None) is not None
        ):
            reasons.append(
                f"material id={card.id}: a Plastic or HyperElastic block on a type 'Elastic' "
                "card selects another stress update, which has no distributed test"
            )
        pf_model = getattr(card, "PF_model", None)
        closure = getattr(pf_model, "deviatoric_spall_closure", "none")
        if closure != "none":
            reasons.append(
                f"material id={card.id}: PF_model.deviatoric_spall_closure={closure!r} (the "
                "closure variants of the spall split have no distributed test)"
            )
        if getattr(getattr(pf_model, "params", None), "drive", None) is not None:
            reasons.append(
                f"material id={card.id}: PF_model.params.drive (the drive-term variants have no "
                "distributed test)"
            )
        if pf_model is not None and route == POWERLAW_SPALL_ROUTE and pf_model.pf_type != "spall":
            reasons.append(
                f"material id={card.id}: PF_model.pf_type={pf_model.pf_type!r} on the spall "
                "route: the card's drive must be 'spall' too"
            )
        if card.Cohesive is not None:
            reasons.append(f"material id={card.id}: Cohesive block (cohesive elements)")
    damage = config.physics.damage
    if getattr(damage, "initial_damage", None):
        reasons.append(
            "physics.damage.initial_damage: seeding runs on each rank's piece, so a pattern "
            "seed is checked and resolved against the local mesh only and a Poisson Gaussian "
            "without a seed draws different centres on every rank"
        )
    erosion = getattr(damage, "erosion", None)
    if getattr(erosion, "enabled", False) and route != COUPLED_ROUTE:
        reasons.append(
            "physics.damage.erosion.enabled: element erosion has a distributed test on the "
            "coupled JohnsonCook route only"
        )
    subcycling = getattr(config.solver.time, "damage_subcycling", None)
    if getattr(subcycling, "enabled", False):
        reasons.append("solver.time.damage_subcycling.enabled: subcycling is not admitted")
    dump = getattr(config.output, "element_dump", None)
    if getattr(dump, "enabled", False):
        reasons.append("output.element_dump.enabled: element dumps are not sharded yet")
    if getattr(config.debug, "check_nan_inf", False):
        reasons.append(
            "debug.check_nan_inf: the per-step scan raises on one rank; use parallel.debug"
        )

    for name in ("phase_field", "phase_field_shear"):
        held = sorted(
            {dbc.region for dbc in config.boundary_conditions.dirichlet if dbc.field == name}
        )
        if held:
            reasons.append(
                f"boundary_conditions.dirichlet field {name} on {held}: prescribed damage "
                "has no distributed test"
            )
    release = sorted(
        {dbc.region for dbc in config.boundary_conditions.dirichlet if dbc.after_ramp == "release"}
    )
    if release:
        reasons.append(
            f"boundary_conditions.dirichlet after_ramp='release' on {release}: the release of "
            "a condition has no distributed test"
        )
    contact = sorted(
        {dbc.region for dbc in config.boundary_conditions.dirichlet if dbc.after_ramp == "contact"}
    )
    if contact:
        reasons.append(
            f"boundary_conditions.dirichlet after_ramp='contact' on {contact}: contact has no "
            "exchange design yet"
        )
    pressure = sorted(
        {load.region for load in config.boundary_conditions.loads if load.type == "pressure"}
    )
    if pressure and mesh.element_type != "hex8":
        reasons.append(
            f"boundary_conditions.loads type 'pressure' on {pressure}: pressure loads need a "
            f"HEX8 mesh, not mesh.element_type={mesh.element_type!r}"
        )
    if getattr(getattr(config, "contact", None), "rollers", None):
        reasons.append("contact.rollers: roller contact has no exchange design yet")
    shared = _nodal_load_regions_shared(config)
    if shared:
        reasons.append(
            f"boundary_conditions: node set(s) {shared} carry a traction or body_force load and "
            "another condition; on a piece a nodal load keeps only the nodes the rank owns, so "
            "give the load its own node set"
        )
    restart = config.restart
    if (restart.checkpoint_frequency > 0 or restart.restart_from is not None) and getattr(
        erosion, "enabled", False
    ):
        reasons.append(
            "restart.checkpoint_frequency/restart.restart_from with "
            "physics.damage.erosion.enabled: a checkpoint does not hold the eroded elements, the "
            "reduced mass and the energy ledger, so no run could restart from it"
        )
    return tuple(reasons)


def _implicit_refusals(config: Any) -> list[str]:
    """What an implicit run on several ranks does not take, one message per option."""
    reasons: list[str] = []
    mechanical = config.solver.mechanical
    if mechanical.type not in ("newton_krylov", "newton_raphson"):
        reasons.append(
            f"solver.mechanical.type={mechanical.type!r}: an implicit run solves with "
            "'newton_krylov' or 'newton_raphson'"
        )
    if mechanical.preconditioner not in IMPLICIT_PRECONDITIONERS:
        reasons.append(
            f"solver.mechanical.preconditioner={mechanical.preconditioner!r}: "
            f"{', '.join(IMPLICIT_PRECONDITIONERS)} only; the others couple nodes across the cut"
        )
    elif mechanical.preconditioner == COARSE_PRECONDITIONER and _unsymmetric_tangent(config):
        reasons.append(
            f"solver.mechanical.preconditioner={mechanical.preconditioner!r} with physics."
            f"mechanics.tl_tangent={config.physics.mechanics.tl_tangent!r}: the coarse correction "
            "needs a symmetric tangent"
        )
    elif mechanical.linear_solver == "minres" and mechanical.preconditioner != "none":
        reasons.append(
            f"solver.mechanical.preconditioner={mechanical.preconditioner!r} with "
            "linear_solver='minres': MINRES runs without a preconditioner on several ranks"
        )
    if mechanical.residual_floor_factor is not None:
        reasons.append(
            "solver.mechanical.residual_floor_factor: the round-off scale of the residual is not "
            "summed over the ranks"
        )
    for name, tested in (
        ("ls_nonmonotone_M", 1),
        ("armijo_c1_adapt", False),
        ("reduction_mode", "kahan"),
    ):
        value = getattr(mechanical, name)
        if value != tested:
            reasons.append(
                f"solver.mechanical.{name}={value!r}: only {tested!r} runs on several ranks"
            )
    if getattr(config.solver, "path", "none") != "none":
        reasons.append(
            f"solver.path={config.solver.path!r}: the arc-length solver sums on one rank only"
        )
    if getattr(config, "composite_boxel", None) is not None:
        reasons.append("composite_boxel: composite elements have no distributed test")
    if config.parallel.refresh_every:
        reasons.append(
            "parallel.refresh_every: a debug option of explicit runs; an implicit residual "
            "refreshes the ghosts it reads"
        )
    for card in config.materials:
        law = getattr(card, "HyperElastic", None)
        if card.type == "HyperElastic" and law.model not in IMPLICIT_HYPERELASTIC_MODELS:
            reasons.append(
                f"material id={card.id}: HyperElastic.model={law.model!r}: only "
                f"{', '.join(IMPLICIT_HYPERELASTIC_MODELS)}, the laws without history"
            )
        if getattr(card, "orientation", None) is not None:
            reasons.append(f"material id={card.id}: orientation has no distributed test")
        if _is_plastic(card):
            reasons.extend(_plastic_refusals(config, card))
    return reasons


def _unsymmetric_tangent(config: Any) -> bool:
    """Whether the assembled tangent of an admitted implicit route is unsymmetric.

    ``tl_tangent='exact'`` adds an unsymmetric term to the tangent of a plastic card alone; the
    elastic, hyperelastic and GTN routes keep their symmetric tangent.
    """
    mechanics = config.physics.mechanics
    return mechanics.tl_tangent == "consistent" or (
        mechanics.tl_tangent_effective() and admitted_route(config) == PLASTIC_ROUTE
    )


def _plastic_refusals(config: Any, card: Any) -> list[str]:
    """What an implicit plastic or GTN card on several ranks does not take."""
    where = f"material id={card.id}"
    reasons = [
        f"{where}: {name} block: only J2 plasticity and classical GTN have a distributed test"
        for name in ("Behaviour", "Criterion", "HyperElastic")
        if getattr(card, name, None) is not None
    ]
    gtn = getattr(card, "GTN", None)
    if gtn is None:
        return reasons
    mechanics = config.physics.mechanics
    if mechanics.analysis_type != "quasi_static":
        reasons.append(
            f"physics.mechanics.analysis_type={mechanics.analysis_type!r} with a GTN card: a "
            "serial run needs the thermal PDE for it, which has no distributed route yet"
        )
    formulation = mechanics.formulation
    if formulation != "total_lagrangian":
        reasons.append(
            f"physics.mechanics.formulation={formulation!r} with a GTN card: a serial run solves "
            "it as total Lagrangian; set 'total_lagrangian'"
        )
    return reasons


def _fracture_refusals(config: Any) -> list[str]:
    """What a staggered quasi-static fracture run on several ranks does not take."""
    reasons: list[str] = []
    mesh = config.mesh
    if mesh.element_type == "hex8" and mesh.integration != "full":
        reasons.append(
            f"mesh.integration={mesh.integration!r} with physics.damage: fracture has a "
            "distributed test with the full 2x2x2 rule only"
        )
    if getattr(config.physics, "coupling_mode", None) == "monolithic":
        reasons.append(
            "physics.coupling_mode='monolithic': only the staggered coupling runs on several ranks"
        )
    card = config.materials[0]
    pf_model = getattr(card, "PF_model", None)
    if pf_model is None:
        reasons.append(f"material id={card.id}: physics.damage needs a PF_model block")
    if "coupled" in (config.physics.damage.pf_type, getattr(pf_model, "pf_type", None)):
        reasons.append(
            "pf_type='coupled': an implicit decomposed run has one phase field ('asb', 'spall', "
            "'spectral' or 'modal_amor')"
        )
    phi_solver = getattr(getattr(config.solver, "damage", None), "phi_solver", None)
    if getattr(phi_solver, "preconditioner", "none") == "additive_schwarz":
        reasons.append(
            "solver.damage.phi_solver.preconditioner='additive_schwarz': its patches couple nodes "
            "across the cut"
        )
    if getattr(phi_solver, "reduction_mode", "kahan") != "kahan":
        reasons.append(
            f"solver.damage.phi_solver.reduction_mode={phi_solver.reduction_mode!r}: only 'kahan' "
            "runs on several ranks"
        )
    return reasons


def _coupled_refusals(config: Any) -> list[str]:
    """What differs from the one tested form of the coupled route, one message per option."""
    reasons: list[str] = []
    element_type = config.mesh.element_type
    if element_type in ELEMENT_FAMILY and element_type not in COUPLED_ELEMENT_FAMILY:
        reasons.append(
            f"mesh.element_type={element_type!r} with coupled spall and shear damage: only "
            f"{', '.join(COUPLED_ELEMENT_FAMILY)} has a distributed test"
        )
    coupling = config.physics.damage.pf_coupling
    if coupling != "coupled":
        reasons.append(
            f"physics.damage.pf_coupling={coupling!r}: the coupled route runs 'coupled' only; "
            "decoupled damage fields have no distributed test"
        )
    card = config.materials[0]
    where = f"material id={card.id}"
    eos = getattr(card, "EOS", None)
    if eos is None or eos.eos_type != "Gruneisen":
        reasons.append(f"{where}: the coupled route needs an EOS block of eos_type 'Gruneisen'")
    elif eos.energy != "plastic_work":
        reasons.append(
            f"{where}: EOS.energy={eos.energy!r}: only 'plastic_work' has a distributed test"
        )
    if (card.yield_scatter_std or card.yield_scatter_halfwidth) and card.yield_scatter_seed is None:
        reasons.append(
            f"{where}: yield scatter without yield_scatter_seed: every rank would draw a "
            "different field"
        )
    for name in ("HyperElastic", "GTN", "Behaviour", "Criterion", "orientation"):
        if getattr(card, name, None) is not None:
            reasons.append(f"{where}: {name} block: no distributed test on the coupled route")
    pf_model = getattr(card, "PF_model", None)
    params = getattr(pf_model, "params", None)
    if getattr(pf_model, "pf_type", None) != "coupled" or not (
        hasattr(params, "asb") and hasattr(params, "spall")
    ):
        reasons.append(
            f"{where}: the coupled route needs PF_model.pf_type 'coupled' with params.asb and "
            "params.spall"
        )
        return reasons
    for name, model in (("asb", "canonical"), ("spall", "zhang_spall_pfczm")):
        block = getattr(params, name)
        if block.model != model:
            reasons.append(
                f"{where}: PF_model.params.{name}.model={block.model!r}: only {model!r} has a "
                "distributed test"
            )
        drive = _drive_terms(block)
        if drive != COUPLED_DRIVES[name]:
            reasons.append(
                f"{where}: PF_model.params.{name}.drive={drive}: only {COUPLED_DRIVES[name]} "
                "has a distributed test"
            )
    if params.spall.volumetric_tangent != "eos":
        reasons.append(
            f"{where}: PF_model.params.spall.volumetric_tangent="
            f"{params.spall.volumetric_tangent!r}: only 'eos' has a distributed test"
        )
    return reasons


def _drive_terms(block: Any) -> dict[str, Any] | None:
    """The drive terms of one damage block as given, an unset spall plastic term as false."""
    drive = block.drive
    if drive is None:
        return None
    terms = {
        name: getattr(drive, name) for name in ("elastic", "plastic", "plastic_work", "eos_energy")
    }
    if terms["eos_energy"] is not None and terms["plastic"] is None:
        terms["plastic"] = False
    return terms


def _nodal_load_regions_shared(config: Any) -> list[str]:
    """Node sets of a nodal load that another condition also names, sorted."""
    bc = config.boundary_conditions
    nodal = {load.region for load in bc.loads if load.type in ("traction", "body_force")}
    others = {load.region for load in bc.loads if load.type not in ("traction", "body_force")}
    others |= {dbc.region for dbc in bc.dirichlet}
    others |= {entry.region for entry in bc.initial_velocity}
    return sorted(nodal & others)


def _route_refusal(config: Any) -> str:
    card_type = config.materials[0].type
    damage = config.physics.damage
    if _is_implicit(config):
        if _damage_enabled(damage):
            return (
                f"material type={card_type!r} with physics.damage.model={damage.model!r}, "
                f"solver_approach={damage.solver_approach!r} and analysis_type="
                f"{config.physics.mechanics.analysis_type!r}: an implicit decomposed run takes "
                "damage only as type 'Elastic' with model 'phase_field', solver_approach "
                "'history' or 'damage_solver' and analysis_type 'quasi_static', or as model "
                "'gtn' with a plastic card that has a GTN block"
            )
        return (
            f"material type={card_type!r}: an implicit decomposed run takes type 'Elastic' or "
            "'HyperElastic', a card with a Plastic block, or that with a GTN block and "
            "physics.damage.model 'gtn'; the other laws with history have no distributed "
            "implicit route"
        )
    if not _damage_enabled(damage):
        return (
            f"material type={card_type!r} without damage: a decomposed run takes type 'Elastic' "
            "without damage, type 'PowerLawModel' with forward-Euler spall damage, or type "
            "'JohnsonCook' with an EOS and forward-Euler coupled spall and shear damage"
        )
    if damage.model == "auto":
        return (
            "physics.damage.model='auto': partial phase-field support is not admitted; use "
            "model 'phase_field'"
        )
    return (
        f"material type={card_type!r} with damage model={damage.model!r}, "
        f"solver_approach={damage.solver_approach!r}, pf_type={damage.pf_type!r}: "
        "a decomposed run takes damage only as type 'PowerLawModel' with model 'phase_field', "
        "solver_approach 'explicit' and pf_type 'spall', or as type 'JohnsonCook' with the same "
        "model and solver_approach and pf_type 'coupled'"
    )


def assert_parallel_default_fp(config: Any) -> None:
    """Refuse a decomposed run whose Taichi ``default_fp`` is not f64.

    TiFEM allocates some fields with the runtime default float (the time step field), and
    untyped float literals in kernels take it too, so an f64 route under ``default_fp=f32``
    would mix precisions. No-op without a decomposition, and while Taichi is not initialised
    (there is nothing to compare yet). Every rank is initialised by the same launcher, so
    every rank reaches the same answer; the caller still routes it through the setup status.

    Raises:
        ValueError: the decomposition is set and ``default_fp`` is not f64.
    """
    decomposition = getattr(getattr(config, "parallel", None), "decomposition", "none")
    if decomposition not in DECOMPOSITIONS:
        return
    import taichi as ti

    try:
        default_fp = ti.lang.impl.current_cfg().default_fp
    except AttributeError:
        return
    if default_fp != ti.f64:
        raise ValueError(
            f"parallel.decomposition={decomposition!r} needs Taichi's default_fp=f64, but Taichi "
            f"was initialised with default_fp={default_fp}. Initialise every rank with "
            "ti.init(default_fp=ti.f64) (tidist.testing.run_ranks: "
            "ti_init_kwargs={'default_fp': ti.f64})."
        )


def refusal_message(reasons: tuple[str, ...], decomposition: str) -> str:
    """The error message for a configuration refused under ``decomposition``."""
    head = f"parallel.decomposition={decomposition!r} cannot run this configuration: "
    return head + "; ".join(reasons)


__all__ = [
    "BLOCK_PRECONDITIONERS",
    "COARSE_PRECONDITIONER",
    "COUPLED_DRIVES",
    "COUPLED_ELEMENT_FAMILY",
    "COUPLED_ROUTE",
    "DECOMPOSITION",
    "DECOMPOSITIONS",
    "ELASTIC_FRACTURE_ROUTE",
    "ELASTIC_ROUTE",
    "ELEMENT_FAMILY",
    "GTN_ROUTE",
    "HYPERELASTIC_ROUTE",
    "IMPLICIT_ANALYSES",
    "IMPLICIT_HYPERELASTIC_MODELS",
    "IMPLICIT_PRECONDITIONERS",
    "PLASTIC_ROUTE",
    "POWERLAW_SPALL_ROUTE",
    "Route",
    "admitted_route",
    "assert_parallel_default_fp",
    "centroid_slab_refusals",
    "refusal_message",
]
