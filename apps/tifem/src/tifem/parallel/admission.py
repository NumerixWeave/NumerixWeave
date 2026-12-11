"""Which configurations the centroid-slab decomposition accepts.

Taichi-free at import and a pure function of the config, so every rank reaches the same
answer without communicating: the config schema calls :func:`centroid_slab_refusals` while
validating, and the manager may call it again at setup before it allocates anything.

Admitted routes (:func:`admitted_route`), each f64, HEX8, 3-D, one material card,
total-Lagrangian explicit dynamics without the thermal PDE:

- ``"elastic"``: an ``Elastic`` card without damage (``ExplicitDynamicStrategy``);
- ``"powerlaw_spall"``: a ``PowerLawModel`` card with forward-Euler spall phase-field damage
  (``damage.model: phase_field``, ``solver_approach: explicit``, ``pf_type: spall``;
  ``ExplicitForwardEulerPFFStrategy``) without erosion or damage subcycling.

Everything else has no distributed implementation yet and is refused by name. Among the
refusals: f32 (the device predictor and corrector are f64 only; f64 also keeps the
displacement-rate velocity conditions on their device path, never the host path),
``damage.model: auto`` (partial phase support and its trial-failure latch),
``physics.damage.initial_damage`` (every seed kind; seeding runs on the rank's piece), erosion,
damage subcycling, per-element yield scatter and ``Elastic.model: field`` (both read in global
element order), cohesive blocks, a velocity condition with ``after_ramp: contact``,
checkpoint/restart (no distributed checkpoint layout), element dumps, ``debug.check_nan_inf``
(its rank-local raise), and a node set named by both a nodal load (``traction``,
``body_force``) and another condition (a piece keeps only owned nodes in a nodal-load set).

:func:`assert_parallel_default_fp` is the runtime half: Taichi's ``default_fp`` must be f64,
since TiFEM allocates some fields (the time step) with the runtime default.

Some conditions are facts of the built model rather than of the config (the grouped
explicit route); the manager checks those itself.
"""

from __future__ import annotations

from typing import Any, Literal

DECOMPOSITION = "centroid_slab"
ELASTIC_ROUTE = "elastic"
POWERLAW_SPALL_ROUTE = "powerlaw_spall"

Route = Literal["elastic", "powerlaw_spall"]


def _damage_enabled(damage: Any) -> bool:
    return bool(
        damage is not None
        and getattr(damage, "enabled", False)
        and getattr(damage, "model", "none") != "none"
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
    if not _damage_enabled(damage):
        return ELASTIC_ROUTE if card_type == "Elastic" else None
    if (
        card_type == "PowerLawModel"
        and damage.model == "phase_field"
        and damage.solver_approach == "explicit"
        and damage.pf_type == "spall"
    ):
        return POWERLAW_SPALL_ROUTE
    return None


def centroid_slab_refusals(config: Any) -> tuple[str, ...]:
    """Return one message per reason ``config`` cannot run as ``centroid_slab``; empty when it can.

    ``config`` is a ``SimConfig`` or anything with the same attributes. A config whose
    ``parallel.decomposition`` is not ``centroid_slab`` gives no refusal. The messages name
    config paths and are in a fixed order, so every rank formats the same error.
    """
    parallel = getattr(config, "parallel", None)
    if getattr(parallel, "decomposition", "none") != DECOMPOSITION:
        return ()
    reasons: list[str] = []
    ti_type = config.optimization.ti_type
    if ti_type != "f64":
        reasons.append(
            f"optimization.ti_type={ti_type!r}: f64 only (the device predictor and corrector "
            "are f64 only)"
        )
    mesh = config.mesh
    if mesh.element_type != "hex8":
        reasons.append(f"mesh.element_type={mesh.element_type!r}: hex8 only")
    if mesh.dim != 3:
        reasons.append(f"mesh.dim={mesh.dim}: 3-D meshes only")
    if getattr(mesh, "cohesive_block", None) is not None:
        reasons.append("mesh.cohesive_block: cohesive elements have no exchange design yet")
    mechanics = config.physics.mechanics
    if mechanics.analysis_type != "explicit_dynamic":
        reasons.append(
            f"physics.mechanics.analysis_type={mechanics.analysis_type!r}: explicit_dynamic only"
        )
    if mechanics.formulation != "total_lagrangian":
        reasons.append(
            f"physics.mechanics.formulation={mechanics.formulation!r}: total_lagrangian only"
        )
    thermal = config.physics.thermal
    if thermal is not None and thermal.enabled:
        reasons.append("physics.thermal.enabled: the thermal PDE has no distributed route yet")

    materials = list(config.materials)
    if len(materials) != 1:
        reasons.append(f"materials: one material card only, got {len(materials)}")
    route = admitted_route(config)
    if len(materials) == 1 and route is None:
        reasons.append(_route_refusal(config))
    for card in materials:
        if card.yield_scatter_std or card.yield_scatter_halfwidth:
            reasons.append(
                f"material id={card.id}: yield_scatter_std/yield_scatter_halfwidth (the scatter "
                "is drawn in element order, which a piece does not share)"
            )
        if getattr(card.Elastic, "model", None) == "field":
            reasons.append(
                f"material id={card.id}: Elastic.model='field' (per-element stiffness read in "
                "global element order)"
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
    if getattr(getattr(damage, "erosion", None), "enabled", False):
        reasons.append(
            "physics.damage.erosion.enabled: erosion changes mass and freezes DOFs per rank"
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

    contact = sorted(
        {dbc.region for dbc in config.boundary_conditions.dirichlet if dbc.after_ramp == "contact"}
    )
    if contact:
        reasons.append(
            f"boundary_conditions.dirichlet after_ramp='contact' on {contact}: contact has no "
            "exchange design yet"
        )
    shared = _nodal_load_regions_shared(config)
    if shared:
        reasons.append(
            f"boundary_conditions: node set(s) {shared} carry a traction or body_force load and "
            "another condition; on a piece a nodal load keeps only the nodes the rank owns, so "
            "give the load its own node set"
        )
    restart = config.restart
    if restart.checkpoint_frequency > 0 or restart.restart_from is not None:
        reasons.append(
            "restart.checkpoint_frequency/restart.restart_from: there is no distributed "
            "checkpoint layout yet"
        )
    return tuple(reasons)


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
    if not _damage_enabled(damage):
        return (
            f"material type={card_type!r} without damage: centroid_slab runs type 'Elastic' "
            "without damage, or type 'PowerLawModel' with forward-Euler spall damage"
        )
    if damage.model == "auto":
        return (
            "physics.damage.model='auto': partial phase-field support is not admitted; use "
            "model 'phase_field'"
        )
    return (
        f"material type={card_type!r} with damage model={damage.model!r}, "
        f"solver_approach={damage.solver_approach!r}, pf_type={damage.pf_type!r}: "
        "centroid_slab runs damage only as type 'PowerLawModel' with model 'phase_field', "
        "solver_approach 'explicit' and pf_type 'spall'"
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
    parallel = getattr(config, "parallel", None)
    if getattr(parallel, "decomposition", "none") != DECOMPOSITION:
        return
    import taichi as ti

    try:
        default_fp = ti.lang.impl.current_cfg().default_fp
    except AttributeError:
        return
    if default_fp != ti.f64:
        raise ValueError(
            f"parallel.decomposition='centroid_slab' needs Taichi's default_fp=f64, but Taichi "
            f"was initialised with default_fp={default_fp}. Initialise every rank with "
            "ti.init(default_fp=ti.f64) (tidist.testing.run_ranks: "
            "ti_init_kwargs={'default_fp': ti.f64})."
        )


def refusal_message(reasons: tuple[str, ...]) -> str:
    """The error message for a refused centroid_slab configuration."""
    return "parallel.decomposition='centroid_slab' cannot run this configuration: " + "; ".join(
        reasons
    )


__all__ = [
    "DECOMPOSITION",
    "ELASTIC_ROUTE",
    "POWERLAW_SPALL_ROUTE",
    "Route",
    "admitted_route",
    "assert_parallel_default_fp",
    "centroid_slab_refusals",
    "refusal_message",
]
