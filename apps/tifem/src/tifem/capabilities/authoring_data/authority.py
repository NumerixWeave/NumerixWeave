"""Source-backed TiFEM authoring data (combo audit, constraint manifest, workflow catalog).

Entry points: :func:`build_tifem_combo_audit`, :func:`build_tifem_constraint_manifest`,
:func:`build_tifem_workflow_catalog`. Heavy simulation imports are deferred so
provider discovery stays import-light.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from tifem.capabilities.authoring_data.combo_classifier import (
    ClassifiedCombo,
    ComboEvidenceInput,
    EvidenceRef,
    classify_combos,
)
from tifem.capabilities.authoring_data.combo_generator import (
    AxisValue,
    ComboSpec,
    GenAxis,
    Subgrid,
    build_combo,
    generate_combos,
)
from tifem.capabilities.authoring_data.constraint_manifest import (
    SCOPE_CONFIG,
    SCOPE_MATERIAL,
    AllowedOption,
    ConstraintManifest,
    CurrencyCheck,
    DisabledOption,
    ExposureRule,
    Rule,
    ValidatorCurrencyAudit,
)
from tifem.capabilities.authoring_data.demo_harvest import (
    DemoTraits,
    HarvestedDemo,
    HarvestResult,
    harvest_demos,
)
from tifem.capabilities.authoring_data.evidence import EvidenceLevel
from tifem.capabilities.authoring_data.factory_probe import FactoryProbe, probe_factory
from tifem.capabilities.authoring_data.regression_harvest import (
    RegressionHarvest,
    harvest_regressions,
)
from tifem.capabilities.authoring_data.schema_probe import SchemaProbe, probe_schema
from tifem.capabilities.authoring_data.source_inventory import (
    SourceInventory,
    _demo_token_prefix,
    build_source_inventory,
    logical_path,
)
from tifem.capabilities.authoring_data.strategy_probe import (
    StrategyCombo,
    StrategyProbe,
    probe_strategies,
)
from tifem.capabilities.authoring_data.workflow_synthesizer import (
    CANDIDATE,
    EXPOSURE_ADVANCED,
    EXPOSURE_COMMON,
    EXPOSURE_EXPERT,
    EXPOSURE_HIDDEN,
    EXPOSURE_PRIMARY,
    EXPOSURE_REQUIRED,
    FALLBACK,
    GATE_DEMO,
    GATE_NONE,
    GATE_SMOKE,
    PRIMARY,
    KnobExposure,
    SeedConfig,
    WorkflowCard,
    WorkflowCatalog,
    synthesize_card,
)

STATUS_LIVE = "live"


#: Config paths the combo records pin.
_AT_PATH = "physics.mechanics.analysis_type"
_DM_PATH = "physics.damage.model"
_PFTYPE_PATH = "physics.damage.pf_type"
_APPROACH_PATH = "physics.damage.solver_approach"

#: Source files cited as strategy/schema/factory evidence (repo-relative).
_STRATEGIES_SRC = "apps/tifem/src/tifem/Sim_managers/strategies/__init__.py"
_SCHEMA_SRC = "apps/tifem/src/tifem/Sim_managers/config/schema.py"
_FACTORY_SRC = "apps/tifem/src/tifem/Sim_managers/factories/solver_factory.py"

#: PFF submode axes; pf_type tokens carry ``pff_`` so ids read ``pff_coupled__explicit``.
_PF_TYPES: tuple[str, ...] = ("spall", "asb", "coupled", "spectral", "modal_amor")
#: pf_type values the schema marks experimental (tension/compression splits).
_SPLIT_PF_TYPES: frozenset[str] = frozenset({"spectral", "modal_amor"})
_SOLVER_APPROACHES: tuple[str, ...] = ("history", "damage_solver", "explicit")

#: Demo token in a regression *filename* (``test_demo12`` -> ``12``, ``test_demo_rmt`` -> ``rmt``);
#: filename-anchored so an in-body mention of another demo is not credited.
_DEMO_NUM_RE = re.compile(r"demo[_-]?(\d+[a-z]?|rmt)", re.IGNORECASE)


def _dispatch_dm_matches(dmg_enabled: bool, dmg_model: str | None, dm: str | None) -> bool:
    """True iff a demo's damage traits match a strategy-map key's ``damage_model`` (``None`` = no damage)."""
    if dm is None:
        return not dmg_enabled
    return dmg_enabled and dmg_model == dm


def _regressions_by_demo(
    reg: RegressionHarvest, demo_dirs: Sequence[str], root: Path
) -> dict[str, list[str]]:
    """Map each demo dir to the regression files whose *filename* names that demo."""
    first_segment = {_demo_token_prefix(d): d for d in demo_dirs}
    out: dict[str, list[str]] = {}
    for rec in reg.records:
        nums = {n.lower() for n in _DEMO_NUM_RE.findall(rec.name)}
        for num in nums:
            demo = first_segment.get(num)
            if demo is not None:
                out.setdefault(demo, []).append(logical_path(root, rec.path))
    return out


def _primary_configs(harvest: HarvestResult) -> dict[str, HarvestedDemo]:
    """Map each demo dir to its primary ``config.yaml`` (the one ``run.py`` loads), ignoring variants."""
    out: dict[str, HarvestedDemo] = {}
    for h in harvest.harvested:
        if h.config_path.name == "config.yaml" and h.config_path.parent.name == h.demo:
            out.setdefault(h.demo, h)
    return out


def _regression_refs_for(
    predicate: Callable[[DemoTraits], bool],
    primary_by_demo: dict[str, HarvestedDemo],
    reg_by_demo: dict[str, list[str]],
) -> list[EvidenceRef]:
    """``regression_backed`` refs, credited only when the demo's primary config matches ``predicate``."""
    refs: list[EvidenceRef] = []
    for demo in sorted(reg_by_demo):
        primary = primary_by_demo.get(demo)
        if primary is not None and predicate(primary.traits):
            for rel in reg_by_demo[demo]:
                refs.append(EvidenceRef(EvidenceLevel.regression_backed, rel))
    return refs


def _dispatch_evidence(
    combo: StrategyCombo,
    harvest: HarvestResult,
    primary_by_demo: dict[str, HarvestedDemo],
    reg_by_demo: dict[str, list[str]],
    root: Path,
) -> list[EvidenceRef]:
    """Evidence for one no-thermal strategy-map dispatch combo (floor: ``strategy_supported``)."""

    def predicate(t: DemoTraits) -> bool:
        return (
            not t.thermal_enabled  # the strategy map is a no-thermal matrix
            and t.analysis_type == combo.analysis_type
            and _dispatch_dm_matches(t.damage_enabled, t.damage_model, combo.damage_model)
        )

    refs: list[EvidenceRef] = [
        EvidenceRef(
            EvidenceLevel.strategy_supported,
            _STRATEGIES_SRC,
            detail=f"{combo.strategy} via _STRATEGY_MAP",
        )
    ]
    for h in harvest.harvested:
        if predicate(h.traits):
            refs.append(EvidenceRef(EvidenceLevel.demo_backed, logical_path(root, h.config_path)))
    refs.extend(_regression_refs_for(predicate, primary_by_demo, reg_by_demo))
    return refs


def _submode_evidence(
    pf_type: str,
    solver_approach: str,
    harvest: HarvestResult,
    primary_by_demo: dict[str, HarvestedDemo],
    reg_by_demo: dict[str, list[str]],
    root: Path,
) -> list[EvidenceRef]:
    """Evidence for one PFF submode cell (pf_type x solver_approach); floors ``schema_valid`` and ``strategy_supported``."""

    def predicate(t: DemoTraits) -> bool:
        return (
            not t.thermal_enabled
            and t.damage_model == "phase_field"
            and t.pf_type == pf_type
            and t.solver_approach == solver_approach
        )

    approach_note = (
        " (explicit -> ExplicitForwardEulerPFFStrategy)" if solver_approach == "explicit" else ""
    )
    refs: list[EvidenceRef] = [
        EvidenceRef(
            EvidenceLevel.schema_valid,
            _SCHEMA_SRC,
            detail=f"pf_type={pf_type!r}, solver_approach={solver_approach!r} are schema Literals",
        ),
        EvidenceRef(
            EvidenceLevel.strategy_supported,
            _STRATEGIES_SRC,
            detail=f"phase_field dispatched regardless of pf_type{approach_note}",
        ),
    ]
    for h in harvest.harvested:
        if predicate(h.traits):
            refs.append(EvidenceRef(EvidenceLevel.demo_backed, logical_path(root, h.config_path)))
    refs.extend(_regression_refs_for(predicate, primary_by_demo, reg_by_demo))
    return refs


def _submode_notes(pf_type: str, solver_approach: str, has_demo: bool) -> tuple[str, ...]:
    notes: list[str] = []
    if pf_type in _SPLIT_PF_TYPES:
        notes.append(
            "Experimental (allow_experimental: true): quasi-static small-strain "
            "degraded-elastic route only; the schema refuses the explicit route."
        )
    if solver_approach == "explicit":
        if pf_type == "coupled":
            notes.append("Requires pf_viscosity > 0 and pf_viscosity_asb > 0.")
        else:
            notes.append("Requires pf_viscosity > 0 (forward-Euler damage mass).")
    if not has_demo:
        notes.append("No demo/regression evidence yet — keep advanced until probed.")
    return tuple(notes)


def _dispatch_combospec(combo: StrategyCombo) -> ComboSpec:
    dm_value = (
        AxisValue("none", token="no_damage")
        if combo.damage_model is None
        else AxisValue(combo.damage_model)
    )
    return build_combo([(_AT_PATH, AxisValue(combo.analysis_type)), (_DM_PATH, dm_value)])


def _combo_record(
    cc: ClassifiedCombo, *, app: str, app_status: str, kind: str
) -> dict[str, object]:
    return {
        "app": app,
        "app_status": app_status,
        "kind": kind,
        "id": cc.id,
        "paths": dict(cc.paths),
        "evidence": [
            {
                "level": ref.level.slug,
                "path": ref.path,
                **({"detail": ref.detail} if ref.detail else {}),
            }
            for ref in cc.evidence
        ],
        "classification": cc.classification,
        "missing_evidence": list(cc.missing_evidence),
        "notes": list(cc.notes),
    }


def build_tifem_combo_audit(
    *,
    repo_root: Path | None = None,
    repo_sha: str = "unknown",
    generated_at: str = "",
    app: str = "tifem",
    app_status: str = STATUS_LIVE,
) -> dict[str, object]:
    """Assemble the ``gui_combo_audit.json`` payload for tifem.

    Combos are the strategy-map dispatch keys plus the 3x3 PFF submode grid, each
    classified by its strongest evidence. ``repo_sha`` / ``generated_at`` come from the CLI.
    """
    inv: SourceInventory = build_source_inventory(repo_root)
    root = inv.repo_root
    strat: StrategyProbe = probe_strategies()
    schema: SchemaProbe = probe_schema()
    factory: FactoryProbe = probe_factory()
    harvest: HarvestResult = harvest_demos(root)
    reg: RegressionHarvest = harvest_regressions(root)
    reg_by_demo = _regressions_by_demo(reg, harvest.demo_names(), root)
    primary_by_demo = _primary_configs(harvest)

    dispatch_specs = [_dispatch_combospec(c) for c in strat.combos]
    pf_axis = GenAxis(_PFTYPE_PATH, tuple(AxisValue(v, token=f"pff_{v}") for v in _PF_TYPES))
    approach_axis = GenAxis(_APPROACH_PATH, tuple(AxisValue(v) for v in _SOLVER_APPROACHES))
    submode_grid = Subgrid(axes=(pf_axis, approach_axis), fixed=((_DM_PATH, "phase_field"),))
    all_specs = generate_combos(dispatch_specs, [submode_grid])

    strat_by_key: dict[tuple[str, str | None], StrategyCombo] = {
        (c.analysis_type, c.damage_model): c for c in strat.combos
    }

    inputs: list[ComboEvidenceInput] = []
    kinds: dict[str, str] = {}
    submode_cells: dict[tuple[str, str], dict[str, object]] = {}
    for spec in all_specs:
        pf_type = spec.value(_PFTYPE_PATH)
        if pf_type is None:
            at = spec.value(_AT_PATH)
            model = spec.value(_DM_PATH)
            dm = None if model == "none" else model
            combo = strat_by_key[(at, dm)]
            refs = _dispatch_evidence(combo, harvest, primary_by_demo, reg_by_demo, root)
            inputs.append(ComboEvidenceInput(id=spec.id, paths=spec.paths, evidence=tuple(refs)))
            kinds[spec.id] = "strategy_map"
        else:
            approach = spec.value(_APPROACH_PATH)
            refs = _submode_evidence(pf_type, approach, harvest, primary_by_demo, reg_by_demo, root)
            has_demo = any(r.level == EvidenceLevel.demo_backed for r in refs)
            notes = _submode_notes(pf_type, approach, has_demo)
            inputs.append(
                ComboEvidenceInput(id=spec.id, paths=spec.paths, evidence=tuple(refs), notes=notes)
            )
            kinds[spec.id] = "pff_submode"
            submode_cells[(approach, pf_type)] = {
                "demos": [r.path for r in refs if r.level == EvidenceLevel.demo_backed],
                "regressions": [r.path for r in refs if r.level == EvidenceLevel.regression_backed],
            }

    classified = classify_combos(inputs)
    by_id = {cc.id: cc for cc in classified}
    combos = [
        _combo_record(by_id[spec.id], app=app, app_status=app_status, kind=kinds[spec.id])
        for spec in all_specs
    ]

    no_thermal_matrix = [[c.analysis_type, c.damage_model] for c in strat.combos]

    pff_submode_matrix: list[dict[str, object]] = []
    for approach in _SOLVER_APPROACHES:
        for pf_type in _PF_TYPES:
            cc = by_id[f"pff_{pf_type}__{approach}"]
            cell = submode_cells[(approach, pf_type)]
            pff_submode_matrix.append(
                {
                    "solver_approach": approach,
                    "pf_type": pf_type,
                    "classification": cc.classification,
                    "strongest_evidence": cc.strongest.slug if cc.strongest else None,
                    "demos": cell["demos"],
                    "regressions": cell["regressions"],
                }
            )

    # hybrid is factory-backed, not blocked
    phi_solver_support = [
        {
            "phi_type": s.phi_type,
            "solver_class": s.solver_class,
            "factory_backed": s.factory_backed,
            "importable": s.importable,
            "blocked": False,
            "evidence": s.evidence.slug,
            "source": _FACTORY_SRC,
        }
        for s in factory.phi_supports
    ]

    axes = [
        {
            "name": ax.name,
            "path": ax.path,
            "values": list(ax.values),
            "group": ax.group,
            "label": ax.label,
        }
        for ax in schema.all_axes()
    ]
    sources = [
        {
            "kind": "strategy_probe",
            # 7 map keys resolve to 6 strategy classes (QuasiStatic serves two).
            "no_thermal_combo_count": len(strat.combos),
            "strategies": list(strat.strategy_classes),
        },
        {"kind": "schema_probe", "axis_count": len(axes)},
        {
            "kind": "factory_probe",
            "phi_count": len(factory.phi_supports),
            "all_backed": factory.all_backed(),
        },
        {
            "kind": "demo_harvest",
            "harvested": len(harvest.harvested),
            "failures": len(harvest.failures),
        },
        {"kind": "regression_harvest", "records": len(reg.records)},
    ]
    warnings = [
        {
            "kind": "unharvestable_demo_config",
            "demo": f.demo,
            "path": logical_path(root, f.config_path),
            "reason": f.reason,
        }
        for f in harvest.failures
    ]
    corrections = [
        {
            "claim": "Legacy sim-setup lesson flagged pf_type=coupled as a blocked ERROR.",
            "correction": "STALE — coupled is schema-allowed and demo+regression-backed "
            "(Demo 12, Demo 21); it is NOT globally blocked.",
            "evidence": [
                _SCHEMA_SRC,
                "examples/fem/demos/12_expdyn_tl_jc_coupled_pff/config.yaml",
                "examples/fem/demos/21_expanding_shell_coupled/config.yaml",
            ],
        },
        {
            "claim": "Legacy sim-setup lesson flagged phi_solver.type=hybrid as not factory-supported.",
            "correction": "STALE — hybrid is schema-allowed and the factory builds "
            "HybridDamageSolver; factory_constructible and NOT blocked. The schema marks the "
            "value experimental, so it needs allow_experimental: true.",
            "evidence": [_SCHEMA_SRC, _FACTORY_SRC],
        },
    ]

    return {
        "version": 1,
        "app": app,
        "app_status": app_status,
        "repo_sha": repo_sha,
        "generated_at": generated_at,
        "sources": sources,
        "axes": axes,
        "no_thermal_matrix": no_thermal_matrix,
        "pff_submode_matrix": pff_submode_matrix,
        "phi_solver_support": phi_solver_support,
        "combos": combos,
        "warnings": warnings,
        "corrections": corrections,
    }


#: Config-path anchors the manifest rules pin (mirror the SimConfig field paths).
_FORMULATION_PATH = "physics.mechanics.formulation"
_SOLVER_APPROACH_PATH = "physics.damage.solver_approach"
_DAMAGE_MODEL_PATH = "physics.damage.model"
_PFTYPE_MANIFEST_PATH = "physics.damage.pf_type"
_PHI_SOLVER_PATH = "solver.damage.phi_solver.type"

#: Validators the manifest mirrors, with the scoping tokens their source must still contain.
_CURRENCY_SPEC: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "_validate_mcv_thermal_consistency",
        "SimConfig",
        ("implicit_mcv", "include_dsource_dt", "staggered"),
    ),
    (
        "_validate_density_required_for_dynamics",
        "SimConfig",
        ("explicit_dynamic", "implicit_dynamic", "no density from any source"),
    ),
    (
        "_validate_cp_required_for_plastic_work",
        "SimConfig",
        ("Plastic", "GTN", "specific heat"),
    ),
    (
        "_validate_anisotropic_elastic_requires_total_lagrangian",
        "SimConfig",
        ("total_lagrangian", "anisotropic"),
    ),
    (
        "_validate_explicit_damage_approach",
        "SimConfig",
        (
            "explicit",
            "explicit_dynamic",
            "phase_field",
            "pf_viscosity",
            "pf_viscosity_asb",
            "coupled",
            "damage_subcycling",
        ),
    ),
    (
        "_validate_element_dump_scope",
        "SimConfig",
        ("total_lagrangian", "element_dump", "Plastic"),
    ),
    ("_validate_no_monolithic_coupling", "SimConfig", ("monolithic",)),
    (
        "_check_yield_scatter_requires_plastic",
        "MaterialConfig",
        ("yield_scatter_std", "Plastic"),
    ),
    ("_check_hyperelastic_exclusive", "MaterialConfig", ("HyperElastic", "Plastic")),
    ("_check_eos_requires_plastic", "MaterialConfig", ("EOS", "Plastic")),
    ("_check_cohesive_exclusive", "MaterialConfig", ("Cohesive", "Elastic", "Plastic", "EOS")),
    ("_check_user_law_card", "MaterialConfig", ("Law", "_user_law_card_problems")),
    (
        "_reconcile_physical_properties",
        "MaterialConfig",
        ("Physical", "rho", "cp", "taylor_quinney"),
    ),
)


def audit_validator_currency() -> ValidatorCurrencyAudit:
    """Reflect each manifest-backing validator and confirm its scoping tokens are still in its source."""
    from tifem.Sim_managers.config.schema import MaterialConfig, SimConfig

    models = {"SimConfig": SimConfig, "MaterialConfig": MaterialConfig}
    checks: list[CurrencyCheck] = []
    for name, model_key, tokens in _CURRENCY_SPEC:
        decorators = models[model_key].__pydantic_decorators__.model_validators
        present = name in decorators
        if present:
            src = inspect.getsource(decorators[name].func)
            missing = [tok for tok in tokens if tok not in src]
            tokens_ok = not missing
            note = "" if tokens_ok else f"scoping drifted — missing tokens: {missing}"
        else:
            tokens_ok = False
            note = "validator not found on model — schema has drifted"
        checks.append(CurrencyCheck(name, model_key, present, tokens_ok, tokens, note))
    return ValidatorCurrencyAudit(tuple(checks))


def _manifest_rules() -> tuple[Rule, ...]:
    """The manifest rules, each mirroring a named, currency-audited validator."""
    schema: SchemaProbe = probe_schema()
    by_validator = {c.validator: c for c in schema.scoped_constraints}
    mcv = by_validator["_validate_mcv_thermal_consistency"]
    aniso = by_validator["_validate_anisotropic_elastic_requires_total_lagrangian"]

    return (
        Rule(
            id="explicit_damage_requires_forward_euler_inputs",
            severity="error",
            scope=SCOPE_CONFIG,
            when=((_SOLVER_APPROACH_PATH, "explicit"),),
            requires=(
                ("physics.mechanics.analysis_type", "explicit_dynamic"),
                (_DAMAGE_MODEL_PATH, "phase_field"),
                ("physics.damage.pf_viscosity", {"gt": 0}),
            ),
            message=(
                "Explicit PFF uses forward-Euler damage mass, so it needs explicit dynamics, "
                "a phase_field model, and positive PF viscosity (pf_viscosity > 0)."
            ),
            field_path="physics.damage.pf_viscosity",
            source_validator="_validate_explicit_damage_approach",
            kind="requires",
            suggested_patch=(
                ("physics.mechanics.analysis_type", "explicit_dynamic"),
                (_DAMAGE_MODEL_PATH, "phase_field"),
            ),
        ),
        # Coupled explicit PFF also needs the ASB-driver viscosity > 0 (same validator).
        Rule(
            id="explicit_coupled_pff_requires_asb_viscosity",
            severity="error",
            scope=SCOPE_CONFIG,
            when=(
                (_SOLVER_APPROACH_PATH, "explicit"),
                (_PFTYPE_MANIFEST_PATH, "coupled"),
            ),
            requires=(("physics.damage.pf_viscosity_asb", {"gt": 0}),),
            message=(
                "Coupled explicit PFF drives a second (ASB/shear) damage field, so it also "
                "needs pf_viscosity_asb > 0 for the forward-Euler shear sweep."
            ),
            field_path="physics.damage.pf_viscosity_asb",
            source_validator="_validate_explicit_damage_approach",
            kind="requires",
        ),
        Rule(
            id="damage_subcycling_requires_forward_euler_pff",
            severity="error",
            scope=SCOPE_CONFIG,
            when=(("solver.time.damage_subcycling.enabled", True),),
            requires=(
                (_SOLVER_APPROACH_PATH, "explicit"),
                (_DAMAGE_MODEL_PATH, "phase_field"),
            ),
            message=(
                "solver.time.damage_subcycling sub-steps the forward-Euler damage sweep, so it "
                "needs damage.model='phase_field' with solver_approach='explicit'."
            ),
            field_path="solver.time.damage_subcycling.enabled",
            source_validator="_validate_explicit_damage_approach",
            kind="requires",
        ),
        # include_dsource_dt rejected only on the implicit_mcv staggered path; the flag is pinned in `when`.
        Rule(
            id="mcv_thermal_forbids_dsource_dt",
            severity="error",
            scope=SCOPE_CONFIG,
            when=(
                ("solver.thermal.type", "implicit_mcv"),
                ("physics.thermal.coupling", "staggered"),
                ("solver.thermal.include_dsource_dt", True),
            ),
            requires=(("solver.thermal.include_dsource_dt", False),),
            message=(
                "solver.thermal.include_dsource_dt is invalid under implicit_mcv + staggered "
                "thermal coupling: the plastic source is piecewise-constant over the thermal "
                "sub-step, so tau*ds/dt vanishes. Rejected ONLY on this MCV staggered path — "
                "it stays legal for non-MCV staggered thermal."
            ),
            field_path="solver.thermal.include_dsource_dt",
            source_validator=mcv.validator,
            kind=mcv.kind,
            suggested_patch=(("solver.thermal.include_dsource_dt", False),),
        ),
        # SimConfig-level rule, not per-material.
        Rule(
            id="anisotropic_elastic_requires_total_lagrangian",
            severity="error",
            scope=SCOPE_CONFIG,
            when=(("materials[].Elastic.model", "anisotropic"),),
            requires=((_FORMULATION_PATH, "total_lagrangian"),),
            message=(
                "Elastic.model='anisotropic' is supported only via the total_lagrangian "
                "oriented route; the small_strain / updated_lagrangian paths use a different "
                "Voigt convention (silent ~2x shear under-count). Use formulation='total_lagrangian'."
            ),
            field_path=_FORMULATION_PATH,
            source_validator=aniso.validator,
            kind=aniso.kind,
            suggested_patch=((_FORMULATION_PATH, "total_lagrangian"),),
        ),
        Rule(
            id="element_dump_requires_tl_plastic",
            severity="error",
            scope=SCOPE_CONFIG,
            when=(("output.element_dump.enabled", True),),
            requires=(
                (_FORMULATION_PATH, "total_lagrangian"),
                ("materials[].Plastic", {"present": True}),
            ),
            message=(
                "output.element_dump requires physics.mechanics.formulation='total_lagrangian' "
                "and at least one material with a Plastic block (v1 dumps the TL plastic "
                "integrators only)."
            ),
            field_path="output.element_dump.enabled",
            source_validator="_validate_element_dump_scope",
            kind="requires",
        ),
        # Per-material MaterialConfig validators (SCOPE_MATERIAL).
        Rule(
            id="yield_scatter_requires_plastic",
            severity="error",
            scope=SCOPE_MATERIAL,
            when=(("yield_scatter_std", {"gt": 0}),),
            requires=(("Plastic", {"present": True}),),
            message="yield_scatter_std > 0 requires a Plastic model (it scales the yield surface).",
            field_path="materials[].Plastic",
            source_validator="_check_yield_scatter_requires_plastic",
            kind="requires",
        ),
        Rule(
            id="hyperelastic_plastic_exclusive",
            severity="error",
            scope=SCOPE_MATERIAL,
            when=(("HyperElastic", {"present": True}),),
            requires=(("Plastic", {"present": False}),),
            message=(
                "HyperElastic and Plastic are mutually exclusive on one material "
                "(HyperElastic is a purely elastic nonlinear material)."
            ),
            field_path="materials[].Plastic",
            source_validator="_check_hyperelastic_exclusive",
            kind="rejected",
        ),
        Rule(
            id="eos_requires_plastic",
            severity="error",
            scope=SCOPE_MATERIAL,
            when=(("EOS", {"present": True}),),
            requires=(("Plastic", {"present": True}),),
            message="EOS requires a Plastic model (e.g. JohnsonCook).",
            field_path="materials[].Plastic",
            source_validator="_check_eos_requires_plastic",
            kind="requires",
        ),
        Rule(
            id="cohesive_excludes_bulk_constitutive",
            severity="error",
            scope=SCOPE_MATERIAL,
            when=(("Cohesive", {"present": True}),),
            requires=(
                ("Elastic", {"present": False}),
                ("Plastic", {"present": False}),
                ("EOS", {"present": False}),
            ),
            message=(
                "Cohesive is a standalone traction-separation material: it cannot be combined "
                "with Elastic, Plastic, or EOS on the same material."
            ),
            field_path="materials[].Cohesive",
            source_validator="_check_cohesive_exclusive",
            kind="rejected",
        ),
        Rule(
            id="law_excludes_other_constitutive_blocks",
            severity="error",
            scope=SCOPE_MATERIAL,
            when=(("Law", {"present": True}),),
            requires=(
                ("Elastic", {"present": True}),
                ("Plastic", {"present": False}),
                ("HyperElastic", {"present": False}),
                ("GTN", {"present": False}),
                ("Cohesive", {"present": False}),
                ("EOS", {"present": False}),
                ("PF_model", {"present": False}),
                ("Thermal", {"present": False}),
            ),
            message=(
                "A Law card (experimental) owns the whole constitutive response: it needs an "
                "isotropic Elastic block and refuses Plastic, HyperElastic, GTN, Cohesive, "
                "EOS, PF_model and Thermal."
            ),
            field_path="materials[].Law",
            source_validator="_check_user_law_card",
            kind="rejected",
        ),
        # severity="info": registers Physical as a presence axis; check() never rejects on it.
        Rule(
            id="physical_block_presence",
            severity="info",
            scope=SCOPE_MATERIAL,
            when=(("Physical", {"present": True}),),
            requires=(("Physical", {"present": True}),),
            message=(
                "Physical owns rho/cp/taylor_quinney. Elastic.rho, EOS.rho0, "
                "Thermal.specific_heat and Thermal.QT_factor are write-only mirrors "
                "(back-fill seeds Physical). Density/cp completeness is enforced at "
                "SimConfig submit time, not as a GUI option gate."
            ),
            field_path="materials[].Physical",
            source_validator="_reconcile_physical_properties",
            kind="requires",
        ),
    )


def _manifest_disabled_options() -> tuple[DisabledOption, ...]:
    """Options the GUI disables outright: ``updated_lagrangian`` (not planned) and the per-physics
    ``coupling: monolithic`` (the coupled solve is ``physics.coupling_mode``)."""
    return (
        DisabledOption(
            path=_FORMULATION_PATH,
            value="updated_lagrangian",
            reason="not planned yet",
            policy="product_policy",
            source="owner product policy",
            revisit_when="a real updated_lagrangian runtime path exists (then re-classify by probe)",
            suggested_patch=((_FORMULATION_PATH, "total_lagrangian"),),
        ),
        DisabledOption(
            path="physics.thermal.coupling",
            value="monolithic",
            reason="monolithic thermal coupling is not implemented; use sequential or staggered",
            policy="not_implemented",
            source="_validate_no_monolithic_coupling",
            suggested_patch=(("physics.thermal.coupling", "staggered"),),
        ),
        DisabledOption(
            path="physics.damage.coupling",
            value="monolithic",
            reason="monolithic damage coupling is not implemented; use staggered",
            policy="not_implemented",
            source="_validate_no_monolithic_coupling",
            suggested_patch=(("physics.damage.coupling", "staggered"),),
        ),
        *(
            DisabledOption(
                path="solver.mechanical.type",
                value=solver,
                reason=(
                    f"{solver} minimises an energy, and tifem assembles a residual and tangent "
                    "only; use newton_krylov or newton_raphson (explicit_central_diff for "
                    "explicit_dynamic)"
                ),
                policy="not_implemented",
                source="_validate_no_energy_minimiser",
                revisit_when="the mechanical routes supply an energy functional",
                suggested_patch=(("solver.mechanical.type", "newton_krylov"),),
            )
            for solver in ("lbfgs", "fr_ncg")
        ),
    )


def _manifest_allowed_options() -> tuple[AllowedOption, ...]:
    """Options a stale lesson flagged as blocked but current source allows (``pf_type=coupled``, ``phi_solver.type=hybrid``)."""
    return (
        AllowedOption(
            path=_PFTYPE_MANIFEST_PATH,
            value="coupled",
            corrects_claim=(
                "The retired sim-setup lessons.md flagged pf_type=coupled as a blocked ERROR."
            ),
            evidence=(
                _SCHEMA_SRC,
                "examples/fem/demos/12_expdyn_tl_jc_coupled_pff/config.yaml",
                "examples/fem/demos/21_expanding_shell_coupled/config.yaml",
            ),
        ),
        AllowedOption(
            path=_PHI_SOLVER_PATH,
            value="hybrid",
            corrects_claim=(
                "The retired sim-setup lessons.md flagged phi_solver.type=hybrid as "
                "not factory-supported."
            ),
            evidence=(_SCHEMA_SRC, _FACTORY_SRC),
        ),
    )


def _manifest_exposure_levels() -> tuple[ExposureRule, ...]:
    """GUI exposure levels for the formulation axis, the split ``pf_type`` values, the monolithic
    ``coupling_mode`` and ``element_dump``."""
    return (
        ExposureRule(
            _FORMULATION_PATH, "total_lagrangian", "primary", "primary/default for most workflows"
        ),
        ExposureRule(
            _FORMULATION_PATH, "small_strain", "common", "workflow-backed where demos use it"
        ),
        ExposureRule(
            _FORMULATION_PATH,
            "updated_lagrangian",
            "disabled",
            "disabled globally by product policy — not planned yet",
        ),
        ExposureRule(
            _PFTYPE_MANIFEST_PATH,
            "spectral",
            "advanced",
            "experimental Miehe split; quasi-static small-strain degraded-elastic route only",
        ),
        ExposureRule(
            _PFTYPE_MANIFEST_PATH,
            "modal_amor",
            "advanced",
            "experimental modal-Amor split; quasi-static small-strain degraded-elastic route only",
        ),
        ExposureRule(
            "physics.coupling_mode",
            "monolithic",
            "advanced",
            "experimental coupled solve of displacement and phase-field damage; quasi-static "
            "small-strain HEX8 / HEX20 with one elastic card and linear_solver 'direct' only",
        ),
        ExposureRule(
            "output.element_dump.enabled",
            "true",
            "advanced",
            "advanced; show only when TL + a plastic material exists",
        ),
    )


def build_tifem_constraint_manifest_model(
    *, app: str = "tifem", app_status: str = STATUS_LIVE
) -> ConstraintManifest:
    """Assemble the tifem :class:`ConstraintManifest`; raises if the validator-currency audit fails."""
    currency = audit_validator_currency()
    if not currency.ok:
        failures = ", ".join(f"{c.validator} ({c.note})" for c in currency.failures())
        raise RuntimeError(
            "constraint_manifest: validator-currency audit FAILED before rule generation "
            f"— refusing to emit a manifest from drifted validators: {failures}"
        )
    return ConstraintManifest(
        app=app,
        app_status=app_status,
        currency=currency,
        rules=_manifest_rules(),
        disabled_options=_manifest_disabled_options(),
        allowed_options=_manifest_allowed_options(),
        exposure_levels=_manifest_exposure_levels(),
    )


def build_tifem_constraint_manifest(
    *,
    repo_sha: str = "unknown",
    generated_at: str = "",
    app: str = "tifem",
    app_status: str = STATUS_LIVE,
) -> dict[str, object]:
    """Assemble the full ``gui_constraint_manifest.json`` payload; ``repo_sha`` / ``generated_at`` come from the CLI."""
    manifest = build_tifem_constraint_manifest_model(app=app, app_status=app_status)
    return manifest.to_dict(repo_sha=repo_sha, generated_at=generated_at)


#: Extra config-path anchors the workflow cards pin (beyond the combo anchors).
_MESH_FILE_PATH = "mesh.file"
_PF_VISC_PATH = "physics.damage.pf_viscosity"
_PF_VISC_ASB_PATH = "physics.damage.pf_viscosity_asb"
_PF_COUPLING_PATH = "physics.damage.pf_coupling"
_ELASTIC_MODEL_PATH = "materials[].Elastic.model"
_THERMAL_ENABLED_PATH = "physics.thermal.enabled"
_THERMAL_COUPLING_PATH = "physics.thermal.coupling"
_THERMAL_SOLVER_PATH = "solver.thermal.type"
_TAU_RELAXATION_PATH = "materials[].Thermal.tau_relaxation"
_COHESIVE_PATH = "materials[].Cohesive"
_ORIENTATION_PATH = "materials[].orientation"
_OPTIMIZATION_PATH = "optimization.ti_type"
_DEBUG_PATH = "debug.*"
_SOLVER_DAMAGE_PATH = "solver.damage"
_LINEAR_SOLVER_PATH = "solver.mechanical.linear_solver"
_DEMOS_REL = "examples/fem/demos"


def _combo_index(audit: dict[str, object]) -> dict[str, dict[str, object]]:
    """Index the audit's combo records by id (for seed evidence lookup)."""
    return {rec["id"]: rec for rec in audit["combos"]}  # type: ignore[index,union-attr]


def _demo_dir_of(rel_path: str) -> str:
    """The demo directory name inside a demo config path (``…/demos/<dir>/…``)."""
    parts = Path(rel_path).parts
    if "demos" in parts:
        i = parts.index("demos")
        if i + 1 < len(parts):
            return parts[i + 1]
    return Path(rel_path).parent.name


def _seed_evidence_slug(combo: dict[str, object], demo_path: str) -> str:
    """The evidence slug for one demo seed in ``combo``.

    Raises ``RuntimeError`` if the demo is not in the combo's ``demo_backed`` evidence;
    upgrades to ``regression_backed`` only for a regression whose filename names this demo.
    """
    evidence = combo["evidence"]  # type: ignore[index]
    demo_paths = {e["path"] for e in evidence if e["level"] == EvidenceLevel.demo_backed.slug}  # type: ignore[union-attr]
    if demo_path not in demo_paths:
        raise RuntimeError(
            f"workflow seed {demo_path!r} is not demo-backed in combo {combo['id']!r} "
            "(the combo audit disagrees) — refusing to synthesize a card that over-claims evidence"
        )
    token = _demo_token_prefix(_demo_dir_of(demo_path))
    for e in evidence:  # type: ignore[union-attr]
        if e["level"] != EvidenceLevel.regression_backed.slug:
            continue
        reg_tokens = {n.lower() for n in _DEMO_NUM_RE.findall(Path(e["path"]).name)}
        if token in reg_tokens:
            return EvidenceLevel.regression_backed.slug
    return EvidenceLevel.demo_backed.slug


def _demo_seed(
    combo_index: dict[str, dict[str, object]],
    combo_id: str,
    demo_dir: str,
    *,
    note: str = "",
) -> SeedConfig:
    """A demo :class:`SeedConfig` whose evidence is verified against the combo audit."""
    demo_path = f"{_DEMOS_REL}/{demo_dir}/config.yaml"
    slug = _seed_evidence_slug(combo_index[combo_id], demo_path)
    return SeedConfig(kind="demo", path=demo_path, evidence=slug, note=note)


def _manifest_formulation_exposure(manifest: ConstraintManifest, value: str) -> str:
    """The manifest's GUI exposure for a ``formulation`` value (reflect, never re-derive)."""
    for rule in manifest.exposure_levels:
        if rule.path == _FORMULATION_PATH and rule.value == value:
            return rule.exposure
    return EXPOSURE_PRIMARY


def _formulation_knob(
    manifest: ConstraintManifest, value: str = "total_lagrangian", *, fixed: bool = False
) -> KnobExposure:
    """The ``formulation`` knob, exposure taken from the constraint manifest."""
    exposure = _manifest_formulation_exposure(manifest, value)
    return KnobExposure(
        _FORMULATION_PATH,
        exposure,
        note=f"formulation exposure sourced from the constraint manifest ({exposure})",
        fixed_value=value if fixed else None,
    )


def _mesh_knob() -> KnobExposure:
    return KnobExposure(
        _MESH_FILE_PATH, EXPOSURE_REQUIRED, note="mesh path — required before the YAML validates"
    )


def _analysis_knob(analysis_type: str) -> KnobExposure:
    return KnobExposure(
        _AT_PATH, EXPOSURE_PRIMARY, note="workflow-owned analysis type", fixed_value=analysis_type
    )


def _common_tail_knobs() -> list[KnobExposure]:
    """The advanced/expert tail shared by every mechanical workflow."""
    return [
        KnobExposure(
            _OPTIMIZATION_PATH, EXPOSURE_ADVANCED, note="Taichi arch/precision — safe default"
        ),
        KnobExposure(_DEBUG_PATH, EXPOSURE_EXPERT, note="diagnostic dumps — expert editor only"),
    ]


def _phi_solver_knob() -> KnobExposure:
    """The damage phi-solver knob; the schema marks ``hybrid`` experimental."""
    return KnobExposure(
        _PHI_SOLVER_PATH,
        EXPOSURE_ADVANCED,
        note=(
            "phi_solver.type='hybrid' is factory-supported; the schema marks it "
            "experimental, so selecting it needs allow_experimental: true."
        ),
    )


def _tifem_workflow_cards(
    combo_index: dict[str, dict[str, object]], manifest: ConstraintManifest
) -> list[WorkflowCard]:
    """Build the 15 curated tifem workflow cards."""
    ds = _demo_seed
    cards: list[WorkflowCard] = []

    cards.append(
        synthesize_card(
            id="elastic_smoke",
            title="Elastic bar, slow loading",
            description="A small elastic case under slow loading, the fastest way to check an installation.",
            requested_status=PRIMARY,
            seeds=[ds(combo_index, "quasi_static__no_damage", "00_elastic_smoke")],
            default_patch=[(_AT_PATH, "quasi_static"), (_DM_PATH, "none")],
            knobs=[
                _mesh_knob(),
                _analysis_knob("quasi_static"),
                _formulation_knob(manifest),
                *_common_tail_knobs(),
            ],
        )
    )

    cards.append(
        synthesize_card(
            id="qs_tl_powerlaw_plastic",
            title="Slow loading, no damage",
            description="A plastic metal with power-law hardening under slow loading, without damage.",
            requested_status=PRIMARY,
            seeds=[ds(combo_index, "quasi_static__no_damage", "10_qs_tl_powerlaw_plastic")],
            default_patch=[(_AT_PATH, "quasi_static"), (_DM_PATH, "none")],
            knobs=[
                _mesh_knob(),
                _analysis_knob("quasi_static"),
                _formulation_knob(manifest, fixed=True),
                KnobExposure(
                    "materials[].Plastic",
                    EXPOSURE_PRIMARY,
                    note="plastic model card (required section)",
                ),
                *_common_tail_knobs(),
            ],
        )
    )

    cards.append(
        synthesize_card(
            id="explicit_dynamic_no_damage",
            title="Impact, no damage",
            description="A fast event or an impact, solved in small explicit time steps without damage.",
            requested_status=PRIMARY,
            seeds=[
                SeedConfig(
                    kind="synthetic",
                    path="(synthetic — no first-class demo)",
                    evidence=EvidenceLevel.strategy_supported.slug,
                    note="Only variant/probe configs exist in the audit; a first-class smoke run is pending.",
                )
            ],
            default_patch=[(_AT_PATH, "explicit_dynamic"), (_DM_PATH, "none")],
            gate=GATE_SMOKE,
            knobs=[
                _mesh_knob(),
                _analysis_knob("explicit_dynamic"),
                _formulation_knob(manifest),
                KnobExposure(
                    _LINEAR_SOLVER_PATH,
                    EXPOSURE_HIDDEN,
                    note="not applicable — explicit central difference assembles no linear system",
                ),
                *_common_tail_knobs(),
            ],
            notes=("Promote to primary once a first-class explicit-dynamic smoke test exists.",),
        )
    )

    cards.append(
        synthesize_card(
            id="pff_spall_history_seeded",
            title="Cracks opened by tension, impact",
            description="A crack grows from a penny-shaped seed under fast loading. The largest crack driving energy so far keeps it from healing.",
            requested_status=PRIMARY,
            seeds=[ds(combo_index, "pff_spall__history", "14_expdyn_jc_pff_seeded_penny")],
            default_patch=[
                (_AT_PATH, "explicit_dynamic"),
                (_DM_PATH, "phase_field"),
                (_PFTYPE_PATH, "spall"),
                (_APPROACH_PATH, "history"),
            ],
            knobs=[
                _mesh_knob(),
                _analysis_knob("explicit_dynamic"),
                _formulation_knob(manifest),
                KnobExposure(_PFTYPE_PATH, EXPOSURE_PRIMARY, fixed_value="spall"),
                KnobExposure(_APPROACH_PATH, EXPOSURE_PRIMARY, fixed_value="history"),
                KnobExposure(
                    "materials[].PF_model",
                    EXPOSURE_REQUIRED,
                    note="phase-field material card (required)",
                ),
                _phi_solver_knob(),
                *_common_tail_knobs(),
            ],
        )
    )

    cards.append(
        synthesize_card(
            id="pff_spall_damage_solver",
            title="Cracks opened by tension, impact, constrained damage solver",
            description="Cracks under fast loading, with a damage solver that does not let a crack heal.",
            requested_status=PRIMARY,
            seeds=[ds(combo_index, "pff_spall__damage_solver", "03_notched_bar_pff")],
            default_patch=[
                (_AT_PATH, "quasi_static"),
                (_DM_PATH, "phase_field"),
                (_PFTYPE_PATH, "spall"),
                (_APPROACH_PATH, "damage_solver"),
            ],
            knobs=[
                _mesh_knob(),
                _analysis_knob("quasi_static"),
                _formulation_knob(manifest),
                KnobExposure(_PFTYPE_PATH, EXPOSURE_PRIMARY, fixed_value="spall"),
                KnobExposure(_APPROACH_PATH, EXPOSURE_PRIMARY, fixed_value="damage_solver"),
                KnobExposure(
                    "materials[].PF_model",
                    EXPOSURE_REQUIRED,
                    note="phase-field material card (required)",
                ),
                _phi_solver_knob(),
                *_common_tail_knobs(),
            ],
        )
    )

    cards.append(
        synthesize_card(
            id="pff_coupled_damage_solver",
            title="Cracks and shear bands, impact",
            description="Tension cracks and shear bands together under fast loading, with a damage solver that does not let them heal.",
            requested_status=PRIMARY,
            seeds=[ds(combo_index, "pff_coupled__damage_solver", "12_expdyn_tl_jc_coupled_pff")],
            default_patch=[
                (_AT_PATH, "explicit_dynamic"),
                (_DM_PATH, "phase_field"),
                (_PFTYPE_PATH, "coupled"),
                (_APPROACH_PATH, "damage_solver"),
            ],
            knobs=[
                _mesh_knob(),
                _analysis_knob("explicit_dynamic"),
                _formulation_knob(manifest),
                KnobExposure(_PFTYPE_PATH, EXPOSURE_PRIMARY, fixed_value="coupled"),
                KnobExposure(_APPROACH_PATH, EXPOSURE_PRIMARY, fixed_value="damage_solver"),
                KnobExposure(_PF_COUPLING_PATH, EXPOSURE_COMMON, note="ASB/spall coupling mode"),
                KnobExposure(
                    "materials[].PF_model",
                    EXPOSURE_REQUIRED,
                    note="phase-field material card (required)",
                ),
                _phi_solver_knob(),
                *_common_tail_knobs(),
            ],
            notes=(
                "Coupled damage is UX-complex; the GUI may present it under an advanced section.",
            ),
        )
    )

    cards.append(
        synthesize_card(
            id="pff_spall_explicit_forward_euler",
            title="Cracks opened by tension, impact, delayed damage",
            description="Cracks under fast loading. The damage follows its driving energy with a delay and needs no solver of its own.",
            requested_status=PRIMARY,
            seeds=[ds(combo_index, "pff_spall__explicit", "20_spall_plate_impact_explicit")],
            default_patch=[
                (_AT_PATH, "explicit_dynamic"),
                (_DM_PATH, "phase_field"),
                (_PFTYPE_PATH, "spall"),
                (_APPROACH_PATH, "explicit"),
            ],
            knobs=[
                _mesh_knob(),
                _analysis_knob("explicit_dynamic"),
                _formulation_knob(manifest),
                KnobExposure(_PFTYPE_PATH, EXPOSURE_PRIMARY, fixed_value="spall"),
                KnobExposure(_APPROACH_PATH, EXPOSURE_PRIMARY, fixed_value="explicit"),
                KnobExposure(
                    _PF_VISC_PATH, EXPOSURE_REQUIRED, note="forward-Euler damage mass — must be > 0"
                ),
                KnobExposure(
                    "materials[].PF_model",
                    EXPOSURE_REQUIRED,
                    note="phase-field material card (required)",
                ),
                KnobExposure(
                    _SOLVER_DAMAGE_PATH,
                    EXPOSURE_HIDDEN,
                    note="not applicable — explicit forward-Euler ignores the damage solver block",
                ),
                *_common_tail_knobs(),
            ],
        )
    )

    cards.append(
        synthesize_card(
            id="pff_coupled_explicit_forward_euler",
            title="Cracks and shear bands, impact, delayed damage",
            description="Tension cracks and shear bands together under fast loading. The damage follows its driving energy with a delay.",
            requested_status=PRIMARY,
            seeds=[ds(combo_index, "pff_coupled__explicit", "21_expanding_shell_coupled")],
            default_patch=[
                (_AT_PATH, "explicit_dynamic"),
                (_DM_PATH, "phase_field"),
                (_PFTYPE_PATH, "coupled"),
                (_APPROACH_PATH, "explicit"),
            ],
            knobs=[
                _mesh_knob(),
                _analysis_knob("explicit_dynamic"),
                _formulation_knob(manifest),
                KnobExposure(_PFTYPE_PATH, EXPOSURE_PRIMARY, fixed_value="coupled"),
                KnobExposure(_APPROACH_PATH, EXPOSURE_PRIMARY, fixed_value="explicit"),
                KnobExposure(
                    _PF_VISC_PATH, EXPOSURE_REQUIRED, note="forward-Euler damage mass — must be > 0"
                ),
                KnobExposure(
                    _PF_VISC_ASB_PATH,
                    EXPOSURE_REQUIRED,
                    note="ASB forward-Euler shear-damage mass — must be > 0 for coupled explicit",
                ),
                KnobExposure(_PF_COUPLING_PATH, EXPOSURE_COMMON, note="ASB/spall coupling mode"),
                KnobExposure(
                    "materials[].PF_model.params.asb",
                    EXPOSURE_REQUIRED,
                    note="required material card section",
                ),
                KnobExposure(
                    "materials[].PF_model.params.spall",
                    EXPOSURE_REQUIRED,
                    note="required material card section",
                ),
                KnobExposure(
                    _SOLVER_DAMAGE_PATH,
                    EXPOSURE_HIDDEN,
                    note="not applicable — explicit forward-Euler ignores the damage solver block",
                ),
                KnobExposure(
                    _LINEAR_SOLVER_PATH,
                    EXPOSURE_HIDDEN,
                    note="irrelevant for explicit central difference",
                ),
                *_common_tail_knobs(),
            ],
        )
    )

    cards.append(
        synthesize_card(
            id="gtn_explicit",
            title="Growing pores, impact",
            description="Ductile failure by growing pores (Gurson-Tvergaard-Needleman) under fast loading.",
            requested_status=CANDIDATE,
            seeds=[ds(combo_index, "explicit_dynamic__gtn", "04_gtn_round_bar")],
            default_patch=[(_AT_PATH, "explicit_dynamic"), (_DM_PATH, "gtn")],
            knobs=[
                _mesh_knob(),
                _analysis_knob("explicit_dynamic"),
                _formulation_knob(manifest, fixed=True),
                KnobExposure(
                    "materials[].GTN", EXPOSURE_PRIMARY, note="GTN model card (required section)"
                ),
                KnobExposure(
                    "materials[].Plastic", EXPOSURE_PRIMARY, note="matrix plasticity card"
                ),
                *_common_tail_knobs(),
            ],
            notes=("Owner: candidate until a standing GTN regression contract lands.",),
        )
    )

    cards.append(
        synthesize_card(
            id="gtn_quasi_static",
            title="Growing pores, slow loading",
            description="Ductile failure by growing pores (Gurson-Tvergaard-Needleman) under slow loading.",
            requested_status=CANDIDATE,
            seeds=[ds(combo_index, "quasi_static__gtn", "04b_gtn_round_bar_quasistatic")],
            default_patch=[(_AT_PATH, "quasi_static"), (_DM_PATH, "gtn")],
            knobs=[
                _mesh_knob(),
                _analysis_knob("quasi_static"),
                _formulation_knob(manifest, fixed=True),
                KnobExposure(
                    "materials[].GTN", EXPOSURE_PRIMARY, note="GTN model card (required section)"
                ),
                KnobExposure(
                    "materials[].Plastic", EXPOSURE_PRIMARY, note="matrix plasticity card"
                ),
                *_common_tail_knobs(),
            ],
            notes=("Owner: advanced candidate — needs smoke evidence before promotion.",),
        )
    )

    cards.append(
        synthesize_card(
            id="thermal_fourier",
            title="Heat by conduction",
            description="Heat conduction by Fourier's law together with the deformation.",
            requested_status=PRIMARY,
            seeds=[
                SeedConfig(
                    kind="synthetic",
                    path="(thermal short-circuit strategy — no combo in the audit matrix)",
                    evidence=EvidenceLevel.strategy_supported.slug,
                    note="The audit treats thermal as a strategy short-circuit, not a scored combo.",
                )
            ],
            default_patch=[(_THERMAL_ENABLED_PATH, "true"), (_THERMAL_SOLVER_PATH, "implicit")],
            gate=GATE_DEMO,
            knobs=[
                _mesh_knob(),
                KnobExposure(_THERMAL_SOLVER_PATH, EXPOSURE_PRIMARY, fixed_value="implicit"),
                _formulation_knob(manifest),
                KnobExposure(_THERMAL_COUPLING_PATH, EXPOSURE_COMMON, note="thermal coupling mode"),
                KnobExposure(
                    "materials[].Thermal", EXPOSURE_REQUIRED, note="thermal material card"
                ),
                *_common_tail_knobs(),
            ],
            notes=("Promote to primary once a current thermal demo is confirmed to validate.",),
        )
    )

    cards.append(
        synthesize_card(
            id="thermal_mcv",
            title="Heat as a wave (experimental)",
            description="Heat that travels at a finite speed (Maxwell-Cattaneo-Vernotte). An experimental option.",
            requested_status=PRIMARY,
            seeds=[
                SeedConfig(
                    kind="synthetic",
                    path="(schema/factory-backed; per-material tau_relaxation required)",
                    evidence=EvidenceLevel.factory_constructible.slug,
                    note="Schema + factory support the implicit_mcv solver; numerics not yet smoke-backed.",
                )
            ],
            # Quasi-static mechanics refuses implicit_mcv, and it is the default analysis type.
            default_patch=[
                (_AT_PATH, "implicit_dynamic"),
                (_THERMAL_ENABLED_PATH, "true"),
                (_THERMAL_SOLVER_PATH, "implicit_mcv"),
                (_THERMAL_COUPLING_PATH, "staggered"),
            ],
            gate=GATE_NONE,
            knobs=[
                _mesh_knob(),
                _analysis_knob("implicit_dynamic"),
                KnobExposure(_THERMAL_SOLVER_PATH, EXPOSURE_PRIMARY, fixed_value="implicit_mcv"),
                _formulation_knob(manifest),
                KnobExposure(_THERMAL_COUPLING_PATH, EXPOSURE_COMMON, fixed_value="staggered"),
                KnobExposure(
                    _TAU_RELAXATION_PATH,
                    EXPOSURE_REQUIRED,
                    note="MCV relaxation time — required on every Thermal material block",
                ),
                KnobExposure(
                    "materials[].Thermal", EXPOSURE_REQUIRED, note="thermal material card"
                ),
                *_common_tail_knobs(),
            ],
            notes=(
                "solver.thermal.type='implicit_mcv' is marked experimental in the schema: the "
                "workflow seed adds allow_experimental: true, and the marker is removed once a "
                "reference test backs the numerics.",
            ),
        )
    )

    cards.append(
        synthesize_card(
            id="cohesive_interface",
            title="Separating interface",
            description="An interface that opens under load and separates, described by a traction-separation law.",
            requested_status=CANDIDATE,
            seeds=[
                SeedConfig(
                    kind="synthetic",
                    path="(source-backed: Cohesive schema block + _check_cohesive_exclusive validator)",
                    evidence=EvidenceLevel.schema_valid.slug,
                    note="Cohesive is schema/source-backed but has no first-class demo yet.",
                )
            ],
            default_patch=[(_AT_PATH, "quasi_static")],
            gate=GATE_DEMO,
            knobs=[
                _mesh_knob(),
                _analysis_knob("quasi_static"),
                _formulation_knob(manifest),
                KnobExposure(
                    _COHESIVE_PATH,
                    EXPOSURE_PRIMARY,
                    note="cohesive traction-separation card (exclusive with Elastic/Plastic/EOS)",
                ),
                *_common_tail_knobs(),
            ],
            notes=(
                "Owner decision: candidate until a first-class cohesive demo lands "
                "— gated on that demo.",
            ),
        )
    )

    cards.append(
        synthesize_card(
            id="anisotropic_orientation",
            title="Layers and fibres with a direction",
            description="Elastic material whose stiffness depends on the direction of its layers or fibres.",
            requested_status=PRIMARY,
            seeds=[
                ds(combo_index, "quasi_static__no_damage", "22_layered_ply_orientation"),
                ds(combo_index, "quasi_static__no_damage", "23_oriented_fibre_hgo"),
            ],
            # Manifest rule: anisotropic Elastic requires total_lagrangian.
            default_patch=[
                (_AT_PATH, "quasi_static"),
                (_DM_PATH, "none"),
                (_FORMULATION_PATH, "total_lagrangian"),
                (_ELASTIC_MODEL_PATH, "anisotropic"),
            ],
            knobs=[
                _mesh_knob(),
                _analysis_knob("quasi_static"),
                _formulation_knob(manifest, fixed=True),
                KnobExposure(
                    _ELASTIC_MODEL_PATH,
                    EXPOSURE_PRIMARY,
                    fixed_value="anisotropic",
                    note="anisotropic Elastic is restricted to total_lagrangian (manifest rule)",
                ),
                KnobExposure(
                    _ORIENTATION_PATH,
                    EXPOSURE_REQUIRED,
                    note="per-material orientation (required section)",
                ),
                *_common_tail_knobs(),
            ],
            notes=(
                "Demos 22/23; the GUI may collapse the orientation card under an advanced section.",
            ),
        )
    )

    cards.append(
        synthesize_card(
            id="expert_yaml",
            title="Edit the whole file",
            description="The complete input file as text, without a guided setup.",
            requested_status=FALLBACK,
            seeds=[],
            default_patch=[],
            knobs=[],
            notes=("Always available: the full schema, validated on submit, with no curation.",),
        )
    )

    return cards


def _analysis_type_of(default_patch: tuple[tuple[str, str], ...]) -> str | None:
    """The analysis_type a card's patch pins, if any (drives the solver seed)."""
    for path, value in default_patch:
        if path == _AT_PATH:
            return value
    return None


def _scaffold_defaults(card: WorkflowCard) -> tuple[tuple[str, str], ...]:
    """Solver + name seeds so a freshly picked workflow validates out of the box.

    ``SimConfig.name`` and ``SolverConfig.time`` have no default. Values are strings
    (``default_patch`` is string-typed); explicit dynamics get ``dt="auto"``. Only
    unseeded paths are added; the empty expert patch is left alone.
    see lesson L074
    """
    if not card.default_patch:
        return ()
    present = {path for path, _ in card.default_patch}
    dt = "auto" if _analysis_type_of(card.default_patch) == "explicit_dynamic" else "1.0"
    candidates = (
        ("name", card.id),
        ("solver.time.total", "1.0"),
        ("solver.time.dt", dt),
    )
    return tuple((path, value) for path, value in candidates if path not in present)


def _solver_knobs(analysis_type: str | None) -> tuple[KnobExposure, ...]:
    """Editable solver knobs for the Solver step; Newton/Krylov knobs only on implicit paths.

    see lesson L074
    """
    knobs: list[KnobExposure] = [
        KnobExposure("solver.time.total", EXPOSURE_COMMON, note="total simulation / pseudo-time"),
        KnobExposure("solver.time.dt", EXPOSURE_COMMON, note="time step, or 'auto' for CFL"),
        KnobExposure("solver.time.n_steps", EXPOSURE_COMMON, note="number of steps (overrides dt)"),
    ]
    if analysis_type != "explicit_dynamic":
        knobs += [
            KnobExposure("solver.mechanical.type", EXPOSURE_ADVANCED, note="nonlinear solver"),
            KnobExposure(_LINEAR_SOLVER_PATH, EXPOSURE_ADVANCED, note="inner Krylov linear solver"),
            KnobExposure(
                "solver.mechanical.preconditioner",
                EXPOSURE_ADVANCED,
                note="linear-solve preconditioner (none/diagonal/block_jacobi/…)",
            ),
            KnobExposure(
                "solver.mechanical.rtol", EXPOSURE_ADVANCED, note="Newton relative tolerance"
            ),
            KnobExposure(
                "solver.mechanical.atol", EXPOSURE_ADVANCED, note="Newton absolute tolerance"
            ),
            KnobExposure(
                "solver.mechanical.maxiter", EXPOSURE_ADVANCED, note="max Newton iterations"
            ),
            KnobExposure(
                "solver.mechanical.nk_krylov_maxiter",
                EXPOSURE_ADVANCED,
                note="max inner Krylov (CG/GMRES) iterations",
            ),
            # Inexact Newton: the inner Krylov tolerance is the forcing term eta, not a fixed rtol/atol.
            KnobExposure(
                "solver.mechanical.nk_eta_choice",
                EXPOSURE_ADVANCED,
                note="inner Krylov tolerance strategy (forcing term η): constant or Eisenstat-Walker",
            ),
            KnobExposure(
                "solver.mechanical.nk_eta_constant",
                EXPOSURE_ADVANCED,
                note="inner Krylov relative tolerance η (used when strategy=constant)",
            ),
            KnobExposure(
                "solver.mechanical.nk_eta_initial",
                EXPOSURE_ADVANCED,
                note="inner Krylov initial η (Eisenstat-Walker start)",
            ),
        ]
    return tuple(knobs)


def _scaffold_solver_knobs(card: WorkflowCard) -> tuple[KnobExposure, ...]:
    """Solver knobs to add to a card, skipping paths it already declares."""
    if not card.default_patch:
        return ()
    existing = {knob.path for knob in card.knobs}
    analysis = _analysis_type_of(card.default_patch)
    return tuple(knob for knob in _solver_knobs(analysis) if knob.path not in existing)


def build_tifem_workflow_catalog_model(
    *, app: str = "tifem", app_status: str = STATUS_LIVE
) -> WorkflowCatalog:
    """Assemble the tifem :class:`WorkflowCatalog` from the combo audit and constraint manifest.

    Raises if a card's default patch pins a manifest-disabled option value.
    """
    audit = build_tifem_combo_audit(app=app, app_status=app_status)
    manifest = build_tifem_constraint_manifest_model(app=app, app_status=app_status)
    combo_index = _combo_index(audit)
    cards = _tifem_workflow_cards(combo_index, manifest)

    scaffolded: list[WorkflowCard] = []
    for card in cards:
        patch_extra = _scaffold_defaults(card)
        knob_extra = _scaffold_solver_knobs(card)
        if patch_extra or knob_extra:
            card = replace(
                card,
                default_patch=card.default_patch + patch_extra,
                knobs=card.knobs + knob_extra,
            )
        scaffolded.append(card)
    cards = scaffolded

    disabled = {(d.path, d.value) for d in manifest.disabled_options}
    for card in cards:
        for path, value in card.default_patch:
            if (path, value) in disabled:
                raise RuntimeError(
                    f"workflow {card.id!r} default patch pins ({path}={value}), which the "
                    "constraint manifest disables — refusing to seed a manifest-forbidden config"
                )

    return WorkflowCatalog(app=app, app_status=app_status, workflows=tuple(cards))


def build_tifem_workflow_catalog(
    *,
    repo_sha: str = "unknown",
    generated_at: str = "",
    app: str = "tifem",
    app_status: str = STATUS_LIVE,
) -> dict[str, object]:
    """Assemble the full ``gui_workflow_catalog.json`` payload; ``repo_sha`` / ``generated_at`` come from the CLI."""
    catalog = build_tifem_workflow_catalog_model(app=app, app_status=app_status)
    return catalog.to_dict(repo_sha=repo_sha, generated_at=generated_at)


__all__ = [
    "audit_validator_currency",
    "build_tifem_combo_audit",
    "build_tifem_constraint_manifest",
    "build_tifem_constraint_manifest_model",
    "build_tifem_workflow_catalog",
    "build_tifem_workflow_catalog_model",
]
