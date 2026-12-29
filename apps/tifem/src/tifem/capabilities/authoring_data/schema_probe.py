"""Reflect the live ``SimConfig`` pydantic models into enumerable axes and scoped validator rules.

Entry points: :func:`probe_schema`, :func:`validate_config`. Enum values come from
``Literal`` annotations; ``bool`` fields become ``("false", "true")``; continuous
or free-string fields carry empty ``values``.
"""

from __future__ import annotations

import inspect
import types
from dataclasses import dataclass
from typing import Literal, Union, get_args, get_origin

from tifem.capabilities.authoring_data.axes import Axis
from tifem.capabilities.authoring_data.evidence import EvidenceLevel

#: Value set used for a plain ``bool`` field (ordered false→true).
_BOOL_VALUES: tuple[str, ...] = ("false", "true")

#: Value set used for an optional-presence sub-model block (absent → present).
_PRESENCE_VALUES: tuple[str, ...] = ("absent", "present")

# Axis "group" tags.
GROUP_DISPATCH = "dispatch"
GROUP_PFF = "pff"
GROUP_THERMAL = "thermal"
GROUP_MATERIAL = "material"


def _unwrap_annotated(annotation: object) -> object:
    """Strip a ``typing.Annotated[...]`` wrapper; other annotations pass through."""
    if hasattr(annotation, "__metadata__"):
        return get_args(annotation)[0]
    return annotation


def _literal_values(annotation: object) -> tuple[str, ...]:
    """Return the ``Literal`` values of ``annotation`` (through ``Optional`` / ``Annotated``), else ``()``."""
    annotation = _unwrap_annotated(annotation)
    origin = get_origin(annotation)
    if origin is Literal:
        return tuple(str(a) for a in get_args(annotation))
    if origin is Union or origin is types.UnionType:
        for arg in get_args(annotation):
            arg = _unwrap_annotated(arg)
            if get_origin(arg) is Literal:
                return tuple(str(a) for a in get_args(arg))
    return ()


@dataclass(frozen=True)
class SchemaAxis:
    """One reflected schema axis; ``values`` is empty when the domain is not a finite enum."""

    name: str
    path: str
    values: tuple[str, ...]
    group: str
    label: str = ""
    evidence: EvidenceLevel = EvidenceLevel.schema_valid

    def to_axis(self) -> Axis:
        """Project to the app-agnostic :class:`core.axes.Axis` (drops group/evidence)."""
        return Axis(name=self.name, path=self.path, values=self.values, label=self.label)


@dataclass(frozen=True)
class ScopedConstraint:
    """A validator rule together with the scope on which it applies.

    ``applies_when`` reads differently per ``kind``: for ``"rejected"`` it is the
    failure predicate (the field is invalid when it holds); for ``"requires"`` it
    is the precondition the ``field_path`` selection needs.
    """

    field_path: str
    kind: str  # "rejected" | "requires"
    applies_when: str
    is_global: bool
    validator: str
    detail: str


@dataclass(frozen=True)
class SchemaProbe:
    """Reflected schema axes (grouped) + scoped validator constraints."""

    dispatch_axes: tuple[SchemaAxis, ...]
    pff_axes: tuple[SchemaAxis, ...]
    thermal_axes: tuple[SchemaAxis, ...]
    material_axes: tuple[SchemaAxis, ...]
    scoped_constraints: tuple[ScopedConstraint, ...]

    def all_axes(self) -> tuple[SchemaAxis, ...]:
        """Every axis, in dispatch → PFF → thermal → material order."""
        return self.dispatch_axes + self.pff_axes + self.thermal_axes + self.material_axes

    def axis(self, name: str) -> SchemaAxis | None:
        """Return the axis named ``name`` (any group), or ``None``."""
        for ax in self.all_axes():
            if ax.name == name:
                return ax
        return None

    def constraint(self, field_substring: str) -> ScopedConstraint | None:
        """Return the first scoped constraint whose ``field_path`` contains ``field_substring``."""
        for c in self.scoped_constraints:
            if field_substring in c.field_path:
                return c
        return None


def _reflect_validator_source(model_cls: type, name: str, required: tuple[str, ...]) -> str:
    """Return model-validator ``name``'s source; ``RuntimeError`` if gone or missing a ``required`` token."""
    validators = model_cls.__pydantic_decorators__.model_validators
    if name not in validators:
        raise RuntimeError(
            f"schema_probe: expected model-validator {name!r} on "
            f"{model_cls.__name__} is gone — schema has drifted."
        )
    src = inspect.getsource(validators[name].func)
    missing = [tok for tok in required if tok not in src]
    if missing:
        raise RuntimeError(
            f"schema_probe: validator {name!r} on {model_cls.__name__} no longer "
            f"references {missing} — its scoping has drifted; re-verify before use."
        )
    return src


def probe_schema() -> SchemaProbe:
    """Reflect the live ``SimConfig`` schema into grouped axes + scoped constraints."""
    from tifem.Sim_managers.config.schema import (
        DamageConfig,
        DamageSolverConfig,
        ElasticAnisotropicParams,
        ElasticParams,
        MaterialConfig,
        MechanicsConfig,
        PFParams,
        PhiSolverConfig,
        PhysicsConfig,
        SimConfig,
        ThermalConfig,
        ThermalSolverConfig,
    )

    def mech(field: str) -> tuple[str, ...]:
        return _literal_values(MechanicsConfig.model_fields[field].annotation)

    def dmg(field: str) -> tuple[str, ...]:
        return _literal_values(DamageConfig.model_fields[field].annotation)

    dispatch_axes = (
        SchemaAxis(
            "analysis_type",
            "physics.mechanics.analysis_type",
            mech("analysis_type"),
            GROUP_DISPATCH,
        ),
        SchemaAxis("damage_enabled", "physics.damage.enabled", _BOOL_VALUES, GROUP_DISPATCH),
        SchemaAxis("damage_model", "physics.damage.model", dmg("model"), GROUP_DISPATCH),
        SchemaAxis("thermal_enabled", "physics.thermal.enabled", _BOOL_VALUES, GROUP_DISPATCH),
        SchemaAxis(
            "formulation",
            "physics.mechanics.formulation",
            mech("formulation"),
            GROUP_DISPATCH,
            label="anisotropic Elastic restricted to total_lagrangian",
        ),
        SchemaAxis(
            "coupling_mode",
            "physics.coupling_mode",
            _literal_values(PhysicsConfig.model_fields["coupling_mode"].annotation),
            GROUP_DISPATCH,
            label="monolithic experimental: quasi-static displacement with phase-field damage",
        ),
    )

    pff_axes = (
        SchemaAxis(
            "pf_type",
            "physics.damage.pf_type",
            dmg("pf_type"),
            GROUP_PFF,
            label="asb/spall/coupled; spectral/modal_amor experimental — coupled is NOT globally blocked",
        ),
        SchemaAxis(
            "pf_params_model",
            "materials[].PF_model.params.model",
            _literal_values(PFParams.model_fields["model"].annotation),
            GROUP_PFF,
            label="per-driver coefficient preset; presets fix xi and derive m, a1-a3, c_alpha",
        ),
        SchemaAxis(
            "solver_approach", "physics.damage.solver_approach", dmg("solver_approach"), GROUP_PFF
        ),
        SchemaAxis(
            "pf_coupling",
            "physics.damage.pf_coupling",
            dmg("pf_coupling"),
            GROUP_PFF,
            label="meaningful only for pf_type='coupled'",
        ),
        SchemaAxis(
            "pf_viscosity",
            "physics.damage.pf_viscosity",
            (),
            GROUP_PFF,
            label="continuous; >0 required for solver_approach='explicit'",
        ),
        SchemaAxis(
            "pf_viscosity_asb",
            "physics.damage.pf_viscosity_asb",
            (),
            GROUP_PFF,
            label="continuous; >0 required for explicit coupled PFF",
        ),
        SchemaAxis(
            "damage_solver_type",
            "solver.damage.type",
            _literal_values(DamageSolverConfig.model_fields["type"].annotation),
            GROUP_PFF,
            label="staggered_iteration real; monolithic warns",
        ),
        SchemaAxis(
            "phi_solver_type",
            "solver.damage.phi_solver.type",
            _literal_values(PhiSolverConfig.model_fields["type"].annotation),
            GROUP_PFF,
            label="all five factory-backed (see factory_probe)",
        ),
    )

    thermal_axes = (
        SchemaAxis(
            "thermal_coupling",
            "physics.thermal.coupling",
            _literal_values(ThermalConfig.model_fields["coupling"].annotation),
            GROUP_THERMAL,
            label="monolithic rejected",
        ),
        SchemaAxis(
            "thermal_solver_type",
            "solver.thermal.type",
            _literal_values(ThermalSolverConfig.model_fields["type"].annotation),
            GROUP_THERMAL,
        ),
        SchemaAxis(
            "tau_relaxation",
            "materials[].Thermal.tau_relaxation",
            (),
            GROUP_THERMAL,
            label="continuous; required on every Thermal block for implicit_mcv",
        ),
        SchemaAxis(
            "include_dsource_dt",
            "solver.thermal.include_dsource_dt",
            _BOOL_VALUES,
            GROUP_THERMAL,
            label="rejected only on the implicit_mcv staggered path (scoped)",
        ),
    )

    elastic_models = _literal_values(
        ElasticParams.model_fields["model"].annotation
    ) + _literal_values(ElasticAnisotropicParams.model_fields["model"].annotation)
    # Fail loudly if a presence-toggle block is renamed on MaterialConfig.
    _block_axes_spec = (
        (
            "physical_block",
            "Physical",
            "owns rho/cp/taylor_quinney; mirrors (Elastic.rho, EOS.rho0, "
            "Thermal.specific_heat, Thermal.QT_factor) are write-only",
        ),
        ("plastic_block", "Plastic", "required for EOS and yield scatter"),
        ("hyperelastic_block", "HyperElastic", "exclusive with Plastic"),
        ("gtn_block", "GTN", "must agree with damage.model='gtn'"),
        ("eos_block", "EOS", "requires Plastic"),
        ("pf_block", "PF_model", "required for PFF workflows"),
        ("thermal_block", "Thermal", "required for thermal / adiabatic JC"),
        ("cohesive_block", "Cohesive", "standalone traction-separation material"),
        ("orientation_block", "orientation", "workflow-backed by demos 22/23"),
        ("law_block", "Law", "experimental; type: Law, excludes the other constitutive blocks"),
    )
    missing_blocks = [
        field for _, field, _ in _block_axes_spec if field not in MaterialConfig.model_fields
    ]
    if missing_blocks:
        raise RuntimeError(
            f"schema_probe: MaterialConfig no longer defines block field(s) "
            f"{missing_blocks} — material schema has drifted."
        )
    material_axes = (
        SchemaAxis(
            "material_type",
            "materials[].type",
            (),
            GROUP_MATERIAL,
            label="free string; factory-mediated, needs runtime inventory",
        ),
        SchemaAxis(
            "elastic_model",
            "materials[].Elastic.model",
            elastic_models,
            GROUP_MATERIAL,
            label="anisotropic restricted to total_lagrangian",
        ),
        *(
            SchemaAxis(name, f"materials[].{field}", _PRESENCE_VALUES, GROUP_MATERIAL, label=note)
            for name, field, note in _block_axes_spec
        ),
    )

    # include_dsource_dt is rejected only on the implicit_mcv path, not globally.
    _reflect_validator_source(
        SimConfig,
        "_validate_mcv_thermal_consistency",
        ("implicit_mcv", "include_dsource_dt"),
    )
    # Density / cp: submit-time required-field checks, not GUI option gates.
    _reflect_validator_source(
        SimConfig,
        "_validate_density_required_for_dynamics",
        ("explicit_dynamic", "implicit_dynamic", "no density from any source"),
    )
    _reflect_validator_source(
        SimConfig,
        "_validate_cp_required_for_plastic_work",
        ("Plastic", "GTN", "specific heat"),
    )
    _reflect_validator_source(
        SimConfig,
        "_validate_anisotropic_elastic_requires_total_lagrangian",
        ("total_lagrangian", "anisotropic"),
    )
    # The per-physics ``coupling: monolithic`` values: a truly global block.
    _reflect_validator_source(
        SimConfig,
        "_validate_no_monolithic_coupling",
        ("monolithic",),
    )
    scoped_constraints = (
        ScopedConstraint(
            field_path="solver.thermal.include_dsource_dt",
            kind="rejected",
            applies_when="solver.thermal.type == 'implicit_mcv' and "
            "physics.thermal.coupling == 'staggered'",
            is_global=False,
            validator="_validate_mcv_thermal_consistency",
            detail="tau*ds/dt vanishes for a piecewise-constant plastic source over "
            "the thermal sub-step; rejected only on the implicit_mcv staggered path, "
            "NOT disabled for all staggered thermal.",
        ),
        ScopedConstraint(
            field_path="materials[].Physical.rho (or Elastic.rho / EOS.rho0 mirror)",
            kind="requires",
            applies_when="physics.mechanics.analysis_type in "
            "{'explicit_dynamic', 'implicit_dynamic'}",
            is_global=False,
            validator="_validate_density_required_for_dynamics",
            detail="dynamic analysis needs a density on every material for mass / CFL; "
            "message says 'no density from any source' (legacy Elastic.rho still "
            "passes via back-fill). Completeness check, not a GUI option gate.",
        ),
        ScopedConstraint(
            field_path="materials[].Physical.cp (or Thermal.specific_heat mirror)",
            kind="requires",
            applies_when="material carries Plastic or GTN",
            is_global=False,
            validator="_validate_cp_required_for_plastic_work",
            detail="plastic-work heating needs cp even when thermal PDE is off "
            "(adiabatic JC); not gated on QT_factor. Completeness check, not a "
            "GUI option gate.",
        ),
        ScopedConstraint(
            field_path="materials[].Elastic.model == 'anisotropic'",
            kind="requires",
            applies_when="physics.mechanics.formulation == 'total_lagrangian'",
            is_global=False,
            validator="_validate_anisotropic_elastic_requires_total_lagrangian",
            detail="anisotropic Elastic is implemented only on the TL oriented route; "
            "rejected on small_strain / updated_lagrangian (Voigt-convention mismatch).",
        ),
        ScopedConstraint(
            field_path="physics.thermal.coupling / physics.damage.coupling == 'monolithic'",
            kind="rejected",
            applies_when="always (not implemented)",
            is_global=True,
            validator="_validate_no_monolithic_coupling",
            detail="use staggered / sequential; displacement and phase-field damage are solved "
            "together by physics.coupling_mode 'monolithic' (experimental).",
        ),
    )

    return SchemaProbe(
        dispatch_axes=dispatch_axes,
        pff_axes=pff_axes,
        thermal_axes=thermal_axes,
        material_axes=material_axes,
        scoped_constraints=scoped_constraints,
    )


def validate_config(config: object) -> dict[str, object]:
    """Validate ``config`` against ``SimConfig``; returns ``{"ok", "name"?, "errors"}`` instead of raising."""
    from pydantic import ValidationError

    from tifem.Sim_managers.config.schema import SimConfig

    try:
        model = config if isinstance(config, SimConfig) else SimConfig.model_validate(config)
    except ValidationError as exc:
        return {
            "ok": False,
            "errors": tuple(
                f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors()
            ),
        }
    return {"ok": True, "name": model.name, "errors": ()}


__all__ = [
    "GROUP_DISPATCH",
    "GROUP_MATERIAL",
    "GROUP_PFF",
    "GROUP_THERMAL",
    "SchemaAxis",
    "SchemaProbe",
    "ScopedConstraint",
    "probe_schema",
    "validate_config",
]
