"""Dynamic TiPF catalogs projected from the Taichi-free model registry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from nw_capabilities.contracts import Catalog, CatalogEntry, EvidenceKind, EvidenceRef
from tipf.Models.registry import BoundaryFieldSpec, capabilities_of, registered_names


def _revision(entries: Sequence[CatalogEntry]) -> str:
    payload = [entry.model_dump(mode="json") for entry in entries]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _components(
    spec: BoundaryFieldSpec, *, n_phases: int | None, n_species: int | None
) -> int | str:
    if isinstance(spec.components, int):
        return spec.components
    value = n_phases if spec.components == "n_phases" else n_species
    return value if value is not None else spec.components


def build_catalogs() -> tuple[Catalog, ...]:
    """Build model, boundary, face, and initial-condition authoring metadata."""
    model_entries: list[CatalogEntry] = []
    fields: dict[str, dict[str, object]] = {}
    for name in registered_names():
        capabilities = capabilities_of(name)
        boundary_fields = []
        for spec in capabilities.boundary_fields:
            metadata = {
                "name": spec.name,
                "components": _components(
                    spec,
                    n_phases=capabilities.n_phases,
                    n_species=capabilities.n_species,
                ),
                "simplex": spec.simplex,
                "unit_interval": spec.unit_interval,
            }
            boundary_fields.append(metadata)
            aggregate = fields.setdefault(
                spec.name,
                {
                    "models": [],
                    "component_sources": set(),
                    "simplex": False,
                    "unit_interval": False,
                },
            )
            aggregate["models"].append(name)  # type: ignore[union-attr]
            aggregate["component_sources"].add(str(spec.components))  # type: ignore[union-attr]
            aggregate["simplex"] = bool(aggregate["simplex"] or spec.simplex)
            aggregate["unit_interval"] = bool(aggregate["unit_interval"] or spec.unit_interval)
        model_entries.append(
            CatalogEntry(
                value=name,
                label=name.replace("_", " ").title(),
                description="Taichi-free capability metadata from tipf.Models.registry.",
                evidence=(
                    EvidenceRef(
                        kind=EvidenceKind.DOCUMENT,
                        reference="apps/tipf/src/tipf/Models/__init__.py",
                        note="First-party lazy model registration authority.",
                    ),
                ),
                n_phases=capabilities.n_phases,
                n_species=capabilities.n_species,
                supports_anisotropy=capabilities.supports_anisotropy,
                boundary_fields=boundary_fields,
                initial_conditions=capabilities.initial_conditions,
                default_initial_condition=capabilities.default_initial_condition,
                isothermal=capabilities.isothermal,
            )
        )

    field_entries = tuple(
        CatalogEntry(
            value=name,
            label=name,
            description="Model state field addressable by schema-v2 boundary policies.",
            models=tuple(sorted(metadata["models"])),
            component_sources=tuple(sorted(metadata["component_sources"])),
            simplex=metadata["simplex"],
            unit_interval=metadata["unit_interval"],
        )
        for name, metadata in sorted(fields.items())
    )
    models = tuple(model_entries)
    boundary_kinds = tuple(
        CatalogEntry(value=value, label=label, description=description)
        for value, label, description in (
            ("periodic", "Periodic", "Requires the matching face on the same axis."),
            ("neumann", "Homogeneous Neumann", "Zero normal derivative; no value vector."),
            ("dirichlet", "Dirichlet", "Constant vector sized by model field metadata."),
        )
    )
    faces_2d = tuple(
        CatalogEntry(value=name, label=label, axis=axis, side=side)
        for name, label, axis, side in (
            ("x_min", "X minimum", 0, "min"),
            ("x_max", "X maximum", 0, "max"),
            ("y_min", "Y minimum", 1, "min"),
            ("y_max", "Y maximum", 1, "max"),
        )
    )
    faces_3d = (
        *faces_2d,
        CatalogEntry(value="z_min", label="Z minimum", axis=2, side="min"),
        CatalogEntry(value="z_max", label="Z maximum", axis=2, side="max"),
    )
    model_capabilities = {name: capabilities_of(name) for name in registered_names()}
    initial_conditions = tuple(
        CatalogEntry(
            value=name,
            label=name.replace("_", " ").title(),
            description=(
                "Named initial state of tipf.initialization.cases.InitialConditionRegistry."
                if name.startswith("CASE_")
                else "Analytic equilibrium tanh front seeded by BinaryAllenCahn.initialize()."
            ),
            models=tuple(
                model
                for model, caps in model_capabilities.items()
                if name in caps.initial_conditions
            ),
            default_for=tuple(
                model
                for model, caps in model_capabilities.items()
                if caps.default_initial_condition == name
            ),
            uses_temperature=any(
                caps.isothermal
                for caps in model_capabilities.values()
                if name in caps.initial_conditions
            ),
        )
        for name in dict.fromkeys(
            name for caps in model_capabilities.values() for name in caps.initial_conditions
        )
    )
    return (
        Catalog(
            id="tipf.models",
            title="TiPF phase-field models",
            revision=_revision(models),
            entries=models,
            description="Registered model arity, anisotropy, and boundary-field capabilities.",
        ),
        Catalog(
            id="tipf.boundary-fields",
            title="TiPF boundary fields",
            revision=_revision(field_entries),
            entries=field_entries,
            description="Boundary-addressable fields aggregated from the selected model authorities.",
        ),
        Catalog(
            id="tipf.boundary-kinds",
            title="TiPF boundary policies",
            revision=_revision(boundary_kinds),
            entries=boundary_kinds,
            description="Policy vocabulary accepted by field-keyed face boundaries.",
        ),
        Catalog(
            id="tipf.faces.2d",
            title="Two-dimensional Cartesian faces",
            revision=_revision(faces_2d),
            entries=faces_2d,
        ),
        Catalog(
            id="tipf.faces.3d",
            title="Three-dimensional Cartesian faces",
            revision=_revision(faces_3d),
            entries=faces_3d,
        ),
        Catalog(
            id="tipf.initial-conditions",
            title="TiPF initial conditions",
            revision=_revision(initial_conditions),
            entries=initial_conditions,
            description=(
                "Named initial conditions per model; physics.initial_condition must be one "
                "of the entries listing the selected model (empty selects default_for)."
            ),
        ),
    )


__all__ = ["build_catalogs"]
