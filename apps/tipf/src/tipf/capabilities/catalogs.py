"""Dynamic TiPF catalogs projected from the Taichi-free model registry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

from nw_capabilities.contracts import Catalog, CatalogEntry, EvidenceKind, EvidenceRef
from tipf.Models.registry import BoundaryFieldSpec, capabilities_of, registered_names

#: Name and description of a model; one that is not listed shows its registered name.
_MODELS: dict[str, tuple[str, str]] = {
    "multiphase_kks": (
        "Multiphase KKS",
        "Three phases and a dissolved element that diffuses between them.",
    ),
    "binary_allen_cahn": (
        "Binary Allen-Cahn",
        "One phase field for the interface between two phases or grains, without diffusion.",
    ),
}
_INITIAL_CONDITIONS: dict[str, tuple[str, str]] = {
    "CASE_1": ("Case 1", "Two phases: a liquid layer in a solid."),
    "CASE_2": ("Case 2", "Three phases: a liquid layer in a grain boundary."),
    "CASE_3": ("Case 3", "Two phases: a liquid layer in a solid, fed by a liquid reservoir."),
    "CASE_4": (
        "Case 4",
        "Three phases: a liquid layer in a grain boundary, fed by a liquid reservoir.",
    ),
    "CASE_5": ("Case 5", "Three phases: grooving of a grain boundary."),
    "CASE_6": ("Case 6", "Two phases: a circle in the middle of the domain."),
    "CASE_7": ("Case 7", "Two phases: a square in the middle of the domain."),
    "CASE_8": ("Case 8", "Two phases: a rectangle along x."),
    "CASE_9": ("Case 9", "Three phases: two circles side by side."),
    "tanh_front": ("Flat front", "A flat interface with its equilibrium tanh profile."),
}


def _named(table: dict[str, tuple[str, str]], name: str) -> tuple[str, str]:
    return table.get(name, (name.replace("_", " ").title(), ""))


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
                label=_named(_MODELS, name)[0],
                description=_named(_MODELS, name)[1],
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
            description="Field of the model that needs boundary conditions.",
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
            ("periodic", "Periodic", "The opposite face must be periodic too."),
            ("neumann", "Homogeneous Neumann", "Zero normal derivative; takes no values."),
            ("dirichlet", "Dirichlet", "Constant values, one for each component of the field."),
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
            label=_named(_INITIAL_CONDITIONS, name)[0],
            description=_named(_INITIAL_CONDITIONS, name)[1],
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
            description="Phases, species, anisotropy and boundary fields of every model.",
        ),
        Catalog(
            id="tipf.boundary-fields",
            title="TiPF boundary fields",
            revision=_revision(field_entries),
            entries=field_entries,
            description="Fields that need boundary conditions, with the models that have them.",
        ),
        Catalog(
            id="tipf.boundary-kinds",
            title="TiPF boundary conditions",
            revision=_revision(boundary_kinds),
            entries=boundary_kinds,
            description="Types of condition that a face can have.",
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
                "Initial states of every model. A case takes one that lists its model, or none "
                "for the default of the model."
            ),
        ),
    )


__all__ = ["build_catalogs"]
