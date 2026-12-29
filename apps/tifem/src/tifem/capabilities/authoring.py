"""TiFEM authoring profile on the provider-neutral capability contracts.

``build_authoring_profile`` turns the workflow cards' dotted paths into JSON
Pointers, typed against the live ``SimConfig`` JSON Schema; ``typed_json_patch``
does the same for patches. No FEM validation happens here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from nw_capabilities.contracts import (
    ActionRef,
    AuthoringBlock,
    AuthoringField,
    AuthoringPage,
    AuthoringProfile,
    AuthoringView,
    CompletionHint,
    CoreCapability,
    ExposureLevel,
    FallbackPolicy,
    JsonPatch,
    SemanticVersion,
    WidgetRef,
    condition_pointers,
    escape_token,
    parent_pointer,
    parse_pointer,
    resolve_pointer,
)
from nw_capabilities.experimental import (
    OPT_IN_FIELD,
    hide_experimental_fields,
    schema_experimental_values,
    schema_marks_experimental,
)

from .documents import APP_ID, schema_bundle
from .guided_setup import QUESTIONS, QUESTIONS_PAGE_ID, QUESTIONS_UNMATCHED

_V1 = SemanticVersion(major=1, minor=0, patch=0)
_ARRAY_SEGMENT = re.compile(r"^(?P<name>[^\[\]]+)(?:\[(?P<index>\d*)\])?$")
_INTEGER_TEXT = re.compile(r"^[+-]?\d+$")
_NUMBER_TEXT = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def dotted_path_to_json_pointer(path: str, *, array_index: int = 0) -> str:
    """Translate a dotted path to a JSON Pointer (``materials[]`` -> ``array_index``).

    A terminal ``.*`` collapses to the parent object; inner wildcards are rejected.
    """
    if not isinstance(path, str) or not path.strip():
        raise ValueError("a legacy field path must be a non-empty string")
    if array_index < 0:
        raise ValueError("array_index must be non-negative")
    if path.startswith("/"):
        parse_pointer(path)
        return path

    parts = path.split(".")
    tokens: list[str] = []
    for position, part in enumerate(parts):
        if part == "*":
            if position != len(parts) - 1:
                raise ValueError(f"wildcard must be terminal in legacy path {path!r}")
            break
        match = _ARRAY_SEGMENT.fullmatch(part)
        if match is None:
            raise ValueError(f"unsupported segment {part!r} in legacy path {path!r}")
        tokens.append(match.group("name"))
        bracket = match.group("index")
        if bracket is not None:
            tokens.append(str(array_index if bracket == "" else int(bracket)))
    return "".join(f"/{escape_token(token)}" for token in tokens)


def _expand_schema_node(
    node: Mapping[str, Any],
    root: Mapping[str, Any],
    seen_refs: frozenset[str] = frozenset(),
) -> tuple[Mapping[str, Any], ...]:
    expanded: list[Mapping[str, Any]] = [node]
    reference = node.get("$ref")
    if isinstance(reference, str) and reference.startswith("#/") and reference not in seen_refs:
        resolved = resolve_pointer(root, reference[1:])
        if isinstance(resolved, Mapping):
            expanded.extend(_expand_schema_node(resolved, root, seen_refs | frozenset({reference})))
    for keyword in ("allOf", "anyOf", "oneOf"):
        branches = node.get(keyword, ())
        if isinstance(branches, Sequence) and not isinstance(branches, (str, bytes)):
            for branch in branches:
                if isinstance(branch, Mapping):
                    expanded.extend(_expand_schema_node(branch, root, seen_refs))
    return tuple(expanded)


def schema_nodes_at_pointer(
    root: Mapping[str, Any],
    pointer: str,
) -> tuple[Mapping[str, Any], ...]:
    """Return every JSON Schema branch that can describe ``pointer``."""
    nodes: tuple[Mapping[str, Any], ...] = (root,)
    for token in parse_pointer(pointer):
        next_nodes: list[Mapping[str, Any]] = []
        for node in nodes:
            for candidate in _expand_schema_node(node, root):
                properties = candidate.get("properties")
                if isinstance(properties, Mapping):
                    child = properties.get(token)
                    if isinstance(child, Mapping):
                        next_nodes.append(child)
                if token == "-" or token.isdigit():
                    items = candidate.get("items")
                    if isinstance(items, Mapping):
                        next_nodes.append(items)
                    prefix_items = candidate.get("prefixItems")
                    if (
                        token.isdigit()
                        and isinstance(prefix_items, Sequence)
                        and not isinstance(prefix_items, (str, bytes))
                        and int(token) < len(prefix_items)
                        and isinstance(prefix_items[int(token)], Mapping)
                    ):
                        next_nodes.append(prefix_items[int(token)])
                additional = candidate.get("additionalProperties")
                if not isinstance(properties, Mapping) or token not in properties:
                    if isinstance(additional, Mapping):
                        next_nodes.append(additional)
                    elif additional is True:
                        next_nodes.append({})
        if not next_nodes:
            return ()
        nodes = tuple(next_nodes)

    expanded: list[Mapping[str, Any]] = []
    for node in nodes:
        expanded.extend(_expand_schema_node(node, root))
    return tuple(expanded)


def schema_pointer_exists(root: Mapping[str, Any], pointer: str) -> bool:
    """Whether ``pointer`` addresses a location admitted by the JSON Schema."""
    return bool(schema_nodes_at_pointer(root, pointer))


def _schema_types(root: Mapping[str, Any], pointer: str) -> frozenset[str]:
    types: set[str] = set()
    for node in schema_nodes_at_pointer(root, pointer):
        declared = node.get("type")
        if isinstance(declared, str):
            types.add(declared)
        elif isinstance(declared, Sequence) and not isinstance(declared, (str, bytes)):
            types.update(str(item) for item in declared)
        if "const" in node:
            types.add(_json_type(node["const"]))
        enum = node.get("enum")
        if isinstance(enum, Sequence) and not isinstance(enum, (str, bytes)):
            types.update(_json_type(item) for item in enum)
    return frozenset(types)


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def coerce_schema_value(value: Any, *, pointer: str, schema: Mapping[str, Any]) -> Any:
    """Coerce only legacy string scalars whose target schema fixes their type."""
    if not isinstance(value, str):
        return value
    types = _schema_types(schema, pointer)
    lowered = value.strip().lower()
    if "boolean" in types and lowered in {"true", "false"}:
        return lowered == "true"
    if "integer" in types and _INTEGER_TEXT.fullmatch(value.strip()):
        return int(value)
    if "number" in types and _NUMBER_TEXT.fullmatch(value.strip()):
        return float(value)
    if "null" in types and "string" not in types and lowered == "null":
        return None
    return value


def experimental_patch_paths(
    patch: Mapping[str, Any] | Sequence[tuple[str, Any]], *, schema: Mapping[str, Any]
) -> tuple[str, ...]:
    """Dotted paths of a legacy patch that set an option the schema marks experimental."""
    items = patch.items() if isinstance(patch, Mapping) else patch
    found: list[str] = []
    for legacy_path, value in items:
        pointer = dotted_path_to_json_pointer(legacy_path)
        typed = coerce_schema_value(value, pointer=pointer, schema=schema)
        if schema_marks_experimental(schema, pointer) or typed in schema_experimental_values(
            schema, pointer
        ):
            found.append(legacy_path)
    return tuple(found)


def with_experimental_opt_in(
    patch: Sequence[tuple[str, Any]], *, schema: Mapping[str, Any]
) -> tuple[tuple[str, Any], ...]:
    """``patch`` plus ``allow_experimental: true`` when it selects an experimental option.

    A workflow seed that selects an experimental option would otherwise produce a document
    that fails validation as soon as it is applied.
    """
    patch = tuple(patch)
    if experimental_patch_paths(patch, schema=schema):
        return (*patch, (OPT_IN_FIELD, "true"))
    return patch


def typed_json_patch(
    patch: Mapping[str, Any] | Sequence[tuple[str, Any]],
    *,
    schema: Mapping[str, Any] | None = None,
    operation: str = "add",
) -> JsonPatch:
    """Translate a dotted-path patch to typed RFC 6902 ``add`` (or ``replace``) operations."""
    if operation not in {"add", "replace"}:
        raise ValueError("typed patch translation supports only add or replace")
    root = schema if schema is not None else schema_bundle().root
    items = patch.items() if isinstance(patch, Mapping) else patch
    operations: list[dict[str, Any]] = []
    for legacy_path, value in items:
        pointer = dotted_path_to_json_pointer(legacy_path)
        if not schema_pointer_exists(root, pointer):
            raise ValueError(
                f"legacy patch path {legacy_path!r} translated to {pointer!r}, "
                "which is absent from the TiFEM JSON Schema"
            )
        operations.append(
            {
                "op": operation,
                "path": pointer,
                "value": coerce_schema_value(value, pointer=pointer, schema=root),
            }
        )
    return JsonPatch.model_validate(operations)


_EXPOSURE_MAP = {
    "required": ExposureLevel.ESSENTIAL,
    "primary": ExposureLevel.ESSENTIAL,
    "common": ExposureLevel.COMMON,
    "advanced": ExposureLevel.ADVANCED,
    "expert": ExposureLevel.EXPERT,
    "hidden": ExposureLevel.EXPERT,
}
_EXPOSURE_RANK = {
    ExposureLevel.ESSENTIAL: 0,
    ExposureLevel.COMMON: 1,
    ExposureLevel.ADVANCED: 2,
    ExposureLevel.EXPERT: 3,
}


def _legacy_field_metadata(
    cards: Sequence[Any], schema: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for card in cards:
        for knob in card.knobs:
            pointer = dotted_path_to_json_pointer(knob.path)
            record = metadata.setdefault(
                pointer,
                {
                    "source_paths": set(),
                    "workflow_exposure": {},
                    "workflow_fixed_values": {},
                    "workflow_notes": {},
                },
            )
            record["source_paths"].add(knob.path)
            record["workflow_exposure"][card.id] = knob.exposure
            if knob.fixed_value is not None:
                record["workflow_fixed_values"][card.id] = coerce_schema_value(
                    knob.fixed_value,
                    pointer=pointer,
                    schema=schema,
                )
            if knob.note:
                record["workflow_notes"][card.id] = knob.note
    for record in metadata.values():
        record["source_paths"] = tuple(sorted(record["source_paths"]))
    return metadata


def _field_exposure(metadata: Mapping[str, Any], fallback: ExposureLevel) -> ExposureLevel:
    choices = [fallback]
    for exposure in metadata.get("workflow_exposure", {}).values():
        mapped = _EXPOSURE_MAP.get(exposure)
        if mapped is not None:
            choices.append(mapped)
    return min(choices, key=_EXPOSURE_RANK.__getitem__)


def _schema_title(pointer: str, schema: Mapping[str, Any]) -> str:
    """The name of the field at ``pointer``, or nothing when its possible sections disagree."""
    parent, token = parent_pointer(pointer)
    titles = {
        node["properties"][token].get("title", "")
        for node in schema_nodes_at_pointer(schema, parent)
        if token in node.get("properties", {})
    }
    return titles.pop() if len(titles) == 1 else ""


def _label(pointer: str, schema: Mapping[str, Any]) -> str:
    token = parse_pointer(pointer)[-1]
    overrides = {
        "boundary_conditions": "Boundary conditions",
        "PF_model": "Phase-field fracture",
        "GTN": "GTN material model",
        "EOS": "Equation of state",
    }
    return (
        overrides.get(token)
        or _schema_title(pointer, schema)
        or token.replace("_", " ").strip().title()
    )


def _widget(name: str, **extras: Any) -> WidgetRef:
    """Versioned built-in widget ref; extra keys are Studio-owned options."""
    payload: dict[str, Any] = {
        "name": name,
        "major": 1,
        "fallback": FallbackPolicy.OPTIONAL,
    }
    payload.update(extras)
    return WidgetRef.model_validate(payload)


_MATERIAL_FEATURE_FIELDS: tuple[str, ...] = (
    "Physical",
    "Elastic",
    "Plastic",
    "HyperElastic",
    "Heat conduction",
    "PF_model",
    "GTN",
    "EOS",
    "Cohesive",
    "Behaviour",
    "Criterion",
    "orientation",
)

_NODE_SET_ITEM_WIDGETS: tuple[dict[str, Any], ...] = (
    {
        "pointer": "region",
        "name": "resource-reference",
        "major": 1,
        "catalogMatch": "node_sets",
        "label": "Node set",
        "placeholder": "Node set",
    },
)

# Base pointers set page membership; the widget bindings are what Studio mounts.
_PAGE_FIELDS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "tifem-choose",
        "Choose",
        "Name the case and choose a guided workflow.",
        ("/name", "/version"),
    ),
    (
        "tifem-mesh",
        "Mesh",
        "Select the mesh and its topology without hiding the complete mesh block.",
        (
            "/mesh/file",
            "/mesh/element_type",
            "/mesh/dim",
            "/mesh/scale_factor",
            "/mesh/integration",
            "/mesh/hourglass_control",
            "/mesh/cohesive_block",
            "/mesh/cohesive_quadrature",
            "/mesh/cohesive_tangent",
            "/mesh/cohesive_tangent_variant",
        ),
    ),
    (
        "tifem-materials",
        "Materials",
        "Edit the complete material list and its optional model blocks.",
        ("/materials",),
    ),
    (
        "tifem-physics",
        "Physics",
        "Configure mechanics, thermal, damage, and coupling blocks.",
        (
            "/physics",
            "/physics/mechanics",
            "/physics/thermal",
            "/physics/damage",
            "/physics/coupling_mode",
        ),
    ),
    (
        "tifem-regions-bcs",
        "Regions/BCs",
        "Assign material regions and boundary/loading conditions.",
        (
            "/materials",
            "/boundary_conditions/dirichlet",
            "/boundary_conditions/loads",
            "/boundary_conditions/initial_velocity",
        ),
    ),
    (
        "tifem-solver",
        "Solver",
        "Configure time stepping and the available solver blocks.",
        (
            "/solver/time",
            "/solver/mechanical",
            "/solver/damage",
            "/solver/thermal",
            "/solver/newmark",
        ),
    ),
    (
        "tifem-output-run",
        "Output/Run",
        "Review output, optimization, restart, and diagnostic settings before running.",
        ("/output", "/optimization", "/restart", "/debug"),
    ),
)


def _page_for_pointer(pointer: str) -> str:
    tokens = parse_pointer(pointer)
    first = tokens[0]
    if first in {"name", "version"}:
        return "tifem-choose"
    if first == "mesh":
        return "tifem-mesh"
    if first == "physics":
        return "tifem-physics"
    if first == "materials" and len(tokens) > 2 and tokens[2] == "regions":
        return "tifem-regions-bcs"
    if first == "materials":
        return "tifem-materials"
    if first == "boundary_conditions":
        return "tifem-regions-bcs"
    if first == "solver":
        return "tifem-solver"
    return "tifem-output-run"


def _completion_for(page_id: str) -> tuple[CompletionHint, ...]:
    requirements = {
        "tifem-choose": ("/name", "Name the simulation."),
        "tifem-mesh": ("/mesh/file", "Choose a mesh file."),
        "tifem-materials": ("/materials", "Define at least one material."),
        "tifem-regions-bcs": (
            "/boundary_conditions",
            "Review region assignments and boundary conditions.",
        ),
        "tifem-solver": ("/solver/time", "Define the simulation time controls."),
    }
    requirement = requirements.get(page_id)
    return (
        ()
        if requirement is None
        else (CompletionHint(pointer=requirement[0], message=requirement[1]),)
    )


def _authoring_field(
    pointer: str,
    metadata: Mapping[str, Mapping[str, Any]],
    *,
    label: str,
    description: str = "",
    widget: WidgetRef | None = None,
    catalog_id: str = "",
    exposure_fallback: ExposureLevel | None = None,
) -> AuthoringField:
    details = dict(metadata.get(pointer, {}))
    fallback = exposure_fallback or (
        ExposureLevel.ESSENTIAL
        if pointer in {"/name", "/mesh/file", "/materials"}
        else ExposureLevel.COMMON
    )
    return AuthoringField(
        pointer=pointer,
        label=label,
        description=description,
        exposure=_field_exposure(details, fallback),
        widget=widget,
        catalog_id=catalog_id,
        **details,
    )


def _page_widget_fields(page_id: str) -> tuple[AuthoringField, ...]:
    """Fixed widget bindings. Workflow-card fields are merged on afterwards."""
    if page_id == "tifem-choose":
        return (
            _authoring_field(
                "/name", {}, label="Simulation name", exposure_fallback=ExposureLevel.ESSENTIAL
            ),
            _authoring_field("/version", {}, label="Case format version"),
        )
    if page_id == "tifem-mesh":
        return (
            _authoring_field(
                "/mesh/file",
                {},
                label="Mesh file",
                description="Local mesh resource. Studio does not parse the file.",
                widget=_widget(
                    "resource-picker",
                    resourceKind="mesh",
                    kind="mesh",
                    operationId="resource.mesh.inspect",
                    placeholder="Mesh file",
                    filters=[
                        {
                            "label": "Mesh",
                            "extensions": [".inp", ".msh", ".vtu"],
                        },
                    ],
                ),
                exposure_fallback=ExposureLevel.ESSENTIAL,
            ),
            _authoring_field(
                "/mesh/file",
                {},
                label="Mesh inspection",
                description="Facts, warnings, tables, and catalogs returned by the mesh inspect operation.",
                widget=_widget("resource-inspector", resourceKind="mesh", kind="mesh"),
            ),
            _authoring_field(
                "/mesh/element_type",
                {},
                label="Element type",
            ),
            _authoring_field("/mesh/dim", {}, label="Spatial dimension"),
            _authoring_field("/mesh/scale_factor", {}, label="Coordinate scale factor"),
            _authoring_field(
                "/mesh/integration",
                {},
                label="Element integration",
                widget=_widget("field-group"),
                exposure_fallback=ExposureLevel.ADVANCED,
            ),
            _authoring_field(
                "/mesh/hourglass_control",
                {},
                label="Hourglass control",
                exposure_fallback=ExposureLevel.ADVANCED,
            ),
            _authoring_field(
                "/mesh/cohesive_block",
                {},
                label="Cohesive element block",
                exposure_fallback=ExposureLevel.ADVANCED,
            ),
            _authoring_field(
                "/mesh/cohesive_quadrature",
                {},
                label="Cohesive integration rule",
                exposure_fallback=ExposureLevel.ADVANCED,
            ),
            _authoring_field(
                "/mesh/cohesive_tangent",
                {},
                label="Cohesive tangent storage",
                exposure_fallback=ExposureLevel.ADVANCED,
            ),
            _authoring_field(
                "/mesh/cohesive_tangent_variant",
                {},
                label="Cohesive tangent symmetry",
                exposure_fallback=ExposureLevel.ADVANCED,
            ),
        )
    if page_id == "tifem-physics":
        return (
            _authoring_field(
                "/physics/mechanics",
                {},
                label="Mechanics",
                widget=_widget("field-group"),
            ),
            _authoring_field(
                "/physics/thermal",
                {},
                label="Heat conduction",
                widget=_widget("field-group"),
            ),
            _authoring_field(
                "/physics/damage",
                {},
                label="Damage",
                widget=_widget("field-group"),
            ),
            _authoring_field(
                "/physics/coupling_mode",
                {},
                label="Coupling of the physics",
            ),
        )
    if page_id == "tifem-materials":
        return (
            _authoring_field(
                "/materials",
                {},
                label="Materials",
                description="Each card is one material. Compatibility state comes from provider evaluation.",
                widget=_widget(
                    "collection-card",
                    itemLabel="Material",
                    addLabel="Add material",
                    itemLabelField="id",
                    featureFields=_MATERIAL_FEATURE_FIELDS,
                ),
                exposure_fallback=ExposureLevel.ESSENTIAL,
            ),
        )
    if page_id == "tifem-regions-bcs":
        return (
            _authoring_field(
                "/materials",
                {},
                label="Region assignments",
                description="Rows come from the mesh volume-tag catalog; columns are document collection ids.",
                widget=_widget(
                    "assignment-matrix",
                    assignmentMode="collection-columns",
                    assignmentField="regions",
                    columnIdField="id",
                    rowCatalogMatch="volume_tags",
                    rowValueType="number",
                    rowLabel="Region",
                    columnLabel="Material",
                    multi=False,
                ),
            ),
            _authoring_field(
                "/boundary_conditions/dirichlet",
                {},
                label="Dirichlet conditions",
                widget=_widget(
                    "collection-card",
                    itemLabel="Dirichlet",
                    addLabel="Add Dirichlet condition",
                    itemLabelField="field",
                    itemWidgets=_NODE_SET_ITEM_WIDGETS,
                ),
            ),
            _authoring_field(
                "/boundary_conditions/loads",
                {},
                label="Loads",
                widget=_widget(
                    "collection-card",
                    itemLabel="Load",
                    addLabel="Add load",
                    itemLabelField="type",
                    itemWidgets=_NODE_SET_ITEM_WIDGETS,
                ),
            ),
            _authoring_field(
                "/boundary_conditions/initial_velocity",
                {},
                label="Initial velocity",
                widget=_widget(
                    "collection-card",
                    itemLabel="Initial velocity",
                    addLabel="Add initial velocity",
                    itemLabelField="region",
                    itemWidgets=_NODE_SET_ITEM_WIDGETS,
                ),
            ),
            _authoring_field(
                "/boundary_conditions/dirichlet/0/region",
                {},
                label="Node set",
                description="Resource-reference control bound to the mesh node-set catalog.",
                widget=_widget(
                    "resource-reference",
                    resourceKind="mesh",
                    catalogMatch="node_sets",
                    placeholder="Node set",
                ),
            ),
        )
    if page_id == "tifem-solver":
        return (
            _authoring_field(
                "/solver/time",
                {},
                label="Time stepping",
                widget=_widget("field-group"),
                exposure_fallback=ExposureLevel.ESSENTIAL,
            ),
            _authoring_field(
                "/solver/mechanical",
                {},
                label="Mechanical solver",
                widget=_widget("field-group"),
            ),
            _authoring_field(
                "/solver/damage",
                {},
                label="Damage solver",
                widget=_widget("field-group"),
            ),
            _authoring_field(
                "/solver/thermal",
                {},
                label="Thermal solver",
                widget=_widget("field-group"),
            ),
            _authoring_field(
                "/solver/newmark",
                {},
                label="Newmark parameters",
                widget=_widget("field-group", collapsed=True),
                exposure_fallback=ExposureLevel.ADVANCED,
            ),
        )
    return (
        _authoring_field(
            "/output",
            {},
            label="Output",
            widget=_widget("field-group"),
        ),
        _authoring_field(
            "/output",
            {},
            label="Prepare and run",
            description="Starts and cancels through the process-wide run controller.",
            widget=_widget(
                "run-panel",
                runLabel="Run",
                cancelLabel="Cancel",
                ephemeral=True,
                runCapability="run.execute",
            ),
        ),
        _authoring_field(
            "/optimization",
            {},
            label="Precision and device",
            widget=_widget("field-group", collapsed=True),
            exposure_fallback=ExposureLevel.ADVANCED,
        ),
        _authoring_field(
            "/restart",
            {},
            label="Restart",
            widget=_widget("field-group", collapsed=True),
            exposure_fallback=ExposureLevel.ADVANCED,
        ),
        _authoring_field(
            "/debug",
            {},
            label="Diagnostics",
            widget=_widget("field-group", collapsed=True),
            exposure_fallback=ExposureLevel.EXPERT,
        ),
    )


# The fields of the solver page are shown by the part of the calculation they control, because
# several solvers share names such as "Preconditioner".
_SOLVER_BLOCKS: tuple[tuple[str, str], ...] = (
    ("time", "Time"),
    ("mechanical", "Mechanics"),
    ("damage", "Damage"),
    ("thermal", "Heat"),
    ("newmark", "Implicit dynamics"),
)


def _page_blocks(
    page_id: str, title: str, fields: tuple[AuthoringField, ...]
) -> tuple[AuthoringBlock, ...]:
    """The fields of a page in one block, or on the solver page one block for each solver."""
    completion = _completion_for(page_id)
    if page_id != "tifem-solver":
        return (
            AuthoringBlock(
                id=f"{page_id}-fields", title=title, fields=fields, completion=completion
            ),
        )
    names = {name for name, _ in _SOLVER_BLOCKS}
    groups: dict[str, list[AuthoringField]] = {name: [] for name in names | {"other"}}
    for field in fields:
        section = parse_pointer(field.pointer)[1]
        groups[section if section in names else "other"].append(field)
    return tuple(
        AuthoringBlock(
            id=f"{page_id}-{name}",
            title=block_title,
            fields=tuple(groups[name]),
            completion=completion if name == "time" else (),
        )
        for name, block_title in (*_SOLVER_BLOCKS, ("other", "Other solver settings"))
        if groups[name]
    )


def _guided_pages(cards: Sequence[Any], schema: Mapping[str, Any]) -> tuple[AuthoringPage, ...]:
    metadata = _legacy_field_metadata(cards, schema)
    dynamic_by_page: dict[str, list[str]] = {page[0]: [] for page in _PAGE_FIELDS}
    for pointer in metadata:
        dynamic_by_page[_page_for_pointer(pointer)].append(pointer)

    pages: list[AuthoringPage] = []
    for page_id, title, description, base_pointers in _PAGE_FIELDS:
        bound = list(_page_widget_fields(page_id))
        bound_pointers = {field.pointer for field in bound}
        extras: list[AuthoringField] = []
        for pointer in (*base_pointers, *sorted(dynamic_by_page[page_id])):
            if pointer in bound_pointers:
                continue
            extras.append(_authoring_field(pointer, metadata, label=_label(pointer, schema)))
            bound_pointers.add(pointer)
        fields = tuple(
            _authoring_field(
                field.pointer,
                metadata,
                label=field.label,
                description=field.description,
                widget=field.widget,
                catalog_id=field.catalog_id,
                exposure_fallback=field.exposure,
            )
            for field in (*bound, *extras)
        )
        actions: tuple[ActionRef, ...] = ()
        if page_id == "tifem-output-run":
            actions = (
                ActionRef(action_id="save", title="Save"),
                ActionRef(action_id="validate", title="Validate"),
                ActionRef(
                    action_id="prepare-run",
                    title="Prepare local run",
                    requires_capability=CoreCapability.RUN_EXECUTE,
                    confirm=True,
                ),
            )
        pages.append(
            AuthoringPage(
                id=page_id,
                title=title,
                description=description,
                blocks=_page_blocks(page_id, title, fields),
                actions=actions,
                questions=QUESTIONS if page_id == QUESTIONS_PAGE_ID else (),
                questions_unmatched=QUESTIONS_UNMATCHED if page_id == QUESTIONS_PAGE_ID else "",
            )
        )
    return tuple(pages)


def _expert_view(schema: Mapping[str, Any]) -> AuthoringView:
    pointers = (
        "/name",
        "/version",
        "/mesh",
        "/physics",
        "/materials",
        "/boundary_conditions",
        "/solver",
        "/output",
        "/optimization",
        "/restart",
        "/debug",
    )
    return AuthoringView(
        id="tifem-expert",
        title="Generic TiFEM document",
        description=(
            "Complete schema-driven fallback used when workflow matching is absent or ambiguous."
        ),
        pages=(
            AuthoringPage(
                id="tifem-expert-document",
                title="Complete document",
                blocks=(
                    AuthoringBlock(
                        id="tifem-expert-root-fields",
                        title="All TiFEM sections",
                        fields=tuple(
                            AuthoringField(
                                pointer=pointer,
                                label=_label(pointer, schema),
                                exposure=ExposureLevel.EXPERT,
                            )
                            for pointer in pointers
                        ),
                    ),
                ),
            ),
        ),
    )


def profile_schema_pointers(profile: AuthoringProfile) -> tuple[str, ...]:
    """Every JSON Pointer read or edited by the authoring profile."""
    pointers: set[str] = set()
    for view in profile.views:
        for page in view.pages:
            if page.visible_when is not None:
                pointers.update(condition_pointers(page.visible_when))
            for block in page.blocks:
                if block.visible_when is not None:
                    pointers.update(condition_pointers(block.visible_when))
                pointers.update(hint.pointer for hint in block.completion)
                for field in block.fields:
                    pointers.add(field.pointer)
                    if field.visible_when is not None:
                        pointers.update(condition_pointers(field.visible_when))
                    if field.enabled_when is not None:
                        pointers.update(condition_pointers(field.enabled_when))
    return tuple(sorted(pointers))


def validate_profile_schema_pointers(
    profile: AuthoringProfile,
    schema: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return profile pointers that do not exist in the TiFEM schema."""
    return tuple(
        pointer
        for pointer in profile_schema_pointers(profile)
        if not schema_pointer_exists(schema, pointer)
    )


def build_authoring_profile(*, cards: Sequence[Any] | None = None) -> AuthoringProfile:
    """Build the bounded guided view plus the fully editable generic fallback.

    Fields the schema marks experimental are left out of the guided view; the generic
    fallback still edits them.
    """
    if cards is None:
        # Local import: workflows imports typed_json_patch from this module.
        from .workflows import load_workflow_cards

        cards = load_workflow_cards()
    bundle = schema_bundle()
    profile = AuthoringProfile(
        app_id=APP_ID,
        profile_version=_V1,
        document_schema=bundle.ref,
        widget_vocabulary_version=_V1,
        views=(
            hide_experimental_fields(
                AuthoringView(
                    id="tifem-guided",
                    title="Guided TiFEM setup",
                    description="Workflow-aware pages backed by the current TiFEM schema.",
                    pages=_guided_pages(cards, bundle.root),
                ),
                bundle.root,
            ),
            _expert_view(bundle.root),
        ),
    )
    invalid = validate_profile_schema_pointers(profile, bundle.root)
    if invalid:
        raise RuntimeError(
            "TiFEM authoring profile contains pointers absent from SimConfig schema: "
            f"{list(invalid)}"
        )
    return profile


__all__ = [
    "build_authoring_profile",
    "coerce_schema_value",
    "dotted_path_to_json_pointer",
    "experimental_patch_paths",
    "profile_schema_pointers",
    "schema_nodes_at_pointer",
    "schema_pointer_exists",
    "typed_json_patch",
    "validate_profile_schema_pointers",
    "with_experimental_opt_in",
]
